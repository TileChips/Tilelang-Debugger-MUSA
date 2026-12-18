"""Lower the debugger's own printf records to bounded device memory on MUSA."""
from dataclasses import dataclass
import struct


# Keep reservation and all stores in one side-effecting device call. A TIR
# optimizer can otherwise duplicate the atomic expression when inlining a slot.
_WRITER_SOURCE = """
#ifndef TILELANG_DEBUGGER_MUSA_PACKET_WRITER_V1
#define TILELANG_DEBUGGER_MUSA_PACKET_WRITER_V1
namespace tilelang_debugger {
__device__ __forceinline__ uint64_t read_end_counter(const void* address) {
    return *static_cast<const volatile uint64_t*>(address);
}
template <typename... Words>
__device__ TLDBG_PACKET_INLINE void write_packet(void* raw, int capacity, int stride, Words... payload) {
    int* buffer = static_cast<int*>(raw);
    const int slot = atomicAdd(buffer, 1);
    if (slot < 0 || slot >= capacity) {
        atomicExch(buffer + 1, 1);
        return;
    }
    const int words[] = {payload...};
    int* row = buffer + 2 + slot * stride;
    #pragma unroll
    for (unsigned i = 0; i < sizeof...(Words); ++i) {
        row[i] = words[i];
    }
}
}
#endif
"""


def _packet(stmt, ir, point_ids):
    if not isinstance(stmt, ir.Evaluate) or not isinstance(stmt.value, ir.Call):
        return None
    call = stmt.value
    if getattr(call.op, 'name', '') not in {'tir.call_extern', 'tirx.call_extern'}:
        return None
    args = call.args
    if len(args) < 2 or getattr(args[0], 'value', None) != 'printf':
        return None
    fmt = getattr(args[1], 'value', '')
    fields = fmt.rstrip('\n').split('|')
    if fields[0] != 'TLDBG3' or len(fields) < 4 or fields[1] not in point_ids:
        return None
    formats = fields[3:-1]
    if (fields[-1] != 'Z' or fields[2] not in ('D', 'E', 'X')
            or formats[:10] != ['%d'] * 6 + ['%llu'] + ['%u'] * 3
            or any(f != '%u' for f in formats[10:]) or len(formats) != len(args) - 2):
        raise ValueError('unsupported TLDBG3 MUSA device-buffer record')
    return (fields[1], fields[2], len(formats)), args[2:]



def _end_counter(arg, ir):
    # MCC 5.2 on MP31 can forward a stale register into an end packet after
    # a reduction. Read the actual private counter at the packet boundary.
    if isinstance(arg, ir.Cast):
        value = _end_counter(arg.value, ir)
        return arg if value.same_as(arg.value) else ir.Cast(arg.dtype, value)
    if isinstance(arg, ir.BufferLoad) and str(arg.dtype) == 'uint64' and arg.buffer.scope() == 'local':
        return ir.call_extern('uint64', 'tilelang_debugger::read_end_counter', ir.address_of(arg))
    return arg


@dataclass
class DevicePackets:
    capacity: int
    stride: int
    formats: list
    separate_access_loop: bool = False

    @property
    def words(self):
        return 2 + self.capacity * self.stride

    def allocate(self, torch, device):
        return torch.zeros(self.words, dtype=torch.int32, device=device)

    def _check_header(self, count, overflow):
        if overflow or not 0 <= count <= self.capacity:
            raise ValueError(f'MUSA capture buffer overflow: {count} packets, capacity {self.capacity}')

    def readback(self, tensor):
        count, overflow = tensor[:2].cpu().tolist()
        self._check_header(count, overflow)
        return tensor[:2 + count * self.stride].cpu().numpy().astype('<i4', copy=False).tobytes()

    def lines(self, raw):
        if len(raw) < 8:
            raise ValueError('truncated MUSA capture buffer header')
        count, overflow = struct.unpack_from('<II', raw)
        self._check_header(count, overflow)
        if len(raw) != 8 + count * self.stride * 4:
            raise ValueError('MUSA capture buffer size differs from packet count')
        for row in struct.iter_unpack(f'<{self.stride}I', memoryview(raw)[8:]):
            code = row[0]
            if not 1 <= code <= len(self.formats):
                raise ValueError('invalid MUSA capture buffer record tag')
            point, kind, fields = self.formats[code - 1]
            values = list(row[1:fields + 2])
            values[6:8] = [values[6] | (values[7] << 32)]
            yield '|'.join(map(str, ('TLDBG3', point, kind, *values, 'Z')))


def lower(function, points, output_indices=()):
    from ..frontend.tvm_api import tir as ir
    from .access_loops import separate
    function, separated = separate(function, output_indices)
    point_ids = {p['id'] for p in points}
    formats = []

    def discover(stmt):
        packet = _packet(stmt, ir, point_ids)
        if packet is not None and packet[0] not in formats:
            formats.append(packet[0])

    ir.stmt_functor.post_order_visit(function.body, discover)
    if not formats:
        return function, None
    transport = DevicePackets(points[0]['budget'], max(f[2] for f in formats) + 2, formats, separated)
    handle = ir.Var('tldbg_transport_handle', 'handle')
    buf = ir.decl_buffer((transport.words,), 'int32', name='tldbg_transport')

    # MCC on MP31 miscompiles the fully inlined packet writer when a distributed
    # fragment snapshot is combined with other live probes. Only change calls
    # in that compilation; the operator and the packet ABI remain identical.
    active = [p for p in points if p.get('bound')]
    combined_region = len(active) > 1 and any(
        (p.get('collective') or {}).get('strategy') == 'owner_region' for p in active)
    writer = _WRITER_SOURCE.replace('TLDBG_PACKET_INLINE', '__noinline__' if combined_region else '__forceinline__')

    def replace(stmt):
        packet = _packet(stmt, ir, point_ids)
        if packet is None:
            return None
        fmt, payload = packet
        values = [ir.const(1 + formats.index(fmt), 'int32')]
        for i, arg in enumerate(payload):
            if fmt[1] == 'E' and 6 <= i <= 8:
                arg = _end_counter(arg, ir)
            values.append(ir.Cast('int32', arg))
            if i == 6:
                values.append(ir.Cast('int32', arg >> 32))
        emit = ir.call_extern('handle', 'tilelang_debugger::write_packet', buf.access_ptr('rw'),
                              transport.capacity, transport.stride, *values)
        return ir.AttrStmt(ir.const(0, 'int32'), 'pragma_import_c', ir.StringImm(writer),
                           ir.Evaluate(emit))

    body = ir.stmt_functor.ir_transform(function.body, None, replace)
    buffers = dict(function.buffer_map)
    buffers[handle] = buf
    physical = ir.PrimFunc([*function.params, handle], body, function.ret_type, buffers, function.attrs, function.span)
    return physical, transport
