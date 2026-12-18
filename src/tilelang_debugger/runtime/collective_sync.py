"""Resolve debugger barriers after device scheduling, before shared buffers alias."""
from contextlib import contextmanager
from math import prod

MARKER = '__tilelang_debugger_collective_sync'


def _marker(node, ir):
    if not isinstance(node, ir.Evaluate) or not isinstance(node.value, ir.Call):
        return None
    call = node.value
    if (getattr(call.op, 'name', '').endswith('.call_extern') and len(call.args) == 3
            and getattr(call.args[0], 'value', None) == MARKER):
        return call.args[1].value, call.args[2]
    return None


def _uniform(expr, variables, ir):
    """Only block-uniform arithmetic; memory reads and unknown calls need proof."""
    if isinstance(expr, ir.IntImm):
        return True
    if isinstance(expr, ir.Var):
        return expr in variables
    if isinstance(expr, ir.Cast):
        return _uniform(expr.value, variables, ir)
    if isinstance(expr, ir.Not):
        return _uniform(expr.a, variables, ir)
    if hasattr(expr, 'a') and hasattr(expr, 'b'):
        return _uniform(expr.a, variables, ir) and _uniform(expr.b, variables, ir)
    return False


def _reject(point, reason):
    raise ValueError(f"collective observation {point['id']}: {reason}; select a scalar or access point")


def _group_lanes(function, branch, child, axes, point, ir):
    from tilelang import tvm
    if 'threadIdx.x' not in axes or any(n != 1 for k, (_, n) in axes.items() if k != 'threadIdx.x'):
        _reject(point, 'unproven multidimensional subgroup')
    tx, extent = axes['threadIdx.x']
    warp = int(function.attrs['target'].thread_warp_size)
    analyzer = tvm.arith.Analyzer()
    then_arm = branch.then_case.same_as(child)
    lanes = []
    for lane in range(extent):
        condition = ir.stmt_functor.substitute(branch.condition, {tx: ir.const(lane, tx.dtype)})
        value = analyzer.simplify(condition)
        if not isinstance(value, ir.IntImm):
            _reject(point, 'unresolved subgroup predicate')
        if bool(int(value)) == then_arm:
            lanes.append(lane)
    if not lanes or lanes != list(range(lanes[0], lanes[-1] + 1)) or lanes[0] % warp or len(lanes) % warp:
        _reject(point, 'group must be a contiguous set of complete MUSA warps')
    return lanes


def _group_owns_storage(function, group, storage, ir):
    # Once the compiler merges shared allocations, distinct stage buffers may
    # alias the same base pointer. Check real allocation identity before that.
    inside = False
    allocated = written = escaped = False

    def enter(node):
        nonlocal inside, allocated, written, escaped
        if node.same_as(group):
            inside = True
        if isinstance(node, ir.AllocBuffer):
            allocated |= node.buffer.data.same_as(storage) and node.buffer.scope() in ('shared', 'shared.dyn')
        if isinstance(node, (ir.BufferLoad, ir.BufferStore)) and node.buffer.data.same_as(storage):
            escaped |= not inside
            written |= inside and isinstance(node, ir.BufferStore)
        if isinstance(node, ir.Var) and node.same_as(storage):
            escaped |= not inside

    def leave(node):
        nonlocal inside
        if node.same_as(group):
            inside = False

    ir.stmt_functor.ir_transform(function.body, enter, leave)
    return allocated and written and not escaped


def _has_transfer(stmt, ops, ir):
    found = False
    def visit(node):
        nonlocal found
        if isinstance(node, ir.Call):
            found |= getattr(node.op, 'name', '').rsplit('.', 1)[-1] in ops
    ir.stmt_functor.post_order_visit(stmt, visit)
    return found


def _barrier(function, path, storage, point, ir):
    uniform_vars = {v for v in function.params if str(v.dtype).startswith(('int', 'uint'))}
    axes = {}
    group = None
    lanes = []
    for parent, child in zip(path, path[1:]):
        if isinstance(parent, ir.AttrStmt) and parent.attr_key == 'thread_extent':
            tag = str(parent.node.thread_tag)
            if tag.startswith('blockIdx.'):
                uniform_vars.add(parent.node.var)
            elif tag.startswith('threadIdx.'):
                if not isinstance(parent.value, ir.IntImm):
                    _reject(point, 'dynamic physical thread extent')
                axes[tag] = (parent.node.var, int(parent.value))
        elif isinstance(parent, ir.SeqStmt):
            for earlier in parent.seq:
                if earlier.same_as(child):
                    break
                if _has_transfer(earlier, {'ret', 'thread_return'}, ir):
                    _reject(point, 'an earlier kernel exit may bypass the observation')
        elif isinstance(parent, ir.For):
            if _has_transfer(parent.body, {'break_loop', 'continue_loop', 'ret', 'thread_return'}, ir):
                _reject(point, 'loop control may bypass a collective barrier')
            if not all(_uniform(v, uniform_vars, ir) for v in (parent.min, parent.extent)):
                _reject(point, 'loop trip count may differ between participating threads')
            uniform_vars.add(parent.loop_var)
        elif isinstance(parent, ir.While):
            _reject(point, 'loop convergence cannot be established')
        elif isinstance(parent, ir.IfThenElse) and not _uniform(parent.condition, uniform_vars, ir):
            tagged = any(isinstance(a, ir.AttrStmt) and a.attr_key == 'kWarpSpecializationScope'
                         and a.body.same_as(parent) for a in path)
            if group is not None or not tagged and point.get('barrier') is None:
                _reject(point, 'unproven lane-dependent branch')
            lanes = _group_lanes(function, parent, child, axes, point, ir)
            group = child

    total = prod(n for _, n in axes.values())
    if not axes:
        _reject(point, 'unknown physical CTA')
    if group is None or len(lanes) == total:
        if point.get('barrier') is not None and point['participants'] != total:
            _reject(point, 'declared group does not match scheduled CTA')
        return total, 0, total
    if len(lanes) != point['participants']:
        _reject(point, 'scheduled group size differs from the observation domain')
    if not _group_owns_storage(function, group, storage, ir):
        _reject(point, 'shared storage ownership across the scheduled groups cannot be established')
    return total, lanes[0], len(lanes)


def _resolve(mod, points, decisions):
    from tilelang import tvm
    from ..frontend.tvm_api import tir as ir
    result = tvm.IRModule(mod.functions, attrs=mod.attrs)
    for name, function in mod.functions.items():
        if not isinstance(function, ir.PrimFunc):
            continue
        path = []
        def enter(node):
            path.append(node)
        def leave(node):
            original = path[-1]
            marker = _marker(original, ir)
            replacement = None
            if marker:
                pid, storage = marker
                point = points[pid]
                total, first, size = _barrier(function, path, storage, point, ir)
                decision = dict(point=pid, cta_threads=total, first_thread=first, participants=size,
                                kind='cta' if size == total else 'group')
                if decision not in decisions:
                    decisions.append(decision)
                # MUSA UnifiedBarrier allocates fresh hardware IDs for counted
                # storage_sync calls alongside the kernel's own pipeline barriers.
                args = [] if size == total else [1, size]
                replacement = ir.Evaluate(ir.call_intrin('int32', 'tirx.tvm_storage_sync', 'shared', *args))
            path.pop()
            return replacement
        result.update_func(name, function.with_body(ir.stmt_functor.ir_transform(function.body, enter, leave)))
    return result


@contextmanager
def resolve_collectives(points, backend):
    decisions = []
    selected = {p['id']: p for p in points if p.get('collective')}
    if backend != 'musa' or not selected:
        yield decisions
        return
    import tilelang
    original = tilelang.transform.MergeSharedMemoryAllocations
    def factory(*args, **kwargs):
        transform = original(*args, **kwargs)
        def invoke(mod):
            return transform(_resolve(mod, selected, decisions))
        return invoke
    tilelang.transform.MergeSharedMemoryAllocations = factory
    try:
        yield decisions
    finally:
        tilelang.transform.MergeSharedMemoryAllocations = original
