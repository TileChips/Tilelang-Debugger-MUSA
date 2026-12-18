"""Resolve per-point reservations after all frontend buffers are bound."""
from ..budget import allocate, costs
from ..frontend.tvm_api import tir as ir


def bind_quotas(function, points):
    minima = {}
    for p in points:
        if p['block'] == 'all' and any(type(n) is not int for n in p['grid']):
            raise ValueError(f"{p['id']}: automatic reservation needs a known CTA count; specify event_budget")
        if p['bound'] and p['elements'] is None:
            raise ValueError(f"{p['id']}: automatic reservation needs a known region size; specify event_budget")
        ends, per_visit = costs(p)
        minima[p['id']] = ends + per_visit * p.get('expected_visits', 1)
    total = points[0]['budget']
    if sum(minima.values()) > total:
        raise ValueError(f'pre-launch budget insufficient: requested {sum(minima.values())} packets, '
                         f'available {total}, per point {minima} (including end packets)')
    quotas = allocate(minima, {}, total)
    for p in points:
        p['event_budget'] = quotas[p['id']]

    def replace(node):
        if isinstance(node, ir.Call) and getattr(node.op, 'name', '') in ('tir.call_extern', 'tirx.call_extern'):
            if getattr(node.args[0], 'value', '') == '__tldbg_quota':
                return ir.const(points[int(node.args[1])]['event_budget'], 'int32')
        return None

    body = ir.stmt_functor.ir_transform(function.body, None, replace)
    return ir.PrimFunc(function.params, body, function.ret_type, function.buffer_map, function.attrs, function.span)

