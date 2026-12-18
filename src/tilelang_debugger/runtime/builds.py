"""Frontend construction identities, scoped to one capture worker."""
from contextlib import contextmanager
import copy

from .. import capture_state

_context = None


@contextmanager
def session(points, instrumented):
    global _context
    if _context is not None:
        raise RuntimeError('nested build registry')
    context = dict(points=points, instrumented=instrumented, builds={}, buffers={})
    _context = context
    try:
        yield context
    finally:
        _context = None


def branch_arm(ids, line, arm):
    # Runs during PrimFunc construction, with no device instruction or predicate evaluation.
    for pid in ids:
        seen = capture_state._active[pid].setdefault('frontend_branch_arms', {})
        key = str(line)
        seen[key] = seen.get(key, 0) | (1 << arm)


def building(decorator, ids):
    def decorate(function):
        if _context is None:
            raise RuntimeError('instrumented source requires a capture build session')
        points = [copy.deepcopy(p) for p in _context['points'] if p['id'] in ids]
        bindings = {}
        if _context['instrumented']:
            if capture_state._active is not None:
                raise RuntimeError('nested frontend capture')
            capture_state._active = {p['id']: p for p in points}
            capture_state._buffers = {}
            try:
                result = decorator(function)
                bindings = capture_state.buffer_bindings()
                if any(not p.get('root_built') for p in points):
                    raise RuntimeError('selected lexical kernel root was not built')
            finally:
                capture_state._active = None
                capture_state._buffers = None
        else:
            result = decorator(function)
        if _context['instrumented']:
            from ..budget import automatic
            if automatic(points):
                from .budget_binding import bind_quotas
                result = bind_quotas(result, points)
        build_id = len(_context['builds'])
        # A frontend metadata attribute survives normal jit symbol rewriting;
        # it adds no instruction and is never interpreted from lowered IR.
        result = result.with_attr('tldbg_build_id', build_id)
        _context['builds'][build_id] = copy.deepcopy(points)
        _context['buffers'][build_id] = bindings
        return result
    return decorate
