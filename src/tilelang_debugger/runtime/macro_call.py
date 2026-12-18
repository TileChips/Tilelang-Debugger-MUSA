"""Specialize the actual eagerly bound T.macro while retaining its factory closure."""
import inspect
import linecache
from pathlib import Path

from ..instrument import Unsupported, digest


def origin(identity):
    def mark(macro):
        macro._tldbg_origin = identity
        return macro
    return mark


def invoke(macro, depth, ids, hidden, /, *args, **kwargs):
    import tilelang.language as T
    from ..emitters.unified import active
    from ..instrumentation.unified import inject
    points = [active(pid) for pid in ids]
    specs = [next(s for s in p['callee_path'] if s['layer'] == depth) for p in points]
    spec = specs[0]
    identity = (spec['source'], spec['sha256'], spec['definition'])
    if any((s['source'],s['sha256'],s['definition']) != identity for s in specs):
        raise Unsupported('one call site resolved to different callee definitions')
    func = getattr(macro, 'orig_func', None)
    if func is None or func.__name__ != spec['name']:
        raise Unsupported('selected callee does not match the actual eager T.macro')
    path = Path(func.__code__.co_filename).resolve()
    if (str(path) != spec['source'] or digest(path.read_text(encoding='utf-8').encode()) != spec['sha256']
            or not (getattr(macro, '_tldbg_origin', None) == identity or func.__code__.co_firstlineno == spec['decorator'])):
        raise Unsupported('macro source or definition differs from the configured call path')
    source = '\n' * (spec['definition'] - 1) + spec['snippet']
    code = inject(source, points, _depth=depth)
    filename = f'<tilelang-debugger-macro-{digest(code.encode())}>'
    namespace = func.__globals__.copy()
    namespace.update(inspect.getclosurevars(func).nonlocals)
    linecache.cache[filename] = (len(code), None, code.splitlines(True), filename)
    try:
        exec(compile(code, filename, 'exec'), namespace)
        variant = T.macro(namespace[points[0]['prefix'] + '_callee'])
        return variant(*hidden, *args, **kwargs)
    finally:
        linecache.cache.pop(filename, None)

