"""Compile-scoped three-checkpoint capture; all hooks restored on failure."""
from contextlib import contextmanager
import json

from .regions import mark, collect, strip, tir
from .names import tag_temporaries, tag_buffers, graph
from .frontend import identity
from .device import analyze


def save(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')


def snapshot(directory, name, mod):
    from tilelang import tvm
    (directory / (name + '.json')).write_text(tvm.ir.save_json(mod), encoding='utf-8')
    (directory / (name + '.py')).write_text(mod.script(show_meta=True), encoding='utf-8')


class Capture:
    def __init__(self, directory, sources, points):
        self.directory = directory
        self.copies = []
        self.result = dict(schema='tilelang-provenance-v1', status='collecting', sources=sources,
                           operations=[], checkpoints=[], variables=[], point_links={}, frontend=[])
        for point in points:
            ids = [s['id'] for s in sources if not point.get('callee') and s['line'] <= point['line'] <= s['end_line']]
            self.result['point_links'][point['id']] = dict(source_ids=ids, when=point['when'],
                                                          basis='source_statement_selection')

    def frontend(self, function):
        def visit(node):
            sid = identity(node)
            if sid and isinstance(node, tir.Call):
                self.result['frontend'].append(dict(source_id=sid, ir=str(node)))
        tir.stmt_functor.post_order_visit(function.body, visit)

    def finish(self, device, packet_formats=()):
        snapshot(self.directory, 'device', device)
        self.result['device'] = analyze(device, self.copies, packet_formats)
        self.result['status'] = 'captured'
        self.result['files'] = sorted(p.name for p in self.directory.iterdir() if p.is_file() and p.name != 'manifest.json')
        save(self.directory / 'manifest.json', self.result)


@contextmanager
def capture(directory, function, sources, points, enabled=False, bindings=None):
    if not enabled:
        yield None
        return
    import tilelang
    directory.mkdir()
    state = Capture(directory, sources, points)
    state.frontend(function)
    native_layouts = False
    originals = {name: getattr(tilelang.transform, name) for name in ('LayoutInference', 'LowerTileOp')}
    counts = dict.fromkeys(originals, 0)
    def factory(name):
        def wrapped(*args, **kwargs):
            transform = originals[name](*args, **kwargs)
            def invoke(mod):
                nonlocal native_layouts
                ordinal = counts[name]
                counts[name] += 1
                if name == 'LayoutInference':
                    from tilelang import tvm
                    keys = list(bindings or {})
                    # Native Layout objects depend on canonical internal Vars that
                    # JSON roundtripping does not preserve in the tested TVM builds.
                    # Keep these modules native; object identity and local regions
                    # still provide provenance without serializing them back in.
                    native_layouts = any(n['type'] in {'tl.Layout', 'tl.Fragment'} for n in graph(mod)['nodes'])
                    if native_layouts:
                        data_names = []
                        state.result['identity_strategy'] = 'native_objects_for_declared_layouts'
                    elif keys:
                        packed, data_names = tag_buffers(tvm.runtime.convert([mod, *(bindings[k] for k in keys)]))
                        mod = packed[0]
                        bindings.update(zip(keys, packed[1:]))
                    else:
                        mod, data_names = tag_buffers(mod)
                    state.result.setdefault('data_names', []).extend(data_names)
                    result = transform(mod)
                    label = f'tile-{ordinal}'
                    snapshot(directory, label, result)
                    _, ops = mark(result)
                    state.result['checkpoints'].append(dict(stage='tile', file=label + '.py', operations=ops))
                    return result
                label = f'expanded-{ordinal}'
                def remember(node):
                    if not isinstance(node, tir.Call) or not getattr(node.op, 'name', '').endswith(('.copy', '.tma_copy')) or not identity(node):
                        return
                    buffers = []
                    for argument in list(node.args)[:2]:
                        found = []
                        tir.stmt_functor.post_order_visit(argument, lambda n: found.append(n.buffer.data) if isinstance(n, tir.BufferLoad) else None)
                        if len(found) != 1:
                            return
                        buffers.append(found[0])
                    if len(buffers) == 2:
                        state.copies.append(dict(source_id=identity(node), source=buffers[0], destination=buffers[1]))
                for f in mod.functions.values():
                    if isinstance(f, tir.PrimFunc):
                        tir.stmt_functor.post_order_visit(f.body, remember)
                marked, ops = mark(mod, len(state.result['operations']))
                state.result['operations'].extend(ops)
                result = transform(marked)
                snapshot(directory, label, result)
                state.result['checkpoints'].append(dict(stage='expanded', file=label + '.py', regions=collect(result)))
                try:
                    if native_layouts:
                        result, variables = strip(result), []
                    else:
                        result, variables, _ = tag_temporaries(result)
                    state.result['variables'].extend(variables)
                except ValueError as exc:
                    # Unsupported metadata/binder traversal loses optional carriers,
                    # not the exact checkpoint evidence or the original computation.
                    state.result.setdefault('limitations', []).append(str(exc))
                    result = strip(result)
                return result
            return invoke
        return wrapped
    try:
        for name in originals:
            setattr(tilelang.transform, name, factory(name))
        yield state
        if not all(counts.values()):
            raise RuntimeError('provenance checkpoints not observed; compilation cache must be disabled')
    finally:
        for name, original in originals.items():
            setattr(tilelang.transform, name, original)
