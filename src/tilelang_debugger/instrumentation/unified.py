"""Source-only rewriting from the prepared control-flow model."""
import ast
import copy

from ..source_analysis.normalize import normalized


def inject(source, points, *, enabled=True, ir_provenance=False, _depth=0):
    tree = normalized(source)
    prefix = points[0]['prefix']
    if ir_provenance:
        from ..source_analysis.operations import annotate
        tree, _ = annotate(tree, source, f'{prefix}_operation')
    loop_kinds = {'serial', 'unroll', 'parallel', 'pipeline', 'while'}
    def bindings(p, layer, *, inherited=False):
        coords, ordinals = [], []
        for scope in p['scopes']:
            depth = scope.get('layer', 0)
            if scope['kind'] not in loop_kinds or depth > layer or inherited and depth == layer:
                continue
            if depth < layer:
                coords.extend([f"{prefix}_{p['id']}_c{i}" for i in range(len(coords), len(coords)+len(scope['aliases']))])
                ordinals.append(f"{prefix}_{p['id']}_o{len(ordinals)}")
            else:
                coords.extend(scope['aliases'])
                ordinals.append(scope['ordinal'])
        return coords, ordinals

    def forwarding(p, layer, inherited=False):
        coords, ordinals = bindings(p, layer, inherited=inherited)
        return [counter(p), *coords, *ordinals]

    def statements(text):
        return ast.parse(text).body

    def tuple_code(values):
        return '(' + ','.join(values) + (',' if values else '') + ')'

    def counter(p):
        return f"{prefix}_{p['id']}_counter"

    def end(p):
        return statements(f"{prefix}_finish({p['id']!r}, {counter(p)})")

    class Insert(ast.NodeTransformer):
        def __init__(self):
            self.roots = []
            self.layer = _depth
            self.selected = points if _depth else [p for p in points if 'macro_line' not in p]
            self.macro_calls = {}
            for p in points:
                if 'macro_call' in p and not _depth:
                    self.macro_calls.setdefault(p['macro_call'], []).append(p)

        def visit_Expr(self, node):
            selected = self.macro_calls.get(node.lineno)
            if enabled and selected:
                # prepare() verified the binding and the standalone direct call.
                node.value.func.id = f'{prefix}_macro_{node.lineno}'
                node.value.args[:0] = [ast.parse(v, mode='eval').body for p in selected for v in forwarding(p, 0)]
            inner = []
            for p in self.selected:
                stages = p.get('callee_path', [])
                for index, stage in enumerate(stages):
                    line = stages[index-1]['line'] if index else p['line']
                    if stage['layer'] == self.layer + 1 and line == node.lineno:
                        inner.append(p)
            if enabled and inner:
                ids = ast.parse(repr([p['id'] for p in inner]), mode='eval').body
                hidden = ast.parse(tuple_code([v for p in inner for v in forwarding(p, self.layer)]), mode='eval').body
                call = node.value
                call.args[:0] = [call.func, ast.Constant(value=self.layer+1), ids, hidden]
                call.func = ast.Name(id=f'{prefix}_invoke', ctx=ast.Load())
            return self.generic_visit(node)

        def visit_FunctionDef(self, node):
            if _depth:
                node.name = f'{prefix}_callee'
                node.decorator_list = []
                args = node.args.posonlyargs or node.args.args
                args[:0] = [ast.arg(arg=v) for p in points for v in forwarding(p, self.layer, inherited=True)]
                return self.generic_visit(node)
            if enabled:
                origins = [spec for p in points for spec in p.get('callee_path', [])
                           if spec['source'] == p['source_path'] and spec['definition'] == node.lineno]
                if origins:
                    spec = origins[0]
                    identity = (spec['source'], spec['sha256'], spec['definition'])
                    node.decorator_list.insert(0, ast.parse(f'{prefix}_origin({identity!r})', mode='eval').body)
            calls = [(line, pts) for line, pts in self.macro_calls.items() if pts[0]['macro_line'] == node.lineno]
            if calls:
                definitions = [node]
                if enabled:
                    for line, pts in calls:
                        variant = copy.deepcopy(node)
                        variant.name = f'{prefix}_macro_{line}'
                        args = variant.args.posonlyargs or variant.args.args
                        args[:0] = [ast.arg(arg=v) for p in pts for v in forwarding(p, 1, inherited=True)]
                        saved = self.selected
                        self.selected = pts
                        self.layer = 1
                        definitions.append(self.generic_visit(variant))
                        self.selected = saved
                        self.layer = 0
                return definitions
            # Only wrap the frontend function that owns these lexical roots.
            kernel_lines = {n.lineno for n in node.body for n in ast.walk(n) if isinstance(n, ast.With)}
            own = [p['id'] for p in points if p['kernel_line'] in kernel_lines]
            decorators = [i for i, d in enumerate(node.decorator_list) if ast.unparse(d) == 'T.prim_func' or isinstance(d, ast.Call) and ast.unparse(d.func) == 'T.prim_func']
            if decorators and own:
                for i in decorators:
                    node.decorator_list[i] = ast.Call(func=ast.Name(id=f'{prefix}_building', ctx=ast.Load()), args=[node.decorator_list[i], ast.parse(repr(own), mode='eval').body], keywords=[])
            old = self.roots
            self.roots = []
            node = self.generic_visit(node)
            self.roots = old
            return node

        def visit_With(self, node):
            roots = [p for p in points if p['kernel_line'] == node.lineno]
            old = self.roots
            if roots and enabled:
                self.roots = roots
            node = self.generic_visit(node)
            if roots and enabled:
                node.body[:0] = [n for p in roots for n in statements(f"{counter(p)} = {prefix}_start({p['id']!r})")]
                node.body.extend(n for p in roots for n in end(p))
            self.roots = old
            return node

        def visit_Return(self, node):
            # The fixed frontend decides whether this return is legal. Do not
            # move/evaluate its value: nonempty returns here need a dedicated adapter.
            if self.roots and node.value is not None:
                from ..instrument import Unsupported
                raise Unsupported('value-return inside kernel needs a frontend return adapter')
            return [n for p in self.roots for n in end(p)] + [node] if self.roots else node

        def loop_at(self, line):
            return next((s for p in points for s in p['scopes'] if s['kind'] in loop_kinds
                         and s['line'] == line and s.get('layer', 0) == self.layer
                         and (self.layer == 0 or p in self.selected)), None)

        def visit_For(self, node):
            node = self.generic_visit(node)
            s = self.loop_at(node.lineno)
            if not s or not enabled:
                return node
            prelude = []
            # Consume the analyzer's evaluation plan. The frontend adapter
            # decides binding semantics from the actual object, not AST names.
            for argument in s['arguments']:
                i, name = argument['index'], argument['binding']
                original = node.iter.args[i] if argument['slot'] == 'positional' else node.iter.keywords[i].value
                if ast.unparse(original) != argument['expression']:
                    raise ValueError('loop argument differs from source evaluation plan')
                value = ast.Call(func=ast.Name(id=f'{prefix}_reference', ctx=ast.Load()), args=[original], keywords=[])
                prelude.append(ast.Assign(targets=[ast.Name(id=name, ctx=ast.Store())], value=value))
                if argument['slot'] == 'positional':
                    node.iter.args[i] = ast.Name(id=name, ctx=ast.Load())
                else:
                    node.iter.keywords[i].value = ast.Name(id=name, ctx=ast.Load())
            node.body[:0] = [n for alias, original in zip(s['aliases'], s['names']) for n in statements(f'{alias} = {prefix}_reference({original})')]
            return prelude + [node]

        def visit_If(self, node):
            self.generic_visit(node)
            if not enabled or not node.orelse:
                return node
            ids = [p['id'] for p in self.roots if 'writeback' in p and any(
                s['kind'] == 'branch' and s['line'] == node.lineno for s in p['scopes'])]
            if ids:
                for arm, body in [(1, node.body), (0, node.orelse)]:
                    body[:0] = statements(f"{prefix}_branch_arm({ids!r}, {node.lineno}, {arm})")
            return node

        def visit_While(self, node):
            node = self.generic_visit(node)
            s = self.loop_at(node.lineno)
            if not s or not enabled:
                return node
            name = s['ordinal'].removesuffix('[0]')
            before = statements(f'{name} = {prefix}_ordinal()')
            node.body[:0] = statements(f'{name}[0] = {name}[0] + 1')
            return before + [node]

        def visit(self, node):
            out = super().visit(node)
            if isinstance(node, ast.stmt):
                matching = [p for p in self.selected if
                            (p.get('callee', {}).get('layer') == _depth and p['callee']['line'] == node.lineno
                             if _depth else not p.get('callee') and p['line'] == node.lineno)]
                if matching and enabled:
                    def capture(p):
                        c, o = bindings(p, self.layer)
                        coords, ordinals = tuple_code(c), tuple_code(o)
                        if p.get('mode') == 'access':
                            spec = p['access_spec']
                            other = spec['destination' if spec.get('side') == 0 else 'source'] if spec['kind'] == 'copy' else 'None'
                            return statements(f"{prefix}_observe_access({spec['expression']}, {other}, {spec['predicate']}, {p['id']!r}, {counter(p)}, {coords}, {ordinals})")
                        return statements(f"{prefix}_observe({p['buffer']}, {p['id']!r}, {counter(p)}, {coords}, {ordinals})")
                    body = out if isinstance(out, list) else [out]
                    return [n for p in matching if p['when'] == 'before' for n in capture(p)] + body + [n for p in matching if p['when'] == 'after' for n in capture(p)]
            return out

    tree = Insert().visit(tree)
    pos = int(bool(tree.body and isinstance(tree.body[0], ast.Expr) and isinstance(tree.body[0].value, ast.Constant) and isinstance(tree.body[0].value.value, str)))
    while pos < len(tree.body) and isinstance(tree.body[pos], ast.ImportFrom) and tree.body[pos].module == '__future__':
        pos += 1
    tree.body.insert(pos, ast.ImportFrom(module='tilelang_debugger.emitters.unified', names=[ast.alias(name=n, asname=f'{prefix}_{n}') for n in ('start', 'finish', 'observe', 'ordinal', 'iteration')], level=0))
    tree.body.insert(pos, ast.ImportFrom(module='tilelang_debugger.frontend.bindings', names=[ast.alias(name='reference', asname=f'{prefix}_reference')], level=0))
    if any(p.get('mode') == 'access' for p in points):
        tree.body.insert(pos, ast.ImportFrom(module='tilelang_debugger.emitters.access', names=[ast.alias(name='observe_access', asname=f'{prefix}_observe_access')], level=0))
    tree.body.insert(pos, ast.ImportFrom(module='tilelang_debugger.runtime.builds', names=[ast.alias(name=n, asname=f'{prefix}_{n}') for n in ('building', 'branch_arm')], level=0))
    if any(p.get('callee') for p in points):
        tree.body.insert(pos, ast.ImportFrom(module='tilelang_debugger.runtime.macro_call',
                             names=[ast.alias(name=n,asname=f'{prefix}_{n}') for n in ('invoke','origin')],level=0))
    if ir_provenance:
        tree.body.insert(pos, ast.ImportFrom(module='tilelang_debugger.compiler_analysis.provenance.frontend', names=[ast.alias(name='operation', asname=f'{prefix}_operation')], level=0))
    return ast.unparse(ast.fix_missing_locations(tree)) + '\n'
