"""Source scope adapters for the version-three observation engine."""
import ast
import copy
import re
import textwrap
from pathlib import Path

from .normalize import normalized
from .bindings import call_arguments
from ..instrument import Unsupported, digest

LOOPS = {'range': 'serial', 'T.serial': 'serial', 'T.Serial': 'serial',
         'T.unroll': 'unroll', 'T.Unroll': 'unroll', 'T.Parallel': 'parallel',
         'T.Pipelined': 'pipeline'}


def called(node):
    return ast.unparse(node.func) if isinstance(node, ast.Call) else ''


def loop(node, prefix):
    sid = f'L{node.lineno}'
    if isinstance(node, ast.While):
        return dict(kind='while', line=node.lineno, id=sid, names=[],
                    aliases=[f'{prefix}_{sid}_ordinal[0]'], ordinal=f'{prefix}_{sid}_ordinal[0]')
    name = called(node.iter)
    if name not in LOOPS:
        raise Unsupported(f'unknown loop adapter: {name}')
    kind = LOOPS[name]
    if kind == 'pipeline':
        manual = node.iter.args[3:] + [k.value for k in node.iter.keywords if k.arg in {'order', 'stage', 'sync', 'group'}]
        if any(not isinstance(a, ast.Constant) or a.value is not None for a in manual):
            raise Unsupported('manual Pipelined schedule arrays need a statement-schedule adapter; automatic num_stages is supported')
    names = [node.target.id] if isinstance(node.target, ast.Name) else [n.id for n in node.target.elts] if isinstance(node.target, ast.Tuple) and all(isinstance(n, ast.Name) for n in node.target.elts) else []
    if not names or kind != 'parallel' and len(names) != 1:
        raise Unsupported('unsupported loop binding')
    if node.orelse:
        raise Unsupported('loop else requires a frontend adapter')
    args = node.iter.args
    if any(k.arg is None for k in node.iter.keywords):
        raise Unsupported('expanded loop keyword arguments need an explicit signature')
    if any(isinstance(a, ast.Starred) for a in args):
        raise Unsupported('expanded loop arguments require an explicit signature')
    arguments = call_arguments(node.iter, f'{prefix}_{sid}')
    references = {(a['slot'], a['index']): a['binding'] for a in arguments}
    if kind == 'parallel':
        if len(args) != len(names):
            raise Unsupported('Parallel arity differs')
        start, step = '0', '1'
    else:
        parameters = ['start', 'stop', 'num_stages', 'order', 'stage', 'sync', 'group'] if kind == 'pipeline' else ['start', 'stop', 'step']
        if len(args) > len(parameters) or name == 'range' and node.iter.keywords:
            raise Unsupported('invalid loop signature')
        supplied = {parameters[i]: references['positional', i] for i in range(len(args))}
        for i, keyword in enumerate(node.iter.keywords):
            if keyword.arg in supplied:
                raise Unsupported('duplicate loop argument')
            supplied[keyword.arg] = references['keyword', i]
        if 'start' not in supplied:
            raise Unsupported('loop needs start')
        start, stop = supplied['start'], supplied.get('stop', 'None')
        step = supplied.get('step', 'None') if kind != 'pipeline' else '1'
    aliases = [f'{prefix}_{sid}_c{i}' for i in range(len(names))]
    ordinal = '0' if kind == 'parallel' else f'{prefix}_iteration({aliases[0]}, {start}, {stop}, {step})'
    return dict(kind=kind, line=node.lineno, id=sid, names=names, aliases=aliases,
                ordinal=ordinal, call=name, start=start, step=step, arguments=arguments)


def _path(statement, parents):
    chain = []
    child = statement
    while child in parents:
        parent = parents[child]
        if isinstance(parent, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            return parent, list(reversed(chain))
        chain.append((parent, child))
        child = parent
    return None, list(reversed(chain))


def _kernel(node):
    return isinstance(node, ast.With) and len(node.items) == 1 and called(node.items[0].context_expr) == 'T.Kernel'


def _binds(scope, name):
    # Python lexical binding, excluding bodies of nested definitions.
    pending = list(ast.iter_child_nodes(scope))
    while pending:
        n = pending.pop()
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            if n.name == name:
                yield n
        elif isinstance(n, ast.Lambda):
            continue
        else:
            if ((isinstance(n, ast.Name) and isinstance(n.ctx, (ast.Store, ast.Del)) and n.id == name)
                    or (isinstance(n, ast.arg) and n.arg == name)
                    or (isinstance(n, ast.alias) and (n.asname or n.name.split('.')[0]) == name)):
                yield n
            pending.extend(ast.iter_child_nodes(n))


def _macro_path(tree, macro, parents, point):
    """Resolve a direct, lexically bound T.macro call in a prim_func."""
    if not isinstance(macro, ast.FunctionDef) or not any(ast.unparse(d) == 'T.macro' for d in macro.decorator_list):
        raise Unsupported('observation needs one enclosing T.Kernel or a directly called T.macro')
    if (len(macro.decorator_list) != 1
            or any(not isinstance(default, ast.Constant)
                   for default in [*macro.args.defaults, *macro.args.kw_defaults] if default is not None)
            or any(arg.annotation is not None for arg in [*macro.args.posonlyargs, *macro.args.args, *macro.args.kwonlyargs])
            or macro.returns is not None or macro.args.vararg or macro.args.kwarg):
        raise Unsupported('specializing a macro requires plain parameters and constant defaults')
    candidates = []
    for stmt in ast.walk(tree):
        if not isinstance(stmt, ast.Expr) or called(stmt.value) != macro.name:
            continue
        fn, chain = _path(stmt, parents)
        if not isinstance(fn, ast.FunctionDef) or not any(ast.unparse(d) == 'T.prim_func' for d in fn.decorator_list):
            continue
        if sum(_kernel(n) for n, _ in chain) != 1:
            continue
        scope = fn
        while scope is not None:
            if isinstance(scope, (ast.Module, ast.FunctionDef, ast.ClassDef, ast.AsyncFunctionDef)):
                bindings = list(_binds(scope, macro.name))
                if bindings:
                    if bindings == [macro]:
                        candidates.append((stmt, chain))
                    break
            scope = parents.get(scope)
    selected = point.get('macro_call')
    if selected is not None:
        candidates = [(stmt, chain) for stmt, chain in candidates if stmt.lineno == selected]
    if len(candidates) != 1:
        raise Unsupported(f'{macro.name}: select one direct kernel call using macro_call (source line)')
    stmt, chain = candidates[0]
    if sum(isinstance(n, ast.stmt) and n.lineno == stmt.lineno for n in ast.walk(tree)) != 1:
        raise Unsupported('select an unambiguous standalone macro call line')
    point.update(macro_line=macro.lineno, macro_call=stmt.lineno)
    return chain


def _scopes(chain, prefix, layer):
    scopes = []
    for node, child in chain:
        if isinstance(node, (ast.For, ast.While)):
            scopes.append(loop(node, prefix))
        elif isinstance(node, ast.If):
            scopes.append(dict(kind='branch', line=node.lineno, arm=int(child in node.body), condition=ast.unparse(node.test)))
        elif isinstance(node, ast.With):
            if len(node.items) != 1 or called(node.items[0].context_expr) not in {'T.ws', 'T.WarpSpecialize'}:
                raise Unsupported('unknown enclosing context adapter')
            args = node.items[0].context_expr.args
            if not args or any(not isinstance(a, ast.Constant) or type(a.value) is not int or a.value < 0 for a in args):
                raise Unsupported('Group adapter requires explicit nonnegative group ids')
            scopes.append(dict(kind='group', line=node.lineno, groups=[a.value for a in args], group_size=128,
                               adapter='tilelang-0.1.12/language/warpgroup.py'))
        elif isinstance(node, ast.stmt):
            raise Unsupported(f'unknown enclosing statement: {type(node).__name__}')
    if layer:
        for scope in scopes:
            scope['layer'] = layer
    return scopes


def _callee(spec, caller_path, prefix, layer, snapshots):
    if (not isinstance(spec, dict) or set(spec) != {'source','line'}
            or not isinstance(spec['source'], str) or type(spec['line']) is not int):
        raise Unsupported('callee requires a macro source path and a statement line')
    if snapshots is None:
        path = str((Path(caller_path).parent / spec['source']).resolve())
        source = Path(path).read_text(encoding='utf-8')
    else:
        import posixpath
        path = posixpath.normpath(posixpath.join(posixpath.dirname(caller_path), spec['source']))
        source = snapshots[path]
    tree = normalized(source)
    parents = {c:n for n in ast.walk(tree) for c in ast.iter_child_nodes(n)}
    targets = [n for n in ast.walk(tree) if isinstance(n, ast.stmt) and n.lineno == spec['line']]
    if len(targets) != 1 or not isinstance(targets[0], (ast.Expr, ast.Assign, ast.AugAssign, ast.For, ast.If, ast.While, ast.AnnAssign)):
        raise Unsupported('select one computation in the callee macro')
    fn, chain = _path(targets[0], parents)
    if not isinstance(fn, ast.FunctionDef) or len(fn.decorator_list) != 1 or ast.unparse(fn.decorator_list[0]) != 'T.macro':
        raise Unsupported('callee point must be inside a T.macro')
    if (fn.returns or fn.args.vararg or fn.args.kwarg
            or any(a.annotation for a in [*fn.args.posonlyargs, *fn.args.args, *fn.args.kwonlyargs])
            or any(isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
                   for statement in fn.body for n in ast.walk(statement))):
        raise Unsupported('callee specialization requires plain parameters and a single macro body')
    if any(not isinstance(v, ast.Constant) for v in fn.args.defaults + [v for v in fn.args.kw_defaults if v is not None]):
        raise Unsupported('callee specialization requires literal defaults')
    snippet = textwrap.dedent(''.join(source.splitlines(True)[fn.lineno-1:fn.end_lineno]))
    if any(isinstance(n, ast.Name) and n.id.startswith(prefix) or isinstance(n, ast.arg) and n.arg.startswith(prefix) for n in ast.walk(fn)):
        raise Unsupported('debugger binding collides with a callee binding')
    descriptor = dict(source=str(path), line=spec['line'], definition=fn.lineno,
                           decorator=fn.decorator_list[0].lineno,name=fn.name,layer=layer,
                           sha256=digest(source.encode()),snippet=snippet)
    is_call = isinstance(targets[0], ast.Expr) and isinstance(targets[0].value, ast.Call)
    return descriptor, _scopes(chain, f'{prefix}_inner{layer}', layer), is_call, targets[0]


def prepare(source, config, *, _writeback=False, snapshots=None):
    if 'writebacks' in config and not _writeback:
        from .writebacks import prepare as prepare_writebacks
        return prepare_writebacks(source, config, snapshots=snapshots)
    if config.get('schema') != 3 or set(config) - {'schema', 'source', 'points', 'budget'}:
        raise Unsupported('unified configuration requires schema=3, source, points')
    if not isinstance(config.get('points'), list) or not 1 <= len(config['points']) or (not _writeback and len(config['points']) > 8):
        raise Unsupported('select 1..8 points')
    budget = config.get('budget', 65536)
    if type(budget) is not int or not 1 <= budget <= 65536:
        raise Unsupported('budget must be 1..65536 events per launch')
    tree = normalized(source)
    parents = {c: n for n in ast.walk(tree) for c in ast.iter_child_nodes(n)}
    used = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)}
    used.update(n.arg for n in ast.walk(tree) if isinstance(n, ast.arg))
    used.update(n.name for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.ClassDef)))
    prefix = '__tldbg3'
    while any(n.startswith(prefix) for n in used):
        prefix += '_'
    points, ids = [], set()
    required = {'id', 'line', 'when', 'buffer', 'block', 'loops'}
    for original in config['points']:
        if not isinstance(original, dict) or not required <= original.keys() or original.keys() - required - {'thread', 'region', 'collective', 'mode', 'operation', 'occurrence', 'macro_call', 'callee', 'event_budget', 'expected_visits'}:
            raise Unsupported('invalid unified observation fields')
        p = copy.deepcopy(original)
        if 'event_budget' in p and (type(p['event_budget']) is not int or not 1 <= p['event_budget'] <= budget):
            raise Unsupported('event_budget must be a positive integer within the launch budget')
        if 'expected_visits' in p and (type(p['expected_visits']) is not int or p['expected_visits'] < 1):
            raise Unsupported('expected_visits must be a positive integer')
        if p.get('mode', 'value') not in {'value', 'access'}:
            raise Unsupported('observation mode must be value or access')
        if p.get('mode', 'value') == 'value' and any(k in p for k in ('operation', 'occurrence')):
            raise Unsupported('operation/occurrence apply only to access observations')
        if not isinstance(p['id'], str) or not re.fullmatch(r'[A-Za-z][A-Za-z0-9_]{0,31}', p['id']) or p['id'] in ids:
            raise Unsupported('invalid/duplicate point id')
        ids.add(p['id'])
        if type(p['line']) is not int or p['when'] not in {'before', 'after'}:
            raise Unsupported('invalid source position')
        block = p['block']
        if not (_writeback and block == 'all' and p.get('mode') == 'access') and (not isinstance(block, list) or len(block) != 3 or any(type(v) is not int or v < 0 for v in block)):
            raise Unsupported('block requires three nonnegative integers')
        thread = p.get('thread')
        if thread is not None and not (type(thread) is int and thread >= 0 or isinstance(thread, list) and len(thread) == 3 and all(type(v) is int and v >= 0 for v in thread)):
            raise Unsupported('thread needs linear integer or [x,y,z]')
        try:
            expression = ast.parse(p['buffer'], mode='eval').body
        except (SyntaxError, TypeError) as exc:
            raise Unsupported('invalid observation expression') from exc
        allowed = (ast.Name, ast.Subscript, ast.Tuple, ast.Constant, ast.BinOp, ast.UnaryOp, ast.Load,
                   ast.Add, ast.Sub, ast.Mult, ast.FloorDiv, ast.Mod, ast.USub, ast.UAdd)
        from .expressions import operand
        valid = operand(expression) if p.get('mode') == 'access' else isinstance(expression, (ast.Name, ast.Subscript)) and all(isinstance(n, allowed) for n in ast.walk(expression))
        if not valid:
            raise Unsupported('observe a bound object or element with pure indices')
        if isinstance(expression, ast.Subscript) and (not isinstance(expression.value, ast.Name) or any(isinstance(n, ast.Subscript) for n in ast.walk(expression.slice))):
            raise Unsupported('element indices cannot add memory reads')
        targets = [n for n in ast.walk(tree) if isinstance(n, ast.stmt) and n.lineno == p['line']]
        if len(targets) != 1 or not isinstance(targets[0], (ast.Assign, ast.AnnAssign, ast.AugAssign, ast.Expr, ast.For, ast.While, ast.If)):
            raise Unsupported('select an unambiguous computation statement')
        target = targets[0]
        observation = target
        owner, chain = _path(target, parents)
        kernels = [n for n, _ in chain if _kernel(n)]
        if 'macro_call' in p and (type(p['macro_call']) is not int or p['macro_call'] < 1 or kernels):
            raise Unsupported('macro_call must identify a call line for a macro-body observation')
        body_chain = None
        if not kernels:
            body_chain = chain
            chain = _macro_path(tree, owner, parents, p)
            kernels = [n for n, _ in chain if _kernel(n)]
        if len(kernels) != 1:
            raise Unsupported('observation needs one enclosing T.Kernel')
        kernel = kernels[0]
        scopes = _scopes(chain[next(i for i,(n,_) in enumerate(chain) if n is kernel)+1:], prefix, 0)
        if body_chain is not None:
            scopes += _scopes(body_chain, prefix, 1)
        if 'callee' in p:
            if not isinstance(target, ast.Expr) or not isinstance(target.value, ast.Call):
                raise Unsupported('callee observations need a standalone macro call')
            requests = p['callee'] if isinstance(p['callee'], list) else [p['callee']]
            if not requests:
                raise Unsupported('callee path must contain at least one macro statement')
            path = config['source']
            stages = []
            for layer, request in enumerate(requests, 2 if body_chain is not None else 1):
                stage, extra, is_call, observation = _callee(request, path, prefix, layer, snapshots)
                if len(stages) + 1 < len(requests) and not is_call:
                    raise Unsupported('each intermediate callee path step must be a standalone call')
                stages.append(stage)
                scopes.extend(extra)
                path = stage['source']
            p['callee'] = stages[-1]
            p['callee_path'] = stages
        if p.get('mode') == 'access':
            from .access import select
            p['access_spec'] = select(observation, p)
        loops = [s for s in scopes if s['kind'] in {'serial', 'unroll', 'parallel', 'pipeline', 'while'}]
        seen = set()
        if not isinstance(p['loops'], list):
            raise Unsupported('loops must be a list')
        for selection in p['loops']:
            if not isinstance(selection, dict):
                raise Unsupported('invalid loop selection')
            key = (selection.get('line'), selection.get('layer'))
            if type(key[0]) is not int or ('layer' in selection and type(key[1]) is not int) or key in seen:
                raise Unsupported('invalid/duplicate loop selection')
            matches = [s for s in loops if s['line'] == key[0] and (key[1] is None or s.get('layer', 0) == key[1])]
            if len(matches) != 1:
                raise Unsupported('selected loop must enclose the point')
            scope = matches[0]
            resolved = (scope['line'], scope.get('layer', 0))
            if resolved in seen:
                raise Unsupported('duplicate loop selection')
            seen.add(resolved)
            fields = set(selection) - {'layer'}
            if fields == {'line', 'iteration'} and scope['kind'] != 'parallel':
                if type(selection['iteration']) is not int or selection['iteration'] < 1:
                    raise Unsupported('iteration is positive and one-based')
            elif fields == {'line', 'coordinates'}:
                values = selection['coordinates']
                if not isinstance(values, list) or len(values) != len(scope['aliases']) or any(type(x) is not int for x in values):
                    raise Unsupported('coordinate selection arity differs')
            else:
                raise Unsupported('invalid loop selection')
            scope['selection'] = selection
        coordinate_count = sum(len(s['aliases']) for s in loops)
        if 10 + 2 * (coordinate_count + len(loops)) > 32:
            raise Unsupported('observation identity exceeds printf argument capacity')
        # Transfer targets are explicit metadata; no function-wide early-exit ban.
        transfers = []
        pending = [kernel]
        kernel_nodes = []
        while pending:
            n = pending.pop()
            kernel_nodes.append(n)
            pending.extend(c for c in ast.iter_child_nodes(n) if not isinstance(c, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda, ast.ClassDef)))
        for n in kernel_nodes:
            if not isinstance(n, (ast.Break, ast.Continue, ast.Return)):
                continue
            if isinstance(n, ast.Return):
                # In fixed eager TileLang this returns from Python frontend
                # construction, NOT from the running GPU function.
                if parents.get(n) is not kernel or n is not kernel.body[-1] or n.value is not None:
                    raise Unsupported('conditional/nested/value return exits frontend construction, not GPU execution; only final bare kernel return is supported')
            ancestor = parents.get(n)
            while ancestor is not None and not isinstance(ancestor, (ast.For, ast.While) if not isinstance(n, ast.Return) else (ast.FunctionDef,)):
                ancestor = parents.get(ancestor)
            transfers.append(dict(kind=type(n).__name__.lower(), line=n.lineno, target=getattr(ancestor, 'lineno', None)))
        p.update(schema=3, engine='unified', scopes=scopes, transfers=transfers, kernel_line=kernel.lineno,
                 prefix=prefix, source_path=config['source'], source_sha256=digest(source.encode()),
                 thread=thread, budget=budget, coordinate_count=coordinate_count, ordinal_count=len(loops))
        points.append(p)
    return points
