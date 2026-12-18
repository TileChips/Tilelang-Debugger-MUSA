"""Direct macro observations retain their selected call and lexical context."""
import ast
import unittest

from tilelang_debugger.instrument import Unsupported
from tilelang_debugger.instrumentation.unified import inject
from tilelang_debugger.source_analysis.control_flow import prepare


SOURCE = '''
def build():
    @T.macro
    def update(acc, scale=1):
        for k in T.serial(3):
            acc[k] = acc[k] * scale

    @T.prim_func
    def first(x):
        with T.Kernel(1, threads=32):
            update(x)

    @T.prim_func
    def second(x):
        with T.Kernel(1, threads=32):
            update(x, scale=2)
'''


def line(source, text):
    return next(i for i, value in enumerate(source.splitlines(), 1) if value.strip() == text)


def points(source, call=None):
    point = dict(id='p', line=line(source, 'acc[k] = acc[k] * scale'), when='after',
                 buffer='acc', block=[0,0,0], loops=[dict(line=line(source, 'for k in T.serial(3):'), iteration=2)])
    if call:
        point['macro_call'] = line(source, call)
    return prepare(source, dict(schema=3, source='kernel.py', points=[point]))


class TestMacroPoints(unittest.TestCase):
    def test_specializes_only_selected_call(self):
        pts = points(SOURCE, 'update(x, scale=2)')
        self.assertEqual(pts[0]['scopes'][0]['selection'], {'line':line(SOURCE,'for k in T.serial(3):'), 'iteration':2})
        instrumented = inject(SOURCE, pts)
        compile(instrumented, 'fixture.py', 'exec')
        defs = {f.name:f for f in ast.walk(ast.parse(instrumented)) if isinstance(f, ast.FunctionDef)}
        self.assertNotIn('_observe', ast.unparse(defs['update']))
        self.assertIn('update(x)',ast.unparse(defs['first']))
        self.assertIn('_counter, x, scale=2)', ast.unparse(defs['second']))
        variant = defs[f"__tldbg3_macro_{pts[0]['macro_call']}"]
        self.assertIn('_observe(acc,',ast.unparse(variant))
        self.assertNotIn('_observe(acc,', inject(SOURCE,pts,enabled=False))

    def test_multiple_calls_require_selection(self):
        with self.assertRaisesRegex(Unsupported,'macro_call'):
            points(SOURCE)

    def test_only_bound_call_is_selected(self):
        source = SOURCE.replace('def second(x):','def second(x, update):')
        self.assertEqual(points(source)[0]['macro_call'], line(source,'update(x)'))
        with self.assertRaisesRegex(Unsupported,'macro_call'):
            points(source, 'update(x, scale=2)')


    def test_effectful_default_is_not_repeated(self):
        source = SOURCE.replace('def update(acc, scale=1):', 'def update(acc, scale=compute()):')
        with self.assertRaisesRegex(Unsupported, 'constant defaults'):
            points(source, 'update(x)')

    def test_caller_loop_context_is_forwarded(self):
        source = SOURCE.replace('            update(x, scale=2)', '            for j in T.serial(2):\n                update(x, scale=2)')
        pts = points(source, 'update(x, scale=2)')
        self.assertEqual([s['names'] for s in pts[0]['scopes']], [['j'], ['k']])
        compile(inject(source, pts), 'loop.py', 'exec')

    def test_nested_access_uses_the_inner_statement(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        with TemporaryDirectory() as temp:
            path = Path(temp) / 'inner.py'
            source = '@T.macro\ndef copy_tile(a, b):\n    T.copy(a, b)\n'
            path.write_text(source)
            root = SOURCE.replace('acc[k] = acc[k] * scale', 'copy_tile(acc, acc)')
            call = line(root, 'update(x)')
            spec = dict(id='inner_read', macro_call=call, line=line(root, 'copy_tile(acc, acc)'),
                        when='before', buffer='a', loops=[], block=[0,0,0], mode='access',
                        operation='read', callee=dict(source=str(path), line=3))
            config = dict(schema=3, source=str(path.with_name('kernel.py')), points=[spec])
            pt, = prepare(root, config)
            self.assertEqual(pt['access_spec']['source'], 'a')
            self.assertEqual(pt['access_spec']['destination'], 'b')
            self.assertEqual(pt['callee']['line'], 3)
            config['points'][0]['operation'] = 'write'
            with self.assertRaisesRegex(Unsupported, 'no matching source access'):
                prepare(root, config)
