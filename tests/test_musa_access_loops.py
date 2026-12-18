import unittest

from tilelang_debugger.frontend.tvm_api import tir as ir
from tilelang_debugger.runtime.access_loops import MARKER, separate


def kernel(case='out'):
    src = ir.decl_buffer((32,), 'float32', name='src')
    dst = ir.decl_buffer((32,), 'float32', name='dst')
    a, b = ir.Var('a', 'handle'), ir.Var('b', 'handle')
    i, j, index = [ir.Var(n, 'int32') for n in ('i', 'j', 'index')]
    lane = ir.Var('lane', 'int32')
    base = lane if case == 'lane' else i
    binding = ir.Bind(index, base * 4 + j)
    probe = ir.AttrStmt(ir.const(0), MARKER, ir.StringImm('read'),
                        ir.Evaluate(ir.call_extern('int32', 'debug_packet', index)))
    output = src if case == 'mutates_input' else dst
    computation = ir.BufferStore(output, src[index], [index])
    body = [binding, probe, computation]
    if case == 'opaque':
        body.append(ir.Evaluate(ir.call_extern('int32', 'unknown_effect', i)))
    if case == 'two_points':
        body.insert(2, probe)
    loop = ir.For(i, 0, 8, ir.ForKind.PARALLEL, ir.For(j, 0, 4, ir.ForKind.PARALLEL, ir.SeqStmt(body)))
    if case == 'outer_guard':
        loop = ir.IfThenElse(lane == 0, loop, None)
    block = ir.SBlock([], [], [], 'tilelang_root', loop)
    root = ir.SBlockRealize([], True, block)
    tx = ir.IterVar((0, 32), lane, ir.IterVar.ThreadIndex, 'threadIdx.x')
    root = ir.For(lane, 0, 32, ir.ForKind.THREAD_BINDING, root, thread_binding=tx)
    return ir.PrimFunc([a, b], root, buffer_map={a: src, b: dst})


class AccessLoopTests(unittest.TestCase):
    def test_probe_and_arithmetic_have_separate_loops(self):
        function, changed = separate(kernel(), [1])
        self.assertTrue(changed)
        roots = []
        ir.stmt_functor.post_order_visit(function.body, lambda n: roots.append(n) if isinstance(n, ir.SBlock) else None)
        probe, compute = roots[0].body.seq
        self.assertIn('debug_packet', probe.script())
        self.assertNotIn('dst[', probe.script())
        self.assertNotIn('debug_packet', compute.script())
        self.assertIn('dst[', compute.script())
        self.assertNotIn(MARKER, function.script())

    def test_unproven_loops_keep_the_inline_probe(self):
        for case in ('mutates_input', 'lane', 'opaque', 'two_points', 'outer_guard'):
            with self.subTest(case=case):
                function, changed = separate(kernel(case), [1])
                self.assertFalse(changed)
                self.assertIn('debug_packet', function.script())
                self.assertNotIn(MARKER, function.script())

    def test_caller_owned_destination_cannot_be_separated(self):
        _, changed = separate(kernel(), [])
        self.assertFalse(changed)

