"""Scheduling decisions on physical MP31 device IR. No GPU launch is required."""
import unittest

from tilelang import tvm
from tvm import tirx as ir

from tilelang_debugger.runtime.collective_sync import MARKER, _resolve


def scheduled(*, cross_group=False, tagged=True, early_exit=False, split=64, cta=160):
    shared = ir.decl_buffer((cta,), 'int32', scope='shared', name='tile')
    axis = ir.IterVar(tvm.ir.Range(0, cta), ir.Var('tx', 'int32'), ir.IterVar.ThreadIndex, 'threadIdx.x')
    tx = axis.var
    marker = ir.Evaluate(ir.call_extern('int32', MARKER, 'tile', shared.data))
    consumer = ir.SeqStmt([ir.BufferStore(shared, tx, [tx]), marker])
    producer = ir.BufferStore(shared, tx, [tx]) if cross_group else ir.Evaluate(0)
    region = ir.IfThenElse(tx < split, producer, consumer)
    if tagged:
        region = ir.AttrStmt(tvm.runtime.convert([split, cta - split]), 'kWarpSpecializationScope', 0, region)
    statements = [ir.AllocBuffer(shared)]
    if early_exit:
        statements.append(ir.IfThenElse(tx == 0, ir.Evaluate(ir.call_intrin('int32', 'tirx.ret', 0)), None))
    body = ir.AttrStmt(axis, 'thread_extent', cta, ir.SeqStmt([*statements, region]))
    func = ir.PrimFunc([], body).with_attr('target', tvm.target.Target({'kind':'musa','arch':'mp_31'}))
    return tvm.IRModule({'main': func})


class CollectiveTests(unittest.TestCase):
    def resolve(self, mod):
        decisions = []
        result = _resolve(mod, {'tile': {'id':'tile', 'participants':96}}, decisions)
        return result, decisions

    def test_uses_scheduled_count_and_preserves_application_stores(self):
        result, decisions = self.resolve(scheduled())
        self.assertEqual(decisions, [dict(point='tile', cta_threads=160, first_thread=64,
                                          participants=96, kind='group')])
        syncs, stores = [], []
        def visit(n):
            if isinstance(n, ir.BufferStore):
                stores.append(n)
            if isinstance(n, ir.Call) and getattr(n.op, 'name', '') == 'tirx.tvm_storage_sync':
                syncs.append(n)
        ir.stmt_functor.post_order_visit(result['main'].body, visit)
        self.assertEqual(len(stores), 1)
        call, = syncs
        self.assertEqual(int(call.args[2]), 96)

    def test_cross_group_writes_rejected(self):
        with self.assertRaisesRegex(ValueError, 'ownership across'):
            self.resolve(scheduled(cross_group=True))

    def test_untagged_lane_branch_rejected(self):
        with self.assertRaisesRegex(ValueError, 'lane-dependent'):
            self.resolve(scheduled(tagged=False))

    def test_partial_warp_rejected(self):
        with self.assertRaisesRegex(ValueError, 'complete MUSA warps'):
            self.resolve(scheduled(split=63))

    def test_early_exit_rejected(self):
        with self.assertRaisesRegex(ValueError, 'kernel exit'):
            self.resolve(scheduled(early_exit=True))
