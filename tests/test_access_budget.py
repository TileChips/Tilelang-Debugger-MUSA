import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from tilelang_debugger.access_reference import compare_accesses
from tilelang_debugger.budget import allocate, costs, describe, profile_plan, shares


class AccessReferenceTests(unittest.TestCase):
    point = dict(id='read', mode='access', line=230, source_path='gqa.py',
                 coordinate_count=2, ordinal_count=2, threads=32, access={'rank': 1})
    contract = dict(launch=0, points=[point])
    key = dict(block=[0, 1, 0], coordinates=[1, 2], ordinals=[2, 0])

    def compare(self, wanted, actual):
        expected = [dict(self.key, origin=[i], count=n) for i, n in wanted]
        rows = [dict(self.key, point='read', launch=0, origin=[i], status='in_bounds') for i in actual]
        return compare_accesses(self.contract, rows, {'read': expected})[0]

    def test_frontend_thread_swap(self):
        refs = [dict(self.key, thread=t, origin=[t], count=1) for t in (0, 1)]
        good = [dict(self.key, point='read', launch=0, thread=t, origin=[t], status='in_bounds') for t in (0, 1)]
        bad = [dict(r, origin=[1-r['thread']]) for r in good]
        compare = lambda rows, examples: compare_accesses(self.contract, rows, {'read': examples})[0]
        self.assertTrue(compare(good, refs)['matched'])
        differences = compare(bad, refs)['differences']
        self.assertEqual([(d['thread'], d['expected'][0]['origin'], d['actual'][0]['origin'])
                          for d in differences], [(0, [0], [1]), (1, [1], [0])])
        pooled = [{k:v for k,v in e.items() if k != 'thread'} for e in refs]
        self.assertTrue(compare(bad, pooled)['matched'])
        for invalid in ([refs[0], pooled[1]], [dict(refs[0], thread=True)], [dict(refs[0], thread=32)]):
            with self.assertRaises(ValueError):
                compare(good, invalid)

    def test_unordered_multiset(self):
        self.assertTrue(self.compare([(2, 2), (4, 1)], [2, 4, 2])['matched'])

    def test_in_bounds_wrong_row(self):
        result = self.compare([(2, 8)], [18] * 8)
        self.assertEqual((result['line'], result['mismatches']), (230, 8))
        difference, = result['differences']
        self.assertEqual(difference['expected'], [dict(origin=[2], count=8)])
        self.assertEqual(difference['actual'], [dict(origin=[18], count=8, bounds=['in_bounds'])])

    def test_missing_and_unexpected_counts(self):
        self.assertEqual(self.compare([(2, 2)], [])['mismatches'], 2)
        self.assertEqual(self.compare([], [2])['mismatches'], 1)
        self.assertEqual(self.compare([(2, 2)], [2])['mismatches'], 1)

    def test_schema_errors(self):
        for invalid in [dict(origin=[], count=1), dict(origin=[0], count=True)]:
            with self.assertRaises(ValueError):
                compare_accesses(self.contract, [], {'read': [dict(self.key, **invalid)]})
        with self.assertRaises(ValueError):
            self.compare([(2, 1), (2, 1)], [])


class PacketBudgetTests(unittest.TestCase):
    def point(self, pid, elements, emitters=1):
        return dict(id=pid, grid=[3, 1, 1], block=[0, 0, 0], threads=256, bound=True,
                    emitters=emitters, elements=elements, expected_visits=2, budget=65536)

    def test_costs_include_replicas_and_all_ctas(self):
        p = self.point('replicated', 4, 8)
        self.assertEqual(costs(dict(p, block='all')), (768, 96))
        self.assertEqual(describe(p, 319)['status'], 'insufficient')
        self.assertEqual(describe(p, 320)['capacity'], 2)

    def test_legacy_and_fixed(self):
        p = self.point('a', 1)
        self.assertEqual(shares([p, dict(p, id='b')]), {'a': 32768, 'b': 32768})
        self.assertEqual(shares([dict(p, event_budget=100), dict(p, id='b')]), {'a': 100, 'b': 65436})
        with self.assertRaises(ValueError):
            shares([dict(p, event_budget=65537)])
        self.assertEqual(allocate({'a': 2, 'b': 3}, {'a': 1}, 10), {'a': 1, 'b': 9})

    def test_plan_boundary_and_unknown_visits(self):
        points = [self.point('loaded',24576), self.point('max',1), self.point('sum',1)]
        config = dict(schema=3, source='kernel.py', budget=49924, points=[
            dict(id=p['id'], expected_visits=2) for p in points])
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            for name, data in [('run', dict(status='passed', source_sha256='abc')), ('monitor', config),
                               ('points', [dict(launch=0, points=points)])]:
                (folder / (name+'.json')).write_text(json.dumps(data))
            plan = profile_plan(config, [folder])
            self.assertEqual(plan['minimum_packets'], 49924)
            self.assertEqual(plan['coverage_estimate'], 'fits_estimate')
            self.assertFalse(profile_plan(dict(config, budget=49923), [folder])['fits'])
            config['points'][0].pop('expected_visits')
            self.assertEqual(profile_plan(config, [folder])['coverage_estimate'], 'visits_unknown')


    def test_writebacks_use_max_attempts_per_emitter(self):
        point = dict(self.point('write', 1, emitters=2), threads=2)
        point.pop('expected_visits')
        config = dict(schema=3, source='kernel.py', budget=8, points=[],
                      writebacks=[dict(kernel='main', buffer='out')])
        from tilelang_debugger.runtime import unified_evidence
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            (folder / 'instrumented').mkdir()
            for name, data in [('run', dict(status='passed', source_sha256='abc', sanitizer=None)),
                               ('monitor', config), ('instrumented/execution', dict(launches=[dict(launch=0, compile=0)]))]:
                (folder / (name+'.json')).write_text(json.dumps(data))
            lines = ['TLHOST3|0|B|0|Z', 'TLDBG3|write|E|0|0|0|0|0|0|3|3|0|0|Z',
                     'TLDBG3|write|E|0|0|0|1|0|0|1|1|0|0|Z', 'TLHOST3|0|E|0|Z']
            (folder/'instrumented/stdout.log').write_text('\n'.join(lines)+'\n')
            contract = dict(launch=0, points=[point])
            with patch.object(unified_evidence, 'verify', return_value=[contract]):
                result = profile_plan(config, [folder])
                self.assertEqual(result['coverage_estimate'], 'fits_profile')
                self.assertEqual(result['points'][0]['observed_max_visits'], 3)
                self.assertFalse(profile_plan(dict(config, budget=7), [folder])['fits'])
                with self.assertRaises(ValueError):
                    profile_plan(dict(config, writebacks=[dict(kernel='main',buffer='other')]), [folder])
