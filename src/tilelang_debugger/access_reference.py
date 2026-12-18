"""Compare logical access origins against independently supplied loop coordinates."""
from collections import defaultdict


def _vector(v, n):
    return isinstance(v, list) and len(v) == n and all(type(x) is int for x in v)


def compare_accesses(contract, rows, specs):
    if not isinstance(specs, dict):
        raise ValueError('accesses must map point ids to expected requests')
    points = {p['id']: p for p in contract['points'] if p.get('mode') == 'access'}
    if specs.keys() - points.keys():
        raise ValueError('access reference names an unknown access point')
    results = []
    for pid, examples in specs.items():
        p = points[pid]
        if not isinstance(examples, list):
            raise ValueError(f'{pid}: expected a list of requests')
        loc = p.get('callee') or p
        # Access records retain the resolved macro location.
        if isinstance(loc, list):
            loc = loc[-1]
        by_thread = any(isinstance(e, dict) and 'thread' in e for e in examples)
        fields = {'block', 'coordinates', 'ordinals', 'origin', 'count'}
        if by_thread:
            fields.add('thread')

        def key(row):
            context = tuple(row['block']), tuple(row['coordinates']), tuple(row['ordinals'])
            return (*context, row['thread']) if by_thread else context

        expected = {}
        for e in examples:
            if not isinstance(e, dict) or set(e) != fields:
                raise ValueError(f'{pid}: each expected request must have exactly {sorted(fields)}')
            if by_thread and (type(e['thread']) is not int or not 0 <= e['thread'] < p['threads']):
                raise ValueError(f'{pid}: thread must be a linear frontend thread in [0, {p["threads"]})')
            if (not _vector(e['block'], 3) or not _vector(e['coordinates'], p['coordinate_count'])
                    or not _vector(e['ordinals'], p['ordinal_count'])
                    or not _vector(e['origin'], p.get('access', {}).get('rank'))
                    or type(e['count']) is not int or e['count'] < 1):
                raise ValueError(f'{pid}: invalid reference coordinates, origin or count')
            k = key(e)
            origins = expected.setdefault(k, {})
            origin = tuple(e['origin'])
            if origin in origins:
                raise ValueError(f'{pid}: duplicate expected origin for this loop coordinate')
            origins[origin] = e['count']
        observed = defaultdict(list)
        for row in rows:
            if row['launch'] == contract['launch'] and row['point'] == pid:
                observed[key(row)].append(row)
        differences = []
        mismatches = 0
        for k in sorted(expected.keys() | observed.keys()):
            wanted = expected.get(k, {})
            actual = defaultdict(list)
            for row in observed[k]:
                actual[tuple(row['origin'])].append(row)
            if wanted == {origin: len(group) for origin, group in actual.items()}:
                continue
            missing = sum(max(0, count-len(actual.get(origin, ()))) for origin, count in wanted.items())
            extra = sum(max(0, len(group)-wanted.get(origin, 0)) for origin, group in actual.items())
            mismatches += max(missing, extra)
            differences.append(dict(block=list(k[0]), coordinates=list(k[1]), ordinals=list(k[2]),
                expected=[dict(origin=list(o), count=n) for o,n in sorted(wanted.items())],
                actual=[dict(origin=list(o), count=len(group), bounds=sorted({r['status'] for r in group}))
                        for o,group in sorted(actual.items())]))
            if by_thread:
                differences[-1]['thread'] = k[3]
        results.append(dict(point=pid, launch=contract['launch'], source=loc.get('source', p['source_path']),
                            line=loc['line'], expected_requests=sum(sum(o.values()) for o in expected.values()),
                            observed_requests=sum(map(len,observed.values())), matched=not differences,
                            mismatches=mismatches, differences=differences))
    return results



def reference_results(contracts, rows, spec):
    valid = {str(c['launch']) for c in contracts}
    if not isinstance(spec, dict) or not spec or spec.keys() - valid:
        raise ValueError('access reference requires known launch ids')
    checked = []
    for c in contracts:
        lid = str(c['launch'])
        if lid in spec:
            if not spec[lid]:
                raise ValueError(f'launch {lid}: choose at least one access point')
            checked.extend(compare_accesses(c, rows, spec[lid]))
    return checked


def analyze_with_access(capture, numerical, reference, output):
    import json
    from pathlib import Path
    from .analysis import manifest, save
    from .runtime.unified_capture import read
    from .runtime.unified_evidence import verify
    from .unified_analysis import analyze

    capture, output = Path(capture).resolve(), Path(output).resolve()
    if output == capture or capture in output.parents:
        raise ValueError('analysis must be outside capture')
    run = read(capture/'run.json')
    if run.get('schema') != 'source-unified-v3':
        raise ValueError('access references require schema 3')
    evidence = manifest(capture)
    contracts = verify(capture, run['sanitizer'])
    requests = [json.loads(s) for s in (capture/'accesses.jsonl').read_text(encoding='utf-8').splitlines()]
    spec = read(Path(reference))
    checks = reference_results(contracts, requests, spec)
    if numerical:
        result = analyze(capture, numerical, output)
    else:
        output.mkdir(parents=True, exist_ok=False)
        complete = run['status'] == 'passed' and set(run['configured_points']) <= set(run['launched_points'])
        result = dict(schema='unified-analysis-v3', status='completed', run_id=run['run_id'],
                      reference_scope='access', coverage=run['coverage'], capture_complete=complete,
                      matched=complete, launches=[dict(launch=c['launch'], comparisons=[],
                      arguments_outputs_matched=None) for c in contracts])
        save(output/'evidence.json', evidence)
        (output/'elements.jsonl').write_bytes(b'')
    try:
        if manifest(capture) != evidence or read(output/'evidence.json') != evidence:
            raise ValueError('capture changed during access comparison')
        result['access_comparisons'] = checks
        result['matched'] = result['matched'] and all(c['matched'] for c in checks)
        save(output/'access-reference.json', spec)
        lines = ['# Logical access origin comparison', '', f"Matched: {result['matched']}", '']
        for c in checks:
            lines.append(f"Launch {c['launch']}, {c['point']} ({c['source']}:{c['line']}): "
                         f"{c['mismatches']} differing requests out of {c['observed_requests']} observed.")
            for d in c['differences'][:20]:
                thread = f", frontend thread {d['thread']}" if 'thread' in d else ''
                lines.append(f"- Block {d['block']}{thread}, loop {d['coordinates']} (iterations {d['ordinals']}): "
                             f"expected {d['expected']}, observed {d['actual']}")
        if numerical:
            lines.insert(0,(output/'report.md').read_text(encoding='utf-8').replace(
                'Numerical reference matching does not prove index correctness.', 'See the access origin checks below.').replace(
                'Matched:', 'Numerical reference matched:', 1))
        (output/'report.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
        save(output/'analysis.json', result)
    except Exception as exc:
        save(output/'analysis.json',dict(status='failed',error=str(exc)))
        raise
    return result
