"""Plan schema-3 packet reservations. A visit is per emitter and selected CTA."""
import json
from math import prod
from pathlib import Path


def shares(points):
    if not points:
        return {}
    total = points[0]['budget']
    fixed = {p['id']: p['event_budget'] for p in points if 'event_budget' in p}
    available = total - sum(fixed.values())
    unassigned = len(points) - len(fixed)
    if available < unassigned:
        raise ValueError(f'point reservations exceed launch budget {total}: {fixed}')
    return {p['id']: fixed[p['id']] if p['id'] in fixed else available // unassigned for p in points}


def automatic(points):
    return any('expected_visits' in p for p in points) and not any('event_budget' in p for p in points)


def allocate(minima, fixed, budget):
    quotas = {pid: fixed.get(pid, minimum) for pid, minimum in minima.items()}
    if any(type(q) is not int or q < 1 for q in quotas.values()):
        raise ValueError('event_budget must be a positive integer')
    spare = max(0, budget - sum(quotas.values()))
    free = [pid for pid in quotas if pid not in fixed]
    for i, pid in enumerate(free):
        quotas[pid] += spare // len(free) + int(i < spare % len(free))
    return quotas


def costs(p):
    domains = prod(p['grid']) if p['block'] == 'all' else 1
    return domains*p['threads'], domains*p.get('emitters', 0)*p['elements']


def describe(p, quota):
    ends, per_visit = costs(p)
    visits = p.get('expected_visits')
    capacity = max(0, quota-ends)//per_visit if per_visit else None
    required = ends + visits*per_visit if visits is not None else None
    if quota < ends or (per_visit and capacity < 1) or (required is not None and required > quota):
        status = 'insufficient'
    elif not p['bound']:
        status = 'inactive'
    elif visits is None:
        status = 'visits_unknown'
    else:
        status = 'fits_estimate'
    return dict(point=p['id'], reserved=quota, end_packets=ends, packets_per_visit=per_visit,
                expected_visits=visits, required=required, capacity=capacity, status=status)


def profile_plan(monitor, profiles):
    """Use matching previously launched shapes to price a new, combined monitor."""
    if monitor.get('writebacks'):
        return writeback_plan(monitor, profiles)
    configs = monitor['points']
    budget = monitor.get('budget', 65536)
    if (monitor.get('schema') != 3 or type(budget) is not int
            or not 1 <= budget <= 65536 or not 1 <= len(configs) <= 8):
        raise ValueError('budget planner needs a schema 3 monitor with 1..8 explicit points')
    wanted = {p['id']:p for p in configs}
    if len(wanted) != len(configs):
        raise ValueError('duplicate monitor point')
    samples = {pid:[] for pid in wanted}
    ignore = {'event_budget','expected_visits'}
    select = lambda p: {k:v for k,v in p.items() if k not in ignore}
    identity = None
    for folder in profiles:
        folder = Path(folder)
        run = json.loads((folder/'run.json').read_text(encoding='utf-8'))
        old = json.loads((folder/'monitor.json').read_text(encoding='utf-8'))
        if run['status'] not in ('passed','partial') or old['source'] != monitor['source']:
            raise ValueError(f'incompatible profile: {folder}')
        source = run['source_sha256']
        if identity is not None and identity != source:
            raise ValueError('profiling captures use different source revisions')
        identity = source
        known = {p['id']:p for p in old['points']}
        for launch in json.loads((folder/'points.json').read_text(encoding='utf-8')):
            for p in launch['points']:
                pid = p['id']
                if pid in wanted and pid in known and select(known[pid]) == select(wanted[pid]) and p['bound']:
                    samples[pid].append(p)
    minima = {}
    for pid, cfg in wanted.items():
        visits = cfg.get('expected_visits', 1)
        if type(visits) is not int or visits < 1 or not samples[pid]:
            raise ValueError(f'{pid}: expected positive visits and a matching active profile')
        minima[pid] = max(e + visits*v for e,v in map(costs,samples[pid]))
    fixed = {pid: cfg['event_budget'] for pid, cfg in wanted.items() if 'event_budget' in cfg}
    quotas = allocate(minima, fixed, budget)
    details = []
    for pid,cfg in wanted.items():
        for sample in samples[pid]:
            point = dict(sample)
            point.pop('expected_visits', None)
            if 'expected_visits' in cfg:
                point['expected_visits'] = cfg['expected_visits']
            details.append(describe(point, quotas[pid]))
    fits = sum(quotas.values()) <= budget and all(r['status'] != 'insufficient' for r in details)
    planned = dict(monitor, points=[dict(cfg,event_budget=quotas[cfg['id']]) for cfg in configs])
    return dict(budget=budget, minimum_packets=sum(minima.values()),
                budget_shortfall=max(0, sum(quotas.values()) - budget), fits=fits,
                coverage_estimate=('insufficient' if not fits else 'visits_unknown' if any(
                    r['status'] == 'visits_unknown' for r in details) else 'fits_estimate'), points=details,
                source_sha256=identity, monitor=planned if fits else None)



def writeback_plan(monitor, profiles):
    """Replay the reservation policy on verified source-discovered writes."""
    from .runtime.unified_capture import split_launches
    from .runtime.unified_evidence import verify

    budget = monitor.get('budget', 65536)
    if monitor.get('schema') != 3 or type(budget) is not int or not 1 <= budget <= 65536:
        raise ValueError('writeback preflight needs schema 3 and a budget in [1, 65536]')
    def selection(config):
        return {k: v for k, v in config.items() if k != 'budget'}
    explicit = {p['id']: p for p in monitor['points']}
    results = []
    lower_bound = shortfall = 0
    source = None
    fits = True
    for profile in profiles:
        folder = Path(profile)
        def read(name):
            return json.loads((folder/name).read_text(encoding='utf-8'))
        old, run = read('monitor.json'), read('run.json')
        if (selection(old) != selection(monitor) or run['status'] not in ('passed', 'partial')
                or source is not None and run['source_sha256'] != source):
            raise ValueError(f'{folder}: writeback preflight needs the same source and monitor selection')
        source = run['source_sha256']
        contracts = verify(folder, run['sanitizer'])
        logs = split_launches((folder/'instrumented/stdout.log').read_text(encoding='utf-8'),
                              read('instrumented/execution.json')['launches'])
        if run.get('unlaunched_points'):
            raise ValueError(f"{folder}: missing launch shape for {run['unlaunched_points']}")
        for contract in contracts:
            lid = contract['launch']
            points = []
            for original in contract['points']:
                p = dict(original, budget=budget)
                p.pop('event_budget', None)
                config = explicit.get(p['id'], {})
                if 'event_budget' in config:
                    p['event_budget'] = config['event_budget']
                points.append(p)
            if not points:
                continue
            maxima = {p['id']: 0 for p in points}
            overflow = set()
            for line in logs[lid].splitlines():
                fields = line.split('|')
                if fields[2] == 'E':
                    pid = fields[1]
                    maxima[pid] = max(maxima[pid], int(fields[9]))
                    if int(fields[11]) & 1:
                        overflow.add(pid)
            minima = {}
            for p in points:
                ends, cost = costs(p)
                minima[p['id']] = ends + cost * p.get('expected_visits', 1)
            if automatic(points):
                quotas = allocate(minima, {}, budget)
            else:
                # Fixed quotas and equal sharing must match the next run.
                fixed_total = sum(p.get('event_budget', 0) for p in points)
                free_points = sum('event_budget' not in p for p in points)
                nominal = max(budget, fixed_total + free_points)
                quotas = shares([dict(p, budget=nominal) for p in points])
            launch_need = 0
            for p in points:
                pid = p['id']
                visits = max(maxima[pid], p.get('expected_visits', 0))
                row = describe(dict(p, expected_visits=visits), quotas[pid])
                row.update(launch=lid, profile=str(folder), observed_max_visits=maxima[pid],
                           expected_visits=p.get('expected_visits'), priced_visits=visits)
                if pid in overflow:
                    raise ValueError(f'{folder}, launch {lid}, {pid}: visit counter overflow')
                if row['status'] == 'insufficient':
                    fits = False
                if row['status'] == 'fits_estimate':
                    row['status'] = 'fits_profile'
                results.append(row)
                launch_need += max(row['required'], minima[pid])
            lower_bound = max(lower_bound, launch_need)
            shortfall = max(shortfall, sum(quotas.values())-budget, launch_need-budget)
    if not results:
        raise ValueError('no writeback launch shapes in the supplied profiles')
    fits = fits and not shortfall
    return dict(budget=budget, minimum_packets=lower_bound, budget_shortfall=shortfall, fits=fits,
                coverage_estimate='fits_profile' if fits else 'insufficient', points=results,
                source_sha256=source, monitor=monitor if fits else None)

