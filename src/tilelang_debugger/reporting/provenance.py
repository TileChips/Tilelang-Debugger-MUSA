"""Project verified compile evidence into per-source-operation IR views."""
import json
from .ir_lines import Index


def load(directory, *, enabled):
    if not enabled:
        return dict(status='not_collected', operations=[], point_links={})
    root = directory / 'provenance'
    m = json.loads((root / 'manifest.json').read_text(encoding='utf-8'))
    snapshots = {c['file']: (root / c['file']).read_text(encoding='utf-8') for c in m['checkpoints']}
    snapshots['device.py'] = (root / 'device.py').read_text(encoding='utf-8')
    indexes = {file: Index(text) for file, text in snapshots.items()}
    operations = []
    for source in m['sources']:
        sid = source['id']
        local = [op for op in m['operations'] if op['source_id'] == sid]
        local_ids = {op['id'] for op in local}
        tokens = {v['prefix'] for v in m['variables'] if v['owner'] in local_ids}
        tile = [dict(ir=op['ir'], file=c['file'], basis='source_span') for c in m['checkpoints'] if c['stage'] == 'tile'
                for op in c['operations'] if op['source_id'] == sid]
        expanded = [dict(ir=r['ir'], file=c['file'], basis='local_lowering_region') for c in m['checkpoints'] if c['stage'] == 'expanded'
                    for r in c['regions'] if r['id'] in local_ids]
        device = [dict(c, basis='operation_private_variable_reference') for c in m['device']['carriers'] if tokens.intersection(c['tokens'])]
        device_status = 'partial' if device else 'unmapped'
        device.extend(r for r in m['device'].get('related', []) if sid in r['source_ids'])
        if device and device_status == 'unmapped': device_status = 'related'
        stages = dict(tile=dict(status='linked' if tile else 'unmapped', fragments=tile),
                                                   expanded=dict(status='linked' if expanded else 'unmapped', fragments=expanded),
                                                   device=dict(status=device_status, fragments=device))
        for stage in ('tile', 'expanded', 'device'):
            views = []
            filenames = ['device.py'] if stage == 'device' else [c['file'] for c in m['checkpoints'] if c['stage'] == stage]
            for file in filenames:
                index = indexes[file]
                exact = index.marked(source_id=sid) if stage == 'tile' else index.marked(region_ids=local_ids) if stage == 'expanded' else set()
                related_lines = set()
                if stage == 'device':
                    related_lines.update(index.references(tokens))
                    for fragment in device:
                        related_lines.update(index.locate(fragment['ir']))
                views.append(dict(file=file, highlights=[dict(line=n, kind='linked') for n in sorted(exact)] +
                                  [dict(line=n, kind='related') for n in sorted(related_lines - exact)]))
            stages[stage]['views'] = views
        operations.append(dict(source, stages=stages))
    limitations = list(m.get('limitations', []))
    for descriptor in sorted({r['descriptor'] for r in m['device'].get('unresolved', []) if r.get('descriptor')}):
        limitations.append(f'TME descriptor {descriptor}: source buffer binding unavailable.')
    return dict(status=m['status'], operations=operations, point_links=m['point_links'],
                observations=m['device']['observations'], limitations=limitations,
                snapshots=snapshots, documents={file: index.document() for file, index in indexes.items()})
