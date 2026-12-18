"""Small standalone result-location report, without compiler or GPU dependencies."""
from html import escape
import json


def render(result):
    def cell(value):
        return escape('—' if value is None else json.dumps(value, ensure_ascii=False) if isinstance(value, (list, dict)) else str(value))
    target = result['target']
    outcome = {'matched': '与 reference 匹配', 'mismatch': '发现 reference 差异', 'nonfinite_found': '发现 NaN / Inf',
               'no_nonfinite_found': '未发现 NaN / Inf（不代表数值正确）', 'empty': '空矩阵，没有可检查元素'}[result['outcome']]
    fields = [('运行', result['run_id']), ('Launch / Compile', f"{target['launch']} / {target['compile']}"),
              ('目标', f"{target['id']} · {target['name']}"), ('返回值选择器', target['output_id']), ('Shape / dtype', f"{target['shape']} / {target['dtype']}"),
              ('检查模式', 'Reference 比较' if result['mode'] == 'reference' else 'NaN / Inf 检查'),
              ('元素数 / 异常数', f"{result['elements']} / {result['anomalies']}"),
              ('atol / rtol', f"{result['atol']} / {result['rtol']}" if result['mode'] == 'reference' else None),
              ('最大绝对 / 相对误差', f"{result['max_abs_error']} / {result['max_relative_error']}" if result['mode'] == 'reference' else None)]
    fields = ''.join(f'<dt>{cell(k)}</dt><dd>{cell(v)}</dd>' for k, v in fields)
    columns = [('coordinates', '矩阵坐标'), ('actual', '实际值'), ('expected', 'Reference'), ('abs_error', '绝对误差'),
               ('relative_error', '相对误差'), ('reason', '原因'), ('actual_bits', '原始位模式')]
    attribution_note = 'CTA 归因尚未执行。'
    if result.get('cta_attribution') == 'analyzed':
        columns.append(('attribution', '写回 CTA'))
        info = result['writeback_coverage']
        attribution_note = f"写回覆盖：{cell(info['coverage'])}。{cell('; '.join(info['reasons']))} 关联的是源码写回请求；多个实例均为候选，不推断最终写入顺序或数值错误根因。"
    def value(row, key):
        if key != 'attribution': return cell(row[key])
        item = row[key]
        title = f"{item['status']} · CTA {item['ctas']} · {len(item['candidates'])} 条请求"
        return f'<details><summary>{cell(title)}</summary><pre>{escape(json.dumps(item, ensure_ascii=False, indent=2))}</pre></details>'
    head = ''.join(f'<th>{label}</th>' for _, label in columns)
    rows = ''.join('<tr>' + ''.join(f'<td>{value(row, key)}</td>' for key, _ in columns) + '</tr>' for row in result['preview'])
    if not rows:
        rows = f'<tr><td colspan="{len(columns)}">没有检出的异常位置。</td></tr>'
    return f'''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>结果矩阵错误位置</title><style>
body{{font:15px/1.6 system-ui,sans-serif;color:#183047;background:#f4f7fb;margin:0;padding:24px}}main{{max-width:1200px;margin:auto;background:white;padding:24px;border-radius:12px}}
h1{{font-size:26px}}h2{{font-size:18px;color:#265c8c}}dl{{display:grid;grid-template-columns:minmax(130px,200px) minmax(0,1fr);gap:8px}}dt{{color:#5b6e82}}dd{{margin:0;overflow-wrap:anywhere}}
.table{{overflow:auto}}table{{border-collapse:collapse;width:100%;white-space:nowrap}}th,td{{text-align:left;padding:10px;border-bottom:1px solid #dce4ee}}th{{background:#edf3fa}}a{{color:#175fa4}}.note{{background:#edf3fa;padding:12px;border-left:3px solid #4e8fca}}
@media(max-width:600px){{body{{padding:8px}}main{{padding:14px}}dl{{grid-template-columns:1fr}}dd{{margin-bottom:8px}}}}
</style><main><h1>结果矩阵错误位置</h1><h2>{cell(outcome)}</h2><dl>{fields}</dl>
<p class="note">检查的是所选 launch 结束后的完整矩阵快照，与 print 选区独立。坐标为目标矩阵内从零开始的逻辑坐标。原采集完整性：{cell(result['capture_integrity'])}；目标快照完整。{attribution_note}</p>
<p>展示前 {len(result['preview'])} 个异常，共 {result['anomalies']} 个。<a href="errors.jsonl" download>下载全部异常坐标（JSONL）</a> · <a href="location.json" download>分析摘要</a></p>
<div class="table"><table><thead><tr>{head}</tr></thead><tbody>{rows}</tbody></table></div></main></html>'''
