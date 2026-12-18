// Saved output diagnosis is independent of intermediate point filters.
R.resultLabel=s=>({matched:'与 reference 匹配',mismatch:'发现 reference 差异',nonfinite_found:'发现 NaN / Inf',no_nonfinite_found:'未发现 NaN / Inf（不代表数值正确）',empty:'空矩阵',unique_cta:'唯一 CTA',multiple_ctas:'多个 CTA',atomic_contributors:'Atomic 贡献者',incomplete:'不完整',no_observed_writer:'未观察到写入',not_collected:'未采集',not_analyzed:'未分析'})[s]||R.status(s);
R.jumpWriteback=(candidate,tab)=>{
 const p=R.model.points.find(p=>p.key===candidate.point_key);if(!p)return;
 document.getElementById('launch-filter').value=String(p.launch);
 document.getElementById('point-search').value='';
 R.select(p);R.filters={block:R.show(candidate.block)};
 R.irSelection={key:p.key,ids:candidate.ir_source_ids};
 R.tab=tab;R.renderDetail();
 document.getElementById('workspace').scrollIntoView({behavior:'smooth',block:'start'});
};
R.results=()=>{
 const host=document.getElementById('results'),entries=R.model.locations||[];host.replaceChildren();
 host.append(R.el('h2','结果矩阵诊断'));
 if(!entries.length){R.note(host,'未关联结果矩阵诊断。先运行 locate，再通过 report --location <结果目录> 接入；可重复指定多个目录。');return;}
 const label=R.el('label','矩阵 / Launch '),select=R.el('select');select.id='result-selector';
 entries.forEach(e=>{const r=e.result,t=r.target;R.option(select,e.id,`#${Number(e.id)+1} · Launch ${t.launch} · ${t.name} (${t.id}) · ${R.resultLabel(r.outcome)}`);});label.append(select);host.append(label);
 const detail=R.el('div');host.append(detail);
 const draw=()=>{
  detail.replaceChildren();const entry=entries.find(e=>e.id===select.value),r=entry.result,t=r.target;
  const anomalyClass=r.anomalies>0?'result-anomaly':'';
  const stats=R.el('div',undefined,'stats');for(const [text,cls] of [
   [R.resultLabel(r.outcome),anomalyClass],
   [`Shape ${R.show(t.shape)} · ${t.dtype}`,''],
   [`${r.anomalies} / ${r.elements} 个异常元素`,anomalyClass],
   [`写回覆盖：${r.writeback_coverage?R.status(r.writeback_coverage.coverage):'未采集'}`,r.writeback_coverage&&r.writeback_coverage.coverage!=='complete'?'result-warning':'']
  ])stats.append(R.el('span',text,`stat ${cls}`));detail.append(stats);
  const fold=R.el('details');fold.id='result-comparison';
  fold.append(R.el('summary',`${r.mode==='reference'?'Reference 对比明细':'数值检查明细'}与 CTA 归因 · ${r.anomalies} 个异常`,anomalyClass));
  R.resultExpanded??={};fold.open=R.resultExpanded[entry.id]||false;
  fold.ontoggle=()=>{R.resultExpanded[entry.id]=fold.open;};detail.append(fold);
  R.note(fold,`检查完整结果快照；${r.mode==='reference'?`与保存的 reference 比较，atol=${r.atol}，rtol=${r.rtol}`:'未提供 reference，只检查 NaN / Inf'}。采集状态：${R.status(r.capture_integrity)}。源码写回请求关联不代表数值错误根因，日志顺序不代表最后写入顺序。${(r.writeback_coverage?.reasons||[]).join('；')}`);
  const downloads=R.el('div',undefined,'result-links');for(const [file,title] of [['errors.jsonl','全部异常及归因（JSONL）'],['location.json','诊断摘要'],['report.html','独立诊断报告']]){const a=R.el('a',title);a.href=`${entry.evidence}/${file}`;downloads.append(a);}fold.append(downloads);
  if(!r.preview.length){R.empty(fold,r.outcome==='empty'?'结果矩阵为空。':'没有检出的异常元素。');return;}
  R.note(fold,`预览前 ${r.preview.length} 个异常，共 ${r.anomalies} 个；完整列表见 JSONL。点击一行查看候选写回。`);
  const wrap=R.table(fold,[['矩阵坐标',e=>e.coordinates],['实际值',e=>e.actual],['Reference',e=>e.expected],['绝对误差',e=>e.abs_error],['原因',e=>e.reason],['写回结论',e=>R.resultLabel(e.attribution?.status||'not_analyzed')],['CTA',e=>e.attribution?.ctas]],r.preview);
  wrap.classList.add('result-errors');const writes=R.el('div');writes.id='result-writebacks';fold.append(writes);
  const choose=(error,index)=>{
   wrap.querySelectorAll('tbody tr').forEach((row,i)=>row.classList.toggle('selected-result',i===index));
   writes.replaceChildren();writes.append(R.el('h3',`元素 ${R.show(error.coordinates)} 的候选写回`));
   const a=error.attribution;
   if(!a){R.note(writes,'此结果未执行 CTA 归因；采集时配置 writebacks 可记录目标写回。');return;}
   R.note(writes,`${R.resultLabel(a.status)} · 覆盖：${R.status(a.coverage)}。${(a.reasons||[]).join('；')} ${a.candidates.length} 条前端线程请求，同一区域的多条请求不等于多次物理复制。`);
   if(!a.candidates.length){R.empty(writes,'没有可展示的候选写回；不据此推断错误原因。');return;}
   let page=0;const rows=R.el('div');writes.append(rows);
   const show=()=>{
    rows.replaceChildren();const slice=a.candidates.slice(page*50,(page+1)*50);
    const table=R.table(rows,[['CTA',c=>c.block],['源码',c=>`L${c.line} · ${c.point}`],['线程',c=>c.thread],['Visit',c=>c.visit],['循环坐标',c=>c.coordinates],['迭代序号',c=>c.ordinals],['写回起点',c=>c.origin],['区域大小',c=>c.extent]],slice);
    table.querySelector('thead tr').append(R.el('th','关联视图'));
    table.querySelectorAll('tbody tr').forEach((tr,i)=>{const c=slice[i],td=R.el('td');for(const [tab,title] of [['accesses','源码 / 访问'],['compiler','IR / 设备源码']]){const b=R.el('button',title);b.disabled=!c.point_key;b.onclick=()=>R.jumpWriteback(c,tab);td.append(b);}tr.append(td);});
    const bar=R.el('div',undefined,'pager');for(const [title,step] of [['上一页',-1],['下一页',1]]){const b=R.el('button',title);b.disabled=page+step<0||(page+step)*50>=a.candidates.length;b.onclick=()=>{page+=step;show();};bar.append(b);}bar.append(R.el('span',`${page+1} / ${Math.ceil(a.candidates.length/50)} 页`));rows.append(bar);
   };show();
  };
  wrap.querySelectorAll('tbody tr').forEach((row,i)=>{row.tabIndex=0;row.onclick=()=>choose(r.preview[i],i);row.onkeydown=e=>{if(e.key==='Enter'||e.key===' '){e.preventDefault();choose(r.preview[i],i);}};});
  choose(r.preview[0],0);
 };select.onchange=draw;draw();
};
