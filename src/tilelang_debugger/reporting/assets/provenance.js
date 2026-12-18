R.provenance=(view,p,data)=>{
 if(!data||data.status!=='captured'){R.note(view,'本次未采集分层归因。运行时添加 --ir-provenance 可保存三个 IR 检查点。');return;}
 const explicit=R.irSelection?.key===p.key,selected=new Set(explicit?R.irSelection.ids:(data.point_links[p.id]?.source_ids||[])),selector=R.el('select'),layer=R.el('select');
 selector.setAttribute('aria-label','源码 tile 操作');layer.setAttribute('aria-label','归因层级');
 for(const op of data.operations)R.option(selector,op.id,`L${op.line} · ${op.kind} · ${op.source}`);
 for(const [key,label] of [['tile','1 · Tile 展开前'],['expanded','2 · LowerTileOp 刚展开后'],['device','3 · 最终设备 IR']])R.option(layer,key,label);
 const preferred=data.operations.find(o=>selected.has(o.id));if(preferred)selector.value=preferred.id;else if(explicit){R.option(selector,'','当前写回没有已确认的操作关联');selector.value='';}
 const controls=R.el('div',undefined,'ir-controls');controls.append(selector,layer);view.append(controls);
 const details=R.el('div');view.append(details);
 const show=()=>{
  details.replaceChildren();const op=data.operations.find(o=>o.id===selector.value);if(!op){R.empty(details,'当前没有选中的关联操作；可用上方列表浏览已有操作，不据此认定它们属于当前写回。');return;}
  const stage=op.stages[layer.value];
  details.append(R.el('p',`${op.id} · ${op.function} · L${op.line} · ${{related:'关联线索',unmapped:'未关联'}[stage.status]||R.status(stage.status)}`,'note'));
  const files=R.el('select');files.setAttribute('aria-label','IR 检查点');
  for(const v of stage.views)R.option(files,v.file,v.file);
  if(stage.views.length>1)details.append(files);
  const content=R.el('div');details.append(content);
  const showFile=()=>{
   content.replaceChildren();const v=stage.views.find(v=>v.file===files.value),doc=data.documents[v?.file];
   if(!doc){R.empty(content,'当前层没有保存完整 IR。');return;}
   const marks=new Map(v.highlights.map(h=>[h.line,h.kind])),meta=new Set(doc.metadata_lines),lines=doc.text.split('\n');
   const bar=R.el('div',undefined,'ir-legend');
   bar.append(R.el('span','蓝色：直接对应区域','ir-key-linked'),R.el('span','琥珀色：最终层关联线索','ir-key-related'));
   const jump=R.el('button','跳到高亮');jump.disabled=!marks.size;bar.append(jump);content.append(bar);
   R.note(content,`${v.file} · 完整 kernel · ${marks.size} 行高亮（行号沿用原始 IR 文件）`);
   if(!marks.size)R.note(content,stage.status==='unmapped'?'当前没有可确认的对应行；下方仍展示完整 kernel。':'已有归因证据尚不能唯一定位到完整 IR 的行，本层暂不高亮。');
   if(doc.location_error)R.note(content,'此 IR 文本格式暂不支持行定位；完整文本仍可阅读。');
   const code=R.el('div',undefined,'ir-code');code.setAttribute('role','region');code.setAttribute('aria-label','完整 kernel IR');code.tabIndex=0;
   lines.forEach((text,i)=>{
    const n=i+1;if(meta.has(n))return;
    const row=R.el('div',undefined,`ir-line${marks.has(n)?' ir-line-'+marks.get(n):''}`);row.dataset.line=n;
    row.append(R.el('span',String(n),'ir-number'),R.el('span',text||' ','ir-text'));code.append(row);
   });content.append(code);
   jump.onclick=()=>{const first=code.querySelector('.ir-line-linked,.ir-line-related');if(first){code.scrollTop=first.offsetTop-80;code.focus({preventScroll:true});}};
   if(meta.size){const fold=R.el('details');fold.append(R.el('summary',`附带 metadata（${meta.size} 行，默认折叠）`),R.el('pre',lines.filter((_,i)=>meta.has(i+1)).join('\n')));content.append(fold);}
  };
  files.onchange=showFile;showFile();
  R.note(details,'最终层高亮是部分来源证据或关联线索，不代表覆盖该操作的全部指令；共享同步与融合节点可能涉及多个操作。');
 };
 selector.onchange=show;layer.onchange=show;show();
 const observations=data.observations.filter(o=>o.point===p.id);
 if(observations.length){const d=R.el('details');d.append(R.el('summary','当前观察点与前驱写入线索'));R.note(d,'按存储对象身份回溯的词法读写线索；保留分支和循环条件，不证明实际执行路径，也不把语句前采集的数据归给后面的操作。');d.append(R.el('pre',JSON.stringify(observations,undefined,2)));view.append(d);}
 for(const reason of data.limitations)R.note(view,reason);
};
