R.layouts=(host,p)=>{
 const options=R.el('div',undefined,'compiler-options'),version=R.el('select'),select=R.el('select');
 version.setAttribute('aria-label','布局编译版本');select.setAttribute('aria-label','布局对象');
 R.option(version,'instrumented','Instrumented · 实际插桩');R.option(version,'baseline','Baseline · 未插桩');
 options.append(version,select);host.append(options);const body=R.el('div');host.append(body);
 const compiled=()=>R.model.compiler.find(c=>c.compile===p.compile&&c.mode===version.value)?.layouts;
 const draw=()=>{body.replaceChildren();const data=compiled(),entry=data?.layouts.find(e=>e.id===select.value);
  if(!entry){R.empty(body,'没有采集布局；新采集可使用 --layout。');return;}
  const linked=version.value==='instrumented'&&p.layout_link?.status==='linked'&&p.layout_link.layout_ids[0]===entry.id;
  R.note(body,linked?'已通过 buffer 身份关联到当前观察点。':'当前展示编译实例中的布局；未确认关联到所选源码观察点。');
  R.table(body,[['对象',r=>r.buffer],['类型',r=>r.kind],['Memory',r=>r.scope],['输入形状',r=>r.input_shape],['输出形状',r=>r.output_shape],['来源',r=>r.source]],[entry]);
  body.append(R.el('pre',JSON.stringify({mapping:entry.forward,thread:entry.thread,replicate:entry.replicate,declared_strides:entry.declared_strides,labels:entry.labels,occupancy:entry.occupancy,reason:entry.reason},null,2),'context-json'));
  if(entry.occupancy?.unused_output_coordinates>0)R.note(body,`布局输出坐标空间有 ${entry.occupancy.unused_output_coordinates} 个未使用位置，可辅助检查 padding；不代表最终 shared allocation 的额外字节数。`);
  if(entry.image){const image=R.el('img');image.src=entry.image;image.alt=`${entry.buffer} 原生布局图`;image.className='layout-image';body.append(image);}else R.note(body,`布局图：${entry.plot_status} · ${entry.plot_reason||'映射表达式仍可查看'}`);
  if(linked&&p.accesses.length&&entry.kind==='shared'){
   const request=R.el('select');request.setAttribute('aria-label','布局访问记录');
   p.accesses.forEach((r,i)=>R.option(request,String(i),`#${i} · thread ${r.thread} · visit ${r.visit} · ${JSON.stringify(r.origin)} + ${JSON.stringify(r.extent)}`));body.append(request);
   const detail=R.el('div');body.append(detail);
   const update=()=>{detail.replaceChildren();const i=Number(request.value),r=p.accesses[i],mapped=p.layout_requests?.[i];
    R.note(detail,`请求 ${r.operation} · 条件 ${r.active} · ${r.status} · 循环坐标 ${JSON.stringify(r.coordinates)}`);
    if(!mapped){R.empty(detail,'该访问没有布局映射结果。');return;}
    R.note(detail,`映射状态 ${mapped.status} · 展示 ${mapped.cells.length} / 范围内 ${mapped.in_bounds_elements??'未知'} 个元素 · 排除越界 ${mapped.excluded_elements??'未知'} · 省略 ${mapped.omitted_elements??0}`);
    if(mapped.reason)R.note(detail,mapped.reason);
    if(entry.grid){const wrap=R.el('div',undefined,'table-wrap'),table=R.el('table',undefined,'layout-grid');let row;
     for(const cell of entry.grid){if(cell.logical[1]===0){row=R.el('tr');table.append(row);}const td=R.el('td',cell.storage.join(','));
      td.title=`逻辑 ${cell.logical.join(',')} → 存储 ${cell.storage.join(',')}`;
      if(r.active&&cell.logical.every((n,a)=>n>=r.origin[a]&&n<r.stop[a]))td.className='layout-selected';row.append(td);}
     wrap.append(table);detail.append(wrap);R.note(detail,'上表按逻辑坐标排列，单元格显示存储坐标；蓝色表示本次请求的范围内元素。');}
    R.table(detail,[['逻辑坐标',c=>c.logical],['存储坐标',c=>c.storage]],mapped.cells);
   };request.onchange=update;update();
  }
  R.note(body,'这是 LayoutInference 后的存储映射，不是 GPU 绝对地址、实际访存完成记录或 bank conflict 判定。线程内位置也不代表最终物理寄存器编号。');
 };
 const populate=()=>{select.replaceChildren();const data=compiled();for(const entry of data?.layouts||[])R.option(select,entry.id,`${entry.buffer} · ${entry.kind} · ${entry.id}`);
  if(version.value==='instrumented'&&p.layout_link?.status==='linked')select.value=p.layout_link.layout_ids[0];draw();};
 version.onchange=populate;select.onchange=draw;populate();
};
