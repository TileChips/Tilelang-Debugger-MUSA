R.compiler=(host,p)=>{
 if(p.compile===null){R.empty(host,'该点没有关联到已运行的编译实例。');return;}
 const options=R.el('div',undefined,'compiler-options'),version=R.el('select'),stage=R.el('select');
 version.setAttribute('aria-label','编译版本');stage.setAttribute('aria-label','编译阶段');
 R.option(version,'baseline','Baseline · 未插桩');R.option(version,'instrumented','Instrumented · 实际插桩');
 for(const [k,l] of [['provenance','Tile 操作分层归因'],['frontend','前端 IR'],['device','最终设备 IR'],['cuda',R.model.environment.backend==='musa'?'MUSA':'CUDA'],['settings','编译配置']])R.option(stage,k,l);
 options.append(version,stage);host.append(options);const view=R.el('div');host.append(view);
 const draw=()=>{view.replaceChildren();const entry=R.model.compiler.find(c=>c.compile===p.compile&&c.mode===version.value);if(stage.value==='provenance'){R.provenance(view,p,entry?.provenance);return;}view.append(R.el('pre',entry?typeof entry[stage.value]==='string'?entry[stage.value]:JSON.stringify(entry[stage.value],null,2):'未导出'));};
 version.onchange=stage.onchange=draw;draw();R.note(host,`Compile ${p.compile} · 基线与插桩版本的归因分别保存。`);
};
R.init();
