// 02 §3、04 §1、07 §5.4。只排列已核验的公开指标。判定按原报告逐期、逐对照保留。
const researchBenchmark=(()=>{
 'use strict'
 const roles=['frozen','same_input']
 const phases=['out_of_time','train_holdout','locked']
 const target=0.200
 const unit=x=>Number.isFinite(x)&&x>=0&&x<=1
 const diff=x=>Number.isFinite(x)&&Math.abs(x)<=1
 const scores=x=>!!x&&unit(x.auc)&&unit(x.ap)
 const usable=x=>x?.verified===true&&x.stop===false
 const training=x=>usable(x)&&x.queries===0&&x.predictions===0
 const tie=x=>x.contrasts.frozen.reference===x.contrasts.same_input.reference
 const gap=contrast=>diff(contrast?.mean_d_auc)?target-contrast.mean_d_auc:null
 const base='yambda_5b'

 // 原跨期摘要只含配对差。专家消融与强树是不同问题，不能充当第三份树证据。
 function historical(x){
   if(!usable(x)||!Array.isArray(x.evidence)||x.evidence.length!==6)return null
   const periods=[]
   for(const anchor of [23,27]){
     const contrasts={}
     for(const role of roles){
       const found=x.evidence.filter(z=>z.week===anchor&&z.factor===role)
       const p=found[0]
       if(found.length!==1||p.candidate!=='joint_E'||p.n_pairs!==3||
         !p.reference||!diff(p.mean_d_auc)||!diff(p.mean_d_ap)||!p.verdict||!p.direction)return null
       contrasts[role]=p
     }
     periods.push({anchor,metrics:null,contrasts})
   }
   return {id:'e',dataset:base,task:'drop_50',contract:'1.1',phase:'out_of_time',
     candidate:'joint_E',seed_count:3,date:x.date,periods,route:'round'}
 }

 // 先按研究评测中含人群、特征和配方的完整比较键分组。即使展示名相同也不并线。
 function history(series,scopeKey){
   return series.flatMap(rows=>{
     if(!rows.length)return []
     const s=rows[0].scope
     if(s.dataset!=='Yambda 5B'||s.split!=='train_holdout'||s.task!=='drop_50')return []
     const key=scopeKey(s)
     if(!rows.every(r=>scopeKey(r.scope)===key)||new Set(rows.map(r=>r.study)).size!==rows.length)return []
     const points=rows.map(r=>{
       const ok=training(r)&&r.ready===true&&r.complete===true&&r.bound===true&&
         !!r.primary&&r.arms[2]===r.primary&&scores(r.scores)
       return {id:r.key,study:r.study,name:r.title,candidate:r.primary,tag:r.tag,number:r.number,
         date:r.date,route:'timeline/'+r.key,decision:'decisions/'+r.key,
         metrics:ok?{auc:r.scores.auc,ap:r.scores.ap}:null,
         fixed:ok&&diff(r.scores.fixedAuc)&&diff(r.scores.fixedAp)?
           {auc:r.scores.fixedAuc,ap:r.scores.fixedAp}:null,
         tree:ok&&r.audited===true&&diff(r.scores.treeAuc)?r.scores.treeAuc:null,
         steps:r.steps,reason:ok?'':r.stop?'已停止':r.verified?'身份或指标待核对':'待整批核验'}
     })
     return [{id:'series-'+s.id,dataset:base,phase:'train_holdout',task:s.task,contract:s.contract,
       name:'五窗 · 第 '+rows[0].number+'–'+rows.at(-1).number+' 轮',weeks:s.anchors,
       seed_count:s.seeds.length,holdout:s.holdout,points,date:points.at(-1).date}]
   })
 }

 // 换窗会变更训练行、步数和可见范围。每种方案独立成组，绝不继承五窗强树。
 function windowStudy(spec,prep,run,means,mechanism){
   const [dataset,layout,weeks]=prep
   if(layout==='capacity'||!run||spec.study!==run.study)return null
   const main=means?.find(x=>x.arm===spec.primary),e=means?.find(x=>x.arm==='joint_E')
   const ok=!spec.exclusion&&training(run)&&!!spec.audit&&scores(main)&&scores(e)&&means.every(scores)&&
     new Set(means.map(x=>x.arm)).size===means.length
   const label=({dense:'连续',disjoint_targets:'错开目标周',recent:'最近',single:'独立末窗',prior:'独立前窗',first:'记录起点'})[layout]||'单独登记'
   const name=label+' · '+weeks.length+' 窗'+(mechanism?' · '+mechanism:'')
   const point={id:spec.key,study:spec.study,name,candidate:spec.primary,tag:main?.tag||spec.primary,
     date:run.date,route:'timeline/window-study/'+spec.key,decision:'decisions/window-study/'+spec.key,
     metrics:ok?{auc:main.auc,ap:main.ap}:null,
     fixed:ok?{auc:main.auc-e.auc,ap:main.ap-e.ap}:null,tree:null,
     steps:ok?run.rows[0].expected_steps:null,arms:ok?means:null,
     reason:ok?'':spec.exclusion?'证据不足，仅保留成本':run.stop?'已停止派发':'待整批核验'}
   return {id:spec.key,dataset,task:spec.task,contract:spec.version,phase:'train_holdout',name,weeks,
     holdout:weeks.at(-1),date:run.date,seed_count:3,points:[point]}
 }

 function assemble(catalog,previous,series,windows,preparations){
   const all=new Map(Object.entries(catalog.datasets).map(([key,name])=>
     [key,{key,name,groups:[],preparations:[]}]))
   for(const entry of preparations){
     if(!all.has(entry.dataset))all.set(entry.dataset,{key:entry.dataset,name:entry.dataset,groups:[],preparations:[]})
     all.get(entry.dataset).preparations.push(entry)
   }
   const entries=[historical(previous),...catalog.reports.map(r=>({...r,id:'report-'+r.evidence})),
     ...series,...windows]
   const seen=new Set()
   for(const r of entries.filter(Boolean)){
     const d=all.get(r.dataset)
     const k=JSON.stringify([r.dataset,r.phase,r.id])
     if(!d||!phases.includes(r.phase)||seen.has(k))throw Error('07 §5.4 基准来源不明或重复')
     seen.add(k)
     d.groups.push(r)
   }
   for(const d of all.values())d.groups.sort((a,b)=>Date.parse(b.date)-Date.parse(a.date))
   return [...all.values()]
 }
 function select(all,parts){
   const [key,phase='out_of_time',group,anchor]=parts
   const d=all.find(r=>r.key===(key??base))
   if(!d||!phases.includes(phase)||parts.length>4)return null
   const options=d.groups.filter(r=>r.phase===phase)
   const chosen=group!==undefined?options.find(r=>r.id===group):
     options.find(r=>!r.points||r.points.some(t=>t.metrics))??options[0]
   if(group!==undefined&&!chosen)return null
   const periods=chosen?.periods||[]
   const period=anchor!==undefined?periods.find(p=>String(p.anchor)===anchor):periods.at(-1)
   if(anchor!==undefined&&!period)return null
   return {d,phase,options,chosen,period}
 }
 // 只给连续且同口径的已登记主候选画线。未完成、未对齐的轮次留白。
 function segments(points,field){
   const chunks=[]
   let run=[]
   for(const [i,t] of points.entries()){
     const val=t.metrics?.[field]
     if(unit(val))run.push({i,val})
     else if(run.length){chunks.push(run);run=[]}
   }
   if(run.length)chunks.push(run)
   return chunks
 }
 return {phases,roles,target,tie,gap,historical,history,windowStudy,assemble,select,segments}
})()
