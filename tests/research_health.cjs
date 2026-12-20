// 04 §4、07 §5.4。只给纯统计函数传入虚构标量，不写发布目录，也不启动任何模型。
'use strict'
const {test}=require('node:test')
const assert=require('node:assert/strict')
const fs=require('node:fs'),vm=require('node:vm'),path=require('node:path')
const js=fs.readFileSync(path.resolve(__dirname,'../doc/research/health.js'),'utf8')
const h=vm.runInNewContext(js+';researchHealth',Object.create(null))
const families=[['signal','信号','',[1,2,3,4,5,6,7,8,9,10]],['other','另一方向','',[13,14]]]
const policy={window:5,share:.8,wins:0,findings:0}
const scope={dataset:'fixture',version:'one',task:'task',contract:'1.5',inputs:'base',population:'frozen',
 anchors:[11,13,15],holdout:15,protocol:'same',split:'train_holdout',seeds:[17,29,43],
 fixed:'E',working:'J',fixedConfig:'cfgE',workingConfig:'cfgJ',tree:'g'}
function example(n,variant='mixed'){
 const primary='A'+n,arms=['E','J',primary,'N'],configs={E:'cfgE',J:'cfgJ',N:'cfgN',[primary]:'cfg'+n}
 const scores={E:[.76,.33],J:[.75,.32],N:[.74,.31],
   [primary]:{mixed:[.73,.315],exclude:[.73,.30],support:[.745,.315],win:[.77,.34]}[variant]}
 const rows=arms.flatMap(arm=>scope.seeds.map(seed=>({arm,seed,card_hours:1,receipt:n+'-'+arm+'-'+seed,
   expected_steps:300,state:'settled',exit_code:0,val_auc:scores[arm][0],val_ap:scores[arm][1]})))
 const note={hypothesis:'h'+n,method:'ablation',reviewed:true,test:[[primary,'N']],previous:n>1?['r'+(n-1)]:[],
   repeat:{},action:'pause',stop:{rule:'all_below',reference:'J',within:1}}
 return {scope:{...scope},steps:300,topic:n,key:'r'+n,number:n,study:'study'+n,primary,arms,rows,configs,
   verified:true,stop:false,audited:true,bound:true,decision:'已记录',predictions:0,queries:0,note,
   date:'2026-12-'+String(n).padStart(2,'0')+'T00:00:00Z',treeDelta:[-.01,-.02,-.03]}
}
const many=(n=5,kind='mixed')=>Array.from({length:n},(_,i)=>example(i+1,kind))
function analyze(rows,span=5,threshold=policy){
 const groups=h.assign(rows,families)
 assert.equal(groups.length,1)
 return h.analyze(groups[0],families,threshold,span)
}
test('默认最近五轮。单方向正好八成也触发，修改阈值不影响停止条件',()=>{
 const rows=many(7)
 rows.at(-1).topic=14
 const a=analyze(rows)
 assert.equal(a.ledger.count,60)
 assert.equal(a.risk.signals[0].value,.8)
 assert.equal(a.risk.signals[0].hit,true)
 assert.equal(a.risk.level,'pause')
 assert.equal(analyze(rows,10).rounds.length,7)
 assert.equal(analyze(rows,5,{...policy,share:.81}).risk.fired,2)
 assert.equal(analyze(rows,5,{...policy,window:6}).risk.window.length,6)
})
test('模型无胜出但反证有产出。没有反证或支持时三项同时触发',()=>{
 const a=analyze(many(5,'exclude')),b=analyze(many())
 assert.equal(a.risk.fired,2)
 assert.equal(a.risk.level,'review')
 assert.equal(a.decisions.findings.length,5)
 assert.equal(a.decisions.yieldRate,500/60)
 assert.equal(b.risk.level,'pause')
 assert.equal(b.decisions.yieldRate,0)
 assert.equal(analyze(many(5,'win')).risk.level,'normal')
})
test('一题关联多轮，多个问题引用同一批也只收一份费用',()=>{
 const a=example(1),b=example(2)
 b.topic=1
 const s=analyze([a,b,{...a,also:[1,13]}])
 assert.equal(s.ledger.cardHours,24)
 assert.equal(s.directions[0].questions,1)
 assert.equal(s.directions[0].list.length,2)
 assert.equal(s.directions[1].questions,1)
 assert.equal(s.directions[1].count,0)
 assert.equal(s.directions[0].last,b.date)
 const single=analyze([a,{...a,topic:13}])
 assert.equal(single.directions[0].key,h.unknown)
 assert.equal(single.ledger.count,12)
 assert.throws(()=>analyze([a,{...a,verified:false}]),/冲突/)
 b.rows[0].receipt=a.rows[0].receipt
 assert.throws(()=>h.assign([a,b],families),/重复/)
})
test('登记方向优先，新分类可扩展，映射未知时不能报正常',()=>{
 const rows=many()
 rows[0].topic=51
 const d=analyze(rows)
 assert.equal(d.risk.signals[0].hit,null)
 assert.equal(d.risk.level,null)
 assert.equal(d.risk.unknowns,1)
 assert.equal(d.risk.fired,2)
 const extended=[...families,['future','新增方向','',[51]]]
 const xs=h.assign(rows,extended)[0]
 assert.equal(h.distribution(xs,extended).find(x=>x.key==='future').count,12)
})
test('配置改名不能逃过复查，对照和多种子不能当成无效重训',()=>{
 const [a,b]=many(2,'exclude')
 b.configs[b.primary]=a.configs[a.primary]
 b.note.repeat[b.primary]={because:'unchanged',source:a.key}
 b.note.repeat.N={because:'control',source:a.key}
 const x=analyze([a,b])
 assert.equal(x.ledger.configs,4)
 assert.equal(x.ledger.repeated,12)
 assert.equal(x.ledger.repeatHours,12)
 assert.equal(x.ledger.repeatShare,.5)
 assert.equal(x.billed.filter(v=>v.why==='control').length,9)
 assert.equal(x.billed.filter(v=>v.why==='seed').length,8)
 assert.equal(x.decisions.suspected,3)
 assert.equal(x.decisions.suspectRate,3/24)
 assert.equal(x.decisions.findings.length,1)
 delete b.note.repeat[b.primary]
 const y=analyze([a,b])
 assert.equal(y.decisions.suspected,0)
 assert.equal(y.decisions.measurable,21)
 assert.equal(y.billed.filter(r=>r.why==='unknown').length,3)
 b.note.repeat[b.primary]={because:'evidence',source:a.key}
 assert.equal(analyze([a,b]).billed.filter(t=>t.why==='evidence').length,3)
 b.note.repeat[b.primary]={because:'unchanged',source:a.key}
 b.note.test=[[b.primary,'J']]
 assert.equal(analyze([a,b]).decisions.suspected,0)
})
test('同名配置改变实际参数或步数不能误去重',()=>{
 const a=example(1),b=example(2)
 b.configs.E='different'
 b.rows.filter(x=>x.arm==='N').forEach(x=>x.expected_steps++)
 const v=analyze([a,b])
 assert.equal(v.ledger.repeated,3)
 assert.equal(v.rounds.at(-1).ready,false)
 assert.equal(v.rounds.at(-1).scores.auc,null)
})
test('技术失败有实际成本，保留已结算和重试痕迹，不纳入完整风险窗',()=>{
 const a=example(1),b=example(2)
 a.verified=false;a.stop=true
 Object.assign(a.rows.find(x=>x.arm==='N'),{state:'failed',exit_code:1,card_hours:.25})
 b.note.repeat.N={because:'retry',source:a.key}
 const v=analyze([a,b])
 assert.equal(v.ledger.failed,1)
 assert.equal(v.ledger.success,23)
 assert.equal(v.ledger.cardHours,23.25)
 assert.equal(v.ledger.average,23.25/24)
 assert.equal(v.billed.filter(t=>t.why==='retry').length,1)
 assert.equal(v.risk.window.length,1)
 assert.equal(v.rounds[0].conclusion.status,'technical')
 assert.equal(v.decisions.findings.length,0)
})
test('正在执行的任务不预扣，已结算的不遗漏，不把预留当开工',()=>{
 const rows=many(7)
 for(const r of rows.slice(5)){r.verified=false;r.rows.forEach(t=>{t.state='reserved'})}
 rows[5].rows[0].state='started'
 rows[5].rows[1].state='settled'
 const d=analyze(rows)
 assert.equal(d.history.length,6)
 assert.equal(d.ledger.count,49)
 assert.equal(d.risk.window.at(-1).number,5)
 assert.equal(d.curve.at(-1).value,null)
 assert.equal(d.decisions.complete,4)
 rows[4].rows.pop()
 assert.equal(analyze(rows).risk.insufficient,true)
})
test('跨任务、数据、合同、训练范围、基线或种子分组，跨期和锁定拒绝接入训练曲线',()=>{
 const a=example(1),b=example(2)
 for(const k of Object.keys(scope)){
   if(k==='split')continue
   b.scope={...scope,[k]:k==='seeds'?[18,23,43]:'changed'}
   const groups=h.assign([a,b],families)
   assert.equal(groups.length,2,k)
   assert.throws(()=>h.analyze(groups.flat(),families,policy),/不同评测范围/)
 }
 for(const split of ['out_of_time','locked']){
   b.scope={...scope,split}
   assert.throws(()=>h.assign([a,b],families),/混入/)
 }
 b.scope={...scope};b.steps=301
 assert.equal(h.assign([a,b],families).length,2)
})
test('未满五轮、分母为零、缺少方向或指标时保持未知，不填零',()=>{
 const rows=many()
 const partial=analyze(rows.slice(0,4))
 assert.equal(partial.risk.level,null)
 assert.equal(partial.risk.unknowns,3)
 rows.forEach(r=>r.rows.forEach(t=>{t.card_hours=0}))
 assert.equal(analyze(rows).decisions.yieldRate,null)
 assert.equal(analyze(rows).ledger.repeatShare,null)
 delete rows[1].rows[4].card_hours
 delete rows[1].rows[4].val_auc
 const missing=analyze(rows)
 assert.equal(missing.ledger.cardHours,null)
 assert.equal(missing.risk.unknowns,3)
 assert.equal(missing.curve.at(-1).best,null)
 assert.equal(missing.curve.at(-1).hours,null)
 assert.equal(missing.decisions.yieldRate,null)
})
test('缺少研究说明不抹掉已经触发的两个可核实信号',()=>{
 const rows=many()
 rows[1].note=null
 const risk=analyze(rows).risk
 assert.equal(risk.fired,2)
 assert.equal(risk.unknowns,1)
 assert.equal(risk.level,null)
})
test('最佳值保留窗口外历史，不能从对照中事后挑最高分替换主候选',()=>{
 const rows=many(6)
 rows[0]=example(1,'win')
 const all=analyze(rows,'all'),x=analyze(rows)
 assert.equal(all.ledger.count,72)
 assert.equal(x.curve[0].hours,24)
 assert.equal(x.curve.at(-1).record,1)
 assert.equal(x.curve.at(-1).stale,5)
 assert.equal(x.curve.at(-1).r.scores.auc,.73)
 assert.equal(x.curve.at(-1).r.scores.treeAp,null)
 assert.ok(x.curve.at(-1).r.scores.treeAuc<0)
 assert.ok(x.curve.at(-1).value<0)
 rows.at(-1).bound=false
 assert.equal(analyze(rows).curve.at(-1).value,null)
})
test('没有触发时不适用。有反例后仍追加、行动及时和时限未登记分别处理',()=>{
 const a=example(1,'exclude'),b=example(2,'win')
 assert.equal(analyze([b]).decisions.responseRate,null)
 assert.equal(analyze([b]).decisions.triggers.length,0)
 const onTime=analyze([a,b]).decisions
 assert.equal(onTime.responseRate,1)
 assert.equal(onTime.triggers[0].status,'responded')
 b.configs[b.primary]=a.configs[a.primary]
 const ignored=analyze([a,b]).decisions
 assert.equal(ignored.responseRate,0)
 assert.equal(ignored.triggers[0].again.length,1)
 a.note.stop.within=null
 assert.equal(analyze([a,b]).decisions.responseRate,null)
 a.note.stop=null
 assert.equal(analyze([a,b]).decisions.unmapped,1)
})
test('复验按结论计，只接受不同期、同候选且已核验的明确链接',()=>{
 const rows=many(5,'support')
 const link=(r,result)=>{
   const origin={...r,scope:'fixture',contract:'1.5'}
   const ref={source:r.key,candidate:r.primary,reference:'N',factor:'test'}
   const evidence=[19,23].map(week=>({...ref,week,n_pairs:3,verdict:result==='passed'?'通过':'未通过',direction:'更高'}))
   const src={evidence,contract:'1.5',scope:'fixture',split:'out_of_time',verified:true,stop:false,
     weeks:[19,23],holdout:15,seedCount:3}
   for(const changed of [{contract:'1.1'},{scope:'different'},{holdout:19},{verified:false},{evidence:[evidence[0]]}]){
     assert.equal(h.linkReplication(origin,ref,{...src,...changed}).verified,false)
   }
   return h.linkReplication(origin,ref,src)
 }
 rows[0].replication=link(rows[0],'passed')
 rows[1].replication=link(rows[1],'failed')
 rows[2].replication={...link(rows[2],'passed'),split:'train_holdout'}
 rows[3].replication={...link(rows[3],'passed'),candidate:rows[0].primary}
 const o=analyze(rows).decisions
 assert.equal(o.judged,2)
 assert.equal(o.passes,1)
 assert.equal(o.replicationRate,.5)
 assert.equal(o.replications.filter(t=>t.status==='insufficient').length,2)
 assert.equal(o.replications.at(-1).status,'untried')
 rows[0].replication.distinctPeriods=false
 assert.equal(analyze(rows).decisions.replicationRate,0)
})
test('拆分命题、改名、无证据自报及跨窗口重引不能增加研究产出',()=>{
 const rows=many(6,'support')
 rows[1].note.hypothesis=rows[0].note.hypothesis
 rows[2].topic=rows[0].topic
 rows[3].configs[rows[3].primary]=rows[0].configs[rows[0].primary]
 rows[4].audited=false
 const out=analyze(rows).decisions
 assert.equal(out.findings.length,1)
 assert.equal(out.findings[0].number,6)
 assert.equal(out.yieldRate,null)
 rows[5].decision=null
 assert.equal(analyze(rows).decisions.findings.length,0)
})

// 旧快照缺一轮时，不把它或后续轮的证据提前显示，也不能把上轮当作独立命中。
test('研究记忆只选择当前快照已核验的旧记录',()=>{
 const source=fs.readFileSync(path.resolve(__dirname,'../doc/research/memory-view.js'),'utf8')
 const links=[{key:'a',hits:[],matches:0},{key:'b',hits:[],matches:0},
              {key:'c',hits:[{key:'a'},{key:'future'}],matches:2}]
 const retrieve=vm.runInNewContext(source+';memorySource',{memoryLinks:links})
 const valid=(number,key)=>({number,key,ready:true,audited:true,decision:'取舍',note:{reviewed:true,previous:[]}})
 const first=valid(1,'a'),second=valid(2,'b'),third=valid(3,'c'),future=valid(4,'future')
 third.note.previous=['a','b','future']
 const all=retrieve([first,second,third,future],'c')
 assert.equal(all.visible,2)
 assert.equal(all.predecessor.key,'b')
 assert.equal(all.previous.length,2)
 assert.equal(all.hits.length,1)
 assert.equal(all.hits[0].key,'a')
 for(const edit of [{audited:false},{decision:null},{ready:false},{note:{reviewed:false}}]){
   assert.equal(retrieve([{...first,...edit},third],'c').hits.length,0)
   assert.equal(retrieve([first,{...second,...edit},third],'c').predecessor,undefined)
 }
 assert.equal(retrieve([first],'c').target,undefined)
 assert.equal(retrieve([first]).target.key,'a')
 assert.equal(retrieve([]).target,undefined)
})

test('采用声明、完成复验和原始检索独立，未核验结果不参与比较',()=>{
 const js=fs.readFileSync(path.resolve(__dirname,'../doc/research/memory-view.js'),'utf8')
 const seeds=[17,29,43]
 const use=vm.runInNewContext(js+';memoryUse',{seeds,tip:s=>s,sub:s=>s,a:k=>k,healthTitle:r=>r,safe:s=>s,
   signed:x=>x.toFixed(3),table:(_,rows)=>JSON.stringify(rows)})
 const spec={memory:{use:null}}, run={verified:false,stop:false}
 const evidence=new Map([['base','原登记']]), labels={a:'候选',b:'对照'}
 const render=()=>use(spec,run,evidence,labels)
 assert.match(render(),/未登记采纳/)
 spec.memory.use=[]
 assert.match(render(),/明确登记未采用/)
 spec.memory.use=[['base','a','b']]
 assert.match(render(),/等待整批核验/)
 run.stop=true
 assert.match(render(),/技术中止/)
 run.stop=false
 run.rows=seeds.flatMap((s,i)=>[
   {seed:s,arm:'a',val_auc:[.55,.5,.6][i],val_ap:.3},{seed:s,arm:'b',val_auc:.5,val_ap:.4}])
 assert.doesNotMatch(render(),/0\.050/)
 run.verified=true
 assert.match(render(),/已按登记完成复验.+0\.050.+-0\.100/)
})

test('多窗只回看登记在先的同任务排布，别的域、末周或版本不混入',()=>{
 const js=fs.readFileSync(path.resolve(__dirname,'../doc/research/memory-view.js'),'utf8')
 const seeds=[17,29,43]
 const rows=seeds.flatMap((s,i)=>[
   {seed:s,arm:'x',val_auc:[.55,.5,.4][i],val_ap:.3},{seed:s,arm:'y',val_auc:.5,val_ap:.4}]).reverse()
 const create=(key,prep)=>({key,prep,release:'v1',version:'1.6',design:'group',primary:'x',
   task:'drop',study:key,audit:'ok',memory:{use:[['origin','x','y']]}})
 const old=create('prior',0),now=create('now',1),future=create('future',2)
 const catalog={studies:[old,now,future],preparations:[['a','dense',[1,2,3]],['a','recent',[2,3]],['a','later',[3]]]}
 const batch={spec:old,run:{study:'prior',verified:true,stop:false,rows}}
 const calls=[]
 const get=k=>{calls.push(k);return batch}
 const tools=vm.runInNewContext(js+';({previousLayout,memoryDirections,priorEvidence})',{
   seeds,systemCatalog:catalog,sysItem:get,a:k=>k,sysPrep:()=>'',safe:v=>v,sub:v=>v,
   table:(_,data)=>JSON.stringify(data)})
 const prior=()=>tools.previousLayout(now,catalog,get)
 assert.equal(tools.previousLayout(old,catalog,get),null)
 assert.equal(prior(),batch)
 assert.deepEqual(calls,['prior'])
 assert.equal(tools.memoryDirections(rows,'x','y'),'+ 0 − / − − −')
 const render=run=>tools.priorEvidence(now,run,{x:'候选',y:'对照'})
 assert.match(render({verified:false}),/待核验/)
 assert.match(render({verified:true,stop:true}),/技术中止/)
 assert.equal((render({verified:true,rows}).match(/\+ 0 −/g)||[]).length,2)
 for(const fix of [{task:'other'},{release:'other'},{version:'1.5'},{design:'other'},{audit:null}]){
   catalog.studies[0]={...old,...fix}
   assert.equal(prior(),null)
 }
 catalog.studies[0]=old
 for(const prep of [['b','dense',[1,2,3]],['a','dense',[1,2]]]){
   catalog.preparations[0]=prep
   assert.equal(prior(),null)
 }
 catalog.preparations[0]=['a','dense',[1,2,3]]
 for(const change of [{stop:true},{verified:false},{study:'future'}]){
   assert.equal(tools.previousLayout(now,catalog,()=>({run:{...batch.run,...change}})),null)
 }
 now.memory.use=null
 assert.equal(prior(),null)
})

test('评测页单列窗口实验，不从未采纳或没有结算推断成本与结果',()=>{
 const js=fs.readFileSync(path.resolve(__dirname,'../doc/research/health-view.js'),'utf8')
 const definitions=[{key:'large',prep:0,version:'v',memory:{use:null}},{key:'small',prep:1,version:'v',design:'rhythm',memory:{use:[]}}]
 const samples=[{settled:3,failed:1,cost:1.2},{settled:0,failed:0,cost:0}]
 const data={batches:[]}
 const context={systemCatalog:{studies:definitions},monitorData:data,
   sysItem:key=>{const spec=definitions.find(t=>t.key===key);return {spec,q:samples[spec.prep],run:{rows:[1,2,3,4]}}},
   a:(k,n)=>n,sysPrep:i=>'窗口'+i,sysState:()=>'',safe:t=>t,num:n=>n.toFixed(3),memoryPath:k=>k,
   table:(_,rows)=>JSON.stringify(rows)}
 const system=fs.readFileSync(path.resolve(__dirname,'../doc/research/system-view.js'),'utf8')
 const title=system.slice(system.indexOf('const windowMechanisms='),system.indexOf('const windowOrigin='))
 const render=vm.runInNewContext(title+js.slice(js.indexOf('function healthWindows('),js.indexOf('function healthPage('))+';healthWindows',context)
 assert.equal(render(),'')
 data.batches.push({})
 assert.match(render(),/4 \/ 4.+1\.200.+未登记/)
 assert.doesNotMatch(render(),/窗口1/)
 data.batches.push({})
 assert.match(render(),/窗口1 · 个人波动.+0 \/ 4.+—.+0 组.+窗口0/)
 assert.doesNotMatch(render(),/0\.000/)
})
