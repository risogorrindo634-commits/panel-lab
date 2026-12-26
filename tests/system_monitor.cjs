// 03§4、07§5.4。合成的进程计数只用于检验展示边界。
'use strict'
const {test}=require('node:test')
const assert=require('node:assert/strict')
const fs=require('node:fs')
const path=require('node:path')
const hash=s=>require('node:crypto').createHash('sha256').update(s).digest('hex')
const source=fs.readFileSync(path.join(__dirname,'../doc/research/system.js'),'utf8')
const monitor=Function(source+'\nreturn systemMonitor')()
const mechanismCode=system=>system.slice(system.indexOf('const windowMechanisms='),system.indexOf('const windowTitle='))
const t=1797770000
const spec={interval:300,diagnostic_until:t-10,pools:[8,8]}
const point=(time,ms=0)=>[time,8,8,4,40,40,4,1024,2048,ms,ms?8:0,ms*3,ms?512:0,0]
test('迁移批次可附加 CPU 进程，不能把它算成设备，也不能匿名换批、改数或越过七天边界',async()=>{
 const book={questions:[{executions:[{batch:8}]}],flying:[{batch:9,question:null}]}
 const row=(time,ms=0)=>[time,3,2,2,110,110,2,25,256,ms,ms?2:0,ms*2,0,0]
 const pool={batch:9,pool:0,slots:[2,2],cpu:1,rows:[row(t),row(t+300,300000)]}
 const pack=(pools,at=t+300)=>{
   const data={schema:1,at,pools}
   return {...data,digest:hash(JSON.stringify(monitor.devicePayload(data)))}
 }
 const check=(d,old)=>monitor.devices(d,old,book,hash)
 assert.equal(await check(undefined),undefined)
 const old=await check(pack([pool]))
 assert.deepEqual(monitor.retainedDevices(old,t+monitor.week)[0].rows,[row(t+300)])
 assert.deepEqual(monitor.retainedDevices(old,t+monitor.week+300),[])
 await check(pack([{...pool,rows:[row(t+300)],slots:[2]}],t+monitor.week),old)
 await assert.rejects(check(undefined,old))
 await assert.rejects(check({...old,digest:'0'.repeat(64)}))
 for(const bad of [[{...pool,host:'禁止'}],[{...pool,batch:88}],[{...pool,cpu:2}],
   [{...pool,slots:[2,3]}],[{...pool,slots:[2],rows:[[t,3,3,...row(t).slice(3)]]}],[pool,pool]])await assert.rejects(check(pack(bad)))
 for(const bad of [[],[{...pool,slots:[3,3]}],[{...pool,slots:[2],rows:[row(t)]}],[{...pool,rows:[row(t),row(t+300)]}]])
   await assert.rejects(check(pack(bad),old))
})
test('扩卡时保留原卡数和原进程数，不把新范围套到旧时段',()=>{
 const pools=[[[t,4,1,1,36,36,1,10,20,0,0,0,0,0],point(t+2700)]]
 const spec={interval:300,diagnostic_until:0,pools:[8],sampleSizes:[[1,8]]}
 const full=monitor.report({pools},spec)
 assert.equal(full.latest.cap,8)
 assert.equal(full.load,76/9)
 assert.equal(full.coverage,null)
 assert.deepEqual(full.groups[0].slots,[1,8])
 const last=monitor.report({pools},spec,30)
 assert.deepEqual(last.groups[0].slots,[8])
 assert.equal(last.coverage,1)
})
const data={pools:[[point(t-25),point(t),point(t+300,300000)],[point(t)]]}

test('缺一个节点采样点，分母使用共同跨度。缺测不作零值',()=>{
 const r=monitor.report(data,spec)
 assert.equal(r.load,5)
 assert.equal(r.work,10)
 assert.equal(r.occupancy,0.5)
 assert.equal(r.coverage,0.75)
 assert.equal(r.cpu,900)
 assert.equal(r.read,512)
 assert.equal(r.memory,0.5)
 assert.equal(r.seen,24)
 assert.equal(monitor.report(data,spec,0,1).cpu,null)
 assert.equal(monitor.report(data,spec,0,-1,true).seen,8)
})
test('全无读数、有读数但无占用、占用零负载分开',()=>{
 const a=monitor.report({pools:[[],[]]},spec)
 assert.equal(a.load,null)
 assert.equal(a.coverage,null)
 assert.equal(a.cpu,null)
 const b=monitor.report({pools:[[[t,8,8,0,0,0,0,0,0,0,0,0,0,0]],[]]},spec)
 assert.equal(b.load,0)
 assert.equal(b.work,null)
 assert.equal(b.occupancy,0)
 const c=monitor.report({pools:[[[t,8,8,4,0,0,0,80,100,0,0,0,0,0]],[]]},spec)
 assert.equal(c.work,0)
 assert.equal(c.occupancy,0.5)
})
test('旧时段的密集样本不进入常规均值，截断后首个区间不跨界',()=>{
 const rows=[point(t-25),point(t),point(t+300,300000),point(t+2100)]
 rows[0][4]=rows[0][5]=400
 const r=monitor.report({pools:[rows,[]]},spec,30)
 assert.equal(r.load,5)
 assert.equal(r.cpu,null)
 assert.equal(r.groups[0].n,2)
 assert.equal(monitor.report({pools:[rows,[]]},spec,0,-1,true).load,50)
})
test('结算成本含失败，在途不当训练结算',()=>{
 const p=monitor.queue({rows:[{state:'settled',card_hours:0.5},{state:'failed',card_hours:0.25},
   {state:'started'},{state:'queued'}]})
 assert.deepEqual(p,{settled:1,failed:1,started:1,queued:1,reserved:0,cost:0.75})
})
test('浏览器拒绝伪造进程、异常利用率、非整数、滞后点和修改旧样本',()=>{
 const row=point(t)
 for(const [k,x] of [[1,10],[1,1.5],[2,0],[3,9],[4,900],[6,0],[8,1],[11,123],[12,1]]){
   const bad=row.slice()
   bad[k]=x
   assert.throws(()=>monitor.series([bad],8,300,t,t))
 }
 assert.throws(()=>monitor.series([row,row],8,300,t,t))
 assert.throws(()=>monitor.series([row],8,300,t,t,[point(t-1)]))
})
test('旧快照兼容，已收到遥测后拒绝消失或未经核对的附加字段',async()=>{
 const defs={preparations:[[]],studies:[]}
 const validate=(d,last)=>monitor.validate(d,last,defs,[],[],null,hash)
 const p={schema:1,at:t,preparations:[null],batches:[]}
 p.digest=hash(JSON.stringify(monitor.payload(p)))
 assert.equal(await validate(undefined),undefined)
 assert.deepEqual(await validate(p),p)
 await assert.rejects(validate(undefined,p))
 await assert.rejects(validate({...p,host:'额外字段'}))
 await assert.rejects(validate({...p,at:t-1},p))
 await assert.rejects(validate({...p,digest:'0'.repeat(64)}))
})

function fixture(){
 const spec={interval:300,diagnostic_until:0,pools:[8],design:'one',prep:0}
 const plans=[{key:'one',design:[]}]
 const prior=Array.from({length:4},()=>({verified:true,rows:[]}))
 const check=(x,prev)=>monitor.validate(x,prev,{preparations:[[]],studies:[spec]},plans,prior,()=>{},hash)
 const progress={date:new Date((t+700)*1000).toISOString().replace('.000',''),study:'a'.repeat(64),
   verified:false,stop:false,rows:[{state:'settled',card_hours:0.25}]}
 const b={progress,pools:[[point(t),point(t+300,300000),point(t+600,300000)]],phases:[[20,40,50,60,70]]}
 const raw={schema:1,at:t+800,preparations:[[t-80,t-60,'done',100]],batches:[b]}
 const sign=x=>({...x,digest:hash(JSON.stringify(monitor.payload(x)))})
 const roll=(x,at)=>sign({...monitor.visible(x,at),at})
 return {first:sign(raw),check,roll,sign}
}
test('七天边界区分本地展示和原始快照，首个保留点不带跨界差量',async()=>{
 const {first,check,roll}=fixture()
 const saved=structuredClone(first), at=t+604800
 assert.deepEqual(await check(first),first)
 const recent=roll(first,at)
 assert.deepEqual(recent.preparations,[[null,t-60,'done',null]])
 assert.deepEqual(recent.batches[0].pools,[[point(t+300),point(t+600,300000)]])
 assert.equal(monitor.report(recent.batches[0],spec).cpu,900)
 assert.deepEqual(await check(recent,first),recent)
 const aged=roll(first,at+700)
 await check(aged,recent)
 assert.deepEqual(aged.batches[0],{progress:first.batches[0].progress,pools:[[]],phases:[null]})
 assert.deepEqual(first,saved)
 assert.equal(monitor.visible(first,at+700).at,first.at)
})
test('过期不允许提前清空、篡改仍有效的点、补回跨界 CPU 或复活过期指标',async()=>{
 const {first,check,roll,sign}=fixture()
 for(const mutation of [
   x=>x.batches[0].pools[0].shift(),
   x=>x.batches[0].pools[0][0][7]++,
   x=>x.batches[0].pools[0][0]=point(t+300,300000),
   x=>x.batches[0].pools[0].unshift(point(t)),
   x=>x.preparations[0]=first.preparations[0],
   x=>x.batches[0].phases[0]=null
 ]){
   const recent=structuredClone(roll(first,t+604800))
   mutation(recent)
   await assert.rejects(check(sign(recent),first))
 }
 const expired=roll(first,t+604800+700)
 expired.batches[0].phases[0]=first.batches[0].phases[0]
 await assert.rejects(check(sign(expired),first))
})

test('长曲线标记在分段内保留极值和真实的零，不把缺测当成零',()=>{
 const values=Array.from({length:2016},()=>[8])
 values[1]=[null]
 values[3]=[100]
 values[4]=[0]
 values[1800]=[72]
 const dots=monitor.markers(values,r=>r[0])
 assert(dots.size<=96)
 assert(!dots.has(1)&&dots.has(3)&&dots.has(4)&&dots.has(1800))
 assert.deepEqual([...monitor.markers([[null],[null]],r=>r[0])],[])
 assert.deepEqual([...monitor.markers([[0],[1],[3]],r=>r[0])],[0,1,2])
})

test('七天完整聚合独立于表格页数及图中标记数量',()=>{
 const streams=Array.from({length:2},()=>Array.from({length:2016},(_,i)=>point(t+300*i,i?300000:0)))
 const result=monitor.report({pools:streams},spec)
 assert.equal(result.seen,32256)
 assert.equal(result.coverage,1)
 assert.equal(result.cpu,2*2015*900)
 assert.equal(result.read,2*2015*512)
 assert.equal(result.groups[0].n,2016)
})

test('多窗汇总沿用预登记对照，步数和参数量只取新批次，整批核验前保持空白',()=>{
 const vm=require('node:vm')
 const read=name=>fs.readFileSync(path.join(__dirname,'../doc/research',name),'utf8')
 const view=read('viewer.js'),system=read('system-view.js')
 const plan=JSON.parse(read('rounds.json')).find(p=>p.key==='weekpair')
 const seeds=[17,29,43]
 const tables=[]
 const code=view.slice(view.indexOf('function pairedRows('),view.indexOf('function previousResult('))+
   system.slice(system.indexOf('function windowPairs('),system.indexOf('function windowProgress('))
 const {windowMain,windowPairs}=vm.runInNewContext(mechanismCode(system)+code+';({windowMain,windowPairs})',{
   sub:s=>s,safe:s=>s,num:v=>String(v),signed:x=>x.toFixed(6),windowPlan:spec=>monitor.plan({},[plan],spec),seeds,
   table:(headers,rows)=>{tables.push(rows);return ''}
 })
 const run={rows:plan.design.flatMap(([arm],i)=>seeds.map((seed,j)=>({arm,seed,expected_steps:177,
   parameters:2000+i,val_auc:0.5+(i+j)/100,val_ap:0.25+(i+j)/100,card_hours:.5,peak_bytes:2**30})))}
 const spec={design:'weekpair',primary:'pwm_volume_delta1'}
 assert.equal(windowPairs(run,plan.design,spec),'')
 assert.equal(windowMain({run,spec}),'')
 assert.equal(tables.length,0)
 run.verified=true
 assert.match(windowPairs(run,plan.design,spec),/177 步/)
 assert.equal(tables[0].length,8)
 assert.equal(tables[0][2][4],2002)
 assert.equal(tables[1].length,plan.contrasts.length*2)
 assert.equal(tables[1][0][5],'-0.010000')
 assert.equal(tables[1][1][6],'全部降低')
 assert.match(windowMain({run,spec}),/六项全部降低/)
 assert.match(windowMain({run,spec}),/不能判断/)
 run.stop=true
 assert.equal(windowMain({run,spec}),'')
})

test('选窗依据只在同一末窗的完整批次出现，任一平手都不算两项均提高',()=>{
 const keys=['ref','short','close'], shapes=[[1,2,3,4,5],[1,5],[3,4,5]]
 const preparations=['dense','disjoint_targets','recent'].map((k,i)=>['one',k,shapes[i]])
 const studies=keys.map((key,prep)=>({key,prep,study:key,audit:'ok',design:'one'}))
 const decision={selected:'recent',better_than_dense:['recent']}
 const definitions={studies,preparations,selections:[{members:keys,decision,sha256:'ok'}]}
 const data={batches:keys.map((study,i)=>({progress:{study,verified:true,
   rows:[17,29,43].map((seed,j)=>({seed,arm:'a',state:'settled',parameters:14,card_hours:1,
     expected_steps:6,val_auc:0.6+i/10,val_ap:0.4+(i===1&&j===0?0:i/10)}))}}))}
 const read=()=>monitor.selection(data,definitions,'short')
 assert.equal(monitor.selection(data,definitions,'earlier'),null)
 assert.deepEqual(read().rows.map(r=>[r.auc,r.ap,r.both,r.chosen,r.hours]),
   [[0,0,0,false,3],[3,2,2,false,3],[3,3,3,true,3]])
 const end=data.batches.pop()
 assert.equal(read(),null)
 data.batches.push(end)
 end.progress.verified=false
 assert.equal(read(),null)
 end.progress.verified=true
 for(const field of ['seed','parameters','val_auc']){
   const r=end.progress.rows[0], prev=r[field]
   r[field]=0
   assert.throws(read)
   r[field]=prev
 }
 preparations[1][1]='single'
 assert.throws(read)
 preparations[1][1]='disjoint_targets'
 preparations[1][0]='other'
 assert.throws(read)
})

test('新设计只认冻结主候选，四个机制和两个主力都要按种子同时过线',()=>{
 const vm=require('node:vm')
 const read=name=>fs.readFileSync(path.join(__dirname,'../doc/research',name),'utf8')
 const view=read('viewer.js'),system=read('system-view.js')
 const defs=JSON.parse(read('window-studies.json'))
 const spec=defs.studies.find(s=>s.design==='rhythm')
 const plan=monitor.plan(defs,[],spec)
 assert.throws(()=>monitor.plan(defs,[plan],spec))
 assert.throws(()=>monitor.plan(defs,[],{...spec,primary:'pwm_context'}))
 assert.throws(()=>monitor.plan({},[],spec))
 const seeds=[17,29,43]
 const code=view.slice(view.indexOf('function pairedRows('),view.indexOf('function previousResult('))+
   system.slice(system.indexOf('function windowPairs('),system.indexOf('function windowProgress('))
 const main=vm.runInNewContext(mechanismCode(system)+code+';windowMain',{
   safe:s=>s,signed:x=>x.toFixed(6),windowPlan:s=>monitor.plan(defs,[],s),seeds
 })
 const run={rows:plan.design.flatMap(([arm])=>seeds.map(seed=>({arm,seed,
   val_auc:arm===spec.primary ? .7 : .5,val_ap:arm===spec.primary ? .6 : .4})))}
 assert.equal(main({run,spec}),'')
 run.verified=true
 assert.match(main({run,spec}),/建议换范围复验/)
 const arm=k=>run.rows.find(r=>r.arm===k)
 arm('joint_E').val_auc=.7
 assert.match(main({run,spec}),/保留工作对照/)
 arm('pwm_local_plain').val_ap=.601
 assert.match(main({run,spec}),/停止加深这个组合。未稳定胜过 U/)
 assert.doesNotMatch(main({run,spec}),/VD/)
 run.stop=true
 assert.equal(main({run,spec}),'')
})

test('回访、投影和对齐分别核对预先登记的比较，持平不能冒充进展',()=>{
 const vm=require('node:vm')
 const read=name=>fs.readFileSync(path.join(__dirname,'../doc/research',name),'utf8')
 const view=read('viewer.js'),system=read('system-view.js')
 const code=mechanismCode(system)+view.slice(view.indexOf('function pairedRows('),view.indexOf('function previousResult('))+
   system.slice(system.indexOf('function windowPairs('),system.indexOf('function windowProgress('))
 const seeds=[17,29,43],cases=[
   ['cadence','RT',['AV','RD','RG','RB'],'RW'],
   ['projection','ZL',['AV','ZG','ZR'],'ML'],
   ['weekalign','PS',['AV','PX','PA','BS'],'BX'],
   ['boundary','TH',['AV','TW','TC','LH'],'LC'],
   ['analog','TF',['AV','TX','UF','BF'],'BX'],
   ['query','QG',['AV','QM'],null],
   ['survival','WE',['AV','WG'],null]]
 for(const [key,candidate,checks,extra] of cases){
   const spec={design:key,primary:candidate}
   const others=[...checks,'E','J',extra].filter(Boolean)
   const design=[candidate,...others].map(k=>[k,k,k])
   const plan={design,contrasts:others.map(k=>[candidate,k])}
   const main=vm.runInNewContext(code+';windowMain',{
     safe:s=>s,signed:x=>x.toFixed(6),windowPlan:()=>plan,seeds
   })
   const rows=design.flatMap(([arm])=>seeds.map(seed=>({arm,seed,
     val_auc:arm===extra ? .98 : arm===candidate ? .75 : arm==='E' ? .625 : .5,
     val_ap:arm===candidate ? .875 : .5})))
   const run={rows,verified:true},render=()=>main({run,spec})
   assert.match(render(),/建议换范围复验/)
   assert.match(render(),/主力 E 的平均 ΔAUC 0\.125000/)
   if(key==='projection')assert.match(render(),/不能采纳/)
   for(const arm of [...checks,'E','J']){
     const row=rows.find(r=>r.arm===arm&&r.seed===43)
     row.val_ap=.875
     assert.match(render(),checks.includes(arm)?/停止加深/:/保留工作对照/)
     assert.ok(render().includes('未稳定胜过 '+arm+'。'))
     row.val_ap=.5
   }
   // 缺少直接对照时不能拿交互或更好的支线填补。
   plan.contrasts[0].push('E','J')
   assert.equal(render(),'')
 }
})

test('五段按完整成功项汇总，分母为五段总耗时，过期则不显示',()=>{
 const phases=[...Array.from({length:9},(_,i)=>[i+1,2,0,1,6]),[100,1,0,1,9],null,null]
 const progress={date:new Date(t*1000).toISOString(),rows:phases.map((_,i)=>({state:i===11?'failed':'settled'}))}
 const batch={progress,phases,pools:[[]]}
 const s=monitor.timing(batch)
 assert.equal(s.settled,11)
 assert.equal(s.count,10)
 assert.equal(s.parts[0].p90,9)
 assert.equal(s.parts[0].mean,14.5)
 assert.equal(s.parts[2].total,0)
 assert.equal(s.before.p90,12)
 assert.equal(s.before.total,174)
 assert.equal(s.total,237)
 assert.equal(monitor.timing(monitor.visible({at:t,batches:[batch],preparations:[]},t+monitor.week).batches[0]),null)
 assert.deepEqual(phases[0],[1,2,0,1,6])
})

test('容量只认结算与步数，禁止露出分数、排名、配对结果或复用研究摘要',async()=>{
 const vm=require('node:vm')
 const read=name=>fs.readFileSync(path.join(__dirname,'../doc/research',name),'utf8')
 const view=read('viewer.js'),system=read('system-view.js'),bm=read('benchmark-view.js')
 const seeds=[17,29,43],study='b'.repeat(64)
 const design=[['single','S','单网']]
 const plans=[{key:'weekpair',design}]
 const spec={key:'v',study,interval:300,diagnostic_until:0,pools:[8],design:'weekpair',prep:0,
   primary:'single',task:'drop_50',proposal:hash('提案'),release:'f'.repeat(40),version:'1.6',memory:null}
 const defs={preparations:[['vk_lsvd','capacity',[20]]],studies:[spec]}
 const prior=Array.from({length:4},()=>({date:'2026-01-01T00:00:00Z',verified:true,rows:[]}))
 const progress={date:new Date((t+700)*1000).toISOString().replace('.000',''),study,
   verified:true,stop:false,queries:0,predictions:0,rows:seeds.map((seed,i)=>({
     arm:'single',seed,state:'settled',card_hours:0.25,exit_code:0,expected_steps:12,receipt:hash(String(i))}))}
 const raw={schema:1,at:t+800,preparations:[[t-80,t-60,'done',100]],
   batches:[{progress,pools:[[]],phases:[null,null,null]}]}
 raw.digest=hash(JSON.stringify(monitor.payload(raw)))
 const proof=monitor.audit(progress.rows,true)
 assert.deepEqual(proof[0],['capacity','single',17,hash('0'),12,'3fd0000000000000'])
 spec.audit=hash(JSON.stringify(proof))
 const code=view.slice(view.indexOf('function checkTraining('),view.indexOf('function checkBridge('))
 const checkTraining=vm.runInNewContext(code+';checkTraining',{seeds,pilotState:{settled:'已结算'}})
 const check=x=>monitor.validate(x,null,defs,plans,prior,checkTraining,hash)
 assert.ok(await check(raw))
 for(const field of [{val_auc:.6},{val_ap:.5},{parameters:42},{peak_bytes:75},{expected_steps:15},{card_hours:.2}]){
   const copy=structuredClone(raw)
   Object.assign(copy.batches[0].progress.rows[0],field)
   await assert.rejects(check(copy))
 }
 defs.preparations[0][1]='dense'
 await assert.rejects(check(raw))
 spec.exclusion='cutoff_and_device'
 await assert.rejects(check(raw))
 const isolated=monitor.audit(progress.rows,false,true)
 assert.deepEqual(isolated[0],['excluded','single',17,hash('0'),12,'3fd0000000000000'])
 spec.audit=hash(JSON.stringify(isolated))
 assert.ok(await check(raw))
 const bad=structuredClone(raw)
 bad.batches[0].progress.rows[0].val_auc=.61
 await assert.rejects(check(bad))
 spec.exclusion='unknown'
 await assert.rejects(check(raw))
 defs.preparations[0][1]='capacity'
 spec.exclusion='cutoff_and_device'
 await assert.rejects(check(raw))
 delete spec.exclusion
 spec.audit=hash(JSON.stringify(proof))
 const ui=system.slice(system.indexOf('const windowPlan='),system.indexOf('function systemTeaser('))+
   system.slice(system.indexOf('function windowDecision('))+
   bm.slice(bm.indexOf('function bmData('),bm.indexOf('function bmMetric('))
 const same=x=>x,link=(_,x)=>x
 const {page,decision,benchmark}=vm.runInNewContext(ui+';({page:windowPage,decision:windowDecision,benchmark:bmData})',{
   seeds,plans,systemMonitor:monitor,systemCatalog:defs,monitorData:raw,sysPrep:()=>'全人群末窗',
   a:link,ext:link,badge:same,safe:same,code:same,num:(v,d)=>v.toFixed(d),stamp:same,
   details:link,table:(x,y)=>JSON.stringify([x,y]),windowSelection:()=>'',intro:(...a)=>a.join(''),
   repo:'项目',healthData:()=>[],benchmarkCatalog:{},datasetCatalog:{datasets:[]},statusInfo:{},researchHealth:{},
   researchBenchmark:{assemble:(c,p,s,w)=>w,history:()=>[]}
 })
 const rendered=page('v')+decision('v')
 assert.match(rendered,/12 步/)
 assert.match(rendered,/种子 17 · 卡时/)
 assert.match(rendered,/0.2500/)
 assert.doesNotMatch(rendered,/AUC|ΔAP|预登记主候选|NaN|undefined/)
 assert.equal(benchmark().length,0)
})

test('末次采样按卡数加权，和包含准备期的时段均值分开',()=>{
 const none=[t,4,8,0,0,0,0,0,0,0,0,0,0,0]
 const a=point(t+300),b=[t+299,2,2,2,50,50,1,120,240,0,0,0,0,0]
 const r=monitor.report({pools:[[none,a],[b]]},spec)
 const s=r.latest
 assert.equal(s.start,t+299)
 assert.equal(s.end,t+300)
 assert.equal(s.matched,2)
 assert.equal(s.own,6)
 assert.equal(s.seen,10)
 assert.equal(s.active,5)
 assert.equal(s.load,9)
 assert.equal(s.work,15)
 assert.equal(s.unseen,6)
 assert.equal(r.load,5)
 assert.equal(r.occupancy,6/18)
})

test('末次对齐不用断线前的设备，短时诊断单独对齐，缺读数不能填零',()=>{
 const read=(age,short=false)=>monitor.report({pools:[[point(t-age)],[point(t)]]},
   {...spec,diagnostic_until:short?t+1:t-600},0,-1,short).latest
 assert.equal(read(150).seen,16)
 assert.equal(read(151).seen,8)
 assert.equal(read(151).unseen,8)
 assert.equal(read(151).matched,1)
 assert.equal(read(7,true).seen,16)
 assert.equal(read(8,true).seen,8)
 assert.equal(monitor.report({pools:[[],[]]},spec).latest,null)
 const s=monitor.report({pools:[[[t,4,0,0,0,0,0,0,0,0,0,0,0,0]],[]]},spec).latest
 assert.equal(s.seen,0)
 assert.equal(s.work,null)
 assert.equal(s.load,null)
 assert.equal(s.unseen,16)
})

test('末次色条按观测分类显示，没有物理卡号，不把全缺测说成零负载',()=>{
 const js=fs.readFileSync(path.join(__dirname,'../doc/research/system-view.js'),'utf8')
 const body=js.slice(js.indexOf('function sysLatest('),js.indexOf('function systemTeaser('))
 const render=Function('sysClock','sysPct',body+';return sysLatest')(String,n=>n+'%')
 assert.equal(render(null),'')
 const r=monitor.report(data,spec)
 const html=render(r.latest)
 assert.match(html,/本轮占用 4 \/ 8 张可观测卡/)
 assert.match(html,/已对齐 1 \/ 2 个节点/)
 assert.equal(html.match(/<i class="busy">/g).length,5)
 assert.equal(html.match(/<i class="absent">/g).length,9)
 const s=monitor.report({pools:[[[t,4,0,0,0,0,0,0,0,0,0,0,0,0]],[]]},spec).latest
 assert.match(render(s),/没有可判断的设备读数/)
 assert.doesNotMatch(render(s),/0 张可观测卡|本轮有计算 <b>0|NaN|undefined/)
})

test('共享训练视图仍须另立课题，容量记录和基准成绩不相混',()=>{
 const spec={key:'cost',prep:0,study:'a',proposal:'p',design:'weekpair',memory:null,
   version:'1.6',task:'drop_50',audit:'1'}
 const ref={...spec,key:'test',study:'b',proposal:'q',design:'boundary',primary:'pwm_boundary_half_step',
   same_window_as:'cost',memory:{use:[]},audit:null}
 const defs={preparations:[['vk_lsvd','capacity',[20]],['vk_lsvd','dense',[19,20]]],studies:[spec,ref]}
 const window=()=>monitor.studyWindow(defs,defs.studies[1])
 assert.deepEqual(window(),['vk_lsvd','single',[20]])
 assert.deepEqual(monitor.studyWindow(defs,spec),['vk_lsvd','capacity',[20]])
 const bm=Function(fs.readFileSync(path.join(__dirname,'../doc/research/benchmark.js'),'utf8')+
   '\nreturn researchBenchmark')()
 assert.equal(bm.windowStudy(spec,monitor.studyWindow(defs,spec),{study:'a'},[]),null)
 const group=bm.windowStudy(ref,window(),{study:'b',verified:false},[],'减半界线')
 assert.match(group.name,/独立末窗/)
 assert.equal(group.points[0].metrics,null)
 for(const patch of [{same_window_as:'no'},{prep:1},{task:'other'},{version:'1.7'},{study:'a'},
   {proposal:'p'},{audit:'1'},{primary:'joint_E'},{design:'weekpair'},{memory:{use:null}}]){
   defs.studies[1]={...ref,...patch}
   assert.throws(window)
 }
 defs.studies[1]=ref
 spec.audit=null
 assert.throws(window)
})

test('窗口研究总览分开执行状态、容量核对、方案停止和待检验方法',()=>{
 const vm=require('node:vm')
 const read=name=>fs.readFileSync(path.join(__dirname,'../doc/research',name),'utf8')
 const system=read('system-view.js'),view=read('viewer.js')
 const code=mechanismCode(system)+view.slice(view.indexOf('function pairedRows('),view.indexOf('function previousResult('))+
   system.slice(system.indexOf('function windowPairs('),system.indexOf('function windowProgress('))
 const seeds=[17,29,43],arms=['E','J','QG','AV','QM']
 const design=arms.map(a=>[a,a,a])
 const plan={design,contrasts:['AV','QM','E','J'].map(k=>['QG',k])}
 const rows=arms.flatMap(arm=>seeds.map(seed=>({seed,arm,val_auc:arm==='QG'?.7:.65,val_ap:arm==='QG'?.6:.5})))
 const sample={run:{verified:false,stop:false,rows,date:'2026-12-20T11:00:00Z'},
    spec:{key:'test',version:'1.6',design:'query',primary:'QG'},q:{settled:5,failed:0,started:4,queued:6}}
 const archive=[],defs={studies:[]}
 const env={safe:s=>s,signed:x=>x.toFixed(6),seeds,windowPlan:()=>plan,publicPath:s=>s,
   monitorData:{batches:archive},systemCatalog:defs,sysItem:key=>archive.find(i=>i.spec.key===key),
   overdue:r=>!!r.late,systemMonitor:{selection:()=>null},sysPrep:()=>'训练范围',sysState:()=>'状态',
   windowTitle:()=>'最新问题',routeClock:()=>'12:00',windowQuestion:()=>'',repo:'仓库',
   a:(href,s)=>href+s,ext:(href,s)=>href+s}
 const [outcome,html]=vm.runInNewContext(code+';[windowOutcome,windowTrail]',env)
 assert.equal(html(),'')
 assert.equal(outcome(sample)[1],'执行中')
 sample.run.late=true
 assert.equal(outcome(sample)[1],'进度已过期')
 sample.run.stop=true
 assert.equal(outcome(sample)[0],'halt')
 assert.match(outcome(sample)[1],/在途记录/)
 assert.equal(outcome({...sample,q:{...sample.q,started:0,reserved:0}})[1],'已停发')
 Object.assign(sample.run,{stop:false,late:false,verified:true})
 assert.equal(outcome({...sample,capacity:true})[1],'已核对容量')
 assert.equal(outcome(sample)[1],'建议复验')
 rows.find(r=>r.arm==='E').val_auc=.7
 assert.equal(outcome(sample)[1],'保留对照')
 rows.find(r=>r.arm==='QM').val_ap=.6
 assert.deepEqual(Array.from(outcome(sample)),['end','停止加深','QG 未稳定胜过 QM'])
 const current={...sample,run:{...sample.run,verified:false},spec:{...sample.spec,key:'vc',design:'weekpair'},capacity:true}
 for(let i=0;i<7;i++){
   const spec={...sample.spec,key:'p'+i}
   archive.push({...sample,spec})
   defs.studies.push(spec)
 }
 archive.push(current)
 defs.studies.push(current.spec)
 const page=html()
 assert.match(page,/7 \/ 8 批已核验/)
 assert.match(page,/更早的 2 批/)
 assert.ok(page.indexOf('timeline/window-study/vc')<page.indexOf('decisions/window-study/p6'))
 assert.match(page,/QG 未稳定胜过 QM/)
 assert.match(page,/已结算 5 \/ 15 项/)
 assert.match(page,/doc\/pwm\/cadence\.md/)
 assert.doesNotMatch(page,/doc\/pwm\/query\.md/)
 plan.contrasts.pop()
 assert.equal(outcome(sample)[0],'check')
})

test('只接受系统监控复核过的选窗决定，已结算不等于被选用',()=>{
 const vm=require('node:vm')
 const source=fs.readFileSync(path.join(__dirname,'../doc/research/system-view.js'),'utf8')
 let result=null
 const code=mechanismCode(source)+source.slice(source.indexOf('function windowOutcome('),source.indexOf('function windowTrail('))
 const state=vm.runInNewContext(code+';windowOutcome',{monitorData:{},systemCatalog:{},systemMonitor:{selection:()=>result}})
 const item={spec:{key:'k',design:'weekpair'},run:{verified:true}}
 assert.equal(state(item)[1],'已核验')
 result={rows:[{key:'k',chosen:false,both:1,n:24}]}
 assert.deepEqual(Array.from(state(item)),['end','不采用排布','两项均改善 1 / 24 对'])
 result.rows[0].chosen=true
 assert.equal(state(item)[1],'保留排布')
})

test('NEXT 监督仅登记独立末窗，不复用九窗或已回传的执行身份',()=>{
 const ref={key:'a',prep:1,design:'next_supervised',primary:'pwm_next_joint',memory:{use:[]}}
 const defs={preparations:[['yambda_5b','dense',[17,18,19]],['yambda_5b','single',[19]]],studies:[ref]}
 const check=()=>monitor.studyWindow(defs,defs.studies.at(-1))
 assert.deepEqual(check(),['yambda_5b','single',[19]])
 for(const patch of [{prep:0},{design:'boundary'},{primary:'joint_E'},{memory:null},{same_window_as:'a'}]){
   defs.studies[0]={...ref,...patch}
   assert.throws(check)
 }
 defs.studies[0]=ref
 defs.preparations[1][2]=[18]
 assert.throws(check)
 defs.preparations[1][2]=[19]
 defs.studies.push({...ref,key:'b'})
 assert.throws(check)
})

test('起点检查只能用首窗，不得把前窗技术中止当成支持或否定',()=>{
 const ref={key:'terminal',design:'next_full',primary:'pwm_next_full',task:'drop_50',version:'1.7',prep:1,
   memory:{use:[]},audit:'complete'}
 const prior={...ref,prep:2,key:'prev',version:'1.9',time_check_of:'terminal',audit:null}
 const first={...prior,prep:3,key:'start'}
 const check=(w,opts={})=>monitor.studyWindow({preparations:[
   ['yambda_5b','dense',[11,12,13,14,15,16,17,18,19]],['yambda_5b','single',[19]],
   ['yambda_5b','prior',[15]],['yambda_5b','first',[w]]],studies:[ref,prior,Object.assign(first,opts)]},first)
 assert.deepEqual(check(11),['yambda_5b','first',[11]])
 for(const w of [10,12,15])assert.throws(()=>check(w))
 assert.throws(()=>check(11,{version:'1.8'}))
 assert.throws(()=>check(11,{version:'1.9',time_check_of:'prev'}))
})

test('复用末窗只共享特征准备，禁止跨 NEXT 方案复用执行或结论',()=>{
 const a={key:'a',prep:1,design:'next_supervised',primary:'pwm_next_joint',version:'1.6',task:'drop_50',
   proposal:'p',study:'s',memory:{use:[]},audit:'a0'}
 const b={...a,key:'b',study:'s2',proposal:'p2',design:'next_full',primary:'pwm_next_full',audit:null}
 const read=(rows)=>monitor.studyWindow({preparations:[['yambda_5b','dense',[18,19]],
     ['yambda_5b','single',[19]]],studies:rows},rows.at(-1))
 for(const pair of [[a,b],[b],[{...b,audit:'a1'},a]])assert.deepEqual(read(pair),['yambda_5b','single',[19]])
 for(const patch of [{key:a.key},{proposal:a.proposal},{study:a.study},{audit:a.audit},{version:'1.5'},
   {task:'other'},{design:'other'},{primary:'pwm_next_joint'},{same_window_as:a.key},{memory:null}]){
   assert.throws(()=>read([a,{...b,...patch}]))
 }
 assert.throws(()=>read([{...a,audit:null},b]))
})

test('完整 NEXT 的决策单独检查初始化差值，缺少 NI 对 NR 不倒推',()=>{
 const vm=require('node:vm')
 const read=name=>fs.readFileSync(path.join(__dirname,'../doc/research',name),'utf8')
 const view=read('viewer.js'),system=read('system-view.js')
 const code=view.slice(view.indexOf('function pairedRows('),view.indexOf('function previousResult('))+
   system.slice(system.indexOf('function windowPairs('),system.indexOf('function windowProgress('))
 const seeds=[17,29,43]
 const spec={design:'next_full',primary:'pwm_next_full'}
 const design=[['joint_E','E'],['joint_J','J'],['pwm_next_full','NX'],['pwm_next_joint','NJ'],
   ['pwm_next_initialized','NI'],['pwm_next_random','NR']]
 const plan={design,contrasts:[['NX','NJ'],['NX','NI'],['NI','NR'],['NX','NR'],['NX','J'],['NX','E']]}
 const {windowMain,windowPairs}=vm.runInNewContext(mechanismCode(system)+code+';({windowMain,windowPairs})',{
   safe:s=>s,signed:x=>x.toFixed(6),windowPlan:()=>plan,seeds,sub:s=>s,table:()=>'',num:x=>x
 })
 const score={E:.61,J:.62,NX:.72,NJ:.63,NI:.7,NR:.65}
 const run={rows:design.flatMap(([arm,k])=>seeds.map(seed=>({arm,seed,expected_steps:16,
   val_auc:score[k],val_ap:score[k]-.1,parameters:7,peak_bytes:20,card_hours:.5})))}
 assert.equal(windowMain({run,spec}),'')
 run.verified=true
 const ready=windowMain({run,spec})
 assert.match(ready,/建议换范围复验/)
 assert.match(ready,/初始权重 NI − NR 的平均 ΔAUC 0.050000/)
 assert.doesNotMatch(ready,/总量 AV/)
 assert.match(windowPairs(run,design,spec),/监督更新 16 步。NX、NI 另有两轮/)
 run.rows.find(x=>x.arm==='pwm_next_initialized').val_ap=.25
 assert.match(windowMain({run,spec}),/未稳定提高的比较为 NI − NR/)
 plan.contrasts.splice(2,1)
 assert.equal(windowMain({run,spec}),'')
})

test('学习率配对只共享已登记首窗，不能借用原批回执或冒充跨期复验',()=>{
 const defs=JSON.parse(fs.readFileSync(path.join(__dirname,'../doc/research/window-studies.json'),'utf8'))
 const origin=defs.studies.find(s=>s.key==='y11')
 const spec=defs.studies.find(s=>s.key==='y11lr')
 assert.equal(spec.paired_with,origin.key)
 assert.equal(spec.design,'next_rate')
 const check=()=>monitor.studyWindow(defs,spec)
 assert.deepEqual(check(),defs.preparations[origin.prep])
 for(const [k,v] of [['time_check_of',origin.key],['audit',origin.audit],['study',origin.study],
                      ['paired_with','unrelated'],['prep',0],['version','1.8']]){
   const prev=spec[k]
   spec[k]=v
   assert.throws(check)
   if(prev===undefined)delete spec[k]
   else spec[k]=prev
 }
 origin.audit=null
 assert.throws(check)
})

test('提高学习率要同时验证两组，初始化对照有利也不能抵消随机组的反例',()=>{
 const vm=require('node:vm'),read=name=>fs.readFileSync(path.join(__dirname,'../doc/research',name),'utf8')
 const view=read('viewer.js'),system=read('system-view.js')
 const code=view.slice(view.indexOf('function pairedRows('),view.indexOf('function previousResult('))+
   system.slice(system.indexOf('function windowPairs('),system.indexOf('function windowProgress('))
 const seeds=[17,29,43],spec={design:'next_rate',primary:'LX'}
 const score={E:.73,J:.72,LX:.81,NX:.74,NJ:.77,NI:.67,NR:.68,LI:.83,LR:.7}
 const design=Object.keys(score).map(k=>[k,k]),plan={design,contrasts:[
   ['LX','NX'],['LR','NR'],['LI','NI'],['LX','E'],['LX','J']]}
 const {windowMain,windowPairs}=vm.runInNewContext(mechanismCode(system)+code+';({windowMain,windowPairs})',{
   safe:s=>s,signed:x=>x.toFixed(6),windowPlan:()=>plan,seeds,sub:s=>s,table:()=>'',num:x=>x
 })
 const run={rows:design.flatMap(([arm])=>seeds.map(seed=>({arm,seed,expected_steps:16,
   val_auc:score[arm],val_ap:score[arm]-.1,parameters:7,peak_bytes:20,card_hours:.5})))}
 const show=()=>windowMain({run,spec})
 assert.equal(show(),'')
 run.verified=true
 assert.match(show(),/建议换范围复验/)
 assert.match(show(),/LR − NR 的平均 ΔAUC 0.020000/)
 assert.match(windowPairs(run,design,spec),/NX、NI、LX、LI 另有两轮/)
 const low=run.rows.find(r=>r.arm==='NR'),high=run.rows.find(r=>r.arm==='LR')
 high.val_ap=low.val_ap
 assert.match(show(),/未稳定提高的比较为 LR − NR/)
 plan.contrasts[1]=['LX','NR']
 assert.equal(show(),'')
})

test('核账过的技术中止只允许衔接已绑定的新图，旧批次不获得结果',async()=>{
 const vm=require('node:vm')
 const view=fs.readFileSync(path.join(__dirname,'../doc/research/viewer.js'),'utf8')
 const code=view.slice(view.indexOf('function checkTraining('),view.indexOf('function checkBridge('))
 const seeds=[17,29,43],pilotState={settled:1,failed:1,queued:1,started:1}
 const checkTraining=vm.runInNewContext(code+';checkTraining',{seeds,pilotState})
 const plans=[{key:'weekpair',design:[['arm','A','主候选']]}]
 const prior=Array.from({length:4},()=>({date:'2026-01-01T00:00:00Z',verified:true,rows:[]}))
 const make=(key,prep)=>({key,prep,study:hash(key),design:'weekpair',interval:300,
   version:'1.9',pools:[8],diagnostic_until:0,audit:null})
 const one=make('first',0),two=make('second',1)
 const defs={preparations:[['yambda_5b','dense',[12,13]],['yambda_5b','recent',[13]]],studies:[one,two]}
 const batch=(study,sec)=>({progress:{study,date:new Date((t+sec)*1000).toISOString().replace('.000',''),
   verified:false,stop:false,queries:0,predictions:0,rows:seeds.map(seed=>({arm:'arm',seed,state:'queued'}))},
   pools:[[]],phases:[null,null,null]})
 const a=batch(one.study,20),b=batch(two.study,30),rows=a.progress.rows
 a.progress.stop=true
 Object.assign(rows[0],{state:'settled',exit_code:0,card_hours:0.5})
 Object.assign(rows[1],{state:'failed',exit_code:137,card_hours:0.25})
 const raw={schema:1,at:t+80,preparations:defs.studies.map(()=>[t-10,t,'done',null]),batches:[a,b]}
 raw.digest=hash(JSON.stringify(monitor.payload(raw)))
 const check=()=>monitor.validate(raw,null,defs,plans,prior,checkTraining,hash)
 await assert.rejects(check)
 const pin=hash(JSON.stringify(['closed-failure-v1',one.study,two.study,a.progress.date,[
   ['arm',17,'settled',0,'3fe0000000000000'],['arm',29,'failed',137,'3fd0000000000000'],['arm',43,'queued',null,null]]]))
 two.after_failure=pin
 assert.ok(await check())
 assert.equal(a.progress.verified,false)
 rows[0].card_hours-=0.01
 await assert.rejects(check)
 rows[0].card_hours=0.5
 rows[2].state='started'
 await assert.rejects(check)
 rows[2].state='queued'
 two.after_failure=hash('其他任务')
 await assert.rejects(check)
 assert.throws(()=>checkTraining(b.progress,a.progress,null,two.study,plans[0].design,'五窗',[],false,true))
})

test('NEXT 入口只接受真实同窗主候选，不能把同名监督臂、待办或其他批次变成执行快照',()=>{
 const vm=require('node:vm')
 const view=fs.readFileSync(path.join(__dirname,'../doc/research/viewer.js'),'utf8')
 const code=view.slice(view.indexOf('function nextAttempt('),view.indexOf('function nextMethods('))
 const studies=[{key:'a',design:'next_supervised',primary:'pwm_next_joint'},
   {key:'b',design:'next_full',primary:'pwm_next_joint'}]
 const batches={a:{},b:{}}
 const attempt=vm.runInNewContext(code+';nextAttempt',{systemCatalog:{studies},sysItem:key=>batches[key]??null})
 assert.equal(attempt(),null)
 studies.push({key:'c',design:'next_full',primary:'pwm_next_full'})
 assert.equal(attempt(),null)
 batches.c={run:{verified:false}}
 assert.equal(attempt(),batches.c)
 studies.push({key:'d',design:'next_full',primary:'pwm_next_full'})
 assert.equal(attempt(),null)
})
