// 02 §3–4、04 §1。构造的分数只在进程内验证导航和公开证据的边界。
'use strict'
const {test}=require('node:test')
const assert=require('node:assert/strict')
const fs=require('node:fs')
const path=require('node:path')
const src=fs.readFileSync(path.join(__dirname,'../doc/research/benchmark.js'),'utf8')
const bm=Function(src+'\nreturn researchBenchmark')()
const formal=()=>({verified:true,stop:false,date:'2026-01-01',
 evidence:[23,27].flatMap(week=>['moe','frozen','same_input'].map(factor=>({
    week,factor,candidate:'joint_E',reference:factor==='moe'?'joint_J':'tree_A',
    n_pairs:3,mean_d_auc:factor==='moe'?0.8:0.01,mean_d_ap:-0.02,direction:'持平',verdict:'未通过'
 })))})
const catalog={datasets:{yambda_5b:'Yambda 5B',vk_lsvd:'VK-LSVD'},reports:[]}
const one=n=>({study:'study'+n,key:'r'+n,number:n,steps:20,title:'对照',date:'2026-01-02',
 scope:{id:'1.6',contract:'1.6',dataset:'Yambda 5B',task:'drop_50',split:'train_holdout',
   anchors:[11,13,15,17,19],holdout:19,seeds:[17,29,43]},
 primary:'p',tag:'P',arms:['joint_E','joint_J','p','other'],
 ready:true,bound:true,complete:true,verified:true,stop:false,queries:0,predictions:0,audited:true,
 scores:{auc:0.63,ap:0.39,fixedAuc:0,fixedAp:0.01,treeAuc:-0.02}})
const group=rows=>bm.history([rows],JSON.stringify)
const recent=(patch={},run={},means=null,mode='recent')=>bm.windowStudy({
   key:'y4',study:'w',task:'drop_50',version:'1.6',primary:'p',audit:'a',...patch
 },['yambda_5b',mode,[16,17,18,19]],{...one(4),study:'w',rows:[{expected_steps:10}],...run},
 means??[{arm:'joint_E',auc:0.6,ap:0.4},{arm:'other',auc:0.99,ap:0.98},{arm:'p',auc:0.65,ap:0.32}])

test('只展示两项强树，两个相同配置不会变成两次独立验证',()=>{
 const report=bm.historical(formal())
 assert.deepEqual(report.periods.map(p=>p.anchor),[23,27])
 for(const p of report.periods){
   assert.equal(p.metrics,null)
   assert.deepEqual(Object.keys(p.contrasts),['frozen','same_input'])
   assert.equal(p.contrasts.frozen.mean_d_auc,0.01)
   assert.ok(bm.tie(p))
 }
 assert.equal(bm.gap({mean_d_auc:0.2}),0)
 assert.equal(bm.gap({mean_d_auc:null}),null)
 assert.equal(bm.gap({mean_d_auc:0}),0.2)
})

test('跨期不完整、未核验、已停止或混入其他问题都不给分',()=>{
 for(const change of [x=>x.stop=true,x=>x.verified=false,x=>x.evidence.pop(),
   x=>x.evidence[1].candidate='later',x=>x.evidence[1].mean_d_auc=true,
   x=>x.evidence[1].n_pairs=1,x=>x.evidence[1].factor='same_input']){
   const x=formal()
   change(x)
   assert.equal(bm.historical(x),null)
 }
})

test('历史曲线不跨数据、人群、契约、参考树、留出或任务拼接',()=>{
 const a=one(1),b=one(2)
 for(const [k,v] of Object.entries({dataset:'other',population:'all',contract:'1.4',tree:'b',
   split:'locked',task:'other',seeds:[17],anchors:[19],version:'other',protocol:'b'})){
   assert.deepEqual(group([a,{...b,scope:{...b.scope,[k]:v}}]),[])
 }
 assert.deepEqual(group([a,{...b,study:a.study}]),[])
 assert.equal(group([a,b])[0].points[0].fixed.auc,0)
 assert.equal(group([{...a,audited:false}])[0].points[0].tree,null)
})

test('失败、未决、无绑定和非法数值形成断点，不取局部最优替代',()=>{
 for(const patch of [{verified:false},{complete:false},{stop:true},{bound:false},{ready:false},
     {primary:'other'},{scores:{auc:0.9,ap:Infinity}},{queries:1},{predictions:1}]){
   const pts=group([one(1),{...one(2),...patch},one(3)])[0].points
   assert.equal(pts[1].metrics,null)
   assert.equal(pts[1].fixed,null)
   assert.equal(pts[1].tree,null)
   assert.deepEqual(bm.segments(pts,'ap').map(c=>c.map(p=>p.i)),[[0],[2]])
 }
})

test('按主候选取值，换窗不复用历史强树或容量核对',()=>{
 const p=recent().points[0]
 assert.deepEqual(p.metrics,{auc:0.65,ap:0.32})
 assert.equal(p.tree,null)
 assert.ok(p.fixed.auc>0&&p.fixed.ap<0)
 assert.equal(recent({}, {},null,'capacity'),null)
 assert.equal(recent({study:'u'}),null)
 for(const r of [recent({audit:null}),recent({primary:'missing'}),recent({}, {verified:false}),
   recent({}, {queries:1}),recent({}, {stop:true}),recent({}, {},[])]){
   assert.equal(r.points[0].metrics,null)
   assert.equal(r.points[0].arms,null)
 }
})

test('默认末期，缺失的阶段、状态和无效深链接不会回退到另一份数据',()=>{
 const all=bm.assemble(catalog,formal(),group([one(1)]),[recent()],[{dataset:'third'}])
 assert.equal(bm.select(all,[]).period.anchor,27)
 assert.equal(bm.select(all,['yambda_5b','out_of_time','e','23']).period.anchor,23)
 assert.equal(bm.select(all,['yambda_5b','locked']).chosen,undefined)
 assert.equal(bm.select(all,['third']).chosen,undefined)
 assert.equal(bm.select(all,['vk_lsvd','train_holdout']).chosen,undefined)
 for(const p of [['x'],['yambda_5b','toString'],['yambda_5b','locked','e'],
    ['yambda_5b','out_of_time','e','20'],['vk_lsvd','train_holdout','y4'],
    ['yambda_5b','train_holdout','y4','23'],['yambda_5b','out_of_time','e','23','extra']]){
   assert.equal(bm.select(all,p),null)
 }
 assert.throws(()=>bm.assemble(catalog,null,[],[recent(),recent()],[]),/重复/)
})

test('新增数据集单独选取独立锁定证据，不借给其他数据或历史轮次',()=>{
 const extra={datasets:{...catalog.datasets,third:'第三组'},reports:[{
   evidence:'abc',dataset:'third',task:'up',phase:'locked',periods:[{anchor:7,metrics:{auc:0.63}}]}]}
 const all=bm.assemble(extra,formal(),[],[],[])
 assert.equal(bm.select(all,['third','locked']).period.metrics.auc,0.63)
 assert.equal(bm.select(all,['third','train_holdout']).chosen,undefined)
 assert.equal(bm.select(all,['yambda_5b','locked']).chosen,undefined)
})
