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

// 只执行基准视图函数。任务说明不能给空阶段补上一条成绩。
const viewSource='const datasetCatalog='+fs.readFileSync(path.join(__dirname,'../doc/research/datasets.json'),'utf8')+'\n'+fs.readFileSync(path.join(__dirname,'../doc/research/benchmark-view.js'),'utf8')
const viewWithTable=table=>Function('researchBenchmark','num','safe','code','ext','a','table','sub','repo','signed',
 viewSource+'\nreturn {bmDefinition,bmCoverage}')(
 bm,String,x=>String(x).replaceAll('<','&lt;'),x=>String(x).replaceAll('<','&lt;'),
 url=>url,url=>url,table,String,'',String)
const view=viewWithTable((_,rows)=>JSON.stringify(rows))
const describeTask=(key,task='drop_50')=>view.bmDefinition({key,groups:[]},{task})

test('两套数据共享严格减半判定，单次达到一半已算有效，历史不足和未来不完整均不得判负',()=>{
 const y=describeTask('yambda_5b'),v=describeTask('vk_lsvd')
 for(const html of [y,v]){
   assert.match(html,/drop_50/)
   assert.match(html,/最近 4 周至少 20 次/)
   assert.match(html,/2F &lt; H/)
   assert.match(html,/9 次为正例，10 次为负例/)
   assert.match(html,/历史不足 20 次或未来 4 周未观察完整/)
   assert.match(html,/adapters\/panels\.py/)
 }
 assert.match(y,/50% 或以上，计 1 次有效收听/)
 assert.match(y,/adapters\/yambda\.py/)
 assert.match(v,/达到视频时长的一半，计 1 次有效观看/)
 assert.match(v,/观看超过 10 秒.*只作历史特征/)
 assert.match(v,/adapters\/vk_complete\.py/)
 assert.doesNotMatch(y,/视频/)
})

test('Yambda 的辅助标签与需另行登记的首周扩展不会出现在 VK 或基准比较列表',()=>{
 const y=describeTask('yambda_5b'),v=describeTask('vk_lsvd')
 const all=bm.assemble(catalog,formal(),[],[],[])
 for(const key of ['silent_1w','drop_days_50','drop_75','ratio_02','partial_07_01']){
   assert.ok(y.includes(key))
   assert.ok(!v.includes(key))
   assert.ok(!view.bmCoverage(all,'locked').includes(key))
 }
 assert.match(y,/需单独登记训练视图/)
 assert.match(v,/只生成主任务标签/)
})

test('暂无报告或整批待核验时可读定义，成绩保持为空，链接保留当前任务',()=>{
 const all=bm.assemble(catalog,formal(),[],[recent({audit:null})],[])
 const vk=bm.select(all,['vk_lsvd','locked'])
 assert.equal(vk.chosen,undefined)
 assert.match(view.bmDefinition(vk.d,vk.chosen),/数据集主任务.*drop_50/)
 let rows
 viewWithTable((_,list)=>{rows=list}).bmCoverage(all,'train_holdout')
 assert.match(rows[0][0],/train_holdout\/y4.*收听次数比最近 4 周下降超过 50%/)
 assert.match(rows[1][0],/观看次数比最近 4 周下降超过 50%/)
 assert.deepEqual(rows.map(r=>r.slice(1)),['待整批核验','暂无报告'].map(x=>[x,'—','—','—','—','—']))
})

test('新数据集、新任务和多任务空阶段不套用既有规则，任务名按文本转义',()=>{
 assert.doesNotMatch(describeTask('third'),/50%|收听|观看/)
 assert.match(describeTask('yambda_5b','<alt>'),/&lt;alt>/)
 assert.doesNotMatch(describeTask('yambda_5b','other'),/drop_50|20 次/)
 assert.equal(view.bmDefinition({key:'yambda_5b',groups:[{task:'other'},{task:'drop_50'}]}),'')
 assert.equal(view.bmDefinition({key:'third',groups:[]}),'')
})

test('原论文信号与拟议的用户级标签分开显示，未来任务没有分数或假报告',()=>{
 const y=describeTask('yambda_5b'),v=describeTask('vk_lsvd')
 for(const html of [y,v]){
   assert.match(html,/项目拟新增的任务 · 尚无成绩/)
   assert.match(html,/未来 4 周是否完全没有/)
   assert.match(html,/过去 12 周未/)
   assert.match(html,/benchmark\.md#预测什么/)
   assert.match(html,/contracts\/04_research_contract\.md#2-纯单网与任务/)
   assert.match(html,/benchmark\.md#预训练复用方案/)
 }
 assert.match(y,/huggingface\.co\/datasets\/yandex\/yambda/)
 assert.match(y,/播放超过一半，公开 SANSA 实现与本项目均包含恰好一半/)
 assert.match(y,/constants\.py/)
 assert.match(y,/sansa\/main\.py/)
 assert.doesNotMatch(y,/时间边界待核实/)
 assert.match(v,/时间边界待核实/)
 assert.match(v,/只用首次交互记录/)
 assert.match(v,/尚不能确认历史周/)
 assert.match(v,/打开评论且未点踩/)
 assert.match(v,/huggingface\.co\/datasets\/deepvk\/VK-LSVD/)
 assert.match(v,/为新视频寻找 100 位用户/)
 assert.doesNotMatch(v,/yandex|歌曲/)
 const rows=view.bmCoverage(bm.assemble(catalog,formal(),[],[],[]),'out_of_time')
 assert.doesNotMatch(rows,/完全没有|标记喜欢|新视频|拟新增/)
 assert.doesNotMatch(describeTask('yambda_5b','other'),/拟新增|huggingface/)
})

test('证据排除优先于已结算和高分，不进入基准或固定基线差值',()=>{
 const g=recent({exclusion:'cutoff_and_device'})
 const p=g.points[0]
 for(const key of ['metrics','fixed','tree','arms','steps'])assert.equal(p[key],null)
 assert.match(p.reason,/证据不足/)
 assert.doesNotMatch(JSON.stringify(g),/0\.65|0\.99/)
 const summary=view.bmCoverage([{name:'试验',key:g.dataset,groups:[g]}],'train_holdout')
 assert.match(summary,/仅保留成本/)
})

test('候选任务与论文分列，未知数据集不伪造任务，外部指标不进入正式比较',()=>{
 const data=JSON.parse(fs.readFileSync(path.join(__dirname,'../doc/research/user-tasks.json'),'utf8'))
 const panel=Function('researchBenchmark','num','safe','code','ext','repo','benchmarkIdeas',
   viewSource+'\nreturn bmOutcomes')(bm,String,String,String,(url,text)=>text+' '+url,'',data.tasks)
 const before=bm.assemble(catalog,formal(),[],[],[])
 const y=panel({key:'yambda_5b'}),v=panel({key:'vk_lsvd'})
 assert.equal(panel({key:'other'}),'')
 assert.equal(panel({key:'constructor'}),'')
 assert.match(y,/候选任务 · 5 项/)
 assert.match(v,/候选任务 · 3 项/)
 for(const html of [y,v]){
   assert.match(html,/新.*new_pair_1w/s)
   assert.match(html,/观察不完整均不判负/)
   assert.match(html,/尚未在本项目复现/)
   assert.match(html,/外部参照/)
   assert.doesNotMatch(html,/ΔAUC|bm-metric|达标|已通过/)
 }
 assert.match(y,/reactivate_2w/)
 assert.match(y,/organic_start_1w/)
 assert.match(y,/0\.0647.*0\.0289.*0\.0136.*0\.0217/s)
 assert.match(y,/2505\.22238#page=5/)
 assert.match(y,/2505\.22238#page=6/)
 assert.doesNotMatch(y,/0\.60341|视频推荐|known_author/)
 assert.match(v,/known_author_1w/)
 assert.match(v,/new_share_4w/)
 assert.match(v,/ur0\.01_ir0\.01/)
 assert.match(v,/0\.60341.*0\.58126.*0\.02623/s)
 assert.match(v,/2602\.04567#page=4/)
 assert.doesNotMatch(v,/0\.0647|SASRec|reactivate/)
 const after=bm.assemble(catalog,formal(),[],[],[])
 assert.deepEqual(after,before)
 assert.doesNotMatch(JSON.stringify(after),/new_pair|reactivate|0\.60341|0\.0647/)
})
