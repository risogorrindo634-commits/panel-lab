// 07§5.4、04§4。看板怎样读统一登记：目标层级、当前攻坚、比较表的合并规则与反例，只用虚构读数。
//   node --test tests/registry_view.cjs
'use strict'
const {test}=require('node:test')
const assert=require('node:assert/strict')
const fs=require('node:fs'),path=require('node:path')
const viewer=fs.readFileSync(path.join(__dirname,'../doc/research/viewer.js'),'utf8')
const part=name=>viewer.split('// <'+name+'>\n')[1].split('// </'+name+'>\n')[0]
const core=new Function(part('registry-core')+'return registryCore')()
const catalog=new Function(part('mission-catalog')+'return missionCatalog')()

const rung=(goal,result,confirmation=null,task='drop_50')=>({goal,task,result,confirmation,seeds:null})
const book=(...ladders)=>({questions:ladders.map((ladder,i)=>({id:'Q-000'+(i+1),ladder,decisions:[]})),comparisons:[]})
const pair=(reference,extra={})=>({question:'Q-0001',execution:'X-0001',batch:1,anchor:11,arm:'candidate-drop_50',task:'drop_50',reference,usable:true,quoted:false,
  auc:{mean:.01,deltas:[.01,.01,.01]},ap:{mean:.01,deltas:null},...extra})

test('够到一次不算过，稳定复验才移到下一级',()=>{
 const stages=catalog.stages
 assert.equal(core.current(book([rung('G0','reached','初步观察')]),stages).goal,'G0')
 assert.equal(core.current(book([rung('G0','not_reached')],[rung('G0','reached','稳定复验')]),stages).goal,'G1')
})
test('别的任务达到不算主任务达到',()=>{
 assert.equal(core.current(book([rung('G0','reached','稳定复验','drop_75')]),catalog.stages).goal,'G0')
})
test('全部稳定后没有当前攻坚，最终挑战不由登记推导',()=>{
 const all=catalog.stages.filter(s=>!s.formal).map(s=>rung(s.key,'reached','稳定复验'))
 assert.equal(core.current(book(all),catalog.stages),null)
})
test('缺对照不写成没够到，也不盖过真实读数',()=>{
 assert.equal(core.level(book([rung('G1','missing_control')]),'G1').best.result,'missing_control')
 assert.equal(core.level(book([rung('G1','missing_control')],[rung('G1','not_reached')]),'G1').best.result,'not_reached')
 assert.equal(core.level(book([]),'G1').best,null)
})
test('同一次执行的各对照合成一行，有回执的读数取代引述',()=>{
 const b={questions:[],comparisons:[pair('tree',{quoted:true,auc:{mean:-.01,deltas:null}}),pair('random_init'),pair('tree',{auc:{mean:.02,deltas:[.02]}}),
  pair('random_init',{arm:'variant0-drop_50'}),pair('ablation',{task:'drop_75'})]}
 const rows=core.rows(b,'drop_50')
 assert.equal(rows.length,1)
 assert.equal(rows[0].by.tree.auc.mean,.02)
 assert.deepEqual(Object.keys(rows[0].by).sort(),['random_init','tree'])
 assert.equal(core.rows(b,'drop_50',false).length,2)
})
test('方向逐种子写，没公开就说没公开，小差别不着色',()=>{
 assert.equal(core.direction({deltas:[.1,.2,-.1]}),'2 升 1 降')
 assert.equal(core.direction({deltas:null}),'逐种子未公开')
 assert.deepEqual([.0039,-.0039,.004,-.01].map(core.size),['flat','flat','up','down'])
})
test('最新决定跨问题按时间取',()=>{
 const b=book([],[])
 b.questions[0].decisions=[{id:'V-0001',at:'2026-12-25T01:00:00+00:00'}]
 b.questions[1].decisions=[{id:'V-0002',at:'2026-12-24T01:00:00+00:00'}]
 assert.equal(core.latest(b).question,'Q-0001')
 assert.equal(core.latest(book([])),null)
})

// 科研效能的计数规则：在途不进分母，被取代的旧登记不计，中止批次卡时未知，强树不算网络批次。
const run=(id,batch,extra={})=>({id,design:'D-1',batch,progress:'closed',validity:'usable',attempt:1,rerun:null,cause:null,missing:[],...extra})
const ask=(id,executions,extra={})=>({id,origin:'history',status:'open',undecided:1,change:null,missing_controls:[],decisions:[],ladder:[],
  designs:[{id:'D-1',role:'network'}],executions,...extra})
const ledger=(...questions)=>({questions,comparisons:[],gaps:{absent_batches:[],quoted_only:[],unexplained_repeats:[]}})
const DAY=864e5,NOW=Date.parse('2026-12-26T00:00:00Z')
const feed=(...rows)=>({runs:rows.map(([batch,hours,ago=1,factor='finetune.lr'])=>({batch,hours,factor,date:new Date(NOW-ago*DAY).toISOString()}))})

test('科研效能：在途不进分母，中止算没有产出，中止的卡时按未知',()=>{
 const b=ledger(ask('Q-0001',[run('X-1',1),run('X-2',2,{progress:'stopped',validity:'pending'}),run('X-3',3,{progress:'running',validity:'pending'})]),
  ask('Q-0002',[run('X-4',4,{progress:'stopped',validity:'pending'})],{undecided:0}))
 const e=core.efficiency(b,feed([1,5,3]),NOW)
 assert.deepEqual([e.lost,e.lostBatches,e.controls],[[2,3],[2,4],[1,1]])
 assert.deepEqual(e.waits.map(w=>[w.id,w.days,w.hours]),[['Q-0001',3,5],['Q-0002',null,null]])
})
test('科研效能：重跑按原因、次数和历史重复认，卡时按批次加总',()=>{
 const b=ledger(ask('Q-0001',[run('X-1',1),run('X-2',2,{cause:'implementation'}),run('X-3',3,{attempt:2}),run('X-4',4)]))
 b.gaps.unexplained_repeats=[{batches:[1,4],identical:true}]
 const e=core.efficiency(b,feed([1,5],[2,1],[3,2],[4,2]),NOW)
 assert.deepEqual([e.repeats,e.repeatHours,e.total],[[3,4],5,10])
})
test('被原始回执取代的旧登记不计数，只有文字出处的旧登记照常计数',()=>{
 const old={missing:['evidence'],validity:'incomparable'}
 const b=ledger(ask('Q-0001',[run('X-1',58,old),run('X-2',58),run('X-3',59,old)]))
 assert.deepEqual(core.runs(b).map(x=>x.superseded),[true,false,false])
})
test('强树不算网络批次，缺对照的设计不算齐全',()=>{
 const b=ledger(ask('Q-0001',[run('X-1',1),run('X-2',2,{design:'D-2'})],{designs:[{id:'D-1',role:'network'},{id:'D-2',role:'tree'}],missing_controls:[{design:'D-1'}]}))
 const e=core.efficiency(b,feed([1,5]),NOW)
 assert.deepEqual([e.lost,e.controls],[[0,1],[0,1]])
})
test('失效的结论不算有结论，待下结论也不算',()=>{
 const b=ledger(...['support','insufficient','pause','needs_review','open'].map((status,i)=>ask('Q-000'+i,[],{status})))
 assert.deepEqual(core.efficiency(b,null,NOW).decided,[3,5])
})
test('回传与登记对不上的批次两边都列，没有回传时卡时给空值不给零',()=>{
 const b=ledger(ask('Q-0001',[run('X-1',1),run('X-2',2)]))
 assert.deepEqual(core.efficiency(b,feed([1,5],[9,1]),NOW).unmatched,{feed:[9],book:[2]})
 const none=core.efficiency(b,null,NOW)
 assert.deepEqual([none.total,none.repeatHours,none.unmatched,none.waits[0].days],[null,null,null,null])
})
test('分母小于 5 不写百分比，分母为零写没有数据',()=>{
 assert.deepEqual([[1,4],[1,5],[0,0]].map(core.share),['1 / 4','1 / 5，20.0%','还没有数据'])
})
test('反方向只认同一因素且两端对调',()=>{
 const one=(id,factor,control,value)=>ask(id,[],{change:{factor,control,value}})
 const b=ledger(one('Q-0001','a',0,1),one('Q-0002','a',1,0),one('Q-0003','b',1,0),one('Q-0004','a',0,2),ask('Q-0005',[]))
 assert.deepEqual(b.questions.map(q=>core.reverse(b,q).map(x=>x.id)),[['Q-0002'],['Q-0001'],[],[],[]])
})

// 2026-12-26 线上公开登记与回传的节选。数字由设计文档试算时另行算出，口径变了这里要先失败。
test('科研效能与线上数据的手工试算一致',()=>{
 const live=JSON.parse(fs.readFileSync(path.join(__dirname,'fixtures/efficiency-20261226.json'),'utf8'))
 const e=core.efficiency(live.registry,live.research,NOW)
 assert.deepEqual([e.decided,e.planned,e.controls,e.lost,e.repeats],[[0,11],[0,11],[5,24],[4,33],[5,33]])
 assert.deepEqual(e.lostBatches,[39,49,66,67])
 assert.equal(e.total.toFixed(1),'127.5')
 assert.equal((100*e.repeatHours/e.total).toFixed(1),'6.1')
 assert.deepEqual(e.factors.slice(0,2).map(([k,v])=>[k,(100*v/e.total).toFixed(1)]),[['model.tokenizer','38.5'],['finetune.history_aux','25.6']])
 assert.deepEqual(e.unmatched,{feed:[],book:[]})
 assert.equal(core.runs(live.registry).filter(x=>x.superseded).length,2)
})
