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

const MAIN='yambda_5b'
const rung=(goal,result,confirmation=null,task='drop_50',dataset=MAIN)=>({goal,task,dataset,result,confirmation,seeds:null})
const book=(...ladders)=>({questions:ladders.map((ladder,i)=>({id:'Q-000'+(i+1),ladder,decisions:[],executions:[],designs:[]})),comparisons:[]})
const pair=(reference,extra={})=>({question:'Q-0001',execution:'X-0001',batch:1,anchor:11,arm:'candidate-drop_50',task:'drop_50',reference,usable:true,quoted:false,
  auc:{mean:.01,deltas:[.01,.01,.01]},ap:{mean:.01,deltas:null},...extra})

test('够到一次不算过，稳定复验才移到下一级',()=>{
 const stages=catalog.stages
 assert.equal(core.current(book([rung('G0','reached','初步观察')]),stages,MAIN).goal,'G0')
 assert.equal(core.current(book([rung('G0','not_reached')],[rung('G0','reached','稳定复验')]),stages,MAIN).goal,'G1')
})
test('别的任务达到不算主任务达到',()=>{
 assert.equal(core.current(book([rung('G0','reached','稳定复验','drop_75')]),catalog.stages,MAIN).goal,'G0')
})
test('全部稳定后没有当前攻坚，最终挑战不由登记推导',()=>{
 const all=catalog.stages.filter(s=>!s.formal).map(s=>rung(s.key,'reached','稳定复验'))
 assert.equal(core.current(book(all),catalog.stages,MAIN),null)
})
test('缺对照不写成没够到，也不盖过真实读数',()=>{
 assert.equal(core.level(book([rung('G1','missing_control')]),'G1',MAIN).best.result,'missing_control')
 assert.equal(core.level(book([rung('G1','missing_control')],[rung('G1','not_reached')]),'G1',MAIN).best.result,'not_reached')
 assert.equal(core.level(book([]),'G1',MAIN).best,null)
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

test('中止的原因不当成重跑原因',()=>{
 const [halted,again]=core.runs(ledger(ask('Q-0001',[run('X-1',1,{progress:'stopped',cause:'technical'}),run('X-2',2,{cause:'implementation'})])))
 assert.deepEqual([halted.cause,halted.halt,again.cause,again.halt],[null,'technical','implementation',null])
})
test('登记入口不证明登记时点，缺证据的单列，不能算事先登记或补登',()=>{
 const b=ledger(ask('Q-0001',[]),...['Q-0002','Q-0003','Q-0004'].map(id=>ask(id,[],{origin:'registered'})))
 const count=()=>{const e=core.efficiency(b,null,NOW);return [e.planned,e.unverified]}
 assert.deepEqual(count(),[[0,4],3])
 b.registration={'Q-0002':'before','Q-0003':'after'}
 assert.deepEqual(count(),[[1,4],1])
 assert.deepEqual(b.questions.map(q=>core.registration(b,q)),['history','before','after','unknown'])
})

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

// 数据集、路线和走势。
const world=()=>({at:0,gaps:{absent_batches:[],quoted_only:[],unexplained_repeats:[]},questions:[
 ask('Q-0001',[run('X-1',1),run('X-2',2)],{status:'oppose',change:{factor:'finetune.lr',control:1,value:2},ladder:[rung('G0','not_reached')],
  decisions:[{id:'V-0001',outcome:'oppose',at:'2026-12-25T01:00:00Z'},{id:'V-0002',outcome:'oppose',at:'2026-12-25T02:00:00Z'}],designs:[{id:'D-1',role:'network',dataset:MAIN,anchor:11}]}),
 ask('Q-0002',[run('Y-1',3,{design:'D-2'}),run('Y-2',4,{design:'D-2',progress:'stopped',validity:'pending'})],{change:{factor:'other',control:1,value:2},
  ladder:[rung('G0','reached','稳定复验','drop_50','vk_lsvd')],designs:[{id:'D-2',role:'network',dataset:'vk_lsvd',anchor:11}]})],
 comparisons:[['X-1',1,.01],['X-2',2,-.02],['Y-1',3,.5]].map(([execution,batch,mean])=>pair('random_init',{execution,batch,auc:{mean,deltas:[mean]}}))})
const SEEDS=[{title:'预训练',aim:'',parent:null,factors:[]},{title:'微调',aim:'',parent:'预训练',factors:['finetune.lr']}]

test('别的数据集够到，不算主数据集够到',()=>{
 const b=world()
 assert.equal(core.current(b,catalog.stages,MAIN).goal,'G0')
 assert.equal(core.level(b,'G0',MAIN).stable,false)
 assert.equal(core.level(b,'G0','vk_lsvd').stable,true)
})
test('比较表按数据集筛选，不筛时写明各自的数据集',()=>{
 assert.deepEqual(core.rows(world(),'drop_50',true,MAIN).map(r=>r.batch),[2,1])
 assert.deepEqual(core.rows(world(),'drop_50').map(r=>r.dataset),['vk_lsvd',MAIN,MAIN])
})
test('没有登记路线时按改动因素临时归类，归不进去的单独列出，不写结论',()=>{
 const got=core.routes(world(),SEEDS)
 assert.equal(got.provisional,true)
 assert.deepEqual(got.list.map(r=>[r.id,r.parent,r.depth,r.family.map(q=>q.id)]),[['S-1',null,0,['Q-0001']],['S-2','S-1',1,['Q-0001']]])
 assert.deepEqual(got.loose.map(q=>q.id),['Q-0002'])
 assert.equal(core.verdict(got.list[1],MAIN),null)
})
test('登记了路线就以登记为准，结论按数据集分开，失效的写待复核',()=>{
 const route=(id,parent,questions,extra={})=>({id,parent,title:id,aim:'',questions,current:{},verdicts:[],...extra})
 const b={...world(),routes:[route('R-0001',null,[]),route('R-0002',null,['Q-0002']),route('R-0003','R-0001',['Q-0001'],
  {current:{[MAIN]:{verdict:'W-0001',status:'needs_review'}},verdicts:[{id:'W-0001',state:'stop',cause:'refuted'}]})]}
 const {list,loose,provisional}=core.routes(b,SEEDS)
 assert.deepEqual([list.map(r=>r.id),loose,provisional],[['R-0001','R-0003','R-0002'],[],false])
 assert.equal(core.verdict(list[1],MAIN).status,'needs_review')
 assert.equal(core.verdict(list[1],'vk_lsvd'),null)
})
test('按时间排：有回传的倒序，中止的不猜日期；北京时间跨日',()=>{
 const got=core.calendar(world(),feed([1,2,3],[2,4,2],[3,1,1]))
 assert.deepEqual([got.dated.map(x=>x.batch),got.undated.map(x=>x.batch)],[[3,2,1],[4]])
 assert.equal(core.day('2026-12-25T16:00:00Z'),'2026-12-26')
})
test('走势只算一个数据集的卡时，最好一次只升不降',()=>{
 const got=core.trend(world(),feed([1,2,3],[2,4,2],[3,1,1]),'random_init',MAIN)
 assert.deepEqual(got.map(p=>[p.batch,p.spent,p.value,p.best]),[[1,2,.01,.01],[2,6,-.02,.01]])
 assert.deepEqual(core.trend(world(),null,'tree',MAIN),[])
})
test('逐日统计：同一问题当天改写几次结论只算一次',()=>{
 const got=core.daily(world(),feed([1,2,3],[2,4,1]))
 assert.deepEqual(got.map(d=>[d.day,d.batches,d.hours,d.decided]),[['2026-12-25',1,4,1],['2026-12-23',1,2,0]])
})

// 三步一条路：起点不成立，第二步转折，第三步稳定；另有一条支路和一个没有结果的起点。
const LINE=()=>{
 const node=(id,question,after,settings,extra={})=>({id,question,after,settings,dataset:MAIN,designs:[id],via:after?'candidate':null,via_changes:[],changes:[],source:'recipe',title:null,reason:null,author:null,step:null,...extra})
 const q=(n,rungs,change)=>({id:'Q-000'+n,change,decisions:[],ladder:rungs.map(r=>({...r,recipe:'r'+n})),designs:[{id:'D-000'+n,dataset:MAIN,recipe:'r'+n,anchor:11,seeds:[1,2],role:'network'}],
  executions:n===5?[]:[{id:'X-000'+n,design:'D-000'+n,batch:n,validity:'usable',progress:'closed',missing:[],attempt:1}]})
 const c=(n,reference,deltas,arm='candidate-drop_50')=>pair(reference,{question:'Q-000'+n,execution:'X-000'+n,batch:n,arm,auc:{mean:deltas.reduce((x,y)=>x+y)/deltas.length,deltas}})
 const move=(factor,before,after,tested=true)=>({factor,before,after,tested})
 return {questions:[q(1,[rung('G0','not_reached')],{factor:'lr',control:1,value:3}),q(2,[rung('G0','reached','初步观察')]),q(3,[rung('G0','reached','稳定复验'),rung('G1','not_reached')]),
   q(4,[rung('G0','reached','稳定复验')]),q(5,[])],
  comparisons:[c(1,'ablation',[.1,-.1]),c(2,'ablation',[.1,.1]),c(2,'ablation',[.2,.1],'variant0-drop_50'),c(3,'ablation',[.1,.2]),c(3,'tree',[-.01,-.02]),c(4,'ablation',[-.1,-.1]),c(4,'tree',[-.04,-.05])],
  steps:[node('D-0001','Q-0001',null,{lr:3,ep:10}),node('D-0002','Q-0002','D-0001',{lr:3,ep:10,fz:10},{changes:[move('fz',1,10)]}),
   node('D-0003','Q-0003','D-0002',{lr:3,ep:2,fz:2,wd:5},{via:'variant0',via_changes:[move('ep',10,2,false)],changes:[move('fz',1,2),move('wd',1,5,false)]}),
   node('D-0004','Q-0004','D-0002',{lr:3,ep:2,fz:1},{changes:[move('obj','a','b')]}),node('D-0005','Q-0005',null,null)]}
}
test('路径从走得最远的一步往回连，不成立的起点也保留，其余是支路',()=>{
 const {list,idle}=core.paths(LINE())
 assert.equal(list.length,1)
 assert.deepEqual(list[0].steps.map(s=>[s.id,s.turn,s.pair]),[['D-0001',false,'mixed'],['D-0002',true,'up'],['D-0003',false,'up']])
 assert.deepEqual([list[0].end.level,list[0].branches.map(b=>[b.id,b.join])],['G0',[['D-0004','D-0002']]])
 assert.deepEqual(idle.map(n=>n.id),['D-0005'])
})
test('没查清的只列终点还在沿用的改动，变体有配对证据就不列',()=>{
 assert.deepEqual(core.paths(LINE()).list[0].doubts.map(d=>[d.factor,d.why]),[['lr','mixed'],['wd','untested']])
 const b=LINE()
 b.comparisons.find(c=>c.arm.startsWith('variant0')).auc={mean:0,deltas:[.1,-.1]}
 assert.deepEqual(core.paths(b).list[0].doubts.map(d=>d.factor),['lr','wd','ep'])
})
test('别的数据集够到更高也不当终点，旧快照没有来历时不猜',()=>{
 const b=LINE()
 b.steps.push({...b.steps[2],id:'D-0006',question:'Q-0006',designs:['D-0006'],after:'D-0003',dataset:'vk_lsvd'})
 b.questions.push({...b.questions[2],id:'Q-0006',ladder:['G0','G1'].map(g=>({...rung(g,'reached','稳定复验','drop_50','vk_lsvd'),recipe:'r6'})),
  designs:[{...b.questions[2].designs[0],id:'D-0006',dataset:'vk_lsvd',recipe:'r6'}],executions:[{...b.questions[2].executions[0],id:'X-0006',design:'D-0006',batch:6}]})
 const {list}=core.paths(b)
 assert.deepEqual([list[0].end.id,list[0].branches.map(n=>n.id)],['D-0003',['D-0004','D-0006']])
 assert.equal(core.paths({...b,steps:undefined}),null)
})
