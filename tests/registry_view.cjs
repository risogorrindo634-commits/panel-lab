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
