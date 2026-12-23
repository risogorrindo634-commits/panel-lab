// 07§5、04§4。首页目标阶梯、当前状态与缺口归类的推导规则与反例，只用虚构读数。
//   node --test tests/mission.cjs
'use strict'
const {test}=require('node:test')
const assert=require('node:assert/strict')
const fs=require('node:fs'),path=require('node:path')
// 规则和页面是同一段代码：按标记从 viewer.js 里取出来执行。
const viewer=fs.readFileSync(path.join(__dirname,'../doc/research/viewer.js'),'utf8')
const part=name=>viewer.split('// <'+name+'>\n')[1].split('// </'+name+'>\n')[0]
const core=new Function(part('mission-core')+'return missionCore')()
const catalog=new Function(part('mission-catalog')+'return missionCatalog')()
const stage=key=>catalog.stages.find(s=>s.key===key)

const seeds=[17,29,43]
const rows=arms=>Object.entries(arms).flatMap(([arm,values])=>values.map((v,i)=>({arm,seed:seeds[i],state:'settled',val_auc:v,val_ap:v/2})))
const batch=(key,anchor,arms,extra={})=>({key,anchor,verified:true,stop:false,excluded:false,rows:rows(arms),...extra})
const up={c:[.71,.72,.73],r:[.70,.71,.72]},higher={c:[.74,.75,.76],r:[.70,.71,.72]},down={c:[.69,.70,.71],r:[.70,.71,.72]}
const reading=list=>core.paired(list,'c','r')

test('停发、未核验、排除计分和缺种子的批次一律不进对照',()=>{
 for(const extra of [{stop:true},{verified:false},{excluded:true}])
  assert.deepEqual(reading([batch('a','w1',up,extra)]),[])
 const short=batch('a','w1',up)
 short.rows=short.rows.slice(1)
 assert.deepEqual(reading([short]),[])
 const failed=batch('a','w1',up)
 failed.rows[0].state='failed'
 assert.deepEqual(reading([failed]),[])
})
test('复用同一训练的读数只计一次',()=>{
 assert.equal(reading([batch('a','w1',up),batch('b','w2',up)]).length,1)
})
test('缺数据是暂无读数，不是未达成',()=>{
 assert.equal(core.level([],stage('G0')),'none')
 assert.equal(core.level(reading([batch('a','w1',down)]),stage('G0')),'unmet')
})
test('稳定复验要两批、两个评测时点全部够到',()=>{
 const g0=stage('G0')
 assert.equal(core.level(reading([batch('a','w1',up)]),g0),'observed')
 assert.equal(core.level(reading([batch('a','w1',up),batch('b','w1',higher)]),g0),'observed')
 assert.equal(core.level(reading([batch('a','w1',up),batch('b','w2',higher)]),g0),'replicated')
 assert.equal(core.level(reading([batch('a','w1',up),batch('b','w2',down)]),g0),'mixed')
})
test('门槛取自 rsi/goals.py：G0 严格大于零，G2 到线即够',()=>{
 assert.equal(core.meets(0,stage('G0')),false)
 assert.equal(core.meets(0.004,stage('G2')),true)
 assert.equal(core.meets(0.0039,stage('G2')),false)
 assert.equal(core.meets(0.2,stage('final')),false)
 assert.equal(core.meets(undefined,stage('G0')),null)
})
test('当前攻坚随证据移动，不固定在 G0',()=>{
 const ladder=schemes=>core.ladder(catalog.stages,{schemes:[{readings:schemes}],trees:[],cross:[]})
 assert.equal(ladder([]).current,'G0')
 assert.equal(ladder(reading([batch('a','w1',up)])).current,'G0')
 assert.equal(ladder(reading([batch('a','w1',up),batch('b','w2',higher)])).current,'G1')
})
test('长期挑战最多记到读数够到，达成与否不在页面判定',()=>{
 const reach=[{batch:'a',period:'w1',auc:.3},{batch:'b',period:'w2',auc:.3}]
 const cross=[{batch:'f1',period:'w3',auc:.3,factor:'same_input'},{batch:'f2',period:'w4',auc:.3,factor:'frozen'}]
 const rows=core.ladder(catalog.stages,{schemes:[],trees:[{readings:reach}],cross}).rows
 assert.equal(rows.find(r=>r.key==='G2').status,'replicated')
 assert.equal(rows.find(r=>r.key==='final').status,'observed')
})
test('历史记录不能读成正在运行',()=>{
 const busy={started:3,queued:2,reserved:0}
 assert.equal(core.batchState(null,busy,false),'none')
 assert.equal(core.batchState({verified:false,stop:false},busy,true),'unknown')
 assert.equal(core.batchState({verified:false,stop:false},busy,false),'running')
 assert.equal(core.batchState({verified:true,stop:false},busy,false),'idle')
 assert.equal(core.batchState({verified:false,stop:true},{started:0,queued:4,reserved:0},true),'blocked')
 assert.equal(core.batchState({verified:false,stop:true},{started:1,queued:0,reserved:0},true),'settling')
})
test('结论缺口按记录归类，有匹配对照时不报缺对照',()=>{
 const o=(verdict,anchor,source='pwm')=>({verdict,anchor,source})
 const entry=(primary,incomplete=0)=>({primary,counts:{incomplete}})
 assert.deepEqual(core.doubts(entry([])),['control','independent'])
 assert.deepEqual(core.doubts(entry([o('mix','w1')],1)),['seeds','split','single','independent'])
 assert.deepEqual(core.doubts(entry([o('pos','w1'),o('neg','w2')])),['windows','independent'])
 assert.deepEqual(core.doubts(entry([o('pos','w1','formal'),o('pos','w2')]),{stopped:true,prereg:true}),['technical','prereg'])
})
