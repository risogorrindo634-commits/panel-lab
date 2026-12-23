// 02§8、07§5。算法地图的状态推导规则与反例，只用虚构读数。
//   node --test tests/algorithm_map.cjs
'use strict'
const {test}=require('node:test')
const assert=require('node:assert/strict')
const fs=require('node:fs'),path=require('node:path')
// 规则和页面是同一段代码：按标记从 viewer.js 里取出来执行。
const viewer=fs.readFileSync(path.join(__dirname,'../doc/research/viewer.js'),'utf8')
const block=viewer.split('// <algorithm-core>\n')[1].split('// </algorithm-core>\n')[0]
const core=new Function(block+'return algorithmCore')()

const up=[[.71,.31],[.72,.32],[.73,.33]],base=[[.70,.30],[.71,.31],[.72,.32]],higher=[[.74,.34],[.75,.35],[.76,.36]]
const split=[[.71,.29],[.72,.30],[.73,.31]]
const rows=arms=>Object.entries(arms).flatMap(([arm,values])=>values.map((v,i)=>({arm,seed:core.seeds[i],state:'settled',val_auc:v[0],val_ap:v[1]})))
const batch=(key,anchor,arms,extra={})=>({key,anchor,verified:true,stop:false,excluded:false,rows:rows(arms),...extra})
const pair={type:'contrast',candidate:'cand',reference:'ref',label:'虚构对照'}
const catalog=(node,hypothesis={})=>({
 dimensions:[{id:'d1'}],routes:[{id:'d1.r',dim:'d1'}],
 nodes:[{id:'d1.r.n',route:'d1.r',goals:['G0'],...node}],
 hypotheses:[{id:'H-X1',priority:'P0',links:['d1.r.n'],goals:['G0'],...hypothesis}]
})
const status=(node,batches)=>core.derive(catalog(node),{batches}).byId['d1.r.n']

test('单批正向只算初步有效，两批两个时点同向才算稳定有效',()=>{
 const one=batch('a','w1',{cand:up,ref:base})
 assert.equal(status({evidence:[pair]},[one]).status,'early')
 assert.deepEqual(status({evidence:[pair]},[one]).flags,['单一评测时点'])
 const same=batch('b','w1',{cand:higher,ref:base})
 assert.equal(status({evidence:[pair]},[one,same]).status,'early')
 const other=batch('b','w2',{cand:higher,ref:base})
 assert.equal(status({evidence:[pair]},[one,other]).status,'stable')
})
test('负向与混合分开，两项指标方向不一致记混合',()=>{
 assert.equal(status({evidence:[pair]},[batch('a','w1',{cand:base,ref:up})]).status,'negative')
 assert.equal(status({evidence:[pair]},[batch('a','w1',{cand:split,ref:base})]).status,'mixed')
})
test('复用同一训练的读数只计一次，不能凑成稳定',()=>{
 const got=status({evidence:[pair]},[batch('a','w1',{cand:up,ref:base}),batch('b','w2',{cand:up,ref:base})])
 assert.equal(got.status,'early')
 assert.equal(got.counts.pos,1)
 assert.equal(got.primary[1].duplicateOf,'a')
})
test('未核验、停发、排除计分和缺种子的批次不点亮节点',()=>{
 const arms={cand:up,ref:base}
 for(const extra of [{verified:false},{stop:true},{excluded:true}]){
  assert.equal(status({evidence:[pair],code:['x.py']},[batch('a','w1',arms,extra)]).status,'coded')
 }
 assert.equal(status({evidence:[pair]},[batch('a','w1',{cand:up.slice(0,2),ref:base})]).status,'untried')
 const pending=batch('a','w1',arms)
 pending.rows[0].state='started'
 assert.equal(status({evidence:[pair]},[pending]).status,'untried')
})
test('预登记是研究中，有读数后按读数定色并注明另有在研',()=>{
 const plan={type:'plan',recipe:'recipes/x.json',text:'x'}
 assert.equal(status({evidence:[plan]},[]).status,'active')
 const got=status({evidence:[pair,plan]},[batch('a','w1',{cand:up,ref:base})])
 assert.equal(got.status,'early')
 assert.ok(got.flags.includes('另有在研'))
})
test('对照参考和历史文档不能把节点点成有效',()=>{
 const one=[batch('a','w1',{cand:up,ref:base})]
 assert.equal(status({evidence:[{...pair,role:'context'}]},one).status,'mixed')
 assert.equal(status({evidence:[{type:'doc',doc:'x.md',lean:'positive',text:'x'}]},[]).status,'mixed')
})
test('部件有效不点亮假设',()=>{
 const got=core.derive(catalog({evidence:[pair]}),{batches:[batch('a','w1',{cand:up,ref:base})]})
 assert.equal(got.byId['d1.r.n'].status,'early')
 assert.equal(got.byId['H-X1'].status,'untried')
})
test('高价值空白只给尚无实验的节点',()=>{
 const bare=catalog({})
 assert.ok(core.gapScore(bare,core.derive(bare,{batches:[]}),'d1.r.n')>0)
 const lit=catalog({evidence:[pair]})
 assert.equal(core.gapScore(lit,core.derive(lit,{batches:[batch('a','w1',{cand:up,ref:base})]}),'d1.r.n'),0)
})
test('没挂到节点的实验臂会列出来',()=>{
 const got=core.derive(catalog({evidence:[pair]}),{batches:[batch('a','w1',{cand:up,ref:base,fresh:up})]})
 assert.deepEqual(got.unclassified,[{arm:'fresh',batches:['a']}])
})
test('现行目录在没有任何数据时不点亮任何有效或负向节点',()=>{
 const real=JSON.parse(fs.readFileSync(path.join(__dirname,'../doc/research/algorithm-map.json'),'utf8'))
 const got=core.derive(real,{batches:[]})
 assert.equal(got.totals.total,real.nodes.length)
 for(const key of ['stable','early','negative'])assert.equal(got.totals.counts[key],0)
})
