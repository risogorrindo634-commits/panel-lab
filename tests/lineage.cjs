// 07§5、02§8。研究路径的推导规则与反例，只用虚构的实验和读数。
//   node --test tests/lineage.cjs
'use strict'
const {test}=require('node:test')
const assert=require('node:assert/strict')
const fs=require('node:fs'),path=require('node:path')
// 规则和页面是同一段代码：按标记从 viewer.js 里取出来执行。
const viewer=fs.readFileSync(path.join(__dirname,'../doc/research/viewer.js'),'utf8')
const part=name=>viewer.split('// <'+name+'>\n')[1].split('// </'+name+'>\n')[0]
const core=new Function(part('lineage-core')+'return lineageCore')()
const catalog=new Function(part('lineage-catalog')+'return lineageCatalog')()

const edge=(from,to,type)=>({from,to,type})
const sorted=set=>[...set].sort()
// A → B → C 是传承链；X 失败后转到 B，W 是 X 的前序；D 复验 C，E 继承 C；F 只是引用了 C。
const graph=[edge('A','B','inherit'),edge('B','C','combine'),edge('X','B','pivot'),edge('W','X','inherit'),
 edge('C','D','retest'),edge('C','E','inherit'),edge('C','F','cite'),edge('G','C','reuse'),edge('H','C','retry')]

test('成果实验回溯完整传承链，转折只取指向路径的一步，复验和衍生向后找',()=>{
 const t=core.trace(graph,['C'])
 assert.deepEqual(sorted(t.path),['A','B','C'])
 assert.deepEqual(sorted(t.turns),['X'])
 assert.deepEqual(sorted(t.retests),['D'])
 assert.deepEqual(sorted(t.derived),['E'])
 assert.equal(t.role.get('C'),'core')
 assert.equal(t.role.get('A'),'prior')
 assert.equal(t.role.has('W'),false,'转折来源自己的前序不算进路径')
})
test('反例：引用、对照复用和技术续跑不能算演进',()=>{
 const t=core.trace(graph,['C'])
 for(const key of ['F','G','H'])assert.equal(t.role.has(key),false,key)
 assert.equal(t.edges.filter(e=>core.types[e.type][1]==='ref').length,0)
 for(const type of ['cite','reuse','retry'])assert.equal(core.carries(type),false,type)
})
test('反例：失败转向和假设启发不传递机制，后续成功不把它们变成前序',()=>{
 for(const type of ['pivot','inspire']){
  const t=core.trace([edge('A','B',type),edge('B','C','inherit')],['C'])
  assert.deepEqual(sorted(t.path),['B','C'],type)
  assert.deepEqual(sorted(t.turns),['A'],type)
 }
})

const obs=(batch,verdict,extra={})=>({batch,verdict,...extra})
const nodes=[
 {id:'ok',name:'稳定'},{id:'more',name:'有后续',next:['组合']},{id:'idea',name:'挂假设'},{id:'done',name:'无后续'},
 {id:'bad',name:'负向'},{id:'dup',name:'只有重复读数'}]
const entries={
 ok:{status:'stable',primary:[obs('A','pos'),obs('B','pos'),obs('X','neg')]},
 more:{status:'early',primary:[obs('B','pos')]},
 idea:{status:'early',primary:[obs('C','pos'),obs('C','pos')]},
 done:{status:'early',primary:[obs('C','pos'),obs('nowhere','pos')]},
 bad:{status:'negative',primary:[obs('X','neg'),obs('A','pos')]},
 dup:{status:'early',primary:[obs('A','pos',{duplicateOf:'B'})]}}
const list=core.achievements({nodes,hypotheses:[{id:'H',priority:'P1',links:['idea','ok']},{id:'L',priority:'P2',links:['done']}]},
 entries,new Set(['A','B','C','X']))

test('成果只认稳定或初步有效节点的正向读数，稳定排在前面',()=>{
 assert.deepEqual(list.map(x=>x.id),['ok','more','idea','done'])
 assert.deepEqual(list[0].core,['A','B'],'负向读数的批次不算成果实验')
 assert.deepEqual(list.find(x=>x.id==='idea').core,['C'],'同一批次只记一次')
 assert.deepEqual(list.find(x=>x.id==='done').core,['C'],'图上没有的批次不画')
})
test('“值得继续”只看登记的后续动作或 P0、P1 假设，稳定成果和低优先级不算',()=>{
 assert.deepEqual(list.filter(x=>x.potential).map(x=>x.id),['more','idea'])
})
test('连线价值只给传承链，稳定成果盖过初步成果，转折和引用不上色',()=>{
 const values=core.values(graph,[{status:'early',core:['E']},{status:'stable',core:['C']}])
 const value=(from,to)=>values.get(graph.find(e=>e.from===from&&e.to===to))
 assert.equal(value('A','B'),'stable')
 assert.equal(value('C','E'),'early')
 for(const [from,to] of [['X','B'],['C','F'],['G','C'],['C','D']])assert.equal(value(from,to),undefined,from+to)
})
test('早期批次结论按读数归纳，方向不一或没有读数都不算支持',()=>{
 assert.equal(core.verdict([obs('a','pos'),obs('a','incomplete')]),'support')
 assert.equal(core.verdict([obs('a','neg')]),'exclude')
 assert.equal(core.verdict([obs('a','pos'),obs('a','neg')]),'insufficient')
 assert.equal(core.verdict([obs('a','mix')]),'insufficient')
 assert.equal(core.verdict([obs('a','incomplete')]),'unknown')
 assert.equal(core.verdict([]),'unknown')
})
test('登记里的每条关系都有引句，类型在清单内且不是引用类，引句显示时去掉链接语法',()=>{
 assert.ok(catalog.edges.length>0)
 for(const e of catalog.edges){
  assert.ok(core.types[e.type]&&core.types[e.type][1]!=='ref',e.type)
  assert.ok(e.evidence.length&&e.evidence.every(x=>x.quote.length>=6),e.from+'→'+e.to)
 }
 assert.equal(core.plain('回到[减半界线](boundary.md)，**先**看'),'回到减半界线，先看')
})
