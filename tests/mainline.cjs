// 07§5、02§8。科研主线的读数规则与反例，只用虚构的实验和读数。
//   node --test tests/mainline.cjs
'use strict'
const {test}=require('node:test')
const assert=require('node:assert/strict')
const fs=require('node:fs'),path=require('node:path')
// 规则和页面是同一段代码：按标记从 viewer.js 里取出来执行。
const viewer=fs.readFileSync(path.join(__dirname,'../doc/research/viewer.js'),'utf8')
const part=name=>viewer.split('// <'+name+'>\n')[1].split('// </'+name+'>\n')[0]
const core=new Function(part('mainline-core')+'return mainlineCore')()
const catalog=new Function(part('mainline-catalog')+'return mainlineCatalog')()

const rows=(arm,values,state='settled')=>values.map(([auc,ap],i)=>({arm,seed:core.seeds[i],state,val_auc:auc,val_ap:ap}))
const batch=(key,list,extra={})=>({key,verified:true,stop:false,excluded:false,rows:list,...extra})
const BASE=[[.7,.5],[.7,.5],[.7,.5]], UP=[[.701,.501],[.701,.501],[.701,.501]]
const ONE_DOWN=[[.701,.501],[.699,.501],[.701,.501]], DOWN=[[.699,.499],[.699,.499],[.699,.499]]
const spec={type:'pair',items:[['y9','cand','ref']],expect:'up'}
const read=(cand,extra)=>core.differences(spec,core.tables([batch('y9',[...rows('cand',cand),...rows('ref',BASE)],extra)]),null)

test('反例：停发、未核验、排除计分、在途和缺种子都不给读数',()=>{
 assert.ok(read(UP))
 for(const extra of [{stop:true},{verified:false},{excluded:true}])assert.equal(read(UP,extra),null,JSON.stringify(extra))
 assert.equal(core.differences(spec,core.tables([batch('y9',[...rows('cand',UP,'running'),...rows('ref',BASE)])]),null),null)
 assert.equal(read(UP.slice(0,2)),null,'两个种子不能当三个')
})

test('声称的方向要每个种子都对得上',()=>{
 const holds=(expect,values)=>core.holds(expect,read(values))
 assert.equal(holds('up',UP),true)
 assert.equal(holds('up',ONE_DOWN),false,'一个种子下降就不能写成提高')
 assert.equal(holds('down',DOWN),true)
 assert.equal(holds('down',ONE_DOWN),false)
 assert.equal(holds('auc-up',ONE_DOWN),false)
 assert.equal(holds('none-up',ONE_DOWN),true)
 assert.equal(holds('none-up',UP),false)
 assert.equal(holds('mixed',ONE_DOWN),true)
 assert.equal(holds('mixed',UP),false)
 assert.equal(holds('great',UP),false,'未知的声称一律不成立')
})

test('早期批次只取成功退出的运行',()=>{
 const run=(arm,seed,exit)=>({arm,seed,exit,auc:.7,ap:.5})
 const study={runs:Object.fromEntries([17,29,43].flatMap(seed=>[['a'+seed,run('A',seed,0)],['b'+seed,run('B',seed,seed===29?1:0)]]))}
 const table=core.tables([],study)
 const early=(cand,ref)=>core.differences({type:'pair',items:[['early',cand,ref]]},table,null)
 assert.ok(early('A','A'))
 assert.equal(early('A','B'),null)
})

test('强树对照只给 ΔAUC，页面没有配对读数时不凑数',()=>{
 const tree={type:'tree',batch:'volume',arm:'x',expect:'up'}
 const got=core.differences(tree,new Map(),()=>[.001,.002,.003])
 assert.equal(core.holds('up',got),true)
 const s=core.summary(got)
 assert.equal(s.ap,null)
 assert.ok(Math.abs(s.auc-.002)<1e-12)
 assert.equal(core.differences(tree,new Map(),()=>null),null)
})

test('“只有它超过主网”在别的实验臂也做到时不再成立',()=>{
 const arms=(extra=[])=>core.tables([batch('y9',[...rows('cand',UP),...rows('joint_E',BASE),...rows('joint_J',BASE),...extra])])
 assert.deepEqual(core.beaten(arms(),['joint_E','joint_J']),[['y9','cand']])
 assert.equal(core.beaten(arms(rows('other',UP)),['joint_E','joint_J']).length,2)
 assert.equal(core.beaten(arms(rows('other',ONE_DOWN)),['joint_E','joint_J']).length,1)
})

test('登记：每条主线有 3 至 7 个转折，连线只从上往下，首屏指向存在的主线',()=>{
 assert.ok(catalog.lines.length>=3)
 const ids=new Set(catalog.lines.map(l=>l.id))
 for(const line of catalog.lines){
  assert.ok(line.nodes.length>=3&&line.nodes.length<=7,line.id)
  const row=new Map(line.nodes.map(n=>[n.id,n.row]))
  for(const n of line.nodes)for(const from of n.from)assert.ok(row.get(from)<n.row,line.id+' '+n.id)
  for(const item of line.headline)assert.ok(catalog.readings[item.reading],item.reading)
 }
 for(const item of [...catalog.findings,...catalog.next])assert.ok(ids.has(item.line),item.line)
})
