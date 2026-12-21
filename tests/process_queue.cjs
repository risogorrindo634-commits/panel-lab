// 04 §4、07 §5.4。页面不得从后续研究顺序推断实际排队。
'use strict'
const {test}=require('node:test')
const assert=require('node:assert/strict')
const fs=require('node:fs')
const path=require('node:path')
const read=name=>fs.readFileSync(path.join(__dirname,'../doc/research/'+name),'utf8')
const project=Function(read('system.js')+'\n'+read('process.js')+'\nreturn workView')()
const next={index:null},listed={index:0},plan={experiments:[listed,next]}
const studies=[{key:'one',interval:300}]
const batch=(states,other={})=>({batches:[{progress:{rows:states.map(state=>({state})),date:'2026-01-01T00:00:00Z',...other}}]})
const view=(b,age=0)=>project(plan,b,studies,1767225600+age)
test('计划、已登记、排队、占用和结算独立',()=>{
 assert.deepEqual(view(null).pending,[listed,next])
 assert.equal(view(null).stage,'missing')
 const row=view(batch(['started','queued','reserved','settled']))
 assert.deepEqual(row.pending,[next])
 assert.equal(row.stage,'active')
 assert.equal(row.q.started,1)
 assert.equal(row.q.queued,1)
 assert.equal(row.q.reserved,1)
 assert.equal(view(batch(['queued'])).stage,'waiting')
 assert.equal(view(batch(['settled'])).stage,'feedback')
 assert.deepEqual(view(batch(['settled'])).completed,[])
 assert.deepEqual(view(batch(['settled'],{verified:true})).completed,['one'])
})
test('断线时只展示历史状态，失败优先提示核账',()=>{
 assert.equal(view(batch(['started']),600).stage,'active')
 assert.equal(view(batch(['started']),601).stage,'stale')
 assert.equal(view(batch(['reserved']),-61).stage,'stale')
 assert.equal(view(batch(['failed']),800).stage,'failed')
 assert.equal(view(batch(['queued'],{stop:true})).stage,'failed')
 assert.equal(view(batch(['settled'],{verified:true}),800).stage,'verified')
})
test('已有失败不等于所有任务退出，不能将未派发项计为在途',()=>{
 for(const state of ['started','reserved']){
  const item=view(batch(['failed',state,'queued'],{stop:true}),900)
  assert.equal(item.stage,'settling')
  assert.equal(item.stale,true)
  assert.equal(item.q.started+item.q.reserved,1)
 }
 assert.equal(view(batch(['settled','failed','queued'],{stop:true})).stage,'failed')
})
test('主候选在途数只取自己的种子，停止时不能把未发任务说成排队',()=>{
 const render=Function('windowPlan','a',read('system.js')+'\n'+read('process.js')+'\nreturn primaryProgress')(
   ()=>({design:[['next','NX','主候选']]}),(_,text)=>text)
 const rows=[{arm:'baseline',state:'started'},{arm:'next',state:'started'},{arm:'next',state:'queued'}]
 assert.match(render({primary:'next'},{rows}),/主候选 NX .*已启动 1 项 · 排队 1 项/)
 assert.match(render({primary:'next'},{rows,stop:true}),/未派发 1 项/)
 assert.equal(render({primary:'other'},{rows}),'')
})

test('真实启动与配方顺序分开，只展示已启动尚未结算的种子',()=>{
 const render=Function('windowPlan','safe',read('process.js')+'\nreturn startedArms')(
   ()=>({design:[['nx','NX','主候选'],['e','E','主力单网']]}),String)
 const rows=[
  {arm:'nx',seed:17,state:'queued'},{arm:'nx',seed:29,state:'reserved'},
  {arm:'e',seed:17,state:'started'},{arm:'e',seed:29,state:'started'},
  {arm:'e',seed:43,state:'settled'},{arm:'nx',seed:43,state:'failed'}
 ]
 const body=render({}, {rows,stop:true})
 assert.match(body,/已启动未结算/)
 assert.match(body,/E<\/strong> 主力单网 · 种子 17、29/)
 assert.doesNotMatch(body,/NX|43|正在训练/)
 assert.equal(render({}, {rows:rows.filter(r=>r.state!=='started')}),'')
 assert.match(render({}, {rows:[...rows,{arm:'nx',seed:7,state:'started'}]}),/主候选 · 种子 7/)
})

test('不连续的监督周逐一展示，条件分支不能标成已排队',()=>{
 const fn=Function('safe','sysDataset','badge','ext','repo','windowMechanisms',
   read('process.js')+'\nreturn workRows')(String,String,String,String,'',
   {query:{label:'组查询',question:'假设一'},survival:{label:'回访',question:'假设二'}})
 const body=fn({pending:[
  {index:null,design:'query',condition:'paired',dataset:'Y',weeks:[11,15,19]},
  {index:null,design:'survival',condition:'after_query',dataset:'Y',weeks:[16,17,18,19]}
 ]})
 assert.match(body,/W11、15、19/)
 assert.doesNotMatch(body,/W11–19|已排队/)
 assert.match(body,/W16–19/)
 assert.match(body,/条件分支/)
 assert.match(body,/技术中止不触发/)
})

test('研究过程只在整批成功时复用决策回放，拒绝在途、缺项、停发和排除项',()=>{
 let calls=0
 const show=Function('windowMain',read('process.js')+'\nreturn workResult')(item=>{
  calls++
  return '回放 · '+item.spec.key
 })
 const item={spec:{key:'mock'},run:{verified:true,rows:[{},{}]},q:{settled:2}}
 for(const k of ['started','reserved','queued','failed']){
  assert.equal(show({...item,q:{settled:2,[k]:1}}),'')
 }
 assert.equal(show({...item,q:{settled:1}}),'')
 assert.equal(show({...item,run:{...item.run,verified:false}}),'')
 assert.equal(show({...item,run:{...item.run,stop:true}}),'')
 assert.equal(show({...item,spec:{exclusion:true}}),'')
 assert.equal(calls,0)
 assert.equal(show(item),'回放 · mock')
 assert.equal(calls,1)
})
