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
test('主候选在途数只取自己的种子，停止时不能把未发任务说成排队',()=>{
 const render=Function('windowPlan','a',read('system.js')+'\n'+read('process.js')+'\nreturn primaryProgress')(
   ()=>({design:[['next','NX','主候选']]}),(_,text)=>text)
 const rows=[{arm:'baseline',state:'started'},{arm:'next',state:'started'},{arm:'next',state:'queued'}]
 assert.match(render({primary:'next'},{rows}),/主候选 NX .*已启动 1 项 · 排队 1 项/)
 assert.match(render({primary:'next'},{rows,stop:true}),/未派发 1 项/)
 assert.equal(render({primary:'other'},{rows}),'')
})
