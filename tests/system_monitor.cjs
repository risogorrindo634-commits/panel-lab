// 03§4、07§5.4。合成的进程计数只用于检验展示边界。
'use strict'
const {test}=require('node:test')
const assert=require('node:assert/strict')
const fs=require('node:fs')
const path=require('node:path')
const hash=s=>require('node:crypto').createHash('sha256').update(s).digest('hex')
const source=fs.readFileSync(path.join(__dirname,'../doc/research/system.js'),'utf8')
const monitor=Function(source+'\nreturn systemMonitor')()
const t=1797770000
const spec={interval:300,diagnostic_until:t-10,pools:[8,8]}
const point=(time,ms=0)=>[time,8,8,4,40,40,4,1024,2048,ms,ms?8:0,ms*3,ms?512:0,0]
const data={pools:[[point(t-25),point(t),point(t+300,300000)],[point(t)]]}

test('缺一个节点采样点，分母使用共同跨度。缺测不作零值',()=>{
 const r=monitor.report(data,spec)
 assert.equal(r.load,5)
 assert.equal(r.work,10)
 assert.equal(r.occupancy,0.5)
 assert.equal(r.coverage,0.75)
 assert.equal(r.cpu,900)
 assert.equal(r.read,512)
 assert.equal(r.memory,0.5)
 assert.equal(r.seen,24)
 assert.equal(monitor.report(data,spec,0,1).cpu,null)
 assert.equal(monitor.report(data,spec,0,-1,true).seen,8)
})
test('全无读数、有读数但无占用、占用零负载分开',()=>{
 const a=monitor.report({pools:[[],[]]},spec)
 assert.equal(a.load,null)
 assert.equal(a.coverage,null)
 assert.equal(a.cpu,null)
 const b=monitor.report({pools:[[[t,8,8,0,0,0,0,0,0,0,0,0,0,0]],[]]},spec)
 assert.equal(b.load,0)
 assert.equal(b.work,null)
 assert.equal(b.occupancy,0)
 const c=monitor.report({pools:[[[t,8,8,4,0,0,0,80,100,0,0,0,0,0]],[]]},spec)
 assert.equal(c.work,0)
 assert.equal(c.occupancy,0.5)
})
test('旧时段的密集样本不进入常规均值，截断后首个区间不跨界',()=>{
 const rows=[point(t-25),point(t),point(t+300,300000),point(t+2100)]
 rows[0][4]=rows[0][5]=400
 const r=monitor.report({pools:[rows,[]]},spec,30)
 assert.equal(r.load,5)
 assert.equal(r.cpu,null)
 assert.equal(r.groups[0].n,2)
 assert.equal(monitor.report({pools:[rows,[]]},spec,0,-1,true).load,50)
})
test('结算成本含失败，在途不当训练结算',()=>{
 const p=monitor.queue({rows:[{state:'settled',card_hours:0.5},{state:'failed',card_hours:0.25},
   {state:'started'},{state:'queued'}]})
 assert.deepEqual(p,{settled:1,failed:1,started:1,queued:1,reserved:0,cost:0.75})
})
test('浏览器拒绝伪造进程、异常利用率、非整数、滞后点和修改旧样本',()=>{
 const row=point(t)
 for(const [k,x] of [[1,10],[1,1.5],[2,0],[3,9],[4,900],[6,0],[8,1],[11,123],[12,1]]){
   const bad=row.slice()
   bad[k]=x
   assert.throws(()=>monitor.series([bad],8,300,t,t))
 }
 assert.throws(()=>monitor.series([row,row],8,300,t,t))
 assert.throws(()=>monitor.series([row],8,300,t,t,[point(t-1)]))
})
test('旧快照兼容，已收到遥测后拒绝消失或未经核对的附加字段',async()=>{
 const defs={preparations:[[]],studies:[]}
 const validate=(d,last)=>monitor.validate(d,last,defs,[],[],null,hash)
 const p={schema:1,at:t,preparations:[null],batches:[]}
 p.digest=hash(JSON.stringify(monitor.payload(p)))
 assert.equal(await validate(undefined),undefined)
 assert.deepEqual(await validate(p),p)
 await assert.rejects(validate(undefined,p))
 await assert.rejects(validate({...p,host:'额外字段'}))
 await assert.rejects(validate({...p,at:t-1},p))
 await assert.rejects(validate({...p,digest:'0'.repeat(64)}))
})
