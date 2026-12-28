// 07§5.4。只统计离线摘录中实际可观测的卡和实际覆盖的进程区间，不补零。
const systemMonitor=(()=>{
 const assert=ok=>{if(!ok)throw Error('系统观测与登记、时间或历史不符')}
 const exact=(obj,keys)=>assert(obj&&typeof obj==='object'&&!Array.isArray(obj)&&
   Object.keys(obj).sort().join(' ')===keys.split(' ').sort().join(' '))
 const list=(xs,n)=>assert(Array.isArray(xs)&&xs.length===n)
 const count=(x,limit=Number.MAX_SAFE_INTEGER)=>Number.isSafeInteger(x)&&x>=0&&x<=limit
 const same=(a,b)=>JSON.stringify(a)===JSON.stringify(b)
 const ratio=(a,b)=>b>0?a/b:null
 const week=7*24*3600
 function recent(rows,cutoff){
   const kept=rows.filter(r=>r[0]>cutoff)
   // 窗口左侧的进程计数不再可用。只清首点差量，设备瞬时读数仍然有效。
   if(kept.length&&kept.length<rows.length)kept[0]=kept[0].slice(0,9).concat([0,0,0,0,0])
   return kept
 }
 // 保留已核对的原始快照用于比较和验摘要。显示时再按浏览器时间裁剪，断网也能过期。
 function visible(data,now){
   if(!data)return
   const cutoff=Math.max(data.at,now)-week
   const preparations=data.preparations.map(p=>p&&p[1]<=cutoff?[null,p[1],p[2],null]:p)
   const batches=data.batches.map(b=>({...b,pools:b.pools.map(rows=>recent(rows,cutoff)),
     phases:Date.parse(b.progress.date)/1000<=cutoff?b.phases.map(()=>null):b.phases}))
   return {...data,preparations,batches}
 }
 function series(rows,capacity,step,start,end,old=[]){
   assert(Array.isArray(rows)&&rows.length<=5760&&rows.length>=old.length)
   let last
   for(const [k,row] of rows.entries()){
     list(row,14)
     const [t,train,seen,own,load,inside,busy,used,total,ms,tracked,cpu,read,write]=row
     assert(row.every(x=>count(x))&&t>=start&&t<=end&&(!last||t-last[0]>=step-2)&&(k>=old.length||same(row,old[k])))
     assert(own<=train&&train<=capacity&&own<=seen&&seen<=capacity&&busy<=own)
     assert(busy<=inside&&inside<=busy*100&&load>=inside&&load-inside<=(seen-own)*100)
     assert(used<=total&&total<=own*1024*1024&&(!own===!total))
     assert(ms?last&&Math.abs(t-last[0]-ms/1000)<2&&ms>=step*1000-2000&&ms<=step*1500&&
       tracked<=Math.min(train,last[1]):!tracked)
     assert(cpu<=ms*4096&&Math.max(read,write)<=2**30&&(tracked||!cpu&&!read&&!write))
     last=row
   }
 }
 // 07 §5.4。迁移实验按公开批号关联。强树可以多一个训练进程，不能多一张卡。
 function retainedDevices(data,now){
   if(!data)return []
   const cutoff=Math.max(data.at,now)-week
   return data.pools.flatMap(p=>{
     const rows=recent(p.rows,cutoff)
     return rows.length?[{...p,rows,slots:p.slots.slice(-rows.length)}]:[]
   })
 }
 const devicePayload=d=>[1,d.at,d.pools.map(p=>[p.batch,p.pool,p.slots,p.cpu,p.rows])]
 async function devices(data,old,book,sha){
   if(data===undefined){assert(!old);return}
   exact(data,'schema at pools digest')
   assert(data.schema===1&&count(data.at,4102444800)&&data.at>0&&data.at>=(old?.at??0)&&Array.isArray(data.pools))
   const known=new Set([...(book?.flying??[]),...(book?.questions??[]).flatMap(q=>q.executions)].map(r=>r.batch))
   const key=p=>p.batch*16+p.pool
   const kept=new Map(retainedDevices(old,data.at).map(p=>[key(p),p]))
   let last=0
   for(const p of data.pools){
     exact(p,'batch pool slots cpu rows')
     assert(count(p.batch,1e9)&&p.batch>0&&count(p.pool,15)&&count(p.cpu,1))
     const id=key(p),before=kept.get(id)
     assert(id>last&&(!before||before.cpu===p.cpu))
     series(p.rows,16+p.cpu,300,data.at-week+1,data.at,before?.rows)
     list(p.slots,p.rows.length)
     assert(!before||same(p.slots.slice(0,before.slots.length),before.slots))
     assert(p.rows.length&&p.slots.every((size,i)=>count(size,16)&&size>0&&p.rows[i][2]<=size&&
       (!i||size===p.slots[i-1]||!p.rows[i][9])))
     assert(known.has(p.batch))
     kept.delete(id)
     last=id
   }
   assert(!kept.size&&await sha(JSON.stringify(devicePayload(data)))===data.digest)
   return data
 }
 function floats(values){
   const bytes=new Uint8Array(values.length*8),view=new DataView(bytes.buffer)
   values.forEach((x,i)=>view.setFloat64(8*i,x))
   return Array.from(bytes,b=>b.toString(16).padStart(2,'0')).join('')
 }
 // 03 §4.2。只承接已结清的费用记录，失败批次始终不产生模型成绩。
 function failedTransition(previous,successor){
   assert(previous.stop&&!previous.verified&&previous.study!==successor&&
     previous.predictions===0&&previous.queries===0&&previous.rows.some(r=>r.state==='failed'))
   const rows=previous.rows.map(r=>{
     assert(['queued','failed','settled'].includes(r.state))
     return [r.arm,r.seed,r.state,r.exit_code??null,r.state==='queued'?null:floats([r.card_hours])]
   })
   return ['closed-failure-v1',previous.study,successor,previous.date,rows]
 }
 function audit(rows,capacity=false,excluded=false){
   assert(!(capacity&&excluded))
   return rows.map(r=>{
     const values=capacity||excluded?[r.card_hours]:[r.card_hours,r.val_auc,r.val_ap]
     const hex=floats(values)
     return capacity||excluded?[excluded?'excluded':'capacity',r.arm,r.seed,r.receipt,r.expected_steps,hex]:
       [r.arm,r.seed,r.receipt,r.expected_steps,r.parameters,r.peak_bytes,hex]
   })
 }
 function payload(data){
   return [data.at,data.preparations,data.batches.map(b=>[b.progress.study,b.pools,b.phases])]
 }
 // 04 §4。独立设计不增加旧五窗的轮数。键冲突时拒绝选择任何一份。
 function plan(definitions,plans,spec){
   const found=plans.concat(definitions.designs??[]).filter(p=>p.key===spec.design)
   assert(found.length===1&&(!found[0].primary||found[0].primary===spec.primary))
   return found[0]
 }
 // 04 §4。同一末窗可有新问题，只共享训练视图，不能把容量批次改称模型验证。
 function studyWindow(definitions,spec){
   const fields=definitions.preparations[spec.prep]
   const i=definitions.studies.indexOf(spec)
   assert(i>=0)
   const prior=definitions.studies.slice(0,i).filter(s=>s.prep===spec.prep)
   const single={next_supervised:'pwm_next_joint',next_full:'pwm_next_full',next_rate:'pwm_next_full_lr'}
   const first=fields[1]==='first',earlier=first||fields[1]==='prior'
   const rate=spec.design==='next_rate'
   assert(rate===Object.hasOwn(spec,'paired_with')&&(earlier&&!rate)===Object.hasOwn(spec,'time_check_of'))
   assert((fields[1]==='single'||earlier)===Object.hasOwn(single,spec.design))
   if(earlier||fields[1]==='single'){
     const dense=definitions.preparations.filter(([d,k])=>d===fields[0]&&k==='dense')
     assert(dense.length===1)
     const full=dense[0][2]
     const options=first?full.slice(0,1):earlier?full.filter(w=>w+4<=full.at(-1)):full
     if(rate){
       // 04 §4。只链接原批次。下方照常核对独立身份、任务、版本和回执。
       assert(first&&['1.9','1.10','1.11','1.12'].includes(spec.version)&&prior.length===1&&spec.paired_with===prior[0].key&&
         prior[0].design==='next_full'&&!prior[0].exclusion&&
         prior[0].proposal==='6c7823d015d91295a98181b1661e0ebee6bf350bff82a3545af34adf2cf70911')
     }else if(earlier){
       const origin=definitions.studies.slice(0,i).filter(p=>p.key===spec.time_check_of)
       const old=origin[0]
       if(first){
         const anchors=definitions.studies.slice(0,i).filter(p=>p.time_check_of===spec.time_check_of&&
           same(definitions.preparations[p.prep].slice(0,2),[fields[0],'prior']))
         assert(['1.9','1.10','1.11','1.12'].includes(spec.version)&&anchors.length===1&&options[0]+4<=definitions.preparations[anchors[0].prep][2][0])
       }
       assert(['1.8','1.9','1.10','1.11','1.12'].includes(spec.version)&&spec.design==='next_full'&&!prior.length&&origin.length===1&&
         old.audit&&old.audit!==spec.audit&&!old.exclusion&&['task','design','primary'].every(k=>old[k]===spec[k])&&
         same(definitions.preparations[old.prep].slice(0,2),[fields[0],'single']))
     }
     assert(options.length&&same(options.slice(-1),fields[2])&&
       definitions.preparations.filter(([d,,w])=>d===fields[0]&&same(w,fields[2])).length===1&&
       spec.primary===single[spec.design]&&same(spec.memory?.use,[])&&!Object.hasOwn(spec,'same_window_as'))
     assert(prior.every(p=>Object.hasOwn(single,p.design)&&p.design!==spec.design&&p.audit&&p.audit!==spec.audit&&
       p.version===spec.version&&p.task===spec.task&&['key','study','proposal'].every(k=>p[k]!==spec[k])))
   }
   if(!Object.hasOwn(spec,'same_window_as')){
     if(fields[1]==='capacity')assert(!prior.length&&spec.design==='weekpair'&&spec.memory===null)
     return fields
   }
   const old=prior[0]
   assert(fields[1]==='capacity'&&prior.length===1&&old.key===spec.same_window_as&&
     old.design==='weekpair'&&old.memory===null&&old.audit&&old.audit!==spec.audit&&
     old.version===spec.version&&old.task===spec.task&&
     ['key','study','proposal'].every(k=>old[k]!==spec[k])&&
     spec.design==='boundary'&&spec.primary==='pwm_boundary_half_step'&&same(spec.memory?.use,[]))
   return [fields[0],'single',fields[2]]
 }
 async function validate(data,old,definitions,plans,history,checkTraining,sha){
   if(data===undefined){assert(!old);return}
   exact(data,'schema at preparations batches digest')
   assert(data.schema===1&&count(data.at,4102444800)&&data.at>0&&data.at>=(old?.at??0))
   const retained=visible(old,data.at)
   list(data.preparations,definitions.preparations.length)
   data.preparations.forEach((p,i)=>{
     const was=retained?.preparations[i]
     if(p===null){assert(!was);return}
     list(p,4)
     const [start,until,status,cpu]=p
     assert(count(until,data.at)&&until>0&&['done','running','failed'].includes(status))
     if(until<=data.at-week)assert(start===null&&cpu===null)
     else{
       assert(count(start,until)&&start>0)
       assert(cpu===null||count(cpu,(until-start+1)*4096))
     }
     if(was)assert((start===was[0]||(was[0]===null&&start!==null&&start<=was[1]))&&
       until>=was[1]&&(was[2]==='running'||same(was,p)))
   })
   assert(Array.isArray(data.batches)&&data.batches.length<=definitions.studies.length&&
     data.batches.length>=(old?.batches.length??0))
   const prior=history.slice()
   if(data.batches.length)assert(history.length===plans.length+3&&history.every(x=>x?.verified))
   for(const [i,b] of data.batches.entries()){
     exact(b,'progress pools phases')
     const spec=definitions.studies[i], run=b.progress, was=retained?.batches[i]
     const design=plan(definitions,plans,spec).design
     const parent=prior.at(-1),closed=Object.hasOwn(spec,'after_failure')
     if(closed){
       assert(i>0&&['1.9','1.10','1.11','1.12'].includes(spec.version)&&definitions.studies[i-1].audit===null&&
         await sha(JSON.stringify(failedTransition(parent,spec.study)))===spec.after_failure)
     }else assert(parent?.verified)
     assert(run&&/^\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ$/.test(run.date))
     const capacity=studyWindow(definitions,spec)[1]==='capacity'
     const excluded=Object.hasOwn(spec,'exclusion')
     assert(!excluded||(!capacity&&spec.exclusion==='cutoff_and_device'))
     checkTraining(run,parent,was?.progress,spec.study,design,'新窗口',prior.slice(0,-1).flatMap(p=>p.rows),capacity||excluded,closed,spec.version)
     if(was){
       const order={queued:0,reserved:1,started:2,settled:3,failed:3}
       assert(!was.progress.stop||run.stop)
       assert(was.progress.rows.every((r,k)=>order[r.state]<=order[run.rows[k].state]))
     }
     const end=Date.parse(run.date)/1000,prep=data.preparations[spec.prep]
     assert(prep?.[2]==='done'&&end>=prep[1]&&end<=data.at&&new Date(end*1000).toISOString().replace('.000','')===run.date)
     if(run.verified)assert(await sha(JSON.stringify(audit(run.rows,capacity,excluded)))===spec.audit)
     list(b.pools,spec.pools.length)
     b.pools.forEach((rows,j)=>{
       const cut=spec.diagnostic_until, oldRows=was?.pools[j]??[]
       assert(Array.isArray(rows)&&rows.length>=oldRows.length&&oldRows.every((x,k)=>same(x,rows[k])))
       assert(!rows.length||rows[0][0]>data.at-week)
       const index=rows.filter(r=>r[0]<=cut).length
       series(rows.slice(0,index),spec.pools[j],15,prep[1],Math.min(end,cut))
       series(rows.slice(index),spec.pools[j],spec.interval,Math.max(prep[1],cut+1),end)
     })
     list(b.phases,run.rows.length)
     b.phases.forEach((row,k)=>{
       if(was?.phases[k])assert(same(row,was.phases[k]))
       if(row!==null){
         assert(end>data.at-week)
         list(row,5)
         const sum=row.reduce((s,a)=>s+a,0)
         assert(run.rows[k].state==='settled'&&row.every(x=>count(x,['1.10','1.11','1.12'].includes(spec.version)?Number.MAX_SAFE_INTEGER:7200000))&&sum>0&&
           sum<=run.rows[k].card_hours*3600000+10)
       }
     })
     prior.push(run)
   }
   assert(await sha(JSON.stringify(payload(data)))===data.digest)
   for(const s of definitions.selections||[])selection(data,definitions,s.members[0])
   return data
 }
 function stats(rows,cap,step){
   const n=rows.length
   const sum=idx=>rows.reduce((a,r)=>a+r[idx],0)
   const seen=sum(2), own=sum(3), duration=sum(9)/1000
   const span=n?rows.at(-1)[0]-rows[0][0]:0
   const available=rows.reduce((s,r,i)=>s+(r[9]?Math.max(r[1],rows[i-1]?.[1]??0):0),0)
   const expected=n?Math.max(n,1+Math.round(span/step)):0
   return {n,expected,span,cap,seen,own,duration,coverage:ratio(seen,expected*cap),
     load:sum(4),work:sum(5),used:sum(7),total:sum(8),active:sum(6),
     linked:sum(10),possible:available,cpu:sum(10)?sum(11)/1000:null,
     read:sum(10)?sum(12):null,write:sum(10)?sum(13):null,
     latest:rows.at(-1),start:rows[0]?.[0],end:rows.at(-1)?.[0]}
 }
 function combine(parts,step=300){
   const sum=k=>parts.reduce((v,p)=>v+(p[k]??0),0)
   const own=sum('own'), seen=sum('seen'), linked=sum('linked')
   const ends=parts.filter(p=>p.n).map(p=>p.end), starts=parts.filter(p=>p.n).map(p=>p.start)
   // 一个节点断线不能缩短该节点的应采区间。多机时共用整个观测跨度。
   const span=ends.length?Math.max(...ends)-Math.min(...starts):0
   const ticks=ends.length?Math.max(1+Math.round(span/step),...parts.map(p=>p.n)):0
   const expected=ticks*sum('cap')
   return {load:ratio(sum('load'),seen),work:ratio(sum('work'),own),occupancy:ratio(own,seen),
     active:ratio(sum('active'),own),memory:ratio(sum('used'),sum('total')),seen,own,
     cpu:linked?sum('cpu'):null,read:linked?sum('read'):null,write:linked?sum('write'):null,
     linked,possible:sum('possible'),coverage:ratio(seen,expected),
     start:starts.length?Math.min(...starts):null,end:ends.length?Math.max(...ends):null}
 }
 // 07 §5.4。末次只取每个节点的一条记录。按半个采样周期对齐，不能用断线前的数据凑足设备。
 function lastReadings(groups,step,end){
   if(!end)return null
   const rows=groups.map(g=>g.latest).filter(row=>row&&end-row[0]<=step/2)
   const sum=i=>rows.reduce((s,row)=>s+row[i],0)
   const seen=sum(2),own=sum(3),cap=groups.reduce((s,g)=>s+g.cap,0)
   return {start:Math.min(...rows.map(row=>row[0])),end,matched:rows.length,nodes:groups.length,
     cap,seen,unseen:cap-seen,own,active:sum(6),train:sum(1),load:ratio(sum(4),seen),work:ratio(sum(5),own)}
 }
 function report(batch,spec,minutes=0,pool=-1,diagnostic=false){
   const step=diagnostic?15:spec.interval
   const streams=batch.pools.map(s=>s.filter(r=>(r[0]<=spec.diagnostic_until)===diagnostic))
   const latest=Math.max(0,...streams.map(s=>s.at(-1)?.[0]??0))
   const cutoff=minutes?latest-minutes*60:0
   const groups=streams.flatMap((series,i)=>{
     if(pool!==-1&&pool!==i)return []
     const rows=series.filter(r=>r[0]>=cutoff).map((r,k)=>k?r:r.slice(0,9).concat([0,0,0,0,0]))
     const slots=spec.sampleSizes&&rows.length?spec.sampleSizes[i].slice(-rows.length):null
     return [{i,rows,slots,...stats(rows,spec.pools[i],step)}]
   })
   const result=combine(groups,step)
   // 采样范围切换时，断档内何时扩卡未知。保留按实际卡次计算的均值，不能推算整段覆盖率。
   if(groups.some(g=>g.slots&&g.slots.some(n=>n!==g.cap))){
     result.variable=true
     result.coverage=null
   }
   for(const g of groups)g.expected=result.end?Math.max(g.n,1+Math.round((result.end-result.start)/step)):0
   return {groups,step,...result,latest:lastReadings(groups,step,result.end)}
 }
 // 07§5.4。长曲线保留全部折线坐标，按相邻区段的极值限制可交互圆点数。
 function markers(rows,get,limit=96){
   const indices=new Set()
   const width=Math.max(1,Math.ceil(rows.length/Math.floor(limit/2)))
   for(let start=0;start<rows.length;start+=width){
     let lo=-1,hi=-1
     for(let i=start;i<Math.min(start+width,rows.length);i++){
       const value=get(rows[i])
       if(!Number.isFinite(value))continue
       if(lo<0||value<get(rows[lo]))lo=i
       if(hi<0||value>=get(rows[hi]))hi=i
     }
     if(lo>=0){indices.add(lo);indices.add(hi)}
   }
   return indices
 }
 function queue(progress){
   const q={settled:0,failed:0,reserved:0,started:0,queued:0,cost:0}
   for(const row of progress.rows){q[row.state]++;q.cost+=row.card_hours??0}
   return q
 }
 // 04 §4。只读已经登记且各批都到齐的选择。展示回传指标的配对方向，不产生新的决定。
 function selection(data,definitions,key){
   const set=definitions.selections?.find(x=>x.members.includes(key))
   if(!set||!data)return null
   const rows=[],{decision}=set
   let origin=null
   for(const k of set.members){
     const i=definitions.studies.findIndex(s=>s.key===k), spec=definitions.studies[i]
     const run=data.batches[i]?.progress
     if(!run?.verified||run.stop||spec.exclusion)return null
     const [dataset,kind,weeks]=definitions.preparations[spec.prep]
     assert(spec.audit&&run.study===spec.study&&!['capacity','single','prior','first'].includes(kind))
     const scope=[dataset,weeks.at(-1),spec.version,spec.release,spec.task,spec.design,spec.primary]
     if(!origin){assert(kind==='dense');origin={scope,base:run.rows}}
     const {base}=origin
     assert(same(scope,origin.scope)&&run.rows.length>0&&run.rows.length===base.length)
     let auc=0,ap=0,both=0
     run.rows.forEach((r,j)=>{
       const ref=base[j]
       assert(r.arm===ref.arm&&r.seed===ref.seed&&r.parameters===ref.parameters)
       const a=r.val_auc>ref.val_auc,b=r.val_ap>ref.val_ap
       auc+=Number(a);ap+=Number(b);both+=Number(a&&b)
     })
     const n=run.rows.length
     assert(decision.better_than_dense.includes(kind)===(both===n))
     rows.push({key:k,prep:spec.prep,kind,auc,ap,both,n,hours:queue(run).cost,
       chosen:kind===decision.selected,steps:run.rows[0].expected_steps})
   }
   assert(rows.filter(r=>r.chosen).length===1)
   return {rows,sha:set.sha256}
 }
 // 03 §4。分母仅含有完整分段的成功项。各阶段 P90 取升序第 ceil(0.9n) 个值，不能相加。
 function timing(batch){
   const rows=batch.phases.filter(r=>r!==null)
   if(!rows.length)return null
   const reduce=values=>{
     values.sort((a,b)=>a-b)
     const total=values.reduce((a,b)=>a+b,0)
     return {total,mean:total/values.length,p90:values[Math.ceil(.9*values.length)-1]}
   }
   const parts=Array.from({length:5},(_,i)=>reduce(rows.map(r=>r[i])))
   const before=reduce(rows.map(r=>r.slice(0,4).reduce((a,b)=>a+b,0)))
   const total=before.total+parts[4].total
   if(!total)return null
   return {parts,before,total,count:rows.length,settled:batch.progress.rows.filter(r=>r.state==='settled').length}
 }
 return {series,stats,combine,report,queue,markers,validate,payload,audit,visible,week,selection,plan,timing,studyWindow,
   devices,devicePayload,retainedDevices}
})()
