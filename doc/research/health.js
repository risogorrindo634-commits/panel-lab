// 04 §4、07 §5.4。只整理公开标量与结算记录。纯函数不发请求、不写回调度或判定。
const researchHealth = (() => {
 'use strict'
 const unknown = 'unclassified'
 const distinct = xs => [...new Set(xs)]
 const finite = Number.isFinite
 const total = xs => xs.every(finite) ? xs.reduce((n,x)=>n+x,0) : null
 const mean = xs => xs.length && finite(total(xs)) ? total(xs)/xs.length : null
 const share = (x,y) => finite(x)&&finite(y)&&y>0 ? x/y : null
 const closed = row => ['settled','failed'].includes(row.state)
 const success = row => row.state==='settled' && row.exit_code===0
 const validScore = n => finite(n)&&n>=0&&n<=1
 const id = (...values) => JSON.stringify(values)
 const sameTest = r => id((r.note?.test??[]).map(pair=>id(...pair.map(k=>r.configs[k]))).sort())
 const ordered = (list,key) => [...list].sort((a,b)=>key(a)-key(b))
 const cost = rows => total(rows.map(r=>finite(r.card_hours)&&r.card_hours>=0?r.card_hours:null))
 const scopeKey = s => id(s.dataset,s.version,s.task,s.contract,s.inputs,s.population,
    s.anchors,s.holdout,s.protocol,s.steps,s.split,s.seeds,s.fixed,s.fixedConfig,s.working,s.workingConfig,s.tree)

 // 一个任务图只能有一份执行记录。多个问题只增加引用，不能分摊或复制账目。
 function uniqueRounds(input){
   const byStudy=new Map(), receipts=new Set(), slots=new Set()
   for(const r of input){
     if(!r.study||!Array.isArray(r.rows)||r.scope.split!=='train_holdout')
       throw Error('04 §4：训练内证据缺失或混入其他阶段')
     const {also=[],topic,...primary}=r
     const previous=byStudy.get(r.study)
     if(previous){
       const {also:old,topic:owner,...first}=previous
       if(id(first)!==id(primary))throw Error('03 §4.2：同一批公开记录有冲突')
       // 同一执行可被其他问题引用。无明确主归属且来源有歧义时，整笔归到未分类。
       previous.topic=r.registeredTopic??(owner===topic?topic:null)
       previous.also=distinct([...old,...also,topic,owner].filter(t=>t!=null&&t!==previous.topic))
       continue
     }
     for(const t of r.rows){
       const slot=id(r.study,t.arm,t.seed)
       if(slots.has(slot)||t.receipt&&receipts.has(t.receipt))throw Error('03 §4.2：结算记录重复')
       slots.add(slot)
       if(t.receipt)receipts.add(t.receipt)
     }
     byStudy.set(r.study,{...primary,topic:r.registeredTopic??topic,also:distinct(also)})
   }
   return ordered(byStudy.values(),r=>r.number)
 }

 function atSeeds(r,arm){
   const s=r.scope.seeds
   const entries=r.rows.filter(t=>t.arm===arm)
   if(s.length<3||new Set(s).size!==s.length||entries.length!==s.length)return null
   const values=s.map(n=>entries.find(t=>t.seed===n))
   return values.every(t=>t&&success(t)&&t.expected_steps===r.steps&&
     validScore(t.val_auc)&&validScore(t.val_ap))?values:null
 }

 // 只减同一批已发布的种子标量。强树来自已有的按批核对，不能从另一时期补 AP。
 function differences(r,a,b){
   if(!r.ready)return null
   const left=atSeeds(r,a),right=atSeeds(r,b)
   if(!left||!right)return null
   const auc=left.map((x,i)=>x.val_auc-right[i].val_auc)
   const ap=left.map((x,i)=>x.val_ap-right[i].val_ap)
   return {auc:mean(auc),ap:mean(ap),positive:[...auc,...ap].every(x=>x>0),
     negative:[...auc,...ap].every(x=>x<0)}
 }

 function evaluate(r){
   const ready=r.complete&&r.bound&&r.queries===0&&r.predictions===0&&r.steps>0&&
     r.rows.length===r.scope.seeds.length*r.arms.length&&r.arms.every(k=>atSeeds(r,k))
   const res={...r,ready:!!ready}
   const scores=ready&&atSeeds(r,r.primary)
   const fixed=differences(res,r.primary,r.scope.fixed)
   const work=differences(res,r.primary,r.scope.working)
   const tree=ready&&Array.isArray(r.treeDelta)&&r.treeDelta.length===r.scope.seeds.length?
     mean(r.treeDelta):null
   res.scores={auc:scores?mean(scores.map(t=>t.val_auc)):null,
     ap:scores?mean(scores.map(t=>t.val_ap)):null,
     fixedAuc:fixed?.auc??null,fixedAp:fixed?.ap??null,treeAuc:tree,treeAp:null}
   res.win=work?.positive??null
   res.cost=cost(r.rows.filter(closed))
   return res
 }

 // 版本、数据、输入、协议、对照均在分组键内。拿不到配方摘要时，逐项保留费用，不推断重复。
 function costStats(rows){
   const failed=rows.filter(x=>x.state==='failed'||x.state==='settled'&&x.exit_code!==0).length
   const repeated=rows.filter(x=>x.repeat===true)
   const known=rows.filter(x=>typeof x.repeat==='boolean')
   const cardHours=cost(rows),repeatHours=cost(repeated)
   return {count:rows.length,failed,success:rows.filter(success).length,cardHours,
     average:share(cardHours,rows.length),configs:new Set(rows.map(x=>x.config).filter(Boolean)).size,
     unknownConfigs:rows.filter(x=>!x.config).length,known:known.length,repeated:repeated.length,
     repeatHours,repeatShare:known.length===rows.length?share(repeatHours,cardHours):null,
     controls:cost(rows.filter(x=>x.control))}
 }

 function familyMap(families){
   const keys=new Map()
   for(const [k,,,topics] of families)for(const topic of topics)keys.set(topic,keys.has(topic)?unknown:k)
   return keys
 }

 function assign(input,families){
   const index=familyMap(families)
   const groups=new Map()
   for(const r of uniqueRounds(input)){
     const scope=scopeKey({...r.scope,steps:r.steps})
     if(!groups.has(scope))groups.set(scope,[])
     const started=r.rows.some(t=>closed(t)||t.state==='started')
     const full=r.verified===true&&r.stop===false&&r.rows.length>0&&r.rows.every(success)&&
       r.rows.length===r.arms.length*r.scope.seeds.length&&r.arms.every(k=>r.scope.seeds.every(
         seed=>r.rows.some(t=>t.arm===k&&t.seed===seed)))
     groups.get(scope).push(evaluate({...r,scope:{...r.scope,steps:r.steps},
       direction:index.get(r.topic)??unknown,started,complete:full}))
   }
   return [...groups.values()].map(series=>enrich(series))
 }

 function trend(series,metric){
   let best=null,record=null,stale=null,hours=0,missing=false
   return series.map(r=>{
     hours=total([hours,r.cost])
     const v=r.scores[metric]
     if(r.complete&&!finite(v))missing=true
     const improved=finite(v)&&(best===null||v>best)
     if(improved){best=v;record=r.number;stale=0}
     else if(r.complete&&finite(v)&&stale!==null)stale++
     return {r,value:v,best:missing?null:best,record:missing?null:record,
       stale:missing?null:stale,improved:!missing&&improved,hours}
   })
 }

 function change(items,metric){
   const rows=items.filter(x=>x.complete),first=rows[0]?.scores[metric],last=rows.at(-1)?.scores[metric]
   return {first:first??null,last:last??null,
     delta:rows.length>=2&&rows.every(r=>finite(r.scores[metric]))?last-first:null}
 }

 function distribution(rounds,families){
   const buckets=new Map(families.map(([key,title,,topics])=>[key,{key,title,topics}]))
   buckets.set(unknown,{key:unknown,title:'未分类',topics:[]})
   const all=cost(rounds.flatMap(x=>x.billed))
   const rows=[...buckets.values()].map(group=>{
     const list=rounds.filter(x=>x.direction===group.key)
     const tasks=list.flatMap(x=>x.billed),s=costStats(tasks)
     const asked=distinct(rounds.flatMap(x=>[x.topic,...x.also]).filter(t=>group.topics.includes(t)))
     const fallback=distinct(list.map(r=>r.hypothesis||r.key))
     const last=list.map(r=>r.date).filter(d=>Number.isFinite(Date.parse(d))).sort().at(-1)
     return {...group,list,asked,questions:group.key===unknown?fallback.length:asked.length,
       ...s,fraction:share(s.cardHours,all),last,change:change(list,'fixedAuc')}
   }).filter(x=>x.key!==unknown||x.list.length)
   return ordered(rows,x=>-(x.cardHours??-1))
 }

 // 只看同一口径下最近的完整批次。若有缺证据的完整批次，不能跳过它再向前选一批。
 function risk(series,policy){
   const n=policy.window
   const window=series.filter(r=>r.complete).slice(-n)
   const insufficient=window.length<n
   const sums=new Map()
   for(const r of window)sums.set(r.direction,total([sums.has(r.direction)?sums.get(r.direction):0,r.cost]))
   const hours=total(window.map(x=>x.cost))
   const [top]=ordered([...sums].filter(([k])=>k!==unknown),x=>-x[1])
   const prop=top&&!(sums.get(unknown)>0)&&!insufficient?share(top[1],hours):null
   const wins=!insufficient&&window.every(r=>typeof r.win==='boolean')?window.filter(x=>x.win).length:null
   const findings=!insufficient&&window.every(r=>r.conclusion.measurable)?
     window.filter(r=>r.conclusion.fresh).length:null
   const signals=[['A',prop,policy.share],['B',wins,policy.wins],['C',findings,policy.findings]]
     .map(([code,value,threshold])=>({code,value,threshold,
       hit:!finite(value)?null:code==='A'?value>=threshold:value<=threshold}))
   const fired=signals.filter(v=>v.hit===true).length,unknowns=signals.filter(v=>v.hit===null).length
   return {window,insufficient,signals,fired,unknowns,leader:top?.[0],
     level:unknowns?null:fired>=3?'pause':fired>=2?'review':'normal'}
 }

 function analyze(series,families,policy,span=5,metric='fixedAuc'){
   if(!series.length)return null
   if(new Set(series.map(r=>scopeKey(r.scope))).size!==1)throw Error('04 §4：不可合并不同评测范围')
   const history=series.filter(x=>x.started)
   const rounds=span==='all'?history:history.slice(-span)
   const billed=rounds.flatMap(x=>x.billed)
   const ledger=costStats(billed),decisions=researchOutput(history,rounds,billed)
   const curve=trend(history,metric)
   return {scope:series[0].scope,history,rounds,billed,ledger,decisions,metric,
     pending:series.filter(x=>!x.complete&&!x.stop),lifetime:costStats(history.flatMap(r=>r.billed)),
     lastFive:costStats(history.slice(-5).flatMap(r=>r.billed)),change:change(rounds,metric),
     curve:curve.filter(x=>rounds.includes(x.r)),risk:risk(history,policy),
     directions:distribution(rounds,families)}
 }

 // 04 §4。只复核登记过的具体配对。未保留配方不等于排除了假设。
 // 一个原问题、同一命题或相同证据至多计一次。每轮也最多计一次。
 function conclusionFor(r,seen){
   const empty=status=>({status,fresh:false,measurable:false})
   if(r.stop)return empty(r.rows.some(t=>t.state==='failed')?'technical':'unknown')
   if(!r.complete)return empty('pending')
   const note=r.note
   if(!r.ready||!r.audited||!note?.test?.length||!r.decision||!note.reviewed)return empty('unknown')
   const pairs=note.test.map(([a,b])=>differences(r,a,b))
   if(pairs.some(x=>!x))return empty('unknown')
   const status=pairs.every(x=>x.positive)?'support':pairs.some(x=>x.negative)?'exclude':'insufficient'
   if(status==='insufficient')return {status,fresh:false,measurable:true}
   // 反向表述、重复命名与拆分报告不会多给一次产出。
   const proof=note.test.map(pair=>pair.map(k=>r.configs[k]).sort())
   if(!note.hypothesis||proof.flat().some(x=>!x))return empty('unknown')
   const claims=[id('hypothesis',note.hypothesis),id('primary',r.configs[r.primary]),
     ...proof.map(x=>id('pair',x))]
   if(r.topic!=null)claims.push(id('topic',r.topic))
   const fresh=!claims.some(k=>seen.has(k))
   claims.forEach(k=>seen.add(k))
   return {status,measurable:true,fresh,ref:r.study}
 }

 function stopRule(r){
   const stop=r.note?.stop
   if(!stop||!r.ready||!r.audited)return null
   if(stop.rule==='not_all_above'&&r.window&&Array.isArray(stop.pairs)){
     const tests=stop.pairs.map(([a,b])=>differences(r,a,b))
     return tests.length&&tests.every(Boolean)?tests.some(pair=>!pair.positive):null
   }
   if(stop.rule==='not_all_above'&&Array.isArray(stop.references)){
     const tests=stop.references.map(ref=>differences(r,r.primary,ref))
     return tests.length&&tests.every(Boolean)?tests.some(pair=>!pair.positive):null
   }
   const pair=differences(r,r.primary,stop.reference)
   if(!pair)return null
   if(stop.rule==='all_below')return pair.negative
   if(stop.rule==='not_all_above')return !pair.positive
   return null
 }

 function enrich(series){
   const seen=new Map(),excluded=new Map(),claims=new Set(),versions=new Set()
   for(const r of series){
     // 各次计算均以同范围的全部历史为前缀，再切换展示窗口，避免丢掉窗口外的前次记录。
     r.conclusion=conclusionFor(r,claims)
     r.trigger=stopRule(r)
     r.billed=r.rows.filter(closed).map(row=>{
       const config=r.configs[row.arm]||null
       const identity=config?id(config,row.expected_steps??r.steps,row.seed):null
       const prior=identity?seen.get(identity):null
       const repeat=identity?!!prior:null
       const control=row.arm!==r.primary
       const reason=r.note?.repeat?.[row.arm]
       let why='unknown',suspect=null
       if(identity){
         if(!prior){why=versions.has(config)?'seed':'first';suspect=false}
         else if(control&&([r.scope.fixed,r.scope.working].includes(row.arm)||
                    r.window&&r.note?.test?.some(([a,b])=>a===r.primary&&b===row.arm))){
           why='control';suspect=false
         }else if(reason?.because==='control'&&control&&reason.source===prior.key){
           why='control';suspect=false
         }else if(reason?.because==='retry'&&prior.failed&&reason.source===prior.key){
           why='retry';suspect=false
         }else if(reason?.because==='evidence'&&reason.source!==r.key&&
                  series.some(p=>p.number<r.number&&p.key===reason.source&&p.audited&&p.conclusion?.fresh)){
           why='evidence';suspect=false
         }else if(!control&&r.note?.test?.length&&reason?.because==='unchanged'&&
             reason.source===excluded.get(id(config,sameTest(r)))){
           why='suspect';suspect=true
         }
         versions.add(config)
         seen.set(identity,{key:r.key,failed:row.state==='failed'})
       }
       return {...row,config,control,repeat,why,suspect,prior:prior?.key}
     })
     if(r.conclusion.status==='exclude'&&r.configs[r.primary])
       excluded.set(id(r.configs[r.primary],sameTest(r)),r.key)
   }
   return series
 }

 // 03 §5.1。仅用明确登记的期限及后续实际执行复核。下一批仍复训对照不能解释为违背停止。
 function response(r,history){
   if(r.trigger===false)return 'none'
   if(r.trigger!==true)return 'unknown'
   const {within}=r.note.stop
   const origin=r.configs[r.primary]
   if(!Number.isInteger(within)||within<1||!origin)return 'unverified'
   const later=history.filter(x=>x.number>r.number&&x.started).slice(0,within)
   if(later.some(x=>x.configs[x.primary]===origin&&x.rows.some(t=>t.arm===x.primary&&
       (closed(t)||t.state==='started'))))return 'continued'
   for(const next of later){
     if(!next.ready||!next.configs[next.primary])return 'unverified'
     if(next.note?.previous?.includes(r.key)&&next.audited&&
        ['pause','pivot','end','revise'].includes(r.note.action))return 'responded'
   }
   return later.length<within?'pending':'unverified'
 }

 // 只连接已核验的跨期比较，不从留出标量计算评测判定。
 // 对反证复验要求评测端给出“更低”。“更高未通过”本身不能用来证明原候选更低。
 function linkReplication(origin,ref,source){
   const absent={verified:false}
   if(!origin||!ref||ref.source!==origin.key||origin.primary!==ref.candidate||
      origin.contract!==source.contract||origin.scope!==source.scope||
      source.split!=='out_of_time'||source.verified!==true||source.stop!==false||
      !Array.isArray(source.evidence)||!source.weeks?.length||source.weeks.some(w=>w<=source.holdout)||
      new Set(source.weeks).size!==source.weeks.length)return absent
   const rows=source.evidence.filter(r=>r.candidate===ref.candidate&&r.reference===ref.reference&&
      r.factor===ref.factor&&r.n_pairs===source.seedCount)
   if(rows.length!==source.weeks.length||!source.weeks.every(w=>rows.some(r=>r.week===w)))return absent
   return {source:origin.study,candidate:origin.primary,split:source.split,verified:true,distinctPeriods:true,rows}
 }
 function replication(r){
   if(!r.replication)return 'untried'
   const link=r.replication
   if(link.source!==r.study||link.candidate!==r.primary||link.split!=='out_of_time'||
      link.verified!==true||!link.distinctPeriods)return 'insufficient'
   if(!link.rows?.length||link.rows.some(t=>!['更高','更低','持平'].includes(t.direction)))return 'insufficient'
   if(r.conclusion.status==='exclude')
     return link.rows.every(t=>t.direction==='更低')?'passed':'failed'
   if(r.conclusion.status!=='support'||link.rows.some(t=>!['通过','未通过'].includes(t.verdict)))return 'insufficient'
   return link.rows.every(t=>t.verdict==='通过'&&t.direction==='更高')?'passed':'failed'
 }

 function researchOutput(history,rounds,billed){
   const complete=rounds.filter(x=>x.complete),findings=complete.filter(x=>x.conclusion.fresh)
   const covered=complete.filter(r=>r.conclusion.measurable)
   const measurable=billed.filter(r=>r.suspect!==null),suspected=measurable.filter(r=>r.suspect)
   const triggers=complete.filter(r=>r.trigger===true).map(r=>({
     r,status:response(r,history),again:history.filter(x=>x.number>r.number&&r.configs[r.primary]&&
       x.configs[x.primary]===r.configs[r.primary]&&x.rows.some(t=>t.arm===x.primary&&(closed(t)||t.state==='started')))
   }))
   const misses=complete.filter(r=>r.trigger===null)
   const responded=triggers.filter(x=>x.status==='responded').length
   const pending=triggers.filter(x=>!['responded','continued'].includes(x.status)).length
   const replications=findings.map(r=>({r,status:replication(r)}))
   const judged=replications.filter(x=>['passed','failed'].includes(x.status))
   const passes=judged.filter(x=>x.status==='passed').length
   const hours=cost(billed)
   return {findings,covered:covered.length,complete:complete.length,
     yieldRate:covered.length&&covered.length===complete.length?share(findings.length*100,hours):null,
     measurable:measurable.length,suspected:suspected.length,suspectRate:share(suspected.length,measurable.length),
     triggers,unmapped:misses.length,responded,pending,
     responseRate:pending||misses.length?null:share(responded,triggers.length),
     replications,judged:judged.length,passes,replicationRate:share(passes,judged.length)}
 }

 return {assign,analyze,scopeKey,uniqueRounds,differences,distribution,trend,costStats,
   risk,share,change,response,linkReplication,replication,unknown}
})()
