// 04 §4、07 §5.4。逐批使用训练前固定的主候选和比较方向。方向为回顾分类，不能改变决策。
function healthWindowRound(item,number,identity){
 const {spec,run,capacity}=item
 if(capacity||!identity||run.study!==spec.study)return null
 const [dataset,mode,anchors]=systemMonitor.studyWindow(systemCatalog,spec)
 const {design,contrasts}=windowPlan(spec)
 const {group,configs,direction,method}=identity
 const arms=design.map(([a])=>a),tags=design.map(([,tag])=>tag),primary=spec.primary
 if(arms[2]!==primary||arms.some(arm=>!Object.hasOwn(configs,arm)))return null
 // 进行中的批次在第一份结算前没有步数。保留实时进度，先不混入趋势。
 const billed=run.rows.filter(t=>t.state==='settled'||t.state==='failed')
 if(!billed.length)return null
 const values=billed.map(t=>t.expected_steps)
 const steps=values.every(x=>Number.isInteger(x)&&x>0&&x===values[0])?values[0]:null
 const scope={dataset:sysDataset(dataset),task:spec.task,contract:spec.version,split:'train_holdout',seeds,
   version:steps?group:spec.study,inputs:'冻结的十二周历史',population:mode,anchors,holdout:anchors.at(-1),
   protocol:'末轮 · 10 轮 · 512',fixed:'joint_E',working:'joint_J',
   fixedConfig:configs.joint_E,workingConfig:configs.joint_J,tree:null}
 const mechanism=windowMechanism(spec),initial=spec.design==='weekpair'
 // VD 的排布选择和结构取舍是两个不同的问题。仅核对原方案中三项必要的单网比较。
 const checks=initial?['AV','D1','VA']:mechanism?.checks
 // 04 §4。复用原问题登记的独立比较。NI 与 NR 都不是主候选，二者缺一不可。
 const required=(checks??[]).map(k=>[tags[2],k])
 if(mechanism?.otherPair)required.push(mechanism.otherPair)
 const valid=checks?.length&&tags[2]===(initial?'VD':mechanism.candidate)&&
   required.every(([a,b])=>tags.includes(a)&&tags.includes(b)&&contrasts.some(p=>p.length===2&&p[0]===a&&p[1]===b))
 const test=valid?required.map(pair=>pair.map(k=>arms[tags.indexOf(k)])):[]
 const verified=!!(valid&&!spec.exclusion&&steps&&run.verified&&!run.stop&&spec.audit&&run.queries===0&&run.predictions===0)
 const outcome=verified?windowOutcome(item):null
 const reviewed=!!outcome&&['keep','end','check'].includes(outcome[0])&&
    (initial?outcome[0]!=='check':!!windowAdvice(item))
 const decision=reviewed?outcome[1]+'。'+outcome[2]+'。':null
 const action=reviewed?(initial?'layout':({keep:'repeat',end:'pause',check:'retain'})[outcome[0]]):null
 const topic='window-'+spec.design
 const stop=initial||!test.length?null:mechanism?.otherPair?{rule:'not_all_above',pairs:test,within:null}:
   {rule:'not_all_above',references:test.map(x=>x[1]),within:null}
 const note={hypothesis:topic,method,test,stop,previous:[],action,reviewed}
 return {...run,window:spec,key:spec.key,scope,number,arms,tags,primary,tag:tags[2],configs,topic,registeredTopic:topic,
   family:direction,title:mechanism?.label??(initial?'总量与单周变化':'待核对方案'),question:windowQuestion(spec),
   steps,bound:!!(steps&&spec.audit&&!spec.exclusion),audited:reviewed,decision,note,hypothesis:topic,treeDelta:null,replication:null}
}

// 顶层按数据集分别编号。原五窗的登记序列保持不变，容量核对不占研究轮次。
function healthWindowSeries(){
 const list=monitorData?.batches??[],counts=new Map(),data=[]
 for(const [i] of list.entries()){
   const spec=systemCatalog.studies[i],item=sysItem(spec.key)
   if(!item||item.capacity)continue
   const [dataset]=systemMonitor.studyWindow(systemCatalog,spec)
   const first=dataset==='yambda_5b'?3+plans.length:0
   const number=(counts.get(dataset)??first)+1
   counts.set(dataset,number)
   const r=healthWindowRound(item,number,windowHealth[spec.key])
   if(r)data.push({...r,order:i})
 }
 const groups=researchHealth.assign(data,healthFamilies(data))
 for(const series of groups){
   const key=series[0].scope.contract+'-'+series[0].key
   for(const r of series)r.scope.id=key
 }
 return groups.sort((a,b)=>a.at(-1).order-b.at(-1).order)
}

function healthFamilies(rows){
 if(!rows[0]?.window)return branchFamilies
 return branchFamilies.map(([key,title,question])=>[key,title,question,
   [...new Set(rows.filter(r=>r.family===key).map(r=>r.topic))]])
}

function healthScopeLabel(r){
 const s=r.scope
 return s.dataset+' · '+s.anchors.length+' 窗 · 契约 '+s.contract
}
