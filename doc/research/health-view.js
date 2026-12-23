// 07 §5.4。所有链接来自固定的研究清单。窗口切换与本地纠偏笔记不向执行端发消息。
const healthMetrics=[
 ['fixedAuc','对 E · ΔAUC'],['treeAuc','对 GBDT · ΔAUC'],['auc','主候选 AUC'],
 ['fixedAp','对 E · ΔAP'],['ap','主候选 AP']
]
const healthMethod={structure:'整体结构对照',ablation:'单项消融',factorial:'交叉消融',capacity:'等容量对照',
 replication:'复验',exploration:'探索'}
const healthAction={continue:'继续探索',revise:'修改假设',repeat:'复验',pause:'暂停',pivot:'转向',end:'结束',layout:'仅取舍排布',retain:'保留对照'}
const healthStatus={support:'支持假设',exclude:'排除假设',insufficient:'证据不足',unknown:'未核齐证据',
 technical:'技术失败',pending:'待复验'}
const healthResponse={none:'未触发',unknown:'条件待核实',unverified:'时限或行动待核实',continued:'仍在追加',
 responded:'如期响应',pending:'观察期未到'}
const healthReplication={untried:'尚未复验',passed:'复验通过',failed:'复验未通过',insufficient:'证据不足'}
const familyName=k=>branchFamilies.find(([v])=>v===k)?.[1]??'未分类'
const healthPct=n=>Number.isFinite(n)?num(n*100,2)+'%':'证据不足'
const hoursText=n=>Number.isFinite(n)?num(n,2)+' 卡时':'成本缺失'
const deltaText=v=>Number.isFinite(v)?signed(v):'—'
const healthID=r=>'R'+String(r.number).padStart(2,'0')
const healthRoute=(r,view)=>r.window?'window-study/'+r.key:view==='pwm'&&r.key==='pilot'?'yambda':r.key
const healthLink=(r,view='pwm',label=healthID(r))=>a(view+'/'+healthRoute(r,view),label)
const healthIndex=series=>series[0].scope.id
const healthCoverage=(x,y)=>y?healthPct(researchHealth.share(x,y)):'暂无分母'
const healthTitle=r=>healthID(r)+' · '+r.tag+' '+r.title
const healthLabels=r=>r.arms.reduce((d,k,i)=>{d[k]=r.tags[i];return d},{})
let healthMetric='fixedAuc'

function healthData(){
 const registry=new Map(healthCatalog.records.map(row=>[row.study,row]))
 const early=[
   ['pilot','状态令牌',pilotInfo,pilotDesign,['E','J','S','U','N','B','C'],'跨周传递状态令牌能否胜过容量对照？'],
   ['bridge','跨周传均值',bridgeInfo,bridgeDesign,null,'只改变跨周消息，能否胜过传递状态令牌？'],
   ['grouping','字段分组',groupingInfo,groupingDesign,null,'同样十组，均衡分组能否胜过语义分组？']
 ]
 const data=[...early,...followups.map(p=>[p.key,p.title,p.info,p.design,null,p.question])]
 const batch=data.flatMap(([key,title,info,design,labels,question],i)=>{
   if(!info)return []
   const tags=labels??design.map(([k,tag])=>k.startsWith('joint_')?k.slice(6):tag.split(' · ')[0])
   const spec=lookupRound(key),meta=registry.get(info.study)
   const arms=design.map(([arm])=>arm),primary=arms[2],contract=roundContract(key)
   const valid=!!meta&&meta.key===key&&meta.contract===contract&&meta.primary===primary&&
     (i<3||meta.release===spec.release&&meta.topic===spec.topic)&&arms.every(k=>meta.configs[k])
   const source=valid?meta:null
   const aligned=i===0?reviewMatches:!!treeDifferences(info,primary)
   const reviewed=i===0||treeSource?.coverage.some(([study])=>study===info.study)
   const decision=aligned?researchDecisions.find(([k,tag])=>key===k&&tags[2]===tag)?.[4]:null
   // 缺少身份时单独列示，不能从同名试验猜测配置、方向、训练行或判定条件。
   const scope={dataset:'Yambda 5B',task:'drop_50',contract,split:'train_holdout',seeds,
     version:source?.scope??info.study,inputs:'346 维 · 12 周',population:'五窗同人留出',
     anchors:[11,13,15,17,19],holdout:19,protocol:'末轮 · 10 轮 · 512',fixed:'joint_E',
     working:source?.working??null,fixedConfig:source?.configs.joint_E,
     workingConfig:source?.configs.joint_J,tree:treeSource?.recipe??null}
   const reference=healthCatalog.replications.find(x=>x.source===key)
   const link=reference&&healthReplicationProof(reference,source)
   return [{...info,scope,number:i+1,key,title,question,arms,tags,tag:tags[2],primary,
     topic:spec?.topic??null,registeredTopic:spec?.topic,also:source?.note.also??[],configs:source?.configs??{},decision,
     release:source?.release,hypothesis:source?.note.hypothesis,note:source?.note,
     steps:spec?.steps??31040,bound:valid&&(!reviewed||aligned),audited:valid&&aligned,
     treeDelta:treeDifferences(info,primary),replication:link}]
 })
 const series=researchHealth.assign(batch,branchFamilies)
 for(const rows of series){
   const v=rows[0].scope.contract
   const key=series.filter(xs=>xs[0].scope.contract===v).length===1?v:v+'-'+rows[0].key
   for(const r of rows)r.scope.id=key
 }
 return series
}

function healthReplicationProof(ref,source){
 // 当前唯一的跨期摘录来自契约 1.1 的 E，不能给后续用户状态候选补分。
 return researchHealth.linkReplication(source,ref,{...statusInfo,contract:'1.1',scope:'y5b-weekly-v1-5w-346-h19',
   split:'out_of_time',weeks:[23,27],holdout:19,seedCount:seeds.length})
}

function healthSelection(key,range){
 const series=healthData().concat(healthWindowSeries())
 // 默认展示最新可完整计算风险的范围。最新在途或不足五轮的范围始终另列入口。
 const target=series.find(s=>healthIndex(s)===key)??
   series.filter(s=>s.filter(r=>r.complete).length>=healthCatalog.policy.window).at(-1)??
   series.filter(s=>s.some(r=>r.complete)).at(-1)??series.at(-1)
 const span=range==='all'?'all':range==='10'?10:5
 const analysis=target?researchHealth.analyze(target,healthFamilies(target),healthCatalog.policy,span,healthMetric):null
 return {series,target,span,analysis}
}
function healthRange(rows){
 if(!rows.length)return '尚无结算'
 if(rows.length===1)return healthID(rows[0])
 const skipped=rows.at(-1).number-rows[0].number+1!==rows.length
 return healthID(rows[0])+'–'+healthID(rows.at(-1))+(skipped?'（'+rows.length+' 轮）':'')
}
function riskText(risk){
 if(risk.insufficient)return '样本不足'
 if(risk.unknowns)return '证据不足 · 至少 '+risk.fired+' 项触发'
 return {normal:'常规跟踪',review:'建议复盘方法与方向',pause:'建议暂停同类追加，重评路线'}[risk.level]
}
function healthAdvice(risk){
 if(risk.insufficient)return '同一范围已完成 '+risk.window.length+' / '+healthCatalog.policy.window+' 轮，暂不判断风险。'
 if(risk.unknowns)return '先核对缺失证据，当前只能确认至少 '+risk.fired+' 项信号。'
 if(risk.level==='pause')return '建议暂停同类追加，先为竞争性假设设计能区分两种解释的对照。'
 if(risk.level==='review')return '继续追加前，建议比较其他方向的证据，复盘工作对照和实验方法。'
 if(risk.signals[1].hit)return '主候选未稳定胜出。保留能排除假设的结果，下一轮先说明要解决哪项反例。'
 return '按既定计划追踪，优先复验仍缺跨期证据的结论。'
}
function healthSummary(){
 const {analysis:d}=healthSelection()
 if(!d)return '<div class="rh-short">'+a('research-health','RSI 研究评测 · 暂无可比轮次 →')+'</div>'
 const top=d.directions.find(x=>x.key!==researchHealth.unknown&&x.cardHours>0)
 const {risk,ledger:l,decisions:o}=d
 const text=top?safe(top.title)+'占 '+healthPct(top.fraction):'方向证据不足'
 const claim=o.covered?'复核到 '+o.findings.length+' 条新结论':'结论待核验'
 return '<a class="rh-short" href="#research-health"><span><b>RSI 研究评测</b> '+safe(d.scope.dataset)+' · '+d.scope.anchors.length+' 窗 · '+healthRange(d.rounds)+' · 契约 '+d.scope.contract+
   '</span><span>'+text+' · '+hoursText(l.cardHours)+' · '+claim+'</span><strong>'+riskText(risk)+' ↗</strong></a>'
}
function healthPanelTitle(index,title,aside=''){
 return '<div class="rh-heading"><h2><small>'+index+'</small>'+safe(title)+'</h2>'+aside+'</div>'
}
function healthStatusList(d,series){
 const msg=series.flatMap(s=>s.filter(r=>!r.complete)).map(r=>{
   const active=r.rows.filter(t=>t.state==='started').length
   const state=r.stop?'已中止':overdue(r)?'进度快照已过期':active+' 项已启动'
   return healthLink(r,'timeline',healthTitle(r))+' · 契约 '+r.scope.contract+' · '+state+' · '+
     r.billed.length+' / '+r.rows.length+' 项结算 · '+hoursText(r.cost)
 }).join('　')
 return msg?'<p class="rh-live">'+msg+'。未核验的成绩不进入趋势和预警。</p>':''
}

function healthControls(series,d,span){
 const options=series.map(rows=>[healthIndex(rows),healthScopeLabel(rows[0])+' · '+healthRange(rows)])
 const selected=pick('rh-version','训练范围',options,d.scope.id)
 const periods=[[5,'最近 5 轮'],[10,'最近 10 轮'],['all','全部历史']].map(([k,name])=>
    '<a href="#research-health/'+d.scope.id+'/'+k+'"'+(span===k?' aria-current="true"':'')+'>'+name+'</a>').join('')
 return '<div class="rh-controls">'+selected+'<div class="rh-choices" role="group" aria-label="统计轮次">'+periods+'</div></div>'
}
function healthStrip(d){
 let cursor=0
 const values=d.directions.filter(g=>g.fraction>0)
 if(!values.length)return '<p>未结算或成本证据不足</p>'
 return '<svg class="rh-strip" role="img" aria-label="'+safe(values.map(g=>g.title+' '+healthPct(g.fraction)).join('，'))+
  '" viewBox="0 0 500 12" preserveAspectRatio="none">'+values.map(g=>{
    const left=cursor;cursor+=500*g.fraction
    return '<rect class="rh-pigment rh-'+safe(g.key)+'" x="'+left+'" width="'+(cursor-left)+'" height="12"><title>'+safe(g.title)+' '+healthPct(g.fraction)+'</title></rect>'
  }).join('')+'</svg>'
}
function healthOverview(d){
 const {rounds,risk,ledger:bill,decisions:o,lifetime,history}=d
 const top=d.directions.find(g=>g.key!==researchHealth.unknown&&g.cardHours>0)
 const count=rounds.filter(r=>r.complete)
 const last=count.at(-1),before=count.at(-2)
 const swing=top?.change.delta
 const trend=Number.isFinite(swing)?'首尾主候选对 E 的 ΔAUC 变化 '+deltaText(swing)+'。':'尚无两次可比的完整结果。'
 const examples=rounds.slice(-3).map(r=>healthLink(r,'decisions',r.title)).join('、')
 const recent=before?.decision?healthLink(before,'decisions',healthID(before))+' '+safe(before.decision)+
   (last.note?.previous.includes(before.key)?' 随后检验'+healthLink(last,'pwm',last.title)+'。':''):'没有可核验的上一轮取舍。'
 const negatives=o.findings.filter(r=>r.conclusion.status==='exclude').length
 const st=researchHealth.trend(history,'fixedAuc').filter(t=>t.r.complete).at(-1)
 const since=Number.isInteger(st?.stale)?st.stale?'连续 '+st.stale+' 轮未刷新对 E 的最佳 ΔAUC。':'最近的可比记录刷新或首次建立对 E 的最佳 ΔAUC。':'没有可追溯的历史最佳。'
 const reviewCost=bill.repeated&&d.billed.filter(t=>t.repeat&&t.why==='control').length===bill.repeated?
   bill.repeated+' 次对照复训':bill.repeated+' 次复训'
 const flagged=risk.signals[0].hit
 const concentration=flagged===true?'集中度达到提醒线':flagged===false?'集中度低于提醒线':'集中度待核对'
 return '<section class="rh-overview" aria-label="负责人速览">'+
   '<article><h2>方向对不对？</h2><strong>'+(top?safe(top.title)+' <b>'+healthPct(top.fraction)+'</b>':'方向证据不足')+'</strong>'+
     healthStrip(d)+'<p>'+(top?'投入最多的方向共 '+top.list.length+' 轮。'+trend:'缺少可归类的结算。')+'</p><small>'+concentration+'</small></article>'+
   '<article><h2>方法合不合理？</h2><strong>'+(last?safe(healthMethod[last.note?.method]??'方法未登记'):'待核验')+
     ' <b>'+reviewCost+'</b></strong><p>'+(examples||'没有已启动的研究')+'</p><p>'+recent+'</p>'+
     '<small>'+(o.complete?'停止或转向条件触发 '+o.triggers.length+' 次'+(o.unmapped?' · 另有 '+o.unmapped+' 轮待核实':''):'停止条件待核实')+'</small></article>'+
   '<article><h2>投入值不值得？</h2><strong>'+hoursText(bill.cardHours)+' <b>'+bill.count+' 次</b></strong><p>'+
     (o.covered?(o.covered===o.complete?'新增 ':'已核对的 '+o.covered+' 轮新增 ')+o.findings.length+' 条可复核结论，其中 '+negatives+' 条为反证。':'结论证据不足。')+since+'</p>'+
     '<small>最近 '+Math.min(5,history.length)+' 轮 '+d.lastFive.count+' 次 · '+hoursText(d.lastFive.cardHours)+'<br>本范围累计 '+lifetime.count+' 次 · '+hoursText(lifetime.cardHours)+'</small></article></section>'
}
function healthLinks(r){
 return '<div class="rh-links">'+healthLink(r,'pwm','假设与方案')+healthLink(r,'timeline','实验')+healthLink(r,'decisions','决策')+
   (r.window?windowOrigin(r.window):r.release?ext(repo+'/blob/'+r.release+'/doc/pwm/'+r.key+'.md','原方案'):'')+'</div>'
}
function healthSignals(d){
 const risk=d.risk,p=healthCatalog.policy
 const labels={A:'方向集中',B:'模型停滞',C:'证据停滞'}
 const reasons={
   A:'投入最高的已登记方向为'+(risk.leader?safe(familyName(risk.leader)):'未确定')+'。包含整轮对照。存在未分类成本时不判断。',
   B:'固定用提案的工作对照 J。三个配对种子的 AUC、AP 均严格提高才算本轮胜出。',
   C:'按原始配对标量核对支持与排除。相同假设、命题或重复报告不增加产出。'
 }
 const lines=risk.signals.map(s=>{
   const css=s.hit===null?'na':s.hit?'hit':'ok'
   const mark=s.hit===null?(risk.insufficient?'样本不足':'证据不足'):s.hit?'已触发':'未触发'
   const value=s.hit===null?'—':s.code==='A'?healthPct(s.value):s.value+(s.code==='B'?' 轮胜出':' 条新增')
   const threshold=s.code==='A'?'≥ '+healthPct(s.threshold):'≤ '+s.threshold+(s.code==='B'?' 轮':' 条')
   const covered=risk.window.map(r=>{
     const proof=s.code==='A'?familyName(r.direction)+' · '+hoursText(r.cost):s.code==='B'?
       r.win===null?'证据不足':r.win?'六项全正':'未满足六项全正':
       healthStatus[r.conclusion.status]+(r.conclusion.fresh?' · 新增':'')
     return '<li><span>'+healthLink(r,'pwm',healthTitle(r))+'　'+safe(proof)+'</span>'+healthLinks(r)+'</li>'
   }).join('')
   return '<details class="rh-signal rh-'+css+'"><summary><span class="rh-code">'+s.code+'</span>'+
     '<b>'+labels[s.code]+'</b><span>'+value+'</span><small>阈值 '+threshold+'</small><em>'+mark+'</em></summary>'+
     '<div><p>'+reasons[s.code]+' '+(risk.insufficient?'只有 '+risk.window.length+' 轮，至少需要 '+p.window+' 轮。':'')+'</p>'+
     '<ol class="rh-source">'+covered+'</ol></div></details>'
 }).join('')
 return '<section class="paper rh-risk" aria-label="研究风险">'+
  '<div class="rh-risk-lead"><span class="kicker">局部最优风险　/　'+healthRange(risk.window)+'</span><h2>'+riskText(risk)+'</h2>'+
  '<p>'+healthAdvice(risk)+'</p><small>触发 '+risk.fired+' 项 · 未知 '+risk.unknowns+' 项　样本 '+risk.window.length+' / '+p.window+' 轮</small></div>'+
  '<div>'+lines+'</div><p class="rh-foot">点击信号核对原记录。初始阈值尚未校准。0–1 项常规跟踪，2 项建议复盘，3 项建议暂停同类追加。只提供管理建议，不改动训练调度或原有停止规则。</p></section>'
}

function healthDirections(d){
 const items=d.directions.map(g=>{
   const share=Number.isFinite(g.fraction)?healthPct(g.fraction):'—'
   const warning=g.key!==researchHealth.unknown&&g.fraction>=healthCatalog.policy.share&&
     g.list.filter(r=>r.complete).length>=2&&Number.isFinite(g.change.delta)&&g.change.delta<=0
   const row='<span class="rh-dir-name"><i class="rh-pigment rh-'+safe(g.key)+'"></i>'+safe(g.title)+
     (warning?'<em>集中且未提升</em>':'')+'</span>'+
     '<span class="rh-dir-bar"><svg viewBox="0 0 300 9" preserveAspectRatio="none" aria-hidden="true"><rect class="rh-pigment rh-'+safe(g.key)+
     '" width="'+(300*(g.fraction??0))+'" height="9"/></svg><b>'+share+'</b></span>'+
     '<span>'+hoursText(g.cardHours)+'</span><span>'+g.questions+' 题 · '+g.list.length+' 轮</span>'+
     '<span>'+g.count+' 次 · '+(g.unknownConfigs?'配置待核':g.configs+' 配置')+'</span><span>'+deltaText(g.change.last)+
     (g.last?'<small>核对 '+stamp(g.last).slice(5,16)+'</small>':'')+'</span>'
   const links=g.key===researchHealth.unknown?'没有方向登记，不从模型名推断。':d.history[0]?.window?
    '按已核对的设计补充方向分类。每批只归入一个方向，含配套对照。':a('routes/branches/'+g.key,'查看研究方向 →')+
    '　共登记 '+g.topics.length+' 题。关联问题仅列引用，费用归属本轮主题。'
   const cols=g.list.map(r=>[healthLink(r,'decisions',healthTitle(r)),r.billed.length,hoursText(r.cost),
     deltaText(r.scores.fixedAuc),deltaText(r.scores.treeAuc),stamp(r.date).slice(5,16)])
   return '<details class="rh-direction"><summary>'+row+'</summary><div><p>'+links+'</p>'+
     (warning?'<p class="rh-caution">该方向耗时集中，窗口末次对 E 的增益未高于首轮。建议复盘。</p>':'')+
     (cols.length?table(['轮次与决策','训练','结算','对 E ΔAUC','对树 ΔAUC','核对时间'],cols,'rh-grid'):
       '<p>本范围没有归入该方向的已执行轮次。</p>')+'</div></details>'
 }).join('')
 return '<section class="paper rh-section">'+healthPanelTitle('01','算力投向了哪里',badge(healthRange(d.rounds)))+
   '<div class="rh-dir-title"><span>方向</span><span>卡时占比</span><span>投入</span><span>问题与轮次</span><span>训练与配置</span><span>最近对 E ΔAUC</span></div>'+
   items+'<p class="rh-foot">按整轮主问题计费，含配套基线和消融。引用同一训练不重复计费。展开方向查看所有轮次，时间为最近公开核对时间，未记录实际完训时刻。</p></section>'
}

const healthScore=(x,k)=>!Number.isFinite(x)?'—':['auc','ap'].includes(k)?num(x):signed(x)
function healthPlot(curve,metric,byHours){
 const title=byHours?'投入增加后，最佳成绩还在提高吗？':'每轮主候选表现如何？'
 const measure=healthMetrics.find(([k])=>k===metric)[1]
 const axis=byHours?'同范围累计卡时':'执行轮次'
 const x=t=>byHours?t.hours:t.r.number
 const points=curve.filter(t=>Number.isFinite(x(t)))
 const ys=points.flatMap(t=>[t.value,t.best]).filter(Number.isFinite)
 const head='<figure><figcaption>'+title+'</figcaption><p>'+measure+' · '+axis+'</p>'
 if(!ys.length)return head+'<div class="rh-empty">缺少可比成绩或完整成本，暂不绘线。</div></figure>'
 const xs=points.map(x),lo=Math.min(...xs),hi=Math.max(...xs)
 const isDelta=!['auc','ap'].includes(metric)
 let low=Math.min(...ys),high=Math.max(...ys)
 if(isDelta){low=Math.min(low,0);high=Math.max(high,0)}
 const pad=Math.max((high-low)*.12,.00002)
 low-=pad;high+=pad
 const sx=t=>lo===hi?268:85+(x(t)-lo)/(hi-lo)*365
 const sy=v=>21+148*(high-v)/(high-low)
 const yLabel=y=>(y>0&&isDelta?'+':'')+num(y,high-low<.0005?6:4)
 const grid=[0,1,2,3].map(i=>{
   const v=low+(high-low)*i/3,y=sy(v)
   return '<path class="rh-rule" d="M78 '+y+'H463"/><text x="69" y="'+(y+4)+'" text-anchor="end">'+yLabel(v)+'</text>'
 }).join('')+(isDelta?'<path class="rh-zero" d="M78 '+sy(0)+'H463"/>':'')
 // 保留缺失的断点。最佳值在观测点才变化，不能向前插值。
 function path(key){
   let d='',last=null
   for(const t of curve){
     if(![t[key],x(t)].every(Number.isFinite)){last=null;continue}
     const pos=sx(t)+' '+sy(t[key])
     d+=!last?' M'+pos:key==='best'?' H'+sx(t)+' V'+sy(t[key]):' L'+pos
     last=t
   }
   return '<path class="rh-'+key+'" d="'+d+'"/>'
 }
 let last=-Infinity
 const dots=points.map((t,i)=>{
   const pos=sx(t),name=healthID(t.r),score=healthScore(t.value,metric)
   const mark=byHours?num(x(t),1):name
   const label=i===points.length-1||pos-last>63&&sx(points.at(-1))-pos>63
   if(label)last=pos
   const tip=name+' · '+measure+' '+score+' · 此前及本轮最佳 '+healthScore(t.best,metric)+' · 累计 '+hoursText(t.hours)
   const dot=Number.isFinite(t.value)?'<circle class="rh-actual" cx="'+pos+'" cy="'+sy(t.value)+'" r="4.8"/>':''
   const best=Number.isFinite(t.best)?'<circle class="rh-peak" cx="'+pos+'" cy="'+sy(t.best)+'" r="3.1"/>':''
   const hit=Math.min(30,i>0?pos-sx(points[i-1]):30,i+1<points.length?sx(points[i+1])-pos:30)
   const target='<rect class="rh-focus" x="'+(pos-hit/2)+'" width="'+hit+'" y="16" height="157"/>'
   return (label?'<text x="'+pos+'" y="194" text-anchor="middle">'+mark+'</text>':'')+
     '<a href="#process/timeline/'+healthRoute(t.r,'timeline')+'" aria-label="'+safe(tip)+'"><title>'+safe(tip)+'</title>'+target+dot+best+'</a>'
 }).join('')
 return head+'<svg viewBox="0 0 486 211" role="group" aria-label="'+safe(title+' '+measure+'与'+axis)+'">'+
   grid+path('best')+(byHours?'':path('value'))+dots+'</svg></figure>'
}

function healthTrends(d){
 const now=d.curve.filter(x=>x.r.complete).at(-1)
 const history=now?.record?'最佳 R'+String(now.record).padStart(2,'0')+' · '+healthScore(now.best,d.metric)+
   (now.stale?' · 连续 '+now.stale+' 轮未刷新':' · 本轮刷新或首次建立'):'最佳记录证据不足'
 const rows=d.curve.map(({r,value,best,hours})=>[healthLink(r,'timeline',healthID(r)+' · '+r.tag),
   num(r.scores.auc),num(r.scores.ap),deltaText(r.scores.fixedAuc),deltaText(r.scores.fixedAp),
   deltaText(r.scores.treeAuc),deltaText(r.scores.treeAp),num(hours,2),healthScore(value,d.metric),healthScore(best,d.metric)])
 const metric=pick('rh-metric','曲线指标',healthMetrics,d.metric)
 return '<section class="paper rh-section" id="rh-trends">'+healthPanelTitle('02','主候选的收益趋势',metric)+
   '<div class="rh-legend"><span>当轮成绩</span><span>历史最佳</span><strong>'+history+'</strong></div>'+
   '<div class="rh-plots">'+healthPlot(d.curve,d.metric,false)+healthPlot(d.curve,d.metric,true)+'</div>'+
   '<p class="rh-foot">只取原定主候选，按相同种子取指标均值。最佳成绩和累计费用均从本范围首轮算起。点击数据点查看实验。缺失处不连线。</p>'+
   (rows.length?details('逐轮读数与基线差值 · '+rows.length+' 轮',
     table(['轮次与主臂','AUC','AP','对 E ΔAUC','对 E ΔAP','对树 ΔAUC','对树 ΔAP','累计卡时','所选指标','历史最佳'],rows,'rh-grid')+
     '<p>强树只使用同一训练内留出的已核验 GBDT 参照。公开摘录缺少训练内树 AP，跨期 ΔAP 在下方单列。横线表示未提供或不可比较。</p>'):'')+
   '</section>'
}

const healthReasons={first:'首次训练',seed:'同配置的其他种子',control:'必要基线与配套对照',retry:'技术失败后重试',
 evidence:'有新增依据的重探',suspect:'排除后原样追加',unknown:'原因未登记'}
function healthCosts(d){
 const l=d.ledger
 const row=(title,...cells)=>'<div><dt>'+title+'</dt><dd>'+cells.join(' · ')+'</dd></div>'
 const bill=[row('实际结算',l.count+' 次',hoursText(l.cardHours)),row('成功 / 失败',l.success+' / '+l.failed+' 次'),
   row('单次平均',num(l.average,4)+' 卡时'),row('不同配置',l.unknownConfigs?'至少 '+l.configs:l.configs),
   row('已确认重复',l.repeated+' 次',hoursText(l.repeatHours)),row('重复费用占比',healthPct(l.repeatShare))].join('')
 const rows=Object.entries(healthReasons).map(([k,name])=>{
   const tasks=d.billed.filter(t=>t.why===k)
   const stats=researchHealth.costStats(tasks)
   const numbers=d.rounds.filter(r=>r.billed.some(t=>t.why===k)).map(r=>healthLink(r,'timeline')).join(' ')
   return [name,stats.count,stats.repeated,num(stats.cardHours,4),numbers||'—']
 })
 const unknown=l.count-l.known
 const basis=d.rounds.flatMap(r=>r.billed.filter(t=>t.repeat||t.repeat===null).map(t=>[
   healthLink(r,'timeline'),safe(healthLabels(r)[t.arm]),t.seed,healthReasons[t.why],
   t.prior?a('timeline/'+t.prior,'前次记录'):'—',num(t.card_hours,6),t.config?code(t.config.slice(0,12)):'未提供']))
 return '<section class="paper rh-section">'+healthPanelTitle('03','训练费用与重复实验',badge('含失败尝试'))+
   '<dl class="rh-statline">'+bill+'</dl><p class="rh-foot">同一范围内，完整配方摘要、训练步数和种子都相同才计重复。'+
   '额外种子单列，跨期复验另计。参考窗口外的前次记录。'+(unknown?unknown+' 次缺少配置身份，重复计数仅为下限。':'')+
   '所有非主臂共 '+hoursText(l.controls)+'，已计入总额。</p>'+
   details('查看用途、复训原因和相应实验',table(['用途','训练次数','其中重复','卡时','实验'],rows,'rh-grid')+
     (basis.length?table(['轮次','配置','种子','原因','前次','卡时','配置摘要前缀'],basis,'rh-grid'):'<p>无可列出的重复记录。</p>'))+'</section>'
}

function healthTest(r){
 const tags=healthLabels(r)
 return r.note?.test?.map(([a,b])=>tags[a]+' > '+tags[b]).join(' 且 ')||'未登记可执行命题'
}
function healthStop(r){
 const cond=r.note?.stop
 if(!cond)return r.window?.design==='weekpair'?'结构取舍还需同范围强树，单独核对选窗决定':'待核实，缺少可执行条件'
 const deadline=cond.within?' · '+cond.within+' 轮内响应':' · 无可核对的时限'
 if(r.window&&Array.isArray(cond.pairs)){
   const labels=healthLabels(r)
   return cond.pairs.map(([a,b])=>labels[a]+' 对 '+labels[b]).join('、')+' 任一组未达六项全正'+deadline
 }
 if(Array.isArray(cond.references))return r.tag+' 对 '+cond.references.map(k=>healthLabels(r)[k]).join('、')+' 任一组未达六项全正'+deadline
 return r.tag+' 对 '+healthLabels(r)[cond.reference]+(cond.rule==='all_below'?' 六项全负':' 未达六项全正')+deadline
}
function healthMethods(d){
 const {ledger:l,decisions:o}=d
 const findings=o.findings.length
 const noTrigger=!o.triggers.length&&!o.unmapped&&o.complete>0
 const response=Number.isFinite(o.responseRate)?healthPct(o.responseRate):noTrigger?'不适用':o.pending||o.unmapped?'待核实':'证据不足'
 const status=Number.isFinite(o.replicationRate)?healthPct(o.replicationRate):!findings?'暂无可复验结论':o.replications.every(x=>x.status==='untried')?'尚未复验':'证据不足'
 const card=(title,value,info,more)=>'<article><h3>'+title+'</h3><strong>'+value+'</strong><p>'+info+'</p>'+details('查看依据',more)+'</article>'
 const proofs=o.findings.map(r=>'<li>'+healthLink(r,'decisions',healthTitle(r))+' · '+healthStatus[r.conclusion.status]+
   '<p>'+safe(healthTest(r))+'</p>'+healthLinks(r)+'</li>').join('')
 const triggers=o.triggers.map(({r,status,again})=>[healthLink(r,'decisions'),safe(healthStop(r)),healthResponse[status],
    again.map(x=>healthLink(x,'timeline')).join(' ')||'未见'])
 const flags=o.replications.map(({r,status})=>[healthLink(r,'pwm',healthTitle(r)),healthReplication[status]])
 const suspect=d.rounds.flatMap(r=>r.billed.filter(t=>t.suspect!==false).map(t=>[
   healthLink(r,'timeline'),safe(healthLabels(r)[t.arm]),t.seed,healthReasons[t.why]]))
 return '<section class="paper rh-section">'+healthPanelTitle('04','研究方法留下了哪些证据')+
  '<div class="rh-methods">'+
   card('百卡时有效产出',Number.isFinite(o.yieldRate)?num(o.yieldRate,2)+' 条':'证据不足',
    '新增 '+findings+' 条 · 可核对 '+o.covered+' / '+o.complete+' 个完整轮次',
    '<p>支持或排除的独立命题数 ÷ 全部结算卡时 × 100。负结果可计入，技术失败只计成本。一轮至多一条，同一问题或重复证据只算一次。</p>'+
    (proofs?'<ul class="rh-source">'+proofs+'</ul>':'<p>暂无新增的可复核结论。</p>'))+
   card('疑似无效重复率',healthPct(o.suspectRate),
    '疑似 '+o.suspected+' / 可判断 '+o.measurable+' 次 · 未知 '+(l.count-o.measurable)+' 次 · 覆盖 '+healthCoverage(o.measurable,l.count),
    '<p>仅将明确登记无新增依据、且原命题已被反证的同条件主臂重训列为疑似。未登记原因的复训不进入分母。新配置、配套对照、其他种子和有据重探不算疑似。</p>'+
    (suspect.length?table(['轮次','配置','种子','状态'],suspect,'rh-grid'):'<p>没有待查记录。</p>'))+
   card('反证响应率',response,'已核实响应 '+o.responded+' / 触发 '+o.triggers.length+' 次 · '+o.pending+' 次待核实 · 另有 '+o.unmapped+' 轮条件不明',
    '<p>只有可执行的停止条件、明确期限和后续实际行动齐备，才计算如期响应占比。没有触发时不适用。配套重训不会被当作继续推进已停止的主候选。</p>'+
    (triggers.length?table(['触发轮次','预先条件','行动核对','后续同主臂'],triggers,'rh-grid'):'<p>尚无已核实的触发记录。</p>'))+
   card('跨期复现率',status,'通过 '+o.passes+' / 可判 '+o.judged+' 条 · 可判覆盖 '+o.judged+' / '+findings+' · '+healthCoverage(o.judged,findings),
    '<p>只连接原命题与相同对照的独立跨期证据。复现率按可判结论数计算，覆盖率以本范围全部新增结论为分母。无分母不报百分比。</p>'+
    (flags.length?table(['原始结论','跨期状态'],flags,'rh-grid'):'<p>尚无可追溯结论。</p>'))+
  '</div></section>'
}

function healthAuditTrail(d){
 const list=d.rounds.slice().reverse().map(r=>{
   const c=r.conclusion,n=r.note,labels=healthLabels(r)
   const action=r.decision&&n?.reviewed?healthAction[n.action]:'未登记行动'
   const pairs=(n?.test||[]).map(([a,b])=>{
     const diff=researchHealth.differences(r,a,b)
     return [safe(labels[a]+' / '+labels[b]),deltaText(diff?.auc),deltaText(diff?.ap),
       !diff?'缺少完整证据':diff.positive?'六项全正':diff.negative?'六项全负':'方向不一致']
   })
   const refs=(n?.previous||[]).map(key=>a('decisions/'+key,key)).join(' · ')
   return '<details class="rh-trace"><summary><b>'+safe(healthTitle(r))+'</b>'+
      '<span>'+safe(healthMethod[n?.method]??'未登记方法')+'</span><span>'+healthStatus[c.status]+
      (c.fresh?' · 新增':'')+'</span><span>'+action+'</span></summary>'+
     '<div><h3>'+safe(r.question)+'</h3><p>命题　'+safe(healthTest(r))+'</p>'+
     (pairs.length?table(['主张的配对','ΔAUC','ΔAP','三个种子'],pairs,'rh-grid'):'')+
     '<p>停止条件　'+safe(healthStop(r))+' · '+healthResponse[researchHealth.response(r,d.history)]+'</p>'+
     '<p>决策记录　'+safe(r.decision??'尚无已核对的决策。')+'</p>'+
     (refs?'<p>已有研究　'+refs+'</p>':'')+
     '<small>假设 '+safe(r.hypothesis??'未登记')+' · 研究摘要 '+code(r.study.slice(0,16))+'</small>'+
     healthLinks(r)+'</div></details>'
 }).join('')
 return '<section class="paper rh-section">'+healthPanelTitle('05','沿假设回看行动',badge(d.rounds.length+' 轮'))+
    '<p class="rh-foot">每个配对都要求三个种子的 AUC 和 AP 同时胜出。若一项必要配对六项全负，反证只针对该命题。分歧、缺项和技术故障都不记成果。</p>'+
    (list||'<p>还没有已执行实验。</p>')+'</section>'
}

function healthFormal(series){
 const s=statusInfo
 const verified=s?.verified&&!s.stop
 const train=s?.steps.filter(x=>x.role==='train')??[]
 const stats=xs=>researchHealth.costStats(xs.map(t=>({...t,state:t.exit_code===0?'settled':'failed'})))
 // 早期不同的训练窗、留出与批量不能聚成一个与新主候选可比的数字。
 const early=new Map()
 for(const t of Object.values(R)){
   const m=A[t.arm],train=m?.train
   const scope=JSON.stringify([m?.ends,train?.batch_size,train?.epochs,train?.val_fraction])
   if(!early.has(scope))early.set(scope,{model:m,rows:[]})
   early.get(scope).rows.push({exit_code:t.exit,card_hours:t.cost})
 }
 const section=(name,l)=>[name,l.count,l.success,l.failed,num(l.cardHours,4)]
 const byScope=series.map(batch=>{
   const l=researchHealth.costStats(batch.flatMap(r=>r.billed))
   return section(a('research-health/'+healthIndex(batch)+'/all',healthScopeLabel(batch[0])+' · '+healthRange(batch)),l)
 })
 const costs=Array.from(early.values(),({model:m,rows})=>{
   const key=m?.ends&&m.train?m.ends.length+' 窗 · W'+m.ends.at(-1)+' · 批量 '+m.train.batch_size:'范围不明'
   return section(a('timeline','早期开发 · '+key+' · 未分类'),stats(rows))
 }).concat(byScope)
 if(s)for(const backend of ['cpu','npu'])costs.push(section(a('timeline/round','跨期 · '+(backend==='cpu'?'CPU 强树选参':'NPU 神经网络训练')),
   stats(train.filter(t=>t.backend===backend))))
 const symbols={moe:'专家消融',same_input:'同输入强树',frozen:'冻结强树'}
 const rows=verified?s.evidence.map(r=>['W'+r.week,symbols[r.factor],safe(r.candidate+' / '+r.reference),
   deltaText(r.mean_d_auc),deltaText(r.mean_d_ap),safe(r.verdict)]):[]
 return '<section class="paper rh-section">'+healthPanelTitle('06','不同阶段分别看',a('round','跨期验证 →'))+
  '<h3>训练内留出与跨期训练费用</h3>'+table(['执行范围','训练','成功','失败','卡时'],costs,'rh-grid')+
  '<p class="rh-foot">各范围独立结算，不跨版本合计。早期开发 '+safe(study.release)+' 按训练范围分列，只列费用，不推断方向、重复或收益。跨期费用仅统计训练，不含推理。</p>'+
  '<h3>跨期验证 · 契约 1.1</h3>'+
  (rows.length?table(['窗口','问题','候选 / 参照','ΔAUC','ΔAP','判定'],rows,'rh-grid'):'<p>没有完整核验的跨期判定。</p>')+
  '<p class="rh-foot">直接引用已核验的评测器反馈。早期 E 的结果无法证明新主候选已跨期复现。独立锁定验证暂无公开证据。</p></section>'
}

function healthCorrection(d){
 const text='复盘范围　'+healthScopeLabel(d)+' · '+healthRange(d.rounds)+'\n'+
    '执行投入　'+d.ledger.count+' 次 · '+hoursText(d.ledger.cardHours)+'\n'+
    '风险依据　'+healthRange(d.risk.window)+' · '+riskText(d.risk)+'\n'+
    '可复核证据　'+(d.decisions.covered?d.decisions.findings.map(r=>healthID(r)+' '+healthStatus[r.conclusion.status]).join('、')||'没有新增':'待核实')+'\n'+
    '回看路径　#research-health/'+d.scope.id+'/'+d.span+'\n'+
    '建议核对的假设与下一步　'
 return details('整理纠偏意见 · 仅在本页编辑',
   '<p>这里不会提交、保存或干预训练。请在离开页面前自行复制，勿填写敏感信息。</p>'+
   '<textarea id="rh-brief" aria-label="本地纠偏意见" spellcheck="false" autocomplete="off" rows="7">'+safe(text)+'</textarea>'+
   '<button class="rh-choose" type="button" id="rh-choose">选中全文</button>')
}

// 在五窗的可比范围外提示新排布。仅用本批次结算，不进入旧范围的趋势和风险分母。
function healthWindows(series=[]){
 if(!monitorData?.batches.length)return ''
 const list=monitorData.batches.map((_,i)=>sysItem(systemCatalog.studies[i].key)).reverse()
 const latest=list[0]
 const line=list.map(({run,spec,q,capacity})=>{
   const n=q.settled+q.failed
   const group=series.find(batch=>batch.some(r=>r.window?.key===spec.key))
   const use=spec.memory?.use
   const adopted=use?use.length+' 组':'未登记'
   return [a('pwm/window-study/'+spec.key,windowTitle(spec)),safe(spec.version),
     sysState(run),n+' / '+run.rows.length,n?num(q.cost,3):'—',
     capacity?'容量核对':a(memoryPath(spec.key),adopted+' →'),a('decisions/window-study/'+spec.key,'复盘'),
     group?a('research-health/'+healthIndex(group)+'/5','同范围趋势'):capacity?'不参与':'待核对']
 })
 return '<details class="rh-window-note"><summary>'+list.length+' 批独立窗口实验 · '+
   windowTitle(latest.spec)+' 已结算 '+(latest.q.settled+latest.q.failed)+' / '+latest.run.rows.length+
   '</summary><p>按每批的窗口和输入核对配对证据。卡时包含失败。采纳数只统计出结果前明确登记的历史对照。</p>'+
   table(['研究范围','契约','进度','结算','卡时','记忆采纳','决策','评测'],line,'rh-grid')+
   '<p>只有首笔结算确认了训练步数且范围绑定匹配的批次才可合并展示。容量核对、旧五窗、不同排布分别统计。换窗不算跨期复现。</p></details>'
}

function healthPage(key,range){
 if(key==='memory')return memoryPage(range)
 const {analysis:d,span,series}=healthSelection(key,range)
 const title='RSI 研究评测'
 if(!d)return intro('Panel Lab / 研究方法',title,'尚无可用的训练内研究记录。')+healthFormal(series)
 d.span=span
 const latest=series.at(-1)
 const other=latest[0].scope.id!==d.scope.id?
   '<p class="rh-alt">另有 '+a('research-health/'+healthIndex(latest)+'/5',healthScopeLabel(latest[0])+' · '+healthRange(latest))+
     '，分开统计。默认展示最近达到风险样本量的范围。</p>':''
 const sub='训练内留出 · '+healthScopeLabel(d)+' · '+healthRange(d.rounds)
 const brief=healthCorrection(d)
 const page='<div class="rh" data-span="'+span+'">'+intro('研究方法 / '+sub,title,'',healthControls(series,d,span))+
   other+healthWindows(series)+healthStatusList(d,series)+healthOverview(d)+
   (d.history[0]?.window?'<p class="rh-foot">同一留出范围内核对主候选，整批对照计入方向投入。方向按原方案补录。机制比较与选窗决定分别回放，未引入旧五窗强树。</p>':'')+
   '<a class="rm-entry" href="#'+(d.history.at(-1)?.window?memoryPath(d.history.at(-1).key):'research-health/memory')+'"><b>研究记忆</b><span>回看一轮提案能参考哪些旧证据，之后怎样取舍</span><strong>按轮追溯 →</strong></a>'+
   healthSignals(d)+
   '<div class="rh-correction">'+brief+'</div>'+healthDirections(d)+healthTrends(d)+healthCosts(d)+
   healthMethods(d)+healthAuditTrail(d)+healthFormal(series)+
   '<div class="rh-end">'+a('method','口径与公开证据')+' · '+ext(repo+'/blob/main/doc/research/health.md','指标、限制与登记方式')+
   '<p>只读观察，不给 RSI 打总分。研究趋势本身不能证明系统具备自我进化能力。</p></div></div>'
 return page
}

function healthEvents(main){
 main.addEventListener('change',e=>{
   if(e.target.id==='rh-version'){
     const span=main.querySelector('.rh').dataset.span
     location.hash='research-health/'+e.target.value+'/'+span
   }
   if(e.target.id!=='rh-metric'||!healthMetrics.some(([k])=>k===e.target.value))return
   healthMetric=e.target.value
   const [,key,range]=currentPath.split('/')
   const {analysis:d}=healthSelection(key,range)
   if(d&&$('rh-trends')){
     $('rh-trends').outerHTML=healthTrends(d)
     $('rh-metric').focus({preventScroll:true})
   }
 })
 main.addEventListener('click',e=>{
   if(e.target.id==='rh-choose')$('rh-brief')?.select()
 })
}
