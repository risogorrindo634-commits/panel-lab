// 07§5.4。观测不驱动调度。卡时、累计 CPU 时间和设备采样分别展示。
let monitorData,monitorSnapshot,expiryTimer,deviceSnapshot,devicePools=[]
function setMonitor(snapshot,devices){
 clearTimeout(expiryTimer)
 monitorSnapshot=snapshot
 deviceSnapshot=devices
 const now=Math.floor(Date.now()/1000)
 monitorData=systemMonitor.visible(snapshot,now)
 devicePools=systemMonitor.retainedDevices(devices,now)
 // 仅在下一个读数到期时更新本地显示。不轮询执行端，也不请求新的网页数据。
 let first=Infinity
 for(const p of devicePools)first=Math.min(first,p.rows[0][0])
 for(const p of monitorData?.preparations??[])if(p&&p[0]!==null)first=Math.min(first,p[1])
 for(const b of monitorData?.batches??[]){
   for(const rows of b.pools)if(rows.length)first=Math.min(first,rows[0][0])
   if(b.phases.some(Boolean))first=Math.min(first,Date.parse(b.progress.date)/1000)
 }
 if(!Number.isFinite(first))return
 expiryTimer=setTimeout(()=>{
   setMonitor(monitorSnapshot,deviceSnapshot)
   if(currentPath.startsWith('system-monitor')||currentPath==='process'||currentPath==='home'){
     const y=scrollY, opened=[...$('paper').querySelectorAll('details')].map(d=>d.open)
     render(true)
     $('paper').querySelectorAll('details').forEach((d,i)=>{d.open=!!opened[i]})
     window.scrollTo(0,y)
   }else{
     const teaser=document.querySelector('.sys-teaser')
     if(teaser)teaser.outerHTML=systemTeaser()
   }
 },Math.max(1,Math.min(systemMonitor.week*1000,(first+systemMonitor.week)*1000-Date.now())))
}
const sysClock=t=>Number.isInteger(t)?stamp(new Date(t*1000).toISOString()).slice(5):'—'
const sysPct=x=>Number.isFinite(x)?num(x,2)+'%':'—'
const sysFraction=(x,n)=>n?sysPct(100*x/n):'—'
const sysDataset=k=>({yambda_5b:'Yambda 5B',vk_lsvd:'VK-LSVD'})[k]
function sysDuration(n){
 if(!Number.isFinite(n))return '未采集'
 if(n<60)return num(n,1)+' 秒'
 const t=Math.round(n)
 return [t>=3600?Math.floor(t/3600)+' 小时':'',Math.floor(t/60)%60+' 分',t%60+' 秒'].filter(Boolean).join(' ')
}
function sysPrep(i,spec){
 const [dataset,mode,weeks]=spec?systemMonitor.studyWindow(systemCatalog,spec):systemCatalog.preparations[i]
 if(mode==='prior')return sysDataset(dataset)+' · 第 '+weeks[0]+' 周'
 if(mode==='first')return sysDataset(dataset)+' · 第 '+weeks[0]+' 周 · 记录起点'
 return sysDataset(dataset)+' · '+weeks.length+' 窗'+({dense:'连续',disjoint_targets:'错开目标周',recent:'近期',capacity:'容量核对',single:'独立末窗'})[mode]
}
const windowPlan=spec=>readablePlan(systemMonitor.plan(systemCatalog,plans,spec))
// 04 §2。登记清单按摘要冻结，原文不改。展示时把内部简称“单网”换成读者能直接理解的说法。
function readable(text){
 return text.replaceAll('完整单网','完整模型').replaceAll('单网','神经网络模型')
}
function readablePlan(plan){
 return {...plan,...(plan.summary?{summary:readable(plan.summary)}:{}),
  design:plan.design.map(([arm,tag,text,...rest])=>[arm,tag,readable(text),...rest]),
  ...(plan.criteria?{criteria:plan.criteria.map(row=>row.map(readable))}:{})}
}
// 04 §4。只对已登记的配对给出开发建议。旁支和交互项用于解释，不能倒选主候选。
const windowMechanisms={
 next_rate:{label:'NEXT 微调学习率',candidate:'LX',checks:['NX'],otherPair:['LR','NR'],
   question:'仅提高微调学习率，完整方案和随机初始化能否同时改善？',
   intro:'同窗重训原有六组，新增三组只改微调学习率的配对。',
   method:'以 NJ 的学习率为参照。保留各自的初始化、冻结、输入、步数和任务读出。',
   controls:'LX 对 NX、LR 对 NR 必须同时提高。LI 对 NI 只解释迁移，不补位。'},
 next_full:{label:'next_full',candidate:'NX',checks:['NJ','NI','NR'],otherPair:['NI','NR'],
   question:'先学习历史字段分布，能否让用户状态比从零学习更有用？',
   intro:'在同一训练人群上分开验证权重迁移与微调辅助目标。',
   method:'用前一至两期的状态预测已知历史，恢复遮蔽字段。任务查询读取全部有效历史。',
   controls:'NI 对 NR 验证迁移，NX 对 NI 验证辅助项。NX 与 NJ 的差异只能归因于整套方案。'},
 next_supervised:{label:'NEXT 监督对照',candidate:'NJ',checks:['AV','NF'],
   question:'随机初始化的六层联合注意力能否胜过同参数分解图和现有神经网络模型？',
   intro:'只用观测窗与主任务监督，比较联合图和仅跨期传递状态的分解图。',
   method:'每期保留分组投影与状态。主任务查询有效历史，叠加最后有效状态。没有预训练或自监督损失。',
   controls:'与 NF 参数和训练步数相同。与总量 AV、E 和 J 只比较整体方案。'},
 rhythm:{label:'个人波动',candidate:'R',checks:['AV','C','U','L'],
   question:'相同幅度的活跃下降，对平时稳定和波动大的用户是否意义不同？',
   intro:'保留总量输入，分开检验个人参照点和缩放。',
   method:'以个人过去四周均值为参照，按波动缩放偏差。',
   controls:'总量 AV、关闭偏差 C、不缩放 U 和上周参照 L'},
 cadence:{label:'回访间隔',candidate:'RT',checks:['AV','RD','RG','RB'],
   question:'用户多久回来一次，能否帮助判断这次等待是否异常？',
   intro:'把历史回访间隔和本次已等待天数分开检验。',
   method:'用有效日注意力同时建模已完成的回访间隔和当前等待。',
   controls:'总量 AV、保留日序 RD、仅历史间隔 RG 和仅等待偏置 RB'},
 projection:{label:'字段组投影',candidate:'ZL',checks:['AV','ZG','ZR'],
   question:'保留每列偏差的正负方向，投回原组能否比错置或全局平均更有效？',
   intro:'在压缩字段前保留变化方向，检验组别是否重要。',
   method:'将逐列偏差按正负方向分别投影到原字段组。绝对偏差只用于解释。',
   controls:'总量 AV、均值广播 ZG 和循环错置 ZR'},
 weekalign:{label:'周内对齐',candidate:'PS',checks:['AV','PX','PA','BS'],
   question:'比较不同周的同一天，能否比查看全部历史日更好地识别变化？',
   intro:'用最近四周每天的行为，查询此前八周同一相对日的位置。',
   method:'只关注同一周内位置，保留有效零值。另查对齐是否依赖行为次数。',
   controls:'总量 AV、逐周错位 PX、不限位置 PA 和只看活跃与周龄 BS'},
 boundary:{label:'减半界线',candidate:'TH',checks:['AV','TW','TC','LH'],
   question:'最近四周总量相同的用户，过去跌破这次减半界线的经历能帮助预判未来的下降吗？',
   intro:'区分历史四周总量、到界线的距离和是否严格越过界线。',
   method:'把此前八周的五段四周总量分别与最近四周总量的一半比较。',
   controls:'总量 AV、滑动总量 TW、去掉严格指示 TC 和改用原水平 LH'},
 survival:{label:'等待与个人回访分布',candidate:'WE',checks:['AV','WG'],
   question:'已知平均多久回来一次，当前等待在本人过去间隔中的位置还能帮助预测吗？',
   intro:'把历史完成的回访间隔与本次等待相比，保留原四周总量读出。',
   method:'两个读出都知道等待天数、完整间隔数和均值。只改变超过本次等待的比例如何估计。',
   controls:'总量 AV 与假定每日回访率相同的 WG'},
 query:{label:'任务查询与字段组',candidate:'QG',checks:['AV','QM'],
   question:'在同一周里，主任务单独挑选字段组，能否比给各组相同权重更好？',
   intro:'保留原有的周状态和总量读出，只改变最后汇总字段组的方式。',
   method:'查询已经完成因果交互的全部有效周，每个头只在同一名用户内分配权重。',
   controls:'原总量 AV 与相同参数、同周各组等权的 QM'},
 analog:{label:'相似片段的后续',candidate:'TF',checks:['AV','TX','UF','BF'],
   question:'过去出现相似的两周后，这名用户接下来的四周表现能帮助判断本次风险吗？',
   intro:'检验相似片段和随后行为的配对是否有用。',
   method:'最近两周查询八周历史中已完整发生的两周片段及其后续四周。',
   controls:'总量 AV、错配后续 TX、等权汇总 UF 和只看活跃日 BF'}
}
const windowMechanism=spec=>windowMechanisms[spec.design]
const windowTitle=spec=>sysPrep(spec.prep,spec)+(windowMechanism(spec)?' · '+windowMechanism(spec).label:'')
const windowCapacity=spec=>systemMonitor.studyWindow(systemCatalog,spec)[1]==='capacity'
const windowOrigin=spec=>windowCapacity(spec)?
 ext(repo+'/blob/43ba2f0d3b5d3877b77273251eb6d7e53102ab6c/rsi/window_capacity.py','容量核对口径 →'):windowMechanism(spec)?
 ext(repo+'/blob/'+spec.release+'/doc/pwm/'+spec.design+'.md',windowMechanism(spec).label+'假设与反例 →'):a('pwm/weekpair','原五窗证据')
const windowQuestion=spec=>windowCapacity(spec)?
 '保留全部用户和十二周历史，单窗训练能否在两小时内完成预登记步数？':
 windowMechanism(spec)?.question||'窗口改变后，VD 相对 AV 的差分收益是否稳定？'
function sysItem(key){
 if(!monitorData?.batches.length)return null
 const list=monitorData.batches
 const i=key?systemCatalog.studies.findIndex(t=>t.key===key):list.length-1
 if(!list[i])return null
 const spec=systemCatalog.studies[i], b=list[i]
 const diag=b.pools.some(s=>s.some(x=>x[0]<=spec.diagnostic_until))
 const regular=b.pools.some(s=>s.some(x=>x[0]>spec.diagnostic_until))
 return {spec,b,diag,regular,run:b.progress,q:systemMonitor.queue(b.progress),capacity:windowCapacity(spec)}
}
function sysTabs(kind,item){
 return `<div class="sys-tabs" aria-label="已登记的不同窗口">${monitorData.batches.map((_,i)=>{
   const s=systemCatalog.studies[i]
   return `<a href="#${kind}/${s.key}"${s===item.spec?' aria-current="page"':''}>${windowTitle(s)}</a>`
 }).join('')}</div>`
}
function sysState(run){
 return badge(run.stop?stoppedWindow(systemMonitor.queue(run)):run.verified?'整批核验完成':overdue(run)?'快照已过 2 小时':'进度快照',
    run.stop?'bad':run.verified?'good':'warn')
}
function sysQueue(item){
 const {run,q}=item
 const completed=q.settled+q.failed
 return `<div class="sys-queue">${sysState(run)}
   <span>${run.stop?'未派发':'排队'} <b>${q.queued}</b></span><span>预留 <b>${q.reserved}</b></span>
   <span>在途 <b>${q.started}</b></span><span>结算 <b>${completed} / ${run.rows.length}</b></span>
   <span>失败 <b>${q.failed}</b></span><span>已结算 <b>${completed?num(q.cost,3):'—'}</b> 卡时</span></div>`
}
// 04 §4。沿用冻结的配对与交互项，不给切换后的窗口借用老样本的步数、参数量或强树。
function windowPairs(run,design,spec){
 if(!run.verified||run.stop||spec.exclusion)return ''
 const origin=windowPlan(spec)
 const trial={info:run,design,contrasts:origin.contrasts}
 const pairs=pairedRows(trial)
 const means=roundMeans(trial).map(({k,desc,auc,ap,cost,peak},i)=>[
   safe(k),safe(desc),num(auc),num(ap),run.rows.find(r=>r.arm===design[i][0]).parameters,
   num(peak,2),num(cost,3)])
 const steps=spec.design==='next_rate'?'每次监督更新 '+run.rows[0].expected_steps+' 步。NX、NI、LX、LI 另有两轮历史学习，卡时包含全部阶段。':
   spec.design==='next_full'?'每次监督更新 '+run.rows[0].expected_steps+' 步。NX、NI 另有两轮历史学习，卡时包含全部阶段。':
   '每次训练 '+run.rows[0].expected_steps+' 步。'
 return `<h2>同批神经网络对照</h2>${sub('固定末轮，三次独立训练取指标均值。'+steps+'显存取三个种子中框架分配量的最大峰值。设备整体 HBM 占用见系统监控。')}
 ${table(['配置','机制','AUC','AP','参数量','峰值 GiB','总卡时'],means)}
 <h2>${origin.contrasts.some(pair=>pair.length===4)?'预登记的比较与交互':'预登记的配对比较'}</h2>${sub('每个种子单独比较，变化方向同时检查三个种子的 AUC 和 AP。所有差值都来自这个窗口组合。')}
 ${table(['对照','指标',...seeds.map(s=>'种子 '+s),'平均差','六项方向'],pairs)}`
}
// 04 §4。总览和明细使用同一组预登记配对，不能用当前已结束的几项提前选优。
function windowAdvice(item){
 const {spec,run}=item,mechanism=windowMechanism(spec)
 if(!run.verified||run.stop||item.capacity||spec.exclusion||!mechanism)return null
 const plan=windowPlan(spec),design=plan.design
 const {candidate}=mechanism
 const checks=[...mechanism.checks,'E','J']
 // 只在主候选与每个对照都明确登记过时给建议。阶段不明、交互和反向差值都不能补位。
 if(!design.some(([arm,label])=>arm===spec.primary&&label===candidate)||
   !checks.every(k=>plan.contrasts.some(p=>p.length===2&&p[0]===candidate&&p[1]===k)))return null
 const rows=pairedRows({info:run,design,contrasts:checks.map(k=>[candidate,k])})
 const missed=checks.filter((_,i)=>rows[i*2][6]!=='全部提高')
 const unmet=missed.filter(k=>mechanism.checks.includes(k))
 // 04 §4。原生研究中的第二组处理与对照可能都不是主候选。不能拿主候选代替其中一方。
 if(mechanism.otherPair){
   const [left,right]=mechanism.otherPair
   if(![left,right].every(k=>design.some(([,label])=>label===k))||
      !plan.contrasts.some(p=>p.length===2&&p[0]===left&&p[1]===right))return null
   const extra=pairedRows({info:run,design,contrasts:[mechanism.otherPair]})
   if(extra[0][6]!=='全部提高')unmet.push(left+' − '+right)
   return {candidate,checks,rows,missed,unmet,[spec.design==='next_rate'?'randomRate':'transfer']:extra}
 }
 return {candidate,checks,rows,missed,unmet}
}
function windowMain(item){
 const {run,spec}=item
 if(spec.exclusion)return tip('只保留执行与成本记录',
   '观看时长包含重复观看，尚未核清每周截止时的可见值。本批另有设备独占异常。保留原问题与结算，不展示成绩、不选模型，不支持也不排除该假设。'+
   a('benchmark/vk_lsvd/train_holdout','查看标签与后续核查 →'))
 if(!run.verified||run.stop)return ''
 if(item.capacity){
   const max=Math.max(...run.rows.map(r=>r.card_hours))
   return `<p><strong>全人群单窗已完成，每次 ${run.rows[0].expected_steps} 步。</strong>
     最慢一项结算 ${num(max,4)} 卡时。此批只核对执行规模，不选模型、不参与选窗。</p>`
 }
 const plan=windowPlan(spec),design=plan.design
 const mechanism=windowMechanism(spec)
 if(mechanism){
   const advice=windowAdvice(item)
   if(!advice)return ''
   const {candidate,checks,rows,missed,unmet}=advice
   const action=unmet.length?'停止加深这个组合。未稳定胜过 '+unmet.join('、')+'。':
     missed.length?'保留工作对照。机制检验通过，未稳定胜过 '+missed.join('、')+'。':'建议换范围复验。全部预登记主对照均稳定提高。'
   const delta=k=>{
     const i=2*checks.indexOf(k)
     return '平均 ΔAUC '+rows[i][5]+'、ΔAP '+rows[i+1][5]
   }
   if(advice.randomRate){
     const [auc,ap]=advice.randomRate
     const summary=unmet.length?'停止按共同学习率瓶颈解释。未稳定提高的比较为 '+unmet.map(k=>k==='NX'?'LX − NX':k).join('、')+'。':action
     return `<p><strong>${summary}</strong> 完整方案 LX − NX 的${delta('NX')}。随机初始化 LR − NR 的平均 ΔAUC ${auc[5]}、ΔAP ${ap[5]}。</p>
       <p>LX 对主力 E 的${delta('E')}，对工作对照 J 的${delta('J')}。LI 与 NI 仅作解释。只比较本批训练内留出。</p>`
   }
   if(advice.transfer){
     const [auc,ap]=advice.transfer
     const summary=unmet.length?'停止加深这个组合。未稳定提高的比较为 '+unmet.map(k=>k==='NI − NR'?k:'NX − '+k).join('、')+'。':action
     return `<p><strong>${summary}</strong> 初始权重 NI − NR 的平均 ΔAUC ${auc[5]}、ΔAP ${ap[5]}。解冻辅助 NX − NI 的${delta('NI')}。</p>
       <p>完整方案 NX 对随机初始化 NR 的${delta('NR')}，对旧版 NJ 的${delta('NJ')}，对主力 E 的${delta('E')}，对工作对照 J 的${delta('J')}。</p>
       <p>只按三个种子的 AUC 和 AP 均提高判定稳定收益。方向混合时保留不确定性。当前仅有训练内留出，未判定跨期或强树差距。</p>`
   }
   return `<p><strong>${action}</strong> 主候选 ${candidate} 对总量 AV 的${delta('AV')}，对主力 E 的${delta('E')}，对工作对照 J 的${delta('J')}。</p>
   <p>每组均要求三个种子的 AUC 和 AP 全部严格提高。结论只覆盖本次训练内留出，未判定跨期和强树差距。${spec.design==='projection'?'缺少同范围强树证据，不能采纳该模型。':''}</p>`
 }
 if(spec.design!=='weekpair')return ''
 const contrasts=[['VD','AV'],['AV','N'],['D1','A1']]
 const rows=pairedRows({info:run,design,contrasts})
 return `<p>有效总量上增加差分，VD 对 AV 平均 ΔAUC ${rows[0][5]}、ΔAP ${rows[1][5]}，六项${rows[0][6]}。总量读出 AV 对组均值 N 六项${rows[2][6]}。单周差分 D1 对两周水平 A1 六项${rows[4][6]}。</p>
 <p>同范围强树与跨期证据尚未齐备，不能判断 +0.200 挑战是否通过。</p>`
}
// 03 §4.2。停止派发与在途任务结清是两个时点。快照不能证明此刻设备有无计算。
function stoppedWindow(q){
 return q.started||q.reserved?'已停发 · 快照有在途记录':'已停发'
}
// 07 §5.4。登记的实验有固定范围。仅有设计说明时只能列为方法，不能宣称在排队。
function windowOutcome(item){
 const {spec,run,q}=item
 if(run.stop)return ['halt',stoppedWindow(q),'已结算 '+(q.settled+q.failed)+' 项，失败 '+q.failed+' 项']
 if(!run.verified){
   const state=overdue(run)?'进度已过期':q.started?'执行中':q.reserved?'已预留':q.queued?'等待领取':'核验中'
   return ['running',state,'已结算 '+(q.settled+q.failed)+' / '+run.rows.length+' 项']
 }
 if(spec.exclusion)return ['check','不参与选优','时点待核，设备独占异常']
 if(item.capacity)return ['check','已核对容量','仅核对时限与成本']
 if(!windowMechanism(spec)){
   const set=systemMonitor.selection(monitorData,systemCatalog,spec.key)
   const row=set?.rows.find(x=>x.key===spec.key)
   if(!row)return ['check','已核验','尚无选窗结论']
   return row.chosen?['keep','保留排布','用于后续训练对照']:['end','不采用排布','两项均改善 '+row.both+' / '+row.n+' 对']
 }
 const advice=windowAdvice(item)
 if(!advice)return ['check','已核验','缺少主对照，暂不判断']
 const {candidate,unmet,missed}=advice
 if(unmet.length&&advice.randomRate)return ['end','停止加深','未稳定提高的比较有 '+unmet.map(k=>k==='NX'?'LX − NX':k).join('、')]
 if(unmet.length&&advice.transfer)return ['end','停止加深','未稳定提高的比较有 '+unmet.map(k=>k==='NI − NR'?k:'NX − '+k).join('、')]
 if(unmet.length)return ['end','停止加深',candidate+' 未稳定胜过 '+unmet.join('、')]
 if(missed.length)return ['check','保留对照',candidate+' 未稳定胜过 '+missed.join('、')]
 return ['keep','建议复验',candidate+' 的配对均提高']
}

function windowTrail(){
 if(!monitorData?.batches.length)return ''
 const items=monitorData.batches.map((_,i)=>sysItem(systemCatalog.studies[i].key)).reverse()
 const latest=items[0],{spec,run}=latest
 const completed=items.filter(x=>x.run.verified&&!x.run.stop).length
 const cards=items.map(item=>{
   const {spec:s,capacity}=item
   const [status,label,why]=windowOutcome(item)
   const title=capacity?'全人群容量':windowMechanism(s)?.label||'训练窗口选择'
   const mark=({end:'×',running:'●',halt:'!',check:'◇',keep:'✓'})[status]
   const page=status==='running'?'timeline':'decisions'
   return `<li class="wt-${status}"><a href="#${safe(publicPath(page+'/window-study/'+s.key))}">
     <span><i aria-hidden="true">${mark}</i>${label}</span>
     <strong>${safe(title)}</strong><small>${safe(sysPrep(s.prep,s))}</small>
     <small>${safe(why)}</small></a></li>`
 })
 const efforts=new Set(items.map(x=>x.spec.design))
 const ideas=Object.entries(windowMechanisms).filter(([name])=>!efforts.has(name))
 const methods=ideas.length?`<div class="wt-ideas"><span>方法已实现 · 暂无公开执行记录</span>${
   ideas.map(([name,m])=>ext(repo+'/blob/main/doc/pwm/'+(name==='next_full'?'next_transfer':name)+'.md',m.label)).join('')}</div>`:''
 const old=cards.slice(6)
 return `<section class="window-trail" aria-label="用户状态演化的窗口实验">
   <div class="linehead"><h2>用户状态演化 · 窗口实验</h2><span>${completed} / ${items.length} 批已核验</span></div>
   <div class="wt-focus"><div>${sysState(run)}${a('pwm/window-study/'+spec.key,windowTitle(spec)+' →')}</div>
   <p>${safe(windowQuestion(spec))}</p>
   <div class="wt-facts"><time datetime="${safe(run.date)}">${routeClock(run)} 北京时间</time>
   <span>契约 ${safe(spec.version)}</span><span>快照在途 ${latest.q.started} 项</span><span>${run.stop?'未派发':'排队'} ${latest.q.queued} 项</span>
   ${a('system-monitor/'+spec.key,'查看设备实测')}</div></div>
   <ol class="wt-grid">${cards.slice(0,6).join('')}</ol>
   ${old.length?'<details><summary>更早的 '+old.length+' 批窗口实验</summary><ol class="wt-grid">'+old.join('')+'</ol></details>':''}
   <p class="wt-note">按登记顺序倒排。× 仅针对该方案及范围。点击查看逐项进度或决策依据。训练内比较不能替代跨期强树判定。</p>
   ${methods}</section>`
}

function windowProgress(){
 const item=sysItem(),{spec,run,q}=item
 return `<div class="route-progress"><div class="route-meta">${sysState(run)}<span>测试查询 ${run.queries} 次</span>
 <time datetime="${safe(run.date)}">${routeClock(run)} 北京时间</time></div>
 ${progressLine(windowTitle(spec)+'已结算',q.settled+q.failed,run.rows.length)}
 ${windowMain(item)||`<p>${windowQuestion(spec)}在途 ${q.started} 项，${run.stop?'未派发':'排队'} ${q.queued} 项。${item.capacity?'只核对单窗执行成本。':'比较只在本批训练内留出进行。'}</p>`}
 <p>${a('pwm/window-study/'+spec.key,'窗口复验 →')}　${a('system-monitor/'+spec.key,'系统监控')}　${windowOrigin(spec)}</p></div>`
}
function windowPage(k){
 const item=sysItem(k)
 if(!item)return intro('用户状态演化模型','窗口复验','当前快照尚未收录这个窗口。'+a('pwm/weekpair','查看原五窗证据'))
 const {spec,run}=item
 const weeks=systemCatalog.preparations[spec.prep][2]
 const design=windowPlan(spec).design
 const scored=run.verified&&!item.capacity&&!spec.exclusion
 const matrix=design.map(([arm,label,desc])=>{
   const rows=run.rows.filter(r=>r.arm===arm)
   return [`<b>${safe(label)}</b> · ${safe(desc)}`,...rows.map(r=>scored?
     num(r.val_auc)+' / '+num(r.val_ap):(item.capacity||spec.exclusion)&&run.verified?num(r.card_hours,4):pilotState[r.state]),
     rows.some(r=>r.card_hours!=null)?num(rows.reduce((s,r)=>s+(r.card_hours??0),0),3):'—']
 })
 const base=spec.exclusion?'本批保留登记、假设与各次训练的实际消耗，效果证据不足。':item.capacity?'本批只核对单窗训练的时限与成本，保留全人群、完整观测期和预登记步数。不发布模型分数。':
   spec.paired_with?'同一窗口，只对照微调学习率。全部配置重新训练，原批次用于提出问题。计入同窗消融，不计为跨期复现。':
   spec.time_check_of?'单独训练较早的完整窗口。与末窗的四周标签不重叠，用户和历史仍可能重叠。仅核对各自批内的差值方向，不能推断时间外泛化或对树增益。':
   spec.same_window_as?'只复用全人群末窗的训练视图。另行登记并完整训练全部对照，容量核对成绩不参与比较。仅比较本批留出结果，不替代多窗选优或跨期强树判定。':
   '窗口变化也会改变监督行和人群。只比较同一批内的配置，沿用原配方顺序。当前快照缺少该范围的配对强树，暂不报告对树收益。'
 const contrasts=scored?windowPairs(run,design,spec):run.verified||spec.exclusion?'':tip('只显示执行进度',
   '完整回传核验前不展示任何单次指标。失败尝试的结算卡时计入成本。')
 return `<section class="sys">${intro('用户状态演化模型 · 训练内留出','窗口复验',base)}
 ${sysTabs('pwm/window-study',item)}
 <div class="linehead"><h2>${windowTitle(spec)}</h2>${a('system-monitor/'+spec.key,'查看系统监控 →')}</div>
 <p>契约 ${safe(spec.version)} · ${code(spec.task)} · 训练截止周 ${weeks.map(w=>'W'+w).join('、')} · ${item.capacity?'仅核对容量':'预登记主候选 '+safe(design.find(row=>row[0]===spec.primary)[1])}</p>
 <p>${windowQuestion(spec)}</p>
 ${item.capacity?'':'<p>'+a(memoryPath(spec.key),'研究记忆 · 检索到的对照与实际采纳 →')+'</p>'}
 ${sysQueue(item)}
 <p class="note">队列更新于 ${stamp(run.date)} 北京时间。在途包括数据准备和等待核账，测试查询 ${run.queries} 次。</p>
 ${windowMain(item)}${windowSelection(k)}${contrasts}
 <div class="linehead"><h2>逐种子记录</h2>${windowOrigin(spec)}</div>
 ${table(['配置',...seeds.map(s=>'种子 '+s+(scored?' · AUC / AP':run.verified?' · 卡时':'')),'结算卡时'],matrix)}
 ${spec.time_check_of?'<p>'+a('pwm/window-study/'+spec.time_check_of,'查看独立末窗的配对证据')+'</p>':''}
 ${spec.paired_with?'<p>'+a('pwm/window-study/'+spec.paired_with,'查看提出学习率问题的原批次')+'</p>':''}
 ${details('登记与核对依据',`<p>代码 ${ext(repo+'/tree/'+spec.release,spec.release.slice(0,10))}</p>
 <p>提案摘要 ${code(spec.proposal)}</p><p>任务图摘要 ${code(run.study)}</p>`)}
 </section>`
}
function sysLatest(s){
 if(!s)return ''
 const time=sysClock(s.start)+(s.start===s.end?'':' 至 '+sysClock(s.end))
 const parts=[
   ['busy','本轮有计算',s.active],['waiting','已占用，负载为零',s.own-s.active],
   ['other','未见本轮占用',s.seen-s.own],['absent','缺少读数',s.unseen]]
 // 块数对应计数。公开源没有物理卡号，不能按图上的位置追踪具体设备。
 const bar=parts.map(([tag,,n])=>('<i class="'+tag+'"></i>').repeat(n)).join('')
 const key=parts.map(([tag,label,n])=>`<span><i class="${tag}"></i>${label} <b>${s.seen||tag==='absent'?n:'—'}</b></span>`).join('')
 const note=s.seen?`本轮占用 ${s.own} / ${s.seen} 张可观测卡。可观测卡 AI Core 均值 ${sysPct(s.load)}。`:'没有可判断的设备读数。'
 const missing=s.unseen?' 缺测不计为空闲。':''
 return `<section class="sys-latest" aria-label="末次设备采样">
 <div class="sys-last-title"><b>末次采样</b><span>${time} · 北京时间</span></div>
 <div class="sys-seats" aria-hidden="true">${bar}</div>
 <div class="sys-key">${key}</div>
 <p>${note} 已对齐 ${s.matched} / ${s.nodes} 个节点。${missing} 色块只表示数量。</p></section>`
}
function systemTeaser(){
 const item=sysItem()
 if(!item)return ''
 const r=systemMonitor.report(item.b,item.spec,0,-1,!item.regular),s=r.latest
 const occupancy=s?.seen?' · 占用 '+s.own+' / '+s.seen+' 张可观测卡'+(s.unseen?' · 部分缺测':''):''
 return `<a class="sys-teaser" href="#system-monitor"><b>系统监控</b>
 <span>${windowTitle(item.spec)} · ${item.q.started} 项在途 / ${item.q.queued} 项${item.run.stop?'未派发':'排队'}</span>
 <span>${r.end?sysClock(r.end)+' 末次'+(item.regular?'常规':'短时')+'采样'+occupancy+' · AI Core 均值 '+sysPct(s.load):'无设备读数'}</span>
 <b>查看详情 ↗</b></a>`
}
function sysPrepTable(){
 const labels={done:'完成',running:'仍在准备',failed:'已失败'}
 const rows=monitorData.preparations.flatMap((x,i)=>{
   if(!x||x[0]===null)return []
   const [from,to,state,cpu]=x
   return [[sysPrep(i),labels[state],sysClock(from),sysClock(to)+(state==='running'?' 采样':''),sysDuration(to-from),sysDuration(cpu)]]
 })
 return `<div class="linehead"><h2>数据处理耗时</h2><span class="id">训练前 · 独立作业</span></div>
 ${sub('从准备作业启动到退出或采样时为止，包含读取、校验、转换与导出。不同作业可以并行。容量核对只取末窗，保留全量训练人群，与窗口选优分开。准备完成不代表已训练。')}
 ${rows.length?table(['数据与窗口','快照状态','开始','截止','已用墙钟','已观测 CPU 核时长'],rows):sub('最近 7 天没有准备作业耗时记录。')}`
}
function sysPhases(b){
 const t=systemMonitor.timing(b)
 if(!t)return tip('最近 7 天无训练分段计时',
   '暂缺完整的五段报告。不能用占卡时长倒推这些阶段。')
 const labels=['输入初始化','数据暂存','归一化','设备初始化','训练循环']
 const stages=t.parts.map((p,i)=>[
   '<span class="sys-stage stage-'+i+'">'+labels[i]+'</span>',
   sysDuration(p.mean/1000),sysDuration(p.p90/1000),sysFraction(p.total,t.total)])
 let left=0
 const bar=t.parts.map((p,i)=>{
   const w=100*p.total/t.total, x=left
   left+=w
   return '<rect class="stage-'+i+'" x="'+x+'" width="'+w+'" height="10"></rect>'
 }).join('')
 return `<div class="linehead"><h2>训练内部分段</h2><span class="id">完整计时 ${t.count} / ${t.settled} 次成功训练</span></div>
 <p class="sys-phase-lead">进入训练循环前，平均每次用时 <strong>${sysDuration(t.before.mean/1000)}</strong>，占五段总耗时的 <strong>${sysFraction(t.before.total,t.total)}</strong>。</p>
 <svg class="sys-stages" viewBox="0 0 100 10" preserveAspectRatio="none" aria-hidden="true">${bar}</svg>
 ${table(['阶段','单次平均','单次 P90','耗时占比'],stages)}
 ${sub('按本批最近 7 天内有完整计时的成功任务统计。P90 取各阶段从短到长第 ⌈0.9 × 次数⌉ 项。训练循环包含取数与验证。循环前耗时不能视为设备空闲时间。')}`
}
function sysPlot(group,kind,report){
 const {i,rows}=group,w=404,h=138,left=44,right=388,base=108,top=12
 const start=report.start,end=report.end
 const x=t=>left+(right-left)*(end>start?(t-start)/(end-start):0.5)
 const items=kind==='core'?
   [['设备利用率',r=>r[2]?r[4]/r[2]:null],['本轮占卡率',r=>r[2]?100*r[3]/r[2]:null]]:
   [['平均占用 CPU 核数',r=>r[9]&&r[10]?r[11]/r[9]:null]]
 const max=kind==='core'?100:Math.max(1,...rows.map(r=>Math.ceil(items[0][1](r)??0)))
 const y=v=>base-(base-top)*v/max
 const grid=[0,max/2,max].map(k=>`<text x="36" y="${y(k)+4}" text-anchor="end">${k}${kind==='core'?'%':''}</text>
 <path d="M${left} ${y(k)} H${right}"/>`).join('')
 const traces=items.map(([label,get],j)=>{
   let prev=null
   const trace=[],points=[],markers=systemMonitor.markers(rows,get)
   rows.forEach((row,index)=>{
     const value=get(row)
     if(value===null){prev=null;return}
     const xx=x(row[0]).toFixed(2),yy=y(value).toFixed(2)
     const gap=prev===null||row[0]-prev>report.step*1.5
     trace.push((gap?'M':'L')+xx+' '+yy)
     // 孤立点只有移动指令，始终画出，断线处不连线。
     if(gap||markers.has(index))points.push(`<circle cx="${xx}" cy="${yy}" r="${rows.length>96?'1.6':'2.7'}"><title>${sysClock(row[0])} ${label} ${num(value,2)}${kind==='core'?'%':' 核'}</title></circle>`)
     prev=row[0]
   })
   return `<g class="sys-line${j}">${trace.length?'<path d="'+trace.join(' ')+'"/>':''}${points.join('')}</g>`
 }).reverse().join('')
 const title='节点 '+String.fromCharCode(65+i)+' · '+(kind==='core'?'NPU':'CPU')
 const plot=`<svg role="img" viewBox="0 0 ${w} ${h}" aria-label="${title} 随时间的变化">${grid}${traces}
 <text x="${left}" y="131">${time(start)}</text>${end>start?`<text x="${right}" y="131" text-anchor="end">${time(end)}</text>`:''}</svg>`
 return `<figure><figcaption>${title}<span>${kind==='core'?
   sysPct(group.seen?group.load/group.seen:null)+' 平均利用率':
   group.cpu!==null&&group.duration?num(group.cpu/group.duration,2)+' 核均值':'无成对读数'}</span></figcaption>
 ${rows.some(r=>items[0][1](r)!==null)?plot:sub('缺少该节点的有效读数。')}</figure>`
}

const sysCard=(title,value,note)=>`<article><h3>${title}</h3><strong>${value}</strong><p>${note}</p></article>`
function sysDiagnosis(r){
 if(!r.seen)return tip('设备观测不足','没有可计算的读数。无法判断空闲或阻塞。')
 if(!r.own)return tip('没有采到本轮占卡','先核对队列、数据准备和设备初始化。无法据此判定任务已暂停。')
 const idle=r.groups.filter(g=>g.seen&&!g.own)
 const note=idle.length?'有 '+idle.length+' 个节点在这段时间没有采到本轮进程占卡。':''
 return tip('排查建议',note+'可观测卡中本轮占卡率为 '+sysFraction(r.own,r.seen)+
   '，有本轮进程的卡平均利用率为 '+sysPct(r.work)+'。'+
   (r.work<25?'优先对照数据暂存、逐批读取和 CPU 耗时。':'结合节点曲线核对供数与计算节奏。')+
   '仅凭采样无法定位具体瓶颈，25% 为观察提示值。')
}
// 只生成当前选择的明细段。切换段落复用核过的观测，无额外请求或设备访问。
const sysChunk=48
function sysReadings(rows,offset=0,slots=null){
 return table(['北京时间','进程数',slots?'占卡 / 可观测 / 范围':'占卡 / 可观测','AI Core','占用卡 AI Core','CPU 核秒','逻辑读 MiB','逻辑写 MiB'],
   rows.slice(Math.max(0,rows.length-offset-sysChunk),rows.length-offset).reverse().map((x,i)=>[
     sysClock(x[0]),x[1],(x[2]?x[3]+' / '+x[2]:'—')+(slots?' / '+slots[rows.length-offset-i-1]:''),sysPct(x[2]?x[4]/x[2]:null),
     sysPct(x[3]?x[5]/x[3]:null),x[10]?num(x[11]/1000,2):'—',x[10]?x[12]:'—',x[10]?x[13]:'—']))
}
function sysGroup(g,item,minutes,short){
 const name='节点 '+String.fromCharCode(65+g.i)
 const options=[]
 if(g.n>sysChunk)for(let i=0;i<g.n;i+=sysChunk){
   const start=g.rows[Math.max(0,g.n-i-sysChunk)][0],end=g.rows[g.n-i-1][0]
   options.push(`<option value="${i}">${sysClock(start)} 至 ${sysClock(end)}</option>`)
 }
 const picker=options.length?`<label class="sys-range">${name}明细时段
   <select data-samples="${g.i}" data-key="${item.spec.key}" data-range="${short?-1:minutes}">${options.join('')}</select></label>`:''
 return details(name+' · '+g.n+' 个采样点',g.n?picker+'<div class="sys-values">'+sysReadings(g.rows,0,g.slots)+'</div>':sub('未覆盖'))
}
function sysChange(menu){
 const item=sysTransfer(menu.dataset.key)??sysItem(menu.dataset.key),i=Number(menu.dataset.samples),range=Number(menu.dataset.range)
 if(!item||!Number.isInteger(i)||!item.b.pools[i]||![-1,0,30].includes(range))return
 const r=systemMonitor.report(item.b,item.spec,Math.max(0,range),i,range<0)
 const rows=r.groups[0].rows, offset=Number(menu.value)
 if(offset<0||offset>=rows.length||offset%sysChunk!==0)return
 menu.closest('details').querySelector('.sys-values').innerHTML=sysReadings(rows,offset,r.groups[0].slots)
}
// 只把本批的采样交给原有统计函数，不拼接并行批次，不从进程数推断队列或费用。
function sysTransfer(key){
 const pools=devicePools.filter(p=>'transfer-'+p.batch===key)
 if(!pools.length)return null
 const spec={key,interval:300,diagnostic_until:0,pools:pools.map(p=>p.slots.at(-1)),sampleSizes:pools.map(p=>p.slots)}
 return {spec,b:{pools:pools.map(p=>p.rows)},regular:true,diag:false}
}
function sysTransferList(){
 const batches=[...new Set(devicePools.map(p=>p.batch))]
 return batches.map(batch=>{
   const key='transfer-'+batch,item=sysTransfer(key)
   const latest=systemMonitor.report(item.b,item.spec).latest
   return {batch,key,latest}
 }).sort((a,b)=>b.latest.end-a.latest.end||b.batch-a.batch)
}
function sysTransferSummary(){
 const items=sysTransferList()
 if(!items.length)return ''
 const rows=items.map(({batch,key,latest:s})=>[
   a('system-monitor/'+key,'第 '+batch+' 批 →'),sysClock(s.end),
   s.seen?s.active+' / '+s.own:'—',s.seen+' / '+s.cap,sysPct(s.work),s.matched+' / '+s.nodes])
 return `<section class="rg-block" aria-label="迁移批次设备读数"><h2>设备采样</h2>
 ${table(['批次','末次采样 · 北京时间','有计算 / 占用','可观测 / 采样范围','占用卡 AI Core','对齐节点'],rows,'bm-table')}
 <p class="note">各批次分别取最近的实际读数。超过半个采样周期的节点不合并，缺测不算空闲。点批次查看曲线和原始计数。</p></section>`
}
function sysTransferTeaser(){
 const item=sysTransferList()[0]
 if(!item)return ''
 const s=item.latest
 return `<a class="sys-teaser" href="#system-monitor"><b>设备采样</b>
 <span>第 ${item.batch} 批 · ${sysClock(s.end)} 北京时间</span>
 <span>${s.seen?'有计算 '+s.active+' / 占用 '+s.own+' 张 · 占用卡 AI Core '+sysPct(s.work):'没有可判断的读数'}</span>
 <b>查看各批次 →</b></a>`
}
function sysTransferPage(key,range){
 const item=sysTransfer(key)
 const back=a('system-monitor','← 执行与设备')
 if(!item)return back+tip('最近 7 天没有本批读数','读数已过期或尚未采到。')
 return '<section class="sys">'+back+intro('运行与效能','第 '+key.slice(9)+' 批 · 设备采样',
   '进程数与 CPU 时间覆盖本批训练，包括强树。设备只看每段实际采样的卡，扩卡后训练进程可能多于采样卡数。')+
   sysObservations(item,range)+'</section>'
}
function sysObservations(item,range){
 const {spec,b,regular,diag}=item
 const short=range==='diagnostic'||(!range&&!regular&&diag)
 const minutes=range==='30'?30:0
 const r=systemMonitor.report(b,spec,minutes,-1,short)
 const filters=`<div class="sys-tabs" aria-label="观测时段">${[
   ...(regular?[['all','常规采样'],['30','末 30 分钟']]:[]),...(diag?[['diagnostic','短时诊断']]:[])
 ].map(([k,t])=>`<a href="#system-monitor/${spec.key}/${k}"${(short?k==='diagnostic':minutes?k==='30':k==='all')?' aria-current="page"':''}>${t}</a>`).join('')}</div>`
 if(!r.end)return filters+tip('最近 7 天无对应设备读数','历史读数到期或没有采到有效时段。缺少读数不能推断设备空闲。')
 const cards=`<div class="sys-kpi">
 ${sysCard('AI Core 平均利用率',sysPct(r.load),r.seen+' 个有效卡次，含空闲卡')}
 ${sysCard('本轮占卡率',sysFraction(r.own,r.seen),'本轮占用卡的 AI Core 均值 '+sysPct(r.work))}
 ${sysCard('训练 CPU 时间',r.cpu===null?'—':num(r.cpu/60,1)+' 核分','用户态与内核态 · 匹配 '+r.linked+' / '+r.possible+' 个进程区间')}
 ${sysCard('设备采样覆盖',r.variable?'范围有变':r.coverage===null?'不完整':sysPct(r.coverage*100),r.variable?'各段卡数不同，缺口内范围未知。可查看逐点明细。':'本轮占用卡的 HBM 使用率 '+(r.memory===null?'—':sysPct(100*r.memory)))}
 </div>`
 const summary=r.groups.map(g=>['节点 '+String.fromCharCode(65+g.i),g.n+' / '+g.expected,
   g.latest?g.latest[1]+' 个':'—',g.latest?.[2]?g.latest[3]+' / '+g.latest[2]:'—',
   sysFraction(g.own,g.seen),sysPct(g.own?g.work/g.own:null),
   g.cpu!==null?sysDuration(g.cpu):'—',g.read===null?'—':num(g.read/1024,2),g.write===null?'—':num(g.write/1024,2)])
 const points=r.groups.map(g=>sysGroup(g,item,minutes,short)).join('')
 return `<div class="linehead"><h2>计算资源</h2>${filters}</div>
 ${sysLatest(r.latest)}
 <p class="sys-stamp">时段汇总 · ${sysClock(r.start)} 至 ${sysClock(r.end)} · 北京时间 ·
 ${short?'已结束的短时诊断，每 15 秒一次，与常规样本分开':'每 '+r.step/60+' 分钟一次，断线不补采'} · 仅代表采样时段</p>
 ${cards}${sysDiagnosis(r)}
 <div class="linehead"><h2>设备与供数节奏</h2>
 <div class="sys-legend"><span>AI Core / CPU</span><span>本轮占卡率</span></div></div>
 <div class="sys-charts">${['core','cpu'].flatMap(k=>r.groups.map(group=>sysPlot(group,k,r))).join('')}</div>
 ${sub('按节点分组。NPU 曲线采用设备计数，CPU 曲线采用相邻读数之间的平均占用核数。缺测留空。')}
 ${table(['采样节点','观测点 / 预计','末次训练进程','末次占卡','平均占卡率','占用卡 AI Core','CPU 核时长','逻辑读 GiB','逻辑写 GiB'],summary)}
 ${sub('逻辑读写含缓存和进程内其他文件操作，不能直接代表物理磁盘或网络吞吐。HBM 含设备运行环境开销。')}
 ${points}`
}
function systemPage(k,range){
 const item=sysItem(k)
 const about='资源读数和耗时明细仅保留最近 7 天。训练结算与研究证据长期保留。页面只读公开快照，刷新不会访问训练机器。'
 // 不带批次时是「执行与设备」页的一节，标题由那一页给出。
 const head=k?intro('运行观察 · 只读快照','系统监控',about):sub(about)
 const missing=tip('未收录这段观测','未采样的历史保留为空。'+(k?'可返回最新批次。':'卡时不能反推出实际利用率。'))
 if(!monitorData||!item)return head+missing+(monitorData?sysPrepTable():'')+(k?a('system-monitor','返回系统监控'):'')
 const {run,spec}=item
 return `<section class="sys">${head}${sysTabs('system-monitor',item)}
 <div class="linehead"><h2>训练队列</h2>${a('pwm/window-study/'+spec.key,'查看逐项进度 →')}</div>
 ${sysQueue(item)}
 ${sub('队列核对于 '+stamp(run.date)+' 北京时间。在途含数据准备、设备初始化和等待结算，设备观测有独立时间范围。')}
 ${sysObservations(item,range)}
 ${sysPrepTable()}${sysPhases(item.b)}
 ${details('指标定义与边界',`<p>每张卡的一次有效读数计一个卡次。实际利用率为驱动报告的 AI Core 百分比之和除以可观测卡次。本轮占卡要求该卡上有本轮训练进程。其他作业占用、设备异常及未读取的卡均不进分母。</p>
 <p>末次采样只计最新时刻往前半个采样周期以内每个节点的最后一条。已占用且 AI Core 非零的卡计为有计算。缺测单列。时段均值包含此前有效的零负载样本。结束批次仍展示历史末次采样。</p>
 <p>设备采样覆盖按共同观测时段的预计卡次计算，无法涵盖采样开始以前或结束以后的时间。CPU 仅计区间两端身份一致的训练进程，不含其间退出或新进入的进程。前置作业单列。核时长可因多核并行而高于墙钟时长。</p>
 <p>仅对同一窗口内的样本汇总。监控与正式计费、模型效果、停发和晋级判定相互独立。</p>
 <p>系统快照按核对时间滚动，浏览器会继续隐藏满 7 天的读数。首个保留点不计跨界 CPU 和读写差量。原始公开快照摘要 ${code(monitorData.digest)}</p>${ext(repo+'/blob/main/doc/research/system.md','采样和核验方法')}`)}
 </section>`
}

function windowSelection(key){
 const item=systemMonitor.selection(monitorData,systemCatalog,key)
 if(!item)return ''
 const {rows,sha}=item, winner=rows.find(r=>r.chosen)
 const cell=(r,n)=>r.kind==='dense'?'参照':n+' / '+r.n
 const summary=winner.kind==='dense'?'没有缩窗方案在所有配对上同时提高 AUC 和 AP。':'多个方案均满足时，优先保留训练窗口较少的方案。'
 const lines=rows.map(r=>[a('pwm/window-study/'+r.key,sysPrep(r.prep)),r.steps.toLocaleString('zh-CN'),
   num(r.hours,3),cell(r,r.auc),cell(r,r.ap),cell(r,r.both),r.chosen?badge('保留','good'):badge('不采用','warn')])
 return `<h2>下一轮用哪个窗口</h2>
 <p><strong>保留 ${sysPrep(winner.prep)}</strong>。${summary}仅用于下一轮训练内研究。</p>
 ${table(['监督排布','每次更新步数','总卡时','AUC 提高','AP 提高','两项均提高','处置'],lines)}
 ${sub('相对连续窗，逐模型、逐种子看同一末窗留出。两项都须严格提高，平手也不算通过。监督行数与更新步数一起改变，不能单独归因于窗口重叠。')}
 ${details('查看选窗依据',`<p>执行侧的完整选窗结果摘要 ${code(sha)}。只有全部方案的模型、种子、配方、末窗留出人群对齐并完成核验后才采用。保留训练内证据，未查询测试集。</p>
 ${ext(repo+'/blob/main/rsi/window_search.py','查看选窗程序')}`)}`
}
function windowDecision(key){
 const item=sysItem(key)
 const {spec,run,q}=item
 if(item.capacity)return `<section class="sys">${intro('容量核对 · '+windowTitle(spec),'决策回放',windowQuestion(spec))}
   <h2>只核对时限与成本</h2><p>保留全部用户和同样的观测长度。单窗实测不能代替多个窗口联合训练，未参与模型选择、复验统计或排名。</p>
   ${sysQueue(item)}${windowMain(item)}<p>${windowOrigin(spec)}　${a('timeline/window-study/'+spec.key,'逐项结算 →')}　${a('system-monitor/'+spec.key,'系统监控 →')}</p></section>`
 const design=windowPlan(spec).design
 const mechanism=windowMechanism(spec)
 // 只链接实际选出的同一份准备记录。缺少已完成的前序批次时不推断窗口依据。
 const chosen=systemCatalog.selections?.find(group=>group.members.every(k=>sysItem(k)?.run.verified)
   && group.members.some(k=>sysItem(k).spec.prep===spec.prep
     && systemCatalog.preparations[spec.prep][1]===group.decision.selected))
 const prior=chosen?a('decisions/window-study/'+chosen.members.at(-1),'选窗依据 →'):''
 const introText=mechanism?mechanism.intro:
   '保持模型和种子配对，改变合法训练窗口。复验差分信号能否在新的监督范围内保留贡献。'
 const hypothesis=mechanism?`<p>${windowQuestion(spec)}主候选 ${mechanism.candidate} ${mechanism.method}</p>
   <p>先看 ${mechanism.candidate} 对${mechanism.controls}。任一配对有一个种子的一项指标未提高，停止加深该组合。机制对照均通过后，再检查能否稳定胜过 E 和 J。交互项只用于解释。</p>
   <p>${windowOrigin(spec)}　${prior}</p>`:
   `<p>在相同有效总量特征上加入单周差分，主候选 VD 能否稳定超过 AV？其他六组用于检查参照水平和机制边界。</p>
   <p>先看 ${a('pwm/weekpair','五窗实验依据')}。跨窗口训练样本和任务可见信息可能变化，不能把五窗成绩或强树对照移到本批。</p>`
 const summary=spec.exclusion?'只核对训练步骤、执行回执和结算。':run.verified?windowPairs(run,design,spec):tip(run.stop?stoppedWindow(q):'等待整批证据',
   '已结算 '+(q.settled+q.failed)+' 项，失败 '+q.failed+' 项。完整指标核对之前不据此取舍。')
 return `<section class="sys">${intro('窗口复验 · '+windowTitle(spec),'决策回放',introText)}
 <h2>当时的问题</h2>
 ${hypothesis}
 <p>本批提案摘要 ${code(spec.proposal)} · 种子 ${seeds.join('、')}</p>
 ${windowMain({spec,run})}
 ${windowSelection(key)}
 ${details('展开执行证据与限制',summary+(spec.exclusion?'':sub('只记录执行端已核验的训练内留出结果。选窗决定不改变正式判定、晋级或设备调度。')))}
 <p>${a('timeline/window-study/'+spec.key,'查看这一批的逐项记录 →')}　${a('system-monitor/'+spec.key,'系统监控 →')}</p></section>`
}
