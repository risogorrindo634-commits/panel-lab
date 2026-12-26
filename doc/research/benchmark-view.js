// 07 §5.4。首屏先给出证据所在阶段和对照，再展示可解释的差值。
const bmLabel={out_of_time:'跨期验证',train_holdout:'训练内留出',locked:'独立锁定'}
const bmRef={frozen:'冻结强树',same_input:'同输入强树'}
const bmGoal='+'+num(researchBenchmark.target,3)
const bmPct=x=>Number.isFinite(x)?num(100*x,2)+'%':'未公开'
const bmArm=x=>x?.startsWith('joint_')?x.slice(6):x
// 01 §8、07 §5.4。任务定义来自面板适配器，不从分数、字段名或页面上的选项猜测。
// 只解释已核对过的数据集与任务组合。定义本身不能产生一条评测记录。
const bmEvents=new Map([
 ['yambda_5b',{action:'收听',rule:'一首歌播放到 50% 或以上，计 1 次有效收听。',
   features:'喜欢、不喜欢及撤销操作只作历史特征。',source:'yambda.py#L105-L106'}],
 ['vk_lsvd',{action:'观看',rule:'观看时长达到视频时长的一半，计 1 次有效观看。',
   features:'观看超过 10 秒、点赞、点踩、分享、收藏、点击作者和打开评论只作历史特征。',source:'vk_complete.py#L80-L88'}]
])
const bmTask=(d,task)=>task==='drop_50'&&bmEvents.has(d.key)?
 '未来 4 周有效'+bmEvents.get(d.key).action+'次数比最近 4 周下降超过 50%':task
function bmDefaultTask(d){
 const tasks=new Set(d.groups.map(g=>g.task))
 if(!tasks.size&&bmEvents.has(d.key))return 'drop_50'
 if(tasks.size===1)return [...tasks][0]
}
function bmAuxiliary(){
 return `<div class="bm-aux"><b>Yambda 的历史辅助监督</b>
   <p>这些标签供多任务训练使用，基准成绩只对应上方主任务。</p>
   <dl>
    <dt>短期沉默 · silent_1w</dt><dd>下一周有效收听为 0 次。</dd>
    <dt>活跃天数 · drop_days_50</dt><dd>未来 4 周的有效收听天数比最近 4 周下降超过 50%。</dd>
    <dt>深度下降 · drop_75</dt><dd>未来 4 周有效收听次数比最近 4 周下降超过 75%。</dd>
    <dt>四周比例 · ratio_02 等</dt><dd>未来 4 周次数低于最近 4 周次数的 k/16。k 取 2、6、7、9、10、12、14，编号后两位对应 k。</dd>
    <dt>首周比例 · partial_07_01 至 08</dt><dd>下一周次数低于最近 4 周次数的 k/16。k 取 1 至 8，需单独登记训练视图。</dd>
   </dl></div>`
}
// 04 §2、05 §3。推荐论文、已登记主任务和拟研究的标签不可互借分数。
function bmOrigin(music){
 const paper=music?'https://arxiv.org/html/2505.22238v1#S4':'https://arxiv.org/pdf/2602.04567#page=3'
 const data='https://huggingface.co/datasets/'+(music?'yandex/yambda':'deepvk/VK-LSVD')
 const original=music?
  '作者用有效收听与喜欢评估歌曲排序。数据卡写的是播放超过一半，公开 SANSA 实现与本项目均包含恰好一半。':
  '作者以观看超过 10 秒训练一种推荐基线，另用点赞或打开评论且未点踩研究相似度，并介绍了为新视频寻找 100 位用户的任务。'
 return `<div class="bm-origin">
  <div><b>数据集作者研究什么</b><p>${original}</p>
    <div class="bm-sources">${ext(data,'Hugging Face 数据卡')}${ext(paper,'作者论文')}
    ${music?ext(data+'/blob/main/benchmarks/yambda/constants.py','阈值')+ext(data+'/blob/d1acfaacb42fc90aca0f836be3ed7f0e2a86a12d/benchmarks/models/sansa/main.py','基线代码'):ext(paper.replace('page=3','page=4'),'反馈组合的用途')}</div></div>
  <div><b>项目拟新增的任务 · 尚无成绩</b>
   <p>${music?'未来 4 周是否完全没有有效收听？过去 12 周未标记喜欢，未来 4 周是否会标记喜欢？撤销操作不算新的喜欢。':
   '先验证下一周是否接触新视频。只用首次交互记录，不依赖累计观看时长。过去 12 周未点赞、未来 4 周是否点赞，以及未来 4 周是否完全没有有效观看，均待核实时间边界。'}</p>
   <div class="bm-sources">${ext(repo+'/blob/main/doc/research/benchmark.md#预训练复用方案','预训练与分任务微调方案')}</div>
  </div></div>`
}
function bmCaveat(d,task){
 if(d.key!=='vk_lsvd'||task!=='drop_50')return ''
 return `<aside class="bm-caveat"><strong>时间边界待核实</strong>
  <p>同一用户和视频只有一条记录，时长可累计多次观看。尚不能确认历史周的数值当周就已可见。原任务保留，不据此判断跨期收益。</p>
  ${ext('https://arxiv.org/pdf/2602.04567#page=3','查看作者的数据说明 →')}</aside>`
}
function bmDefinition(d,g){
 const task=g?g.task:bmDefaultTask(d),event=bmEvents.get(d.key)
 if(!task)return ''
 if(!event||task!=='drop_50')return `<p class="bm-unmapped">任务 ${code(task)} · 暂无标签定义</p>`
 const source=repo+'/blob/main/',music=d.key==='yambda_5b'
 return `${bmCaveat(d,task)}<details class="bm-definition">
  <summary><span class="bm-question"><span><b>${g?'评测任务':'数据集主任务'}</b> ${code(task)}</span>
    <strong>${safe(bmTask(d,task))}？</strong>
    <span>${safe(event.rule)}最近 4 周至少 20 次才参与评测。</span>
  </span><span class="bm-more">标签说明</span></summary>
  <div class="bm-explain">
   <div class="bm-time" aria-label="按时间顺序，模型只看过去 12 周">
    <span>前 8 周<small>历史输入</small></span>
    <span>最近 4 周<small>计数 H</small></span>
    <span>未来 4 周<small>计数 F</small></span>
   </div>
   <p>模型只看过去 12 周。最近 4 周含观测截止周，未来 4 周只用于生成标签。仅当 <b>2F &lt; H</b> 时为正例，恰好减半为负例。</p>
   <p>例如，最近 4 周有 20 次，未来 4 周有 <b>9 次为正例，10 次为负例</b>。历史不足 20 次或未来 4 周未观察完整，不计入正负例。</p>
   <p>${safe(event.features)}${music?'':'当前 VK-LSVD 面板只生成主任务标签。'}</p>
   ${bmOrigin(music)}
   ${music?bmAuxiliary():''}
   <div class="bm-sources">${ext(source+'doc/research/benchmark.md#预测什么','项目任务定义')}
    ${ext(source+'contracts/04_research_contract.md#2-纯单网与任务','研究原则')}
    ${ext(source+'adapters/'+event.source,'有效'+event.action)}
    ${ext(source+'adapters/panels.py#L40-L61','标签生成')}
    ${music?ext(source+'adapters/ordinal.py','四周阈值')+ext(source+'recipes/README.md#L31-L43','首周扩展'):''}
   </div>
  </div>
 </details>`
}
const bmLink=(key,title,active)=>`<a href="#${safe(key)}"${active?' aria-current="page"':''}>${safe(title)}</a>`
const bmPath=(d,phase)=>'benchmark/'+d.key+'/'+phase
const bmCite=report=>report.route?a(report.route,'查看原始比较 →'):
 ext(repo+'/blob/main/doc/research/benchmark.json','公开汇总')
// 04 §2、07 §5.4。作者原表按原精度摘录，只用于阅读，不进入 bmData、差值和晋级。
function bmSources(key){
 const music=key==='yambda_5b'
 if(!music&&key!=='vk_lsvd')return ''
 const cols=music?['模型','NDCG@10','Recall@10']:['模型','ROC AUC','NDCG@20']
 const tables=music?[
  ['有效收听 · Listen+',5,[['SASRec','0.0647','0.0289'],['iALS','0.0388','0.0132']]],
  ['喜欢 · Like',6,[['SASRec','0.0136','0.0217'],['iALS','0.0052','0.0076']]]
 ]:[['视频推荐 · 时间切分',4,[['Conversion','0.60341','0.00000'],['iALS','0.58126','0.02623']]]]
 const paper='https://arxiv.org/pdf/'+(music?'2505.22238':'2602.04567')
 const split=music?'5B 全量。训练 300 天，间隔 30 分钟，评测随后 1 天，为用户排歌曲。':
  '作者指定的 ur0.01_ir0.01 子集。只列全局时间切分，预测对象是用户与视频的配对。'
 const limit=music?
   '先核对有效收听边界、空历史用户、重复推荐和候选歌曲，再用同一指标复现。':
   '先核对样本版本、训练与评测周、正负例、候选视频和 AUC 聚合方式。表中 0.00000 按原文精度显示。'
 return `<details class="bm-references"><summary>论文基线 · ${music?'歌曲排序':'视频推荐'} <span>外部参照</span></summary>
  <p>${split} 以下分数均来自论文，尚未在本项目复现，不参与用户级 AUC 挑战。</p>
  <div class="bm-papers">${tables.map(([title,page,rows],i)=>`<table>
    <caption>${title} · ${ext(paper+'#page='+page,'表 '+(music?6+i:4))}</caption>
    <thead><tr>${cols.map(c=>`<th scope="col">${c}</th>`).join('')}</tr></thead>
    <tbody>${rows.map(([model,m,n])=>`<tr><th scope="row">${model}</th><td>${m}</td><td>${n}</td></tr>`).join('')}</tbody></table>`).join('')}
  </div>
  <p>${limit}</p>
  ${music?`<p>${ext('https://habr.com/en/articles/1039450/','第三方流失研究')} 使用 50M 子集和末 30 天无活动标签。特征截止等条件尚未对齐，不能作为本项目的强树基线。</p>`:''}
 </details>`
}
function bmOutcomes(d){
 // 即使新定义已经有同名结果，也不从这里生成报告或替代实测任务。
 const rows=benchmarkIdeas.filter(r=>r.dataset===d.key)
 if(!rows.length)return ''
 const chosen=rows.filter(r=>r.role==='首选').map(r=>safe(r.title)).join('、')
 return `<div class="bm-portfolio">
  <details class="bm-ideas"><summary>候选任务 · ${rows.length} 项 <span>研究计划</span></summary>
   <p>${chosen?'优先验证'+chosen+'。':''}观察截至锚点的完整 12 周。满足历史条件后，在未来窗口满足目标条件记为正例，完整观察且不满足目标记为负例。入组不符、时间未核实或观察不完整均不判负。</p>
   <ul>${rows.map(r=>`<li><div class="bm-role"><b>${safe(r.title)}</b><span>${safe(r.role)}</span></div>
    <small>${code(r.task)} · v${r.version}</small>
    <p><b>入组</b> ${safe(r.population)}</p><p><b>未来 ${r.weeks} 周</b> ${safe(r.positive)}</p>
    <p class="bm-why">${safe(r.caution)}</p></li>`).join('')}</ul>
   <p>这些问题还没有实测成绩。共用预训练前，逐项核对人群、输入和信息截止。 ${ext(repo+'/blob/main/doc/research/benchmark.md#任务选择','研究依据与对照')}</p>
  </details>
  ${bmSources(d.key)}
 </div>`
}

function bmData(){
 const preparations=systemCatalog.preparations.map(([dataset,mode,weeks],i)=>({
   dataset,weeks,mode,state:monitorData?.preparations[i]?.[2]??null
 }))
 const windows=systemCatalog.studies.flatMap(spec=>{
   const item=sysItem(spec.key),design=windowPlan(spec).design
   if(!item||item.capacity||!design)return []
   const means=!spec.exclusion&&item.run.verified&&!item.run.stop&&spec.audit?roundMeans({info:item.run,design}).map((v,i)=>({
     arm:design[i][0],tag:bmArm(design[i][0]).length===1?bmArm(design[i][0]):v.k.split(' · ')[0],
     auc:v.auc,ap:v.ap
   })):[]
   return [researchBenchmark.windowStudy(spec,systemMonitor.studyWindow(systemCatalog,spec),item.run,means,windowMechanism(spec)?.label)]
 })
 return researchBenchmark.assemble(benchmarkCatalog,statusInfo,
   researchBenchmark.history(healthData(),researchHealth.scopeKey),windows,preparations)
}
function bmMetric(title,value,hint,tone=''){
 return `<div class="bm-metric ${tone}"><span>${safe(title)}</span><strong${value==null?' class="bm-absent"':''}>${safe(value??'未公开')}</strong>
   <small>${safe(hint)}</small></div>`
}
function bmSummary(metrics,delta){
 const head=metrics?.top5
 return `<div class="bm-metrics">${metrics?
    bmMetric('AUC',num(metrics.auc),delta?'对冻结强树 '+signed(delta.mean_d_auc):'主候选 · 种子均值')+
    bmMetric('AP',num(metrics.ap),delta?'对冻结强树 '+signed(delta.mean_d_ap):'精确率–召回率摘要'):
    bmMetric('ΔAUC',signed(delta.mean_d_auc),'神经网络 − 冻结强树','bm-main')+
    bmMetric('ΔAP',signed(delta.mean_d_ap),'神经网络 − 冻结强树')}
    ${bmMetric('Lift@5%',head?num(head.lift,3)+'×':null,head?'人群正例率 '+bmPct(metrics.positive_rate):'需前 5% 精确率和正例率')}
    </div>${head?`<p class="bm-foot">得分前 5% 的精确率 ${bmPct(head.precision)}，召回率 ${bmPct(head.recall)}。</p>`:''}`
}
function bmPinned(d,phase,group,period){
 const base=bmPath(d,phase)+'/'+group.id+'/'
 const r=period.contrasts,stamp=group.date.slice(0,10)
 const info=researchBenchmark.tie(period)?'两个对照使用相同树配置，不重复计为独立证据。':'两种强树分别列示。'
 const rows=researchBenchmark.roles.map(key=>{
   const x=r[key],gap=researchBenchmark.gap(x)
   const distance=gap===0?'恰好到线':gap>0?'还差 '+num(gap):'已超 '+num(-gap)
   return ['<b>'+bmRef[key]+'</b><small>'+safe(x.reference)+'</small>',signed(x.mean_d_auc),
     signed(x.mean_d_ap),distance,safe(x.direction)+' · '+safe(x.verdict)]
 })
 return `<div class="bm-panel">
  <div class="bm-sub"><h2>神经网络模型 ${safe(bmArm(group.candidate))} 对强 GBDT</h2>
   <div class="bm-tabs" role="group" aria-label="评测锚点">${group.periods.map(p=>
     bmLink(base+p.anchor,'第 '+p.anchor+' 期',period===p)).join('')}</div>
  </div>
  <p class="bm-note">契约 ${safe(group.contract)}　·　${group.seed_count} 对种子　·　${safe(stamp)}</p>
  ${bmSummary(period.metrics,r.frozen)}
  ${bmTarget(group,period,base)}
 </div>
 <div class="bm-sub"><h2>第 ${period.anchor} 期的两个对照</h2>${bmCite(group)}</div>
 ${table(['对照','ΔAUC','ΔAP','距 '+bmGoal+' 线','评测器结论'],rows,'bm-table')}
 <p class="bm-note">${safe(info)}${period.metrics?'':'历史报告仅公开逐期均差，绝对 AUC、AP 和置信区间未公开。'}</p>
 ${group.evidence?details('核对报告范围',sub('比较范围摘要 '+code(group.scope)+'<br>公开证据摘要 '+code(group.evidence))):''}`
}
// 每期都显示原始差值和目标刻度，指针按真实距离定位。点估计不替代严格判定。
function bmTarget(group,period,base){
 const roles=researchBenchmark.roles
 const values=group.periods.flatMap(p=>roles.map(k=>p.contrasts[k].mean_d_auc))
 const floor=Math.min(0,...values),ceil=Math.max(researchBenchmark.target,...values)
 const x=value=>5+(value-floor)/(ceil-floor)*990
 const lines=group.periods.flatMap(p=>(researchBenchmark.tie(p)?roles.slice(0,1):roles).map(k=>{
   const val=p.contrasts[k].mean_d_auc
   const name='第 '+p.anchor+' 期'+(researchBenchmark.tie(p)?' · 双树':' · '+bmRef[k])
   return `<a class="bm-gauge" href="#${safe(base+p.anchor)}"${period===p?' aria-current="true"':''}>
     <span>${safe(name)}</span>
     <svg viewBox="0 0 1000 24" preserveAspectRatio="none" aria-hidden="true">
       <path class="bm-track" d="M5 12H995"/>
       <path class="bm-fill" d="M${x(0)} 12H${x(val)}"/>
       <path class="bm-tick" d="M${x(0)} 3V21M${x(researchBenchmark.target)} 1V23"/>
       <path class="bm-pin" d="M${x(val)} 12h0.01"/>
     </svg><b>${signed(val)}</b></a>`
 }))
 return `<div class="bm-axis"><strong>逐期 ΔAUC</strong><span>挑战线 ${bmGoal}</span></div>
   ${lines.join('')}
   <p class="bm-note">挑战要求跨期与独立锁定逐期通过，两项 ΔAUC 均须严格高于 ${bmGoal}。距离按点估计计算。</p>`
}

function bmSpark(points,key,label){
 const chunks=researchBenchmark.segments(points,key)
 const values=chunks.flat().map(d=>d.val)
 if(!values.length)return ''
 const lo=Math.min(...values),hi=Math.max(...values)
 const x=i=>10+i/Math.max(1,points.length-1)*440
 const y=v=>hi===lo?49:87-(v-lo)/(hi-lo)*76
 const marks=chunks.map(part=>{
   const path=part.map(({i,val})=>x(i)+','+y(val)).join(' ')
   return `<polyline points="${path}"/>`+part.map(({i,val})=>
     `<circle cx="${x(i)}" cy="${y(val)}" r="4"><title>第 ${points[i].number} 轮 · ${num(val)}</title></circle>`).join('')
 }).join('')
 const desc=points.map(p=>'第 '+p.number+' 轮 '+num(p.metrics?.[key])).join('，')
 return `<div class="bm-spark"><div><b>${label}</b><span>${num(lo)} – ${num(hi)}</span></div>
   <svg viewBox="0 0 460 98" role="img" aria-label="${safe(label+'，'+desc)}">
    <path d="M10 11H450 M10 49H450 M10 87H450"/>${marks}
   </svg><div><span>第 ${points[0].number} 轮</span><span>第 ${points.at(-1).number} 轮</span></div></div>`
}
function bmTraining(g){
 const pts=g.points,latest=pts.at(-1),p=pts.filter(t=>t.metrics).at(-1)
 const meta=`契约 ${safe(g.contract)}　·　${g.seed_count} 个种子　·　第 ${g.holdout} 周留出`
 const scope=sub('训练锚点为第 '+g.weeks.join('、')+' 周。每轮只取预登记主候选和固定末轮，平均种子指标。'+
   '换窗会改变监督人群与步数，训练内留出不用于判定挑战。')
 const name=t=>[t.number?'第 '+t.number+' 轮':null,t.tag,t.name].filter(Boolean).join(' · ')
 if(!p)return `<div class="bm-panel"><h2>${safe(name(latest))}</h2><p class="bm-note">${meta}</p>
   <p class="bm-wait">${safe(latest.reason)}，暂不展示局部成绩。</p>
   ${a(latest.route,'查看实验进度 →')}${scope}</div>`
 const r=p.metrics,first=pts.find(t=>t.metrics)
 const compare=(field)=>signed(r[field]-first.metrics[field])
 const delta=t=>t.fixed?signed(t.fixed.auc)+' / '+signed(t.fixed.ap):'—'
 const tree=t=>Number.isFinite(t.tree)?signed(t.tree):'未配对'
 const detail=p.arms?table(['神经网络模型','AUC','AP','配置编号'],p.arms.map(x=>[
     safe(x.tag)+(x.arm===p.candidate?' '+badge('预登记主候选','good'):''),num(x.auc),num(x.ap),code(x.arm)
   ]),'bm-table'):
   table(['轮次与主候选','AUC','AP','对 E 的 ΔAUC / ΔAP','对树 ΔAUC','证据'],pts.map(t=>[
     a(t.decision,'第 '+t.number+' 轮 · '+t.tag)+'<small>'+safe(t.name)+'</small>',
     num(t.metrics?.auc),num(t.metrics?.ap),delta(t),tree(t),a(t.route,t.metrics?'记录 ↗':t.reason)
   ]),'bm-table')
 const watch=pts.length>1&&p!==first
 return `<div class="bm-panel">
  <div class="bm-sub"><h2>${safe(name(p))}</h2>${a(p.decision,'查看决策依据 →')}</div>
  <p class="bm-note">${meta}　·　每次监督更新 ${p.steps.toLocaleString('zh-CN')} 步</p>
  ${bmSummary(r)}
  <div class="bm-baseline"><span>对固定的神经网络模型 E 的 ΔAUC / ΔAP　<b>${delta(p)}</b></span>
    <span>对同范围 GBDT 的 ΔAUC　<b>${tree(p)}</b></span></div>
  ${p===latest?'':sub('本组最近一轮'+safe(latest.reason)+'，摘要保留上一轮核验结果。')}
 </div>
 ${watch?`<div class="bm-sub"><h2>同范围主候选的变化</h2></div>
   <p class="bm-note">第 ${first.number} 轮至第 ${p.number} 轮，AUC 变化 ${compare('auc')}，AP 变化 ${compare('ap')}。两图各用自己的纵轴范围。</p>
   <div class="bm-trends">${bmSpark(pts,'auc','AUC')}${bmSpark(pts,'ap','AP')}</div>`:''}
 <div class="bm-sub"><h2>${p.arms?'同批神经网络模型明细':'逐轮基准记录'}</h2>${p.arms?a(p.route,'逐种子证据 →'):a('research-health/'+g.id.slice(7)+'/all','研究评测 →')}</div>
 ${detail}${scope}
 <p class="bm-note">E 为固定的神经网络模型。强树差值仅在同范围配对核验后展示。缺少头部汇总和强树 AP 的轮次不补算。</p>`
}
function bmNone(d,phase){
 const available=Object.keys(bmLabel).filter(k=>d.groups.some(r=>r.phase===k))
 const message=phase==='locked'?'独立锁定结论只取已公开的独立评测。':
   phase==='out_of_time'?'训练内表现不能替代跨期双树报告。':'窗口准备和训练中途的快照都不计作成绩。'
 const prep={done:'准备完成',running:'准备中',failed:'准备失败'}
 const tracks=d.preparations.map(t=>[
   safe(({dense:'连续',recent:'最近',disjoint_targets:'错开目标周',capacity:'单窗容量核对',single:'独立末窗',prior:'独立前窗'})[t.mode]??t.mode),
   t.weeks.length+' 窗',safe(prep[t.state]??'暂无记录')])
 return `<div class="bm-panel bm-wait"><h2>尚无${bmLabel[phase]}成绩</h2>
   <p>${message}</p>${available.map(k=>a(bmPath(d,k),'查看'+bmLabel[k]+' →')).join('　')}</div>
   ${tracks.length&&!d.groups.length?`<div class="bm-sub"><h2>数据准备</h2>${a('system-monitor','系统监控 →')}</div>
   ${table(['排布','训练范围','快照状态'],tracks,'bm-table')}
   ${sub('准备进度与评测分开记录。单窗容量核对不参与模型选优。')}`:''}`
}

function benchmarkPage(parts){
 const all=bmData(),pickOne=researchBenchmark.select(all,parts)
 if(!pickOne)return tip('未找到这份基准记录',a('benchmark','返回基准评测 →'))
 const {d,phase,options,chosen:g,period}=pickOne
 const base=bmPath(d,phase)
 const dataset=pick('bm-dataset','数据集',all.map(x=>[bmPath(x,phase),x.name]),base)
 const groups=options.length>1?pick('bm-scope',phase==='train_holdout'?'比较范围':'评测报告',
   options.map(z=>[base+'/'+z.id,[z.name||z.candidate,'契约 '+z.contract,
     z.task!=='drop_50'?z.task:null,!z.points?z.date:null,z.points&&!z.points.some(t=>t.metrics)?z.points.at(-1).reason:null].filter(Boolean).join(' · ')]),
   base+'/'+g.id):''
 // 早期训练内基准归入档案，跨期与锁定留在模型评测。两页不互相混排。
 const early=phase==='train_holdout'
 const nav=researchBenchmark.phases.filter(k=>(k==='train_holdout')===early).map(k=>bmLink(bmPath(d,k),bmLabel[k],phase===k)).join('')
 const guide=`<div class="bm-key">
  <div><b>AUC</b><p>衡量正负样本的排序能力。Δ 为同一评测期内神经网络模型减对照，正数代表点估计更高。</p></div>
  <div><b>AP 与 PR</b><p>用平均精确率 AP 概括精确率–召回率表现。完整 PR 曲线需要逐阈值数据，无法从 AP 还原。</p></div>
  <div><b>Lift@5%</b><p>按预测分数排序，取前 5% 用户的精确率除以同一人群的正例率。不同人群的倍数不直接排名。</p></div></div>
  ${sub('判定沿用评测器原文。缺失不记作零，合成样例不参与。'+a('method','查看口径与证据 →'))}`
 return `<section class="bm">${intro(early?'早期档案 / 训练内基准':'模型评测',early?'早期训练内基准':'跨期与锁定',
   early?'窗口实验时期的逐轮读数，用训练内留出，不是正式判定。':'评测器给出的正式判定。结论不随时间失效，但只对判定当时的候选成立。',dataset)}
   <div class="bm-bar"><div class="bm-tabs" role="group" aria-label="评测阶段">${nav}</div>${groups}</div>
   ${bmDefinition(d,g)}
   ${bmOutcomes(d)}
   ${!g?bmNone(d,phase):period?bmPinned(d,phase,g,period):bmTraining(g)}
   ${bmCoverage(all,phase)}${details('如何阅读 AUC、AP 和 Lift@5%',guide)}
 </section>`
}

// 每个数据集与任务取该阶段最新的完整公开结果。按登记顺序展示，不跨域排名。
function bmCoverage(all,phase){
 const list=all.flatMap(d=>{
   const tasks=new Set(d.groups.filter(g=>g.phase===phase).map(g=>g.task))
   const name=(task,group)=>a(bmPath(d,phase)+(group?'/'+group.id:''),d.name)+
     (task?'<small>'+safe(bmTask(d,task))+'</small>':'')
   if(!tasks.size)return [[name(bmDefaultTask(d)),'暂无报告','—','—','—','—','—']]
   return [...tasks].map(task=>{
     const group=d.groups.find(g=>g.task===task&&g.phase===phase&&(!g.points||g.points.some(p=>p.metrics)))
     if(!group){
       const pending=d.groups.find(g=>g.task===task&&g.phase===phase)
       return [name(task,pending),safe(pending?.points?.at(-1)?.reason||'待整批核验'),'—','—','—','—','—']
     }
     const period=group.periods?.at(-1),point=group.points?.filter(p=>p.metrics).at(-1)
     const metric=period?.metrics??point?.metrics,delta=period?.contrasts.frozen.mean_d_auc??point?.tree
     const code=period?'第 '+period.anchor+' 期 · '+bmArm(group.candidate):group.name+' · '+point.tag
     return [name(task,group),
       safe(code),safe(group.contract),num(metric?.auc),num(metric?.ap),
       metric?.top5?num(metric.top5.lift,3)+'×<small>正例率 '+bmPct(metric.positive_rate)+'</small>':'—',
       Number.isFinite(delta)?signed(delta):'—']
   })
 })
 return `<div class="bm-sub"><h2>各数据集 · ${bmLabel[phase]}</h2></div>
 ${table(['数据集与任务','最近核验','契约','AUC','AP','Lift@5%',phase==='train_holdout'?'对树 ΔAUC':'对冻结树 ΔAUC'],list,'bm-table')}
 ${sub('每个任务列出本阶段最近的完整记录，跨期报告取末期。不同数据集、人群或协议分开解读。横线表示证据缺失。')}`
}
