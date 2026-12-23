// 04 §4、07 §5.4。工程状态只读工作计划，派发计数只读已核验的窗口快照。
const workLabels={
 next_supervised:['NEXT 监督对照','从零训练六层 Transformer，与 E、J 和总量读出比较。'],
 next_pretrain:['NEXT 预训练与微调','主候选用同一批训练用户先学习历史分布，再微调并推理。留出用户不参与拟合。'],
 next_schedule:['微调配方的影响','先比较两套随机初始化方案，再检查继承预训练权重和保留辅助目标各自带来的变化。'],
 native_rounds:['真实回传与多轮接续','从安装包发现算法并核对冻结任务图。只有整批回传通过核验，才按约定条件决定下一轮。'],
 downstream:['一个预训练模型接多项任务','合成链路已验。真实数据还需核对各个任务的观察截止、用户范围和上游权重来源。'],
 vk_capacity:['VK-LSVD 全量单窗','先测同形状计算的耗时和峰值，再决定怎样在单次时限内完成这一范围的验证。'],
 input_preparation:['缩短训练前准备','减少每个对照重复整理特征的时间，保持用户、读序、信息截止和账本一致。'],
 tree_reference:['同范围强树对照','核对相同人群、输入、种子和留出，避免把对神经网络模型的差值算作对树的收益。']
}
const workNeeds={
 prior_transfer:'逐窗核对预训练、微调、留出推理和全部配对。任一项异常退出就只核账，不用残缺结果决定方向。',
 signed_feedback:'已核验首窗重放，未重复派发。三窗查询因故障中止，依赖它的回访分支没有启动。真实数据的条件接续仍待验证。',
 paired_rate:'同一窗口重训 9 组配置。完整方案和随机初始化组都须在 3 个种子上同时提高 AUC 和 AP。查看上方快照了解实际进度。',
 linked_tasks:'主任务已跑训练内留出推理。独立推理及多个微调任务复用同一份预训练权重目前只在合成数据上验过。',
 time_limit:'容量测量不计入模型收益。训练、推理和准备开销分开核算。',
 panel_mapping:'接入匿名列、有效期掩码与训练分位数，验证保存重载和缺期。',
 device_probe:'核对单卡耗时、峰值和复现，再交付执行端。',
 release:'等待同版发布与设备验收。',
 service_verification:'核对双机执行端能否按同一人群、时间边界和签名记录两个阶段。',
 stage_feedback:'双机已安装，核对预训练、微调与留出推理的首批实际回传。',
 two_stage_usage:'通用入口已验证两阶段训练和推理。双机执行前仍需核验配方、签名与整段用量。',
 equivalence:'上次增加准备线程未稳定提速。先定位重复处理，再做等价核对。',
 matched_evaluation:'等待同一范围的独立评测回传，保持训练与测试隔离。'
}
const workState={implementing:'开发中',blocked:'受阻',investigating:'排查中',checking:'核验中'}
const workTrigger={
 paired:'独立问题。前批完成核账后核对输入、配方与设备，不把故障算作算法反例。',
 after_query:'仅当组查询整批核验后决定停止加深或只保留作对照时接续。技术中止不触发。',
 parallel_question:'独立问题。沿用末窗全人群，不按另一数据集的成绩决定是否执行。',
 transfer:'首选方案。前批结算、设备核验后，按 6 套配方、3 个配对种子验证。',
 adapter:'同窗结构对照。接入与单卡验证完成后可接续。',
 backup:'若优先项尚未就绪，按顺序核实本项，避免等待。'
}
function workView(plan,data,studies,now){
 const batches=data?.batches??[],pending=[],completed=[]
 for(const row of plan.experiments){
  const batch=row.index===null?null:batches[row.index]
  if(!batch)pending.push(row)
  else if(batch.progress.verified)completed.push(studies[row.index].key)
 }
 if(!batches.length)return {pending,completed,stage:'missing'}
 const index=batches.length-1,run=batches[index].progress,spec=studies[index]
 const q=systemMonitor.queue(run)
 const gap=now-Date.parse(run.date)/1000
 const stale=gap>spec.interval*2||gap< -60
 const stage=run.stop&&(q.started||q.reserved)?'settling':
  run.stop||q.failed?'failed':run.verified?'verified':stale?'stale':
  q.started?'active':q.queued+q.reserved?'waiting':'feedback'
 return {pending,completed,stage,stale,q}
}
function primaryProgress(spec,run){
 const rows=run.rows.filter(r=>r.arm===spec.primary)
 if(!rows.length)return ''
 const arm=windowPlan(spec).design.find(([name])=>name===spec.primary)
 if(!arm)return ''
 const counts=systemMonitor.queue({rows})
 const labels={settled:'完成',started:'已启动',reserved:'已预留',queued:run.stop?'未派发':'排队',failed:'失败'}
 const status=Object.keys(labels).filter(k=>counts[k]).map(k=>labels[k]+' '+counts[k]+' 项')
 return '<p class="work-key work-primary">'+a('pwm/window-study/'+spec.key,'主候选 '+arm[1]+' · 逐种子记录')+'<span>'+status.join(' · ')+'</span></p>'
}
// 03 §4.2。按服务发出的启动决定列出具体种子。派发顺序和整卡采样都不能证明某项已在训练。
function startedArms(spec,run){
 const started=run.rows.filter(r=>r.state==='started')
 if(!started.length)return ''
 const series=[]
 for(const [name,code,why] of windowPlan(spec).design){
  const seeds=started.filter(r=>r.arm===name).map(r=>r.seed)
  if(seeds.length)series.push(`<span><strong>${safe(code)}</strong> ${safe(why)} · 种子 ${safe(seeds.join('、'))}</span>`)
 }
 return series.length?`<div class="work-starts work-key"><small>已启动未结算</small><div>${series.join('')}</div></div>`:''
}
function priorSettlement(spec){
 if(!spec.after_failure)return ''
 const index=systemCatalog.studies.indexOf(spec)-1,prior=systemCatalog.studies[index]
 const batch=monitorData?.batches[index]
 if(!batch||!batch.progress.stop)return ''
 const q=systemMonitor.queue(batch.progress)
 return '<p>'+a('timeline/window-study/'+prior.key,'上批技术中止已核账')+' · 完成 '+q.settled+
  ' 项，失败 '+q.failed+' 项，未派发 '+q.queued+' 项。保留 '+num(q.cost,2)+' 卡时开销，不计入模型结论。</p>'
}
// 04 §4。沿用决策回放的成对比较。只完成部分任务时不能提前选优。
function workResult(item){
 const {run,q,spec}=item
 if(!run.verified||run.stop||spec.exclusion||q.started||q.reserved||q.queued||q.failed||
    !q.settled||q.settled!==run.rows.length)return ''
 return windowMain(item)
}
function processNow(state){
 const item=sysItem()
 if(!item)return '<article class="work-current"><h2>尚无窗口执行快照</h2><p>下方只列工作计划。无法确认实际派发、设备占用或完成情况。</p></article>'
 const {run,spec,b,q}=item, key=spec.key
 const {stage}=state
 const status={settling:'停止新派发 · 仍有在途记录',failed:'有异常 · 先核账',verified:'回传已核验',stale:'快照待更新',active:'有任务已启动',waiting:'等待执行',feedback:'待核验回传'}
 const note={
  settling:'本批已停止派发新任务。快照中还有 '+q.started+' 项已启动、'+q.reserved+' 项预留待结算。等待原执行端核账，不用部分结果选模型。',
  failed:'核对失败或停止原因，保留原账，不能据此重试。',
  verified:'这批执行已结束。后续研究以新批次的执行快照为准。',
  stale:'已超过两个采样间隔或时间异常。下列数字仅代表快照当时，需先核实现场。',
  active:'启动后还要暂存特征、拟合统计量。设备采样只能说明采样时刻的占用和计算情况。',
  waiting:'先核对设备、输入与预留情况。队列有任务不代表卡上已有计算。',
  feedback:'暂未看到执行中的任务。核对回传和结算后，再接续下一批。'
 }
 const stamp0=stamp(run.date)
 const recent=systemMonitor.report(b,spec).latest
 const ended=stage==='verified'||(stage==='failed'&&run.stop&&!q.started&&!q.reserved)
 const time=systemMonitor.timing(b)
 const box=(title,value,detail)=>`<div><span>${title}</span><strong>${value}</strong><small>${detail.split(' · ').map(x=>'<span>'+safe(x)+'</span>').join(' ')}</small></div>`
 const cells=recent?.seen?Array.from({length:recent.cap},(_,i)=>
  `<i class="${i<recent.active?'on':i<recent.own?'held':i<recent.seen?'rest':'missing'}"></i>`).join(''):''
 return `<article class="work-current">
  <div class="work-note">${badge(status[stage],stage==='failed'?'bad':stage==='verified'?'good':'warn')}
  <span>执行快照 · 北京时间 ${stamp0}</span></div>
  <h2>${safe(windowTitle(spec))}</h2><p>${safe(windowQuestion(spec))}</p>
  ${item.capacity?'':primaryProgress(spec,run)}
  ${item.capacity?'':startedArms(spec,run)}
  ${spec.exclusion?windowMain(item):''}
  <div class="work-stats">
   ${box('已启动未结算',q.started,`预留 ${q.reserved} · ${run.stop?'未派发':'排队'} ${q.queued}`)}
   ${box('已结算',`${q.settled+q.failed} / ${run.rows.length}`,`含失败 ${q.failed} · ${num(q.cost,2)} 卡时`)}
   ${box(ended?'末次采样有计算的卡':'采到计算的卡',recent?.seen?`${recent.active} / ${recent.seen}`:'—',recent?.seen?`${sysClock(recent.end)} · 占用 ${recent.own} 张`:'无有效读数')}
   ${box('训练前准备占比',time?sysFraction(time.before.total,time.total):'—',time?`覆盖 ${time.count} 项 · 平均 ${sysDuration(time.before.mean/1000)}`:'缺少完整计时')}
  </div>
  ${cells?`<div class="work-meter" aria-hidden="true">${cells}</div>
  <div class="work-key work-legend"><span>采到本批计算 ${recent.active}</span><span>占用未采到计算 ${recent.own-recent.active}</span><span>未被本批占用 ${recent.seen-recent.own}</span><span>缺测 ${recent.unseen}</span></div>
  <small>${ended?'仅为本批历史采样，不能说明当前设备占用。':'其他任务可能占卡。未被本批占用或缺测都不能说明设备空闲。'}</small>`:''}
  <div class="work-action">${workResult(item)||note[stage]}</div>
  ${priorSettlement(spec)}
  <div class="links">${a('timeline/window-study/'+key,'本批实验')}${a('system-monitor/'+key,'设备与分段耗时')}${a('decisions/window-study/'+key,'回传与取舍')}</div>
 </article>`
}
function workRows(state){
 return state.pending.map((row,i)=>{
  const {weeks,design}=row
  const next=design==='next_supervised'
  const info=windowMechanisms[design]
  const prior=row.scope==='yprior',first=row.scope==='yfirst'&&design==='next_full'
  const name=first?'next_full · 记录起点':prior?'next_full · 较早窗口复验':next?workLabels.next_supervised[0]:info.label
  const question=first?'从数据记录的第一周开始学习，预训练初始化是否仍不及随机初始化？':
    prior?'换到更早的训练窗口，预训练初始化和微调辅助损失的影响方向是否仍然相反？':next?workLabels.next_supervised[1]:info.question
  const condition=design==='next_rate'?info.controls:first?'独立比较初始化和辅助目标。只看本窗 6 组、3 个种子的完整配对，不能补算中断的前窗。':
    prior?'先核对前批结算。6 套配方、3 个配对种子。两窗的标签期不重叠，历史可能重叠。':workTrigger[row.condition]
  const consecutive=weeks.at(-1)-weeks[0]+1===weeks.length
  const scope=sysDataset(row.dataset)+' · W'+(consecutive&&weeks.length>1?weeks[0]+'–'+weeks.at(-1):weeks.join('、'))
  const doc=design==='next_full'?'next_transfer':design
  const link=first?ext(repo+'/blob/main/doc/algorithms/windows.md#记录起点的独立检查','范围与反例'):
    next?a('pwm/next-full','方法与合成验证'):ext(repo+'/blob/main/doc/pwm/'+doc+'.md','方法与反例')
  return `<li><span class="work-no">${String(i+1).padStart(2,'0')}</span>
   <div><div class="work-note"><h3>${safe(name)}</h3><span>${safe(scope)}</span>
    ${badge(row.index!==null?'已登记 · 待快照':({adapter:'依赖接入',transfer:'拟执行',backup:'备选',after_query:'条件分支'})[row.condition]||'拟执行')}</div>
    <p>${safe(question)}</p><small>${condition}</small></div>${link}</li>`
 }).join('')
}
function processPage(){
 const state=workView(workPlan,monitorData,systemCatalog.studies,Date.now()/1000)
 const engineering=workPlan.engineering.map(({work,state,needs,since})=>{
  const [title,why]=workLabels[work]
  return `<article><div class="work-note">${badge(workState[state],state==='blocked'?'warn':'')}<h3>${title}</h3></div>
   <p>${why}</p><small>${workNeeds[needs]}</small>
   ${work==='native_rounds'?ext(repo+'/blob/main/doc/pwm/yambda-29.md','查看首窗结算与重放'):''}
   ${work==='next_schedule'?ext(repo+'/blob/main/doc/pwm/next-recipe.md','查看配对差值与反例')+ext(repo+'/blob/main/doc/pwm/next_rate.md','查看学习率实验设计'):''}
   ${work==='downstream'?ext(repo+'/blob/main/doc/algorithms/checkpoints.md','查看上游权重与推理验证'):''}
    <small class="work-age">登记于 ${stamp(since)}${Date.now()-Date.parse(since)>=86400000?' · 已满一天，需复盘':''}</small></article>`
 }).join('')
 const history=(monitorData?.batches??[]).flatMap((b,i)=>b.progress.verified?[systemCatalog.studies[i]]:[])
  .slice(-3).reverse().map(s=>a('decisions/window-study/'+s.key,windowTitle(s)))
 return `<section class="work" data-stage="${state.stage}">
  ${intro('研究历程   /   任务计划','当前课题与后续计划','任务进度来自执行快照，后续顺序来自研究计划。拟执行和工程工作不计入排队。')}
  ${processNow(state)}
  <div class="linehead"><h2>RSI 研究任务 · 待接续 ${state.pending.length} 项</h2><span>计划更新 · ${stamp(workPlan.reviewed)}</span></div>
  ${state.pending.length?`<ol class="work-list">${workRows(state)}</ol>`:'<p>当前没有待接续的实验。下方工作和依赖不计入训练队列。</p>'}
  <div class="linehead"><h2>功能任务 · 进行中 ${workPlan.engineering.length} 项</h2></div><div class="work-grid">${engineering}</div>
  ${history.length?`<div class="linehead"><h2>最近已核验的批次</h2></div><div class="links">${history.join('')}</div>`:''}
  <div class="links">${ext(repo+'/blob/main/doc/research/work-plan.json','研究计划 JSON')}${a('system-monitor','系统监控')}${a('routes/map','研究路径')}</div>
  ${sub('设备色块表示采样数量，不能推算连续空闲时长。准备占比只覆盖本批已成功结算且计时完整的任务，按五段总时长计算。')}
  </section>`
}
