// 04 §4、07 §5.4。链接只来自冻结的研究设计。成绩、原命题和行动由当前核验过的页面提供。
const memoryPath=k=>'research-health/memory/'+k
const memoryStatus={transfer:'换范围须复验',related:'相关线索',counterexample:'同配置有反证',recheck:'同配置复核'}

function memorySource(rows,key){
 const available=rows.filter(r=>r.ready&&r.audited&&r.decision&&r.note?.reviewed)
 const byKey=new Map(available.map(r=>[r.key,r]))
 const index=memoryLinks.filter(row=>byKey.has(row.key))
 const item=key?index.find(row=>row.key===key):index.at(-1)
 if(!item)return {index,byKey}
 const target=byKey.get(item.key)
 const earlier=r=>r&&r.number<target.number
 const hits=item.hits.flatMap(h=>{
   const r=byKey.get(h.key)
   return earlier(r)?[{...h,r}]:[]
 })
 const previous=(target.note.previous??[]).map(k=>byKey.get(k)).filter(earlier)
 const predecessor=available.find(r=>r.number===target.number-1)
 return {index,byKey,target,hits,previous,predecessor,visible:available.filter(earlier).length,omitted:item.matches-item.hits.length}
}

function memoryEvidence(r,pairs){
 const names=healthLabels(r)
 const items=pairs.flatMap(([a,b])=>{
   const diff=researchHealth.differences(r,a,b)
   if(!diff)return []
   const direction=diff.positive?'两项均胜':diff.negative?'两项均负':'未同向全胜或全负'
   return [[safe(names[a]+' − '+names[b]),deltaText(diff.auc),deltaText(diff.ap),direction]]
 })
 return items.length?table(['对比','ΔAUC','ΔAP','三个种子'],items,'rh-grid'):'<p>暂缺完整对照。</p>'
}

function memoryCause(hit){
 const tags=healthLabels(hit.r)
 if(hit.roles.length)return '本轮主配置曾以 '+hit.roles.map(k=>tags[k]).join('、')+' 出现'
 if(hit.components.length)return '复用配方 '+hit.components.map(k=>tags[k]).join('、')
 if(hit.mechanisms.length)return '改变相同模型参数'
 return '同一方向 · '+familyName(hit.r.direction)
}

function memoryArticle(hit){
 const r=hit.r
 const code=hit.mechanisms.length?'<p>共同改变的参数　'+safe(hit.mechanisms.join(' / '))+'</p>':''
 return '<article class="rm-source"><div class="rm-pair"><b>'+healthLink(r,'pwm',healthTitle(r))+
   '</b><span>'+memoryStatus[hit.status]+'</span></div><p class="rm-match">'+safe(memoryCause(hit))+
   ' · 契约 '+safe(r.scope.contract)+'</p><p>'+safe(r.question)+'</p>'+
   '<div class="rm-verdict"><b>'+healthStatus[r.conclusion.status]+'</b> '+safe(r.decision)+'</div>'+
   details('看这轮的配对证据',memoryEvidence(r,hit.pairs)+code+
     '<p>只展示与当前提案最相关的配对，原命题取决于 '+safe(healthTest(r))+'。</p>'+
     healthLink(r,'decisions','取舍依据')+'　'+healthLink(r,'timeline','执行记录')+'　'+
     a(memoryPath(r.key),'向前追溯 →'))+'</article>'
}

// 04§4。区分命中、显式选用和完成复验。仅使用预先选定的对照，核验前不呈现新分数。
function memoryUse(spec,runs,checked,labels){
 const use=spec.memory.use
 if(use===null)return tip('未登记采纳情况','检索命中和配置相同都不能证明当时采用了建议。本轮不参与采纳统计。')
 if(!use.length)return sub('已明确登记未采用检索配对。检索结果可以启发新问题，但不算原样复验。')
 const line=use.map(([key,left,right])=>{
   const base=checked.get(key)
   const link=a(memoryPath(key),healthTitle(base))
   const name=safe(labels[left]+' − '+labels[right])
   if(!runs.verified||runs.stop)return [link,name,runs.stop?'技术中止':'已登记 · 等待整批核验','—','—']
   const paired=seeds.map(s=>[left,right].map(arm=>runs.rows.find(r=>r.arm===arm&&r.seed===s)))
   const avg=k=>paired.reduce((v,[l,r])=>v+l[k]-r[k],0)/paired.length
   return [link,name,'已按登记完成复验',signed(avg('val_auc')),signed(avg('val_ap'))]
 })
 return table(['来源','复验配对','核对状态','本批 ΔAUC','本批 ΔAP'],line)+
   sub('仅列提案阶段明确采用的配对。执行完成只表示按计划做了对照，不能据此认定假设成立。')
}

// 04 §4。只回看同一数据集、末期、任务与发布版本的更早排布。
// 各批在本批内相减，不能把另一批的配对当成本批用过的历史依据。
function previousLayout(spec,definitions,get){
 const i=definitions.studies.indexOf(spec)
 if(i<1||!spec.memory?.use?.length)return null
 const [dataset,,weeks]=definitions.preparations[spec.prep]
 for(let j=i-1;j>=0;j--){
   const old=definitions.studies[j]
   const [data,,ends]=definitions.preparations[old.prep]
   if(data!==dataset||ends.at(-1)!==weeks.at(-1)||
      !['version','release','design','primary','task'].every(k=>old[k]===spec[k]))continue
   const entry=get(old.key)
   // 证据缺口不能跳过，以免展示更早且无关的方向。
   if(old.exclusion||!entry?.run.verified||entry.run.stop||entry.run.study!==old.study||!old.audit)return null
   return entry
 }
 return null
}

function memoryDirections(rows,left,right){
 const values=seeds.map(s=>[left,right].map(arm=>rows.find(r=>r.seed===s&&r.arm===arm)))
 const directions=k=>values.map(([l,r])=>l[k]>r[k]?'+':l[k]<r[k]?'−':'0').join(' ')
 return directions('val_auc')+' / '+directions('val_ap')
}

function priorEvidence(spec,run,labels){
 const prior=previousLayout(spec,systemCatalog,sysItem)
 if(!prior)return ''
 const link=a('pwm/window-study/'+prior.spec.key,sysPrep(prior.spec.prep))
 const rows=spec.memory.use.map(([,left,right])=>[
   safe(labels[left]+' − '+labels[right]),memoryDirections(prior.run.rows,left,right),
   run.stop?'技术中止':run.verified?memoryDirections(run.rows,left,right):'待核验'])
 return '<h3>上一排布的对照方向</h3><p>回看 '+link+'。每组先看 AUC，再看 AP，依次列出种子 '+
   seeds.join('、')+'。正号表示左侧较高，负号表示较低，0 表示持平。</p>'+
   table(['本次选用','上一排布','本次排布'],rows)+
   sub('仅在各批内部配对。训练行与步数随窗口改变，方向相同也不能证明跨期复现。')
}

function windowRecall(item){
 const {run,spec}=item
 const note=spec.memory,links=windowMemory[systemCatalog.studies.indexOf(spec)]
 const title=windowTitle(spec)
 const header=intro('研究方法 · 训练内留出','研究记忆',
   '按真实提案找回五窗实验中的可复用对照。更换数据、窗口或输入时，原结论都要重新检验。',
   a('research-health/history','← 早期科研健康度'))
 const trail=sysTabs('research-health/memory',item)
 if(item.capacity)return header+trail+tip('仅核对容量','本次只测执行压力，不按模型配对复验研究结论。')+
   a('decisions/window-study/'+spec.key,'回看容量核对 →')
 const records=healthData().flat().filter(r=>r.ready&&r.audited&&r.decision&&r.note?.reviewed)
 const byKey=new Map(records.map(r=>[r.key,r]))
 const known=byKey.get(spec.design)
 const back=known?a(memoryPath(spec.design),'查看原五窗提案 →'):windowOrigin(spec)
 if(!note||!links||records.length<note.visible||(!known&&!windowMechanism(spec))||
    !links.hits.every(x=>byKey.has(x.key)&&byKey.get(x.key).number<=note.visible)){
   return header+trail+tip('可核验证据不足','未能对齐提案、配对和旧依据。')+back
 }
 const labels=known?healthLabels(known):Object.fromEntries(windowPlan(spec).design.map(([k,t])=>[k,t]))
 const hits=links.hits.map(h=>memoryArticle({...h,r:byKey.get(h.key)})).join('')
 const n=note.use===null?'未登记是否采用':note.use.length?'明确采用 '+note.use.length+' 组对照':'明确未采用'
 const status=spec.exclusion?'不参与选优':run.stop?'已中止':run.verified?'整批已核验':'整批尚未核验'
 return '<div class="rh rm">'+header+trail+
   '<section class="paper rh-section rm-lead">'+healthPanelTitle('01',title,back)+
   '<p class="rm-question">检索时有 '+note.visible+' 轮五窗记录，找到 '+links.matches+' 轮相关证据，'+n+'。</p>'+
   '<p>检索按提案的配置和对照匹配，下面的结论来自各自原始轮次，不计为这个窗口的新发现。</p>'+
   '<div class="rm-sources">'+hits+'</div></section>'+
   '<section class="paper rh-section rm-lead">'+healthPanelTitle('02','这次实际采用了什么',a('pwm/window-study/'+spec.key,'查看执行矩阵 →'))+
   (spec.exclusion?windowMain(item):memoryUse(spec,run,byKey,labels)+priorEvidence(spec,run,labels))+'<p class="rh-foot">'+status+' · '+
   a('decisions/window-study/'+spec.key,'核对研究取舍')+'　'+a('system-monitor/'+spec.key,'系统监控')+'</p>'+
   details('核对检索和提案','<p>检索摘要 '+code(note.retrieval)+'</p><p>提案摘要 '+code(spec.proposal)+'</p>'+
   ext(repo+'/blob/main/doc/research/memory.md','登记与核对方法'))+'</section></div>'
}

function memoryPage(key){
 const item=sysItem(key)
 if(item&&(!key||key===item.spec.key))return windowRecall(item)
 const data=memorySource(healthData().flat(),key)
 const {target:r,index,byKey,visible,hits,previous,predecessor,omitted}=data
 const back=a('research-health/history','← 早期科研健康度')
 if(!r)return intro('研究方法 / 历史回放','研究记忆',
   (key?'当前快照不含该轮完整可核对的记录。':'暂无可核对的研究记忆。')+' '+back+
   (index.length?'　'+a(memoryPath(index.at(-1).key),'查看最新完整轮次'):''))
 const explained=hits.filter(h=>previous.some(v=>v.key===h.key))
 const cited=previous.map(v=>a(memoryPath(v.key),healthID(v))).join('、')
 const selectors=index.map(v=>{
   const t=byKey.get(v.key),source=hits.find(h=>h.r.key===v.key)
   const attr=t===r?' aria-current="page"':source?' class="rm-hit"':''
   return '<a href="#'+memoryPath(v.key)+'" title="'+safe(healthTitle(t))+'"'+attr+'>'+healthID(t)+'</a>'
 }).join('')
 const meta='训练内留出 · '+r.scope.dataset+' · 契约 '+r.scope.contract
 const later=omitted?'另有 '+omitted+' 条匹配未展开。':''
 const explain=previous.length?'原记录引用 '+cited+'，其中 '+explained.length+' 轮也被独立检索到。':'原记录没有可核验的前序引用。'
 const subtitle='只用该轮开始前的资料重放。匹配依据为配置、对照、机制和方向，排序不使用成绩或原记录引用。'
 const heading=intro('研究方法 / '+meta,'研究记忆',subtitle,back)
 const overview='<div class="rm-jump"><div role="navigation" aria-label="切换研究轮次">'+selectors+'</div>'+
   '<small>实色为回放轮次，浅色为检索命中。点击任一轮向前回看。</small></div>'
 const handoff=predecessor?'<div class="rm-previous"><b>上一轮交接</b>　'+
   a(memoryPath(predecessor.key),healthTitle(predecessor))+' · 按时间单列<p>'+safe(predecessor.decision)+'</p></div>':''
 const before='<section class="paper rh-section rm-lead">'+healthPanelTitle('01','提案时能看到什么',healthLink(r,'pwm','原实验 →'))+
   '<h3>'+safe(healthTitle(r))+'</h3><p class="rm-question">'+safe(r.question)+'</p>'+
   '<p class="rh-foot">原命题　'+safe(healthTest(r))+'。可查 '+visible+' 轮，展示 '+hits.length+' 条相关证据。'+later+'</p>'+
   handoff+(hits.length?'<div class="rm-sources">'+hits.map(memoryArticle).join('')+'</div>':
     '<p class="rh-live">'+(visible?'未检索到匹配证据。不能据此断言方向全新。':'这是第一条可核验记录，暂无历史证据。')+'</p>')+
   '<p class="rh-foot">'+explain+' 历史回放无法证明当时的提案实际采用了检索结果。</p></section>'
 const after='<section class="paper rh-section rm-lead">'+healthPanelTitle('02','后来观察到了什么',healthLink(r,'decisions','回看决策 →'))+
   '<h3>'+healthStatus[r.conclusion.status]+' · '+(healthAction[r.note.action]??'行动待核实')+'</h3>'+
   '<p>'+safe(r.decision)+'</p>'+memoryEvidence(r,r.note.test)+
   '<p class="rh-foot">只比较本轮已核验的末轮留出结果。表中为配对种子均值，结论要求逐种子检查两项指标。'+
   '停止或转向条件　'+safe(healthStop(r))+'。</p></section>'
 const newest=sysItem()
 const windows=newest?'<p>'+a(memoryPath(newest.spec.key),'查看新窗口的提案与复验 →')+'</p>':''
 return '<div class="rh rm">'+heading+windows+overview+before+after+
   '<div class="rh-end">'+back+'　'+ext(repo+'/blob/main/doc/research/memory.md','检索方法与证据边界')+
   '<p>跨范围的线索须重新验证。记忆不会发起训练、扩大权限或改变评测结论。</p></div></div>'
}
