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

function memoryPage(key){
 const data=memorySource(healthData().flat(),key)
 const {target:r,index,byKey,visible,hits,previous,predecessor,omitted}=data
 const back=a('research-health','← RSI 研究评测')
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
 return '<div class="rh rm">'+heading+overview+before+after+
   '<div class="rh-end">'+back+'　'+ext(repo+'/blob/main/doc/research/memory.md','检索方法与证据边界')+
   '<p>跨范围的线索须重新验证。记忆不会发起训练、扩大权限或改变评测结论。</p></div></div>'
}
