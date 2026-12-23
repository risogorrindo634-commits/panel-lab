'use strict'
// 07§5：只显示公开摘录。配对方向来自逐种子报告，判定只使用已回传的结论。
const $ = id => document.getElementById(id)
const localCopy = !!$('embedded')
const pinnedStudy = document.currentScript.dataset.study
const shellId = document.currentScript.dataset.release
const pages = {home:'研究总览','algorithm-map':'算法地图','research-health':'RSI 研究评测',benchmark:'基准评测','system-monitor':'系统监控',routes:'研究路线',timeline:'实验时间线',decisions:'决策回放'}
const seeds = [17,29,43]
const repo = 'https://github.com/risogorrindo634-commits/panel-lab'
const safe = v => String(v).replace(/[&<>"']/g,k=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[k]))
const num = (v,n=6) => Number.isFinite(v) ? v.toFixed(n) : '—'
const idB = id => 'B'+String(id).padStart(2,'0')
const time = (t,n=8) => new Date((t+28800)*1000).toISOString().slice(11,11+n)
const stamp = s => new Date(Date.parse(s)+28800000).toISOString().slice(0,19).replace('T',' ')
const publicPath=key=>/^(timeline|decisions|lineage)(\/|$)/.test(key)?'process/'+key:key
const a = (route,txt,cl='') => `<a class="${cl}" href="#${safe(publicPath(route))}">${safe(txt)}</a>`
const ext = (url,txt) => `<a href="${safe(url)}" target="_blank" rel="noopener noreferrer">${safe(txt)} ↗</a>`
const badge = (txt,cl='') => `<span class="badge ${cl}">${safe(txt)}</span>`
const arrow = '<span class="go" aria-hidden="true">↗</span>'
const code = s => `<code>${safe(s)}</code>`
const sub = s => `<p class="note">${s}</p>`
const chips = elems => `<div class="chips">${elems.join('')}</div>`
const details = (title,body,open=false) => `<details${open?' open':''}><summary>${safe(title)}</summary>${body}</details>`
const table = (labels,rows,cl='') => {
 const compact=cl==='tree-pairs'||cl==='primary-list'||cl==='all-arms'||cl==='mechanism-pairs'||cl==='reference-table'||cl==='bm-table'
 const heading=i=>compact?` data-heading="${safe(labels[i])}"`:''
 const heads=labels.map(t=>`<th scope="col">${safe(t)}</th>`).join('')
 const body=rows.map(cells=>`<tr>${cells.map((t,i)=>`<td${heading(i)}>${t}</td>`).join('')}</tr>`).join('')
 return `<div class="scroll ${cl}"><table><thead><tr>${heads}</tr></thead><tbody>${body}</tbody></table></div>`
}
const intro = (k,t,txt='',side='') => `<div class="top"><div><div class="eyebrow">${safe(k)}</div><h1>${safe(t)}</h1>${txt?`<p>${txt}</p>`:''}</div>${side}</div>`
const tip = (title,msg) => `<div class="call"><b>${safe(title)}</b><p>${msg}</p></div>`
const pick = (id,label,items,key) => `<label class="select"><span>${safe(label)}</span><select id="${id}">${items.map(([k,v])=>`<option value="${safe(k)}"${String(k)===String(key)?' selected':''}>${safe(v)}</option>`).join('')}</select></label>`
const arm = k => a('model/'+k,k,'chip')
const batch = n => a('timeline/'+n,idB(n),'chip')
const question = (e,txt,cl='') => a('question/'+e.q+'/'+e.id,txt||e.a+' → '+e.b,cl)
const role = r => (r.backend==='cpu'?'强树':'神经网络')+(r.role==='predict'?'推理':r.backend==='cpu'?'选参':'训练')
const score = (r,metric) => r.exit?badge('退出 '+r.exit,'bad'):a('run/'+r.arm.toLowerCase()+'-'+r.seed,num(r[metric]),'score')
let study, statusInfo, pilotInfo, bridgeInfo, groupingInfo, revision, Q, A, B, R, E, selected='H07', windowKey='L', measure='auc', emphasis=-1
let lookup='', failedOnly=false, currentPath='', downloading=false
const scrollPositions = new Map()
const done = type => statusInfo.steps.filter(r=>!r.exit_code&&r.backend+'_'+r.role===type).length
function phase(){
 const f=statusInfo
 if(f.stop)return '执行停止，待核对'
 if(f.verified)return '开发反馈已核验'
 if(f.finish)return '回传待核验'
 if(f.queries||f.done===48)return '逐期评测 '+f.comparisons+' / 6'
 if(f.done>=30)return '独立推理 '+(done('npu_predict')+done('cpu_predict'))+' / 18'
 if(f.done>=24)return f.pending||f.done>24?'神经网络训练 '+done('npu_train')+' / 6':'选参结束，等待交接'
 return '强树选参 '+done('cpu_train')+' / 24'
}
function loadStudy(d){
 study=d;B=d.batches;A=d.models;R=d.runs
 Q=Object.fromEntries(d.groups.map(q=>[q.id,q]))
 E={}
 d.groups.forEach(q=>q.edges.forEach(e=>{e.q=q.id;E[e.id]=e}))
 for(const b of Object.values(B)){
   b.runs=b.arms.flatMap(k=>A[k].trials.map(name=>R[name])).sort((x,y)=>x.at-y.at)
   b.from=Math.min(...b.runs.map(r=>r.at))
   b.to=Math.max(...b.runs.map(r=>r.at+r.wall))
 }
}
// 首页是装饰性线稿，描绘听觉波形。真实数据图另外标出刻度、来源和种子。
function sound(){
 const lines=[]
 for(let i=0;i<53;i++){
   const u=i/52, points=[]
   for(let j=0;j<=195;j++){
     const x=j/195
     const peak=(c,w)=>Math.exp(-(((x-c)/w)**2))
     const y=133+(u-.5)*93*Math.sin(Math.PI*x)**1.35
       -41*peak(.206+.092*u,.087)+29*peak(.347+.066*u,.11)
       -(84-10*u)*peak(.572+.131*u,.11+.038*u)
       +43*peak(.73+.11*u,.085)-12*peak(.9+.025*u,.05)
       -12*Math.sin(6*x+u*5)*Math.sin(Math.PI*x)
     points.push((x*540).toFixed(1)+','+y.toFixed(1))
   }
   lines.push(`<polyline points="${points.join(' ')}" stroke="url(#copper)" stroke-width="${i%7===0?1.3:.8}" opacity="${(.65+.32*Math.cos(5*u)).toFixed(2)}"/>`)
 }
 return `<svg class="art" viewBox="0 0 540 240" aria-hidden="true" fill="none">
   <defs><linearGradient id="copper"><stop offset="0" stop-color="#d68b63" stop-opacity=".13"/><stop offset=".18" stop-color="#d37d51"/><stop offset=".66" stop-color="#b94c29"/><stop offset=".9" stop-color="#c76f45"/><stop offset="1" stop-color="#d68b63" stop-opacity=".1"/></linearGradient></defs>
   <g stroke="#cdbdaa" stroke-width=".8" stroke-dasharray="2 5"><path d="M88 38v157M300 9v209M443 26v194M30 133h481"/></g>${lines.join('')}
   <path stroke="#b7512d" stroke-width="1.35" d="M84 38h8m-4-4v8M439 26h8m-4-4v8M296 218h8m-4-4v8"/></svg>`
}
function facts(rows){
 return `<div class="stats">${rows.map(([n,title,url])=>`<a href="#${publicPath(url)}"><strong>${n}</strong><span>${safe(title)}</span></a>`).join('')}</div>`
}
// 07 §5.4。首页的数字全部取自本次核对过的快照。缺哪部分证据就写缺，不沿用旧数字。
let homeRound=null
// 实测结果默认收起，读者点开后在本次访问内保持展开。
let homeOpen=false
// 04 §4。阶段与长期目标和 rsi/goals.py 一致，tests/test_research_pages.py 核对。
const HOME_STAGE=0.004, HOME_FINAL=0.200
const milli=v=>(v<0?'−':'+')+Math.abs(v*1000).toFixed(2)
const fourth=v=>(v<0?'−':'+')+Math.abs(v).toFixed(4)
const mean3=xs=>xs.reduce((a,b)=>a+b,0)/xs.length
// 主图的纵轴范围固定，超出的点画在边缘并在图下说明。
const HOME_TOP=.0030,HOME_BOTTOM=-.0055
const homeY=v=>num(300*(HOME_TOP-Math.max(HOME_BOTTOM,Math.min(HOME_TOP,v)))/(HOME_TOP-HOME_BOTTOM),2)
const roundE=r=>r.arms?.find(x=>x.arm==='joint_E')
// 04 §4。各轮 E 的逐种子差值都一致时才算同一条基线。不一致或缺失时各轮只与本轮的 E 配对比较。
function homeBaseline(rounds){
 const es=rounds.filter(r=>r.arms).map(roundE)
 if(!es.length||es.some(e=>!e))return null
 return es.every(e=>e.delta.every((v,i)=>Math.abs(v-es[0].delta[i])<=1e-9))?es[0]:null
}
// 04 §4。每轮固定用登记时的主候选，不按结果挑。
function homeRounds(){
 return primaryRounds().map(([key,title,tag,primary,run],i)=>{
   if(!run)return null
   const design=i===0?bridgeDesign:i===1?groupingDesign:followups[i-2].design
   const arms=design.map(([arm,text])=>{
     const delta=treeDifferences(run,arm)
     return delta&&{arm,tag:arm===primary?tag:({joint_E:'E',joint_J:'J'})[arm]||text.split(' · ')[0],delta,gain:mean3(delta)}
   })
   return {key,number:i+2,name:title.split(' · ')[1],tag,primary,arms:arms.every(Boolean)?arms:null}
 }).filter(Boolean)
}
function homeRoundPanel(r){
 if(!r.arms)return '<h3>第 '+r.number+' 轮 · '+safe(r.name)+'</h3><p class="tree-wait">本轮尚未配齐强树留出证据，不显示差值。</p>'+a('pwm/'+r.key,'本轮记录 →')
 const main=r.arms.find(x=>x.arm===r.primary)
 const rows=[...r.arms].sort((x,y)=>y.gain-x.gain).map(x=>[
   '<b class="'+(x.arm===r.primary?'hm-main':x.arm==='joint_E'?'hm-e':'')+'">'+safe(x.tag)+'</b>',
   ...x.delta.map(milli),'<b>'+milli(x.gain)+'</b>'])
 return '<h3>第 '+r.number+' 轮 · '+safe(r.name)+'</h3><p>主候选 '+safe(main.tag)+' 在 3 个种子中有 '+
   main.delta.filter(v=>v>0).length+' 个高于强树。</p>'+
   table(['配置',...seeds.map(s=>'种子 '+s),'平均'],rows,'hm-table')+
   sub('单位 10⁻³ AUC，按平均值排序。')+a('pwm/'+r.key,'假设、AP 与完整记录 →')
}
function homeChart(rounds){
 let clipped=false
 const shared=homeBaseline(rounds), own=!shared&&rounds.some(r=>roundE(r))
 const width=100/rounds.length
 const line=(y,cls)=>'<path class="'+cls+'" d="M0 '+y+'H100"/>'
 const columns=rounds.map((r,i)=>{
   const x=(i+.5)*width
   let marks=''
   if(r.arms){
     marks=r.arms.filter(m=>m.arm!==r.primary&&!m.arm.startsWith('joint_'))
       .map(m=>'<path class="hm-rest" d="M'+num(x-width*.22,2)+' '+homeY(m.gain)+'h'+num(width*.44,2)+'"/>').join('')
     if(own&&roundE(r))marks+='<path class="hm-eline" d="M'+num(x-width*.4,2)+' '+homeY(roundE(r).gain)+'h'+num(width*.8,2)+'"/>'
     r.arms.find(m=>m.arm===r.primary).delta.forEach((v,j)=>{
       if(v>HOME_TOP||v<HOME_BOTTOM)clipped=true
       marks+='<path class="hm-dot" d="M'+num(x+(j-1)*width*.2,2)+' '+homeY(v)+'h0.001"/>'
     })
   }
   return '<rect class="hm-col'+(r.number===homeRound?' on':'')+'" data-col="'+r.number+'" x="'+num(i*width,3)+'" y="0" width="'+num(width,3)+'" height="300"/>'+marks
 }).join('')
 const ticks=rounds.map(r=>'<button type="button" data-home-round="'+r.number+'" aria-pressed="'+(r.number===homeRound)+
   '" aria-label="第 '+r.number+' 轮 '+safe(r.name)+'"><b>'+r.number+'</b><span>'+safe(r.tag)+'</span></button>').join('')
 return '<div class="hm-legend"><span><i class="hm-key-dot"></i>主候选，每点一个种子</span><span><i class="hm-key-rest"></i>同轮消融的均值</span>'+
   (shared?'<span><i class="hm-key-e"></i>主力神经网络模型 E 均值 '+fourth(shared.gain)+'</span>':
     own?'<span><i class="hm-key-e"></i>各轮自己的 E 均值（基线不一致）</span>':'')+'</div>'+
   '<div class="hm-plot"><div class="hm-axis" aria-hidden="true"><span class="hm-y1">+.002</span><span class="hm-y2">0</span><span class="hm-y3">−.002</span><span class="hm-y4">−.004</span></div>'+
   '<svg viewBox="0 0 100 300" preserveAspectRatio="none" role="img" aria-label="各轮主候选相对强树的 AUC 差">'+columns+
   line(homeY(.002),'hm-grid')+line(homeY(0),'hm-zero')+line(homeY(-.002),'hm-grid')+line(homeY(-.004),'hm-grid')+
   (shared?line(homeY(shared.gain),'hm-eline'):'')+'</svg></div><div class="hm-ticks">'+ticks+'</div>'+
   sub('横轴为轮次和主候选代号。按这张图的比例，+0.200 的目标线远在图的上方。'+(clipped?'超出刻度的点画在边缘。':''))
}
function homeExperiments(rounds){
 if(!rounds.length||!rounds.some(r=>r.arms))return '<section class="paper hm-card"><h2>状态模型逐轮结果</h2><p class="tree-wait">本次快照缺少已配对强树的整批回传，不画图。</p></section>'
 if(!rounds.some(r=>r.number===homeRound))homeRound=rounds.at(-1).number
 const gain=r=>r.arms?.find(x=>x.arm===r.primary).gain
 const full=rounds.filter(r=>r.arms), compared=full.filter(r=>roundE(r)), shared=homeBaseline(rounds)
 const passed=compared.filter(r=>gain(r)>=roundE(r).gain).length, peer=shared?'主力神经网络模型 E':'同轮的主力神经网络模型 E'
 const title=full.length+' 轮状态模型的主候选，'+(!compared.length?'缺少同轮 E，未作比较':
   passed?passed+' 轮均值追上'+peer:'没有一个追上'+peer)
 return '<section class="paper hm-card" aria-label="状态模型逐轮结果"><div class="eyebrow">EXPERIMENTS / R'+String(rounds[0].number).padStart(2,'0')+'–R'+String(rounds.at(-1).number).padStart(2,'0')+'</div>'+
   '<h2>'+title+'</h2>'+sub('相对强树的 ΔAUC，第 19 周训练内留出，同种子配对。'+(shared?'':'各轮的 E 不一致或缺失，只与本轮的 E 比较。')+
     (compared.length&&compared.length<full.length?(full.length-compared.length)+' 轮缺 E，未计入。':'')+'点选一轮查看全部配置。')+
   '<div class="hm-split"><div class="hm-main-col">'+homeChart(rounds)+'</div><div class="hm-side" id="home-round" aria-live="polite">'+
   homeRoundPanel(rounds.find(r=>r.number===homeRound))+'</div></div></section>'
}
function homeCross(){
 const rows=statusInfo?.evidence??[]
 const seen=new Map()
 for(const r of rows){
   const moe=r.factor==='moe'
   seen.set(r.week+(moe?'moe':'tree'),[(moe?'神经网络模型 J，无专家路由':'强树')+'<small>第 '+r.week+' 周</small>',
     signed(r.mean_d_auc),signed(r.mean_d_ap),safe(r.verdict)])
 }
 const body=[...seen.entries()].sort((x,y)=>x[0].localeCompare(y[0],'en')).sort((x,y)=>(x[0].endsWith('moe')?1:0)-(y[0].endsWith('moe')?1:0)).map(x=>x[1])
 const tied=rows.length&&rows.every(r=>r.direction==='持平')
 return '<div><div class="eyebrow">EVALUATION / W23 · W27</div><h2>'+(tied?'跨期判定：两期都与对照持平':'跨期判定')+'</h2>'+
   (body.length?table(['主力神经网络模型 E 对','ΔAUC','ΔAP','判定'],body):'<p class="tree-wait">尚无已核验的跨期判定。</p>')+
   sub('三个种子平均。两种强树选中同一配方时合并为一行。')+a('round','逐期判定与执行记录 →')+'</div>'
}
function homeGoals(){
 const done=homeRounds().filter(r=>r.arms).length
 return '<div><div class="eyebrow">GOAL</div><h2>目标与口径</h2><dl class="hm-dl">'+
   '<div><dt>科研愿景</dt><dd>探索具有通用行为表征能力和跨任务迁移能力的 Transformer 时序预训练模型，在跨期验证与独立锁定评测中稳定超越强 GBDT 基线。</dd></div>'+
   [['当前阶段','<b class="hm-main">ΔAUC ≥ '+HOME_STAGE.toFixed(3)+'</b>，对同输入强树'],
    ['长期挑战','<b>ΔAUC > '+HOME_FINAL.toFixed(3)+'</b>，每个判定期和独立锁定期对两种强树的平均差都严格超过'],
    ['数据','Yambda 5B，训练截至第 11、13、15、17、19 周的五个窗口'],
    ['对照','LightGBM 强树，选参后固定配方；种子 17、29、43 配对'],
    ['已完成',done?'状态模型 '+done+' 轮，均有强树配对':'尚无配齐强树对照的状态模型轮次']]
     .map(([k,v])=>'<div><dt>'+k+'</dt><dd>'+v+'</dd></div>').join('')+
   '</dl>'+a('method','口径与证据全文 →')+'</div>'
}
// 04 §4。只列整批核验完成、未停发、未排除的批次，配对取预登记的比较。
function homePretraining(){
 const items=(monitorData?.batches??[]).map((_,i)=>sysItem(systemCatalog.studies[i].key))
   .filter(x=>x&&x.spec.design==='next_full'&&x.run.verified&&!x.run.stop&&!x.spec.exclusion).slice(-2)
 if(!items.length)return '<p class="tree-wait">尚无整批核验的预训练对照。</p>'
 const pairs=[['NI','NR','迁移预训练权重，对随机初始化'],['NX','NI','微调时保留辅助目标'],['NX','NR','完整方案，对随机初始化'],['NX','E','完整方案，对主力神经网络模型']]
 const cells=items.map(item=>{
   const design=windowPlan(item.spec).design
   const values=(label,field)=>{
     const arm=design.find(d=>d[1]===label)?.[0]
     const rows=item.run.rows.filter(r=>r.arm===arm)
     return rows.length===seeds.length?rows.map(r=>r[field]):null
   }
   return pairs.map(([left,right])=>{
     const diffs=['val_auc','val_ap'].map(field=>{
       const x=values(left,field),y=values(right,field)
       return x&&y&&x.map((v,i)=>v-y[i])
     })
     if(!diffs[0]||!diffs[1])return '缺'
     const all=diffs.flat()
     return fourth(mean3(diffs[0]))+(all.every(v=>v>0)||all.every(v=>v<0)?' *':'')
   })
 })
 const rows=pairs.map(([l,r,text],i)=>[l+' − '+r+'<small>'+text+'</small>',...cells.map(c=>c[i])])
 return table(['配对与检验内容',...items.map(x=>safe(windowTitle(x.spec).replace(/^Yambda 5B · | · next_full$/g,''))+' ΔAUC')],rows)+
   sub('* 三个种子的 AUC 和 AP 方向全部一致。训练内留出。')+a('pwm/window-study/'+items.at(-1).spec.key,'全部配对与资源用量 →')
}
function homeCurrent(){
 const item=sysItem()
 if(!item)return '<div class="eyebrow">NOW</div><h2>当前实验</h2><p class="tree-wait">当前版本未收录执行快照。</p>'+a('process','任务计划 →')
 const {spec,run,q}=item, mechanism=windowMechanism(spec)
 // 07 §5.4。状态与研究路线页共用 windowOutcome，排队、执行、停发和过期在两处同一口径。
 const [,label,why]=windowOutcome(item)
 const state='<b class="hm-main">'+safe(label)+'</b>'+(run.stop?'，原因待核对':run.verified?'。'+safe(why):'')
 const counts=run.rows.length+' 项中成功 '+q.settled+'，失败 '+q.failed+'，执行中 '+q.started+'，已预留 '+q.reserved+'，'+(run.stop?'未派发 ':'排队 ')+q.queued
 return '<div class="eyebrow">NOW</div><h2>当前实验：'+safe(windowTitle(spec))+'</h2><p>'+safe(windowQuestion(spec))+'</p><dl class="hm-dl">'+
   [['对照条件',safe(mechanism?.controls??'见实验设计')],['状态',state],['进度',counts],['快照',routeClock(run)+' 北京时间']]
     .map(([k,v])=>'<div><dt>'+k+'</dt><dd>'+v+'</dd></div>').join('')+
   '</dl>'+a('process/decisions/window-study/'+spec.key,'实验设计 →')
}
// 04 §4。对已配齐强树依据的全部轮次取状态模型配置的最高均值。这是事后挑出的最高值，只作差距说明。
function homeBestState(){
 const all=homeRounds().flatMap(r=>r.arms??[]).filter(x=>!x.arm.startsWith('joint_'))
 return all.length?Math.max(...all.map(x=>x.gain)):null
}
function homeStats(){
 const tree=(statusInfo?.evidence??[]).filter(r=>r.factor!=='moe')
 const best=tree.length?tree.reduce((x,y)=>y.mean_d_auc>x.mean_d_auc?y:x):null
 const rounds=homeRounds(), shared=homeBaseline(rounds), latest=rounds.filter(r=>roundE(r)).at(-1)
 const e=shared??(latest&&roundE(latest))
 const state=homeBestState()
 return [[best?fourth(best.mean_d_auc):'—',best?'跨期最好一期，第 '+best.week+' 周':'尚无跨期判定'],
   [e?fourth(e.gain):'—',shared||!e?'主力神经网络模型 E，训练内留出':'第 '+latest.number+' 轮的 E，各轮基线不一致'],
   [state===null?'—':fourth(state),state===null?'状态模型尚未配齐':'各轮状态模型配置中最高']]
   .map(([n,t],i)=>'<div><dt>'+t+'</dt><dd'+(i===0?' class="hm-main"':'')+'>'+n+'</dd></div>').join('')
}
// 07 §5.4。实测差值默认收起，首屏只给问题、目标和正在做的实验。
function homeResults(){
 return '<details class="hm-results" id="home-results"'+(homeOpen?' open':'')+'><summary>查看实测结果</summary>'+
   '<dl class="hm-stats">'+homeStats()+'</dl>'+
   homeExperiments(homeRounds())+
   '<section class="hm-two">'+homeCross()+
   '<div><div class="eyebrow">PRETRAINING</div><h2>预训练迁移的配对结果</h2>'+homePretraining()+'</div></section></details>'
}
function home(){
 const problem=(title,body,url,link)=>'<article><h3>'+title+'</h3><p>'+body+'</p>'+a(url,link)+'</article>'
 return '<section class="hero"><div class="lede"><div class="eyebrow"><i></i> YAMBDA 5B / 用户行为预测</div>'+
   '<h1>用户会减少收听吗<span>？</span></h1>'+
   '<p>从过去的收听行为预测未来四周合格播放次数是否下降过半。我们在检验端到端神经网络模型能否在每个时期都稳定领先强树对照。</p></div>'+sound()+'</section>'+
   '<section class="hm-two hm-rule hm-lead">'+homeGoals()+'<div id="home-current">'+homeCurrent()+'</div></section>'+
   homeResults()+
   '<section class="hm-open"><h2>还没有答案的问题</h2><div>'+
   problem('只靠历史行为，能领先 '+HOME_FINAL.toFixed(3)+' AUC 吗？','任务本身的可预测上限还没有论证。','routes/predictability','必要条件与反例 →')+
   problem('状态模型和主力神经网络模型 E 的差别从哪来？','逐轮的假设、反例和停止条件。','pwm/agenda','假设与停止条件 →')+
   problem('共享头下该放几个任务？','神经网络路线的下一步，按原计划先做这组比较。','process/decisions/round','路由规则 →')+
   '</div></section>'+
   '<div class="links hm-more">'+a('routes','研究路线')+a('process/decisions','决策回放')+a('models','配置索引')+a('home/list','研究全景与早期神经网络探索')+'</div>'
}
function exploreHome(){
 const trials=Object.values(R), ok=trials.filter(r=>!r.exit).length
 return `<section class="hero"><div class="lede">
 <div class="eyebrow"><i></i> RSI / 用户行为预测</div>
 <h1>用户会减少收听吗<span>？</span></h1>
 <p>从过去的收听行为预测未来四周合格播放次数是否下降过半。我们在 Yambda 5B 上检验端到端神经网络模型能否在每个时期都领先两种强树对照 <b>超过 0.200 AUC</b>。</p>
 </div>${sound()}</section>
 ${directionsHome()}
 <div class="explore-heading"><span>Yambda · 训练探索</span><span>以下仅统计训练内留出的实验</span></div>
 ${facts([[study.groups.length,'研究问题','home/list'],[Object.keys(B).length,'实验批次','timeline'],[Object.keys(A).length,'网络配置','models'],[Object.keys(E).length,'配方对照','lineage'],[ok+'<em> / '+trials.length+'</em>','训练成功','models'],[trials.length-ok,'技术退出','models/failed']])}
 <section id="grid" class="grid">
 <div><div class="linehead"><h2>训练探索的 ${study.groups.length} 个问题</h2>${a('method','如何读这份记录 ↗','minor')}</div>
 <div class="topics" aria-label="选择研究问题">${study.groups.map(q=>`<button type="button" data-topic="${q.id}" aria-pressed="${selected===q.id}">
 <span class="id">${q.id}</span><b>${safe(q.short)}</b>${badge(q.status,q.style)}<span class="chev" aria-hidden="true">›</span></button>`).join('')}</div>
 ${sub('问题按原计划事后归类。不同问题可以复用同一对照。')}
 </div><div id="focus" class="focus" aria-live="polite">${feature(Q[selected])}</div></section>
 <section class="readmore"><h2>沿着证据回看</h2><div class="reads">
 ${[['18','一轮和两轮，是两条并行的假设','L2 尚未结清，L3 就已按原计划登记。'],['20','AUC 上升，为什么仍保留简单方案？','逐个种子核对 AP，回看事前的取舍标准。'],['13','加宽没有奏效，反例来自哪里？','两种读序下检验容量假设，保留不同意见。']].map(([id,title,text])=>`<a href="#process/decisions/${id}"><span class="id">B${id} ${arrow}</span><h3>${title}</h3><p>${text}</p></a>`).join('')}
 </div></section>`
}
function blip(t){
 return t===undefined?'<span class="na" aria-label="缺失">缺</span>':`<span class="mark ${t==='↑'?'up':t==='↓'?'down':'same'}" aria-label="${t==='↑'?'提高':t==='↓'?'降低':'一致'}">${t}</span>`
}
function directions(e,metric){
 return '<span class="marks">'+e.pairs.map(p=>blip(p[metric])).join('')+'</span>'
}
function feature(q){
 const matched=q.edges.reduce((n,e)=>n+e.pairs.filter(p=>!p.missing).length,0)
 const block=q.id==='H07'?plot():table(['对照 → 实验','AUC','AP','计划'],q.edges.slice(0,4).map(e=>[question(e),directions(e,'auc'),directions(e,'ap'),batch(e.source)]),'summary-table')+
 sub('每列依次为种子 17、29、43。↑ 提高，↓ 降低，= 一致。'+(q.edges.length>4?' 此处列出前四项。':''))
 return `<div class="linehead"><span class="eyebrow">${q.id} &nbsp; / &nbsp; 训练内留出</span>${badge(q.status,q.style)}</div>
 <h2>${safe(q.title)}</h2><p class="finding">${safe(q.finding)}</p>${block}
 <div class="rule"></div>
 <div class="summary-bottom"><div><div class="kicker">当前取舍</div><p>${safe(q.action)}</p></div>
 ${a('question/'+q.id,'查看 '+q.edges.length+' 项对照 →','primary')}</div>
 ${sub(`同种子配齐 ${matched} / ${3*q.edges.length} 对。结论只用于开发选路。`)}`
}


// 数据图只使用报告中的单次验证指标。折线连接同一网络和种子，不汇总不同人群。
function plot(){
 const ks=[1,2,3].map(i=>windowKey+i)
 const rows=seeds.map((seed,i)=>ks.map(k=>R[A[k].trials[i]]))
 const vals=rows.flat().map(r=>r[measure])
 const step=.0002
 const low=Math.floor((Math.min(...vals)-.00005)/step)*step
 const high=Math.ceil((Math.max(...vals)+.00005)/step)*step
 const x=i=>85+181*i, y=v=>17+158*(high-v)/(high-low)
 const divisors=(high-low)/step>6?2:1
 const grid=[]
 for(let v=low;v<high+.00001;v+=step*divisors){
   grid.push(`<path d="M72 ${y(v)} H468" class="guide"/><text x="60" y="${y(v)+5}" text-anchor="end">${num(v,4)}</text>`)
 }
 const stages=['46.6 万','一轮','两轮']
 const title=measure.toUpperCase()
 const guide=stages.map((v,i)=>`<text x="${x(i)}" y="204" text-anchor="middle">${v}</text>`).join('')
 const curves=[0,1,2].sort((a,b)=>(a===emphasis)-(b===emphasis)).map(i=>{
   const rr=rows[i]
   const d=rr.map((r,j)=>x(j)+','+y(r[measure])).join(' ')
   const dots=rr.map((r,j)=>{
     const name=A[ks[j]].trials[i], info=`${ks[j]} · 种子 ${r.seed} · ${title} ${num(r[measure])}`
     const shape=['<circle r="5"/>','<rect x="-4.6" y="-4.6" width="9.2" height="9.2" rx="1"/>','<path d="M0 -6.2 6 5 -6 5Z"/>'][i]
     return `<a href="#run/${name}" transform="translate(${x(j)} ${y(r[measure])})" aria-label="${info}" data-info="${info}"><circle class="hit" r="10"/>${shape}<title>${info}</title></a>`
   }).join('')
   return `<g class="seed s${i}${emphasis>=0&&emphasis!==i?' dim':''}"><polyline points="${d}"/>${dots}</g>`
 }).join('')
 return `<div class="plot"><div class="linehead"><div class="split">${['L','S'].map((k,i)=>`<button type="button" data-window="${k}" aria-pressed="${k===windowKey}">${i?'五窗 · W19':'三窗 · W15'}</button>`).join('')}</div>
 <div class="split">${['auc','ap'].map(k=>`<button type="button" data-measure="${k}" aria-pressed="${k===measure}">${k.toUpperCase()}</button>`).join('')}</div></div>
 <svg viewBox="0 0 495 218" role="group" aria-label="EMA 时间常数与训练内留出 ${title}">${grid.join('')}${guide}${curves}</svg>
 <div class="legend">${seeds.map((s,i)=>`<button type="button" data-seed="${i}" class="s${i}" aria-pressed="${i===emphasis}"><i>${['●','■','▲'][i]}</i> 种子 ${s}</button>`).join('')}</div>
 <div class="readout" id="readout" aria-live="polite">EMA 时间常数按有效样本计。点选种子突出曲线，点选数据点查看原值。</div>
 ${details('查看九个数据点',table(['种子',...stages],rows.map((rr,i)=>[seeds[i],...rr.map(r=>score(r,measure))]),'plot-data'))}
 </div>`
}
function comparisons(edges,active){
 return table(['对照 → 实验','分支','AUC','AP','计划'],edges.map(e=>[
   question(e,null,e.id===active?'chosen':''),safe(e.label)+(e.origin==='回顾补充'?'　'+badge('补充','warn'):''),
   directions(e,'auc'),directions(e,'ap'),a('decisions/'+e.source,idB(e.source))
 ]),'contrast')
}
function detail(q,choice){
 const e=q.edges.find(v=>v.id===choice)||q.edges[0]
 const from=A[e.a],to=A[e.b],plan=B[e.source]
 const rows=e.pairs.map((p,i)=>{
   const left=R[from.trials[i]],right=R[to.trials[i]]
   return [p.seed,score(left,'auc'),score(right,'auc'),blip(p.auc),score(left,'ap'),score(right,'ap'),blip(p.ap)]
 })
 return `<div class="crumb">${a('routes','← 研究路线')}<span>/</span>${a('home/'+q.id,'Yambda 训练探索')}<span>/</span>${q.id}</div>
 ${intro(q.id+'   /   '+q.short,q.title,safe(q.expect),badge(q.status,q.style))}
 <div class="twos"><section class="tint"><h3>结论与选择</h3><p>${safe(q.finding)}</p><b>${safe(q.action)}</b></section>
 <section><h3>证据限制</h3><p>${safe(q.limit)}</p><h3>什么会改变判断</h3><p>${safe(q.next)}</p></section></div>
 <div class="section-title"><h2>逐种子对照</h2>${pick('compare','切换分支',q.edges.map(z=>[z.id,z.a+' → '+z.b+'　'+z.label]),e.id)}</div>
 <article class="paper">
  <div class="linehead"><h2>${arm(e.a)} <span class="thin">→</span> ${arm(e.b)}　${safe(e.label)}</h2>
  ${chips([badge('第 '+from.ends.at(-1)+' 周留出'),badge(e.kind),badge(e.origin,e.origin==='回顾补充'?'warn':'')])}</div>
  ${table(['种子',e.a+' AUC',e.b+' AUC','趋势',e.a+' AP',e.b+' AP','趋势'],rows,'paired')}
  ${sub('箭头按未舍入值标出。点击分数核对该次训练。退出项没有指标，不按零计。')}
  <div class="diff"><div><h3>实际变化的字段</h3>
    ${table(['字段',e.a,e.b],e.edits.map(cells=>cells.map(code)),'fields')}</div>
  <div><h3>这项比较从何而来</h3>
  <p>${safe(plan.explanation)}</p><div class="links">${a('decisions/'+e.source,'回放 '+idB(e.source)+' 的决定 →')}${a('timeline/'+e.source,'看执行时间 →')}</div></div></div>
  ${details('读取顺序、权重与运行时长',table(['种子','读序摘要','权重摘要',e.a+' 秒',e.b+' 秒'],e.pairs.map((p,i)=>[
    p.seed,p.missing?'未配齐':p.order?'一致':'改变',p.missing?'未配齐':p.weights?'一致':'不同',num(R[from.trials[i]].wall,1),num(R[to.trials[i]].wall,1)
  ])))}
 </article>
 <div class="section-title"><h2>全部 ${q.edges.length} 项分支对照</h2>${a('models','配置索引 ↗')}</div>
 ${sub('每列按种子 17、29、43 排列。对照箭头不代表训练顺序或权重继承。选择左侧配对查看详情。')}
 ${comparisons(q.edges,e.id)}`
}
function modelTable(){
 const rows=Object.entries(A).filter(([k,v])=>{
   const text=[k,v.name,v.setting,...v.trials].join(' ').toLowerCase()
   return text.includes(lookup.trim().toLowerCase())&&(!failedOnly||v.trials.some(t=>R[t].exit))
 })
 if(!rows.length)return '<p class="empty">没有符合的配置。</p>'
 return table(['配置','网络与训练方案','批次','种子 17','种子 29','种子 43'],rows.map(([k,v])=>[
   arm(k),safe(v.name+' · '+v.setting),batch(v.batch),...v.trials.map(n=>R[n].exit?a('run/'+n,'退出 '+R[n].exit,'negative'):score(R[n],'auc'))
 ]),'models')
}
function modelIndex(){
 return intro('Yambda 5B   /   开发留出','配置与训练记录','每行列出三个种子的末轮验证 AUC。不同时间窗的数值不宜直接比较。')+
 `<div class="tools"><input id="query" type="search" placeholder="按配置、名称或种子检索" aria-label="检索配置" value="${safe(lookup)}">
 <label><input id="errors" type="checkbox" ${failedOnly?'checked':''}> 仅有技术失败的配置</label></div>
 <div id="matches">${modelTable()}</div>`
}
function record(k,t){
 const cfg=A[k], ids=cfg.trials, refs=Object.values(E).filter(e=>[e.a,e.b].includes(k))
 const row=t?R[t]:null
 const rows=ids.map(n=>{
   const r=R[n]
   return [a('run/'+n,n,n===t?'chosen':''),r.seed,r.exit?badge('退出 '+r.exit,'bad'):badge('完成','good'),score(r,'auc'),score(r,'ap'),num(r.wall,1),num(r.cost)]
 })
 const back=t?a('model/'+k,'← 配置 '+k):a('models','← 配置索引')
 return `<div class="crumb">${back}${a('decisions/'+cfg.batch,'计划 '+idB(cfg.batch))}</div>
 ${intro('W'+cfg.ends.at(-1)+'   /   训练内留出',t?'单次训练 · '+t:'配置 '+k,safe(cfg.name+' · '+cfg.setting)+'。共 '+cfg.ends.length+' 个训练窗，固定 '+cfg.train.epochs+' 轮。')}
 ${row?tip(row.exit?'技术失败 · 退出 '+row.exit:'核对训练报告原值',
   (row.exit?'退出原因尚未确认，费用已记入。':`AUC ${code(row.auc)}　AP ${code(row.ap)}`)+
   `<br>训练时间 ${time(row.at)}–${time(row.at+row.wall)}　回执摘要 ${code(row.ref)}`):''}
 ${table(['训练','种子','状态','末轮 AUC','末轮 AP','耗时 / 秒','卡时'],rows)}
 ${sub('三份独立训练，仅列神经网络模型的成绩。回执和配方仅展示摘要前十六位，供源端对账。')}
 ${details('模型与训练配方 · '+cfg.recipeRef,`<pre>${safe(JSON.stringify({model:cfg.model,train:cfg.train},null,2))}</pre>`)}
 <div class="section-title"><h2>哪些结论依赖这项配置？</h2></div>
 ${study.groups.filter(q=>refs.some(e=>q.id===e.q)).map(q=>`<div class="pair-row">${a('question/'+q.id,q.id+' · '+q.short)}
 ${chips(refs.filter(e=>e.q===q.id).map(e=>question(e,null,'chip')))}</div>`).join('')}`
}

const switchTime=active=>`<div class="cases">${a('timeline','按实验批次',active?'chip':'chip chosen')}${a('lineage','按研究问题',active?'chip chosen':'chip')}</div>`
function axis(t,y){
 return [0,.5,1,8,8.5,9,9.5,10,10.5,11].map(h=>{
   const xx=xTime(t+h*3600)
   const anchor=h===1?'end':h===8?'start':'middle'
   return `<path d="M${xx} 37V${y}" class="guide"/><text class="axis" text-anchor="${anchor}" x="${xx}" y="22">${time(t+h*3600,5)}</text>`
 }).join('')+'<text x="484" y="22" text-anchor="middle" class="axis">//</text>'
}
const dayStart=Date.UTC(2026,11,18,16)/1000
const xTime=t=>{const h=(t-dayStart)/3600;return 258+206*(h>7?h-7:h)+(h>7?42:0)}
// 同一配置会回答多个问题。只画此次比较中新列入的配置，先合并真实的并发区间，不重复记账。
function lineage(){
 const h=54, end=42+h*study.groups.length
 const times=study.groups.map((q,i)=>{
   const ids=new Set(q.edges.flatMap(e=>[e.a,e.b].filter(k=>A[k].batch===e.source)))
   const runs=[...ids].flatMap(k=>A[k].trials.map(n=>R[n])).sort((a,b)=>a.at-b.at)
   const intervals=[]
   for(const r of runs){
     const prev=intervals.at(-1)
     if(!prev||prev[1]<r.at)intervals.push([r.at,r.at+r.wall])
     else prev[1]=Math.max(prev[1],r.at+r.wall)
   }
   const y=42+h*i
   const spans=intervals.map(([l,r])=>`<rect rx="5" x="${xTime(l)}" y="${y+21}" width="${xTime(r)-xTime(l)}" height="11">
    <title>${time(l)}–${time(r)}</title></rect>`).join('')
   return `<a href="#process/lineage/${q.id}" aria-label="${q.id} ${safe(q.short)}">
    <rect class="row-bg" x="1" y="${y+1}" width="1140" height="${h-2}" rx="6"/>
    <text x="10" y="${y+31}" class="tid">${q.id}</text><text x="58" y="${y+31}">${safe(q.short)}</text>
    <g class="activity">${spans}</g></a>`
 })
 return intro('Yambda 5B   /   12 月 19 日 · 北京时间','哪些假设在并行探索？','每个时间段表示至少一个与该问题相关的新配置在训练。一个实验可能回答多个问题。')+
 switchTime(true)+`<article class="paper"><h2>研究问题与真实运行区间</h2>
 ${sub('按每项对照中新登记的配置合并重叠时间。包含技术失败。空档 01:00 至 08:00 已折叠。点击一行查看分支。')}
 <div class="scroll"><svg viewBox="0 0 1156 ${end}" class="timeline" role="group" aria-label="开发研究按问题的运行区间">
 <text x="10" y="22" class="axis">问题　　研究内容</text>${axis(dayStart,end)}${times.join('')}</svg></div></article>
 <div class="section-title"><h2>从问题追到原计划</h2></div>
 ${sub('左侧是同条件或注明差异的实验对照。右侧是登记它的计划。点击批次可还原当时已知的证据。')}
 ${study.groups.map(q=>{
    const batches=[...new Set(q.edges.map(e=>e.source))].sort((a,b)=>a-b)
    return `<section id="line-${q.id}" class="line-block"><div class="linehead"><h3>${a('question/'+q.id,q.id+' · '+q.short)}</h3>${badge(q.status,q.style)}</div>
      <p>${safe(q.action)}</p>
      ${batches.map(n=>`<div class="pair-row">${chips(q.edges.filter(e=>e.source===n).map(e=>question(e,e.a+' → '+e.b+(e.origin==='回顾补充'?' · 补充':''),'chip')))}
      ${a('decisions/'+n,idB(n)+' · '+B[n].title+' ↗')}</div>`).join('')}</section>`
 }).join('')}`
}

const range = b => time(b.from)+'–'+time(b.to)
const associated = id => Object.values(E).filter(e=>e.source===id)
const ordered = () => Object.values(B).sort((x,y)=>x.from-y.from)
const branchPicker = (kind,id,all=false) => pick(kind,'批次',[...(all?[['all','全部批次']]:[]),...Object.values(B).map(b=>[b.id,idB(b.id)+'　'+B[b.id].title])],id)
function timeline(id){
 const b=B[id]
 let y=39
 const x=xTime
 const slots=ordered().map(v=>{
   const tracks=[]
   const strips=v.runs.map(t=>{
     let n=tracks.findIndex(end=>end<=t.at)
     if(n<0)n=tracks.length
     tracks[n]=t.at+t.wall
     const w=x(t.at+t.wall)-x(t.at)
     return `<rect class="${t.exit?'failed':'strip'}" rx="1.5" x="${x(t.at)}" y="${n*5}" width="${w}" height="4"/>`
   }).join('')
   const h=Math.max(38,tracks.length*5+13),mid=y+h/2
   const row=`<a href="#process/timeline/${v.id}" aria-label="${idB(v.id)} ${safe(v.title)}，${range(v)}" class="${b&&b.id===v.id?'current':''}">
   <rect class="row-bg" x="1" y="${y+1}" width="1142" height="${h-2}" rx="7"/>
   <text x="10" y="${mid+5}" class="tid">${idB(v.id)}</text>
   <text x="58" y="${mid+5}">${safe(v.title)}</text>
   <g transform="translate(0 ${mid-tracks.length*2.5})">${strips}</g>
   <title>${idB(v.id)} · ${range(v)} · ${v.runs.length} 次训练</title></a>`
   y+=h
   return row
 })
 const ticks=axis(dayStart,y)
 return intro('Yambda 5B   /   12 月 19 日 · 北京时间','哪些实验同时在跑？','每段是一项训练的实际起止时间。按首项开跑时间排序，批号沿用计划登记顺序。',branchPicker('timeline-pick',b?b.id:'all',true))+
 switchTime(false)+(b?batchDetail(b):'')+
 `<section class="paper"><div class="linehead"><h2>开发训练时间线</h2><div class="legend"><span class="s1"><i>━</i> 成功</span><span class="s0"><i>━</i> 退出</span></div></div>
 ${sub('01:00 至 08:00 没有开发训练，图中折叠这段空档。点击一行查看逐项训练与并行批次。')}
 <div class="scroll"><svg class="timeline" viewBox="0 0 1156 ${y+2}" role="group" aria-label="各批训练的实际起止时间">
 <text class="axis" x="10" y="22">批次　　研究内容</text>${ticks}${slots.join('')}</svg></div></section>
 <div class="section-title"><h2>逐批索引</h2>${a('decisions','按计划登记顺序回放 →')}</div>
 ${table(['批次','问题','运行时段','成功 / 尝试','重叠批次'],ordered().map(t=>[batch(t.id),a('timeline/'+t.id,t.title),code(range(t)),
 t.runs.filter(r=>!r.exit).length+' / '+t.runs.length,t.concurrent.map(i=>a('timeline/'+i,idB(i))).join(' ')||'无']))}`
}
function batchDetail(b){
 return `<article class="paper"><div class="linehead"><h2>${idB(b.id)} · ${safe(b.title)}</h2>${a('decisions/'+b.id,'当时为什么选它？ →')}</div>
 <p>${safe(b.reading)}</p>
 <div class="pair-row"><span>与本批有重叠</span>${b.concurrent.length?chips(b.concurrent.map(batch)):'无'}</div>
 ${details('展开 '+b.runs.length+' 次训练 · '+range(b),table(['训练记录','开始','结束','验证 AUC','验证 AP','退出'],b.runs.map(t=>[
 a('run/'+t.arm.toLowerCase()+'-'+t.seed,t.arm+' · '+t.seed),time(t.at),time(t.at+t.wall),score(t,'auc'),score(t,'ap'),t.exit||'成功'
 ])))} </article>`
}
function decisions(n){
 const b=B[n]
 const inputs=b.inputs.map(i=>question(E[i.edge],null,'chip'))
 const forward=Object.values(B).filter(v=>v.inputs.some(i=>E[i.edge].source===b.id))
 const past=b.priorSuccess?new Set(b.priorSuccess):null
 const before=past?details('核对当时已返回的每个种子',sub('仅列事前已结算的回执，数值依次是 AUC、AP。打开单次训练会进入最终记录。')+
 table(['配置','种子 17','种子 29','种子 43'],Object.keys(A).filter(k=>A[k].batch<n).sort().map(k=>[
 code(k),...A[k].trials.map(name=>{
   const t=R[name]
   if(b.priorError.includes(name))return a('run/'+name,'退出 '+t.exit,'negative')
   return past.has(name)?a('run/'+name,num(t.auc)+' / '+num(t.ap),'score'):'未结算'
 })]),'prior')):''
 const previous=n>1?a('decisions/'+(n-1),'← '+idB(n-1)):''
 const next=B[n+1]?a('decisions/'+(n+1),idB(n+1)+' →'):''
 return intro('研究手记  /  计划登记顺序','决策回放','先看立项时能用的证据。展开最后一节，再看结果和取舍。',branchPicker('decide-pick',n))+
 `<div class="cases">${[[7,'引用反馈'],[8,'标准含糊'],[13,'证据未齐'],[18,'并行设计'],[20,'保留简单方案']].map(([k,v])=>a('decisions/'+k,idB(k)+' · '+v,n===k?'chip chosen':'chip')).join('')}</div>
 <article class="paper review">
 <div class="linehead"><div class="eyebrow">${idB(n)} &nbsp; / &nbsp; ${safe(b.kind)}</div><div class="links">${previous}${next}</div></div>
 <h2>${safe(b.title)}</h2>
 <div class="twos"><section><h3>原计划摘录</h3>
 <blockquote>${safe(b.objective)}</blockquote>
 <ul>${b.design.map(v=>`<li>${safe(v)}</li>`).join('')}</ul>${sub('计划摘要 '+code(b.planRef))}</section>
 <section><h3>立项时可用的证据</h3>
 <p>${past?`此前 ${b.priorN} 次计划中，${past.size} 次成功，${b.priorError.length} 次技术退出，还有 ${b.priorN-b.settled} 次未结算。`:'没有逐项事前快照，未用最终结果补写。'}</p>
 ${b.context.length?chips(b.context.map(c=>badge(c.arm+'　'+c.ok+'/3',c.ok===3?'good':'')))+sub('与问题相关的早期配置及成功份数。可用的结果不一定用于做决定。'):''}
 ${inputs.length?'<h3>计划明确引用的对照</h3>'+chips(inputs):''}
 ${tip('回顾说明',safe(b.explanation))}</section></div>
 ${before}
 <details id="later"><summary>揭开结果与取舍</summary>
 <p class="finding">${safe(b.reading)}</p>
 ${comparisons(associated(n))}
 ${sub('AUC、AP 均按种子 17、29、43 排列。配对方向与训练次序分别记录。')}
 ${forward.length?'<p>后续明确引用此处证据　'+forward.map(v=>a('decisions/'+v.id,idB(v.id)+' '+v.title)).join('　')+'</p>':''}
 ${a('timeline/'+n,'查看实际运行时间与并行批次 →')}</details></article>
 ${sub('原计划保留研究部分。标题、分组、回顾说明和取舍为事后整理的研究草稿。完整三种子已结算且计划原文明示影响选择，才标“明确引用”。')}`
}
// 先按研究问题组织，再注明证据适用的阶段。独立冻结的对照与训练内探索并行，不能画成晋级关系。
// 07§5.4。两条路线分别读取快照。首轮记录只说明首轮，不从计划推断排队或已启动。
const pilotReview='e604022be99cbb015b377496d008534e6053049a50089cc315e5477ca4d760af'
let reviewMatches=false
async function matchesReview(pilot){
 if(!pilot?.verified||pilot.stop||!pilot.rows.every(r=>r.state==='settled'))return false
 // 研究回顾引用已发表的三种子均值。即使任务图相同，报告或分数更换也不沿用。
 return await checksum(JSON.stringify(pilot.rows.map(r=>[r.arm,r.seed,r.receipt,r.val_auc,r.val_ap])))===pilotReview
}
const routeClock=info=>stamp(info.date).slice(5,16)
const overdue=info=>!info.verified&&!info.stop&&!info.finish&&Date.now()-Date.parse(info.date)>7200000
function progressLine(label,n,total){
 return `<div class="count-line"><span>${safe(label)}</span><strong>${n} / ${total}</strong>
 <progress aria-label="${safe(label)}" max="${total}" value="${n}"></progress></div>`
}
function roundNote(s){
 if(!s.verified||s.stop)return s.stop?'有执行异常，保留现有记录，待核对。':'逐期比较回传核验后再显示结论。'
 const rows=s.evidence.filter(r=>r.factor==='frozen').sort((a,b)=>a.week-b.week)
 return '相对冻结强树，'+rows.map(r=>'第 '+safe(r.week)+' 周 ΔAUC '+signed(r.mean_d_auc)).join('，')+'。'
}
function roundNext(s){
 if(!s.verified||s.stop)return a('timeline/round','查看已结算任务 →')
 const route=s.evidence.filter(r=>r.factor==='moe')
 const order=route.length===2&&route.every(r=>r.verdict==='通过')?'专家路由':'共享头'
 return '本轮无需恢复。'+a('decisions/round','按原计划先比较'+order+'下的任务数 →')
}
function pilotNote(){
 if(!pilotInfo)return '暂无五窗训练快照，可回看合成对照。'
 if(pilotInfo.stop)return '执行已停，待核对失败记录。'
 if(!pilotInfo.verified)return '五窗训练仅用训练内留出，整批核验后再展示成绩。'
 if(!reviewMatches)return '首轮已核验。训练内留出结果不能判定对强树的优势。'
 return '留出 AUC 从原模型的 0.732740 提高到组均值的 0.735887，仍低于神经网络模型 J 的 0.738185。'
}
function pilotNext(){
 if(currentRound())return a('pwm/'+currentRound().key,roundName(currentRound())+' →')
 if(groupingInfo)return a('pwm/grouping','跟进第三轮的字段分组对照 →')
 if(bridgeInfo)return a('pwm/bridge','跟进第二轮的组均值与跨周传递 →')
 if(!pilotInfo)return a('pwm/bundle','查看合成验证 →')
 if(!pilotInfo.verified||pilotInfo.stop)return a('timeline/pilot','查看逐次记录 →')
 return a('pwm/bridge','第二轮拟训练 27 次，尚无真实训练回传 →')
}
function routeProgress(pwm){
 if(pwm&&monitorData?.batches.length)return windowProgress()
 if(pwm&&currentRound())return followProgress(currentRound())
 if(pwm&&groupingInfo)return groupingProgress()
 if(pwm&&bridgeInfo)return bridgeProgress()
 return firstProgress(pwm)
}
function firstProgress(pwm){
 const info=pwm?pilotInfo:statusInfo
 if(!info)return `<div class="route-progress">${sub(pilotNote())}${pilotNext()}</div>`
 const n=pwm?info.rows.filter(r=>r.state==='settled').length:info.done
 const label=pwm?'首轮五窗训练':'跨期验证执行'
 const state=info.stop?'已停止 · 待核对':info.verified?'本轮已完成':overdue(info)?'快照超过 2 小时':pwm?pilotStatus():phase()
 const extra=pwm?'测试查询 '+info.queries+' 次':'逐期比较 '+info.comparisons+' / 6'
 return `<div class="route-progress" data-series="${pwm?'pilot':'round'}">
 <div class="route-meta">${badge(state,info.stop?'bad':info.verified?'good':'warn')}<span>${extra}</span>
 <time datetime="${safe(info.date)}">${routeClock(info)} 北京时间</time></div>
 ${progressLine(label,n,pwm?21:48)}
 <p>${pwm?pilotNote():roundNote(info)}</p>
 <p class="route-next">${pwm?pilotNext():roundNext(info)}</p></div>`
}

// 04 §4。一个问题可能追加多轮。首页按问题分组，保留最新一轮的真实状态，不能把设想计为已开工。
// 04 §4、07 §5.4。每行记录研究取舍与原始对照，和任务是否完成分开。
// 已核验只说明记录完整。只有整批摘要与该轮回顾一致时，才能显示这份取舍。
// N、D1、AV 是同轮的另一份配方。保留它们不能改写原主候选的结果。
const researchDecisions=[
 ['pilot','S','状态令牌','J','完整模型对容量相近的 J，三个种子的 AUC 和 AP 都更低。保留同批的组均值对照 N。'],
 ['bridge','M','跨周传均值','S','只换跨周消息比传状态好，但 M 的两项指标仍全部落后 E 和 J。保留消息与读出都用均值的 N。'],
 ['grouping','G','均衡分组','N','打散语义后重新均分，三个种子的 AUC 都下降。沿用原来的语义组。'],
 ['windows','D4','四周差分','A4','四周做差未稳定胜过直接保留两段水平。停止扩大四周窗口，另看同轮的单周差分 D1。'],
 ['grid','H','自适应分段','N','按列减少分段数，只有一个种子的两项指标一起提高。保留原分位点。'],
 ['history','F11','逐列变化','J','逐列比较的 AUC 优势在长短历史中都出现，但 AP 没有跟上。长历史方案仍全面落后 J。'],
 ['memory','FS','快慢记忆','J','快慢组合没有同时胜过两种单一速度。对 J 的两项指标也都落后。'],
 ['match','CM','相似周检索','CT','按相似度选择历史周，没能稳定胜过按时间远近选择。保留原先的跨周注意力。'],
 ['pool','WD','组内加权','WF','按用户动态选择字段，没有稳定超过固定权重。保留组内等权均值。'],
 ['axis','XL','分组跨周','N','让各组分别跨周传递，未超过原模型和计算量相同的共享对照。'],
 ['volume','AK','完整计数读出','AV','计数确实有用，但只保留总量的 AV 在三个种子上都胜过完整读出。后续复用 AV。'],
 ['paths','FL','等权历史','N','将跨周权重改成等权后，对原模型和局部对照没有一致优势。保留按内容学习的权重。'],
 ['contrast','TD','跨周差分','UD','等权时做差优于相加，学权重后收益消失。三个种子的 AUC 都低于等权差分。'],
 ['refine','RR','二次交互','N','重复一次共享 Transformer 交互，三个种子的 AUC 和 AP 都低于一层模型 N。停止沿这条分支加深。'],
 ['weekpair','VD','总量与单周变化','AV','加入差分后，AUC 与 AP 均只在一个种子上提高。没有稳定胜过仅用总量的 AV，也没能胜过等参数的两周水平 VA。保留 AV。']
]
const reusedRecipes=[
 ['pilot','N','组均值','S','去掉独立状态令牌后，三次 AUC 和 AP 都提高。后续实验用 N 做结构对照，主力神经网络模型仍是 E。'],
 ['windows','D1','单周差分','N','相对 N，三个种子的 AUC 均提高，AP 方向不一。下一步把单周变化加在总量读出上，检验是否互补。'],
 ['volume','AV','四周总量','N','只保留有效播放总量及其分段变化，对 N 的六个差值都为正。复查更短期的变化能否继续增益。']
]
const pathStatuses={
 keep:['✓','保留复用'],end:['×','停止追加'],plan:['○','拟验证'],active:['◉','执行中'],
 wait:['…','待核验'],halt:['!','执行中止'],review:['·','待复盘']
}
const pathSerial=n=>String(n).padStart(2,'0')
const pilotTags=['E','J','S','单组','N','整块','无卷积']
let pathChoice='',pathLens='state'
function pathRounds(){
 const data=[['pilot',pilotInfo,pilotDesign],['bridge',bridgeInfo,bridgeDesign],['grouping',groupingInfo,groupingDesign],
              ...followups.map(r=>[r.key,r.info,r.design])]
 return data.flatMap(([key,info,design],index)=>{
   if(!info)return []
   const id=index+1
   const names=design.map(([arm,t],i)=>[key==='pilot'?pilotTags[i]:
     arm.startsWith('joint_')?arm.slice(6):t.split(' · ')[0],arm])
   const arms=Object.fromEntries(names),pairable=treeEligible(info)
   const known=pairable&&(index===0?reviewMatches:!!treeDifferences(info,design[2][0]))
   const state=info.stop?'halt':known?'review':info.verified?'wait':
     info.rows.some(x=>x.state==='started')&&!overdue(info)?'active':
     info.rows.every(x=>x.state==='queued')?'plan':'wait'
   return [{key,id,info,arms,state,known,tag:names[2][0],title:lookupRound(key)?.title||researchDecisions[index]?.[2]}]
 })
}
function pathModel(){
 const rounds=pathRounds()
 const main=rounds.map(r=>{
   const decision=researchDecisions.find(([k,t])=>k===r.key&&t===r.tag)
   const fresh=r.known&&decision&&Object.hasOwn(r.arms,decision[3])
   return {...r,code:r.key,name:decision?.[2]||r.title,ref:fresh?decision[3]:null,
     reason:fresh?decision[4]:null,state:fresh?'end':r.state}
 })
 const carry=reusedRecipes.flatMap(([key,tag,name,ref,reason])=>{
   const r=rounds.find(x=>x.key===key)
   return r?.known&&r.arms[tag]&&r.arms[ref]?[{...r,code:tag.toLowerCase(),tag,name,ref,reason,state:'keep'}]:[]
 })
 // 第十五轮合用两条旁支。只有源回传均可核对时才画汇合线。计划永远不产生完成数。
 const joined=carry.length===3
 const future=main.find(r=>r.key==='weekpair')
 const proposal=joined&&!future?[{code:'weekpair',key:'weekpair',id:15,tag:'VD',name:'总量与单周变化',state:'plan',
   reason:'拟把 D1 的逐列单周变化加在 AV 的总量读出上，与两个单项和等参数量的水平值对照配对。尚无这项真实训练的执行回执。'}]:[]
 const nodes=[...main,...carry,...proposal]
 const latest=main.at(-1)
 return {nodes,main,carry,joined,latest,target:future||proposal[0],trials:rounds.reduce((s,r)=>s+r.info.rows.filter(x=>x.state==='settled'&&x.exit_code===0).length,0)}
}
function pathDelta(node,ref){
 if(!node.known||!node.arms[node.tag]||!node.arms[ref])return null
 const rows=key=>node.info.rows.filter(x=>x.arm===node.arms[key])
 const x=rows(node.tag),y=rows(ref)
 if([x,y].some(a=>a.length!==seeds.length||a.some((v,i)=>v.seed!==seeds[i])))return null
 return ['val_auc','val_ap'].map(k=>x.map((r,i)=>r[k]-y[i][k]))
}
function pathButton(n,selected,style=''){
 const [symbol,label]=pathStatuses[n.state]
 return `<button type="button" class="fork-node fork-${n.state} ${style}" data-fork="${safe(n.code)}" data-verdict="${n.state}" aria-pressed="${selected===n.code}" aria-controls="fork-reader" aria-label="第 ${n.id} 轮 ${safe(n.name)} · ${safe(n.tag)} · ${label}">
   <i aria-hidden="true">${symbol}</i><span><small>${pathSerial(n.id)} · ${safe(n.tag)}${n.state==='plan'?' · 拟验证':n.state==='active'?' · 执行中':''}</small><b>${safe(n.name)}</b></span></button>`
}
function pathDiagram(m,selected){
 const anchor=m.carry.find(x=>x.code==='n')
 if(!m.joined)return m.carry.length?'<div class="fork-partial">'+m.carry.map(n=>pathButton(n,selected)).join('')+'</div>':''
 const source=k=>m.carry.find(x=>x.code===k)
 const line=reverse=>`<svg class="fork-curves${reverse?' fork-join'+(m.target.state==='plan'?' fork-proposed':''):''}" viewBox="0 0 64 140" preserveAspectRatio="none" aria-hidden="true">
    <path d="M0 70 H10 C35 70 22 34 53 34 H64 M10 70 C35 70 22 106 53 106 H64" vector-effect="non-scaling-stroke"/>
    <circle cx="10" cy="70" r="3"/></svg>`
 return `<div class="fork-graph" aria-label="组均值保留后，单周差分与四周总量分开检验，随后联合验证">
   ${pathButton(anchor,selected,'fork-origin')}${line(false)}
   <div class="fork-choices">${pathButton(source('d1'),selected)}${pathButton(source('av'),selected)}</div>
   ${line(true)}${pathButton(m.target,selected,'fork-target')}
 </div>`
}
function forkComparison(n,reference){
 const delta=pathDelta(n,reference)
 if(!delta)return ''
 const [auc,ap]=delta
 const score=v=>`<span class="fork-number ${v>0?'up':v<0?'down':''}">${signed(v)}</span>`
 const line=(label,a,b)=>`<tr><th scope="row">${label}</th><td>${score(a)}</td><td>${score(b)}</td></tr>`
 const tableBody=seeds.map((s,i)=>line(s,auc[i],ap[i])).join('')
 const menu=[...new Set([n.ref,'E','J','N'])].filter(t=>t!==n.tag&&n.arms[t])
 const describe=t=>({E:'主力神经网络模型',J:'容量对照',N:'组均值',S:'状态令牌',AV:'四周总量',UD:'等权差分',A4:'两段水平',CT:'按时距',WF:'固定偏好'}[t]||'同轮对照')
 const options=menu.map(t=>`<option value="${safe(t)}"${t===reference?' selected':''}>${safe(t)} · ${describe(t)}</option>`).join('')
 const wins=auc.filter(x=>x>0).length,losses=auc.filter(x=>x<0).length
 const verdict=wins===3?'三次均高':losses===3?'三次均低':wins+' 胜 '+losses+' 负'+(wins+losses<3?'，含持平':'')
 return `<div class="fork-measures" data-measures="${safe(n.code)}"><div><label for="fork-compare">${safe(n.tag)} 对比</label>
 <select id="fork-compare">${options}</select></div>
 <table aria-label="${safe(n.tag)} 相对 ${safe(reference)} 的训练内配对差值"><thead><tr><th>种子</th><th>ΔAUC</th><th>ΔAP</th></tr></thead><tbody>${tableBody}</tbody>
 <tfoot>${line('平均',treeMean(auc),treeMean(ap))}</tfoot></table>
 <p>${safe(n.tag)} − ${safe(reference)}<span>AUC ${verdict}</span></p></div>`
}
function forkReader(n){
 const [symbol,label]=pathStatuses[n.state]
 const title=`<header><span>第 ${n.id} 轮 · ${safe(n.tag)}${n.info?' · 契约 '+roundContract(n.key):''}</span><b class="fork-badge fork-${n.state}">${symbol} ${label}</b></header>
 <h3>${safe(n.name)}</h3>`
 if(!n.info)return title+'<p>'+safe(n.reason)+'</p><div class="fork-links">'+a('pwm/agenda/16','查看假设与否定条件 →')+'</div>'
 const key=n.key==='pilot'?'yambda':n.key
 const routes=`<div class="fork-links">${a('pwm/'+key,'整轮结果 ↗')}${a('timeline/'+n.key,'逐次记录 ↗')}${a('decisions/'+n.key,'决策回放 ↗')}</div>`
 if(!n.known||!n.ref){
    const done=n.info.rows.filter(x=>x.state==='settled'&&x.exit_code===0).length
    const pending=n.info.stop?'执行遇到问题，暂时停止派发。不能据此判断模型假设。':n.info.verified?'这批结果尚未与对应的研究回顾逐项核对，暂不标记研究决定。':overdue(n.info)?'快照已超过两小时。等待新记录，暂不判断执行状态。':'全部配对结果核验完成后再展示研究决定。'
    const count=name=>n.info.rows.filter(x=>x.state===name).length
    const now=n.state==='active'?'<p><b>'+count('started')+' 项已启动</b> · '+count('reserved')+' 项已预留 · '+count('queued')+' 项待派发</p>':''
    const purpose=lookupRound(n.key)?.question
    return title+(purpose?'<p>'+safe(purpose)+'</p>':'')+now+progressLine('已结算',done,n.info.rows.length)+sub(pending)+sub('核对于 '+stamp(n.info.date)+' 北京时间')+routes
 }
 const tree=treeDifferences(n.info,n.arms[n.tag])
 const pair=tree?`<div class="fork-tree"><span>相对强树 · ΔAUC</span><b>${signed(treeMean(tree))}</b><small>三次中 ${tree.filter(x=>x>0).length} 次领先 · ${distanceToGoal(treeMean(tree))}</small></div>`:
   '<div class="fork-tree">本轮没有同口径强树配对。</div>'
 return title+`<p>${safe(n.reason)}</p>${forkComparison(n,n.ref)}${pair}${routes}`
}
function pathDetail(isEarly,node){
 return (isEarly?earlyPath(node):forkReader(node))+'<button class="fork-return" type="button" data-back-fork>↑ 返回选中节点</button>'
}
function pathRows(m,selected){
 const deck=m.main.filter(x=>x.key!=='weekpair'||!m.joined)
 const button=r=>pathButton(r,selected,'fork-leaf')
 const total=deck.filter(x=>x.state==='end').length
 return `<div class="fork-legend"><b>历轮主候选</b><span><em>×</em> 停止追加 ${total} 项</span></div>
 <div class="fork-leaves">${deck.map(button).join('')}</div>`
}
function earlyPath(q){
 const proof=q.edges.length
 return `<header><span>${safe(q.id)} · ${proof} 组比较</span><b class="fork-badge fork-${q.style==='bad'?'end':q.style==='good'?'keep':'wait'}">${safe(q.status)}</b></header>
 <h3>${safe(q.short)}</h3><p>${safe(q.finding)}</p><p><b>研究决定</b>　${safe(q.action)}</p>
 <div class="fork-links">${a('question/'+q.id,'按种子核对 →') }${a('lineage','所有配方对照 →')}</div>`
}
function forkEarlyGrid(chosen){
 const group=style=>study.groups.filter(q=>q.style===style)
 return ['good','warn','bad'].map(style=>{
   const list=group(style)
   if(!list.length)return ''
   const [state,mark,label]=style==='bad'?['end','×','暂停']:style==='good'?['keep','✓','保留或复现']:['wait','·','证据有分歧或缺失']
   return `<div class="early-row"><h3>${label}</h3><div class="fork-leaves">${list.map(q=>`<button type="button" class="fork-node fork-${state} fork-leaf" data-fork="${safe(q.id)}" aria-pressed="${chosen===q.id}" aria-controls="fork-reader"><i aria-hidden="true">${mark}</i><span><small>${safe(q.id)} · ${safe(q.status)}</small><b>${safe(q.short)}</b></span></button>`).join('')}</div></div>`
 }).join('')
}
function researchMap(landing=true,key=''){
 const m=pathModel(), showEarly=key?Object.hasOwn(Q,key):pathLens==='early'||!m.latest
 const choice=key||pathChoice
 const item=showEarly?(Object.hasOwn(Q,choice)?Q[choice]:Q.H07||study.groups[0]):m.nodes.find(n=>n.code===choice)||m.latest
 if(!item)return ''
 const selected=showEarly?item.id:item.code
 const label=showEarly?'神经网络训练探索 · '+study.groups.length+' 个问题':'用户状态演化 · 五窗研究 · '+m.main.length+' 轮 · '+m.trials+' 次已结算训练'
 const tab=(name,t,pressed)=>`<button type="button" data-fork-tab="${name}" aria-pressed="${pressed}">${t}</button>`
 const diagram=showEarly?forkEarlyGrid(selected):pathDiagram(m,selected)+pathRows(m,selected)
 const info=showEarly?'原始研究问题按证据分组。同一配方可用于多项对照。':'实线表示已复用，虚线表示拟组合。× 只针对当前配方。'
 return `<section class="fork-map${landing?'':' fork-page'}" id="research-map" aria-label="研究路径图">
 <div class="fork-top"><div><${landing?'h2':'h1'}>研究路径图</${landing?'h2':'h1'}><span>${label}</span></div>
 <div class="fork-tabs" role="group" aria-label="切换研究记录">${m.latest?tab('state','用户状态演化',!showEarly):''}${tab('early','神经网络训练探索',showEarly)}</div></div>
 <div class="fork-frame">
 <div class="fork-paper"><div class="fork-instruction">${info}</div>${diagram}</div>
 <aside class="fork-reader" id="fork-reader" tabindex="-1" aria-live="polite" aria-atomic="true">${pathDetail(showEarly,item)}</aside>
 </div><div class="fork-foot"><span>${showEarly?'查看原问题可复核预期、取舍和逐种子记录。':'第 19 周训练内留出 · 选择节点查看证据，切换对照可复核差值 · 正式跨期判定另列'}</span>
 ${landing?a('routes/map/'+selected,'打开当前分支 ↗','fork-permalink'):a('home','回研究总览 →')}</div></section>`
}
function pickFork(btn){
 const block=btn.closest('.fork-map')
 if(!block)return
 const key=btn.dataset.fork
 const section=btn.dataset.forkTab
 const isEarly=key?Object.hasOwn(Q,key):section==='early'
 const model=pathModel()
 const node=isEarly?(Q[key]||Q.H07||study.groups[0]):model.nodes.find(n=>n.code===key)||model.latest
 if(!node)return
 pathChoice=isEarly?node.id:node.code
 pathLens=isEarly?'early':'state'
 if(block.classList.contains('fork-page')){
    const next='routes/map/'+pathChoice
    if(currentPath!==next){
       history.pushState(null,'','#'+next)
       currentPath=next
    }
 }
 if(section){
    block.outerHTML=researchMap(!block.classList.contains('fork-page'),pathChoice)
    $('research-map').querySelector('[data-fork-tab="'+pathLens+'"]')?.focus({preventScroll:true})
    return
 }
 block.querySelectorAll('button[data-fork]').forEach(b=>b.setAttribute('aria-pressed',String(b===btn)))
 $('fork-reader').innerHTML=pathDetail(isEarly,node)
 const link=block.querySelector('.fork-permalink')
 if(link)link.href='#routes/map/'+pathChoice
 if(matchMedia('(max-width:900px)').matches){
   $('fork-reader').focus({preventScroll:true})
   $('fork-reader').scrollIntoView({block:'nearest'})
 }
}
function pathCallout(key){
 const m=pathModel(),n=m.main.find(x=>x.key===key)
 if(!n||n.state!=='end'||!n.known)return ''
 const other=m.carry.find(x=>x.key===key)
 const link=other?a('routes/map/'+other.code,'同轮保留 '+other.tag+' →'):a('routes/map/'+n.key,'查看分支图 →')
 return `<div class="fork-callout"><b>×　停止追加 ${safe(n.tag)}</b><p>${safe(n.reason)}</p>${link}</div>`
}

function researchTopics(){
 const groups={active:[],reviewed:[],pending:[],stopped:[]}
 studies.forEach(([name,title,stage],i)=>{
   const id=i+1, r=followups.filter(x=>x.topic===id).at(-1)
   const state=!r?'pending':r.info.stop?'stopped':r.info.verified?'reviewed':'active'
   groups[state].push({id,name,title,r,stage})
 })
 groups.reviewed.sort((x,y)=>followups.indexOf(y.r)-followups.indexOf(x.r))
 // 12–17 包含任务读出、时间路径、两项 Transformer 机制、交叉检验和逐列投影。顺序只表示研究优先级。
 const order=[12,13,14,15,16,17,9,10,11,18,19,6]
 const rank=x=>order.includes(x.id)?order.indexOf(x.id):order.length+x.id
 groups.pending.sort((x,y)=>rank(x)-rank(y))
 return groups
}
// 04 §4。按研究问题归类，不改变批次先后和主候选。一个问题可用多轮验证，保留历次实验入口。
const branchFamilies=[
 ["field","字段表示","哪些字段被过早压缩？",[2,7,9,17]],
 ["trajectory","行为轨迹","变化的大小、次序和个人习惯，哪个有用？",[1,3,10,11]],
 ["time","跨周记忆","Transformer 需要记住哪些周？",[4,5,8,13,14,15,18]],
 ["target","任务信号","预测下降过半，哪些历史信息最直接？",[6,12,16,19]]
]
function branchGroups(){
 const items=new Map()
 for(const [state,rows] of Object.entries(researchTopics()))for(const row of rows)items.set(row.id,{...row,state})
 const ids=branchFamilies.flatMap(f=>f[3])
 if(ids.length!==items.size||new Set(ids).size!==items.size||!ids.every(id=>items.has(id)))return []
 return branchFamilies.map(([key,title,prompt,ids])=>({key,title,prompt,items:ids.map(id=>items.get(id))}))
}
function branchNav(focus=''){
 const groups=branchGroups()
 if(!groups.length)return ''
 const links=groups.map(({key,title,items})=>{
   const done=items.filter(x=>x.state==='reviewed').length
   const selected=focus===key?' aria-current="page"':''
   const steps=items.map(x=>'<i class="node-'+x.state+'"></i>').join('')
   const extra=items.some(x=>x.state==='stopped')?' · 待核对':items.some(x=>x.state==='active')?' · 进行中':''
   return '<a href="#routes/branches/'+key+'"'+selected+'><strong>'+title+' ↗</strong>'+
    '<span aria-hidden="true">'+steps+'</span><small>'+done+' / '+items.length+' 已核验'+extra+'</small></a>'
 })
 return '<div role="navigation" class="branch-bar" aria-label="按方向回看研究问题">'+links.join('')+'</div>'
}
// 02 §6。只展示本轮主候选与同一训练内强树的已核验配对差。缺一份证据就停显，绝不拿 E 或 J 补。
function branchEntry(r){
 const link=a('pwm/'+r.key,r.number+' · '+r.title)
 if(r.info.stop||!r.info.verified)return '<li>'+link+roundBadge(r)+a('timeline/'+r.key,'进度 →')+'</li>'
 const [arm,name]=r.design[2], difference=treeDifferences(r.info,arm)
 const delta=difference&&difference.every(Number.isFinite)?treeMean(difference):null
 const score=delta===null?'<span>等待强树配对</span>':'<span class="branch-score" data-round="'+safe(r.key)+'">'+safe(name)+' 对 GBDT <b>'+signed(delta)+'</b></span>'
 const [pair]=pairedRows(r)
 return '<li>'+link+score +pathCallout(r.key)+'<div>首组消融 '+pair[0]+' 的 ΔAUC 为 '+pair[5]+'。三个种子的 AUC 和 AP '+pair[6]+'。</div>'+
   '<div class="links">'+a('decisions/'+r.key,'看决策')+a('timeline/'+r.key,'看逐次实验')+'</div></li>'
}
function branchesPage(focus){
 const groups=branchGroups()
 if(!groups.length)return agendaPage()
 const selected=groups.find(g=>g.key===focus)||groups.find(g=>g.items.some(x=>x.state==='active'))||groups[0]
 const blocks=selected.items.map(({id,name,title,r,stage})=>{
   const path=followups.filter(x=>x.topic===id)
   const rows=path.length?'<ul>'+path.map(branchEntry).join('')+'</ul>':'<p>还没有真实实验。'+safe(studies[id-1][5])+'</p>'
   return '<article class="paper branch-item" data-proposal="'+id+'"><header><div>'+a('pwm/agenda/'+id,String(id).padStart(2,'0')+'　'+name+' ↗')+'</div>'+
     (r?roundBadge(r):badge('待验证 · '+stage))+'</header><h2>'+safe(title)+'</h2><p>'+safe(studies[id-1][3])+'</p>'+
     '<p><strong>怎样否定</strong>　'+safe(studies[id-1][4])+'</p>'+rows+'</article>'
 }).join('')
 return intro('用户状态演化   /   '+selected.title,selected.prompt,'按研究目的归纳四个方向。进度取每个问题的最近一轮，卡片保留历次结果。')+
   branchNav(selected.key)+sub('数字均为第 19 周训练内留出、三个配对种子的均值。对 GBDT 的 ΔAUC 取预登记主候选，首组消融检验结构贡献。跨期挑战另行判定。')+
   '<section class="branch-cards">'+blocks+'</section><div class="links">'+a('pwm/agenda','全部问题和来源')+a('pwm/baseline-guide','强树与神经网络基准')+a('routes','研究路线')+'</div>'
}

function researchHome(){
 const latest=windowTrail()
 const archive=fiveWindowQuestions()
 if(!latest)return archive
 return latest+(archive?'<details class="wt-history"><summary>早期五窗研究 · 问题、证据与待检验设想</summary>'+archive+'</details>':'')
}

function fiveWindowQuestions(){
 if(!groupingInfo)return ''
 const g=researchTopics()
 const tag=x=>'<a class="question-tag" data-hypothesis="'+x.id+'" href="#pwm/'+(x.r?x.r.key:'agenda/'+x.id)+'" title="'+safe(x.title)+'"><small>'+String(x.id).padStart(2,'0')+'</small>'+safe(x.name)+'</a>'
 const chips=items=>'<div class="question-tags">'+items.map(tag).join('')+'</div>'
 const latest=g.reviewed[0]?.r
 let note=''
 if(latest){
   const [[first,,,,,auc,sign]]=pairedRows(latest)
   const [arm,k]=latest.design[2], d=treeDifferences(latest.info,arm)
   const focus=d?safe(k)+' 对 GBDT 的 ΔAUC 为 <b>'+signed(treeMean(d))+'</b>。':'本轮尚未配齐强树留出证据。'
   note='<div class="question-last"><span>最近核验</span>'+a('pwm/'+latest.key,roundName(latest)+' →')+
     '<p>'+focus+'首组消融 '+first+' 的 ΔAUC 为 '+auc+'，三个种子的 AUC 和 AP '+sign+'。</p></div>'
 }
 const current=g.active.map(x=>{
   const r=x.r, n=r.info.rows.filter(v=>v.state==='settled').length
   return '<div class="question-now">'+tag(x)+badge(roundState(r),'warn')+'<p>'+safe(r.question)+'</p>'+
     a('timeline/'+r.key,r.number+' · '+n+' / '+r.info.rows.length+' 已结算 →')+'</div>'
 }).join('')
 const next=g.pending[0]
 const lead=next?'<p>五窗题库中排在前面的设想是'+a('pwm/agenda/'+next.id,next.title)+'</p>':''
 return '<section class="question-index" aria-label="用户状态演化研究问题"><div class="linehead"><h2>五窗研究 · '+studies.length+' 个研究问题</h2>'+a('pwm/agenda','全部假设与结果 →')+'</div>'+
   branchNav()+'<div class="question-columns"><div><h3>执行与核验中 <span>'+g.active.length+'</span></h3>'+(current||'<p>五窗范围内暂无在途实验。</p>')+
   (g.stopped.length?'<h3>已停止 <span>'+g.stopped.length+'</span></h3>'+chips(g.stopped):'')+'</div>'+
   '<div><h3>待验证 <span>'+g.pending.length+'</span></h3>'+chips(g.pending)+lead+'</div>'+
   '<div><h3>已核验 <span>'+g.reviewed.length+'</span></h3>'+chips(g.reviewed)+'<p>仅含训练内结果，保留负结果。</p></div></div>'+note+trainingTreeEvidence()+'</section>'
}

/*__RESEARCH_HEALTH__*/
/*__SYSTEM_MONITOR__*/
/*__BENCHMARK__*/
/*__ALGORITHM_MAP__*/

function directionsHome(){
 return `<section class="route-summary" aria-label="并行研究路线">
 ${healthSummary()}
 ${systemTeaser()}
 ${researchHome()}
 ${researchMap()}
 <div class="linehead"><h2>两条建模路线与一项诊断</h2>${a('routes','查看全部分支 →')}</div>
 <div class="path-grid">${[false,true].map(pwm=>`<article class="route-brief">
 <h3><a href="#${pwm?(monitorData?.batches.length?'pwm/window-study':currentRound()?'pwm/'+currentRound().key:groupingInfo?'pwm/grouping':bridgeInfo?'pwm/bridge':'pwm'):'round'}"><span class="path-id">${pwm?'02':'01'}</span>
 ${pwm?'用户状态演化模型':'Yambda 神经网络与强树'}${arrow}</a></h3>
 ${routeProgress(pwm)}</article>`).join('')}</div>${questionRoom()}${agendaLink()}</section>`
}
// 07 §5.4。研究说明来自代码中已核对的清单，服务快照只能提供任务状态与完整的整批回传。
const treeSource=/*__TREE__*/null
let treeRuns=new WeakMap()
const treeKey=info=>JSON.stringify(info.rows.map(x=>[x.arm,x.seed,x.receipt,x.val_auc,x.val_ap]))
const treeMean=xs=>xs.reduce((a,b)=>a+b,0)/seeds.length
function treeEligible(info){
 return info?.verified===true&&info.stop===false&&info.queries===0&&info.predictions===0&&
   info.rows.every(x=>x.state==='settled'&&x.exit_code===0)
}
// 04 §3–4。只给已逐轮核对过五窗输入和人群的回传配树。网页校验公开摘录，签名由执行端核实。
async function checkedTreeRuns(runs){
 const aligned=new WeakMap()
 if(!treeSource)return aligned
 await Promise.all(runs.map(async(info,i)=>{
   const pair=treeSource.coverage[i]
   if(!pair||!treeEligible(info)||info.study!==pair[0])return
   const key=treeKey(info)
   if(await checksum(key)===pair[1])aligned.set(info,{study:pair[0],key})
 }))
 return aligned
}
function treeDifferences(info,arm){
 const proof=treeRuns.get(info)
 if(!proof||!treeEligible(info)||proof.study!==info.study||proof.key!==treeKey(info))return null
 const rows=info.rows.filter(r=>r.arm===arm)
 if(rows.length!==seeds.length||rows.some((r,i)=>r.seed!==seeds[i]))return null
 return rows.map((r,i)=>r.val_auc-treeSource.scores[i])
}

// 04 §3–4。只汇总按批对齐过的留出差值。按模型名去重，主候选标记保留历史位置，不用旁支替换。
function trainingTreeTally(){
 if(!treeSource?.coverage?.length)return null
 const rounds=primaryRounds(), seen=new Map()
 // 此处是 1.5 的历史汇总。更新契约后仍须逐轮核对，不能跨版本去重。
 const matched=treeSource.coverage.slice(0,2+plans.filter(p=>p.contract==='1.5').length)
 let primaries=0,above=0
 for(const [i,[study]] of matched.entries()){
   const next=rounds[i]
   if(!next)return null
   const [key,,tag,primary,run]=next
   if(!run||run.study!==study||!treeEligible(run))return null
   const info=i===0?bridgeDesign:i===1?groupingDesign:followups[i-2].design
   if(info[2][0]!==primary||run.rows.length!==info.length*seeds.length)return null
   for(const [arm,description] of info){
     const delta=treeDifferences(run,arm)
     if(!delta||!delta.every(Number.isFinite))return null
     const gain=treeMean(delta), name=i<2?description.split(' · ')[0]:description
     const trace=JSON.stringify(run.rows.filter(x=>x.arm===arm)
       .map(x=>[x.seed,x.parameters,x.expected_steps,x.val_auc,x.val_ap]))
     if(seen.has(arm)){
       if(seen.get(arm).trace!==trace)return null
     }else seen.set(arm,{arm,name,trace,gain,key,delta,first:i+2,primary:arm===primary})
     if(arm===primary){
       if(name!==tag)return null
       primaries++
       if(gain>0)above++
     }
   }
 }
 const rows=[...seen.values()].filter(v=>v.arm.startsWith('pwm_'))
 if(!rows.length||primaries!==matched.length)return null
 const positive=rows.filter(r=>r.gain>0)
 return {rounds:primaries,above,count:rows.length,positive,
   consistent:positive.filter(r=>r.delta.every(x=>x>0)).length,
   target:rows.filter(r=>r.gain>0.200).length,through:matched.length+1}
}
function trainingTreeEvidence(){
 const s=trainingTreeTally()
 if(!s)return ''
 const title='多少个模型的 AUC 高于强树？'
 const data=s.positive.map(v=>'<li>'+a('pwm/'+v.key,'第 '+v.first+' 轮 · '+safe(v.name))+
    '<span>'+(v.primary?'主候选':'消融')+'</span><b>'+signed(v.gain)+'</b>'+
    '<span>'+v.delta.filter(x=>x>0).length+' / 3 个种子较高</span></li>').join('')
 return '<section class="tree-tally" aria-label="训练内对强树的进展">'+
    '<div class="linehead"><h3>'+title+'</h3>'+a('pwm/baseline-guide','强树 AUC '+num(treeMean(treeSource.scores))+' 的来源 →')+'</div>'+
    '<p>第 2 至 '+s.through+' 轮，<b>'+s.above+' / '+s.rounds+'</b> 个主候选平均 AUC 较高。'+
    '计入消融并去重，'+s.count+' 个状态模型中，<b>'+s.positive.length+' 个</b>均值较高，<b>'+s.consistent+
    ' 个</b>在三个种子上都较高。平均 ΔAUC 严格超过 +0.200 的有 <b>'+s.target+' 个</b>。</p>'+
    (data?details('查看均值较高的配置和对应实验',sub('按首次出现的轮次列出配置和当时的用途。ΔAUC 为同种子相减后取均值。E 和 J 单列为神经网络对照。')+
       '<ul class="tree-tally-list">'+data+'</ul>'):'')+
    sub('同一第 19 周留出反复用于选优。这里只统计已配齐强树依据的契约 1.5 轮次，不能替代跨期双树与独立锁定。')+'</section>'
}
// 04 §1：由同一训练留出的已核对均值推导必要条件。这里只读已出具的指标，不读标签或分数。
function marginConditions(base){
 if(!Number.isFinite(base)||base<0||base>1)return null
 const room=1-base
 return {base,room,line:base+.200,possible:base<.8,share:room > 0 ? .200/room : null}
}
function taskRoom(){
 if(!trainingTreeTally())return null
 return marginConditions(treeMean(treeSource.scores))
}
function questionRoom(){
 const r=taskRoom()
 const question=r&&r.possible?'从训练内强树出发，须跨过 '+num(r.line)+'。只有历史时能否做到？':'现有历史能否支持绝对提升 0.200 AUC？'
 return '<aside class="room-note" aria-label="任务可预测性研究">'+
   '<div><span>03</span><h3>'+a('routes/predictability','任务可预测性')+'</h3>'+badge('证据分析')+'</div>'+
   '<p>'+question+'</p>'+a('routes/predictability','查看必要条件与反例 →')+'</aside>'
}
function roomExample(which){
 const sample=which==='low'||which==='limit'
 const r=sample?marginConditions(which==='low' ? .750 : .800):taskRoom()
 if(!r)return '<p class="tree-wait">本次快照缺少已配对的训练留出参照，不推算目标线。</p>'
 const label=sample?'假设情景 · 示意值':'第 19 周 · 训练内留出'
 const mark=r.possible?'须严格超过':'严格超过已不可行'
 const note=r.possible?'从强树到满分还有 '+num(r.room)+' AUC。要达标，必须弥补其中<b>超过 '+num(r.share*100,2)+'%</b> 的差距。':
   'AUC 最大为 1。基准达到 0.800 后，即使满分也无法严格领先 0.200。'
 return '<div class="room-score"><span>'+label+'</span><div class="room-points"><div><small>GBDT 均值</small><strong>'+num(r.base)+'</strong></div>'+
   '<div aria-hidden="true">+ 0.200</div><div><small>'+mark+'</small><strong>'+num(r.line)+'</strong></div></div>'+
   '<p>'+note+'</p></div>'
}
function predictabilityPage(){
 const refs=repo+'/blob/b71ec4fc051b8d23501acef758fc0209144b8324/doc/'+encodeURIComponent('本轮进展.md')+'#L94-L97'
 return intro('Panel Lab   /   03','任务可预测性','跨期比较检验模型能否胜出。这里先问，单靠已知历史，达到目标需要纠正多少排序？')+
  '<section class="paper bound-study"><div class="linehead"><h2>强树留下多少提升空间？</h2>'+badge('目标推算 · 必要条件')+'</div>'+
  '<div class="room-tabs" role="group" aria-label="选择强树均值情景">'+
  ['已核对的留出','假设 0.750','假设 0.800'].map((label,i)=>'<button type="button" data-room="'+['actual','low','limit'][i]+'" aria-pressed="'+(i===0)+'">'+label+'</button>').join('')+
  '</div><div id="room-example" aria-live="polite">'+roomExample('actual')+'</div>'+
  '<p>把一位收听次数下降过半的用户和一位未下降过半的用户配成一对。前者分数更高记一对，同分记半对。提升 0.200 AUC 要求平均每百对净多排对 20 对以上，修正旧错时新增的错排也要扣掉。</p>'+
  sub('用未舍入的三种子均值作推算，显示值有舍入。每个判定期和独立锁定期都要分别对两种强树达标。留出推算不能替代任何一期。')+
  '<div class="links">'+a('pwm/baseline-guide','核对三种子强树来源')+a('round','看原主网的跨期结果')+'</div></section>'+
  '<article class="paper bound-study"><h2>哪些证据能限制结论？</h2>'+
  '<section><h3>旧模型的排序范围有局限</h3><p>早期记录把每个用户的名次限制在 42 个网络给出的最高与最低百分位之间。即使事后知道标签，也只能排到 AUC 0.866810。新结构可以把用户排到范围之外，不能用这个数字否定所有模型。</p></section>'+
  '<section><h3>真实未来可以辅助诊断，不能用来预测</h3><p>旧记录把未来 14 天实际播放量档位交给条件模型，事后得到 0.941824。改用当时可预测的档位后是 0.738575。这说明必须单独验证中间状态能否从历史学到。</p></section>'+
  sub('这两项分析引自'+ext(refs,'早期研究记录')+'。与当前五窗的样本和协议不同，未在本轮复核原始回执，不进入成绩表或选优。')+
  '</article><article class="paper bound-study"><h2>接下来怎样证伪？</h2><p>先固定近期有效播放总量和读出，检查时序层是否能稳定提取个人水平之外的变化。再检验同样的变化量，在接近减半边界时是否需要不同的表达。两项都只允许使用截止日前的信息。</p>'+
  '<p>如果匹配对照中 AUC 和 AP 不能逐种子同时改善，就暂停对应机制。即使所有当前方案都失败，也只能淘汰这些方案。要确定整个数据的可预测上限，还缺少覆盖所有合法输入的证据。</p>'+
  '<div class="links">'+a('pwm/agenda','假设、分支与停止条件')+a('routes','返回研究路线')+'</div></article>'
}

function distanceToGoal(gain){
 const gap=0.200-gain
 return gap>0?'距 +0.200 还差 '+num(gap):gap===0?'达到等号，未严格超过':'高出 +0.200 线 '+num(-gap)
}
function treeSummary(info,arm,tag){
 const delta=treeDifferences(info,arm)
 if(!delta)return '<p class="tree-wait">尚未配齐本轮强树留出证据，不显示差值。</p>'
 const gain=treeMean(delta), distance=distanceToGoal(gain)
 return `<p class="tree-line" data-candidate="${safe(tag)}"><b>${safe(tag)} 对 GBDT</b>
   <strong>${signed(gain)}</strong> ΔAUC <span>第 19 周训练内留出 · ${distance}</span></p>`
}
function treeScorecard(info,design){
 const labels=design.map(([name,title])=>[name,({joint_E:'E',joint_J:'J'})[name]||title.split(' · ')[0]])
 const [,tag]=labels[2], delta=treeDifferences(info,labels[2][0])
 if(!delta)return ''
 const rows=labels.map(([name,k])=>{
   const v=treeDifferences(info,name)
   return v&&[safe(k),num(treeMean(info.rows.filter(r=>r.arm===name).map(r=>r.val_auc))),signed(treeMean(v)),...v.map(signed)]
 })
 if(!rows.every(Boolean))return ''
 return `<article class="paper tree-card"><div class="linehead"><h2>离强树目标还差多少？</h2>${badge('训练内 · 事后对照')}</div>
   ${treeSummary(info,design[2][0],tag)}
   <p>强 GBDT 的 AUC 为 <b>${num(treeMean(treeSource.scores))}</b>。同一留出人群，逐种子相减，取三个差值的平均。第 23、27 周与独立锁定期尚无这个候选的双树判定。</p>
   ${table(['配置','神经网络 AUC','对树 ΔAUC',...seeds.map(s=>'Δ · '+s)],rows,'tree-pairs')}
   ${sub('E 和 J 是同批神经网络对照。强树来自早期选参回传。补录的对照不会改写当轮预先登记的取舍。')}
   <div class="links">${a('pwm/baseline-guide','查看 GBDT 配方与三个种子的原值 →')}${a('round','旧版 E 的跨期结果')}</div></article>`
}
function treeReference(){
 if(!treeSource)return ''
 const ref=treeSource, base=repo+'/blob/'+ref.release+'/rsi/first_round.py'
 const line=(label,v)=>`<div><span>${label}</span><b>${num(v)}</b></div>`
 return `<section class="paper tree-guide"><span class="kicker">主对照 · 强 GBDT</span>
   <h2>LightGBM 用五窗训练，按第 19 周留出表现选参</h2>
   <div class="tree-raw">${line('第 19 周均值',treeMean(ref.scores))}${seeds.map((seed,i)=>line('种子 '+seed,ref.scores[i])).join('')}</div>
   <p>在四种特征组合、两种叶子数上各跑三个种子，共 24 次。按第 19 周留出 AUC 的三种子均值选出 ${code(ref.name)}，最多 63 个叶子、300 轮。冻结强树和同输入强树在原问题上恰好选中同一份配方。</p>
   <p>这里复用选参时的留出分数。已核对第 11、13、15、17、19 周训练视图、1,587,995 条训练记录对应的监督人群、110,258 名留出用户、种子和指标实现。训练内的差距可以用于研究，不能外推到其他周。</p>
   <p>挑战要求每个判定期和独立锁定期，平均 ΔAUC 对冻结强树和同输入强树都严格大于 0.200，并通过其余门槛。旧版 E 已有两期结果，不能替代新模型的跨期复验。</p>
   <div class="links">${ext(base+'#L47-L68','原始参数与搜索范围')}${ext(base+'#L182-L191','选参和两个对照')}${a('round','查看旧版 E 的跨期判定')}</div>
   ${details('核对选参依据与整批摘要',`<p>选参报告 ${code(ref.reports)}</p><p>配方 ${code(ref.recipe)}</p><p>原任务图 ${code(ref.graph)}</p>${ext(repo+'/blob/main/doc/research/tree-reference.json','各轮已核对的公开摘要')}`)}
 </section>`
}

const plans=/*__ROUNDS__*/[].map(readablePlan)
let followups=[]
const currentRound=()=>followups.at(-1)
// 00 §7。首三轮的执行版本随各自任务图固定，后续取自逐轮核对的清单。
const roundContract=key=>key==='pilot'||key==='yambda'?'1.4':['bridge','grouping'].includes(key)?'1.5':lookupRound(key)?.contract
const lookupRound=key=>followups.find(t=>t.key===key)
const roundPath=path=>['pwm','timeline','decisions'].includes(path.split('/')[0])&&lookupRound(path.split('/')[1])
function checkFollowups(raw,first,second,third){
 if(!Array.isArray(raw)||raw.length>plans.length||raw.length<followups.length)throw Error('后续轮次不连续')
 const earlier=[...(first?.rows??[]),...(second?.rows??[])]
 let parent=third
 return raw.map((info,i)=>{
   const spec=plans[i], number='第'+(i+4)+'轮'
   if(!info)throw Error(number+'缺少记录')
   checkTraining(info,parent,followups[i]?.info,spec.study,spec.design,number,earlier)
   if(info.verified&&info.rows.some((r,j)=>r.expected_steps!==spec.steps||r.parameters!==spec.design[Math.floor(j/seeds.length)][3]))throw Error(number+'与预登记规格不符')
   earlier.push(...parent.rows)
   parent=info
   return {...spec,info,number,previous:i?plans[i-1].key:'grouping'}
 })
}
function roundState(r){
 if(r.info.stop)return '已停止 · 待核对'
 if(r.info.verified)return '整轮已核验'
 if(overdue(r.info))return '快照超过 2 小时'
 if(r.info.rows.every(x=>x.state==='settled'))return '结算完毕 · 待核验'
 return r.info.rows.some(x=>x.state==='started')?'训练中':'等待派发'
}
const roundBadge=r=>badge(roundState(r),r.info.stop?'bad':r.info.verified?'good':'warn')
const roundName=r=>r.number+' · '+r.title
const roundLinks=r=>a('pwm/'+r.key,roundName(r))+a('timeline/'+r.key,'逐项进度')+a('decisions/'+r.key,'决策回放')
function followProgress(r){
 const info=r.info
 return `<div class="route-progress" data-series="${r.key}">
 <div class="route-meta">${roundBadge(r)}<span>测试查询 0 次</span><time datetime="${safe(info.date)}">${routeClock(info)} 北京时间</time></div>
 ${progressLine(r.number+'已结算',info.rows.filter(x=>x.state==='settled').length,info.rows.length)}
 <p>${safe(r.question)}${info.verified?'仅作训练内选优。':'整轮核验后显示配对差值。'}</p>
 <p class="route-next">${a('pwm/'+r.key,'查看'+r.title+' →')}</p></div>`
}
function pairedRows(r){
 if(!r.info.verified)return []
 const byLabel=Object.fromEntries(r.design.map(([arm,k])=>[k,r.info.rows.filter(x=>x.arm===arm)]))
 const mean=xs=>xs.reduce((a,b)=>a+b,0)/xs.length
 // 成对相减，只整理原报告末轮标量。每个种子的预测和测试标签均不出现在网页。
 const delta=(a,b,k,i)=>byLabel[a][i][k]-byLabel[b][i][k]
 const pairs=r.contrasts.flatMap(([a,b,c,d])=>{
   const values=['val_auc','val_ap'].map(k=>seeds.map((_,i)=>delta(a,b,k,i)-(c?delta(c,d,k,i):0)))
   const all=values.flat()
   const sign=all.every(x=>x>0)?'全部提高':all.every(x=>x<0)?'全部降低':'方向未一致'
   const label=c?'('+a+' − '+b+') − ('+c+' − '+d+')':a+' − '+b
   return values.map((v,i)=>[safe(label),i?'ΔAP':'ΔAUC',...v.map(signed),signed(mean(v)),sign])
 })
 return pairs
}
function roundMeans(r){
 if(!r.info.verified)return []
 const byLabel=Object.fromEntries(r.design.map(([arm,k])=>[k,r.info.rows.filter(z=>z.arm===arm)]))
 const mean=xs=>xs.reduce((a,b)=>a+b,0)/xs.length
 return r.design.map(([,k,desc,size])=>{
   const rows=byLabel[k]
   return {k,desc,size,auc:mean(rows.map(v=>v.val_auc)),ap:mean(rows.map(v=>v.val_ap)),
    cost:rows.reduce((a,b)=>a+b.card_hours,0),peak:Math.max(...rows.map(v=>v.peak_bytes))/2**30}
 })
}

// 04 §4。等待本轮整批核验时，明确标注上一轮的登记主候选。不能挑已结算的高分项。
function previousResult(r){
 if(r.info.verified)return ''
 const last=followups.find(p=>p.key===r.previous)
 if(!last?.info.verified||last.info.stop)return ''
 const [e,j,main]=roundMeans(last)
 const item=(name,value)=>`<div><dt>${name}</dt><dd>${value}</dd></div>`
 return `<aside class="last-result" aria-label="上一轮已核验结果" data-source="${safe(last.key)}">
   ${treeSummary(last.info,last.design[2][0],main.k)}
   <div><span>上一轮已核验</span>${a('pwm/'+last.key,roundName(last)+' →')}</div>
   <dl>${item(safe(main.k)+' · AUC',num(main.auc))}${item(safe(main.k)+' · AP',num(main.ap))}
   ${item('相对 E · ΔAUC',signed(main.auc-e.auc))}${item('相对 J · ΔAUC',signed(main.auc-j.auc))}</dl>
   <p>上一轮主候选 ${safe(main.k)}，训练内三个配对种子的均值。E 为主网，J 为容量参照。两者都是神经网络模型。跨期双树结果仍待验证。</p>
 </aside>`
}
function comparisonRows(r){
 if(!r.info.verified)return ''
 const means=roundMeans(r)
 const pairs=pairedRows(r)
 const ref=means[0].auc
 const scale=Math.max(1e-12,...means.map(v=>Math.abs(v.auc-ref)))
 const chart=means.map(({k,auc,ap})=>{
   const v=auc-ref
   return `<div class="diff-row"><b>${safe(k)}</b><span>${num(auc)}</span>
     <svg class="diff-axis" viewBox="0 0 100 10" preserveAspectRatio="none" aria-hidden="true"><rect class="${v<0?'negative':'positive'}" x="${num(50+50*Math.min(v,0)/scale,4)}" y="3" width="${num(50*Math.abs(v)/scale,4)}" height="4"/><path d="M50 0V10"/></svg>
     <strong>${k==='E'?'参照':signed(v)}</strong><span>${num(ap)}</span></div>`
 }).join('')
 const summary=means.map(({k,desc,size,cost,peak})=>[safe(k),safe(desc),size.toLocaleString('en-US'),num(cost,3),num(peak,3)])
 return treeScorecard(r.info,r.design)+`<article class="paper"><div class="linehead"><h2>与主网 E 相差多少？</h2>${badge('训练内 · 三个种子')}</div>
 <div class="diff-chart"><div class="diff-row diff-key"><b>配置</b><span>AUC</span><span>← 低于 E　｜　高于 E →</span><span>ΔAUC</span><span>AP</span></div>${chart}</div>
 ${sub('各项为固定末轮指标的三种子均值。中线是本轮 E 的 AUC，两侧刻度对称，最长条对应本轮最大绝对差。尚无对强树的跨期判定。')}
 ${details('参数、结算卡时与实测峰值',table(['配置','表示','参数量','三次卡时','峰值 / GiB'],summary))}
 </article><article class="paper"><div class="linehead"><h2>哪些差异在三个种子上都成立？</h2>${badge('两项指标逐对核对')}</div>
 ${table(['配对','指标',...seeds.map(s=>'种子 '+s),'均值','六个差值'],pairs)}
 ${sub('用未舍入值判断方向。正值表示左项更高，零差或异向均不支持一致改善。训练内的同向结果不能替代跨期置信区间。')}</article>`
}
function followPage(r,view='pwm'){
 const {info,design,key,number,release}=r
 const {progress,record}=trainingPanels(info,design,roundName(r),roundState(r))
 const heading=view==='timeline'?info.rows.length+' 项逐次记录':view==='decisions'?'这一轮如何取舍？':r.question
 const head=(view==='pwm'?'':selectSeries(view,key))+backToRoutes('用户状态演化模型',number)+
    intro('Yambda 5B   /   契约 '+r.contract+'   /   '+roundName(r),heading,safe(r.summary),roundBadge(r))
 const links=`<div class="links pilot-links">${roundLinks(r)}${a('pwm/'+r.previous,'上一轮')}${a('pwm/agenda','研究方向')}${a('pwm/baseline-guide','强树与神经网络对照')}${lookupRound('axis')?a('pwm/transformer','图解注意力'):''}</div>`
 const rules=`<article class="paper bridge-plan"><h2>为何做这一轮</h2><p>${safe(r.prior)}</p>
 <div class="bridge-notes">${r.criteria.map(([h,b],i)=>`<section><h3>0${i+1}　${safe(h)}</h3><p>${safe(b)}</p></section>`).join('')}</div></article>`
 const source=`<article class="paper pilot-method"><h2>可追溯的训练证据</h2>
 <p>只用第 11、13、15、17、19 周为截止点的五个训练窗。第 19 周留出人群不参与拟合参数或统计。每个模型取固定第 10 轮的指标，未查询测试集或锁定集。</p>
 ${sub('任务图摘要')}${code(info.study)}<div class="links">${ext(repo+'/commit/'+release,'运行版本 '+release.slice(0,7))}${ext(repo+'/blob/'+release+'/doc/pwm/'+key+'.md','预登记方案')}</div></article>`
 if(view==='timeline')return head+links+record+source
 if(view==='decisions')return head+links+pathCallout(key)+rules+(comparisonRows(r)||progress)+source
 return head+links+pathCallout(key)+(info.verified?comparisonRows(r)+progress:previousResult(r)+progress)+rules+source
}

// 04 §4。固定每轮登记时的主候选，避免把事后挑出的最高分串成一条虚假的提升曲线。
function primaryRounds(){
 return [
   ['bridge','2 · 跨周传递','M','pwm_bridge_mean',bridgeInfo],
   ['grouping','3 · 字段分组','G','pwm_balanced_mean',groupingInfo],
   ...followups.map((r,i)=>[r.key,(i+4)+' · '+r.title,r.design[2][1],r.design[2][0],r.info])
 ]
}

// 04 §4。只展示原始精度下逐种子差值的方向。任何一项持平都不能记为同时提高。
function seriesResult(){
 const verified=primaryRounds().filter(([, , , ,run])=>run?.verified&&!run.stop)
 const version=roundContract(verified.at(-1)?.[0])
 const complete=verified.filter(([key])=>roundContract(key)===version)
 if(!complete.length)return ''
 const [key,title,tag,arm,run]=complete.at(-1)
 const values=(info,name,field)=>seeds.map(seed=>info.rows.find(row=>row.seed===seed&&row.arm===name)[field])
 const diff=(left,right)=>left.map((v,i)=>v-right[i])
 const mean=xs=>xs.reduce((a,b)=>a+b,0)/xs.length
 const higher=complete.filter(([, , ,candidate,info])=>['val_auc','val_ap'].every(field=>
   diff(values(info,candidate,field),values(info,'joint_E',field)).every(d=>d>0)
 )).length
 const auc=values(run,arm,'val_auc')
 const against=ref=>signed(mean(diff(auc,values(run,ref,'val_auc'))))
 const item=(label,v)=>`<div><dt>${label}</dt><dd>${v}</dd></div>`
 return `<aside class="last-result series-result" aria-label="最近一轮主候选" data-source="${safe(key)}">
   ${treeSummary(run,arm,tag)}
   <div><span>最近核验 · 训练内留出</span>${a('pwm/'+key,title+' →')}</div>
   <dl>${item(safe(tag)+' · AUC',num(mean(auc)))}${item(safe(tag)+' · AP',num(mean(values(run,arm,'val_ap'))))}
   ${item('相对 E · ΔAUC',against('joint_E'))}${item('相对 J · ΔAUC',against('joint_J'))}</dl>
   <p>契约 ${version} 已核验 ${complete.length} 轮。${higher?'有 '+higher+' 个':'尚无'}预登记主候选在三个种子的 AUC 和 AP 上都超过主网 E。各轮共用同一留出人群。E 和容量参照 J 都是神经网络模型，本路线尚未与强树做跨期比较。</p>
 </aside>`
}

// 04 §4。事后检查控制组有没有被主候选表遗漏。按配置名核对重复，不挑选新的主候选。
function allArms(){
 const seen=new Map(),groups=new Map()
 for(const [,,,,run] of primaryRounds().filter(([name])=>roundContract(name)==='1.5')){
   if(!run?.verified||run.stop)continue
   const refs=new Map(run.rows.filter(r=>r.arm==='joint_E'||r.arm==='joint_J').map(r=>[r.arm+r.seed,r]))
   for(const row of run.rows){
     const id=JSON.stringify([row.arm,row.seed])
     const proof=JSON.stringify([row.val_auc,row.val_ap,row.parameters,row.expected_steps])
     if(seen.has(id)){
       if(seen.get(id)!==proof)return sub('同名同种子或配对参照的回传有差异。暂停跨轮去重，请按轮查看原始结果。')
       continue
     }
     seen.set(id,proof)
     if(!row.arm.startsWith('pwm_'))continue
     const pair=['joint_E','joint_J'].map(k=>refs.get(k+row.seed))
     if(!groups.has(row.arm))groups.set(row.arm,[])
     groups.get(row.arm).push(pair.map(r=>[row.val_auc-r.val_auc,row.val_ap-r.val_ap]))
   }
 }
 if(!groups.size)return ''
 const rows=['主网 E','容量参照 J'].map((title,i)=>{
   const pairs=[...groups.values()].map(group=>group.map(seed=>seed[i]))
   const higher=k=>pairs.filter(d=>d.reduce((v,p)=>v+p[k],0)>0).length
   return [title,higher(0),higher(1),pairs.flat().filter(d=>d[0]>0).length+' / '+groups.size*seeds.length,
     pairs.filter(d=>d.flat().every(v=>v<0)).length]
 })
 return details('把消融也算上，有多少配置超过了对照？',
   sub('契约 1.5 已核验轮次共有 '+groups.size+' 个状态模型配置名。在同批同种子内配对，重复的配置名与种子只计一次。两列均值按配置计数，逐种子一列按配对计数。最后一列要求三个种子的 AUC 和 AP 全部低于该对照。')+
   table(['对照','平均 AUC 较高','平均 AP 较高','逐种子 AUC 较高','六项均低'],rows,'all-arms')+
   sub('这是对同一训练内留出的补充描述。旁支不替换预登记主候选，也不增加独立样本。'))
}

// 04 §4：每个点只用同批、同一种子、相同指标的两个已核验回传。不给未完成的轮次补零。
function pairedTrailRows(metric,ref){
 if(!['val_auc','val_ap'].includes(metric)||!['joint_E','joint_J'].includes(ref))return []
 const rows=[]
 for(const [key,title,tag,arm,run] of primaryRounds().filter(([name])=>roundContract(name)==='1.5')){
   if(!run?.verified||run.stop)continue
   const diff=[]
   for(const seed of seeds){
     const item=run.rows.filter(r=>r.seed===seed&&(r.arm===arm||r.arm===ref))
     const target=item.find(r=>r.arm===arm),base=item.find(r=>r.arm===ref)
     if(item.length!==2||!target||!base||item.some(r=>r.state!=='settled'||r.exit_code!==0||
          !Number.isFinite(r[metric])||r[metric]<0||r[metric]>1)||target.expected_steps!==base.expected_steps)return []
     diff.push(target[metric]-base[metric])
   }
   rows.push({key,title,tag,diff,mean:diff.reduce((a,b)=>a+b,0)/diff.length})
 }
 return rows
}

function pairedTrailPlot(metric,ref){
 const rows=pairedTrailRows(metric,ref)
 if(!rows.length)return sub('未取得可核对的完整配对。')
 const what=metric==='val_auc'?'AUC':'AP',who=ref==='joint_E'?'主网 E':'容量参照 J'
 const extent=Math.max(1e-6,...rows.flatMap(r=>r.diff.map(t=>Math.abs(t))))
 const x=v=>(100+94*v/extent).toFixed(4)
 const items=rows.map(({key,title,tag,diff,mean})=>{
   const description=seeds.map((s,j)=>s+'　'+signed(diff[j])).join('　')
   const points=diff.map((v,j)=>`<line class="tick-${j}" x1="${x(v)}" x2="${x(v)}" y1="${6+9*j}" y2="${6.05+9*j}"/>`).join('')
   return `<li><div class="trail-key">${a('pwm/'+key,title)}<b>${safe(tag)}</b></div>
     <svg viewBox="0 0 200 30" preserveAspectRatio="none" aria-hidden="true">
       <line class="trail-zero" x1="100" x2="100" y1="0" y2="30"/>
       <line class="trail-mean" x1="${x(mean)}" x2="${x(mean)}" y1="2" y2="28"/>${points}
     </svg>
     <strong>${signed(mean)}</strong><span>${description}</span></li>`
 }).join('')
 return `<p class="trail-heading">主候选相对${who} · Δ${what} · ${rows.length} 轮</p>
 <div class="trail-scale"><b>轮次与配方</b><span><i>${signed(-extent)}</i><i>0</i><i>${signed(extent)}</i></span><b>配对均值</b></div>
 <ol>${items}</ol>`
}
function pairedTrail(){
 if(!primaryRounds().some(r=>r[4]?.verified&&!r[4].stop))return ''
 const choices=(id,label,options)=>`<div role="group" aria-label="${label}">${options.map(([key,value],i)=>`<button type="button" data-trail="${id}" value="${key}" aria-pressed="${i===0}" aria-controls="paired-trail">${value}</button>`).join('')}</div>`
 return details('三个种子的结果一致吗？比较每轮主候选',`
   <section class="paired-trail">
   <div class="trail-buttons">${choices('metric','指标',[['val_auc','AUC'],['val_ap','AP']])}
   ${choices('reference','同批参照',[['joint_E','主网 E'],['joint_J','容量参照 J']])}</div>
   ${sub('契约 1.5 训练内留出。每行圆点从上到下为种子 17、29、43，深色短线为三对均值。中线为零，左低右高。数值按同一顺序列在每行下方。')}
   <div id="paired-trail" aria-live="polite">${pairedTrailPlot('val_auc','joint_E')}</div>
   ${sub('横轴覆盖所选指标的最大绝对配对差，切换时刻度可能改变。种子间的差异不能当作置信区间。各轮共用留出人群。')}
   </section>`)
}

function evidenceTrail(){
 const lineage=[['yambda','1 · 状态令牌','S','pwm_base',pilotInfo],...primaryRounds()]
 const rows=lineage.map(([key,title,tag,arm,run])=>{
   const closed=run.rows.filter(r=>r.state==='settled'||r.state==='failed')
   const diff=metric=>{
     if(!run.verified)return '—'
     const get=(name,s)=>run.rows.find(r=>r.arm===name&&r.seed===s)?.[metric]
     const values=seeds.map(s=>get(arm,s)-get('joint_E',s))
     return values.every(Number.isFinite)?signed(values.reduce((s,v)=>s+v,0)/values.length):'—'
   }
   const cost=closed.reduce((n,r)=>n+r.card_hours,0)
   const status=run.stop?'已停止':run.verified?'已核验':'核验前'
   const gain=treeDifferences(run,arm)
   return [a('pwm/'+key,title)+' · '+roundContract(key),safe(tag),closed.length+' / '+run.rows.length+' · '+status,
     gain?signed(treeMean(gain)):'—',diff('val_auc'),diff('val_ap'),num(cost,2)]
 })
 return `<section class="paper round-evidence">
  <div class="linehead"><h2>各轮主候选对 GBDT 的差值</h2>${badge('训练内 · 三个配对种子')}</div>
  ${table(['实验','候选','结算','对树 ΔAUC','对 E ΔAUC','对 E ΔAP','卡时'],rows,'primary-list')}
  ${sub('每轮主候选与主网 E 的距离列在强树对照后。正值表示候选高于相应参照。横线表示未核验或缺少可配对的证据。卡时只计已结算项。')}
  ${sub('各轮复用同一训练内留出人群，不能合并为更多独立样本。这里没有跨期强树比较，尚不能判断是否达到 +0.200 AUC 的目标。')}
 </section>`
}

// 04 §4。每个问题都标明反例。实验进展仍只取执行服务核对过的快照。
const survey='https://github.com/risogorrindo634-commits/AIResearch/blob/1b7dca7eb805c935cd0eae8cbd74213585c6f9af/recsys/'
const studies=[
 ['近期变化','一周的突降，还是四周的趋势？','算子已检验',
  '同样的活跃水平可能对应相反的轨迹。给同一网络看相邻两段历史，分别提供两段均值、差值或有界差。用一周对照四周。',
  '四周差分若不能稳定优于同容量的水平输入，就停止把改善归给差分。',
  '5 种时间表示已通过昇腾人工输入检查。真实训练要先按第三轮结果固定分组。',
  'case-studies/spotify/README.md#L601-L604','Spotify · 多尺度用户表示'],
 ['数值编码','当大多数值都为零，分段还够用吗？','人工反例',
  '用相同的八段编码比较分位点、固定刻度和按列回退，再用标量投影检查额外计算是否值得。',
  '若稀疏列回退没有同时改善 AUC 和 AP，就不扩大分段搜索。若投影省时但效果下降，单独记为成本取舍。',
  '在有 98% 零值且非零值连续的人工列上，八段中七段达到宽度下限。均匀连续列没有这个现象。真实列的占比未知。',
  'https://arxiv.org/abs/2203.05556','数值嵌入研究'],
 ['逐列历史','先保留每列的变化，再混合字段？','研究提案',
  '现有网络在每周内先把多列压成组。保留同一历史截止，比较逐列时间摘要在分组之前和之后生成的差异。',
  '若同等容量下先编码单列没有稳定优势，就保留较便宜的路径。',
  '拟与现有因果逐列卷积对照。限定 12 周内可见的输入，不增加业务字段。',
  'https://arxiv.org/abs/2310.06625','iTransformer · 变量历史'],
 ['快慢状态','短期波动能否与长期习惯分离？','研究提案',
  '用不同遗忘速度更新两条因果状态。用相同容量、相同速度的双通道排除参数量带来的收益。',
  '若两种速度不能胜过同速双通道，就停止增加状态数量。',
  '沿用同一个任务头，保持单个端到端神经网络模型。仅把长期和近期行为分开表示。',
  'case-studies/pinterest/README.md#L464-L468','Pinterest · 长短期兴趣'],
 ['历史相似度','这周像不像他以前的某几周？','研究提案',
  '用当周状态查询严格更早的周。比较相似度分布与直接均值，检验重复出现的行为模式是否被均值掩盖。',
  '若相对同尺寸的均值或时距对照缺少一致改善，就停止检索扩展。',
  '只在用户自己的历史上比较，零历史使用显式空状态，不加入其他用户或树信号。',
  'case-studies/alibaba/README.md#L500-L502','阿里 · 历史相似度'],
 ['多期学习','提前学习变化能否改善远期判断？','待工程扩展',
  '从可见历史中的早期位置预测其后若干周，目标均须在任务锚点内。先以无辅助损失的同结构模型为对照。',
  '若打乱未来顺序后效果不变，或控制额外训练步数后收益消失，就放弃该解释。',
  '仅凭下降标签不能分清完全沉默与部分回落。人工反例中，沉默概率 0.20 和 0.10 都能给出 0.30 的下降概率。当前入口未训练这项辅助目标。',
  'case-studies/netflix/README.md#L619-L620','Netflix · 未来窗口'],
 ['组内权重','同组的字段应该同等重要吗？','研究提案',
  '固定语义分组，比较按当前表示调整权重、每列固定偏好，以及只缩放整组的等容量模型。',
  '只有动态权重同时胜过固定权重和整组缩放，才继续检验组内选择。否则不把幅度变化当成选择收益。',
  '十个语义组的宽度从 4 到 196 列。第三轮比较了分组方式，没有单独改变组内权重。',
  'https://arxiv.org/abs/1908.07442','TabNet · 字段选择'],
 ['分组跨周','每个组应该自己挑选历史周吗？','研究提案',
  '原模型在跨周前又把十个组压成一个均值。保持参数量，分别让每组自己挑周、保留本组内容，或同时做两件事。',
  '分组方案要同时提高原模型和同计算量共享方案的 AUC 与 AP。缺少配对支持就不扩大规模。',
  '只对调早期两组的记录，逐周均值不变。这是均值可能丢掉历史对应关系的一个反例，无法推断真实收益。',
  'https://arxiv.org/abs/1912.12180','轴向注意力 · 分维度计算'],
 ['分组投影','各组使用相同通道，会掩盖组间差异吗？','人工反例',
  '十个语义组各有八维表示。保持相同投影权重，按组改变输出通道的顺序，区分内容和偏置的贡献。',
  '正向与反向重排都应稳定超过原配方和统一重排。若依赖一个特定顺序，就停止按组重排。',
  '人工构造的线性投影在组均值上可从 8 个独立方向增至 64 个。仅限这一步，不代表整网容量或真实收益。',
  'https://arxiv.org/pdf/2106.11959#page=9','FT-Transformer · 特征偏置消融'],
 ['个人基准','同样的变化，对稳定用户和波动用户意味着什么？','人工反例',
  '用过去四周估计个人水平和波动。分别测试减去个人均值、按波动缩放、两者同时使用和两者都不做。原网络仍能看到当期水平。',
  '同时校正须在三个配对种子的 AUC、AP 上都超过各单独校正、同容量未校正、相邻周水平及原配方。未获支持就不继续调整个人窗口。',
  '两段人工历史的均值、上周值和当期值都一样。按波动缩放后，同一次上升的编码可以从 0.667 变为 0.536。这是特征值，不能当成 AUC。',
  'https://github.com/ts-kim/RevIN','RevIN · 逐序列归一化'],
 ['近四周次序','同一列的旧值相同，出现的先后有用吗？','人工反例',
  '当周固定，只给新路径看此前三周。保留顺序和按列内数值排序互为对照。另列只保留均值的模型，检查历史值分布的作用。',
  '在组交互前和状态读出前分别比较。只有两处都在三个种子的 AUC 和 AP 上胜过各自的排序对照，才支持保留这条路径里的顺序。',
  '穷举四种符号组成的 256 段人工历史。当前缺席时不增加消息，按时间读可区分 193 种编码，旧值排序后为 61 种。这里只检查表示能力。',
  'applications/telecom-lessons-from-ten-companies.md#L419-L426','AIResearch · 顺序与长度 X1'],
 ['有效次数读出','主网的优势有多少来自任务读出？','历史证据',
  '同一状态模型接回主网的有效次数分支，输入仍为原有列。分别屏蔽总量与变化、其他统计或全部数值，再检验每四周内的先后次序。',
  '完整读出必须在三个种子的 AUC、AP 上都超过置零分支与原模型，且没有全面落后 J。只适用于该任务，不作为通用能力。',
  '旧五窗实验移除该分支后，关闭和开启 EMA 时 AUC 分别下降 0.002461、0.002346。两组的 AP 同降。旧实验批量和骨干不同，不能直接推算本轮收益。',
  'https://risogorrindo634-commits.github.io/panel-lab/#lineage/H02','旧实验 H02 · 六组配对'],
 ['历史通路','逐列卷积已读历史，还需要学会选周吗？','研究提案',
  '独立切换列卷积的历史输入，再对照按内容选周、前缀等权和仅当周消息。读出端仍能看整段历史。',
  '等权消息必须在三个种子的 AUC、AP 上都超过学习权重与仅本周的参照，且不全面落后 J。两种卷积设置结论相反时，各自报告。',
  '第二轮把时间注意力限制到同一周，仍然观察到组均值的相对改善。逐列卷积当时仍能读到以前的周。',
  'https://aclanthology.org/P18-1166/','ACL · 前缀平均'],
 ['跨周差分','注意力能同时保留长期水平和短期突变吗？','人工反例',
  '四头中的两头保留完整历史。另两头在最近四周和更早的周内分别归一化，再作半差。与均值、段内等权、分散四周对照。',
  '学习权重的差分头必须在三个种子的 AUC 和 AP 上都超过分段均值、固定等权差分和上一轮保留项，且未全面落后 J。',
  '注意力打分相同时，八周都取 1 和前四周取 2、后四周取 0 的均值相同。半差分别为 0 与 −1。这只说明算子能区分两条序列。',
  'https://arxiv.org/abs/2410.05258','Differential Transformer'],
 ['二次交互','看过历史后，各组需要重新判断当周哪些字段重要吗？','研究提案',
  '把同一个 Transformer 块执行两遍。第二次同期注意力可以更新查询键、值或两者。另用每一组相同的平均改变量做对照。',
  '更新两者的主候选须在三个种子的 AUC 和 AP 上超过原方案、同样计算两次但注意力仍用原始输入的对照、共享改变量的对照，且不全面落后 J。',
  '第十轮只有一个分解块，同期交互发生在跨周传递之前。再做一次允许用前一次的输出重新计算注意力，主体乘加翻倍，参数量不变。',
  'https://arxiv.org/abs/1807.03819','Universal Transformers'],
 ['总量与周变化','已知有效播放总量，相邻两周的变化还能增加信息吗？','配对提案',
  '把计数总量读出和一周变化投影交叉。用相同参数量的两周水平投影，区分显式做差和多一条输入路径。六个状态模型都保留同一层因果 Transformer。',
  '组合 VD 的 AUC 对训练内强树须三次均提高。相对总量 AV、单周差分 D1、等参数两周水平组合 VA，三个种子的 AUC 和 AP 都提高才继续。否则保留 AV 作为本支复核参照。',
  '第 11 轮 AV 对基础结构 N 的平均 ΔAUC 为 +0.001162。第 4 轮 D1 对 N 为 +0.000781，但 D1 对两周水平 A1 的 AUC 和 AP 方向不一致。单项差值不能相加预测组合收益。',
  'https://github.com/risogorrindo634-commits/panel-lab/blob/dd085e5b1a3f61c8a2ae527f82009dc3ea2d3bd7/doc/pwm/yambda-11.md','计数消融与训练内强树'],
 ['逐列投影','每个字段直接送进 Transformer，应该发给哪个组？','配对提案',
  '为每列学习一条独立的投影方向。把增量加到原组令牌，与广播组均值、循环错位配对。再用偏离幅度替代带方向的数值，观察符号是否重要。',
  '原组方案 ZL 的 AUC 须逐种子超过同口径训练内 GBDT，AUC 和 AP 还须逐种子超过原模型、广播 ZG 和错位 ZR，才保留原组方案。',
  '第 11 轮 AV 在三个种子上都领先训练内强树，却都落后神经网络模型 J。J 的输入能按列直接投影，AV 先将组内数值压到共享的八个通道。其他机制也不同，不能用这次整网比较解释差距。',
  'https://github.com/risogorrindo634-commits/panel-lab/blob/dd085e5b1a3f61c8a2ae527f82009dc3ea2d3bd7/model/pwm.py#L249','原组投影与分解式注意力'],
 ['个人平均状态','总量已知，跨周层还需要传递平均状态吗？','结构提案',
  '固定总量读出 AV。时间层按内容选择用户过去的周，再减去同一前缀内各周的平均值。对照只选当周、等权和改减当周，全部沿用相同的 Transformer 与读出。',
  'HC 对训练内 GBDT 的 AUC 要三次提高，对 AV、当期偏差 HD 和只看当期 HI 的 AUC 和 AP 都要逐种子提高。若两项指标又都三次低于 J，仍保留 AV。',
  '第 12 轮没有总量读出，等权和学习权重都没有一致优势。这里考察已经给出总量时，去掉平均水平能否帮助识别异常周。只研究一套可训练权重减一套固定权重。',
  'https://arxiv.org/pdf/2306.17759#page=8','Shaped Transformer · 式 9'],
 ['个人减半线','最近收听次数的一半，在个人历史中算高还是低？','读出提案',
  '比较当前已知减半线与更早八周里五个四周窗口的总量。交叉检验减半线和原水平，只看方向或保留偏离幅度。另查整数等号是否有影响。缺席位置单独标注。',
  'MH 的训练内 AUC 要三次高于 GBDT。还须在三个种子的 AUC 和 AP 上超过 AV、按原水平比较的 MF 和只看方向的 BH，且不能全面落后 J。',
  '第 11 轮明确给出总量及变化有所帮助，但再加入完整的周内分布反而退步。五个历史窗口互相重叠，不能当成五条独立监督。读出只使用截至锚点的原有计数。',
  'https://github.com/risogorrindo634-commits/panel-lab/blob/235b8b4243bd20f676940098afb5b8c42d63b38e/contracts/04_research_contract.md#2-纯单网与任务','主任务的严格减半定义']
]
// 04 §4。前两批由早期专页展示。与后续的登记清单合并，复用逐种子配对，不按最高分筛选。
const initialPairs={"bridge":[["M","S"],["Lm","Ls"],["M","S","Lm","Ls"],["M","Lm"],["S","Ls"],["R","S"],["B","M"],["B","R"],["N","B"]],"grouping":[["G","N"],["G","U"],["N","U"]]}
// 04 §4。同一轮内读取两份原配方的三对末轮指标。明确选中的轮次未齐时不能回退到上一次。
function referenceSeeds(info){
 if(!info?.verified||info.stop)return null
 const pair=seeds.map(seed=>['joint_E','joint_J'].map(arm=>{
   const found=info.rows.filter(r=>r.arm===arm&&r.seed===seed)
   if(found.length!==1)return null
   const row=found[0]
   if(row.state!=='settled'||row.exit_code!==0||row.expected_steps!==31040||
      row.parameters!==(arm==='joint_E'?138197:104577)||
      ![row.val_auc,row.val_ap].every(x=>Number.isFinite(x)&&x>=0&&x<=1))return null
   return row
 }))
 if(pair.flat().includes(null))return null
 return pair.map(([e,j])=>[e.val_auc,j.val_auc,e.val_auc-j.val_auc,e.val_ap,j.val_ap,e.val_ap-j.val_ap])
}

function referencePanel(choice){
 const rounds=primaryRounds().filter(([, , , ,info])=>info?.verified&&!info.stop)
 const selected=choice?rounds.find(([k])=>k===choice):rounds.at(-1)
 const picker=rounds.length?pick('reference-picker','已核验轮次',
   [['','最近核验'],...rounds.map(([k,t])=>[k,t])],selected&&choice||''):''
 const back=a('pwm/baseline-guide','最近核验 →')
 if(!selected)return tip('这个轮次还没有完整的核验结果','仅展示本轮已核验的回传。'+(rounds.length?back:''))
 const [key,name,,,info]=selected,values=referenceSeeds(info)
 if(!values)return tip('基准记录需要核对',safe(name)+' 的种子配对、参数量、训练步数或回传与固定方案不符。')
 const average=values[0].map((_,i)=>values.reduce((s,row)=>s+row[i],0)/values.length)
 const rows=[average,...values].map((vs,i)=>[i?'种子 '+seeds[i-1]:'三种子平均',
   ...vs.map((value,j)=>(j+1)%3?safe(num(value)):safe(signed(value)))])
 return `<section class="paper reference-round" data-reference="${safe(key)}">
   <div class="linehead"><h2>${safe(name)} · 契约 ${roundContract(key)}</h2>${picker}</div>
   ${sub('Yambda 5B · 第 19 周训练内留出 · 110,258 人。差值为同种子 E 减 J，按原始精度计算后显示六位小数。')}
   ${table(['配对','E · AUC','J · AUC','ΔAUC','E · AP','J · AP','ΔAP'],rows,'reference-table')}
   ${sub('每项都从头训练 10 轮，共 31,040 步。平均的是三次指标。复用同一留出，不能把复训当作新增的独立样本。')}
   <div class="links">${a('pwm/'+key,'看同轮状态模型')}${a('timeline/'+key,'核对训练记录与卡时')}</div>
 </section>`
}

function referencePage(choice){
 const first=repo+'/blob/154cf243e79f1d9e0cc0a38f093786bc0bdc8007/'
 const fixed=repo+'/blob/2c49e5bdeaf9738d1b7e34b9679bc3fc2b0fb668/M9-START.md#L174'
 const current=repo+'/blob/dbb7886d1a3d050f3fe9346e02aeb8c2435f4cc9/'
 return `${backToRoutes('用户状态演化模型','基准说明')}
  ${intro('Yambda 5B   /   训练内比较','强树怎么选？神经网络基准 E 和 J 从哪来？','挑战衡量单个神经网络领先强树多少。E 和 J 是辅助对照，用来检查改动能否超过已有神经网络。')}
  <div class="links pilot-links">${a('pwm/agenda','研究方向与全部结果')}${a('pwm','当前实验')}</div>
  ${treeReference()}
  ${referencePanel(choice)}
  <section class="paper reference-story">
   <h2>为什么选这两个对照</h2>
   <p>项目在 M8 建立了这一对配方。M9 启动时预先指定 E 为主候选、J 为只改一个因素的对照。状态模型研究随后沿用了这两个参照。每次先核对原配方摘要，再统一采用同一分片读取顺序。</p>
   <dl>
    <div><dt>E · 主网</dt><dd>138,197 个参数。在 J 的基础上增加四个同网专家，根据近期有效播放量、规律性和变化学习分配权重。所有专家一起训练，共用一个预测头。</dd></div>
    <div><dt>J · 容量参照</dt><dd>104,577 个参数。关闭专家路由，保留原来的逐周投影和计数读出。组均值模型 N 有 104,697 个参数。参数量接近，但编码与读出路径仍有差别。</dd></div>
   </dl>
   <div class="links">${ext(first+'YAMBDA.md#L71-L72','M8 配方来源')}${ext(fixed,'M9 预先指定')}${ext(first+'recipes/joint_E.json','E 配方')}${ext(first+'recipes/joint_J.json','J 配方')}${ext(current+'rsi/pwm_pilot.py#L9-L12','原配方摘要')}</div>
   <h2>为什么这条计数分支值得单独检验</h2>
   <p>过去四周有效播放 H 至少 20 次，未来四周有效播放 F 满足 2F &lt; H 才是正例。历史总量直接决定了未来次数的分界线。E、J 将每周 346 列做线性和折线投影，还单独把过去 12 周的有效次数汇总成 36 项统计，送到任务头。</p>
   <p>组均值模型 N 的原始输入也有这些计数。它需要从逐列编码、分组和周状态中恢复相关信息。比较整个网络只能看到最终差距。要归因给计数读出，还要在同一骨干里比较完整分支、无输入分支和原模型。</p>
   <div class="links">${ext(current+'model/activity.py','计数统计')}${ext(current+'model/joint.py#L34-L69','专家路由')}${ext(current+'rsi/first_round.py#L30-L44','最小消融核对')}</div>
   <h2>与强树挑战的关系</h2>
   <p>五个训练窗截至第 11、13、15、17、19 周。留出用户不进入训练与统计拟合。这些分数供开发选优。正式挑战另需对冻结强树和同输入强树在每个判定期及独立锁定期分别严格领先 0.200 以上 AUC，并满足其余要求。</p>
   <div class="links">${ext(current+'contracts/04_research_contract.md#L9-L13','挑战判据')}${a('round','查看跨期研究')}</div>
  </section>`
}

function mechanismPairs(){
 const earlier=[
   {key:'bridge',title:'跨周传递',info:bridgeInfo,design:bridgeDesign.slice(2).map(([arm,title])=>[arm,title.split(' · ')[0],title])},
   {key:'grouping',title:'字段分组',info:groupingInfo,design:groupingDesign.slice(2).map(([arm,title])=>[arm,title.split(' · ')[0],title])}
 ]
 const out=[]
 for(const [i,round] of [...earlier,...followups].entries()){
   if(!round.info?.verified||round.info.stop)continue
   if(roundContract(round.key)!=='1.5')continue
   const contrasts=(i<2?initialPairs[round.key]:round.contrasts).filter(p=>p.every(k=>k!=='E'&&k!=='J'))
   const rows=pairedRows({...round,contrasts})
   const descriptions=new Map(round.design.map(([,k,d])=>[k,i<2?d:k+' · '+d]))
   for(let j=0;j<rows.length;j+=2){
     const [label,,,,,auc,direction]=rows[j],ap=rows[j+1][5]
     const notes=contrasts[j/2].map(k=>descriptions.get(k))
     out.push({key:round.key,title:(i+2)+' · '+round.title,label,direction,auc,ap,notes})
   }
 }
 return out
}

function mechanismGuide(){
 const items=mechanismPairs()
 if(!items.length)return ''
 const up=items.filter(v=>v.direction==='全部提高').length
 const down=items.filter(v=>v.direction==='全部降低').length
 const visible=items.filter(v=>v.direction!=='方向未一致').map(v=>[
   a('pwm/'+v.key,v.title)+v.notes.map(note=>'<small>'+safe(note)+'</small>').join(''),
   v.label,badge(v.direction,v.direction==='全部提高'?'good':'bad'),v.auc,v.ap
 ])
 return details('哪些局部改变有一致方向？'+up+' 项提高，'+down+' 项降低',
   sub('契约 1.5 已核验轮次中，去掉与 E、J 的整网比较，保留 '+items.length+' 个内部对照，含交互项。左项减右项。下表只列 AUC、AP 在三个配对种子都严格同向的比较。其余 '+(items.length-up-down)+' 项方向混合或持平。')+
   (visible.length?table(['实验','配对','三种子双指标','平均 ΔAUC','平均 ΔAP'],visible,'mechanism-pairs'):'')+
   sub('点击轮次核对配方与背景。各对照共用同一训练内留出，部分还共用模型。方向一致不代表统计显著，也不能据此更换预登记主候选。'))
}

function agendaLink(){
 return groupingInfo?`<div class="agenda-link">${a('pwm/agenda','研究方向与停止条件 →')}${a('pwm/baseline-guide','强树怎么选？神经网络基准 E 和 J 从哪来？')}<span>用户状态演化 · 已完成的检验与后续假设</span></div>`:''
}
// 03 §4.2：不把旧版首轮、跨期试验和未扣费的预留算进当前五窗账。
function currentLedger(){
 const parts=new Map()
 for(const [key,,,,run] of primaryRounds()){
   if(!run)continue
   const version=roundContract(key)
   if(!parts.has(version))parts.set(version,[])
   parts.get(version).push(run)
 }
 return [...parts].reverse().map(([version,runs])=>versionLedger(version,runs)).join('')
}
function versionLedger(version,runs){
 // 04 §4。区分计费训练次数与重复对照。只统计整批核验的配置名，不推断跨版本等价。
 const checked=runs.filter(d=>d.verified&&!d.stop).flatMap(d=>d.rows)
 const seen=new Set(), repeated=checked.filter(row=>{
   const k=JSON.stringify([row.arm,row.seed])
   if(seen.has(k))return true
   seen.add(k)
   return false
 })
 const reuse=checked.length?`<p class="ledger-repeat">已核验的 ${checked.length} 次训练涉及 ${new Set(checked.map(row=>row.arm)).size} 个配置名。按配置名和种子计有 ${seen.size} 种组合，另有 ${repeated.length} 次同名同种子训练，占 ${num(repeated.reduce((n,row)=>n+row.card_hours,0),2)} 卡时。同名不能证明配方相同。按实际结算计费。</p>`:''
 const closed=runs.flatMap(d=>d.rows).filter(x=>x.state==='settled'||x.state==='failed')
 const totals=[
   ['已核验整轮',runs.filter(d=>d.verified).length,'轮'],
   ['已结算训练',closed.filter(x=>x.state==='settled').length,'项'],
   ['失败',closed.filter(x=>x.state==='failed').length,'项'],
   ['累计成本',num(closed.reduce((n,x)=>n+x.card_hours,0),2),'卡时']
 ]
 return `<section class="ledger-line" aria-label="契约 ${version} 五窗累计">
  <h2>五窗累计 <small>契约 ${version} · 含配套对照</small></h2>
  <dl>${totals.map(([title,value,unit])=>`<div><dt>${title}</dt><dd><b>${value}</b> ${unit}</dd></div>`).join('')}</dl>
 </section>${reuse}`
}
// 04 §4。展示第十轮实际的注意力连接。标记指同期交互后可直接使用的令牌，不表示相关性或权重大小。
const attentionCases=[
 ['XL','XL · 按组传递','本组分别选择历史周和读取内容，结果送回本组。'],
 ['N','N · 跨周前先求均值','每周先把十个组取均值，在一条序列上选周，结果加回各组。'],
 ['XW','XW · 仅按组选周','每组独立选周。取值时，每周只有一个共享均值。'],
 ['XV','XV · 仅按组取值','用各组均值选周。被选中的周只提供对应组的内容。'],
 ['XS','XS · 重复共享均值','每组都使用相同的均值选周和取值。重复计算时训练的丢弃掩码可以不同。'],
 ['XP','XP · 返回时平均','各组独立选周和取值。消息返回前取平均，所以接收组会收到所有组的贡献。']
]
function temporalMap(mode,week,group){
 const row=attentionCases.find(c=>c[0]===mode)
 if(!row||!Number.isInteger(week)||week<1||week>12||!Number.isInteger(group)||group<1||group>10)return ''
 const keys=['N','XS','XV','XP'].includes(mode), values=['N','XS','XW','XP'].includes(mode)
 const labels=['无直接连接','仅键','仅值','键与值','未来屏蔽']
 const marks=['·','K','V','◆','×']
 const range=n=>Array.from({length:n},(_,i)=>i+1)
 const label=(v,on)=>'<span class="'+(on?'map-active':'')+'">'+v+'</span>'
 const weekLabels=range(12).map(i=>label(i,i===week)).join('')
 const grid=range(10).map(g=>label('G'+g,g===group)+range(12).map(t=>{
   const j=t>week?4:Number(keys||group===g)+2*Number(values||group===g)
   return '<i class="conn-'+j+'">'+marks[j]+'</i>'
 }).join('')).join('')
 const legend=[3,...(!keys&&!values?[0]:keys!==values?[keys?1:2]:[]),4].map(j=>'<span><i class="conn-'+j+'">'+marks[j]+'</i>'+labels[j]+'</span>').join('')
 const all=range(10).map(g=>'<b class="'+(g===group?'reading':'')+'">G'+g+'</b>').join('')
 const sources=k=>(k?10:1)*week
 return `<div class="map-heading"><h3>① 同周交互</h3><span>第 ${week} 周 · 10 组相互可见</span></div>
   <div class="same-week" aria-hidden="true">${all}</div>
   <div class="map-heading"><h3>② 跨周消息</h3><span>${mode} · 第 ${week} 周 → G${group}</span></div>
   <div class="attention-map" aria-hidden="true"><span>周</span>${weekLabels}${grid}</div>
   <div class="map-legend">${legend}</div>
   <p class="map-answer" aria-live="polite"><strong>${mode}　</strong>${row[2]}选中的 G${group} 可用前 ${week} 周。参与构造键的组令牌有 ${sources(keys)} 个，参与构造值的有 ${sources(values)} 个。</p>`
}
// 04 §4：成绩只来自第十轮的同种子末轮回传。周次与接收组只控制连接图。
function attentionResults(r,mode){
 if(!attentionCases.some(row=>row[0]===mode)||r?.key!=='axis')return ''
 const info=r.info, total=8*seeds.length
 if(!info?.verified||info.stop||info.rows.length!==total||info.queries!==0||info.predictions!==0)return ''
 const arms=Object.fromEntries(r.design.map(([name,label])=>[label,name]))
 const get=label=>seeds.map(s=>{
   const rows=info.rows.filter(x=>x.arm===arms[label]&&x.seed===s)
   const t=rows[0]
   if(rows.length!==1||t.state!=='settled'||t.exit_code!==0||t.expected_steps!==r.steps||
      ![t.val_auc,t.val_ap].every(n=>Number.isFinite(n)&&n>=0&&n<=1))return null
   return t
 })
 const cases=Object.fromEntries([...attentionCases.map(x=>x[0]),'E','J'].map(k=>[k,get(k)]))
 if(Object.values(cases).some(v=>v.includes(null)))return ''
 const rows=roundMeans(r)
 const score=k=>rows.find(x=>x.k===k)
 const diff=(k,j,field='val_auc')=>cases[k].reduce((a,v,i)=>a+(v[field]-cases[j][i][field]),0)/seeds.length
 const xl=score('XL'), base=score('N'), target=score(mode)
 const positive=(a,b)=>cases[a].every((x,i)=>x.val_auc>cases[b][i].val_auc&&x.val_ap>cases[b][i].val_ap)
 const lower=(a,b)=>positive(b,a)
 const gain=positive('XL','N')&&positive('XL','XS')&&!lower('XL','J')
 const decision=gain?'XL 满足本轮保留条件':'XL 未满足保留条件，沿用 N'
 const line=(k,v,small)=>`<div><dt>${k}</dt><dd>${v}</dd><small>${small}</small></div>`
 const selected=mode==='N'?'本轮原结构':mode==='XL'?'预登记主候选':'结构消融'
 return {
   result:`<section class="tx-verdict"><div class="linehead"><span class="kicker">第十轮结果 · 训练内留出</span>${badge(total+' / '+total+' 已核验','good')}</div>
   ${treeSummary(info,arms.XL,'XL')}
   <h2>${decision}</h2>
   <p>XL 的 AUC 为 <b>${num(xl.auc)}</b>，原结构 N 为 <b>${num(base.auc)}</b>。XL 对 N 的配对差为 ${signed(diff('XL','N'))}，对相同计算量的 XS 为 ${signed(diff('XL','XS'))}。</p>
   <div class="links">${a('pwm/axis','核对 8 种配置与逐种子差值 →')}${a('pwm/baseline-guide','主网 E 和参照 J')}</div></section>`,
   metric:`${treeSummary(info,arms[mode],mode)}
     <div class="linehead"><b>${mode} · ${selected}</b><span>第 19 周训练内留出 · 3 个种子</span></div>
     <dl>${line('AUC',num(target.auc),'AP '+num(target.ap))}${line('对主网 E 的 ΔAUC',signed(diff(mode,'E')),'E '+num(score('E').auc))}${line('对参照 J 的 ΔAUC',signed(diff(mode,'J')),'J '+num(score('J').auc))}${line('三次训练卡时',num(target.cost,3),'峰值 '+num(target.peak,3)+' GiB')}</dl>`
 }
}
function attentionMetric(r,mode){
 return attentionResults(r,mode)?.metric||'尚无整批核验的训练内成绩。'
}
function transformerPage(){
 const version=followups.find(r=>r.key==='axis')
 const outcome=attentionResults(version,'XL')
 const doc=repo+'/blob/'+version.release+'/'
 const choices=(n,prefix,suffix='')=>Array.from({length:n},(_,i)=>[i+1,prefix+(i+1)+suffix])
 const experiment=followups.find(r=>r.key==='contrast')
 const detail=experiment?a('pwm/contrast','查看差分实验与结算情况'):a('pwm/agenda','查看研究提案与停止条件')
 return `${backToRoutes('用户状态演化模型','注意力结构')}
 <div class="eyebrow">第十轮　/　分组跨周注意力</div>
 <h1>一个用户的 12 周，模型能看到什么？</h1>
 <p class="lead">XL 先在同一周内交换字段信息，再沿每个组的时间轴选周。选择接收端，查看哪些组能把消息传给它。</p>
 ${outcome?.result||tip('第十轮结果',roundState(version)+'。整批核验后显示成绩。')}
 <div class="links pilot-links">${a('pwm/axis','逐种子记录')}${a('pwm/baseline-guide','固定基准')}${a('pwm/agenda','研究方向')}${ext(doc+'model/pwm.py#L400-L524','实现')}</div>
 <div class="tx-flow">${[['01','输入','12 周 × 346 列','8 段分位数编码，每列 8 维'],['02','逐列卷积','1 层 · 核宽 3','仅用本周与更早两周'],['03','双轴 Transformer','1 个块 · 2 套四头注意力','10 个语义组，每组 64 维'],['04','读取用户状态','末周 ＋ 出席周均值','输出四周播放下降风险']].map(([n,k,t,u])=>`<div><small>${n}　${k}</small><b>${t}</b><span>${u}</span></div>`).join('')}</div>
 <section class="paper tx-scope">
   <div class="map-controls">
   ${pick('tx-mode','实验配置',attentionCases,'XL')}
   ${pick('tx-week','窗口内周次',choices(12,'第 ',' 周'),8)}
   ${pick('tx-group','接收组',choices(10,'G'),4)}
   </div>
   <div class="tx-results" id="tx-results" aria-live="polite">${attentionMetric(version,'XL')}</div>
   ${sub('切换实验配置会更新整网成绩。周次和接收组只改变下方连接图。三个种子分别取训练末轮，平均指标。')}
   <div id="tx-view">${temporalMap('XL',8,4)}</div>
   ${sub('图中标记的是跨周层能直接使用的组令牌。同期层已经混合本周各组，查询 Q 与键 K 共同选择历史，V 提供值。G1 到 G10 是组编号。图中没有用户样本或实测权重。')}
 </section>
 <section class="paper tx-note"><span class="kicker">③ 前馈、残差与读出</span>
 <h2>用什么代表这个用户？</h2>
 <p>每个注意力子层带残差。前馈网络把 64 维扩展到 256 维，经 GELU 再回到 64 维。XL 以各组均值表示每周状态，没有单独的 STATE 令牌。将末周向量和按出席标记计算的历史均值拼接，再由任务头输出一个分数。预测锚点前后各四周用于定义目标，模型输入只覆盖截至锚点的历史。</p>
 <p>XL 共 104,697 个参数。同场的主网 E 和参照 J 用数值投影、折线和计数读出，时间 Transformer 层数均为 0。仅 E 有分群专家。与它们比较的是整网。检验跨周路由要同时看 XL 对 N 和 XL 对 XS，以区分重复计算和分组信息。</p>
 <div class="links">${ext(doc+'doc/pwm/axis.md','预登记')}${ext(doc+'model/net.py#L419-L449','任务读出')}${ext(doc+'recipes/joint_E.json','E 配方')}${ext(doc+'recipes/joint_J.json','J 配方')}</div>
 </section>
 <section class="paper tx-note tx-models"><span class="kicker">架构对照 · 只比较计算方式</span>
 <h2>XL、Qwen2 和 Qwen4 怎样使用历史？</h2>
 <div class="tx-model-grid">
 <div><b>XL</b><small>用户状态 · 1 个块 · 宽 64</small>
 <p>先让同周 10 个字段组交换信息，再按组选择历史周。两套注意力各有 4 个头。使用可学习的周位置、LayerNorm 与 GELU，输出一个用户风险分数。</p>
 <div class="links">${ext(doc+'model/pwm.py','模型代码')}${a('pwm/axis','第十轮成绩')}</div></div>
 <div><b>Qwen2-7B</b><small>文本解码 · 28 层 · 宽 3,584</small>
 <p>在词元序列上做因果注意力。28 个查询头共享 4 个键值头。使用旋转位置编码、RMSNorm 和 SwiGLU，逐个预测后续词元。</p>
 <div class="links">${ext('https://arxiv.org/html/2407.10671v4','技术报告')}${ext('https://huggingface.co/Qwen/Qwen2-7B/blob/main/config.json','官方配置')}</div></div>
 <div><b>Qwen4-35B-A3B</b><small>多模态 · 文本骨干 40 层 · 宽 2,048</small>
 <p>每 4 层中，前 3 层用 Gated DeltaNet 更新记忆，第 4 层用稀疏注意力 QSA 回看选中的历史词元。共 10 组。每个词元从 256 个路由专家中选 8 个。</p>
 <div class="links">${ext('https://huggingface.co/blog/qwen4','架构说明')}${ext('https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/main/config.json','官方配置')}</div></div>
 </div>
 <p>这里的 Qwen4 取公开配置的 35B-A3B 版本。两款 Qwen 都没有参加这次 Yambda 训练。对于只有 12 周的面板，值得分开检验持续更新状态和按需回看历史的作用。</p>
 </section>
 <section class="paper tx-note"><span class="kicker">结构假设 · 人工反例</span>
 <h2>平均水平相同，趋势可以相反</h2>
 <p>若八周的注意力打分相同，连续八周取值都为 1，与前四周为 2、后四周为 0 的两段历史，前缀均值都为 1。将最近四周均值减去此前均值再除以二，结果分别是 0 和 −1。</p>
 <p>保留两个头读取完整前缀，另两个头比较上述两段。这个例子只验证最后一步差分算子的表达能力。是否胜过内容加权均值，取决于真实配对结果。</p>
 <div class="links">${detail}${ext('https://arxiv.org/abs/2410.05258','Differential Transformer')}</div>
 </section>`
}
// 04 §4。方法页与路线卡只认本设计对应的执行批，不能借用同窗其他神经网络模型的进度。
function nextAttempt(){
 // 新批已登记、执行快照尚未到达时，不能由上一批的成绩填补空档。
 const spec=systemCatalog?.studies?.findLast(s=>s.design==='next_full'&&s.primary==='pwm_next_full')
 return spec?sysItem(spec.key):null
}
function nextMethods(){
 const item=nextAttempt()
 const prior=item?.spec.time_check_of
 const origin=prior?a('pwm/window-study/'+prior,'末窗的独立结果'):''
 const evidence=item?'<h2>'+safe(windowTitle(item.spec))+'</h2>'+sysQueue(item)+'<div class="links">'+a('pwm/window-study/'+item.spec.key,'核对本批对照与结果')+origin+
    a('system-monitor/'+item.spec.key,'查看训练成本')+'</div>':'<p>尚无本设计的真实执行快照。安装和探针不计作训练。</p>'
 const path=repo+'/blob/1e03fd31ec869f7963dc7b1b5c0268b902e1e471/doc/pwm/'
 return '<section class="paper">'+intro('用户状态演化模型 / NEXT','历史分布预训练',
   '用同一人群的配对实验检验历史学习。合成验证和训练内差值都不能替代跨期判定。')+evidence+
   '<h2>01　预测未来字段能否改善下游任务？</h2>'+
   '<p>在观测窗内用每期的状态预测后续字段和事件，恢复被遮住的数值。用独立任务查询汇总历史。保持模型结构一致，分别比较随机初始化、预训练后微调、微调保留辅助目标。</p>'+
   '<p>合成留出中，随机初始化的损失低于无辅助的预训练对照。小样本不足以认定预训练有效。真实任务仍需在相同用户、截止时间和配对种子下与原神经网络模型、两套强树比较。</p>'+
   '<h2>02　跨期只传状态能否减少计算？</h2>'+
   '<p>同期各槽相互可见。只保留以往有效状态作为跨期信息通道，用受限联合图检查输出与梯度。合成探针发现长窗的注意力分数明显减少，短窗并未同步提速。</p>'+
   '<p>两组昇腾测量都使用合成输入。先测单人六层骨干，再测数值编码到双任务输出。64 期、700 列、每批 4 人时，分解图把单批前反向从约 1.1 秒降至约 0.155 秒。12 期、72 列、每批 32 人时反而稍慢。两种图能看到的历史不同，仍须比较真实任务上的配对成绩。</p>'+
   '<h2>03　历史权重和微调辅助分别贡献多少？</h2>'+
   '<p>Yambda 5B 末窗使用六层块因果骨干。主候选 NX 先预测训练历史内的下两期字段分布并恢复遮蔽字段，再微调和留出推理。该窗没有单独的事件列。</p>'+
   '<p>NI 对 NR 单独检验初始权重。NX 对 NI 分离解冻后的辅助损失。再与旧配方 NJ、主力 E 和工作对照 J 作同批比较。另一个分解注意力方案独立保留。</p>'+
   '<div class="links">'+ext(repo+'/blob/main/doc/pwm/next_transfer.md','六组配对与事前判据')+'</div>'+
   '<div class="links">'+a('process','查看任务计划与实际进度')+ext(repo+'/blob/main/doc/pwm/next_supervised.md','监督对照与反例')+
   ext(path+'next_full.md','机制、反例与实测')+ext(path+'next_full.json','基线配置')+
   ext(repo+'/blob/main/doc/pwm/next-ascend.md','昇腾耗时、显存与数值核对')+
   a('pwm/agenda','查看同路线假设')+a('routes','研究路线')+'</div></section>'
}
function agendaPage(focus){
 const recent=currentRound(),g=recent?.info??groupingInfo
 const count=g.rows.filter(r=>r.state==='settled').length
 const status=['settled','started','reserved','queued','failed']
 const words=['已结算','已启动','已预留','待派发','失败']
 const summarize=status.map((x,i)=>({state:x,label:words[i],n:g.rows.filter(r=>r.state===x).length})).filter(x=>x.n)
 const cells=summarize.map(({state,n})=>('<span class="phase-'+state+'"></span>').repeat(n)).join('')
 const detail=summarize.map(({state,label,n})=>`<span><i class="phase-${state}"></i>${label} ${n}</span>`).join('')
 const active=studies.map(([kind,title,stage,idea,stop,note,url,label],i)=>{
   const path=followups.filter(r=>r.topic===i+1), test=path.at(-1)
   const next=test&&followups.find(r=>r.previous===test.key)
   if(test){
     note=safe(test.summary)
     if(test.info.verified){
       const [auc,ap]=pairedRows(test)
       note=auc[0]+' 的平均 ΔAUC '+auc[5]+'，ΔAP '+ap[5]+'。两项指标的三个配对种子'+auc[6]+'。'
       if(next)note+='<span class="agenda-decision">'+safe(next.prior)+'</span>'
     }
   }
   return `
   <article id="hypothesis-${i+1}" class="paper agenda-item${focus===String(i+1)?' focused':''}" tabindex="-1">
    <header><span class="kicker">${String(i+1).padStart(2,'0')}　${kind}</span>${test?roundBadge(test):badge(stage,i<2?'warn':'')}</header>
    <h2>${title}</h2><p>${idea}</p>
    <dl><dt>现有证据</dt><dd>${note}</dd><dt>停止条件</dt><dd>${stop}</dd></dl>
    <footer>${ext(url.startsWith('https://')?url:survey+url,label)}${path.map(r=>a('pwm/'+r.key,r.number+' · 查看实验 →')).join('')}</footer>
   </article>`}).join('')
 return `${backToRoutes('用户状态演化模型','研究方向')}
  <h1>用户状态演化的研究进展</h1>
  <div class="links">${a('pwm/next-full','NEXT · 历史分布预训练、配对实验和合成验证 →')}</div>
  <p class="lead">目标是每个判定期与独立锁定期相对两种强树的 ΔAUC 都大于 0.200。训练内留出分数只用于开发。</p>
  ${windowTrail()}
  <h2>早期五窗研究</h2>
  ${branchNav()}${seriesResult()}
  <div class="agenda-link">${a('pwm/baseline-guide','强树怎么选？神经网络基准 E 和 J 从哪来？')}${lookupRound('axis')?a('pwm/transformer','图解双轴 Transformer →'):''}<span>查配方来源和三个种子的复训结果</span></div>
  <section class="paper agenda-now"><div class="linehead"><h2>${recent?safe(roundName(recent)):'第三轮 · 字段分组'}</h2>${recent?roundBadge(recent):groupingBadge()}</div>
   <div class="agenda-amount"><strong class="agenda-count">${count} / ${g.rows.length}</strong><span>已结算</span>
   <time datetime="${safe(g.date)}">${routeClock(g)} 北京时间核对</time></div>
   <div class="agenda-meter" aria-hidden="true">${cells}</div><div class="agenda-key">${detail}</div>
   <p>${recent?safe(recent.prior)+' '+safe(recent.summary):'把时间注意力限制在当周后，组均值仍有帮助。这一轮固定网络，检验是否需要保留多个字段组。'}已启动包含读取和准备数据，不能据此推断设备利用率。</p>
   <div class="links">${recent?roundLinks(recent)+a('pwm/'+recent.previous,'上一轮证据'):a('pwm/bridge','第二轮 · 配对证据')+a('pwm/grouping','第三轮 · 分组对照')+a('timeline/grouping','逐项进度')+a('decisions/grouping','如何取舍')}</div>
  </section>
  ${currentLedger()}
  ${evidenceTrail()}
  ${pairedTrail()}
  ${allArms()}
  ${mechanismGuide()}
  <div class="linehead agenda-heading"><h2>研究问题与停止条件</h2>${ext(survey+'rsi-framework/design.md#L106-L113','AIResearch · 实验设计')}</div>
  <section class="agenda-grid" aria-label="候选研究方向">${active}</section>
  <p class="sub">研究目标不变。逐期与独立锁定均须对冻结强树和同输入强树严格领先 0.200 AUC，并满足其余判定条件。训练内留出用于选优，不能证明达标。</p>`
}

const backToRoutes=(area,tag)=>`<div class="crumb">${a('routes','← 研究路线')}<span>/</span>${safe(area)}<span>/</span>${safe(tag)}</div>`
const sequenceName={explore:'Yambda · 训练探索',round:'Yambda · 跨期验证',pwm:'用户状态演化 · 合成验证',pilot:'用户状态演化 · 第一轮',bridge:'用户状态演化 · 第二轮',grouping:'用户状态演化 · 第三轮'}
function selectSeries(tab,current='explore',batchId=null){
 const options=Object.entries(sequenceName).filter(([k])=>(k!=='pilot'||pilotInfo)&&(k!=='bridge'||bridgeInfo)&&(k!=='grouping'||groupingInfo)).map(([k,v])=>[k==='explore'?tab:tab+'/'+k,v])
 options.push(...followups.map(r=>[tab+'/'+r.key,'用户状态演化 · '+roundName(r)]))
 for(const [i] of (monitorData?.batches??[]).entries()){
   const spec=systemCatalog.studies[i]
   options.push([tab+'/window-study/'+spec.key,'窗口复验 · '+windowTitle(spec)])
 }
 const suffix=current==='explore'?(batchId?'/'+batchId:''):'/'+current
 const modes=[['process','任务计划'],['timeline','实验时间线'],['decisions','决策回放']].map(([name,label])=>
   `<a href="#${safe(name==='process'?name:publicPath(name+suffix))}"${tab===name?' aria-current="page"':''}>${label}</a>`).join('')
 return `<div class="area-switch"><div class="process-tabs" role="group" aria-label="研究过程视图">${modes}</div>${tab==='process'?'':pick('series-picker','研究记录',options,current==='explore'?tab:tab+'/'+current)}</div>`
}
const way=(url,name,desc,state='')=>`<a class="way" href="#${publicPath(url)}">
 <span><strong>${safe(name)}</strong>${state}</span><p>${safe(desc)}</p>${arrow}</a>`
const moelink=repo+'/blob/e49c2f1a430d9c055cf28c168d2b11d43a3f95d7/rsi/decide.py'
function routesPage(){
 const currentNext=nextAttempt()
 const s=statusInfo
 return intro('Panel Lab   /   RSI','研究路线','两条建模路线分别检验直接预测的神经网络模型和用户状态演化模型。可预测性诊断单独分析现有数据能给出哪些证据。')+
 `<div class="links fork-nav">${a('routes/map','打开研究路径图 →')}</div>
 <div class="path-grid">
  <article class="paper path-card">
   <header><span class="path-id">01</span>${badge('真实数据 · Yambda 5B','good')}</header>
   <h2>Yambda 神经网络与强树</h2>
   ${routeProgress(false)}
   <div class="ways">
    ${way('home/list','训练探索','在训练数据中留出一批用户，分别检验行为特征、网络结构和训练方法带来的变化。',badge(study.groups.length+' 个问题'))}
    ${way('round','跨期验证','在第 23、27 周末分别预测未来四周。保留两项强树对照，另查专家路由是否有用。',badge(phase(),s.stop?'bad':s.verified?'good':'warn'))}
    ${way('decisions/round','下一步怎样选','用两期的专家路由对照决定先研究哪组多任务网络。',badge('分支规则'))}
   </div>
   ${sub('训练探索和跨期验证各自立项。训练内排名不会改变已经选定的跨期候选。')}
   <div class="links">${a('lineage','并行假设')}${a('timeline/round','验证进度')}${a('decisions','决策回放')}</div>
  </article>
  <article class="paper path-card">
   <header><span class="path-id">02</span>${sysItem()?badge('真实数据 · 契约 '+sysItem().spec.version,'good'):bridgeInfo?badge('真实数据 · 契约 '+(currentRound()?.contract??'1.5'),'good'):pilotInfo?badge('真实数据 · 契约 1.4','good'):badge('合成数据 · 机制验证','warn')}</header>
   <h2>用户状态演化模型 <em>PWM</em></h2>
   ${routeProgress(true)}${agendaLink()}
   ${sysItem()?'<h3>五窗历史和合成验证</h3>':''}
   ${groupingInfo?branchNav():''}
   <div class="ways">
    ${[...followups].reverse().map(r=>way('pwm/'+r.key,roundName(r),r.question,roundBadge(r))).join('')}
    ${groupingInfo?way('pwm/grouping','第三轮 · 字段分组','把 346 列按语义、均衡或单组聚合，用三个配对种子比较。',groupingBadge()):''}
    ${pilotInfo?.verified?way('pwm/bridge','第二轮 · 组均值与跨周传递','拆开同期令牌、消息来源和每周读出，查看五个问题的配对设计。',bridgeBadge()):''}
    ${pilotInfo?way('pwm/yambda','第一轮 · Yambda 五窗训练','三组主比较，四组结构消融。固定 3 个种子，只比较训练内留出。',badge(pilotStatus(),pilotInfo.stop?'bad':pilotInfo.verified?'good':'warn')):''}
    ${way('pwm/next-full','NEXT · 历史分布预训练','同窗比较预训练、随机初始化和解冻辅助。首要问题是历史学习能否改善留出推理。',currentNext?sysState(currentNext.run):badge('待执行快照'))}
    ${way('pwm/bundle','合成对照 · 整体替换','保持训练方法一致，把原有逐列网络换成多组状态模型。在两个合成时期都落后。',badge(pwmDirection(0),'bad'))}
    ${way('pwm/groups','合成对照 · 分组消融','保持参数量一致，比较单组与多组。两期都没有足够证据支持多组更好。',badge(pwmDirection(1)))}
    ${pilotInfo?'':way('decisions/pwm','下一步怎样选','为什么先查末期捷径，再查状态写入？哪项观察能否定这些解释？',badge('待检验'))}
   </div>
   ${sub('五窗训练各轮分别核验。只有训练内结果，尚未做跨期强树比较。')}
   <div class="links">${sysItem()?a('timeline/window-study/'+sysItem().spec.key,'最新批次记录')+a('decisions/window-study/'+sysItem().spec.key,'本批决策'):currentRound()?roundLinks(currentRound()):groupingInfo?a('timeline/grouping','第三轮逐次记录')+a('decisions/grouping','决策规则'):bridgeInfo?a('timeline/bridge','第二轮逐次记录')+a('decisions/bridge','决策规则'):pilotInfo?a('timeline/pilot','逐次记录')+a('decisions/pilot','决策规则'):a('timeline/pwm','执行过程')}${a('pwm/bundle','合成证据')}${a('decisions/pwm','合成回放')}</div>
  </article>
 </div>${questionRoom()}`
}
function runTable(s){
 return table(['序号','阶段','配置','种子','耗时 / 秒','卡时','状态'],s.steps.map((v,i)=>[
 i+1,role(v),code(v.arm),v.seed,num(v.wall_seconds,1),num(v.card_hours),v.exit_code?'退出 '+v.exit_code:'成功']))
}
function stageHistory(series){
 if(lookupRound(series))return followPage(lookupRound(series),'timeline')
 if(series==='grouping'&&groupingInfo)return groupingRun('timeline')
 if(series==='bridge'&&bridgeInfo)return bridgeRun('timeline')
 if(series==='pilot')return pilotPage('timeline')
 const prefix=selectSeries('timeline',series)
 if(series==='round'){
   const s=statusInfo
   return prefix+intro('Yambda 5B   /   跨期验证','跨期验证进行到哪一步？',
    '按实际执行顺序列出已结算任务。选好强树后再训练两个神经网络模型，随后分别在第 23、27 周末预测接下来四周的收听行为。',badge(phase()))+
    `<article class="paper"><div class="linehead"><h2>执行顺序</h2>${a('round','查看验证设计与结果 →')}</div>
     ${sub('核对时间 '+stamp(s.date)+' 北京时间。'+(s.stop?'执行停止，等待核对。':s.pending?'当时在执行 '+role(s.pending)+'，配置 '+code(s.pending.arm)+'，种子 '+s.pending.seed+'。':'已结算 '+s.steps.length+' 项。'))}
     ${s.steps.length?runTable(s):sub('暂无已结算项。')}</article>
     ${sub('公开回执只列每项耗时，不能由此还原精确开工时间。已收到 '+s.comparisons+' / 6 份逐期比较回执。')}`
 }
 const d=pwmData
 return prefix+intro('PWM   /   合成验证','先比较整体，再分解原因',
   '每张实验卡分别训练两种模型，每种跑三个种子。每次训练后，独立预测 A01 和 A02 两个时期。')+
  d.cards.map((c,i)=>{
   const rows=['reference','candidate'].flatMap(arm=>c.costs[arm].map(t=>[
    arm==='candidate'?'多组 PWM':i?'单组 PWM':'smoke',t.seed,t.parameters,num(t.wall,3),...t.inference.map(w=>num(w.wall,3))]))
   return `<article class="paper sequence"><div class="linehead"><h2>${i?'02 · 分组消融':'01 · 整体替换'}</h2>${a(i?'pwm/groups':'pwm/bundle','查看配对结果 →')}</div>
    ${sub(i?'第一张卡两期都没通过，按预案只改分组方式。':'先将原逐列网络整体换成多组状态模型。')}
    ${table(['模型','种子','参数','训练 / 秒','A01 推理 / 秒','A02 推理 / 秒'],rows)}</article>`
  }).join('')+sub('卡片按执行先后展示。卡内并发，表格按模型和种子排列，不能把各行秒数相加当成总时长。'+a('decisions/pwm','回看分支决策 →'))
}
function reasonHistory(series){
 if(lookupRound(series))return followPage(lookupRound(series),'decisions')
 if(series==='grouping'&&groupingInfo)return groupingRun('decisions')
 if(series==='bridge'&&bridgeInfo)return bridgeRun('decisions')
 if(series==='pilot')return pilotPage('decisions')
 const prefix=selectSeries('decisions',series)
 if(series==='round'){
  const s=statusInfo
  const feedback=s.verified?table(['时期','主网','对照','平均 ΔAUC','平均 ΔAP','判定'],s.evidence.filter(r=>r.factor==='moe').map(r=>[
    '第 '+r.week+' 周',code(r.candidate),code(r.reference),code(r.mean_d_auc),code(r.mean_d_ap),safe(r.verdict)])):
    sub(s.stop?'执行已停止，等待核对。':'回传尚未核验完毕，不能提前选择方向。')
  return prefix+intro('Yambda 5B   /   跨期验证','先试专家路由，还是共享头？','两种网络使用同样的数据和种子。主网 E 让不同的专家分担预测，对照 J 使用共享的预测头。')+
   `<article class="paper"><h2>预先写下的选择规则</h2><div class="twos">
    <section><h3>两期都通过</h3><p>先在专家路由下比较 1、4、11 个任务，再看共享头。</p></section>
    <section><h3>两期齐备但未同时通过</h3><p>先在共享头下比较三种任务数，仍保留专家路由的全部对照。这个顺序不能证明共享头更好。</p></section></div>
    ${details('查看第 23、27 周已核验的原始判定',feedback)}
    ${sub('只影响后续研究草案的顺序。两项强树比较独立保留，不调整当前主候选，也不自动启动训练。')}
    <div class="links">${ext(moelink,'查看原选择规则')}${a('round','查看强树对照与进度 →')}</div></article>`
 }
 const c=pwmData.cards
 const show=(i)=>table(['时期','平均 ΔAUC','平均 ΔAP','方向','判定'],c[i].periods.map(v=>[
   safe(v.period),signed(v.judgement.mean_d_auc),signed(v.judgement.mean_d_ap),safe(v.judgement.direction),safe(v.judgement.verdict)]))
 return prefix+intro('PWM   /   合成验证','为什么第二步先查分组？','先读实验前确定的分支规则，展开查看哪些证据改变了研究顺序。')+
 `<article class="paper"><h2>起点 · 完整结构能保留预测信号吗？</h2>
 <div class="twos"><section><h3>整体替换两期都通过</h3><p>保持组数，改用组均值传递和读出。同期令牌也会变化，需进一步拆分。</p></section>
 <section><h3>两期未同时通过</h3><p>保留 STATE 和相同的参数量，只改变分组，查清过早压缩是否损害了效果。</p></section></div>
 ${details('第一步的反馈和分支选择',show(0)+sub('两个时期都更低，进入分组消融。STATE 对照没有触发。'+a('pwm/bundle','核对整体替换 →')))}
 ${details('第二步的反馈和停止依据',show(1)+sub('点估计略高，两期均未通过。按两步上限停止。'+a('pwm/groups','核对分组消融 →')))}
 ${details('事后提出的解释 · 尚未试验','<p>人工轨迹中，改变末期一个无关字段的影响超过连续改变前 11 期信号字段。先只关掉末期捷径（H8），另从原版出发，单独增强组信息写入状态（H7）。各自都要获得双期支持，否则暂缓该解释。</p>'+sub(a('pwm','查看诊断和限制 →')))}
 </article>`
}

function round(){
 const s=statusInfo
 const labels={cpu_train:'强树选参',npu_train:'神经网络训练',npu_predict:'神经网络推理',cpu_predict:'强树推理',judge:'逐期比较'}
 const stages=Object.entries({cpu_train:24,npu_train:6,npu_predict:12,cpu_predict:6,judge:6}).map(([key,max])=>{
    const n=key==='judge'?s.comparisons:done(key)
    const failures=s.steps.filter(t=>t.backend+'_'+t.role===key&&t.exit_code).length
    const now=key==='judge'?s.queries>n:s.pending&&s.pending.backend+'_'+s.pending.role===key
    const state=failures?badge(failures+' 次失败','bad'):n===max?badge('完成','good'):s.stop?badge('已停止','bad'):now?badge('在途','warn'):n?badge('部分结算'):badge('尚无回执')
    return `<div><b>${labels[key]}</b><span class="numeral">${n} / ${max}</span><progress aria-label="${labels[key]}" max="${max}" value="${n}"></progress>${state}</div>`
 }).join('')
 const text=s.stop?'执行已停止，待对账。没有完整结论。':s.verified?roundNote(s)+' '+roundNext(s):s.finish?'已结束，等待整轮回传核验。':
 s.pending?`快照时正在执行${role(s.pending)}，配置 ${code(s.pending.arm)}，种子 ${s.pending.seed}。`:'等待下一份回执。'
 const symbols={moe:'专家消融',same_input:'同输入强树',frozen:'冻结强树'}
 const evidence=s.verified?table(['判定窗','问题','主网 / 对照','平均 ΔAUC','平均 ΔAP','判定','方向'],s.evidence.map(r=>[
  'W'+r.week,symbols[r.factor],code(r.candidate+' / '+r.reference),code(r.mean_d_auc),code(r.mean_d_ap),safe(r.verdict),safe(r.direction)]))+
  sub('原样引用评测反馈的种子平均差和逐期判定。判定通过也不代表已满足严格的 0.200 挑战和独立锁定要求。'):
  tip('尚无完整、已核验的逐期结论',`已收集 ${s.comparisons} / 6 份比较回执。缺失的结果留空。训练内验证分数不能填入这里。`)
 return backToRoutes('Yambda 神经网络与强树','跨期验证')+intro('Yambda 5B  /  真实数据  /  契约 1.1','跨期验证 · 神经网络模型能领先强树吗？',
  '用截至第 11、13、15、17、19 周的历史训练模型，固定权重，再分别用到第 23、27 周为止的信息预测之后四周的行为。每期都与两项强树对照比较。',badge(phase(),s.stop?'bad':s.verified?'good':'warn'))+
 `<article class="paper"><div class="linehead"><h2>验证进度</h2><span class="muted">证据时间 ${safe(stamp(s.date))} 北京时间</span></div>
 <p>${text}</p><div class="stages">${stages}</div>
 ${sub('跨期验证单独结算 '+num(s.cost,6)+' / 8 卡时。选参使用 CPU，神经网络模型使用 NPU。运行版本 '+code(study.release)+' 固定。')}
 ${sub('这里的端到端神经网络模型即契约术语“纯单网”（04 §2），由一个神经网络独立给出预测，不借助树模型，也不集成多个模型。')}</article>
 <section class="twos"><div><h3>主问题 · 端到端神经网络模型能领先强树多少？</h3>
 <p>LightGBM 在训练侧比较四种输入、两种叶数、三个种子。选定后作为冻结对照与同输入对照。即使两项复用同一棵树，也分别保留问题，不当作独立重复。</p></div>
 <div><h3>消融 · 专家路由是否必要？</h3><p>主网 joint_E 与关闭专家路由的 joint_J 各训练三个种子。树只做对照。验证计划独立冻结，未用训练内探索的结果调换候选。</p></div></section>
 ${evidence}
 ${details('已结算执行记录 · '+s.steps.length+' 项',runTable(s))}
 <div class="links">${a('timeline/round','执行时间线')}${a('decisions/round','路由决策规则')}${a('home/list','回到训练探索 →')}</div>
 ${sub('最终目标需要在每个判定期和独立锁定期，相对两项强树的种子平均 ΔAUC 均严格大于 0.200，且满足约定的严格判定。')}`
}

// PWM 来自独立 CPU 合成演练。图只映射 evaluator 给出的点和区间，和真实跨期验证分开。
const pwmData=JSON.parse($('pwm-evidence').textContent)
const pwmDirection=i=>[...new Set(pwmData.cards[i].periods.map(p=>p.judgement.direction))].join(' / ')
const signed=n=>(n>0?'+':'')+num(n)
function pwmIntervals(card,metric){
 const points=card.periods.flatMap((v,i)=>v.pairs.map((p,j)=>({
   name:v.period,seed:pwmData.seeds[j],y:46+29*(3*i+j)+i*25,
   low:p['ci_'+metric][0],high:p['ci_'+metric][1],value:p['d_'+metric]
 })))
 // 每个问题单独缩放，保留零线，两侧留白。跨图判断大小应看数字。
 const low=Math.min(0,...points.map(r=>r.low)),high=Math.max(0,...points.map(r=>r.high))
 const gap=Math.max((high-low)/15,0.0001)
 const compact=matchMedia('(max-width:565px)').matches
 const width=compact?332:590,seedPos=compact?36:65,ticks=compact?3:5
 const x=t=>(compact?65:115)+(compact?167:354)*(t-low+gap)/(high-low+2*gap)
 const axis=Array.from({length:ticks},(_,i)=>low+(high-low)*i/(ticks-1))
 const point=r=>{
  const dx=x(r.low),end=x(r.high),color=r.high<0?'#ab4424':r.low>0?'#386253':'#77766d'
  return `<g transform="translate(0,${r.y})"><title>${r.name} · ${r.seed} · ${signed(r.value)} [${signed(r.low)}, ${signed(r.high)}]</title>
    <text x="0" y="5">${r.name}</text><text x="${seedPos}" y="5">${r.seed}</text>
    <path stroke="${color}" stroke-width="1.7" d="M${dx},0 H${end} M${dx},-4 v8 M${end},-4 v8"/>
    <circle fill="${color}" cx="${x(r.value)}" r="4.5" stroke="#fffefb" stroke-width="1.2"/>
    <text x="${width-5}" y="5" text-anchor="end" fill="${color}">${signed(r.value)}</text></g>`
 }
 return `<div class="forest"><svg viewBox="0 0 ${width} 260" role="img" aria-label="各判定期和种子下的配对差值和百分之九十五置信区间，下方可展开数值表">
   <text x="0" y="15">时期</text><text x="${seedPos-3}" y="15">种子</text>
   <text x="${width-5}" y="15" text-anchor="end">Δ${metric.toUpperCase()}</text>
   <path stroke="#e7e4db" d="M0,131H${width} M0,25H${width} M0,237H${width}"/>
   ${axis.map(t=>`<path stroke="#efece5" d="M${x(t)},26 V236"/><text text-anchor="middle" x="${x(t)}" y="255">${num(t,3)}</text>`).join('')}
   <path stroke="#8f8c82" stroke-dasharray="3 3" d="M${x(0)},25V237"/>${points.map(point).join('')}
 </svg></div>`
}
matchMedia('(max-width:565px)').addEventListener('change',()=>{
 const chart=document.querySelector('.forest')
 if(!chart)return
 const [,key,metric]=location.hash.split('/')
 chart.outerHTML=pwmIntervals(pwmData.cards[Number(key==='groups')],metric==='ap'?'ap':'auc')
})
const interval=(p,k)=>'['+p['ci_'+k].map(signed).join(', ')+']'
// 00§5.3：与跨期结果独立更新。这里的状态来自已核对的五窗训练任务，不能反推即时卡利用率。
const pilotDesign=[
 ['joint_E','主力神经网络模型 E','保留专家路由，检查原有神经网络模型的表现。'],
 ['joint_J','容量对照 J','关闭专家路由，与状态模型只差 184 个参数。'],
 ['pwm_base','状态模型','十组字段与每周状态交互，跨周只传递状态。'],
 ['pwm_single','单组压缩','把十组压成一组。较早压缩会损失信息吗？'],
 ['pwm_mean','组均值','用均值代替可学习状态。专门的状态通道有用吗？'],
 ['pwm_block','整块注意力','打开全部历史字段通道。只传状态会漏掉细节吗？'],
 ['pwm_no_conv','去掉逐列卷积','只保留状态演化。单列的时间趋势是否提供额外信号？']
]
const pilotState={queued:'排队',reserved:'已预留',started:'已启动',settled:'已结算',failed:'失败'}
function pilotStatus(){
 if(!pilotInfo)return '暂无公开快照'
 if(pilotInfo.stop)return '已停止 · 待核对'
 if(pilotInfo.verified)return '训练回传已核验'
 const n=pilotInfo.rows.filter(r=>r.state==='settled').length
 const active=pilotInfo.rows.filter(r=>r.state==='started').length
 return n===21?'已结算 · 待核验':`${active} 项执行中 · 已结算 ${n} / 21`
}
// 04 §4。提案只引用冻结版本，不从提案生成任务状态或新成绩。
const bridgeCommit='7e32df1e54d2b59b49d221622775337bac452612'
const bridgeArms={
 M:['pwm_bridge_mean','保留','组均值','当周及过去','STATE'],
 S:['pwm_base','保留','STATE','当周及过去','STATE'],
 B:['pwm_both_mean','保留','组均值','当周及过去','组均值'],
 R:['pwm_readout_mean','保留','STATE','当周及过去','组均值'],
 Lm:['pwm_local_mean','保留','组均值','只看当周','STATE'],
 Ls:['pwm_local_state','保留','STATE','只看当周','STATE'],
 N:['pwm_mean','移除','组均值','当周及过去','组均值']
}
const bridgeQuestions=[
 ['message','跨周传递','M','S','跨周传组均值，能保留更多信息吗？','只改变时间注意力的输入。两组都保留 STATE，并用它读出每周状态。','如果三个种子的 AUC 和 AP 没有一致提高，先暂停这一解释，转看每周读出。'],
 ['local_message','当周对照','Lm','Ls','只看当周，均值的优势还在吗？','把两组时间注意力都限制在当周。逐列卷积依然能看见过去。','若这里的增益足以解释 M 与 S 的差距，就不能把它归因于跨周访问。'],
 ['mean_history','历史访问','M','Lm','让组均值跨周交流，结果会更好吗？','同样用组均值传递信息。只有 M 的时间注意力能访问过去。','若 M 没有一致改善，就没有充分依据为组均值保留跨周注意力。用 S 和 Ls 做平行检验。'],
 ['readout','每周读出','R','S','改在最后一步取均值会怎样？','两组都用 STATE 生成跨周消息，区别只在每周输出前取哪一个向量。','再对比 B 与 M。若改善只出现在一种消息来源下，就保留两种机制互相影响的解释。'],
 ['remove_state','同期令牌','N','B','组均值已接管两步，还需要 STATE 吗？','都用组均值传递和读出，只让 B 在同期字段交互时保留一个额外的 STATE。','如果 N 与 B 接近，优先保留更简单的设计。移除 STATE 也少了 64 个参数，不能排除容量影响。']
]
const bridgeQ=key=>bridgeQuestions.find(q=>q[0]===key)||bridgeQuestions[0]
function bridgePair(key){
 const [, ,left,right,question,design,stop]=bridgeQ(key)
 const row=(name,other)=>{
   const [arm,...values]=bridgeArms[name]
   const route=values.map((v,i)=>{
     const changed=v!==bridgeArms[other][i+1]
     return `<div class="bridge-step${changed?' changed':''}"><span>${['同期 STATE','时间注意力输入','时间访问范围','每周读出'][i]}</span><b>${v}</b>${changed?`<small>${name===left?'本次改动':'配对对照'}</small>`:''}</div>`
   }).join('')
   return `<div class="bridge-row"><div class="bridge-arm"><strong>${name}</strong>${code(arm)}</div>${route}</div>`
 }
 return `<h2>${question}</h2><p>${design}</p>
 <div class="bridge-map">${row(left,right)}${row(right,left)}</div>
 <div class="bridge-logic"><b>${left} − ${right}</b><div><strong>什么结果会改变判断</strong><p>${stop}</p></div></div>${bridgeResults(key)}`
}
function bridgePage(key){
 const active=bridgeQ(key)[0]
 const buttons=bridgeQuestions.map(([name,label],i)=>`<button type="button" aria-pressed="${active===name}" data-bridge="${name}" aria-controls="bridge-answer"><span>0${i+1}</span>${label}</button>`).join('')
 const matrix=table(['编号','模型配方','同期 STATE','传递','可读时间','读出'],Object.entries(bridgeArms).map(([id,[arm,...values]])=>[id,code(arm),...values]))
 const first=pilotInfo?.verified?a('pwm/yambda','回看第一轮 21 项'):''
 return backToRoutes('用户状态演化模型',bridgeInfo?'第二轮 · 契约 1.5':'第二轮设计')+
 intro('Yambda 5B   /   五窗监督研究   /   02','组均值在哪一步起作用？',
 (reviewMatches?'第一轮改用组均值后，训练内留出有改善，但同时改变了三个环节。':'原来的组均值对照同时改变了三个环节。')+'这一轮拆开比较，保留相同的输入、训练步数和任务头。',bridgeBadge())+
 treeScorecard(bridgeInfo,bridgeDesign)+
 (bridgeInfo?bridgeRun():tip('第二轮设计','当前快照只有预登记方案，不能从第一轮的结果推断第二轮执行进度。'))+
 `
 <article class="paper bridge-study">
 <div class="bridge-picks" role="group" aria-label="选择一项假设">${buttons}</div>
 <section id="bridge-answer" aria-live="polite">${bridgePair(active)}</section>
 ${sub('STATE 用来汇总当周信息，各周共享同一个初始向量。组均值只平均 10 个字段组，不含 STATE。每个差值都按同一种子用第一组减第二组。')}
 </article>
 <article class="paper bridge-plan"><div class="linehead"><h2>如何判断跨周传递的贡献</h2>${badge('9 组 × 3 种子')}</div>
 <div class="bridge-notes"><section><h3>01　先减去当周效应</h3><p>按种子计算 (M − S) − (Lm − Ls)。两对的差别在于是否允许时间注意力读过去。只看 M 与 S 不足以定位收益。</p></section>
 <section><h3>02　再看两个基线</h3><p>七组状态模型与主网 E、容量对照 J 配对。种子为 17、29、43，${bridgeInfo?'共 27 次训练':'拟训练 27 次'}。只取第 10 轮训练内留出，不查测试集。</p></section>
 <section><h3>03　分清证据</h3><p>两台机器都用人工输入检查了七组模型。状态模块在五组中能读取过去，在两组同期对照中不能。这个检查不提供真实 AUC 或跨期结论。</p></section></div>
 ${details('展开七组状态模型的完整配置',matrix)}
 <div class="links">${first}${ext(repo+'/blob/'+bridgeCommit+'/doc/pwm/bridge.md','实验方案与双机证据')}${ext(repo+'/blob/'+bridgeCommit+'/rsi/pwm_pilot.py','冻结配方与比较方向')}</div>
 </article>`
}


// 04§4 两批任务各有自己的登记、配方顺序和三种子回执。同名的 E、J 和 S 仍需本批重训。
const bridgeRelease='e3b18806ca432ab84ab7e712a1b2531da20fc846'
const bridgeStudy='d670c7195b7f6d65cfb826049a8703c0cef787815de1a89c6b832680f4d87044'
const bridgeDesign=[
 ...pilotDesign.slice(0,2),
 ['pwm_bridge_mean','M · 跨周传组均值','保留每周 STATE 读出，改变传递的信息。'],
 ['pwm_base','S · 跨周传状态','原始状态模型，为主比较提供对照。'],
 ['pwm_both_mean','B · 两处取均值','跨周消息与每周读出都用组均值。'],
 ['pwm_readout_mean','R · 只改读出','跨周消息仍用 STATE，最后再取组均值。'],
 ['pwm_local_mean','Lm · 当周组均值','时间注意力只访问本周组均值。'],
 ['pwm_local_state','Ls · 当周状态','时间注意力只访问本周 STATE。'],
 ['pwm_mean','N · 移除 STATE','跨周传递和读出都用组均值，少 64 个参数。']
]
function checkTraining(info,parent,previous,expected,design,stage,earlier=[],capacity=false,closed=false){
 if(!info){
   if(previous)throw Error('缺少'+stage+'快照')
   return
 }
 // 仅新窗口调用方可在逐项核对前批故障摘要之后接续，原五窗仍要求完整回传。
 const ready=closed?stage==='新窗口'&&parent?.stop&&!parent.verified:parent?.verified&&!parent.stop
 if(!ready||info.study!==expected||!Number.isFinite(Date.parse(info.date))||
    Object.keys(info).sort().join(',')!=='date,predictions,queries,rows,stop,study,verified'||
    Date.parse(info.date)<Date.parse(parent.date)||info.predictions!==0||info.queries!==0||
    !Array.isArray(info.rows)||info.rows.length!==design.length*seeds.length||
    typeof info.verified!=='boolean'||typeof info.stop!=='boolean'||(info.stop&&info.verified))throw Error(stage+'快照不匹配')
 const references=new Set([...parent.rows,...earlier].map(r=>r.receipt))
 let live=0
 info.rows.forEach((r,i)=>{
   const closed=['settled','failed'].includes(r.state)
   const evidence=capacity?['expected_steps','receipt']:['parameters','expected_steps','peak_bytes','receipt','val_auc','val_ap']
   const allowed=['arm','seed','state',...(closed?['card_hours','exit_code']:[]),...(info.verified?evidence:[])]
   if(Object.keys(r).length!==allowed.length||allowed.some(k=>!Object.hasOwn(r,k)))throw Error(stage+'存在额外或缺失字段')
   if(!Object.hasOwn(pilotState,r.state)||r.arm!==design[Math.floor(i/seeds.length)][0]||r.seed!==seeds[i%seeds.length]||
      (closed&&(!Number.isInteger(r.exit_code)||!Number.isFinite(r.card_hours)||r.card_hours<0||r.card_hours>2||(r.state==='settled'&&r.card_hours===0)||
        (r.state==='failed')!==(r.exit_code!==0)||(r.state==='failed'&&!info.stop))))throw Error(stage+'状态或计费不匹配')
   if(['started','reserved'].includes(r.state))live++
   if(info.verified){
     if(r.state!=='settled'||!/^[a-f0-9]{64}$/.test(r.receipt)||references.has(r.receipt)||
        !capacity&&![r.val_auc,r.val_ap].every(x=>Number.isFinite(x)&&x>=0&&x<=1)||
        !(capacity?[r.expected_steps]:[r.parameters,r.expected_steps,r.peak_bytes]).every(x=>Number.isSafeInteger(x)&&x>0)||
        r.expected_steps!==info.rows[0].expected_steps)throw Error(stage+'回传不完整')
     references.add(r.receipt)
   }else if(['val_auc','val_ap','receipt','peak_bytes','expected_steps','parameters'].some(k=>Object.hasOwn(r,k)))throw Error(stage+'尚未核验')
 })
 if(live>16||previous&&(Date.parse(info.date)<Date.parse(previous.date)||previous.verified&&!info.verified||
    previous.rows.some((r,i)=>['settled','failed'].includes(r.state)&&
      (r.state!==info.rows[i].state||r.card_hours!==info.rows[i].card_hours||r.exit_code!==info.rows[i].exit_code||
       previous.verified&&['receipt','val_auc','val_ap','parameters','expected_steps','peak_bytes'].some(k=>r[k]!==info.rows[i][k])))))throw Error(stage+'快照滞后或前次结算发生变化')
}
function checkBridge(info,parent,previous){
 checkTraining(info,parent,previous,bridgeStudy,bridgeDesign,'第二轮')
}
function bridgeCount(state){return bridgeInfo.rows.filter(r=>r.state===state).length}
function bridgeStatus(){
 if(!bridgeInfo)return '提案 · 暂无真实训练回传'
 if(bridgeInfo.stop)return '已停止 · 待核对'
 if(bridgeInfo.verified)return '第二轮已核验'
 if(overdue(bridgeInfo))return '快照超过 2 小时'
 if(bridgeCount('settled')===bridgeInfo.rows.length)return '已结算 · 待核验'
 return bridgeCount('started')+' 项已启动 · '+bridgeCount('queued')+' 项排队'
}
const bridgeBadge=()=>badge(bridgeStatus(),bridgeInfo?.stop?'bad':bridgeInfo?.verified?'good':'warn')
function bridgeProgress(){
 const info=bridgeInfo
 const next=info.verified?'查看逐种子结果与配对差 →':'查看 9 组方案与执行状态 →'
 const note=info.stop?'执行已停，保留已结算记录。':info.verified?'第二轮 27 项回传均已核验。只使用训练内留出。':
   '主比较只改跨周传递的信息，比较组均值与 STATE。首轮 21 项已单独核验。'
 return `<div class="route-progress" data-series="bridge">
 <div class="route-meta">${bridgeBadge()}<span>测试查询 0 次</span><time datetime="${safe(info.date)}">${routeClock(info)} 北京时间</time></div>
 ${progressLine('第二轮已结算',bridgeCount('settled'),info.rows.length)}
 <p>${note}</p><p class="route-next">${a('pwm/bridge',next)}</p></div>`
}
function bridgeResults(key){
 if(!bridgeInfo?.verified)return ''
 const [, ,left,right]=bridgeQ(key)
 const byId={E:'joint_E',J:'joint_J',...Object.fromEntries(Object.entries(bridgeArms).map(([k,v])=>[k,v[0]]))}
 // 仅对末轮指标做同种子减法，与 doc/pwm/bridge_review.py 相同。没有预测值、跨期判定或自动晋级。
 const value=(id,seed,k)=>bridgeInfo.rows.find(r=>r.arm===byId[id]&&r.seed===seed)[k]
 const pairs=[[left,right],['M','J'],['M','E']]
 if(key==='message')pairs.splice(1,0,['M','S','Lm','Ls'])
 if(key==='readout')pairs.splice(1,0,['B','M'],['B','R'])
 if(key==='mean_history')pairs.splice(1,0,['S','Ls'])
 const body=pairs.flatMap(([x,y,u,v])=>['val_auc','val_ap'].map(k=>{
    const differences=seeds.map(s=>value(x,s,k)-value(y,s,k)-(u?value(u,s,k)-value(v,s,k):0))
    return [u?'(M − S) − (Lm − Ls)':x+' − '+y,k==='val_auc'?'ΔAUC':'ΔAP',...differences.map(signed),signed(differences.reduce((a,b)=>a+b,0)/seeds.length)]
 }))
 return `<h3>同种子配对差 · 第 19 周训练内留出</h3>${table(['配对','指标',...seeds.map(s=>'种子 '+s),'均值'],body)}
 ${sub('正值表示左侧指标更高。M 与 J、E 比较的是整套网络。训练内结果无法判定跨期强树挑战。')}`
}
function bridgeRun(view='bridge'){
 if(!bridgeInfo)return ''
 const info=bridgeInfo
 const {progress,record}=trainingPanels(info,bridgeDesign,'第二轮执行 · 九种配置',bridgeStatus())
 const links=`<div class="links pilot-links">${view==='bridge'?a('pwm/bridge/message','五个研究问题'):a('pwm/bridge','九组配对矩阵')}${a('timeline/bridge','27 项逐次记录')}${a('decisions/bridge','决策回放')}${a('pwm/yambda','回到第一轮')}</div>`
 const source=`<article class="paper pilot-method"><h2>本轮证据从哪里来</h2>
 <p>契约 1.5 的外网训练使用第 11、13、15、17、19 周末五个窗口，取第 19 周的训练内留出。三种子独立训练，第 10 轮取值。测试查询 0 次，未做跨期判定。</p>
 ${sub('任务图摘要')}${code(info.study)}<div class="links">${ext(repo+'/commit/'+bridgeRelease,'运行版本 '+bridgeRelease.slice(0,7))}${ext(repo+'/blob/'+bridgeRelease+'/doc/pwm/bridge.md','预登记方案')}</div></article>`
 if(view==='bridge')return links+progress+details('核对本轮版本和训练范围',source)
 const head=selectSeries(view,'bridge')+backToRoutes('用户状态演化模型','第二轮')+
    intro('Yambda 5B   /   契约 1.5',view==='timeline'?'27 项逐次记录':'哪些证据会改变判断？','只在第二轮内匹配种子、结构和回执。',bridgeBadge())+links
 if(view==='timeline')return head+record+source
 return head+bridgeQuestions.map(([key,label],i)=>`<article class="paper bridge-study">${details(label,bridgePair(key),i===0)}</article>`).join('')+source
}

// 00 §5.3：只有已登记的分组研究有入口，前两轮快照继续单独核验。
const groupingStudy='4a3985c2ef0d0547403bc6ca3662b793ec7f0efc2a09e9152ca3e6396de5f52e'
const groupingRelease='8b944009ac758f540d0d45f251f20c51b3152a2a'
const groupingDesign=[
 ...bridgeDesign.slice(0,2),
 ['pwm_balanced_mean','G · 均衡分组','同样十个组，每组 34 到 35 个字段。'],
 ['pwm_mean','N · 语义分组','保留前两轮的组均值配方。'],
 ['pwm_single_mean','U · 单组','所有列进入同一个组，主体计算量更小。']
]
function checkGrouping(info,parent,first,previous){
 if(info&&(!/^[0-9a-f]{64}$/.test(groupingStudy)||!/^[0-9a-f]{40}$/.test(groupingRelease)))throw Error('第三轮尚未完成登记')
 checkTraining(info,parent,previous,groupingStudy,groupingDesign,'第三轮',first?.rows)
 if(!info?.verified)return
 const sizes=new Map(parent.rows.map(r=>[r.arm,r.parameters]))
 if(info.rows.some(r=>r.parameters!==(sizes.get(r.arm)??sizes.get('pwm_mean'))||
     r.expected_steps!==parent.rows[0].expected_steps))throw Error('分组实验的容量或训练步数不匹配')
}
const groupCount=state=>groupingInfo.rows.filter(r=>r.state===state).length
function groupingStatus(){
 if(groupingInfo.stop)return '已停止 · 待核对'
 if(groupingInfo.verified)return '第三轮已核验'
 if(overdue(groupingInfo))return '快照超过 2 小时'
 if(groupCount('settled')===groupingInfo.rows.length)return '已结算 · 待核验'
 return groupCount('started')+' 项已启动 · '+groupCount('queued')+' 项排队'
}
const groupingBadge=()=>badge(groupingStatus(),groupingInfo.stop?'bad':groupingInfo.verified?'good':'warn')
function groupingProgress(){
 const info=groupingInfo
 return `<div class="route-progress" data-series="grouping">
 <div class="route-meta">${groupingBadge()}<span>测试查询 0 次</span><time datetime="${safe(info.date)}">${routeClock(info)} 北京时间</time></div>
 ${progressLine('第三轮已结算',groupCount('settled'),info.rows.length)}
 <p>把 346 个字段重新分组，比较均衡组、语义组和单组。${info.verified?'仅作训练内选优。':'整批核验后显示配对差值。'}</p>
 <p class="route-next">${a('pwm/grouping',info.verified?'看三种分组的差别 →':'查看五组任务 →')}</p></div>`
}
function groupingChart(){
 // 数值均为公开列定义中的组宽，图形不使用用户数据或模型权重。
 const lines=[['G','均衡组',[34,34,34,34,35,35,35,35,35,35],'34–35 列 / 组'],
              ['N','语义组',[4,4,8,12,16,20,21,30,35,196],'4–196 列 / 组'],
              ['U','单组',[346],'346 列 / 组']]
 const bars=lines.map(([short,name,widths,legend])=>{
   let from=0
   const bands=widths.map((w,i)=>{
     const band=`<rect x="${from}" width="${w}" y="0" height="14" class="tone-${i%2}"><title>${w} 列</title></rect>`
     from+=w
     return band
   }).join('')
   return `<div class="group-row"><b>${short} · ${name}</b><svg viewBox="0 0 346 14" role="img" aria-label="按宽度排序，${widths.join('、')} 列" preserveAspectRatio="none">${bands}</svg><span>${legend}</span></div>`
 }).join('')
 return `<article class="paper group-layout">
 <div class="linehead"><h2>同一份输入，三种分组</h2>${badge('G、N、U 各 104,697 参数')}</div>
 <p>条带长度代表字段数量。语义组中，最大的一个组容纳了 196 列。将这些列分散到更均匀的组，能否保留更多信息？</p>
 <div class="group-bars">${bars}</div>
 ${details('查看组宽与计算量',table(['分组','每组列数 · 升序','主体乘加量 / 人'],lines.map(([k,name,widths])=>[k+' · '+name,widths.join('、'),k==='U'?'806,400':'6,266,880'])))}
 ${sub('G 与 N 的组数和计算量相同，分组同时改变组宽和成员。U 的计算量更低。乘加量为理论估算，不包含逐列编码、读出与反向计算。')}</article>`
}
function groupingResults(){
 if(!groupingInfo?.verified)return ''
 const arm={E:0,J:1,G:2,N:3,U:4}
 const get=(name,seed,k)=>groupingInfo.rows.find(r=>r.arm===groupingDesign[arm[name]][0]&&r.seed===seed)[k]
 // 只整理回传标量，逐种子做减法。零差和方向不一均不给确定结论。
 const contrasts=[['G','N'],['G','U'],['N','U'],['G','J'],['G','E']]
 const entries=contrasts.map(([x,y])=>{
   const values=['val_auc','val_ap'].map(k=>seeds.map(s=>get(x,s,k)-get(y,s,k)))
   const all=values.flat()
   const direction=all.every(v=>v>0)?'均为正差':all.every(v=>v<0)?'均为负差':'方向未一致'
   return {pair:x+' − '+y,values,direction}
 })
 const rows=entries.flatMap(({pair,values,direction})=>values.map((v,i)=>[pair,i?'ΔAP':'ΔAUC',...v.map(signed),
     signed(v.reduce((a,b)=>a+b,0)/seeds.length),direction]))
 return `<article class="paper"><div class="linehead"><h2>组宽变化后，两项指标同向吗？</h2>${badge('配对 · 训练内')}</div>
 ${table(['配对','指标',...seeds.map(s=>'种子 '+s),'均值','六个差值'],rows)}
 ${sub('正值表示左侧指标更高。最后一列按未舍入的三个种子、两项指标一起核对。不能据此作跨期判定。')}</article>`
}
function groupingRun(view='grouping'){
 const info=groupingInfo
 const {progress,record}=trainingPanels(info,groupingDesign,'第三轮执行 · 五种配置',groupingStatus())
 const heading=view==='timeline'?'15 项逐次记录':view==='decisions'?'什么结果会停止这条线？':'字段分得更均衡，会有帮助吗？'
 const head=(view==='grouping'?'':selectSeries(view,'grouping'))+backToRoutes('用户状态演化模型','第三轮')+
    intro('Yambda 5B   /   契约 1.5',heading,'保留组均值传递和读出，固定数值编码、逐列时间卷积和任务头。五组神经网络模型分别从头训练。',groupingBadge())
 const links=`<div class="links pilot-links">${view!=='grouping'?a('pwm/grouping','分组对照'):''}${view!=='timeline'?a('timeline/grouping','15 项逐次记录'):''}${view!=='decisions'?a('decisions/grouping','决策回放'):''}${a('pwm/bridge','回到第二轮')}</div>`
 const rules=`<article class="paper bridge-plan"><h2>按什么顺序判断</h2>
 <div class="bridge-notes">
 <section><h3>01　G − N</h3><p>同为十组。三个种子的 AUC 和 AP 全部提高才支持均衡分组。全部降低就停止，方向不同则保留不确定性。</p></section>
 <section><h3>02　G − U 与 N − U</h3><p>两种多组方案若都没有一致优势，保留单组对照，暂停扩大组数。</p></section>
 <section><h3>03　G − J 与 G − E</h3><p>和容量对照、主网比较完整方案。若相对 J 的六个差值均为负，停止追加 G。训练内排名不会更换主网。</p></section>
 </div></article>`
 const source=`<article class="paper pilot-method"><h2>本轮证据从哪里来</h2>
 <p>与前两轮使用同一留出人群。训练窗口截至第 11、13、15、17、19 周，取第 19 周训练内留出的第 10 轮结果。没有查询测试集或启动锁定确认。</p>
 ${sub('任务图摘要')}${code(info.study)}<div class="links">${ext(repo+'/commit/'+groupingRelease,'运行版本 '+groupingRelease.slice(0,7))}${ext(repo+'/blob/'+groupingRelease+'/doc/pwm/grouping.md','预登记方案')}</div></article>`
 if(view==='timeline')return head+links+record+source
 if(view==='decisions')return head+links+rules+(groupingResults()||progress)+source
 return head+links+treeScorecard(info,groupingDesign)+progress+groupingResults()+agendaLink()+groupingChart()+rules+source
}
function trainingPanels(info,design,label,status){
 const rows=info.rows, known=info.verified
 const running=rows.filter(r=>r.state==='started').length
 const reserved=rows.filter(r=>r.state==='reserved').length
 const queued=rows.filter(r=>r.state==='queued').length
 const closed=rows.filter(r=>['settled','failed'].includes(r.state))
 const failed=closed.filter(r=>r.state==='failed').length
 const cost=closed.reduce((n,r)=>n+r.card_hours,0)
 const step=(name,n,unit='项')=>`<div><dt>${safe(name)}</dt><dd>${safe(n)} <small>${unit}</small></dd></div>`
 const matrix=design.map(([key,label,desc],i)=>{
   const cells=rows.filter(r=>r.arm===key).map(r=>`<span class="pilot-cell pc-${safe(r.state)}" title="${safe(key)} · 种子 ${safe(r.seed)} · ${pilotState[r.state]}">${known?num(r.val_auc,5):pilotState[r.state]}</span>`)
   return `<div class="pilot-r${i===2?' main':''}" role="row"><div role="rowheader"><b>${label}</b>${code(key)}<p>${desc}</p></div>${cells.map(v=>`<div role="cell">${v}</div>`).join('')}</div>`
 }).join('')
 const progress=`<article class="paper pilot-board"><div class="linehead"><h2>${known?'配对结果 · 末轮留出 AUC':label}</h2><small>截至 ${stamp(info.date)} 北京时间</small></div>
 <dl class="pilot-totals">${step('待派发',queued)}${step('已预留',reserved)}${step('已启动',running)}${step('已结算',closed.length)}${step('失败',failed)}${step('结算卡时',num(cost,2),'h')}</dl>
 ${sub('已启动包含分片解码、模型计算和等待结算，卡时只累计已结算项。')}
 <div class="pilot-matrix" role="table" aria-label="各配置的逐种子${known?'末轮留出 AUC':'任务状态'}">
 <div role="row" class="pilot-r pilot-header"><div role="columnheader">方案与问题</div>${seeds.map(n=>`<div role="columnheader">种子 ${n}</div>`).join('')}</div>${matrix}</div>
 ${sub(known?'矩阵展示原报告的逐种子 AUC，下方可查八位小数值与 AP。':'只有整批回传核验通过后才显示训练内指标。')}</article>`
 const history=table(['配置','种子','状态','退出码','卡时',...(known?['AUC','AP','预计步数','参数量','峰值 / GiB','回执摘要']:[])],rows.map(r=>[
   code(r.arm),safe(r.seed),pilotState[r.state],safe(r.exit_code??'—'),num(r.card_hours),
   ...(known?[num(r.val_auc,8),num(r.val_ap,8),safe(r.expected_steps),safe(r.parameters),num(r.peak_bytes/2**30,3),code(r.receipt)]:[])
 ]))
 const record=`<article class="paper"><div class="linehead"><h2>逐次记录</h2>${badge(status)}</div>${sub('按预登记的配置和种子排列。同一批并发领取，表格顺序不表示先后。')}${history}</article>`
 return {progress,record}
}

function pilotPage(view='pilot'){
 const info=pilotInfo
 if(!info)return backToRoutes('用户状态演化模型','真实数据')+tip('还没有五窗训练的公开快照','无法从合成验证或其他研究的进度推断本轮是否已经启动。')
 const known=info.verified
 const {progress,record}=trainingPanels(info,pilotDesign,'并行训练 · 七种配置',pilotStatus())
 const badgeStatus=badge(pilotStatus(),info.stop?'bad':known?'good':'warn')
 const panel=backToRoutes('用户状态演化模型','Yambda 五窗训练')+
  intro('Yambda 5B   /   真实数据   /   契约 1.4','用户状态演化模型',
   '每周先让不同字段组交换信息，再把用户状态传给下一周。与参数量接近的神经网络模型 J 相比，这样做能否更早识别播放下降？',badgeStatus)
 const summary=`<article class="paper pilot-progress"><h2>首轮研究进度</h2>${firstProgress(true)}
 ${reviewMatches?sub('三个种子上，完整模型的 AUC、AP 均低于 J。按原规则停止追加该配置。第二轮单独检验跨周传递和读出。'+ext(repo+'/blob/'+bridgeCommit+'/doc/pwm/yambda-01.md','核对首轮发现')):''}</article>`
 const rules=`<article class="paper"><div class="linehead"><h2>哪些结果会改变下一步？</h2>${badge('训练内选优')}</div>
 <div class="pilot-rules"><div><h3>01　先看整体</h3><p>分别按同一种子比较状态模型与 J。若三次的 AUC 和 AP 都落后，停止追加这套配置。方向不一致就保留疑问。</p></div>
 <div><h3>02　再查机制</h3><p>把四项改动分别与完整状态模型比较。单组或组均值表现相近时，优先保留简单方案。整块注意力更好时，检查跨周状态丢掉了哪些信号。</p></div>
 <div><h3>03　保持边界</h3><p>五窗未接入测试或独立锁定数据。训练内改进还需要跨期对照，无法据此确认相对强树的挑战目标。</p></div></div></article>`
 const links=`<div class="links pilot-links">${a('pwm/yambda','配对矩阵')}${known?a('pwm/bridge','第二轮 · 查看配对研究 →'):''}${a('timeline/pilot','逐次记录')}${a('decisions/pilot','决策规则')}${a('pwm/bundle','回看合成验证')}</div>`
 const method=`<article class="paper pilot-method"><h2>怎样做同条件比较</h2>
 <p>截至第 11、13、15、17、19 周，各取 12 周历史和 346 列，预测未来四周合格播放次数是否下降过半。每组使用种子 17、29、43，批量 512，固定训练 10 轮。</p>
 <p>仅在最后一个训练窗口留出 25% 的用户，取末轮结果。测试查询 0 次，推理任务 0 次。J 与状态模型的差异只能归因于整体方案。使用外网档，负责人采纳，独立技术审计暂停。</p>
 ${sub('任务图摘要')}${code(info.study)}<div class="links">${ext(repo+'/blob/b560a054563ca1086112de4ee67b24e79094d310/doc/pwm/pilot.md','预登记方案')}${ext(repo+'/blob/b560a054563ca1086112de4ee67b24e79094d310/rsi/pwm_pilot.py','配方和种子')}${ext(repo+'/blob/b560a054563ca1086112de4ee67b24e79094d310/contracts/00_constitution.md#53-单人阶段的外网正式发布','适用范围')}</div></article>`
 if(view==='timeline')return selectSeries('timeline','pilot')+panel+summary+links+record
 if(view==='decisions')return selectSeries('decisions','pilot')+panel+summary+links+rules+method
 return panel+summary+links+progress+(known?record:'')+rules+method
}

function pwmPage(key,measure){
 const d=pwmData,groups=key==='groups',card=d.cards[Number(groups)],metric=measure==='ap'?'ap':'auc'
 const label=groups?'单组 PWM':'smoke',route='pwm/'+(groups?'groups':'bundle')
 const choices=[['bundle','01','整体架构','PWM 对 smoke'],['groups','02','分组消融','多组对单组']]
 // 这里的区间数只解释当前图。判定与方向直接取自评测器，不能用图中的配色代替。
 const intervals=card.periods.flatMap(p=>p.pairs.map(row=>row['ci_'+metric]))
 const overlap=intervals.filter(([lo,hi])=>lo<=0&&hi>=0).length
 const note=groups?'两期点估计略高。两臂各有 6,006 个参数，六对的头部 5% lift 均相同。':
   (metric==='ap'?'两个时期的平均 AP 都明显低于对照。':'两个时期的平均 AUC 都接近 0.5。')+'整体替换改变了多项机制，无法仅归因于 STATE。'
 const ranges=overlap?'有 '+overlap+' 个区间覆盖零。':'所有区间上界均低于零。'
 const values=card.periods.map(v=>[
   safe(v.period),v.population.n,num(v.population.positive_rate,4),
   ...['auc','ap'].flatMap(k=>[num(v.candidate.mean[k]),num(v.reference.mean[k]),signed(v.judgement['mean_d_'+k])]),
   num(v.candidate.mean.lift5,3),num(v.reference.mean.lift5,3),badge(v.judgement.verdict,'bad')
 ])
 const lines=card.periods.flatMap(v=>v.pairs.map((p,i)=>[
   v.period,d.seeds[i],...['auc','ap'].flatMap(k=>[
      num(v.candidate.seeds[i][k]),num(v.reference.seeds[i][k]),signed(p['d_'+k]),interval(p,k)]),
   num(v.candidate.seeds[i].lift5,3),num(v.reference.seeds[i].lift5,3),signed(p.d_lift5)
 ]))
 const costs=['candidate','reference'].flatMap(arm=>card.costs[arm].map(x=>[
    arm==='candidate'?'多组 PWM':label,x.seed,x.parameters,num(x.validation),num(x.wall,3),
    ...x.inference.flatMap(t=>[num(t.wall,3),num(t.throughput,2)]),code(x.weights_sha256.slice(0,14))
 ]))
 const commit=repo+'/tree/'+d.commit
 return backToRoutes('用户状态演化模型','合成验证')+intro('PWM  /  合成数据  /  契约 '+d.contract_target,'用户状态演化模型',
  '先把每期的行为分组，结合前几期的记录更新用户状态，再用它预测流失。PWM 是研究代号。当前只训练了监督预测，尚未训练模型预测下一期的行为或状态。',
  badge('合成验证 · 不参与真实排名','warn'))+
  `<section class="pwm-grid"><div class="pwm-rail">
   <h2>研究路径</h2><p>固定主标签、末轮读出、三组种子和两个判定期。先测整体，再追查一个原因。</p>
   <div class="trail">${choices.map(([k,n,t,desc],i)=>`<a href="#pwm/${k}" ${i===Number(groups)?'aria-current="step"':''}>
    <span class="id">${n}</span><span><b>${t}</b><small>${desc}</small></span>${badge(pwmDirection(i),i?'':'bad')}</a>`).join('')}
   <div class="off"><span class="id">—</span><span><b>STATE 消融</b><small>首卡须两期均通过</small></span>${badge('未触发')}</div></div>
   ${sub('整体替换两期均未通过，按原计划进入分组消融。两项均已完成，本轮停止。')}
   <div class="links">${a('timeline/pwm','执行时间线')}${a('decisions/pwm','回放分支决策 →')}</div>
   </div><div class="paper">
   <div class="linehead"><div class="eyebrow">0${groups?2:1} / 配对差值</div>
    <div class="choose">${['auc','ap'].map(k=>`<a href="#${route}/${k}" ${k===metric?'aria-current="true"':''}>${k.toUpperCase()}</a>`).join('')}</div>
   </div><h2>${groups?'单组压缩能解释退化吗？':'完整 PWM 学到了合成信号吗？'}</h2>
   <p>${note}六个 Δ${metric.toUpperCase()} 配对中，${ranges}</p>
   ${pwmIntervals(card,metric)}
   ${sub('圆点为多组 PWM 减去 '+label+'。横线为用户配对重采样 1,000 次的 95% 区间，虚线为零。各卡横轴独立缩放。')}
   </div></section>
   <section class="pwm-evidence">
   <div class="linehead"><h2>逐期证据</h2>${badge('对照 · '+label)}</div>
   ${sub('三个种子各自打分后平均指标。Δ 取自评测器，未合并预测。头部列为 Top 5% lift。')}
   ${table(['时期','人数','正例率','PWM AUC','对照 AUC','ΔAUC','PWM AP','对照 AP','ΔAP','PWM 头部','对照头部','判定'],values)}
   ${details('查看六对种子和置信区间',table(['时期','种子','PWM AUC','对照 AUC','ΔAUC','95% 区间','PWM AP','对照 AP','ΔAP','95% 区间','PWM 头部','对照头部','Δlift'],lines))}
   ${details('查看训练与推理成本',table(['方案','种子','参数','训练内 AUC','训练秒','A01 秒','人数/秒','A02 秒','人数/秒','权重摘要'],costs)+sub('用时取启动器墙钟，人数/秒取 predict 报告。CPU 未测设备显存。每一张卡都重训两臂，重复候选三份权重与第一卡逐字节一致。'))}
   ${details('核对问题、证据和来源',table(['记录','摘要'],[['实验卡',card.card],['父卡',card.parent[0]||'根节点'],['计划',card.plan],['候选配方',card.candidate],['对照配方',card.reference],...card.periods.map(v=>[v.period,v.sha256]),['回传记录',card.receipt]].map(([k,v])=>[k,code(v)]),'pwm-proof')+sub('独立演练 · 数据生成版本 '+d.panel_versions[0]+' · 12 次训练 · 24 次无标签推理 · 4 次比较 · 0 NPU 卡时。摘要供定位，开发回传不能登记或晋级。')+`<div class="links">${ext(commit+'/doc/pwm','研究设计')}${ext(commit+'/rsi/pwm.py','分支规则')}${ext(commit+'/model/pwm.py','代码 '+d.commit.slice(0,7))}</div>`)}
   </section>
   <section class="twos">
   <div><div class="eyebrow">事后诊断 / 人工扰动</div><h2>末期噪声压过历史信号</h2>
   <p>固定三个种子的多组 PWM 权重。在指定人工轨迹上，仅改末期一个无关字段，其影响下界就超过连续改动前 11 期信号字段的影响上界。没有读取标签或运行评分头。</p>
   <div class="links">${ext(repo+'/blob/ab5a82e89c89d5084b00f30569aa099f60cd470f/doc/pwm/round-01.md','查看数值界、反例与推导')}</div></div>
   <div><h3>下一轮要排除的两个解释</h3>
   <p><b>H8 · 末期捷径</b>　先单独关闭捷径，若两期不能同时改善，暂缓这条解释。Yambda 跨期验证中的 E 和 J 已关闭捷径。</p>
   <p><b>H7 · 状态写入</b>　另从原版出发，单独给 STATE 加组均值残差。若中间层响应提高但两期排序不改善，放弃这一解释。</p></div></section>
   ${tip('本轮已停止 · H8 与 H7 均未执行','合成面板只有两个语义组。人工扰动无法说明真实用户中该问题的频率，也无法量化它对 AUC 的贡献。本轮没有检验自监督预训练。')}
   <article class="paper"><div class="linehead"><h2>怎样用真实收听记录验证？</h2>${pilotInfo?a('pwm/yambda','查看五窗训练 →'):badge('未载入五窗进度')}</div>
   <p>首批使用 Yambda 的五个训练窗口，比较 7 种配置，每种配对种子 17、29、43，共 21 次训练。主力神经网络模型 E、关闭专家路由的 J 和多组状态模型先比整体表现。状态模型有 104,761 个参数，比 J 多 184 个。三者都关闭末期捷径。</p>
   <p><b>P0 · 信息怎样传递</b>　分别改为单组、组均值和整块因果注意力。若单组或均值不差，暂缓增加分组或状态通道的复杂度。若整块更强，检查状态是否丢掉跨期线索。</p>
   <p><b>P1 · 时间线索</b>　关闭逐列卷积，检查它对状态演化的独立贡献。未来字段分布预测和 P2 潜在状态预测仍待单独验证。</p>
   ${sub('本批只看训练内留出，不查询测试集。已冻结的跨期验证独立执行。')}</article>`
}

function method(){
 return intro('Panel Lab   /   研究方法','证据能支持哪些结论？','这是一份公开数据集上的研究草稿，保留未采用的尝试和未解决的问题。')+
 `<article class="prose">
 <h2>预测对象</h2><p>在 Yambda 5B 中，最近四周至少有 20 次合格播放的用户进入观察。记最近四周的次数为 H，未来四周为 F，只有 2F &lt; H 才算活跃下降，恰好一半计为负例。完整观察期是前提。</p>
 <h2>训练内探索</h2><p>三窗使用第 11、13、15 周，五窗增加第 17、19 周。各自末周按用户留出，独立训练种子 17、29、43。每次按固定十轮的末轮报告记录 AUC、AP。跨末周的绝对得分不可直接归因给模型。</p>
 <p>开发共执行 162 次，成功 157 次，5 次退出 137，原因待查。共生成 54 种配置。86 组对照中有 3 组回顾补充。250 个同种子对可比较，8 个缺失。多次引用同一结果，不增加独立证据，也不重复计费。开发合计 35.528923 卡时，已包含失败尝试。</p>
 <h2>怎样回看一项决定</h2><p>11 个问题根据 22 份原计划事后归类。比较方向表示对照与实验，不代表继承权重或时间先后。执行时间来自训练实际起止，决策依据来自事前记录。前两批没有逐项事前快照。其余批次仅以当时已结算的回执还原手头证据。</p>
 <p>${a('decisions/18','B18 的两轮设置')}在前一批结果齐备前已写明。${a('decisions/20','B20 的播放质量复查')}明确使用先前结果。区分这两种关系，能防止将最终结论回填成实验动机。</p>
 <h2>Yambda 跨期验证与目标</h2><p>实验限定为单个端到端神经网络模型（契约术语“纯单网”，04 §2），没有限定具体架构。训练期指数移动平均（EMA）只输出一套参数。没有树网融合、树教师或独立网络预测集成。训练内筛选反复接触相同留出，无法证明时间外领先。另见${a('round','跨期验证预先登记的六项比较')}。</p>
 <h2>阅读和核对</h2><p>验证 AUC 衡量排序，AP 为平均精确率。↑、↓、= 表示对照与实验在报告原值上的数值变化，不表示统计显著。正式判定只显示核验后的评测反馈，页面不重新计算指标。时间均为北京时间。</p>
 <p>实验方案只显示科研内容。单次记录展示配方、指标和回执摘要，不含用户级数据、主机位置或授权材料。失联时保留最后可用的快照。网页在前台每 90 秒检查已发布的新版本，源端提交和 Pages 发布各有延迟。</p>
 <p>Yambda 训练探索和跨期验证使用契约 1.1 的版本 ${code(study.release)}。用户状态演化模型区分契约 1.3 的合成验证与真实训练内研究。各批按实际契约版本、数据集和训练窗口分别核对成本、对照和结论。公开摘录 SHA-256</p><pre>${safe(revision)}</pre>
 <div class="links">${ext(repo+'/tree/e49c2f1a430d9c055cf28c168d2b11d43a3f95d7','实验版本')}${ext(repo+'/blob/e49c2f1a430d9c055cf28c168d2b11d43a3f95d7/contracts/04_research_contract.md','研究目标')}${ext(repo+'/blob/e49c2f1a430d9c055cf28c168d2b11d43a3f95d7/contracts/02_eval_contract.md','评测规则')}</div>
 </article>`
}
function focusTopic(){
 document.querySelectorAll('[data-topic]').forEach(btn=>btn.setAttribute('aria-pressed',String(btn.dataset.topic===selected)))
 $('focus').innerHTML=feature(Q[selected])
}
function render(initial=false){
 const raw=location.hash.slice(1)||'home'
 const here=raw.startsWith('process/')?raw.slice('process/'.length):raw
 if(here==='paper'){$('paper').focus();return}
 const [route,k,p]=here.split('/')
 let nav='home',content,title
 const q=Object.hasOwn(Q,k), b=Object.hasOwn(B,k)
 const extra=lookupRound(k)
 const scoped=!!extra||k==='round'||k==='pwm'||k==='pilot'||(k==='bridge'&&!!bridgeInfo)||(k==='grouping'&&!!groupingInfo)
 if(here==='process'){
   nav='process';title='研究过程 · 任务计划'
   content=selectSeries('process',sysItem()?'window-study/'+sysItem().spec.key:'explore')+processPage()
 }
 else if(route==='research-health'){nav=route;content=healthPage(k,p)}
 else if(route==='algorithm-map'){nav=route;content=algorithmPage(k)}
 else if(route==='benchmark'){nav=route;content=benchmarkPage(here.split('/').slice(1))}
 else if(route==='system-monitor'){nav=route;content=systemPage(k,p)}
 else if(route==='pwm'&&k==='next-full'){nav='routes';title='历史分布预训练';content=nextMethods()}
 else if(route==='pwm'&&k==='window-study'){nav='routes';title='用户状态演化模型 · 窗口复验';content=windowPage(p)}
 else if(here==='routes/predictability'){nav='routes';title='任务可预测性';content=predictabilityPage()}
 else if(route==='routes'&&k==='map'){nav='routes';title='研究路径图';content=researchMap(false,p)}
 else if(route==='routes'&&k==='branches'&&groupingInfo){nav='routes';title='按方向回看实验';content=branchesPage(p)}
 else if(route==='routes'){nav='routes';content=routesPage()}
 else if((route==='timeline'||route==='decisions')&&k==='window-study'&&sysItem(p)){
   nav=route
   const spec=sysItem(p).spec
   title=pages[route]+' · '+windowTitle(spec)
   content=selectSeries(route,'window-study/'+spec.key)+(route==='timeline'?windowPage(spec.key):windowDecision(spec.key))
 }
 else if(route==='timeline'){
   nav='timeline'
   if(scoped)title='实验时间线 · '+(extra?roundName(extra):sequenceName[k])
   content=scoped?stageHistory(k):selectSeries('timeline','explore',b?Number(k):null)+timeline(b?Number(k):null)
 }
 else if(route==='lineage'){nav='timeline';title='并行假设';content=selectSeries('timeline')+lineage()}
 else if(route==='decisions'){
   nav='decisions'
   if(scoped)title='决策回放 · '+(extra?roundName(extra):sequenceName[k])
   content=scoped?reasonHistory(k):selectSeries('decisions','explore',b?Number(k):20)+decisions(b?Number(k):20)
 }
 else if(route==='round'){nav='routes';title='Yambda 跨期验证';content=round()}
 else if(route==='pwm'&&(extra||(!k&&currentRound()))){nav='routes';const r=extra||currentRound();title='用户状态演化模型 · '+roundName(r);content=followPage(r)}
 else if(route==='pwm'&&(!k||k==='grouping')&&groupingInfo){nav='routes';title='用户状态演化模型 · 字段分组';content=groupingRun()}
 else if(route==='pwm'&&!k&&bridgeInfo){nav='routes';title='用户状态演化模型 · 第二轮';content=bridgePage()}
 else if(route==='pwm'&&k==='bridge'){nav='routes';title='组均值与跨周传递';content=bridgePage(p)}
 else if(route==='pwm'&&(k==='yambda'||(!k&&pilotInfo))){nav='routes';title='用户状态演化模型 · Yambda';content=pilotPage()}
 else if(route==='pwm'&&k==='transformer'&&lookupRound('axis')){nav='routes';title='双轴 Transformer 的计算路径';content=transformerPage()}
 else if(route==='pwm'&&k==='baseline-guide'&&groupingInfo){nav='routes';title='GBDT、E 和 J 的来源';content=referencePage(p)}
 else if(route==='pwm'&&k==='agenda'&&groupingInfo){nav='routes';title='用户状态演化模型 · 研究方向';content=agendaPage(p)}
 else if(route==='pwm'){nav='routes';title='用户状态演化模型 · 合成验证';content=pwmPage(k,p)}
 else if(route==='question'&&q){nav='routes';title=Q[k].short;selected=k;content=detail(Q[k],p)}
 else if(route==='model'&&Object.hasOwn(A,k)){title='配置 '+k;content=record(k)}
 else if(route==='run'&&Object.hasOwn(R,k)){title=k;content=record(R[k].arm,k)}
 else if(route==='models'){title='配置索引';failedOnly=k==='failed';lookup='';content=modelIndex()}
 else if(route==='method'){title='口径与证据';content=method()}
 else {if(q)selected=k;content=k?exploreHome():home()}
 if(currentPath&&currentPath!==here)scrollPositions.set(currentPath,scrollY)
 const same=currentPath&&currentPath.split('/')[0]==='home'&&route==='home'&&q
 currentPath=here
 document.title=(title||pages[nav])+' · Panel Lab'
 document.querySelectorAll('nav a').forEach(el=>{
    const active=nav==='timeline'||nav==='decisions'
    if(el.dataset.page==='process')el.href='#process'
    if((active?'process':nav)===el.dataset.page)el.setAttribute('aria-current','page')
    else el.removeAttribute('aria-current')
 })
 const root=$('paper')
 if(!same||!$('focus'))root.innerHTML=content
 else focusTopic()
 if(!initial&&!same)root.focus({preventScroll:true})
 let pos=scrollPositions.get(here)??0
 if(route==='home'&&k&&$('grid'))pos=Math.max(0,$('grid').getBoundingClientRect().top+scrollY-24)
 if(route==='lineage'&&q)pos=Math.max(0,$('line-'+k).getBoundingClientRect().top+scrollY-28)
 if(route==='question'&&p&&document.querySelector('.section-title'))pos=Math.max(0,document.querySelector('.section-title').getBoundingClientRect().top+scrollY-32)
 if(route==='pwm'&&k==='bridge'&&p&&$('bridge-answer')){
   pos=Math.max(0,$('bridge-answer').closest('.bridge-study').getBoundingClientRect().top+scrollY-88)
 }
 if(route==='pwm'&&k==='agenda'&&p&&$('hypothesis-'+p)){
   const item=$('hypothesis-'+p)
   pos=Math.max(0,item.getBoundingClientRect().top+scrollY-46)
   if(!initial)item.focus({preventScroll:true})
 }
 if(!same)window.scrollTo(0,pos)
 // 全屏状态只属于算法地图，离开时解除页面锁定。
 if(route!=='algorithm-map'&&algorithmState.wide){algorithmState.wide=false;document.body.classList.remove('am-locked')}
 if(route==='algorithm-map')algorithmMounted()
 dataStamp()
}
function interactions(){
 const main=$('paper')
 healthEvents(main)
 algorithmEvents(main)
 main.addEventListener('change',event=>{
   const menu=event.target
   if(menu.matches('select[data-samples]')){sysChange(menu);return}
   if(menu.id!=='fork-compare')return
   const area=menu.closest('[data-measures]'),node=pathModel().nodes.find(n=>n.code===area.dataset.measures)
   if(!node||!node.known||!Object.hasOwn(node.arms,menu.value)||node.tag===menu.value)return
   const body=forkComparison(node,menu.value)
   if(body){area.outerHTML=body;$('fork-compare').focus({preventScroll:true})}
 })
 // toggle 事件不冒泡，须在捕获阶段接收。
 main.addEventListener('toggle',event=>{
   if(event.target.id==='home-results')homeOpen=event.target.open
 },true)
 main.addEventListener('click',event=>{
   const btn=event.target.closest('button')
   if(!btn)return
   const oldFocus=btn.matches(':focus-visible')
   if(btn.dataset.homeRound){
     homeRound=Number(btn.dataset.homeRound)
     main.querySelectorAll('[data-home-round]').forEach(b=>b.setAttribute('aria-pressed',String(b===btn)))
     main.querySelectorAll('[data-col]').forEach(c=>c.classList.toggle('on',c.dataset.col===btn.dataset.homeRound))
     $('home-round').innerHTML=homeRoundPanel(homeRounds().find(r=>r.number===homeRound))
     return
   }
   if(btn.hasAttribute('data-back-fork')){
     const chosen=$('research-map').querySelector('[data-fork][aria-pressed=true]')
     chosen?.focus({preventScroll:true})
     chosen?.scrollIntoView({block:'center'})
     return
   }
   if(btn.dataset.fork||btn.dataset.forkTab){pickFork(btn);return}
   if(btn.dataset.room){
     const panel=btn.closest('.bound-study')
     panel.querySelectorAll('button[data-room]').forEach(b=>b.setAttribute('aria-pressed',String(b===btn)))
     $('room-example').innerHTML=roomExample(btn.dataset.room)
     return
   }
   if(btn.dataset.trail){
     const scope=btn.closest('.paired-trail')
     scope.querySelectorAll('[data-trail]').forEach(b=>{
       if(b.dataset.trail===btn.dataset.trail)b.setAttribute('aria-pressed',String(b===btn))
     })
     const selected=t=>scope.querySelector('[data-trail="'+t+'"][aria-pressed="true"]').value
     $('paired-trail').innerHTML=pairedTrailPlot(selected('metric'),selected('reference'))
     return
   }
   if(btn.dataset.bridge){
     const key=bridgeQ(btn.dataset.bridge)[0]
     currentPath='pwm/bridge/'+key
     history.replaceState(null,'','#'+currentPath)
     main.querySelectorAll('[data-bridge]').forEach(b=>b.setAttribute('aria-pressed',String(b===btn)))
     $('bridge-answer').innerHTML=bridgePair(key)
     return
   }
   if(btn.dataset.topic){
     selected=btn.dataset.topic
     history.replaceState(null,'','#home/'+selected)
     currentPath='home/'+selected
     focusTopic()
     if(matchMedia('(max-width: 860px)').matches)$('focus').scrollIntoView({block:'start'})
   }
   if(btn.dataset.measure||btn.dataset.window||btn.dataset.seed!==undefined){
     const before=btn.getBoundingClientRect().top
     const wasOpen=!!$('focus').querySelector('details[open]')
     if(btn.dataset.seed!==undefined)emphasis=emphasis===Number(btn.dataset.seed)?-1:Number(btn.dataset.seed)
     windowKey=btn.dataset.window||windowKey
     measure=btn.dataset.measure||measure
     const query=btn.dataset.seed!==undefined?'[data-seed="'+btn.dataset.seed+'"]':btn.dataset.window?'[data-window="'+windowKey+'"]':'[data-measure="'+measure+'"]'
     focusTopic()
     if(wasOpen)$('focus').querySelector('details').open=true
     const after=main.querySelector(query)
     if(oldFocus)after.focus({preventScroll:true})
     const shift=after.getBoundingClientRect().top-before
     if(Math.abs(shift)>2)scrollBy(0,shift)
   }
 })
 main.addEventListener('change',({target:t})=>{
   if(['tx-mode','tx-week','tx-group'].includes(t.id)){
     if(t.id==='tx-mode')$('tx-results').innerHTML=attentionMetric(lookupRound('axis'),t.value)
     $('tx-view').innerHTML=temporalMap($('tx-mode').value,Number($('tx-week').value),Number($('tx-group').value))
   }
   if(t.id==='reference-picker')location.hash='pwm/baseline-guide'+(t.value?'/'+t.value:'')
   if(t.id==='series-picker')location.hash=publicPath(t.value)
   if(t.id==='bm-dataset'||t.id==='bm-scope')location.hash=t.value
   if(t.id==='compare')location.hash='question/'+selected+'/'+t.value
   if(t.id==='decide-pick')location.hash='process/decisions/'+t.value
   if(t.id==='timeline-pick')location.hash='process/timeline/'+t.value
 })
 main.addEventListener('input',({target:t})=>{
   if(t.id==='query'||t.id==='errors'){
     lookup=$('query').value;failedOnly=$('errors').checked
     $('matches').innerHTML=modelTable()
   }
 })
 for(const event of ['pointerover','focusin','pointerout','focusout']){
   main.addEventListener(event,e=>{
     const point=e.target.closest('[data-info]')
     if(point&&$('readout'))$('readout').textContent=event.endsWith('out')?'EMA 时间常数按有效样本计。点选种子突出曲线，点选数据点查看原值。':point.dataset.info
   })
 }
 if('scrollRestoration' in history)history.scrollRestoration='manual'
 window.addEventListener('hashchange',()=>{if(study)render()})
}
function message(v){
 $('message').textContent=v
}
async function getText(path){
 const abort=new AbortController(),timeout=setTimeout(()=>abort.abort(),15000)
 try{
   const resp=await fetch('./'+path,{cache:'no-store',credentials:'omit',redirect:'error',signal:abort.signal})
   if(!resp.ok)throw Error('无法取得公开快照')
   return await resp.text()
 }finally{clearTimeout(timeout)}
}
async function checksum(raw){
 const hash=await crypto.subtle.digest('SHA-256',new TextEncoder().encode(raw))
 return [...new Uint8Array(hash)].map(v=>v.toString(16).padStart(2,'0')).join('')
}
function dataStamp(){
 const tag=localCopy?'离线快照 · ':''
 const footer=$('stamp')
 if(currentPath.startsWith('algorithm-map')){
   footer.textContent=tag+'算法地图 · 状态取自各路线最近一次已核验快照'
   return
 }
 if(currentPath.startsWith('system-monitor')||/^(pwm|timeline|decisions)\/window-study/.test(currentPath)){
   footer.textContent=tag+(monitorData?'系统快照核对于 '+stamp(new Date(monitorData.at*1000).toISOString())+' 北京时间':'当前版本未收录设备遥测')
   return
 }
 const r=['pwm','pwm/agenda'].includes(currentPath)?currentRound():roundPath(currentPath)
 if(r){
   footer.textContent=tag+r.number+'核对于 '+stamp(r.info.date)+' 北京时间'+(overdue(r.info)?' · 快照超过 2 小时':'')
   return
 }
 if(groupingInfo&&['pwm','pwm/agenda','pwm/grouping','timeline/grouping','decisions/grouping'].includes(currentPath)){
   footer.textContent=tag+'第三轮核对于 '+stamp(groupingInfo.date)+' 北京时间'+(overdue(groupingInfo)?' · 快照超过 2 小时':'')
   return
 }
 if(currentPath.startsWith('pwm/bridge')||(bridgeInfo&&['pwm','timeline/bridge','decisions/bridge'].includes(currentPath))){
   footer.textContent=tag+(bridgeInfo?'第二轮核对于 '+stamp(bridgeInfo.date)+' 北京时间'+(overdue(bridgeInfo)?' · 快照超过 2 小时':''):'第二轮设计 · 无执行快照')
   return
 }
 // 首页与路线页同时展示两份回传，不能共用一条路线的时间。
 if(currentPath.startsWith('research-health')){
   const last=currentRound()?.info??groupingInfo??bridgeInfo??pilotInfo
   footer.textContent=tag+(last?'训练内记录核对于 '+stamp(last.date)+' 北京时间':'只有历史研究摘录')
   return
 }
 if(currentPath==='routes/predictability'){
   footer.textContent=tag+'可预测性诊断 · 训练内推算与旧记录分开展示'
   return
 }
 if(currentPath==='home'||document.querySelector('.route-summary')||currentPath==='routes'){
   footer.textContent=tag+'各路线按各自的证据时间更新'
   return
 }
 const onPilot=pilotInfo&&['pwm','pwm/yambda','timeline/pilot','decisions/pilot'].includes(currentPath)
 const info=onPilot?pilotInfo:statusInfo
 footer.textContent=tag+(onPilot?'五窗训练':'跨期验证')+'更新于 '+stamp(info.date)+' 北京时间'+(overdue(info)?' · 超过 2 小时未更新':'')
}
async function refresh(manual=false){
 if(downloading)return
 downloading=true
 $('refresh').disabled=true
 if(manual)message('正在检查已发布的快照…')
 try{
   const embedded=localCopy?JSON.parse($('embedded').textContent):null
   const next=localCopy?embedded.latest:JSON.parse(await getText('latest.json'))
   if(next.schema!==1||!/^[a-f0-9]{64}$/.test(next.study)||!Number.isFinite(Date.parse(next.formal.date)))throw Error('快照格式不匹配')
   if(shellId!==next.shell||next.study!==pinnedStudy){
     message('页面版本已更新，请刷新浏览器重新加载。')
     return
   }
   if(statusInfo&&Date.parse(next.formal.date)<Date.parse(statusInfo.date))throw Error('快照滞后')
   const pilot=next.pilot
   if(pilot&&(pilot.study!=='b98f05b3980ae27a0fe297c3cc8c1bc831c657e234b838ee649f120dc44fa2df'||!Number.isFinite(Date.parse(pilot.date))||
     pilot.queries!==0||pilot.predictions!==0||!Array.isArray(pilot.rows)||pilot.rows.length!==21||
     pilot.rows.some((r,i)=>r.arm!==pilotDesign[Math.floor(i/3)][0]||r.seed!==seeds[i%3]||!Object.hasOwn(pilotState,r.state))))throw Error('五窗快照不匹配')
   if(pilotInfo&&(!pilot||Date.parse(pilot.date)<Date.parse(pilotInfo.date)||(pilotInfo.verified&&!pilot.verified)))throw Error('五窗快照滞后')
   const bridge=next.bridge
   checkBridge(bridge,pilot,bridgeInfo)
   const grouping=next.grouping
   checkGrouping(grouping,bridge,pilot,groupingInfo)
   const latest=checkFollowups(next.followups===undefined?[]:next.followups,pilot,bridge,grouping)
   const resources=await systemMonitor.validate(next.system,monitorSnapshot,systemCatalog,plans,
     [pilot,bridge,grouping,...latest.map(r=>r.info)],checkTraining,checksum)
   const telemetryChanged=JSON.stringify(systemMonitor.visible(resources,Math.floor(Date.now()/1000)))!==JSON.stringify(monitorData)
   const checkedReview=await matchesReview(pilot)
   const aligned=await checkedTreeRuns([bridge,grouping,...latest.map(item=>item.info)])
   const pilotChanged=JSON.stringify(pilot)!==JSON.stringify(pilotInfo)||JSON.stringify(bridge)!==JSON.stringify(bridgeInfo)||
     JSON.stringify(grouping)!==JSON.stringify(groupingInfo)||JSON.stringify(latest)!==JSON.stringify(followups)
   const start=!study, changed=telemetryChanged||pilotChanged||JSON.stringify(next.formal)!==JSON.stringify(statusInfo)||revision!==next.study
   if(revision!==next.study){
     const path='study-'+next.study+'.json'
     const raw=localCopy?embedded.raw:await getText(path)
     if(await checksum(raw)!==next.study)throw Error('公开摘录校验不匹配')
     const data=JSON.parse(raw)
     if(data.edition!=='yambda-5b-20261219')throw Error('研究版本不符')
     loadStudy(data);revision=next.study
     if(!localCopy){$('raw-data').href='./'+path;$('raw-data').hidden=false}
   }
   statusInfo=next.formal
   pilotInfo=pilot
   bridgeInfo=bridge
   groupingInfo=grouping
   followups=latest
   setMonitor(resources)
   treeRuns=aligned
   reviewMatches=checkedReview
   if(start)render(true)
   else if(changed&&(currentPath==='process'||currentPath.startsWith('benchmark')||currentPath.startsWith('algorithm-map')||currentPath.startsWith('research-health')||currentPath.startsWith('system-monitor')||
     /^(pwm|timeline|decisions)\/window-study/.test(currentPath)||currentPath==='home'||['routes','routes/predictability','round','timeline/round','decisions/round'].includes(currentPath)||
     (pilotChanged&&(currentPath.startsWith('routes/map')||['pwm','pwm/agenda','pwm/yambda','timeline/pilot','decisions/pilot','timeline/bridge','decisions/bridge','timeline/grouping','decisions/grouping','pwm/grouping','pwm/bundle','pwm/groups'].includes(currentPath)||roundPath(currentPath)||currentPath.startsWith('pwm/bridge')||currentPath.startsWith('pwm/agenda/')||currentPath.startsWith('pwm/baseline-guide'))))){
     const scroll=scrollY, opened=[...$('paper').querySelectorAll('details')].map(d=>d.open)
     const active=document.activeElement?.id, roundFocus=document.activeElement?.dataset.homeRound
     // 进度轮询不应覆盖负责人正在整理的本地笔记。切换页面后不持久化。
     const draft=$('rh-brief')
     render(true)
     if(draft&&draft.value!==draft.defaultValue&&$('rh-brief')){
       const next=$('rh-brief')
       next.value=draft.value
       next.setSelectionRange(draft.selectionStart,draft.selectionEnd)
     }
     $('paper').querySelectorAll('details').forEach((d,i)=>{d.open=!!opened[i]})
     if(active)$(active)?.focus({preventScroll:true})
     if(roundFocus)document.querySelector('[data-home-round="'+roundFocus+'"]')?.focus({preventScroll:true})
     window.scrollTo(0,scroll)
   }
   // 07 §5.4。数据没变时快照也会过期，首页的当前实验要跟着改口。
   const current=$('home-current')
   if(current&&!start){
     const fresh=document.createElement('div')
     fresh.innerHTML=homeCurrent()
     if(fresh.innerHTML!==current.innerHTML)current.innerHTML=fresh.innerHTML
   }
   // 只更新概览中的进度片段，保留当前问题、键盘焦点与滚动位置。
   const summary=document.querySelector('.route-summary')
   if(summary&&!start){
     const focused=summary.contains(document.activeElement)?document.activeElement.hash:null
     const forkFocus=summary.contains(document.activeElement)?document.activeElement.dataset.fork:null
     if(changed||overdue(statusInfo)||(pilot&&overdue(pilot))||(bridge&&overdue(bridge))||(grouping&&overdue(grouping))||(currentRound()&&overdue(currentRound().info))){
       summary.outerHTML=directionsHome()
       if(forkFocus)Array.from(document.querySelectorAll('.route-summary [data-fork]')).find(el=>el.dataset.fork===forkFocus)?.focus({preventScroll:true})
       if(focused)Array.from(document.querySelectorAll('.route-summary a')).find(el=>el.hash===focused)?.focus({preventScroll:true})
     }
   }
   dataStamp()
   message(!start&&changed?'记录已更新至 '+stamp(pilotChanged&&pilot?(currentRound()?.info??grouping??bridge??pilot).date:statusInfo.date)+' 北京时间。':manual?'已检查，当前为最新发布的快照。':'')
 }catch(_){
   message(study?'更新暂时不可用，已保留上一次核对过的快照。':'未能核对公开快照。请稍后重试或刷新页面。')
   if(!study)$('paper').innerHTML='<p class="loading">研究记录暂不可用。未读取到数据，不能推断实验没有运行。</p>'
 }finally{
   downloading=false;$('refresh').disabled=false
 }
}
interactions()
$('refresh').hidden=localCopy
$('refresh').addEventListener('click',()=>refresh(true))
if(!localCopy){
 setInterval(()=>{
   if(document.hidden)return
   // 网络中断时同样要让旧进度过期。沿用页面现有刷新节奏，不另发请求。
   if(currentPath==='process'){
     const panel=document.querySelector('.work')
     const stage=workView(workPlan,monitorData,systemCatalog.studies,Date.now()/1000).stage
     if(panel&&panel.dataset.stage!==stage)render(true)
   }
   refresh()
 },90000)
 document.addEventListener('visibilitychange',()=>{if(!document.hidden)refresh()})
}
refresh()
