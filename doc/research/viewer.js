'use strict'
// 07§5：只显示公开摘录。配对方向来自逐种子报告，判定只使用已回传的结论。
const $ = id => document.getElementById(id)
const localCopy = !!$('embedded')
const pinnedStudy = document.currentScript.dataset.study
const shellId = document.currentScript.dataset.release
const pages = {home:'现状',research:'研究问题','algorithm-map':'算法地图','research-health':'科研效能',benchmark:'模型评测',formal:'跨期与锁定',controls:'对照说明',lines:'研究路线','system-monitor':'运行与效能',archive:'早期档案',routes:'研究历程',process:'任务计划',timeline:'实验时间线',decisions:'决策回放'}
const seeds = [17,29,43]
const repo = 'https://github.com/risogorrindo634-commits/panel-lab'
const safe = v => String(v).replace(/[&<>"']/g,k=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[k]))
const num = (v,n=6) => Number.isFinite(v) ? v.toFixed(n) : '—'
const idB = id => 'B'+String(id).padStart(2,'0')
const time = (t,n=8) => new Date((t+28800)*1000).toISOString().slice(11,11+n)
const stamp = s => new Date(Date.parse(s)+28800000).toISOString().slice(0,19).replace('T',' ')
const publicPath=key=>/^(timeline|decisions|lineage)(\/|$)/.test(key)?'process/'+key:key
const a = (route,txt,cl='') => `<a class="${cl}" href="#${safe(publicPath(route))}">${safe(txt)}</a>`
// 下面两份目录由 python3 doc/research/catalogs.py 从 datasets.json 和 registry-history.json 同步，勿手改。
// <page-catalogs>
const datasetCatalog={"main":"yambda_5b","datasets":[{"key":"yambda_5b","name":"Yambda 5B","about":"音乐收听","task":"drop_50","action":"收听","rule":"一首歌播放到 50% 或以上，计 1 次有效收听。","features":"喜欢、不喜欢及撤销操作只作历史特征。","source":"yambda.py#L105-L106","tasks":{"drop_50":"未来 4 周有效收听次数比最近 4 周下降超过 50%","drop_75":"未来 4 周有效收听次数比最近 4 周下降超过 75%","drop_days_50":"未来 4 周有效收听天数比最近 4 周下降超过 50%"},"caveat":null},{"key":"vk_lsvd","name":"VK-LSVD","about":"短视频观看","task":"drop_50","action":"观看","rule":"观看时长达到视频时长的一半，计 1 次有效观看。","features":"观看超过 10 秒、点赞、点踩、分享、收藏、点击作者和打开评论只作历史特征。","source":"vk_complete.py#L80-L88","tasks":{"drop_50":"未来 4 周有效观看次数比最近 4 周下降超过 50%"},"caveat":{"title":"时间边界待核实","text":"同一用户和视频只有一条记录，时长可累计多次观看。尚不能确认历史周的数值当周就已可见。原任务保留，不据此判断跨期收益。","link":"https://arxiv.org/pdf/2602.04567#page=3","label":"查看作者的数据说明 →"}}]}
const routeSeeds=[{"title":"时序预训练与迁移","aim":"让时序 Transformer 先读历史做预训练，再迁移到下降预测，先稳定胜过匹配的随机初始化，再追平同输入强树。","parent":null,"factors":[]},{"title":"微调学习率与冻结","aim":"微调时怎样保住预训练学到的表示：学习率、冻结轮数和辅助目标。","parent":"时序预训练与迁移","factors":["finetune.lr","finetune.freeze_epochs","finetune.scheduler","finetune.history_aux"]},{"title":"预训练目标","aim":"预训练时预测什么，才能让下游任务得益。","parent":"时序预训练与迁移","factors":["pretrain.objective","pretrain.epochs"]},{"title":"输入编码与骨干结构","aim":"数值怎样编码、字段怎样分组、骨干用哪种注意力。","parent":"时序预训练与迁移","factors":["model.tokenizer","model.group_size","model.backbone"]}]
// </page-catalogs>
const nextRoute='routes/next',nextTitle='NEXT 研究'
const nextLink=(cl='')=>a(nextRoute,nextTitle+' →',cl)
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
let researchFeed=null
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
 return '<div><div class="eyebrow">SCOPE</div><h2>数据与口径</h2><dl class="hm-dl">'+
   '<div><dt>科研愿景</dt><dd>'+safe(missionCatalog.aim)+'</dd></div>'+
   [['数据','Yambda 5B，训练截至第 11、13、15、17、19 周的五个窗口'],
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
 if(!item)return '<div class="eyebrow">LATEST</div><h2>最近一批实验</h2><p class="tree-wait">当前版本未收录执行快照。</p>'+a('process','任务计划 →')
 const {spec,run,q}=item, mechanism=windowMechanism(spec)
 // 只有快照里确有在途且未过期时才叫“当前实验”，历史批次不能读成正在运行。
 const running=missionCore.batchState(run,q,overdue(run))==='running'
 // 07 §5.4。状态与研究路线页共用 windowOutcome，排队、执行、停发和过期在两处同一口径。
 const [,label,why]=windowOutcome(item)
 const state='<b class="hm-main">'+safe(label)+'</b>'+(run.stop?'，原因待核对':run.verified?'。'+safe(why):'')
 const counts=run.rows.length+' 项中成功 '+q.settled+'，失败 '+q.failed+'，执行中 '+q.started+'，已预留 '+q.reserved+'，'+(run.stop?'未派发 ':'排队 ')+q.queued
 return '<div class="eyebrow">'+(running?'NOW':'LATEST')+'</div><h2>'+(running?'当前实验：':'最近一批实验：')+safe(windowTitle(spec))+'</h2><p>'+safe(windowQuestion(spec))+'</p><dl class="hm-dl">'+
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
 if(researchBook)return rgHome()
 return intro('现状',missionCatalog.vision)+tip('这份快照没有研究登记，无法给出现状','研究主机下次同步后会出现。登记之前的实验见'+a('archive','早期档案')+'。')
}
// 07 §5.4。登记之前的实验、手写路线和旧统计都收在这里，只作历史，不影响现状页的目标与状态。
function archiveHome(){
 const problem=(title,body,url,link)=>'<article><h3>'+title+'</h3><p>'+body+'</p>'+a(url,link)+'</article>'
 const state=missionState()
 const early=missionSummary(state)+
   '<section class="hm-two hm-rule hm-lead">'+homeGoals()+'<div id="home-current">'+homeCurrent()+'</div></section>'+
   homeResults()+
   '<section class="hm-open"><h2>还没有答案的问题</h2><div>'+
   problem('只靠历史行为，能领先 '+msThreshold(missionCatalog.challenge.threshold)+' AUC 吗？','任务本身的可预测上限还没有论证。','routes/predictability','必要条件与反例 →')+
   problem('状态模型和主力神经网络模型 E 的差别从哪来？','逐轮的假设、反例和停止条件。','pwm/agenda','假设与停止条件 →')+
   problem('共享头下该放几个任务？','神经网络路线的下一步，按原计划先做这组比较。','process/decisions/round','路由规则 →')+
   '</div></section>'+
   '<div class="links hm-more">'+a('routes','研究路线')+a('process/decisions','决策回放')+a('models','配置索引')+a('home/list','研究全景与早期神经网络探索')+'</div>'
 // 没有登记的旧快照里，只有这里能看到当时推导的目标。有登记后目标只在现状页显示。
 return selectSeries('archive')+intro('研究 / 早期档案','早期档案','统一登记启用之前的窗口实验、手写路线和旧统计。用来查历史，不用来判断现状。')+
   '<div class="rg-shelf">'+[['routes/early','早期路线','当时归纳的几条主线、发现和演进图。'],[nextRoute,nextTitle,'预训练路线的方法说明，写到第 61 批。'],
     ['process','任务计划','12 月 22 日前后的课题和工程排期。'],['timeline','实验时间线','逐批执行顺序和结算。'],['decisions','决策回放','每批当时怎么取舍，依据是什么。'],
     ['research-health/history','早期科研健康度','按轮次统计的投入、结论和重复。'],[bmEarly,'早期训练内基准','五窗与窗口复验的逐轮读数。'],['home/list','训练探索','早期神经网络的逐个问题。']]
     .map(([url,name,text])=>'<article>'+a(url,name)+'<p>'+text+'</p></article>').join('')+'</div>'+
   (researchBook?'':missionHero(state)+missionRoute(state))+early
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

function directionsHome(){
 return `<section class="route-summary" aria-label="并行研究路线">
 ${healthSummary()}
 ${systemTeaser()}
 ${researchHome()}
 ${researchMap()}
 <div class="linehead"><h2>两条建模路线与一项诊断</h2>${a('routes/graph','查看全部分支 →')}</div>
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
 return `<div class="crumb">${a('routes','← 研究路线')}<span>/</span>还没有答案的前提问题</div>`+intro('研究路线','任务可预测性','跨期比较检验模型能否胜出。这里先问，单靠已知历史，达到目标需要纠正多少排序？')+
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
 return `<div class="crumb">${a('benchmark/controls','← 对照说明')}<span>/</span>E、J 与强树的来源</div>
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
 return '<section class="paper">'+intro('研究历程   /   研究路线   /   Transformer 时序预训练与迁移',nextTitle,
   '从冻结策略到字段分组，比较同一人群、同一批种子下的预训练与随机初始化。训练内结果只用于选择下一步实验。',a('routes/line/pretrain','← 返回预训练路线'))+
   '<h2>第 61 批 · 冻结骨干的效果取决于任务</h2>'+
   '<p>Yambda 5B · W15 训练内留出 · 3 个种子 · 54 次训练和 54 次独立推理 · 1.245 卡时。表中两组差值均以两轮全冻结为候选。</p>'+
   table(['任务','全冻结 AUC','全冻结 AP','对匹配随机 ΔAUC','对只冻首轮 ΔAUC','对只冻首轮 ΔAP'],[
    ['drop_50','0.708441','0.370964','+0.031374','+0.012725','+0.026110'],
    ['drop_75','0.734412','0.219583','+0.016726','−0.007432','−0.011512'],
    ['drop_days_50','0.750861','0.281719','+0.028093','−0.008533','+0.007824']])+
   '<p>仅第一项任务稳定胜出。保留该任务的全冻结候选，停止向全部任务推广。下一题使用首轮冻结，比较每 8 列一组与语义组。各自配对随机初始化，检验收益来自结构还是预训练。已同步补齐完整参考方案与反向消融、微调行为事件辅助四臂（A/B/C/D + 继承/重初始化）以及同结构充分监督强对照 B（六臂体系与双预算），均已实现与冻结登记，真实昇腾排期尚待执行。</p>'+
   '<div class="links">'+ext(repo+'/blob/main/doc/algorithms/next-alignment.md','查看回传摘要、P1 方案与限制')+
    a('algorithm-map/d3.groups.grain','字段粒度')+a('algorithm-map/d4.block.capacity-next','容量')+a('algorithm-map/d6.dist.events','事件监督')+
    a('algorithm-map/d6.dist.reference','完整参考方案')+a('algorithm-map/d7.joint.events-aux','事件辅助四臂')+a('algorithm-map/d7.lowlr.strong-b','强监督对照 B')+'</div>'+
   '<h2>早期配对实验与执行快照</h2>'+evidence+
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
 // 07§5。早期档案的各页共用一条切换栏。只有时间线和决策回放按研究记录分页，换视图时保留所选批次。
 const views=['timeline','decisions']
 const modes=[['archive','概览'],['routes/early','早期路线'],['process','任务计划'],['timeline','实验时间线'],['decisions','决策回放'],['research-health/history','科研健康度'],[bmEarly,'训练内基准']].map(([name,label])=>
   `<a href="#${safe(views.includes(name)?publicPath(name+suffix):name)}"${tab===name||tab==='routes'&&name==='routes/early'?' aria-current="page"':''}>${label}</a>`).join('')
 const picker=!views.includes(tab)?'':pick('series-picker','研究记录',options,current==='explore'?tab:tab+'/'+current)
 return `<div class="area-switch"><div class="process-tabs" role="group" aria-label="早期档案视图">${modes}</div>${picker}</div>`
}
const way=(url,name,desc,state='')=>`<a class="way" href="#${publicPath(url)}">
 <span><strong>${safe(name)}</strong>${state}</span><p>${safe(desc)}</p>${arrow}</a>`
// ——— 科研主线（07§5）———
// 下面的登记是 mainlines.json 的副本。改登记后运行 python3 doc/research/mainline.py 同步，勿手改。
// <mainline-catalog>
const mainlineCatalog={"asOf":"2026-12-24","position":"训练内已小幅超过强树；唯一一次跨期判定为持平；独立锁定还没有结果。距最终挑战（每个判定期和锁定期都领先两个强树对照超过 0.2）仍很远。","findings":[{"line":"readout","title":"监督窗越密，每个模型都更好","reading":"dense_vs_sparse","note":"样本量与训练步数同时增加，原因没有拆开"},{"line":"columns","title":"逐列信息直达输出，超过主网","reading":"projection_main","note":"探索性发现，待复验"},{"line":"pretrain","title":"NEXT 原预训练配方出现负迁移","reading":"next_init","note":"限早期两窗、反向梯度修复前的版本；之后冻结骨干复验记录为过 G0，不能据此否定预训练方向"}],"priorities":{"declared":"2026-12-24","source":"研究负责人指示","basis":"按长期算法突破、科学问题价值和迁移潜力排序，不按短期指标收益排序","reviewedThrough":"y11lr"},"next":[{"line":"pretrain","priority":"P0","goal":"G1","title":"突破 G1：预训练模型追平同输入强树","why":"迁移有没有实际价值看这一关。记录显示树对照已清账，读数未公开，是否达到未知"},{"line":"readout","priority":"P1","title":"验证密集监督的独立贡献","why":"把监督密度、样本量和训练步数分开；现在提升最大，原因还没拆开"},{"line":"columns","priority":"P1","title":"复验逐列直投机制","why":"验证它的独立贡献和跨期泛化；目前只有训练内探索性结果"},{"line":"ema","priority":"P2","title":"复用参数平均，优化训练配方","why":"成本低、早期反复有效，当前主网配方还没有开启"}],"lines":[{"id":"readout","outcome":{"state":"works","cause":null,"text":"总量读出和连续九周监督在训练内各种子一致提高。跨期还没有验证，监督密度和样本量各自的贡献也没有拆开。"},"title":"简单读出 + 密集监督","question":"状态演化模型缺什么，才能追上现有主网和强树？","finding":"结构越改越复杂没有收益。把有效播放总量直接交给输出层，再用连续九周做监督，各种子两项指标一致提高。","value":"proven","valueText":"已见效 · 待跨期复验","ladder":{"train":"yes","cross":"none","locked":"none"},"headline":[{"reading":"dense_vs_sparse","label":"连续九窗 对 错开三窗"},{"reading":"volume_total","label":"加上总量读出"}],"assets":["连续九周密集监督","四周有效播放总量读出","字段分十个语义组"],"hypothesis":{"text":"用户状态需要专门的状态令牌和跨周注意力来演化","verdict":"failed","reading":"state_vs_capacity","evidence":[{"file":"doc/pwm/yambda-01.md","quote":"停止追加当前完整 PWM 配置。"}]},"discoveries":[{"text":"换成字段组均值传递和读出就明显回升，没有证据说明收益主要来自跨周访问","reading":"mean_vs_token","evidence":[{"file":"doc/pwm/yambda-02.md","quote":"没有证据说明组均值主要靠跨周访问起作用。"}]},{"text":"监督窗越密、越连续，所有模型都更好","reading":"dense_vs_sparse","evidence":[{"file":"doc/pwm/yambda-18.md","quote":"监督重叠、训练行数、样本新旧和更新步数一起改变，无法从中分离单一原因。"}]}],"next":"先把监督密度、样本量和训练步数分开验证，再换时间段跨期复验并补齐强树对照。","nextEvidence":[{"file":"doc/pwm/yambda-18.md","quote":"无法从中分离单一原因"},{"file":"doc/pwm/yambda-18.md","quote":"仍没有匹配的强树结果"}],"nodes":[{"id":"token","row":0,"lane":0,"from":[],"kind":"fail","short":"状态令牌网络","title":"起点：跨周状态演化网络","note":"带状态令牌和跨周注意力的原型，不如容量相近的对照","rounds":["pilot"],"reading":"state_vs_capacity","evidence":[{"file":"doc/pwm/yambda-01.md","quote":"停止追加当前完整 PWM 配置。"}]},{"id":"mean","row":1,"lane":0,"from":["token"],"kind":"find","short":"组均值读出","title":"改用字段组均值传递和读出","note":"意外回升；看不出好处来自跨周传递","rounds":["pilot","bridge","grouping"],"reading":"mean_vs_token","evidence":[{"file":"doc/pwm/yambda-01.md","quote":"改用组均值后，两项指标在三个种子上均改善"},{"file":"doc/pwm/yambda-02.md","quote":"没有证据说明组均值主要靠跨周访问起作用。"}]},{"id":"structures","row":2,"lane":0,"from":["mean"],"kind":"fail","short":"十轮结构改造","title":"继续改结构：数值刻度、记忆、相似周、分组注意力…","note":"十轮主方案没有一个稳定超过组均值原型","rounds":["windows","grid","history","memory","match","pool","axis","paths","contrast","refine"],"reading":"structures","evidence":[{"file":"doc/pwm/yambda-14.md","quote":"按登记规则保留 N"}]},{"id":"delta","row":2,"lane":1,"from":["mean"],"kind":"find","short":"单周变化","title":"支线：加入单周变化","note":"排序提高，训练内也高过强树","rounds":["windows"],"reading":"delta1","evidence":[{"file":"doc/pwm/yambda-14.md","quote":"两项都曾在同一末窗的三个种子上超过训练内强树。"}]},{"id":"total","row":3,"lane":0,"from":["structures"],"kind":"turn","short":"转向总量读出","title":"转向：有效播放总量直接接到输出层","note":"先接完整计数支路，再简化为只留四周总量与变化，效果更好","rounds":["volume"],"reading":"volume_total","evidence":[{"file":"doc/pwm/yambda-11.md","quote":"保留四周总量与变化的 AV 在三个种子上都超过完整支路 AK。"}]},{"id":"combine","row":4,"lane":1,"from":["total","delta"],"kind":"fail","short":"两者叠加","title":"汇合：总量读出再叠加单周变化","note":"两条有效信号叠在一起，没有额外收益","rounds":["weekpair","y9"],"reading":"volume_delta","evidence":[{"file":"doc/pwm/yambda-16.md","quote":"两条信号分别有效，直接组合却不稳定。"}]},{"id":"windows","row":4,"lane":0,"from":["total"],"kind":"find","short":"连续九窗监督","title":"改训练窗口：连续九周监督最好","note":"八个模型、三个种子，两项指标全部更高","rounds":["y9","y3","y4"],"reading":"dense_vs_sparse","evidence":[{"file":"doc/pwm/yambda-18.md","quote":"继续使用密集九窗。"}]}]},{"id":"columns","outcome":{"state":"pause","cause":"priority","text":"训练内全部种子超过主网，但只是探索性发现，还没有复验。投入排序在预训练路线之后。"},"title":"逐列信息直达输出","question":"有了总量读出以后，还能从哪里拿到新信号？","finding":"多数新信号无效。把每一列的直接投影按组保留后，状态模型在全部种子、两项指标上超过主网和对照。","value":"promising","valueText":"最有潜力 · 探索性","ladder":{"train":"yes","cross":"none","locked":"none"},"headline":[{"reading":"projection_main","label":"对主网与对照"},{"reading":"projection_total","label":"对总量读出"}],"assets":["逐列直投残差（候选，待复验）"],"hypothesis":{"text":"让每组拿到语义对应的那几列信号，是收益来源","verdict":"failed","reading":"projection_align","evidence":[{"file":"doc/pwm/yambda-21.md","quote":"不能据此认定原先的语义对应是收益来源。"}]},"discoveries":[{"text":"让各组保留不同的增量本身就有效，超过主网和对照（主判据没通过，需复验）","reading":"projection_main","evidence":[{"file":"doc/pwm/yambda-21.md","quote":"这里报告完整对照，即使主判据失败也不删掉有价值的正结果。"}]},{"text":"按回访间隔调整注意力是第二条线索","reading":"return_bias","evidence":[{"file":"doc/pwm/yambda-20.md","quote":"最清楚的正向证据出现在 RT 对 RG。"}]}],"next":"控制增量幅度后复验，分清“组间差异”和“语义位置”，通过后做跨期。","nextEvidence":[{"file":"doc/pwm/yambda-21.md","quote":"新假设应当控制增量幅度"}],"algorithms":["d3.column.projection","d4.tsffn.readout"],"nodes":[{"id":"base","row":0,"lane":0,"from":[],"kind":"start","short":"总量读出基线","title":"起点：总量读出 + 连续九窗","note":"承接上一条主线的工作配置","rounds":["y9"],"evidence":[{"file":"doc/pwm/yambda-19.md","quote":"固定第 11–19 周的九个锚点"}]},{"id":"return","row":1,"lane":0,"from":["base"],"kind":"open","short":"回访间隔","title":"日级回访间隔","note":"AP 三个种子都提高，AUC 没有一起提高","rounds":["y9c"],"reading":"return_main","evidence":[{"file":"doc/pwm/yambda-20.md","quote":"RT 相对 E、J 的三个种子都提高了 AP，但三个种子的 AUC 都下降。"}]},{"id":"others","row":1,"lane":1,"from":["base"],"kind":"fail","short":"周期类信号","title":"个人波动、周内对齐、减半界线","note":"都没能稳定超过总量读出，停止加深","rounds":["y9r","y9p","y9t"],"reading":"other_signals","evidence":[{"file":"doc/pwm/yambda-23.md","quote":"停止加深本组合。"}]},{"id":"projection","row":2,"lane":0,"from":["return"],"kind":"find","short":"逐列直投","title":"逐列直投残差，按组保留","note":"全部种子、两项指标超过主网和对照","rounds":["y9z"],"reading":"projection_sole","evidence":[{"file":"doc/pwm/yambda-21.md","quote":"三个种子上，ZL 相对 E 和 J 的两项指标都更高。"}]},{"id":"verify","row":3,"lane":0,"from":["projection"],"kind":"next","short":"待复验","title":"下一步：控制幅度复验，再做跨期","note":"算法地图把它列为 P1 方向","rounds":[],"evidence":[{"file":"doc/pwm/yambda-21.md","quote":"新假设应当控制增量幅度"}]},{"id":"align","row":3,"lane":1,"from":["projection"],"kind":"fail","short":"语义解释未过","title":"错位对照：语义解释不成立","note":"把增量挪到相邻组，结果没有稳定变差","rounds":["y9z"],"reading":"projection_align","evidence":[{"file":"doc/pwm/yambda-21.md","quote":"不能据此认定原先的语义对应是收益来源。"}]}]},{"id":"pretrain","outcome":{"state":"active","cause":null,"text":"原预训练配方在两个窗口都不如随机初始化，已停止。改为冻结骨干等做法后继续研究，现状见上面的演进路径。"},"title":"Transformer 时序预训练与迁移","question":"先让时序 Transformer 读历史做预训练，能否超过随机初始化和现有主网？这是项目的核心目标。","finding":"NEXT 原预训练配方出现负迁移。改为冻结骨干后，记录为两个窗口高过同样冻结的随机初始化（训练内 G0）。能否追平同输入强树，还没有公开读数。","value":"promising","valueText":"核心目标 · G0 记录已过","ladder":{"train":"reported","cross":"none","locked":"none"},"headline":[{"reading":"next_init","label":"原配方 对 随机初始化（修复前版本）"},{"reading":"next_vs_main","label":"原配方 对 主网（修复前版本）"}],"caveat":{"text":"本卡两个读数来自末次状态反向梯度修复前的版本，只对应原配方，不代表预训练方向无效。之后各批只有合入记录，读数未公开，本页没有核对。","evidence":[{"file":"doc/pwm/yambda-29.md","quote":"机制结论限于当时的实现"},{"file":"doc/research/next-records.md","quote":"回传原件和逐种子读数不在本仓库"}]},"assets":["暂无算法机制","末次状态反向偏差的工程修复"],"hypothesis":{"text":"原配方：继承两轮历史预训练的权重、再全量微调，能提高下降预测","verdict":"failed","reading":"next_init","evidence":[{"file":"doc/pwm/yambda-29.md","quote":"固定微调配方后，继承预训练权重的 NI 在三个种子的 AUC 和 AP 上都落后随机初始化 NR。"}]},"discoveries":[{"text":"不做预训练时，这套微调配方本身就弱于原监督配方（冻结、优化器等差异没有拆开）","reading":"next_recipe","evidence":[{"file":"doc/pwm/next_rate.md","quote":"即使都从随机权重开始，改用微调配方的 NR 仍比 NJ 低 0.021725。"}]},{"text":"修复后的几批记录显示，全量微调仍没有稳定超过随机初始化","evidence":[{"file":"doc/research/next-records.md","quote":"两档微调学习率都未稳定消除负迁移"}]},{"text":"解冻后保留历史辅助目标略有帮助，第二个窗口方向不一","reading":"next_aux","evidence":[{"file":"doc/pwm/yambda-29.md","quote":"种子 29 同时降低 AUC 和 AP"}]}],"next":"取回同输入强树对照的读数判定 G1，连同冻结骨干复验一起发布进公开快照。","nextEvidence":[{"file":"doc/algorithms/station.md","quote":"随后每窗对树的平均 ΔAUC 都达到零才记 G1"},{"file":"doc/research/next-records.md","quote":"同输入强树对照已清账，读数没有写进仓库"}],"algorithms":["d7.lpft.probe","d7.plasticity.probe","d6.jepa.panel"],"nodes":[{"id":"design","row":0,"lane":0,"from":[],"kind":"start","short":"两轮预训练","title":"起点：历史预训练两轮，再微调","note":"对照：同结构随机初始化","rounds":["yf"],"evidence":[{"file":"doc/pwm/yambda-24.md","quote":"两轮历史字段分布预测能否改善未来四周有效播放量减半的预测？"}]},{"id":"last","row":1,"lane":0,"from":["design"],"kind":"fail","short":"末窗不如随机","title":"最新窗口：预训练不如随机初始化","note":"三个种子两项指标全部更低","rounds":["yf"],"reading":"next_init_last","evidence":[{"file":"doc/pwm/yambda-24.md","quote":"NI 对 NR 的 AUC 下降 0.006197，AP 下降 0.008807，三个种子均下降。"}]},{"id":"early","row":2,"lane":0,"from":["last"],"kind":"fail","short":"更早窗口复现","title":"换更早窗口：结论重现","note":"预训练仍然更差","rounds":["y11"],"reading":"next_init_early","evidence":[{"file":"doc/pwm/yambda-29.md","quote":"固定微调配方后，继承预训练权重的 NI 在三个种子的 AUC 和 AP 上都落后随机初始化 NR。"}]},{"id":"abort","row":2,"lane":1,"from":["last"],"kind":"tech","short":"中间窗口中止","title":"中间窗口：执行故障中止","note":"不能支持也不能排除","rounds":["y15"],"evidence":[{"file":"doc/pwm/yambda-27.md","quote":"本批因执行故障中止，不能支持或排除研究假设。"}]},{"id":"recipe","row":3,"lane":0,"from":["early"],"kind":"find","short":"微调配方偏弱","title":"意外发现：微调配方本身就偏弱","note":"不做预训练也落后原监督配方，差距不能全归给预训练","rounds":["yf","y11"],"reading":"next_recipe","evidence":[{"file":"doc/pwm/next_rate.md","quote":"即使都从随机权重开始，改用微调配方的 NR 仍比 NJ 低 0.021725。"}]},{"id":"rate","row":4,"lane":0,"from":["recipe"],"kind":"open","short":"查学习率与冻结","title":"转查学习率、冻结和预训练目标","note":"首批配对中止；之后的记录里全量微调仍没稳定胜过随机","rounds":["y11lr"],"evidence":[{"file":"doc/research/algorithm-map.json","quote":"指标未公开发布"},{"file":"doc/research/next-records.md","quote":"两档微调学习率都未稳定消除负迁移"}]},{"id":"frozen","row":5,"lane":0,"from":["rate"],"kind":"reported","short":"冻结骨干复验","title":"冻结骨干短微调：记录为两个窗口通过 G0","note":"读数还没进公开快照，本页没有核对","rounds":[],"evidence":[{"reported":"G0"}]}]},{"id":"ema","outcome":{"state":"works","cause":null,"text":"参数平均在多数结构上训练内一致提高，已沉淀为可复用的训练配方。当前主网还没有开启，跨期也没有验证。"},"title":"权重参数平均，让结果更稳","question":"用一份权重的指数平均，能否稳定提高排序？平均多长合适？","finding":"开启后多数结构两项指标都提高；平均窗口延长到一至两个训练轮，多个结构、每个种子继续提高。","value":"asset","valueText":"已沉淀 · 主网尚未开启","ladder":{"train":"yes","cross":"none","locked":"none"},"headline":[{"reading":"ema_repr","label":"开启参数平均"},{"reading":"ema_total","label":"再延长到两个训练轮"}],"assets":["一至两个训练轮样本量的权重参数平均"],"hypothesis":{"text":"按完整训练轮延长平均窗口，收益能跨结构复现","verdict":"held","reading":"ema_longer","evidence":[{"question":"H07","field":"finding","quote":"三窗、五窗从 46.6 万样本增至一轮，再延至两轮，各三个种子的 AUC 和 AP 均提高。"}]},"discoveries":[{"text":"现在的主网配方没有开启参数平均，能否在主网上复现还没验证","evidence":[{"file":"recipes/joint_E.json","absent":"ema_samples"}]}],"next":"在当前主网上做一次开和关的配对，再按同一协议做跨期复验。","nextEvidence":[{"question":"H07","field":"next","quote":"按同一协议做时间外复验。"}],"algorithms":["d7.stable.ema-long"],"nodes":[{"id":"plain","row":0,"lane":0,"from":[],"kind":"start","short":"只用末轮权重","title":"起点：只用最后一轮的权重","note":"从这一批开始成对打开参数平均","rounds":["early:2"],"evidence":[{"batch":2,"field":"design","quote":"每组 0→1 单独打开样本指数平均。"}]},{"id":"on","row":1,"lane":0,"from":["plain"],"kind":"win","short":"开启参数平均","title":"开启参数平均","note":"四类曲目表示、三个种子，两项指标全部提高","rounds":["early:2"],"reading":"ema_repr","evidence":[{"batch":2,"field":"reading","quote":"全播放向量和参数平均值得继续。"}]},{"id":"counter","row":1,"lane":1,"from":["plain"],"kind":"fail","short":"部分有反例","title":"部分结构有反例","note":"历史编码、辅助回归、置乱读序各有种子下降","rounds":["early:2","early:10"],"reading":"ema_counter","evidence":[{"question":"H06","field":"finding","quote":"在种子 29 上均出现反例。"}]},{"id":"longer","row":2,"lane":0,"from":["on"],"kind":"win","short":"延长到一两轮","title":"延长到一至两个训练轮","note":"两种训练窗口下继续提高","rounds":["early:17","early:18","early:19","early:21"],"reading":"ema_longer","evidence":[{"question":"H07","field":"finding","quote":"各三个种子的 AUC 和 AP 均提高。"}]},{"id":"deep","row":3,"lane":0,"from":["longer"],"kind":"win","short":"换结构复验","title":"换成双层网络复验","note":"同样提高","rounds":["early:22"],"reading":"ema_deep","evidence":[{"batch":22,"field":"reading","quote":"提供不同结构上的同向证据。"}]},{"id":"asset","row":4,"lane":0,"from":["deep"],"kind":"asset","short":"沉淀训练配方","title":"沉淀训练配方","note":"尚未做跨期复验；当前主网没有开启","rounds":[],"evidence":[{"question":"H07","field":"limit","quote":"双层网络尚未验证两轮。"}]}]},{"id":"behavior","outcome":{"state":"works","cause":null,"text":"有效播放次数和曲目方向在早期对照里有效，部分已进主网。预测历史播放量变化的辅助目标无效，已停止。"},"title":"让网络知道用户听了什么","question":"除了播放次数，听了什么、有没有听完，能否补充信息？","finding":"有效播放次数单独成路、加入全部播放的曲目方向，早期对照里方向一致地提高；预测历史播放量变化的辅助目标无效。","value":"asset","valueText":"部分已进主网","ladder":{"train":"yes","cross":"none","locked":"none"},"headline":[{"reading":"qualified_branch","label":"有效播放单独成路"},{"reading":"track_direction","label":"加入曲目方向"}],"assets":["有效播放次数单独分支","全部播放的曲目方向"],"hypothesis":{"text":"预测历史播放量变化能改善主任务","verdict":"failed","reading":"history_regression","evidence":[{"question":"H03","field":"finding","quote":"在此基础上加回归后，六对 AUC 都下降"}]},"discoveries":[{"text":"曲目方向没有进入当前主网","evidence":[{"file":"recipes/joint_E.json","absent":"taste"}]}],"next":"在当前主网的输入上验证曲目方向能否接入。","nextEvidence":[{"question":"H04","field":"next","quote":"在同输入、相同五个训练窗下复核"}],"nodes":[{"id":"first","row":0,"lane":0,"from":[],"kind":"start","short":"门控与专家","title":"起点：门控、时间注意力与专家路由","note":"部分种子缺失，没有定论","rounds":["early:1"],"evidence":[{"question":"H01","field":"finding","quote":"开专家后 AUC 两降一升"}]},{"id":"qualified","row":1,"lane":0,"from":["first"],"kind":"win","short":"有效播放分支","title":"有效播放次数单独成路","note":"去掉它，两项指标全部下降","rounds":["early:4"],"reading":"qualified_branch","evidence":[{"question":"H02","field":"finding","quote":"移除专门分支的六对 AUC、AP 都下降。"}]},{"id":"more","row":1,"lane":1,"from":["first"],"kind":"fail","short":"扩到三类活动","title":"扩到三类活动计数","note":"排序不稳，AP 下降","rounds":["early:3"],"reading":"more_activity","evidence":[{"question":"H02","field":"finding","quote":"扩大计数范围后，六对里四对 AUC 提高，五对 AP 降低。"}]},{"id":"track","row":2,"lane":0,"from":["qualified"],"kind":"win","short":"曲目方向","title":"加入全部播放的曲目方向","note":"换读取顺序复核，AUC 方向一致","rounds":["early:2","early:7"],"reading":"track_direction","evidence":[{"question":"H04","field":"finding","quote":"原顺序六对与全局置乱六对 AUC 均提高。"}]},{"id":"forecast","row":2,"lane":1,"from":["qualified"],"kind":"fail","short":"历史回归辅助","title":"加预测历史播放量的辅助目标","note":"AUC 全部下降，暂停","rounds":["early:2"],"reading":"history_regression","evidence":[{"question":"H03","field":"finding","quote":"在此基础上加回归后，六对 AUC 都下降"}]},{"id":"quality","row":3,"lane":0,"from":["track"],"kind":"open","short":"再分有效曲目","title":"再单独区分有效播放的曲目","note":"有取舍，AUC 与 AP 方向不一","rounds":["early:20"],"reading":"quality_split","evidence":[{"question":"H05","field":"finding","quote":"AUC 十升两降，AP 两升十降。"}]}]}],"readings":{"dense_vs_sparse":{"type":"cross","batch":"y9","against":"y3","arms":["joint_E","joint_J","pwm_mean","pwm_volume_total","pwm_volume_delta1","pwm_volume_level1","pwm_delta1","pwm_level1"],"expect":"up"},"state_vs_capacity":{"type":"pair","items":[["pilot","pwm_base","joint_J"]],"expect":"down"},"mean_vs_token":{"type":"pair","items":[["pilot","pwm_mean","pwm_base"]],"expect":"up"},"structures":{"type":"pair","items":[["windows","pwm_delta4","pwm_mean"],["grid","pwm_grid_sparse","pwm_mean"],["history","pwm_field11","pwm_mean"],["memory","pwm_fs","pwm_mean"],["match","pwm_combined","pwm_mean"],["pool","pwm_dynamic","pwm_mean"],["axis","pwm_linked","pwm_mean"],["paths","pwm_paths_flat","pwm_mean"],["contrast","pwm_contrast_learn_delta","pwm_mean"],["refine","pwm_refine_both","pwm_mean"]],"expect":"none-up"},"delta1":{"type":"pair","items":[["windows","pwm_delta1","pwm_mean"]],"expect":"auc-up"},"volume_total":{"type":"pair","items":[["volume","pwm_volume_total","pwm_mean"]],"expect":"up"},"volume_tree":{"type":"tree","batch":"volume","arm":"pwm_volume_total","expect":"up"},"volume_delta":{"type":"pair","items":[["weekpair","pwm_volume_delta1","pwm_volume_total"],["y9","pwm_volume_delta1","pwm_volume_total"]],"expect":"none-up"},"projection_main":{"type":"pair","items":[["y9z","pwm_projection_local","joint_E"],["y9z","pwm_projection_local","joint_J"]],"expect":"up"},"projection_total":{"type":"pair","items":[["y9z","pwm_projection_local","pwm_volume_total"]],"expect":"up"},"projection_sole":{"type":"sole","batch":"y9z","arm":"pwm_projection_local","against":["joint_E","joint_J"],"expect":"up"},"projection_align":{"type":"pair","items":[["y9z","pwm_projection_local","pwm_projection_rotated"]],"expect":"none-up"},"return_bias":{"type":"pair","items":[["y9c","pwm_return_both","pwm_return_duration"]],"expect":"up"},"return_main":{"type":"pair","items":[["y9c","pwm_return_both","joint_E"],["y9c","pwm_return_both","joint_J"]],"expect":"auc-down"},"other_signals":{"type":"pair","items":[["y9r","pwm_local_scaled","pwm_volume_total"],["y9p","pwm_align_same","pwm_volume_total"],["y9t","pwm_boundary_half_step","pwm_volume_total"]],"expect":"none-up"},"next_init":{"type":"pair","items":[["yf","pwm_next_initialized","pwm_next_random"],["y11","pwm_next_initialized","pwm_next_random"]],"expect":"down"},"next_init_last":{"type":"pair","items":[["yf","pwm_next_initialized","pwm_next_random"]],"expect":"down"},"next_init_early":{"type":"pair","items":[["y11","pwm_next_initialized","pwm_next_random"]],"expect":"down"},"next_vs_main":{"type":"pair","items":[["yf","pwm_next_full","joint_E"],["y11","pwm_next_full","joint_E"]],"expect":"down"},"next_recipe":{"type":"pair","items":[["yf","pwm_next_random","pwm_next_joint"],["y11","pwm_next_random","pwm_next_joint"]],"expect":"down"},"next_aux":{"type":"pair","items":[["yf","pwm_next_full","pwm_next_initialized"],["y11","pwm_next_full","pwm_next_initialized"]],"expect":"mixed"},"ema_repr":{"type":"pair","items":[["early","A1","A0"],["early","C1","C0"],["early","R1","R0"],["early","Q1","Q0"]],"expect":"up"},"ema_counter":{"type":"pair","items":[["early","H1","H0"],["early","F1","F0"],["early","W1","W0"]],"expect":"none-up"},"ema_longer":{"type":"pair","items":[["early","L2","L1"],["early","L3","L2"],["early","S2","S1"],["early","S3","S2"]],"expect":"up"},"ema_total":{"type":"pair","items":[["early","L3","L1"],["early","S3","S1"]],"expect":"up"},"ema_deep":{"type":"pair","items":[["early","O2","O1"]],"expect":"up"},"qualified_branch":{"type":"pair","items":[["early","B0","N0"],["early","B1","N1"]],"expect":"up"},"more_activity":{"type":"pair","items":[["early","M0","B0"],["early","M1","B1"]],"expect":"none-up"},"track_direction":{"type":"pair","items":[["early","A0","C0"],["early","A1","C1"],["early","I0","K0"],["early","I1","K1"]],"expect":"auc-up"},"history_regression":{"type":"pair","items":[["early","F0","H0"],["early","F1","H1"]],"expect":"auc-down"},"quality_split":{"type":"pair","items":[["early","Q0","A0"],["early","Q1","A1"],["early","Q2","L2"]],"expect":"mixed"}},"unfiled":{"early:5":"读取顺序对照，结论有分歧","early:6":"读取顺序对照，结论有分歧","early:8":"曲目覆盖率对照，方向不一","early:9":"工程：解码暂存等价性","early:11":"加宽网络，没有收益","early:12":"工程：解码暂存等价性","early:13":"加宽网络，没有收益","early:14":"时间注意力加深一层，结论依赖另一项设置","early:15":"时间注意力加深一层，结论依赖另一项设置","early:16":"时间注意力加深一层，结论依赖另一项设置","vc":"容量核对，不产出结论","vt":"第二数据源末窗：未取得可比证据","y9a":"相似周检索：技术中止","y3q":"字段组查询：技术中止"}}
// </mainline-catalog>
// <mainline-core>
// 07§5、02§8。主线的读数只看公开逐种子值的配对差，页面与测试共用。不重算指标，不作判定或晋级。
const mainlineCore = (() => {
 'use strict'
 const seeds = [17, 29, 43]
 // batches 与算法地图用同一份：停发、未核验、排除计分的批次不取读数。
 function tables(batches, study) {
  const out = new Map()
  const put = (batch, arm, seed, value) => {
   if (!seeds.includes(seed) || !value.every(Number.isFinite)) return
   if (!out.has(batch)) out.set(batch, new Map())
   const arms = out.get(batch)
   if (!arms.has(arm)) arms.set(arm, new Map())
   arms.get(arm).set(seed, value)
  }
  for (const b of batches) {
   if (!b.verified || b.stop || b.excluded) continue
   for (const r of b.rows) if (r.state === 'settled') put(b.key, r.arm, r.seed, [r.val_auc, r.val_ap])
  }
  for (const r of Object.values(study?.runs ?? {})) if (r.exit === 0) put('early', r.arm, r.seed, [r.auc, r.ap])
  return out
 }
 // 每个配对一行，行内按种子给 [ΔAUC, ΔAP]。缺任何一个读数都返回 null，不拿部分结果凑数。
 function differences(spec, table, tree) {
  const arm = (batch, name) => {
   const got = table.get(batch)?.get(name)
   return got && seeds.every(s => got.has(s)) ? seeds.map(s => got.get(s)) : null
  }
  const pair = (left, right) => left && right ? left.map((v, i) => [v[0] - right[i][0], v[1] - right[i][1]]) : null
  const rows = spec.type === 'pair' ? spec.items.map(([b, c, r]) => pair(arm(b, c), arm(b, r)))
   : spec.type === 'cross' ? spec.arms.map(n => pair(arm(spec.batch, n), arm(spec.against, n)))
   : spec.type === 'tree' ? [tree?.(spec.batch, spec.arm)?.map(d => [d, null]) ?? null]
   : spec.against.map(r => pair(arm(spec.batch, spec.arm), arm(spec.batch, r)))
  return rows.every(Boolean) ? rows : null
 }
 const up = d => d[0] > 0 && (d[1] === null || d[1] > 0)
 const down = d => d[0] < 0 && (d[1] === null || d[1] < 0)
 function holds(expect, rows) {
  const every = f => rows.every(row => row.every(f))
  if (expect === 'up') return every(up)
  if (expect === 'down') return every(down)
  if (expect === 'auc-up') return every(d => d[0] > 0)
  if (expect === 'auc-down') return every(d => d[0] < 0)
  if (expect === 'none-up') return !rows.some(row => row.every(up))
  return expect === 'mixed' && !every(up) && !every(down)
 }
 // “只有它超过主网”要扫遍全部批次，以后有别的实验臂也做到，这句话就得改。
 function beaten(table, against) {
  const out = []
  for (const [batch, arms] of table) {
   if (batch === 'early' || !against.every(r => arms.has(r))) continue
   for (const [name, got] of arms) {
    if (name === 'joint_E' || name === 'joint_J') continue
    if (against.every(r => seeds.every(s => got.has(s) && arms.get(r).has(s) && [0, 1].every(i => got.get(s)[i] > arms.get(r).get(s)[i])))) out.push([batch, name])
   }
  }
  return out
 }
 function summary(rows) {
  const flat = rows.flat()
  const mean = i => flat.every(d => d[i] !== null) ? flat.reduce((sum, d) => sum + d[i], 0) / flat.length : null
  return {
   auc: mean(0), ap: mean(1), pairs: flat.length, rising: flat.filter(d => d[0] > 0).length,
   bySeed: seeds.map((seed, i) => ({ seed, auc: rows.reduce((sum, row) => sum + row[i][0], 0) / rows.length }))
  }
 }
 return { seeds, tables, differences, holds, beaten, summary }
})()
// </mainline-core>

const mlKinds = { start: '起点', win: '有效', find: '发现', fail: '无效', turn: '转向', open: '待定', tech: '中止', next: '下一步', asset: '沉淀', reported: '记录通过' }
const mlVerdicts = { held: '原假设成立', failed: '原假设未成立', mixed: '原假设部分成立', open: '原假设待定' }
const mlMarks = { yes: ['✓', '已达到'], tie: ['≈', '持平'], no: ['✗', '未达到'], none: ['—', '尚无'], reported: ['◐', '记录通过，待核对'] }
const mlSteps = { train: '训练内', cross: '跨期', locked: '锁定评测' }
const mlSigned = v => (v > 0 ? '+' : v < 0 ? '−' : '') + Math.abs(v).toFixed(4)
const mlTone = v => v > 0 ? 'up' : v < 0 ? 'down' : ''
const mlSpread = x => x.rising === 0 ? `${x.pairs}/${x.pairs} 组配对下降` : `${x.rising}/${x.pairs} 组配对提高`
// 声称方向不一的读数不给均值，均值的正负会被读成结论。
const mlSplit = x => x.spec.expect === 'none-up' || x.spec.expect === 'mixed'
const mlChip = x => !x ? '' : !x.ok ? '<em class="ml-pending">读数待核</em>'
  : mlSplit(x) ? `<em>方向不一（${mlSpread(x)}）</em>` : `<em class="${mlTone(x.auc)}">ΔAUC ${mlSigned(x.auc)}</em>`

function mlTree(key, arm) {
 const info = key === 'pilot' ? pilotInfo : key === 'bridge' ? bridgeInfo : key === 'grouping' ? groupingInfo : lookupRound(key)?.info
 return info ? treeDifferences(info, arm) : null
}
// 读数现算，并核对登记声称的方向。对不上就显示“读数待核”，不显示数字。
function mlReadings() {
 const table = mainlineCore.tables(amBatches(), study)
 return Object.fromEntries(Object.entries(mainlineCatalog.readings).map(([name, spec]) => {
  const rows = mainlineCore.differences(spec, table, mlTree)
  let ok = !!rows && mainlineCore.holds(spec.expect, rows)
  if (ok && spec.type === 'sole') ok = JSON.stringify(mainlineCore.beaten(table, spec.against)) === JSON.stringify([[spec.batch, spec.arm]])
  return [name, { spec, rows, ok, ...(rows ? mainlineCore.summary(rows) : {}) }]
 }))
}
const mlPending = '<strong class="ml-pending">读数待核</strong>'

function mlBars(x) {
 const max = Math.max(...x.bySeed.map(p => Math.abs(p.auc)), 1e-9)
 // 零线居中，向右是提高。
 const bars = x.bySeed.map((p, i) => {
  const w = Math.max(1.5, Math.abs(p.auc) / max * 56)
  return `<rect x="${p.auc > 0 ? 60 : 60 - w}" y="${3 + i * 12}" width="${w}" height="8" rx="2" class="${mlTone(p.auc)}"/>`
 }).join('')
 const text = x.bySeed.map(p => `种子 ${p.seed} ${mlSigned(p.auc)}`).join('，')
 return `<svg class="ml-bars" viewBox="0 0 120 40" width="120" height="40" role="img" aria-label="各种子 ΔAUC：${text}"><title>${text}</title><line x1="60" y1="0" x2="60" y2="40"/>${bars}</svg>`
}
function mlMetric(x, label) {
 return `<figure class="ml-metric"><figcaption>${safe(label)}</figcaption>` +
  (x.ok ? `<strong class="${mlTone(x.auc)}">${mlSigned(x.auc)}</strong><small>ΔAUC · ${mlSpread(x)}</small>${mlBars(x)}` : `${mlPending}<small>与登记不符或缺读数</small>`) + '</figure>'
}
function mlLadder(ladder) {
 return `<ol class="ml-steps" aria-label="验证范围">${Object.entries(mlSteps).map(([k, name]) =>
  `<li class="s-${ladder[k]}"><i aria-hidden="true">${mlMarks[ladder[k]][0]}</i>${name}<span class="visually-hidden">${mlMarks[ladder[k]][1]}</span></li>`).join('')}</ol>`
}

function mlTop(R) {
 const tree = R.volume_tree
 // 跨期只认已核验的正式判定里主候选对强树的那一组。锁定查询尚未开放，公开数据里没有这一档。
 const cross = (statusInfo?.verified ? statusInfo.evidence ?? [] : []).filter(e => e.factor === 'frozen')
 const state = !cross.length ? 'none' : cross.every(e => e.verdict === '通过') ? 'yes' : cross.every(e => e.direction === '持平') ? 'tie' : 'no'
 const word = { yes: '通过', tie: '持平，未通过', no: '未通过' }
 const steps = [
  ['训练内有效', tree.ok ? 'yes' : 'none', tree.ok ? `状态模型对强树 ${mlSigned(tree.auc)}` : '读数待核'],
  ['跨期稳定有效', state, cross.length ? `主网对强树${word[state]}（第 ${cross.map(e => e.week).join('、')} 周末）` : '尚无判定'],
  ['独立锁定评测通过', 'none', '尚无结果']
 ]
 const findings = mainlineCatalog.findings.map(f => {
  const x = R[f.reading]
  return `<a class="ml-find" href="#routes/line/${f.line}">` +
   (x.ok ? `<strong class="${mlTone(x.auc)}">${mlSigned(x.auc)}</strong><span>ΔAUC · ${mlSpread(x)}</span>` : mlPending) +
   `<b>${safe(f.title)}</b><small>${safe(f.note)}</small></a>`
 }).join('')
 const next = mainlineCatalog.next.map(n => `<li><a href="#routes/line/${n.line}" data-p="${n.priority}"><b>${safe(n.title)}</b><small>${safe(n.why)}</small></a></li>`).join('')
 const records = (researchBook ? [] : missionCatalog.reported ?? []).map(r => `<p class="ml-reported"><b>公开快照之后</b>${safe(r.text)}（${safe(r.batches)}）。${safe(r.limit)}。下面的数字还没包含这批结果。${msRecords(r)}</p>`).join('')
 return `<section class="ml-top" aria-label="一眼结论">
  ${records}<p class="ml-position">${safe(mainlineCatalog.position)}</p>
  <ol class="ml-ladder">${steps.map(([name, s, note]) => `<li class="s-${s}"><i aria-hidden="true">${mlMarks[s][0]}</i><span><b>${name}</b><small>${safe(note)}</small></span></li>`).join('')}</ol>
  <div class="ml-cols">
   <div><h2>重要发现</h2><div class="ml-finds">${findings}</div></div>
   <div><h2>下一步值得投入</h2><ol class="ml-todo">${next}</ol></div>
  </div>
 </section>`
}

function mlWires(line) {
 const rows = Math.max(...line.nodes.map(n => n.row)) + 1
 const byId = Object.fromEntries(line.nodes.map(n => [n.id, n]))
 const x = lane => lane ? 300 : 100
 const paths = line.nodes.flatMap(n => n.from.map(id => {
  const s = byId[id], from = s.row * 100 + 50, to = n.row * 100 + 50
  const d = s.lane === n.lane ? `M${x(s.lane)} ${from}V${to}` : `M${x(s.lane)} ${from}V${n.row * 100}H${x(n.lane)}V${to}`
  return `<path d="${d}" class="w-${n.kind}" vector-effect="non-scaling-stroke"/>`
 }))
 return `<svg class="ml-wires" viewBox="0 0 400 ${rows * 100}" preserveAspectRatio="none" aria-hidden="true">${paths.join('')}</svg>`
}
function mlNode(line, node, R) {
 const metric = mlChip(node.reading ? R[node.reading] : null)
 const from = node.from.map(id => line.nodes.find(n => n.id === id).short).join('、')
 return `<button type="button" class="ml-node ml-r${node.row} ml-l${node.lane} k-${node.kind}" data-ml-node="${line.id}:${node.id}">` +
  `<span class="ml-kind">${mlKinds[node.kind]}</span>${from ? `<span class="ml-from">接 ${safe(from)}</span>` : ''}` +
  `<b>${safe(node.short)}</b><small>${safe(node.note)}</small>${metric}</button>`
}

// 第三层：实验编号、逐种子配对、原文引句和跳转。
function mlPairs(x) {
 const s = x.spec
 const labels = s.type === 'pair' ? s.items.map(([b, c, r]) => (b === 'early' ? '' : b + '：') + c + ' 对 ' + r)
  : s.type === 'cross' ? s.arms.map(n => `${n}：${s.batch} 对 ${s.against}`)
  : s.type === 'tree' ? [`${s.batch}：${s.arm} 对强树`]
  : s.against.map(r => `${s.batch}：${s.arm} 对 ${r}`)
 return table(['配对', '种子 17', '种子 29', '种子 43'], x.rows.map((row, i) => [safe(labels[i]), ...row.map(d =>
  `<span class="ml-d ${mlTone(d[0])}">${mlSigned(d[0])}</span>${d[1] === null ? '' : `<small class="ml-d">AP ${mlSigned(d[1])}</small>`}`)]), 'ml-pairs')
}
function mlQuote(e) {
 if (e.reported) {
  const r = missionReported(e.reported)
  return `<li>研究记录（读数未进公开快照，本页没有核对）：${r ? msRecords(r) : researchBook ? a('research', '见研究登记 →') : '记录已撤下'}</li>`
 }
 if (e.absent) return `<li>${amFile(e.file)} 里没有 ${code(e.absent)}</li>`
 const source = e.file ? amFile(e.file, e.file.split('/').pop())
  : e.batch ? a('timeline/' + e.batch, idB(e.batch) + ' 批记录') : a('question/' + e.question, e.question + ' 研究问题')
 return `<li>「${safe(lineageCore.plain(e.quote))}」${source}</li>`
}
function mlRound(g, key) {
 const n = g.byKey.get(key)
 if (!n) return `<li>${safe(key)}<span>当前快照里没有这一批</span></li>`
 // 窗口批次的轮次标题相同的很多，用批次自己的标题区分。
 const spec = systemCatalog.studies.find(s => s.key === key)
 const record = n.early ? 'timeline/' + n.early : spec ? 'timeline/window-study/' + key : 'timeline/' + key
 return `<li>${a('routes/evolution/' + key, evoName(n) + ' · ' + (spec ? windowTitle(spec) : evoHeading(n)))}` +
  `<span>${a(record, '实验记录')}${a(record.replace('timeline', 'decisions'), '决策回放')}</span></li>`
}
function mlEvidence(line, R, g) {
 const quotes = items => `<ul class="ml-quotes">${items.map(mlQuote).join('')}</ul>`
 const nodes = [...line.nodes].sort((p, q) => p.row - q.row || p.lane - q.lane).map(node => {
  const x = node.reading ? R[node.reading] : null
  return `<section class="ml-ev-node" id="ml-ev-${line.id}-${node.id}" tabindex="-1">` +
   `<h4><span class="ml-kind">${mlKinds[node.kind]}</span>${safe(node.title)}</h4>` +
   (node.rounds.length ? `<ul class="ml-rounds">${node.rounds.map(key => mlRound(g, key)).join('')}</ul>` : '<p class="note">本页没有对应的公开读数。</p>') +
   (x?.rows ? mlPairs(x) : x ? '<p class="note">缺读数，暂不列表。</p>' : '') +
   quotes(node.evidence) + '</section>'
 }).join('')
 const claims = [line.hypothesis, ...line.discoveries, ...(line.caveat ? [line.caveat] : [])].flatMap(c => c.evidence)
 const algorithms = (line.algorithms ?? []).map(id => a('algorithm-map/' + id, algorithmIndex[id].item.name)).join('')
 return `<details class="ml-evidence" id="ml-ev-${line.id}"><summary>实验编号、配对结果与原始记录</summary>${nodes}` +
  `<section class="ml-ev-node"><h4>结论与下一步的依据</h4>${quotes([...claims, ...line.nextEvidence])}` +
  `<div class="links">${algorithms ? '<b>算法地图</b>' + algorithms : a('algorithm-map', '算法地图 →')}</div></section></details>`
}

function mlLine(line, R, g, open) {
 const strip = line.nodes.filter(n => !n.lane).sort((p, q) => p.row - q.row)
  .map(n => `<li class="k-${n.kind}">${safe(n.short)}</li>`).join('')
 const h = line.hypothesis
 return `<article class="paper ml-line" id="ml-${line.id}" tabindex="-1" aria-labelledby="ml-h-${line.id}">
  <header><h3 id="ml-h-${line.id}">${safe(line.title)}</h3><span class="ml-value v-${line.value}">${safe(line.valueText)}</span></header>
  <div class="ml-body">
   <div class="ml-say">
    ${line.id==='pretrain' ? nextLink('ms-next-link') : ''}
    <p class="ml-q">问题：${safe(line.question)}</p>
    <p class="ml-finding">${safe(line.finding)}</p>
    ${line.caveat ? `<p class="ml-caveat">限制：${safe(line.caveat.text)}</p>` : ''}
    ${mlLadder(line.ladder)}
    <p class="ml-assets"><span>可复用</span>${line.assets.map(t => `<i>${safe(t)}</i>`).join('')}</p>
    <p class="ml-next"><span>下一步</span>${safe(line.next)}</p>
   </div>
   <div class="ml-nums">${line.headline.map(m => mlMetric(R[m.reading], m.label)).join('')}</div>
  </div>
  <ol class="ml-strip" aria-label="关键转折">${strip}</ol>
  <details class="ml-more"${open ? ' open' : ''}><summary>看演进图和成败原因</summary>
   <div class="ml-flow" role="group" aria-label="${safe(line.title)}的演进图">${mlWires(line)}${[...line.nodes].sort((p, q) => p.row - q.row || p.lane - q.lane).map(n => mlNode(line, n, R)).join('')}</div>
   <div class="ml-why">
    <div class="ml-hyp h-${h.verdict}"><b>${mlVerdicts[h.verdict]}</b><p>${safe(h.text)}</p>${mlChip(h.reading ? R[h.reading] : null)}</div>
    <div class="ml-disc"><b>过程中的额外发现</b><ul>${line.discoveries.map(d => `<li>${safe(d.text)} ${mlChip(d.reading ? R[d.reading] : null)}</li>`).join('')}</ul></div>
   </div>
   ${mlEvidence(line, R, g)}
  </details>
 </article>`
}

function mlPage(focus) {
 const R = mlReadings(), g = trailGraph()
 const covered = new Set(mainlineCatalog.lines.flatMap(l => l.nodes.flatMap(n => n.rounds)).concat(Object.keys(mainlineCatalog.unfiled)))
 const fresh = g.rounds.filter(n => !covered.has(n.key))
 const banner = fresh.length ? `<p class="ml-fresh">${fresh.length} 轮新结果还没归入研究路线：${fresh.map(n => a('routes/evolution/' + n.key, evoName(n))).join(' ')}</p>` : ''
 return `<div class="ml">${banner}${mlTop(R)}
 <h2 class="ml-title">各路线的研究进展</h2>
 ${mainlineCatalog.lines.map(line => mlLine(line, R, g, focus === line.id)).join('')}
 <p class="note ml-note">ΔAUC 是同种子配对差的平均，只来自训练内留出，不等于跨期或锁定评测结论。路线由研究 Agent 读实验记录后归纳（${safe(mainlineCatalog.asOf)}），数值由页面从已核验读数现算。下一步${safe(mainlineCatalog.priorities.basis)}（${safe(mainlineCatalog.priorities.source)}，${safe(mainlineCatalog.priorities.declared)}），每批结果登记后复核。${a('routes/graph', '查看全部实验关系图 →')}</p></div>`
}

function mlEvents(main) {
 main.addEventListener('click', e => {
  const hit = e.target.closest?.('[data-ml-node]')
  if (!hit) return
  const [line, id] = hit.dataset.mlNode.split(':')
  const box = $('ml-ev-' + line), row = $('ml-ev-' + line + '-' + id)
  if (!box || !row) return
  box.open = true
  row.scrollIntoView({ block: 'start' })
  row.focus({ preventScroll: true })
 })
}

const moelink=repo+'/blob/e49c2f1a430d9c055cf28c168d2b11d43a3f95d7/rsi/decide.py'
// 两个视图：默认路线总览；evolution / node / path 深链接和 routes/graph 进全部实验关系图。
const routeViews=graph=>`<div class="ml-views" role="group" aria-label="研究路线视图"><a href="#routes/early"${graph?'':' aria-current="page"'}>路线总览</a><a href="#routes/graph"${graph?' aria-current="page"':''}>全部实验关系图</a></div>`
function routesPage(focus,graph){
 const head=selectSeries('routes')+intro('早期档案   /   早期路线','早期路线',graph?'节点是研究轮次和早期批次，演进关系都带原文依据。点选节点或研究路径查看前序、转折和后续。':'',routeViews(graph))
 if(!graph)return head+mlPage(focus?.[0]==='line'?focus[1]:null)
 const s=statusInfo
 return head+
 `<p class="ml-read">怎么看：节点颜色是这一轮<b>原假设</b>的结论；成果路径是过程中支持某个机制的读数。原假设被排除和发现了有效机制，可以同时成立。</p>
 <div class="links fork-nav">${a('routes/map','打开研究路径图 →')}${a('routes/branches','按方向回看 →')}${a('routes/predictability','任务可预测性 →')}${a('algorithm-map','算法地图 →')}</div>
 ${evoSection(focus)}
 <h2 class="evo-sub">两条建模路线</h2>
 <p class="note">两条建模路线分别检验直接预测的神经网络模型和用户状态演化模型。可预测性诊断单独分析现有数据能给出哪些证据。</p>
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
   <details class="evo-list"><summary>逐轮清单与合成对照</summary><div class="ways">
    ${[...followups].reverse().map(r=>way('pwm/'+r.key,roundName(r),r.question,roundBadge(r))).join('')}
    ${groupingInfo?way('pwm/grouping','第三轮 · 字段分组','把 346 列按语义、均衡或单组聚合，用三个配对种子比较。',groupingBadge()):''}
    ${pilotInfo?.verified?way('pwm/bridge','第二轮 · 组均值与跨周传递','拆开同期令牌、消息来源和每周读出，查看五个问题的配对设计。',bridgeBadge()):''}
    ${pilotInfo?way('pwm/yambda','第一轮 · Yambda 五窗训练','三组主比较，四组结构消融。固定 3 个种子，只比较训练内留出。',badge(pilotStatus(),pilotInfo.stop?'bad':pilotInfo.verified?'good':'warn')):''}
    ${way('pwm/bundle','合成对照 · 整体替换','保持训练方法一致，把原有逐列网络换成多组状态模型。在两个合成时期都落后。',badge(pwmDirection(0),'bad'))}
    ${way('pwm/groups','合成对照 · 分组消融','保持参数量一致，比较单组与多组。两期都没有足够证据支持多组更好。',badge(pwmDirection(1)))}
    ${pilotInfo?'':way('decisions/pwm','下一步怎样选','为什么先查末期捷径，再查状态写入？哪项观察能否定这些解释？',badge('待检验'))}
   </div></details>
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
function checkTraining(info,parent,previous,expected,design,stage,earlier=[],capacity=false,closed=false,version=null){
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
      (closed&&(!Number.isInteger(r.exit_code)||!Number.isFinite(r.card_hours)||r.card_hours<0||r.card_hours>(['1.10','1.11','1.12'].includes(version)?Number.MAX_SAFE_INTEGER:2)||(r.state==='settled'&&r.card_hours===0)||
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
   nav='process';title='研究历程 · 任务计划'
   content=selectSeries('process',sysItem()?'window-study/'+sysItem().spec.key:'explore')+processPage()
 }
 else if(here==='archive'){nav='archive';content=archiveHome()}
 else if(here==='research-health'){nav=route;content=efficiencyPage()}
 else if(route==='research-health'){nav='archive';title='早期科研健康度';content=selectSeries('research-health/history')+healthPage(k,p)}
 else if(route==='algorithm-map'){nav=route;content=algorithmPage(k,p)}
 else if(route==='research'){nav=route;if(k)title='研究问题 '+k;content=researchPage(k)}
 else if(here==='benchmark'||route==='benchmark'&&!p&&rgSets().includes(k)){nav='benchmark';content=rgBenchmark(k)}
 else if(here==='benchmark/controls'){nav='controls';content=rgControls()}
 else if(route==='benchmark'&&p==='train_holdout'){nav='archive';title='早期训练内基准';content=selectSeries(bmEarly)+benchmarkPage(here.split('/').slice(1))}
 else if(route==='benchmark'){nav='formal';if(k!=='formal'&&rgSets().includes(k))rgSet=k;content=benchmarkPage(k==='formal'?[rgSet]:here.split('/').slice(1))}
 else if(route==='system-monitor'){
   nav=route
   content=/^transfer-[1-9]\d*$/.test(k)?sysTransferPage(k,p):k?systemPage(k,p):rgOperations()+rgDevices()
 }
 else if(here==='routes'||route==='routes'&&/^[RS]-\d+$/.test(k)){nav='lines';content=rgRoutes(k)}
 else if(here==='routes/time'){nav='lines';title='研究路线 · 按时间看';content=rgTimeline()}
 else if(here===nextRoute){nav='routes';title='研究路线 · '+nextTitle;content=selectSeries('routes')+nextMethods()}
 else if(route==='pwm'&&k==='window-study'){nav='routes';title='用户状态演化模型 · 窗口复验';content=windowPage(p)}
 else if(here==='routes/predictability'){nav='lines';title='任务可预测性';content=predictabilityPage()}
 else if(route==='routes'&&k==='map'){nav='routes';title='研究路径图';content=researchMap(false,p)}
 else if(route==='routes'&&k==='branches'&&groupingInfo){nav='routes';title='按方向回看实验';content=branchesPage(p)}
 else if(route==='routes'){nav='routes';title='早期路线';const deep=['evolution','node','path'].includes(k);content=routesPage(deep||k==='line'?[k,p]:null,deep||k==='graph')}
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
 else if(route==='round'){nav='formal';title='Yambda 跨期验证';content=round()}
 else if(route==='pwm'&&(extra||(!k&&currentRound()))){nav='routes';const r=extra||currentRound();title='用户状态演化模型 · '+roundName(r);content=followPage(r)}
 else if(route==='pwm'&&(!k||k==='grouping')&&groupingInfo){nav='routes';title='用户状态演化模型 · 字段分组';content=groupingRun()}
 else if(route==='pwm'&&!k&&bridgeInfo){nav='routes';title='用户状态演化模型 · 第二轮';content=bridgePage()}
 else if(route==='pwm'&&k==='bridge'){nav='routes';title='组均值与跨周传递';content=bridgePage(p)}
 else if(route==='pwm'&&(k==='yambda'||(!k&&pilotInfo))){nav='routes';title='用户状态演化模型 · Yambda';content=pilotPage()}
 else if(route==='pwm'&&k==='transformer'&&lookupRound('axis')){nav='routes';title='双轴 Transformer 的计算路径';content=transformerPage()}
 else if(route==='pwm'&&k==='baseline-guide'&&groupingInfo){nav='controls';title='GBDT、E 和 J 的来源';content=referencePage(p)}
 else if(route==='pwm'&&k==='agenda'&&groupingInfo){nav='routes';title='用户状态演化模型 · 研究方向';content=agendaPage(p)}
 else if(route==='pwm'&&['groups','bundle'].includes(k)){nav='routes';title='用户状态演化模型 · 合成验证';content=pwmPage(k,p)}
 else if(route==='question'&&q){nav='routes';title=Q[k].short;selected=k;content=detail(Q[k],p)}
 else if(route==='model'&&Object.hasOwn(A,k)){nav='archive';title='配置 '+k;content=record(k)}
 else if(route==='run'&&Object.hasOwn(R,k)){nav='archive';title=k;content=record(R[k].arm,k)}
 else if(route==='models'){nav='archive';title='配置索引';failedOnly=k==='failed';lookup='';content=modelIndex()}
 else if(route==='method'){title='口径与证据';content=method()}
 else {if(q)selected=k;if(k)nav='archive';content=k?exploreHome():home()}
 // 路线类子页面同样挂研究历程的二级视图切换。路线首页自己带。
 if(route==='routes'&&['map','branches'].includes(k))content=selectSeries('routes')+content
 content=areaTabs(nav)+archiveNote(nav,here)+content
 if(currentPath&&currentPath!==here)scrollPositions.set(currentPath,scrollY)
 const same=currentPath&&currentPath.split('/')[0]==='home'&&route==='home'&&q
 currentPath=here
 document.title=(title||pages[nav])+' · Panel Lab'
 document.querySelectorAll('nav a').forEach(el=>{
    // 早期档案归在「研究」下，科研效能归在「运行与效能」下。
    if(areaOf(nav)===el.dataset.page)el.setAttribute('aria-current','page')
    else el.removeAttribute('aria-current')
 })
 const root=$('paper')
 if(!same||!$('focus')){
   root.innerHTML=content
   const strip=trailStrip(trailKey(route,k,p))
   const after=root.querySelector('.area-switch')??root.querySelector('.crumb')
   if(strip&&after)after.insertAdjacentHTML('afterend',strip)
   else if(strip)root.insertAdjacentHTML('afterbegin',strip)
 }
 else focusTopic()
 if(!initial&&!same)root.focus({preventScroll:true})
 if(route==='routes'&&['evolution','node','path'].includes(k))evoReveal()
 let pos=scrollPositions.get(here)??0
 if(route==='routes'&&k==='line'&&$('ml-'+p)){
   pos=Math.max(0,$('ml-'+p).getBoundingClientRect().top+scrollY-16)
   if(!initial)$('ml-'+p).focus({preventScroll:true})
 }
 if(route==='home'&&k&&$('grid'))pos=Math.max(0,$('grid').getBoundingClientRect().top+scrollY-24)
 if(route==='lineage'&&q)pos=Math.max(0,$('line-'+k).getBoundingClientRect().top+scrollY-28)
 if(route==='question'&&p&&document.querySelector('.section-title'))pos=Math.max(0,document.querySelector('.section-title').getBoundingClientRect().top+scrollY-32)
 if(route==='pwm'&&k==='bridge'&&p&&$('bridge-answer')){
   pos=Math.max(0,$('bridge-answer').closest('.bridge-study').getBoundingClientRect().top+scrollY-88)
 }
 // 其他页面用 research-health/explore 这类链接直达分节。
 if(route==='research-health'&&healthSections.some(([key])=>key===k)&&$('rh-sec-'+k))pos=Math.max(0,$('rh-sec-'+k).getBoundingClientRect().top+scrollY-16)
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
// ——— 算法地图（07§5、02§8）———
// 下面的目录是 algorithm-map.json 的副本。改目录后运行 python3 doc/research/algorithm_map.py 同步，勿手改。
// 代码与目录放在本文件里：构建器本来就读它，改构建器会改动交付代码摘要，让已冻结的研究配方失配。
// <algorithm-catalog>
const algorithmCatalog={"anchor":19,"batches":{"axis":{"doc":"doc/pwm/yambda-10.md"},"bridge":{"doc":"doc/pwm/yambda-02.md","route":"pwm/bridge","title":"第 2 轮跨周传递"},"contrast":{"doc":"doc/pwm/yambda-13.md"},"grid":{"doc":"doc/pwm/yambda-05.md"},"grouping":{"doc":"doc/pwm/yambda-03.md","route":"pwm/grouping","title":"第 3 轮字段分组"},"history":{"doc":"doc/pwm/yambda-06.md"},"match":{"doc":"doc/pwm/yambda-08.md"},"memory":{"doc":"doc/pwm/yambda-07.md"},"paths":{"doc":"doc/pwm/yambda-12.md"},"pilot":{"doc":"doc/pwm/yambda-01.md","route":"pwm/yambda","title":"第 1 轮五窗训练"},"pool":{"doc":"doc/pwm/yambda-09.md"},"refine":{"doc":"doc/pwm/yambda-14.md"},"volume":{"doc":"doc/pwm/yambda-11.md"},"weekpair":{"doc":"doc/pwm/yambda-15.md"},"windows":{"doc":"doc/pwm/yambda-04.md"},"y11":{"doc":"doc/pwm/yambda-29.md"},"y15":{"doc":"doc/pwm/yambda-27.md"},"y3":{"doc":"doc/pwm/yambda-17.md"},"y3q":{"doc":"doc/pwm/yambda-28.md"},"y4":{"doc":"doc/pwm/yambda-18.md"},"y9":{"doc":"doc/pwm/yambda-16.md"},"y9c":{"doc":"doc/pwm/yambda-20.md"},"y9p":{"doc":"doc/pwm/yambda-22.md"},"y9r":{"doc":"doc/pwm/yambda-19.md"},"y9t":{"doc":"doc/pwm/yambda-23.md"},"y9z":{"doc":"doc/pwm/yambda-21.md"},"yf":{"doc":"doc/pwm/yambda-24.md"}},"diagnosis":[["容量与监督错配","6 层 256 维在单窗监督下不占优（NJ 对 E）",["d4.block.next-deep"]],["微调配方欠优化","低学习率 + 冻结 1 轮占表面差距的大部分（NR 对 NJ）",["d7.lowlr.lr","d7.lowlr.freeze"]],["纯预训练权重负迁移","目标尺度错位、5.69M 重建头、同周衍生列捷径、零无标签增量",["d6.dist.next"]],["解冻辅助的弱正向","NX 对 NI 有局部正向，锚点间不一致",["d7.joint.aux"]],["昇腾反向确定性混杂","last_valid 与期距偏置偏差已修复、待重验",["d8.portable.core"]]],"dimensions":[{"assets":"Yambda 5B（346 列）、VK-LSVD、合成面板、多窗视图","avoid":"他人/大盘特征（去重后转负）；个人复听时距/会话深度旧实现；VK 时长边界待核查前不作跨期结论","gaps":"全量无标签与跨窗预训练语料；事件流+周期面板双粒度表示；原型/群体上下文增强","id":"d1","name":"数据表示与输入范式","proven":"密集多窗训练、30 列播放间隔、曲目表示；未知历史标签与负例显式分离（06§5#3）","short":"数据表示","summary":"从固定周期宽表走向事件流、连续时间与群体上下文，决定信息上界。"},{"assets":"model/embed.py（8 箱 PLE）、model/next_fields.py（32 箱 / threshold / sqrt）、model/norm.py","avoid":"重复 log1p 损分辨率（06§4#3）；按列简单回退无稳定收益；简单个人波动缩放掉分","gaps":"零膨胀条件分位 PLE + 非零门控；PLR 周期嵌入 + Symlog；因果 SAN 绝对+相对双轨门控","id":"d2","name":"数值编码与非平稳归一化","proven":"按任务人群重拟合统计量挽回约 80% 偏移掉分（06§4#1）；PLE 保留阈值附近分辨率","short":"数值编码","summary":"零膨胀、长尾与跨期漂移如何进入网络。"},{"assets":"field_groups（≤24 语义组）、逐列直投增量、字段组查询","avoid":"均分打散不如语义组；组内简单动态加权；双层旧逐列堆叠","gaps":"Perceiver 式潜查询逐列无损读取；多尺度因果 Temporal Patching；倒置变量轴编码","id":"d3","name":"Tokenization 与特征组织","proven":"语义多组优于单组；逐列直投增量在九窗上对 E/J 三种子双指标领先","short":"Tokenization","summary":"346/700 列如何切分成 Token，控制显存同时不压掉判别信息。"},{"assets":"E（1 层 64 维 + 4 专家）/ J（关专家）、PWM 单层分解、NEXT 6 层 256 维","avoid":"显式旧特征交叉；简单读出/池化/BN 微调（06§3#4）；无预训练直接堆 6 层；二次字段交互","gaps":"Panel-TabM 隐式集成；HSTU 无 Softmax 门控注意力；DeltaNet+全注意力混合；语义组专属 FFN","id":"d4","name":"网络架构与特征交互","proven":"单层轻量 E/J 在监督下很稳；总量专用读出让状态网追平强树","short":"网络架构","summary":"在纯单网约束（04§2：一个可端到端训练的神经网络给出主任务分数）下补齐相对强树缺失的集成与交互能力。"},{"assets":"因果卷积、相对期距偏置、next_dynamics.py、多轮用户状态演化消融","avoid":"四周手工差分；简单快慢双态；相似周加权；段内学习差分注意力；简单日级间隔/周位/减半边界","gaps":"可学习多头半衰期注意力；离散时间生存（Hazard）动力学；可逆日历相位调制","id":"d5","name":"时序建模与行为动力学","proven":"单周差分与总量读出各自出现正向；缺席周按物理时间保留","short":"时序动力学","summary":"衰减、节律、回访与突变如何成为模型的归纳偏置。"},{"assets":"model/next_history.py、model/next_dynamics.py、model/multiscale_core.py","avoid":"单周期数值回归预训练（06§3#3）；周遮挡重建全微调；日级 SSL/曲目质量预训练；当前 NEXT 两轮配方迁移为负","gaps":"Panel-LeJEPA（无解码头潜空间世界模型）；任务对齐字段-算子联合预测；连续块掩码+分位数头；解耦编码器","id":"d6","name":"预训练范式与自监督目标","proven":"仅有局部正线索：解冻后保留弱辅助目标","short":"预训练目标","summary":"突破 G0 的核心战场：让预训练学到随机初始化看不到的东西。"},{"assets":"model/next_steps.py、rsi/transfer_flow.py","avoid":"延长峰值学习率过拟合（06§3#1）；成对排序损失；单靠拉长预训练轮数","gaps":"Shrink-and-Perturb / L2-Init；Local Redundancy 诊断探针；TabM 适配头；校准 LP-FT","id":"d7","name":"微调策略与可塑性保持","proven":"大批量 + 余弦衰减、权重 EMA、调高微调学习率（局部线索）","short":"微调与优化","summary":"预训练权重能否在微调中继续学得动；训练本身是否稳定。"},{"assets":"doc/algorithms/transfer.md、experiments/algorithms/portable.py、700 列分块单测","avoid":"内部指标虚高在时间外消失（06§1#2）；仅单窗单域选优不可外推；对抗去日期","gaps":"预训练→子人群双层分布校准；跨周/月多分辨率通用架构；全量特征视图强树基准","id":"d8","name":"泛化迁移与领域适配","proven":"纯张量核心可脱离平台复算（误差 \u003c 1e-5）；修复昇腾有效位与期距偏置反向偏差","short":"泛化与迁移","summary":"跨期、跨人群、跨周期粒度与回网 LUM 的可迁移性。"}],"goals":[["G0","预训练稳定优于同配置随机初始化","ΔAUC \u003e 0（稳定复验），当前整条预训练路线的首要关口"],["G1","神经网络模型追平同输入强树","同输入强树对照 ΔAUC ≥ 0"],["G2","当前重点","同输入强树对照 ΔAUC ≥ 0.004"],["G3","结构性提升","同输入强树对照 ΔAUC ≥ 0.010"],["G4","范式级提升","同输入强树对照 ΔAUC ≥ 0.020"],["G5","远期","同输入强树对照 ΔAUC ≥ 0.050"],["Final","长期挑战","同输入强树对照 ΔAUC \u003e 0.200，只由正式评测判定"]],"hypotheses":[{"ablation":"W11 三任务 × 3 种子：原 NI vs 仅调高 lr+LLRD vs LP-FT+S\u0026P，两侧配同配方随机初始化对照","basis":"Dohare et al.（Nature 2024）、Ash \u0026 Adams、LP-FT、Local Redundancy","dim":"d7","evidence":[{"recipe":"recipes/transfer/next/finetune/research_next_freeze_epochs_lr3e-4_9eba8f7c92.json","text":"预登记只覆盖冻结轮数、分层与渐进解冻，不含 Shrink-and-Perturb。","type":"plan"}],"falsify":"S\u0026P 不能显著缩小 NI−NR 负差且探针显示可塑性未下降，则否决可塑性假说，转向预训练目标重构","goals":["G0"],"id":"H-A1","links":["d7.plasticity.sp","d7.lpft.probe","d7.lpft.layerwise","d7.lowlr.lr","d7.lowlr.freeze","d7.plasticity.probe"],"lum":"仅几行初始化与优化器逻辑，零额外推理参数","mechanism":["微调入口 Shrink-and-Perturb：θ₀ = λθ_pre + (1−λ)θ_init，λ∈{0.7, 0.85}","前 2 轮高学习率只训读出与任务头，随后解冻并分层衰减","同步计算 Local Redundancy 作无标签可塑性探针"],"name":"可塑性恢复与校准 LP-FT 诊断修复","priority":"P0","refs":["loss_plasticity","lpft","local_redundancy"],"short":"Shrink-and-Perturb + LP-FT","value":{"cheap":5,"lum":5,"novelty":4,"research":5}},{"ablation":"同深度、数据与微调配方：Panel-LeJEPA vs NEXT vs 匹配随机初始化；消融去 SIGReg、去跨期、去缺席目标","basis":"LeJEPA、LeWorldModel、T-JEPA、SC-JEPA、Major et al.","dim":"d6","falsify":"三任务三种子既不显著优于原 NEXT，也未在 ≥2/3 任务稳定超过随机初始化，则停止纯无监督潜空间路线","goals":["G0","G3"],"id":"H-A2","links":["d6.jepa.panel","d6.jepa.sigreg","d6.jepa.cross-group","d6.jepa.decoupled"],"lum":"纯张量、训练峰值显存预计下降、零域专属列、周/月通用","mechanism":["主编码器永不接收 [MASK] token","轻量双轴预测器预测 Δt∈{1,2,4} 与被遮蔽语义组潜态，缺席期用可学习潜态锚定","SIGReg（M=64 随机投影）防坍塌，无 EMA / Stop-Gradient","微调期可保留极小 SIGReg"],"name":"Panel-LeJEPA：无解码器多尺度潜空间用户世界模型","priority":"P0","refs":["lejepa","lewm","tjepa","scjepa","ssl_transfer"],"short":"Panel-LeJEPA","value":{"cheap":4,"lum":5,"novelty":5,"research":5}},{"ablation":"密集九窗同输入同步数：TabM(K=16) vs 等参 K=1 vs 平均 logit 消融 vs E/J vs 同输入强树","basis":"TabM、TabArena、逐列直投第 21 轮实证","dim":"d4","falsify":"独立子损失未稳定超过等参 K=1 与 E/J，或跨期对同输入强树未拉开差距，则停止扩 K","goals":["G2","G3"],"id":"H-B1","links":["d4.tabm.panel","d4.tabm.collective","d3.column.projection","d4.tsffn.readout"],"lum":"结构紧凑、推理延迟近 E/J、纯 GEMM 算子契合昇腾","mechanism":["保留 1–2 层轻量语义组时序主干","逐列直投残差注入语义组与末期读出","K=16/32 秩一适配器隐式集成","子预测分别算 BCE 再平均，推理单权重单次前向"],"name":"Panel-TabM：单模型隐式集成 + 逐列直投残差","priority":"P1","refs":["tabm","tabarena"],"short":"Panel-TabM","value":{"cheap":5,"lum":5,"novelty":5,"research":5}},{"ablation":"同骨干同数据同微调：TAPES-CPM vs NEXT vs multiscale vs 随机初始化；消融绝对水平 vs 变化算子、缺席目标","basis":"TAPES、Toto 2.0、PinnerFormer","dim":"d6","falsify":"三任务及后续异构任务仍无法突破 G0，则优先转潜空间 H-A2","goals":["G0","G2"],"id":"H-B2","links":["d6.task.tapes","d6.task.quantile","d6.task.multiscale","d6.task.change","d6.task.window","d6.dist.occurrence","d6.dist.periodmask"],"lum":"只依赖匿名语义组与在场位，输出头极轻，兼容两阶段入口","mechanism":["连续尾块掩码 c∈{2,4}","组级算子目标：在场率/回访、相对历史四期的变化量、9 档分位数","输出头参数从 569 万降到 15 万以下"],"name":"通用未来窗口变化联合预测（General TAPES-CPM）","priority":"P1","refs":["tapes","toto","pinnerformer"],"short":"TAPES-CPM","value":{"cheap":4,"lum":5,"novelty":4,"research":5}},{"ablation":"固定同一监督骨干与预算：原 PLE vs 非零条件 PLE vs Symlog-PLR vs 混合，控制投影参数量","basis":"Gorishniy et al.、RealMLP、DreamerV3 Symlog、Hurdle","dim":"d2","falsify":"在高稀疏面板上不能三种子 AUC/AP 同时超过原 PLE 与等参投影，则保留简洁原 PLE","goals":["G2"],"id":"H-B3","links":["d2.hurdle.conditional","d2.hurdle.gate","d2.plr.symlog"],"lum":"内网 700 列宽表普遍稀疏长尾，输入层升级零成本惠及全部局点","mechanism":["缺席 / 合法零 / 非零三态分离","分位点只在非零在场观测上拟合","Symlog + 可学习频率周期嵌入旁路"],"name":"零膨胀条件分位 + PLR 混合数值编码","priority":"P1","refs":["ple","dreamerv3"],"short":"ZI-PLE+PLR","value":{"cheap":5,"lum":5,"novelty":4,"research":4}},{"ablation":"等参等步逐项单因素消融，对照 factored/block 与 E/J，重点看 4 层以上是否仍越深越差","basis":"HSTU、NuFormer 2.0、RankMixer、OneTrans","dim":"d4","falsify":"单项未超过 Softmax-SwiGLU 骨干（或代价超 1.5× 而增益 \u003c0.0005）即剔除","goals":["G3"],"id":"H-C1","links":["d4.hstu.silu","d4.hybrid.delta","d4.hybrid.ssm","d4.tsffn.lora"],"lum":"HSTU 与低秩 FFN 易移植；DeltaNet 需验证昇腾反向确定性","mechanism":["SiLU 逐点门控注意力","浅层门控增量状态、顶层全注意力","语义组低秩专属 FFN"],"name":"强度保持注意力 + DeltaNet 混合状态骨干","priority":"P2","refs":["hstu","nuformer2","rankmixer","onetrans"],"short":"HSTU+DeltaNet","value":{"cheap":3,"lum":4,"novelty":5,"research":4}},{"ablation":"固定最优目标后逐项消融，10%/25%/100% 标签比例、异构任务与多锚点时间外评测","basis":"06§4#1、06§5#2、NuFormer 2.0、LAIN、Sample-Age","dim":"d6","falsify":"条件化在多锚点上不优于九窗基线则剔除；扩语料校准后仍不能稳定胜随机初始化则重审投入上限","goals":["G3","G4"],"id":"H-C2","links":["d6.unlabeled.multiwindow","d8.stats.affine","d5.calendar.length","d8.multiwindow.sample-age"],"lum":"内网天然有海量无标签与短历史用户，三项全部通用","mechanism":["预训练纳入全部合法可见用户与多个历史窗（样本扩 5–20 倍）","任务人群仿射校准层","有效历史长度 FiLM","Sample-Age 推理置 0"],"name":"全量无标签多窗 + Sample-Age / LAIN 三层校准","priority":"P2","refs":["nuformer2","lain","fm_vs_gbdt"],"short":"多窗无标签+校准","value":{"cheap":3,"lum":5,"novelty":4,"research":5}},{"ablation":"周期单流模型 vs 双流模型 vs 同信息源增强强树，Yambda 与 VK-LSVD 双域验证","basis":"NuFormer 2.0、Alibaba LUM、GTS-LUM、HSTU、OneTrans","dim":"d1","falsify":"对同信息源强树增益低于 0.010 AUC，则定性为特征工程方向","goals":["G4","G5"],"id":"H-D1","links":["d1.dual.events","d1.dual.change-token","d1.dual.onetrans","d1.ct.kernel"],"lum":"条件可迁移能力（05§1），需 LUM 侧事件流接口","mechanism":["稠密周期用量流 + 稀疏关键事件流","事件流用因果混合骨干编码后与周期 Token 统一交互","同步构建同信息源增强强树"],"name":"双流分治用户基础模型","priority":"P3","refs":["nuformer2","lum","gtslum","hstu","onetrans"],"short":"双流基础模型","value":{"cheap":2,"lum":3,"novelty":5,"research":5}}],"ladder":[["G0","消除 NEXT 五层负迁移：修复微调配方、任务对齐的潜空间或未来窗口预训练、可塑性保持微调、引入无标签多窗数据","现有聚合表可以做，首要必过关"],["G1 → G2","追平树的隐式集成与数值边界优势：单模型隐式集成、零膨胀解耦编码、逐列直投残差、密集多窗与时间条件化","现有聚合表可以做，高把握"],["G3","跨特征高阶时序交互与无标签先验：潜空间世界模型、混合状态骨干、隐式集成微调头、双层人群校准","有条件实现，需全量无标签人群与多窗预训练"],["G4 → G5","突破聚合信息瓶颈：从周粗聚合升级为稠密周期流与稀疏事件流双流基础模型","现有聚合表极难达到，须扩展输入粒度"],["Final","引入高信息量的合法行为模态以重构任务信息界；否则拟合天花板并如实登记边界","纯聚合周表物理不可达"]],"nodes":[{"code":["adapters/yambda.py"],"docs":["doc/pwm/yambda-16.md"],"evidence":[{"against":"y3","arms":["joint_E","joint_J","pwm_delta1","pwm_level1","pwm_mean","pwm_volume_delta1","pwm_volume_level1","pwm_volume_total"],"batch":"y9","label":"九窗密集 对 错开三窗（同臂同种子）","type":"cross"},{"against":"y4","arms":["joint_E","joint_J","pwm_delta1","pwm_level1","pwm_mean","pwm_volume_delta1","pwm_volume_level1","pwm_volume_total"],"batch":"y9","label":"九窗密集 对 近期四窗（同臂同种子）","type":"cross"},{"doc":"doc/2026-12-17阶段总结.md","lean":"positive","text":"单窗改三窗：ΔAUC +0.006056，含样本量与更新步数变化（旧契约开发留出）","type":"doc"}],"goals":["G2"],"id":"d1.panel.dense","name":"密集多窗监督（相邻九窗）","next":["在第二个时间锚点上复验多窗收益","叠加 Sample-Age 时间年龄条件化"],"notes":["三组都以第 19 周留出评测，缺第二个评测时点，只能记初步有效。"],"route":"d1.panel","summary":"训练端用重叠的相邻周锚点扩充监督样本，评测仍用末窗留出。"},{"evidence":[{"edges":["B0-N0","B1-N1"],"invert":true,"label":"移除该分支（反向读作分支收益）","type":"edges"}],"goals":["G2"],"id":"d1.panel.count-branch","name":"合格播放计数分支","notes":["早期探索的分支级消融，仅一个评测时点。"],"route":"d1.panel","summary":"在共享输入之外单独处理合格播放计数。"},{"evidence":[{"edges":["B0-M0","B1-M1"],"label":"三类计数 对 单类计数","type":"edges"}],"goals":["G2"],"id":"d1.panel.activity-multi","name":"扩展为三种活动计数","route":"d1.panel","summary":"把合格播放分支扩展为三类活动计数。"},{"evidence":[{"edges":["C0-A0","C1-A1","K0-I0","K1-I1"],"label":"覆盖率之上增加全播放方向","type":"edges"},{"doc":"doc/2026-12-17阶段总结.md","lean":"positive","text":"加入曲目与有效播放（双方都有 EMA）：ΔAUC +0.001080","type":"doc"}],"goals":["G2"],"id":"d1.panel.full-play","name":"全播放曲目方向表示","notes":["早期探索，第 15 周留出。"],"route":"d1.panel","summary":"加入用户全部播放曲目的方向向量。"},{"evidence":[{"edges":["R0-C0","R1-C1"],"label":"增加覆盖率","type":"edges"}],"goals":["G2"],"id":"d1.panel.coverage","name":"曲目覆盖率特征","route":"d1.panel","summary":"以覆盖率概括用户与曲库的关系。"},{"evidence":[{"edges":["D0-R0","D1-R1"],"label":"全列切到复听和时距（多处改动）","role":"context","type":"edges"},{"doc":"doc/2026-12-17阶段总结.md","lean":"negative","text":"个人复听时距 memory5：ΔAUC −0.000077，暂缓","type":"doc"}],"goals":["G2"],"id":"d1.panel.repeat","name":"复听与时距专用表示","notes":["只有多因素改动的对照，不能归因到本机制。"],"route":"d1.panel","summary":"为复听行为与时间间隔单独建表示。"},{"evidence":[{"doc":"doc/2026-12-17阶段总结.md","lean":"negative","text":"其他听众 audience5：ΔAUC +0.000030，去重后转负，暂缓","type":"doc"}],"goals":["G2"],"id":"d1.panel.crowd","name":"其他听众与大盘特征","route":"d1.panel","summary":"引入群体行为统计作为额外输入列。"},{"evidence":[{"doc":"doc/2026-12-17阶段总结.md","lean":"negative","text":"会话深度方案 visits5：ΔAUC −0.000086，暂缓","type":"doc"}],"goals":["G2"],"id":"d1.panel.session","name":"会话深度特征","route":"d1.panel","summary":"以会话结构与深度补充周聚合。"},{"evidence":[{"doc":"doc/2026-12-17阶段总结.md","lean":"positive","text":"对屏蔽组 ΔAUC +0.002487，去重后 +0.002551；强树同样能利用","type":"doc"}],"goals":["G2"],"id":"d1.panel.interval30","name":"30 列播放间隔特征","route":"d1.panel","summary":"在周表上增加 30 列时距统计。"},{"goals":["G0"],"id":"d1.panel.multitask","name":"多任务迁移标签","notes":["已建任务卡，未执行。"],"route":"d1.panel","summary":"new_like_4w、new_pair_1w、回流、organic_start_1w 等异构任务卡。"},{"gap":2,"goals":["G4","G5"],"id":"d1.dual.events","name":"稠密用量流 + 稀疏关键事件流","next":["先为强树提供同信息源事件统计，才能区分信息增量与结构收益"],"refs":["gtslum","transact_v2"],"route":"d1.dual","summary":"两条互补输入流分治建模，事件附真实时间戳与时段语义。"},{"goals":["G4"],"id":"d1.dual.change-token","name":"慢变属性压缩为变化事件 Token","refs":["hstu"],"route":"d1.dual","summary":"属性只在变化时发出事件，避免重复记录挤占上下文。"},{"goals":["G4","G5"],"id":"d1.dual.onetrans","name":"宏观周期与微观事件统一交互","refs":["onetrans"],"route":"d1.dual","summary":"事件流编码后与周期 Token 拼接进同一因果 Transformer。"},{"evidence":[{"doc":"doc/2026-12-17阶段总结.md","lean":"positive","text":"连续时间版本 pulse5 对原网络 ΔAUC +0.000191，收益小","type":"doc"}],"goals":["G3"],"id":"d1.ct.kernel","name":"连续化衰减核与间隔调制门控","route":"d1.ct","summary":"在离散期距上加连续衰减核，兼顾表达力与 NPU 效率。"},{"goals":["G4"],"id":"d1.ct.tpp","name":"神经点过程编码","route":"d1.ct","summary":"以事件强度函数建模不规则行为。"},{"code":["model/analog.py"],"docs":["doc/pwm/analog.md"],"goals":["G2"],"id":"d1.retr.analog","name":"相似历史片段检索后续","notes":["登记批次已停发，没有指标可用。"],"refs":["modernnca"],"route":"d1.retr","summary":"匹配训练库中相似两周片段，汇总其后续四周行为。"},{"goals":["G3"],"id":"d1.retr.prototype","name":"可学习原型银行","refs":["modernnca"],"route":"d1.retr","summary":"用少量原型向量代替全库检索。"},{"goals":["G3"],"id":"d1.retr.context","name":"锚点内无标签群体上下文 Token","refs":["tabicl"],"route":"d1.retr","summary":"只用合法历史特征构造群体分布向量。"},{"code":["model/embed.py"],"docs":["doc/pwm/yambda-05.md"],"evidence":[{"candidate":"pwm_mean","label":"分位点 PLE 对 线性投影","reference":"pwm_grid_linear","type":"contrast"}],"goals":["G2"],"id":"d2.ple.quantile","name":"分位点 PLE 对线性标量投影","route":"d2.ple","summary":"8 段分位点 PLE 与不拟合分位点的线性投影对照。"},{"docs":["doc/pwm/grid.md"],"evidence":[{"candidate":"pwm_grid_sparse","label":"稀疏列固定刻度 对 分位点","reference":"pwm_mean","type":"contrast"}],"goals":["G2"],"id":"d2.ple.sparse","name":"稀疏列改用固定刻度","route":"d2.ple","summary":"八段中至少四段过窄的列改用固定刻度。"},{"docs":["doc/pwm/grid.md"],"evidence":[{"candidate":"pwm_grid_fixed","label":"固定刻度 对 分位点","reference":"pwm_mean","type":"contrast"}],"goals":["G2"],"id":"d2.ple.fixed","name":"全列固定刻度","route":"d2.ple","summary":"所有列固定为同样的八段。"},{"code":["model/next_fields.py"],"evidence":[{"batches":["36"],"doc":"doc/algorithms/feedback-validation.md","text":"第 36 批含编码改动，处置为转向；指标未在公开快照发布。","type":"record"},{"batches":["37"],"doc":"doc/algorithms/research.md","text":"回放据第 37 批反馈拟议 sqrt 对 threshold 单因素比较，尚无效果结论。","type":"record"}],"goals":["G0"],"id":"d2.ple.next","name":"NEXT 编码：threshold / sqrt / piecewise","notes":["经验库 06§4#3：重复 log1p 会损失分辨率。"],"route":"d2.ple","summary":"NEXT 列编码的三种取值单因素比较。"},{"gap":2,"goals":["G2"],"id":"d2.plr.symlog","name":"Symlog + PLR 周期嵌入旁路","refs":["ple","realmlp"],"route":"d2.plr","summary":"symlog(x) 送入可学习频率编码后与 PLE 拼接。"},{"gap":3,"goals":["G2"],"id":"d2.hurdle.conditional","name":"非零条件分位 PLE","next":["与原 PLE、Symlog-PLR、二者混合做等参消融"],"refs":["dreamerv3"],"route":"d2.hurdle","summary":"分位点只在非零且在场的观测上拟合。"},{"gap":2,"goals":["G2"],"id":"d2.hurdle.gate","name":"缺席 / 合法零 / 非零三态显式分离","route":"d2.hurdle","summary":"为合法零与非零指示提供门控嵌入。"},{"code":["model/pwm.py"],"docs":["doc/pwm/yambda-19.md"],"evidence":[{"candidate":"pwm_local_scaled","label":"相对四周均值：缩放 对 不缩放","reference":"pwm_local_plain","type":"contrast"},{"candidate":"pwm_lag_scaled","label":"相对上周：缩放 对 不缩放","reference":"pwm_lag_plain","type":"contrast"},{"candidate":"pwm_local_scaled","label":"对照：总量加波动与出席、不含偏差","reference":"pwm_context","role":"context","type":"contrast"}],"goals":["G2"],"id":"d2.relative.volatility","name":"个人波动缩放","route":"d2.relative","summary":"相对四周均值或上周，按个人波动缩放。"},{"docs":["doc/pwm/yambda-04.md"],"evidence":[{"candidate":"pwm_relative4","label":"有界相对差 对 原始差值","reference":"pwm_delta4","type":"contrast"}],"goals":["G2"],"id":"d2.relative.bounded","name":"有界相对差","route":"d2.relative","summary":"近期水平与有界差代替近期水平与原始差值。"},{"gap":2,"goals":["G2"],"id":"d2.relative.san","name":"因果 SAN + 残差门控","refs":["san"],"route":"d2.relative","summary":"个人历史前缀归一化与原始绝对编码门控融合。"},{"docs":["doc/pwm/yambda-01.md","doc/pwm/yambda-02.md"],"evidence":[{"candidate":"pwm_mean","label":"组均值 对 状态令牌","reference":"pwm_base","type":"contrast"},{"candidate":"pwm_bridge_mean","label":"跨周传组均值 对 传状态","reference":"pwm_base","type":"contrast"},{"candidate":"pwm_both_mean","label":"对照：两处取均值","reference":"pwm_base","role":"context","type":"contrast"},{"candidate":"pwm_readout_mean","label":"对照：只改读出","reference":"pwm_base","role":"context","type":"contrast"}],"goals":["G2"],"id":"d3.groups.mean","name":"语义组均值汇聚（替代状态令牌）","route":"d3.groups","summary":"每周读出与跨周传递用语义组均值，不另设学习状态。"},{"docs":["doc/pwm/yambda-03.md"],"evidence":[{"candidate":"pwm_mean","label":"语义十组 对 单组","reference":"pwm_single_mean","type":"contrast"},{"candidate":"pwm_base","label":"十组 对 单组（状态模型）","reference":"pwm_single","type":"contrast"}],"goals":["G2"],"id":"d3.groups.semantic","name":"语义多组对单组压缩","route":"d3.groups","summary":"保留十个语义组，而不是全部列压成一组。"},{"code":["model/next_fields.py"],"evidence":[{"recipe":"recipes/research_next_group_size_lr3e-4.json","text":"第 61 批后登记每 8 列一组和语义组，三任务分别有匹配随机对照。","type":"plan"}],"goals":["G0","G2"],"id":"d3.groups.grain","name":"NEXT · 等宽字段组","route":"d3.groups","summary":"每 4、8、16、32 列单独投影。先与语义组对比，再在等宽组之间比较。"},{"docs":["doc/pwm/grouping.md"],"evidence":[{"candidate":"pwm_mean","label":"语义分组 对 均衡分组","reference":"pwm_balanced_mean","type":"contrast"}],"goals":["G2"],"id":"d3.groups.balanced","name":"语义分组对均衡打散","route":"d3.groups","summary":"同样十组，但每组均分字段。"},{"code":["model/pwm.py"],"docs":["doc/pwm/yambda-09.md"],"evidence":[{"candidate":"pwm_dynamic","label":"动态权重 对 组均值","reference":"pwm_mean","type":"contrast"},{"candidate":"pwm_fixed","label":"固定权重 对 组均值","reference":"pwm_mean","type":"contrast"},{"candidate":"pwm_dynamic","label":"对照：动态权重保留幅度","reference":"pwm_dynamic_raw","role":"context","type":"contrast"},{"candidate":"pwm_fixed","label":"对照：固定权重保留幅度","reference":"pwm_fixed_raw","role":"context","type":"contrast"},{"candidate":"pwm_dynamic","label":"对照：只缩放整组","reference":"pwm_scale","role":"context","type":"contrast"}],"goals":["G2"],"id":"d3.groups.pool","name":"组内字段动态/固定加权","route":"d3.groups","summary":"组内按当周表示或固定列权重聚合。"},{"code":["model/group_query.py"],"docs":["doc/pwm/yambda-28.md"],"goals":["G2"],"id":"d3.groups.query","name":"字段组分别打分查询","notes":["登记批次停发，只能核算成本。"],"route":"d3.groups","summary":"同一周的不同字段组分别打分选周。"},{"goals":["G2"],"id":"d3.groups.auto","name":"组内显著性门控与自动聚类分组","route":"d3.groups","summary":"减少对人工语义组标注的依赖。"},{"code":["model/direct.py"],"docs":["doc/pwm/yambda-21.md"],"evidence":[{"candidate":"pwm_projection_local","label":"逐列直投 对 仅总量","reference":"pwm_volume_total","type":"contrast"},{"candidate":"pwm_projection_local","label":"对照：各组投影取均值广播","reference":"pwm_projection_shared","role":"context","type":"contrast"},{"candidate":"pwm_projection_local","label":"对照：错置一组","reference":"pwm_projection_rotated","role":"context","type":"contrast"},{"candidate":"pwm_projection_local","label":"对主力神经网络模型 E","reference":"joint_E","role":"context","type":"contrast"},{"candidate":"pwm_projection_local","label":"对容量对照 J","reference":"joint_J","role":"context","type":"contrast"}],"gap":2,"goals":["G2"],"id":"d3.column.projection","name":"逐列直投残差到原组","next":["并入 Panel-TabM 作无损输入旁路"],"notes":["错置一组的机制对照未全部通过，项目据此停止加深本组合；直投收益仍在。"],"route":"d3.column","summary":"每列按正负方向投影回所属语义组。"},{"code":["model/direct.py"],"docs":["doc/pwm/yambda-21.md"],"evidence":[{"candidate":"pwm_projection_magnitude","label":"绝对偏差投影 对 仅总量","reference":"pwm_volume_total","type":"contrast"},{"candidate":"pwm_projection_magnitude","label":"对照：均值广播","reference":"pwm_projection_magnitude_shared","role":"context","type":"contrast"}],"goals":["G2"],"id":"d3.column.magnitude","name":"逐列绝对偏差投影","route":"d3.column","summary":"只投影绝对偏差，不保留方向。"},{"evidence":[{"doc":"doc/2026-12-17阶段总结.md","lean":"negative","text":"同深度下逐列编码比普通投影低 0.000761（stable5 复现后）","type":"doc"}],"goals":["G2"],"id":"d3.column.stack","name":"逐列 Transformer 堆叠","route":"d3.column","summary":"旧版逐列 Token 双层堆叠。"},{"gap":2,"goals":["G3"],"id":"d3.column.latent","name":"潜查询瓶颈注意力读取宽表","route":"d3.column","summary":"少量可学习 Latent Token 跨全部列读取。"},{"goals":["G3"],"id":"d3.patch.overlap","name":"重叠多尺度 Patch","refs":["patchtst","timemixer"],"route":"d3.patch","summary":"1/2/4 周并行 Patch Token。"},{"goals":["G3"],"id":"d3.inverted.causal","name":"因果前缀倒置编码","refs":["itransformer"],"route":"d3.inverted","summary":"每个锚点先逐列提轨迹再跨列交互。"},{"code":["model/pwm.py"],"docs":["doc/pwm/yambda-01.md"],"evidence":[{"candidate":"pwm_block","label":"整块注意力 对 只传状态","reference":"pwm_base","type":"contrast"}],"goals":["G2"],"id":"d4.block.pwm-full","name":"状态网开放全部历史字段通道","route":"d4.block","summary":"不只传状态，打开全部历史字段注意力通道。"},{"evidence":[{"edges":["G0-T0","G1-T1"],"label":"加一层时间注意力","type":"edges"}],"goals":["G2"],"id":"d4.block.week-attn","name":"增加一层跨周注意力（早期主干）","route":"d4.block","summary":"门控主干上打开一层时间注意力。"},{"evidence":[{"edges":["V0-O0","V1-O1","W0-Z0","W1-Z1"],"label":"两层 对 一层","type":"edges"}],"goals":["G2"],"id":"d4.block.depth2","name":"跨周注意力加深到两层","route":"d4.block","summary":"一层加至两层。"},{"evidence":[{"edges":["L0-X0","L1-X1","I0-Y0","I1-Y1"],"label":"96 维 对 64 维","type":"edges"}],"goals":["G2"],"id":"d4.block.width","name":"宽度 64 → 96","route":"d4.block","summary":"加宽是否值得额外计算。"},{"evidence":[{"edges":["P0-G0","P1-G1"],"label":"门控残差 对 普通残差","type":"edges"}],"goals":["G2"],"id":"d4.block.gated-residual","name":"门控残差","route":"d4.block","summary":"以门控残差替换普通残差。"},{"evidence":[{"edges":["T0-T1","G0-G1","P0-P1"],"label":"打开专家（早期探索）","type":"edges"},{"factor":"moe","label":"跨期正式判定：E 对关专家 J","type":"verdict"},{"doc":"doc/2026-12-17阶段总结.md","lean":"negative","text":"早期分群专家加多任务对三窗基础 ΔAUC −0.000178，组合未拆分","type":"doc"}],"goals":["G2"],"id":"d4.block.moe","name":"用户专家路由（MoE）","route":"d4.block","summary":"按用户路由到多个专家头。"},{"code":["model/next_core.py"],"docs":["doc/pwm/yambda-24.md"],"evidence":[{"candidate":"pwm_next_joint","label":"六层深骨干 对 单层主力 E","reference":"joint_E","type":"contrast"}],"goals":["G2","G3"],"id":"d4.block.next-deep","name":"NEXT 六层深骨干（随机初始化）","notes":["报告归因：无预训练直接堆 6 层不占优，单窗监督下过拟合与欠优化并存。"],"route":"d4.block","summary":"6 层 256 维块因果联合注意力。"},{"code":["model/next_attention.py"],"evidence":[{"batches":["44"],"doc":"doc/algorithms/feedback-validation.md","text":"第 44 批主干比较整体转向，drop_75 上保留局部双指标线索；指标未公开发布。","type":"record"}],"goals":["G0","G2"],"id":"d4.block.factored","name":"分解注意力对块注意力（NEXT）","next":["按种子 131/132/133 复验第 44 批主干比较"],"notes":["独立种子复验配置已预编（recipes/transfer/next/backbone/research_next_backbone_lr1e-4_b40ea55424.json），尚未执行。"],"route":"d4.block","summary":"时间轴与语义组轴分解，层数 4/6/8。"},{"code":["model/next_attention.py"],"goals":["G0","G2"],"id":"d4.block.capacity-next","name":"NEXT · 宽度与粒度","route":"d4.block","summary":"固定八头，每次只改变宽度、层数或分组之一。先比较 256×6、256×8 和 512×8。"},{"evidence":[{"doc":"doc/2026-12-17阶段总结.md","lean":"negative","text":"显式特征交叉 interact5 对 G2：ΔAUC −0.004209，暂停该实现","type":"doc"}],"goals":["G2"],"id":"d4.block.cross","name":"显式旧特征交叉","route":"d4.block","summary":"手工指定的特征交叉项。"},{"gap":3,"goals":["G2","G3"],"id":"d4.tabm.panel","name":"Panel-TabM 隐式集成头","next":["K=16 对等参数 K=1 扩宽版与平均 logit 消融"],"refs":["tabm"],"route":"d4.tabm","summary":"BatchEnsemble 适配器产出 K 个子预测，推理取均值。"},{"gap":2,"goals":["G2"],"id":"d4.tabm.collective","name":"子预测独立损失训练","refs":["tabm"],"route":"d4.tabm","summary":"对 K 个子预测分别算 BCE 再平均，保持多样性。"},{"gap":2,"goals":["G3"],"id":"d4.hstu.silu","name":"SiLU 逐点门控注意力","refs":["hstu"],"route":"d4.hstu","summary":"以逐点 SiLU 聚合替代 Softmax，保留幅度。"},{"goals":["G3"],"id":"d4.hybrid.delta","name":"Gated DeltaNet + 全注意力交替","refs":["nuformer2"],"route":"d4.hybrid","summary":"浅层增量状态、顶层全注意力。"},{"goals":["G3"],"id":"d4.hybrid.ssm","name":"xLSTM / SSM 状态层","refs":["tirex"],"route":"d4.hybrid","summary":"循环结构天然追踪累积与衰减。"},{"gap":1,"goals":["G3"],"id":"d4.tsffn.lora","name":"语义组低秩专属 FFN","refs":["rankmixer"],"route":"d4.tsffn","summary":"共享主干 FFN + 每组 r=8 适配器。"},{"code":["model/pwm.py"],"docs":["doc/pwm/yambda-14.md"],"evidence":[{"candidate":"pwm_refine_both","label":"二次交互 对 无二次交互","reference":"pwm_mean","type":"contrast"},{"candidate":"pwm_refine_both","label":"对照：查询与值均取首次输入","reference":"pwm_refine_neither","role":"context","type":"contrast"},{"candidate":"pwm_refine_both","label":"对照：只更新查询键","reference":"pwm_refine_keys","role":"context","type":"contrast"},{"candidate":"pwm_refine_both","label":"对照：只更新值","reference":"pwm_refine_values","role":"context","type":"contrast"},{"candidate":"pwm_refine_both","label":"对照：只传组改变量均值","reference":"pwm_refine_global","role":"context","type":"contrast"}],"goals":["G2"],"id":"d4.tsffn.refine","name":"看过历史后当周组间二次交互","route":"d4.tsffn","summary":"历史汇聚后再让当周各组交互一次。"},{"code":["model/pwm.py"],"docs":["doc/pwm/yambda-10.md"],"evidence":[{"candidate":"pwm_linked","label":"分组跨周注意力 对 组均值","reference":"pwm_mean","type":"contrast"},{"candidate":"pwm_linked","label":"对照：传同期平均内容","reference":"pwm_weights","role":"context","type":"contrast"},{"candidate":"pwm_linked","label":"对照：以均值选周","reference":"pwm_values","role":"context","type":"contrast"},{"candidate":"pwm_linked","label":"对照：均值选周并传均值","reference":"pwm_shared","role":"context","type":"contrast"},{"candidate":"pwm_linked","label":"对照：消息平均传回","reference":"pwm_pooled","role":"context","type":"contrast"}],"goals":["G2"],"id":"d4.tsffn.group-axis","name":"分组跨周注意力","route":"d4.tsffn","summary":"各语义组各自选历史周、传回各自内容。"},{"docs":["doc/pwm/yambda-11.md","doc/pwm/yambda-15.md"],"evidence":[{"candidate":"pwm_volume_total","label":"总量读出 对 无总量","reference":"pwm_mean","type":"contrast"},{"candidate":"pwm_volume_total","label":"对主力神经网络模型 E","reference":"joint_E","role":"context","type":"contrast"}],"goals":["G1","G2"],"id":"d4.tsffn.readout","name":"总量专用读出","next":["与逐列直投、Panel-TabM 组合"],"route":"d4.tsffn","summary":"把有效次数总量与变化直接接到读出端。"},{"docs":["doc/pwm/volume.md"],"evidence":[{"candidate":"pwm_volume_full","label":"完整计数支路 对 无支路","reference":"pwm_mean","type":"contrast"},{"candidate":"pwm_volume_full","label":"对照：输入置零","reference":"pwm_volume_zero","role":"context","type":"contrast"},{"candidate":"pwm_volume_full","label":"对照：只用总量","reference":"pwm_volume_total","role":"context","type":"contrast"},{"candidate":"pwm_volume_full","label":"对照：除总量外的统计","reference":"pwm_volume_profile","role":"context","type":"contrast"},{"candidate":"pwm_volume_full","label":"对照：周内按取值排序","reference":"pwm_volume_sorted","role":"context","type":"contrast"}],"goals":["G2"],"id":"d4.tsffn.count-path","name":"完整计数支路","route":"d4.tsffn","summary":"与主网同一输入公式的完整计数支路。"},{"code":["model/pwm.py"],"docs":["doc/pwm/yambda-02.md"],"evidence":[{"candidate":"pwm_bridge_mean","label":"跨周传递 对 仅当周（组均值）","reference":"pwm_local_mean","type":"contrast"},{"candidate":"pwm_base","label":"跨周传递 对 仅当周（状态）","reference":"pwm_local_state","type":"contrast"}],"goals":["G2"],"id":"d5.relpos.passing","name":"跨周历史信息传递","route":"d5.relpos","summary":"时间注意力访问过去周，而不是只看当周。"},{"docs":["doc/pwm/yambda-01.md"],"evidence":[{"candidate":"pwm_base","label":"有逐列卷积 对 无","reference":"pwm_no_conv","type":"contrast"}],"goals":["G2"],"id":"d5.relpos.conv","name":"逐列因果卷积","route":"d5.relpos","summary":"在状态演化之外保留单列时间趋势。"},{"code":["model/pwm.py"],"docs":["doc/pwm/yambda-12.md"],"evidence":[{"candidate":"pwm_mean","label":"按内容选周 对 前缀等权","reference":"pwm_paths_flat_point","type":"contrast"},{"candidate":"pwm_paths_learn_point","label":"当周列卷积：选周 对 仅本周","reference":"pwm_paths_self_point","type":"contrast"},{"candidate":"pwm_paths_flat","label":"对照：列卷积保留历史、前缀等权","reference":"pwm_mean","role":"context","type":"contrast"},{"candidate":"pwm_paths_flat","label":"对照：消息仅本周","reference":"pwm_paths_self","role":"context","type":"contrast"}],"goals":["G2"],"id":"d5.relpos.paths","name":"按内容挑选历史周","route":"d5.relpos","summary":"前缀等权与按内容选周的历史通路对照。"},{"docs":["doc/pwm/yambda-08.md"],"evidence":[{"candidate":"pwm_combined","label":"相似度+周距 对 默认注意力","reference":"pwm_mean","type":"contrast"},{"candidate":"pwm_combined","label":"对照：只按周距","reference":"pwm_recent","role":"context","type":"contrast"},{"candidate":"pwm_similar","label":"对照：只按相似度对等权","reference":"pwm_flat","role":"context","type":"contrast"},{"candidate":"pwm_combined","label":"对照：反转相似度","reference":"pwm_opposite","role":"context","type":"contrast"}],"goals":["G2"],"id":"d5.relpos.match","name":"相似周与周距加权","route":"d5.relpos","summary":"按相似度与周距给历史周加权。"},{"docs":["doc/pwm/yambda-07.md"],"evidence":[{"candidate":"pwm_fs","label":"快慢双态 对 组均值","reference":"pwm_mean","type":"contrast"},{"candidate":"pwm_fs","label":"对照：双快","reference":"pwm_ff","role":"context","type":"contrast"},{"candidate":"pwm_fs","label":"对照：双慢","reference":"pwm_ss","role":"context","type":"contrast"},{"candidate":"pwm_fs","label":"对照：交换两个通道","reference":"pwm_sf","role":"context","type":"contrast"},{"candidate":"pwm_fs","label":"对照：双等权","reference":"pwm_uu","role":"context","type":"contrast"}],"goals":["G2"],"id":"d5.relpos.halflife","name":"快慢双半衰期状态记忆","route":"d5.relpos","summary":"并行一周与四周半衰期两个状态通道。"},{"gap":2,"goals":["G2","G3"],"id":"d5.relpos.alibi","name":"可学习多头衰减率偏置","refs":["tencent_decay"],"route":"d5.relpos","summary":"不同注意力头自动学习不同遗忘率。"},{"code":["model/pwm.py"],"docs":["doc/pwm/yambda-04.md","doc/pwm/yambda-16.md"],"evidence":[{"candidate":"pwm_delta1","label":"单周差分 对 组均值","reference":"pwm_mean","type":"contrast"},{"candidate":"pwm_delta1","label":"对照：分别输入两周水平","reference":"pwm_level1","role":"context","type":"contrast"}],"goals":["G2"],"id":"d5.trend.delta1","name":"相邻周差分","route":"d5.trend","summary":"近期水平加单周变化，代替两周水平。"},{"docs":["doc/pwm/yambda-04.md"],"evidence":[{"candidate":"pwm_delta4","label":"四周差分 对 组均值","reference":"pwm_mean","type":"contrast"},{"candidate":"pwm_delta4","label":"对照：分别输入水平","reference":"pwm_level4","role":"context","type":"contrast"}],"goals":["G2"],"id":"d5.trend.delta4","name":"四周手工差分","route":"d5.trend","summary":"两段四周的近期水平与差值。"},{"docs":["doc/pwm/yambda-15.md"],"evidence":[{"candidate":"pwm_volume_delta1","label":"总量+差分 对 仅总量","reference":"pwm_volume_total","type":"contrast"}],"goals":["G2"],"id":"d5.trend.volume-delta","name":"总量之上叠加单周差分","route":"d5.trend","summary":"在总量读出上再显式加入每列单周变化。"},{"docs":["doc/pwm/yambda-15.md"],"evidence":[{"candidate":"pwm_volume_level1","label":"总量+两周水平 对 仅总量","reference":"pwm_volume_total","type":"contrast"}],"goals":["G2"],"id":"d5.trend.volume-level","name":"总量之上叠加两周水平","route":"d5.trend","summary":"在总量读出上再给两周各自水平。"},{"docs":["doc/pwm/yambda-06.md"],"evidence":[{"candidate":"pwm_field11","label":"逐列幅度 对 组均值","reference":"pwm_mean","type":"contrast"},{"candidate":"pwm_field11","label":"对照：先取组均值","reference":"pwm_group11","role":"context","type":"contrast"},{"candidate":"pwm_field1","label":"对照：只看前一周","reference":"pwm_group1","role":"context","type":"contrast"},{"candidate":"pwm_field11","label":"对照：同参数只投影当期水平","reference":"pwm_field0","role":"context","type":"contrast"}],"goals":["G2"],"id":"d5.trend.field-magnitude","name":"逐列变化幅度先于合并","route":"d5.trend","summary":"先算逐列变化幅度再合并，避免组均值内抵消。"},{"code":["model/pwm.py"],"docs":["doc/pwm/yambda-13.md"],"evidence":[{"candidate":"pwm_contrast_learn_delta","label":"差分头 对 组均值","reference":"pwm_mean","type":"contrast"},{"candidate":"pwm_contrast_learn_delta","label":"对照：两段相加","reference":"pwm_contrast_learn_mean","role":"context","type":"contrast"},{"candidate":"pwm_contrast_fixed_delta","label":"对照：段内等权时差分对相加","reference":"pwm_contrast_fixed_mean","role":"context","type":"contrast"},{"candidate":"pwm_contrast_learn_delta","label":"对照：分散周差分","reference":"pwm_contrast_spaced","role":"context","type":"contrast"}],"goals":["G2"],"id":"d5.trend.diff-heads","name":"跨周差分注意力头","route":"d5.trend","summary":"一半注意力头专门做近期减旧期。"},{"goals":["G3"],"id":"d5.trend.learned-multiscale","name":"可学习多尺度分解","refs":["timemixer"],"route":"d5.trend","summary":"TimeMixer 式趋势/季节可学习混合。"},{"code":["model/return_days.py"],"docs":["doc/pwm/yambda-20.md"],"evidence":[{"candidate":"pwm_return_both","label":"间隔+等待 对 仅总量","reference":"pwm_volume_total","type":"contrast"},{"candidate":"pwm_return_both","label":"对照：仅间隔长度","reference":"pwm_return_duration","role":"context","type":"contrast"},{"candidate":"pwm_return_both","label":"对照：仅当前等待","reference":"pwm_return_risk","role":"context","type":"contrast"},{"candidate":"pwm_return_days","label":"对照：周内忽略日期","reference":"pwm_return_bag","role":"context","type":"contrast"}],"goals":["G2"],"id":"d5.hazard.interval","name":"日级回访间隔与当前等待偏置","notes":["AP 一致升高但 AUC 下降的分歧尚未查明。"],"route":"d5.hazard","summary":"把回访间隔与当前等待作为注意力偏置。"},{"code":["rsi/pwm_pilot.py"],"docs":["doc/pwm/survival.md"],"goals":["G2"],"id":"d5.hazard.survival","name":"等待时间与个人回访分布","notes":["预登记的条件分支，触发条件（字段组查询完整回传）未满足。"],"route":"d5.hazard","summary":"以个人历史回访间隔分布定位当前等待。"},{"evidence":[{"doc":"doc/2026-12-17阶段总结.md","lean":"positive","text":"七天播放量分布与条件风险 bridge5：ΔAUC +0.000328，仅 1/3 区间完全为正","type":"doc"}],"gap":1,"goals":["G0","G2"],"id":"d5.hazard.pmf","name":"离散时间风险率辅助头","refs":["deephit"],"route":"d5.hazard","summary":"预测未来逐期在场风险与活跃档位迁移。"},{"code":["model/weekalign.py"],"docs":["doc/pwm/yambda-22.md"],"evidence":[{"candidate":"pwm_align_same","label":"周位对齐 对 仅总量","reference":"pwm_volume_total","type":"contrast"},{"candidate":"pwm_align_same","label":"对照：日位错开","reference":"pwm_align_shift","role":"context","type":"contrast"},{"candidate":"pwm_align_same","label":"对照：此前八周全部出席日","reference":"pwm_align_all","role":"context","type":"contrast"},{"candidate":"pwm_align_binary_same","label":"对照：仅活跃与周龄","reference":"pwm_align_binary_shift","role":"context","type":"contrast"}],"goals":["G2"],"id":"d5.calendar.align","name":"周内位置对齐","route":"d5.calendar","summary":"最近四周每天查询此前同一周内位置。"},{"docs":["doc/pwm/yambda-23.md"],"evidence":[{"candidate":"pwm_boundary_half_step","label":"减半边界 对 仅总量","reference":"pwm_volume_total","type":"contrast"},{"candidate":"pwm_boundary_half_step","label":"对照：无严格指示","reference":"pwm_boundary_half_smooth","role":"context","type":"contrast"},{"candidate":"pwm_boundary_half_step","label":"对照：当前水平与严格指示","reference":"pwm_boundary_level_step","role":"context","type":"contrast"},{"candidate":"pwm_boundary_half_smooth","label":"对照：无严格指示的水平","reference":"pwm_boundary_level_smooth","role":"context","type":"contrast"},{"candidate":"pwm_boundary_half_step","label":"对照：只给滑动总量","reference":"pwm_boundary_windows","role":"context","type":"contrast"}],"goals":["G2"],"id":"d5.calendar.boundary","name":"行为减半边界指示","route":"d5.calendar","summary":"显式给出减半边界与严格指示。"},{"gap":2,"goals":["G2","G3"],"id":"d5.calendar.length","name":"有效历史长度条件化（LAIN）","refs":["lain"],"route":"d5.calendar","summary":"以在场周数/缺失率做 FiLM 调制。"},{"goals":["G3"],"id":"d5.calendar.phase","name":"可逆周期相位调制","route":"d5.calendar","summary":"用月初/月末等合法周期相位调制基线。"},{"code":["model/next_history.py"],"docs":["doc/pwm/yambda-24.md","doc/pwm/yambda-29.md"],"evidence":[{"candidate":"pwm_next_initialized","label":"迁移预训练权重 对 匹配随机初始化","reference":"pwm_next_random","type":"contrast"}],"goals":["G0"],"id":"d6.dist.next","name":"NEXT 历史分布预训练（当前配方）","next":["任务对齐或潜空间目标","可塑性恢复微调诊断"],"notes":["只否定当前配方（目标、输出头、掩码与数据范围），不否定预训练路线。"],"refs":["hlgauss"],"route":"d6.dist","summary":"V1+0.5V2+0.5C 两轮历史预训练后迁移，解冻后关闭辅助。"},{"code":["model/next_history.py"],"docs":["doc/pwm/yambda-24.md","doc/pwm/yambda-29.md"],"evidence":[{"candidate":"pwm_next_full","label":"完整预训练方案 对 随机初始化","reference":"pwm_next_random","type":"contrast"}],"goals":["G0"],"id":"d6.dist.plan","name":"NEXT 整体方案对随机初始化","route":"d6.dist","summary":"预训练 + 解冻保留辅助的完整方案。"},{"code":["model/next_history.py"],"evidence":[{"batches":["56","60"],"doc":"doc/algorithms/next-alignment.md","text":"两个种子组的主任务均值均未超过分布目标。","type":"record"}],"goals":["G0"],"id":"d6.dist.huber","name":"单周期数值回归目标（Huber）","notes":["经验库 06§3#3：单周期数值回归预训练在内网无效。"],"route":"d6.dist","summary":"以回归损失代替分布目标。"},{"evidence":[{"doc":"doc/2026-12-17阶段总结.md","lean":"negative","text":"recall5：ΔAUC −0.013940","type":"doc"}],"goals":["G0"],"id":"d6.dist.recon","name":"周遮挡重建后全量微调","route":"d6.dist","summary":"遮整周重建，再全量微调。"},{"evidence":[{"doc":"doc/2026-12-17阶段总结.md","lean":"negative","text":"clock5 / grain5 对原网络 ΔAUC −0.000131 / −0.000471","type":"doc"}],"goals":["G0"],"id":"d6.dist.daily","name":"日级 SSL / 曲目质量预训练","route":"d6.dist","summary":"日粒度自监督与曲目质量目标。"},{"code":["model/next_dynamics.py"],"gap":3,"goals":["G0"],"id":"d6.dist.occurrence","name":"缺席感知目标（occurrence）","notes":["默认目标只在两端都在场时计损失，恰好漏掉衰减转变。"],"route":"d6.dist","summary":"把“从活跃跌入缺席”也纳入损失。"},{"code":["model/next_dynamics.py"],"goals":["G0","G2"],"id":"d6.dist.events","name":"中断和回访","route":"d6.dist","summary":"根据已知在场状态区分下一周中断与回访。事件槽与监督分别消融。"},{"code":["model/next_dynamics.py"],"gap":2,"goals":["G0"],"id":"d6.dist.volume4","name":"未来四周总量目标（volume4）","route":"d6.dist","summary":"预测未来四周聚合总量。"},{"code":["model/next_dynamics.py"],"goals":["G0","G2"],"id":"d6.dist.shift","name":"四周相对变化","route":"d6.dist","summary":"两段连续且覆盖完整的四周，预测个人行为量下降、平稳或增长。"},{"code":["model/next_history.py"],"gap":1,"goals":["G0"],"id":"d6.dist.balanced","name":"组均衡损失权重（balanced）","route":"d6.dist","summary":"降低宽组噪声对梯度的主导。"},{"code":["model/next_history.py"],"gap":2,"goals":["G0"],"id":"d6.dist.periodmask","name":"整期掩码（period_mask）","route":"d6.dist","summary":"遮整周，堵死同周衍生列复制捷径。"},{"code":["model/next_core.py"],"goals":["G0","G2"],"id":"d6.dist.mask","name":"整组与连续两周遮蔽","route":"d6.dist","summary":"分别检验组内派生冗余、相邻周复制能否解释迁移瓶颈。"},{"code":["model/next_history.py"],"goals":["G0"],"id":"d6.dist.norecon","name":"去掉单元重建（no_reconstruction）","route":"d6.dist","summary":"只保留预测目标。"},{"code":["experiments/algorithms/next_alignment.py","rsi/strategies.py"],"docs":["doc/algorithms/next-alignment.md"],"evidence":[{"recipe":"recipes/next_transfer.json","text":"完整参考方案已冻结登记，待执行端在 W15 排期验证；局部单因素失败不自动淘汰该路径。","type":"plan"}],"goals":["G0","G1","G2"],"id":"d6.dist.reference","name":"NEXT · 完整参考方案与反向消融","route":"d6.dist","summary":"512 宽 × 8 层 × 8 头、每 8 列分组、事件槽、V1+0.5V2+E1+0.5MCM 与 10+10 轮调度作为独立研究路径保留，并配齐反向消融。"},{"gap":3,"goals":["G0","G3"],"id":"d6.jepa.panel","name":"Panel-LeJEPA 潜空间世界模型","next":["固定骨干与微调配方，单因素对原 NEXT 与匹配随机初始化"],"refs":["lejepa","lewm"],"route":"d6.jepa","summary":"无解码头的多尺度潜空间预测。"},{"gap":2,"goals":["G0"],"id":"d6.jepa.sigreg","name":"SIGReg 防坍塌正则","refs":["lejepa","isotropic"],"route":"d6.jepa","summary":"随机投影匹配各向同性高斯。"},{"gap":2,"goals":["G0"],"id":"d6.jepa.cross-group","name":"同周跨语义组潜态预测（T-JEPA）","refs":["tjepa"],"route":"d6.jepa","summary":"从一组特征潜态预测另一组。"},{"gap":2,"goals":["G0"],"id":"d6.jepa.decoupled","name":"解耦编码器（主干不输入 [MASK]）","refs":["timemae"],"route":"d6.jepa","summary":"消除预训练与微调的输入分布偏移。"},{"code":["model/multiscale_core.py"],"gap":2,"goals":["G0"],"id":"d6.task.multiscale","name":"多尺度未来窗口目标（h=4）","refs":["pinnerformer"],"route":"d6.task","summary":"预测未来四期全表均值。"},{"code":["model/next_history.py"],"evidence":[{"batches":["42","45"],"doc":"doc/algorithms/feedback-validation.md","text":"第 42、45 批给出 5 轮预训练版本结果并处置为转向；指标未公开发布，2 轮单因素仍在候选。","type":"record"}],"goals":["G0"],"id":"d6.task.change","name":"变化量目标（change）","route":"d6.task","summary":"预测相对历史的变化。"},{"code":["model/next_history.py"],"evidence":[{"batches":["42","45"],"doc":"doc/algorithms/feedback-validation.md","text":"第 42、45 批给出 5 轮预训练版本结果并处置为转向；指标未公开发布，2 轮单因素仍在候选。","type":"record"}],"goals":["G0"],"id":"d6.task.window","name":"窗口聚合目标（window）","route":"d6.task","summary":"以未来窗口聚合代替单步目标。"},{"gap":3,"goals":["G0","G2"],"id":"d6.task.tapes","name":"通用组级窗口变化联合预测（TAPES-CPM）","refs":["tapes","toto"],"route":"d6.task","summary":"连续块掩码 + 组级算子目标 + 分位数头。"},{"gap":1,"goals":["G0"],"id":"d6.task.quantile","name":"分位数 Pinball 输出头","refs":["toto"],"route":"d6.task","summary":"以分位数头替代稠密分类头，参数降九成以上。"},{"goals":["G0"],"id":"d6.contrast.regime","name":"同用户时段状态对比","route":"d6.contrast","summary":"对比同一用户不同时间段的状态转移。"},{"goals":["G0"],"id":"d6.contrast.coles","name":"CoLES / MLEM 子序列对比","refs":["eafd"],"route":"d6.contrast","summary":"同一用户子序列互为正样本。"},{"gap":3,"goals":["G0","G3"],"id":"d6.unlabeled.multiwindow","name":"全量无标签多窗预训练语料","next":["同骨干对照同人群单窗预训练与全量多窗预训练"],"route":"d6.unlabeled","summary":"纳入锚点前全部合法可见用户与历史多窗。"},{"goals":["G0"],"id":"d6.unlabeled.synthetic","name":"合成非平稳先验预训练","refs":["toto","tabpfn"],"route":"d6.unlabeled","summary":"合成突变轨迹补充真实语料。"},{"code":["model/next_steps.py"],"docs":["doc/pwm/next_rate.md"],"evidence":[{"batches":["35"],"doc":"doc/algorithms/research.md","text":"第 35 批出现局部改善并进入探索；相对同学习率随机对照的收益须分别解释，尚未稳定超过。","type":"record"}],"goals":["G0"],"id":"d7.lowlr.lr","name":"提高微调学习率（1e-4 → 3e-4）","notes":["学习率复验批 y11lr 停发，没有指标。"],"route":"d7.lowlr","summary":"在冻结 1 轮后以更高学习率全量微调。"},{"code":["model/next_steps.py"],"evidence":[{"batches":["61"],"doc":"doc/algorithms/next-alignment.md","text":"两轮全冻结对只冻首轮，主任务三种子提高，另两任务均下降。保留主任务候选，转向字段粒度。","type":"record"}],"goals":["G0"],"id":"d7.lowlr.freeze","name":"冻结轮数与短微调","route":"d7.lowlr","summary":"解冻时点与总微调轮数的单因素配对。"},{"code":["rsi/strong_control.py","experiments/algorithms/next_alignment.py"],"docs":["doc/algorithms/next-alignment.md"],"evidence":[{"recipe":"recipes/transfer/next/finetune/research_next_finetune_lr3e-5.json","text":"完整参考结构上的可执行 B 臂强对照已登记（含等监督 10 轮与等总算力 20 轮），待真实执行。","type":"plan"}],"goals":["G0","G1","G2"],"id":"d7.lowlr.strong-b","name":"同结构充分监督随机初始化强对照 B（六臂体系）","route":"d7.lowlr","summary":"起点 10 轮、lr=0.002、不冻结骨干，按结构独立搜索与独立种子复验，在等监督与等总算力口径下持续跟踪 D−C、E−D、E−B、E−A、E−F。"},{"code":["model/next_steps.py"],"evidence":[{"recipe":"recipes/transfer/next/finetune/research_next_freeze_epochs_lr3e-4_9eba8f7c92.json","text":"预登记变体 layerwise，尚无回传。","type":"plan"},{"doc":"doc/2026-12-17阶段总结.md","lean":"negative","text":"降低编码器学习率 temper5 只挽回部分退化：ΔAUC −0.001506","type":"doc"}],"goals":["G0"],"id":"d7.lpft.layerwise","name":"分层学习率衰减（LLRD）","refs":["lpft"],"route":"d7.lpft","summary":"顶层高学习率、底层低学习率。"},{"code":["model/next_steps.py"],"evidence":[{"recipe":"recipes/transfer/next/finetune/research_next_freeze_epochs_lr3e-4_9eba8f7c92.json","text":"预登记变体 progressive，尚无回传。","type":"plan"}],"goals":["G0"],"id":"d7.lpft.progressive","name":"渐进分层解冻","route":"d7.lpft","summary":"自顶向下逐层解冻。"},{"code":["rsi/transfer_flow.py"],"gap":2,"goals":["G0"],"id":"d7.lpft.probe","name":"线性探测后微调（LP-FT）","refs":["lpft"],"route":"d7.lpft","summary":"先只训读出头，再解冻。"},{"gap":3,"goals":["G0"],"id":"d7.plasticity.sp","name":"Shrink-and-Perturb","next":["λ∈{0.7, 0.85}，与匹配随机初始化配对"],"refs":["loss_plasticity"],"route":"d7.plasticity","summary":"微调入口收缩预训练权重并注入新鲜初始化。"},{"gap":2,"goals":["G0"],"id":"d7.plasticity.l2init","name":"L2-Init 锚定正则","refs":["plasticity_causes"],"route":"d7.plasticity","summary":"约束权重靠近初始化。"},{"gap":2,"goals":["G0"],"id":"d7.plasticity.probe","name":"Local Redundancy 可塑性探针","refs":["local_redundancy"],"route":"d7.plasticity","summary":"不看下游标签诊断预训练是否锁死表征。"},{"code":["rsi/transfer_flow.py"],"goals":["G0"],"id":"d7.frozen.adapter","name":"冻结主干 + 线性/适配器头","refs":["ttm"],"route":"d7.frozen","summary":"只训练下游头或适配器。"},{"gap":2,"goals":["G0","G2"],"id":"d7.frozen.widedeep","name":"Wide \u0026 Deep-TabM 适配头","refs":["tabm"],"route":"d7.frozen","summary":"预训练表征 + 原始近期统计直连。"},{"goals":["G0"],"id":"d7.frozen.lora","name":"低秩适配微调","route":"d7.frozen","summary":"以 LoRA 微调主干。"},{"code":["model/next_steps.py"],"docs":["doc/pwm/yambda-24.md"],"evidence":[{"candidate":"pwm_next_full","label":"保留辅助 对 关闭辅助","reference":"pwm_next_initialized","type":"contrast"}],"goals":["G0"],"id":"d7.joint.aux","name":"解冻后保留辅助目标","notes":["报告记为唯一局部正线索，但第 11 周锚点上方向不一致。"],"route":"d7.joint","summary":"解冻后继续以弱权重保留预训练辅助损失。"},{"code":["model/next_steps.py","model/next_batch.py","model/backbone_checkpoint.py"],"docs":["doc/algorithms/next-alignment.md"],"evidence":[{"recipe":"recipes/research_next_aux_objective_lr3e-5.json","text":"四臂辅助目标对照（D 对 A）已登记，待真实执行。","type":"plan"},{"recipe":"recipes/research_next_aux_init_lr3e-5.json","text":"辅助头继承与重初始化对照已登记，待真实执行。","type":"plan"}],"goals":["G0","G2"],"id":"d7.joint.events-aux","name":"微调行为事件辅助四臂矩阵（A/B/C/D）","route":"d7.joint","summary":"解冻微调分别开关数值分布辅助与行为事件辅助，并对照预训练辅助头继承与重初始化两种策略。"},{"goals":["G0","G3"],"id":"d7.joint.task-token","name":"任务提示 Token 联合训练","refs":["nuformer2"],"route":"d7.joint","summary":"可学习任务 Token 条件化共享骨干。"},{"gap":1,"goals":["G0"],"id":"d7.joint.jepa-reg","name":"轻量潜态正则替代重建辅助","refs":["lejepa"],"route":"d7.joint","summary":"用 JEPA/SIGReg 或多尺度变化正则代替稠密重建。"},{"evidence":[{"edges":["A0-A1","C0-C1","R0-R1","Q0-Q1","D0-D1","B0-B1","H0-H1","F0-F1","M0-M1","N0-N1","U0-U1","V0-V1","I0-I1","K0-K1","L0-L1","W0-W1","X0-X1","S0-S1","Y0-Y1","O0-O1","Z0-Z1"],"label":"开 EMA 对 关 EMA（早期探索）","type":"edges"},{"doc":"doc/2026-12-17阶段总结.md","lean":"positive","text":"增加 EMA（双方都有曲目）：ΔAUC +0.000270，一个种子区间跨零","type":"doc"}],"goals":["G2"],"id":"d7.stable.ema","name":"引入权重 EMA","route":"d7.stable","summary":"训练末用权重指数平均。"},{"evidence":[{"edges":["L1-L2","L2-L3","S1-S2","S2-S3","O1-O2"],"label":"延长到一至两轮","type":"edges"}],"goals":["G2"],"id":"d7.stable.ema-long","name":"延长 EMA 衰减周期","route":"d7.stable","summary":"按完整训练轮延长 EMA 样本数。"},{"evidence":[{"edges":["D0-V0","D1-V1","B0-W0","B1-W1","A0-I0","A1-I1"],"label":"全局置乱 对 固定顺序","type":"edges"}],"goals":["G2"],"id":"d7.stable.shuffle","name":"全局置乱读取顺序","route":"d7.stable","summary":"训练侧用户顺序全局置乱。"},{"evidence":[{"doc":"doc/2026-12-17阶段总结.md","lean":"positive","text":"sizing5：批量 512→2,048，ΔAUC +0.001205，混排与更新次数同时变化","type":"doc"}],"goals":["G2"],"id":"d7.stable.cosine","name":"大批量 + 余弦衰减","route":"d7.stable","summary":"批量 2048+ 与余弦调度。"},{"evidence":[{"doc":"doc/2026-12-17阶段总结.md","lean":"positive","text":"span5 对原网络 ΔAUC +0.000141，收益小","type":"doc"}],"goals":["G2"],"id":"d7.stable.multihorizon","name":"多时距辅助监督","route":"d7.stable","summary":"以多个时间跨度的目标辅助主任务。"},{"evidence":[{"doc":"doc/2026-12-17阶段总结.md","lean":"negative","text":"ranking5 对 G2：ΔAUC −0.000261，暂停该实现","type":"doc"}],"goals":["G2"],"id":"d7.stable.ranking","name":"成对排序损失","route":"d7.stable","summary":"以排序损失辅助主任务。"},{"evidence":[{"edges":["H0-F0","H1-F1"],"label":"增加历史回归目标","type":"edges"}],"goals":["G2"],"id":"d7.stable.forecast","name":"历史播放量变化回归辅助","route":"d7.stable","summary":"增加历史回归目标作辅助损失。"},{"evidence":[{"edges":["B0-H0","B1-H1"],"label":"增加近四周编码","type":"edges"}],"goals":["G2"],"id":"d7.stable.recent4","name":"再编码最近四周","route":"d7.stable","summary":"额外编码最近四周历史。"},{"code":["model/norm.py"],"goals":["G1"],"id":"d8.stats.refit","name":"按任务人群重拟合归一化","notes":["经验库 06§4#1（内网）：可挽回约 80% 人群偏移掉分；本仓尚无单独对照。"],"route":"d8.stats","summary":"微调时按任务训练人群重新拟合统计量。"},{"gap":2,"goals":["G0","G3"],"id":"d8.stats.affine","name":"编码器入口可学习仿射校准","route":"d8.stats","summary":"子人群微调时做特征级仿射校准。"},{"gap":2,"goals":["G3"],"id":"d8.multiwindow.sample-age","name":"Sample-Age 时间年龄条件化","next":["多锚点时间外评测对照普通九窗"],"route":"d8.multiwindow","summary":"训练输入样本年龄，推理置 0。"},{"evidence":[{"doc":"doc/2026-12-17阶段总结.md","lean":"negative","text":"domain5 对 G2：ΔAUC −0.060203，停止沿用","type":"doc"}],"goals":["G2"],"id":"d8.multiwindow.adversarial","name":"对抗去日期","route":"d8.multiwindow","summary":"以对抗训练抹除时间信息。"},{"docs":["doc/2026-12-17阶段总结.md"],"evidence":[{"factor":"same_input","label":"主力模型 E 对同输入强树（W23/W27）","type":"verdict"},{"factor":"frozen","label":"主力模型 E 对冻结强树（W23/W27）","type":"verdict"}],"goals":["G1","G2"],"id":"d8.multiwindow.crossperiod","name":"跨期神经网络模型对同输入强树（正式判定）","notes":["正式判定由 evaluator/ 给出，本页只转述结论。","历史记录：A02 神经网络 VQ 模型对增强树的开发留出领先见 doc/2026-12-17阶段总结.md（旧契约口径，不并入本状态）。"],"route":"d8.multiwindow","summary":"冻结的主力神经网络模型与同输入强树在跨期上的正式对照。"},{"goals":["G3"],"id":"d8.granularity.resolution","name":"周月通用分辨率嵌入","refs":["ttm","moirai"],"route":"d8.granularity","summary":"显式接收周期长度与分辨率。"},{"goals":["G3"],"id":"d8.granularity.snapshot","name":"重训快照嵌入稳定","refs":["sum"],"route":"d8.granularity","summary":"快照平均抑制嵌入漂移。"},{"code":["experiments/algorithms/portable.py"],"docs":["doc/algorithms/transfer.md"],"goals":["G1"],"id":"d8.portable.core","name":"纯张量可移植内核","notes":["工程能力，已复算一致，不代表效果结论。"],"route":"d8.portable","summary":"核心模块脱离平台复算，黄金向量对账。"},{"code":["rsi/ceiling.py"],"goals":["G5","Final"],"id":"d8.portable.ceiling","name":"零训练信息探针与天花板预估","notes":["测量工具，产物不可登记。"],"route":"d8.portable","summary":"训练前估计信息源与任务上限。"}],"refs":{"chronos2":["Chronos-2","2025","https://arxiv.org/abs/2610.41956"],"deephit":["离散时间生存分析（ETH）","2026","https://www.research-collection.ethz.ch/server/api/core/bitstreams/2b004b1f-7a7c-4604-ad32-647805bdfb4d/content"],"densing":["蚂蚁 Densing Law","2026","https://arxiv.org/abs/2608.23392"],"dreamerv3":["DreamerV3（Symlog / Two-hot）","Nature 2025","https://arxiv.org/abs/2301.04104"],"eafd":["EAFD（事件序列嵌入对齐分析）","2026","https://arxiv.org/abs/2603.15713"],"fat":["FAT 结构化表达 Transformer","2025","https://arxiv.org/abs/2511.12081"],"fm_vs_gbdt":["事件序列上基础模型对 GBDT 的增量","2026","https://arxiv.org/abs/2611.18914"],"gtslum":["GTS-LUM 电信大用户模型","2025","https://arxiv.org/abs/2504.06511"],"hlgauss":["HL-Gauss（Stop Regressing）","ICML 2024","https://arxiv.org/abs/2403.03950"],"hstu":["HSTU","ICML 2024","https://arxiv.org/abs/2402.17152"],"isotropic":["各向同性高斯表征的稳定性","2026","https://arxiv.org/abs/2602.19373"],"itransformer":["iTransformer","ICLR 2024","https://arxiv.org/abs/2310.06625"],"lain":["LAIN 长度自适应","2026","https://arxiv.org/abs/2601.19142"],"lejepa":["LeJEPA \u0026 SIGReg","2025","https://arxiv.org/abs/2511.08544"],"lewm":["LeWorldModel","2026","https://arxiv.org/abs/2603.19312"],"llatte":["LLaTTE Scaling Law","2026","https://arxiv.org/abs/2601.20083"],"local_redundancy":["Local Redundancy","ICML 2026","https://arxiv.org/abs/2607.13432"],"loss_plasticity":["持续学习中的可塑性丧失","Nature 2024","https://pmc.ncbi.nlm.nih.gov/articles/PMC11338828/"],"lpft":["LP-FT","ICLR 2022","https://arxiv.org/abs/2202.10054"],"lum":["Alibaba LUM","2025","https://arxiv.org/abs/2502.08309"],"modernnca":["ModernNCA","ICLR 2025","https://arxiv.org/abs/2407.03257"],"moirai":["Moirai","ICML 2024","https://arxiv.org/abs/2402.02592"],"netflix":["Netflix 推荐基础模型","2025","https://netflixtechblog.com/foundation-model-for-personalized-recommendation-1a0bd8e02d39"],"nuformer":["NuFormer（消费习惯建模）","2025","https://arxiv.org/abs/2507.23267"],"nuformer2":["NuFormer 2.0","2026","https://arxiv.org/abs/2612.30145"],"onerec":["OneRec","2025","https://arxiv.org/abs/2502.18965"],"onetrans":["OneTrans","2025","https://arxiv.org/abs/2510.26104"],"patchtst":["PatchTST","ICLR 2023","https://arxiv.org/abs/2211.14730"],"pinnerformer":["PinnerFormer","KDD 2022","https://ai.stanford.edu/~jure/pubs/pinnerformer-kdd22.pdf"],"pinrec":["PinRec","2025","https://arxiv.org/abs/2504.10507"],"plasticity_causes":["可塑性丧失的成因拆解","2024","https://arxiv.org/abs/2402.18762"],"ple":["数值特征嵌入 PLE / Periodic","NeurIPS 2022","https://arxiv.org/abs/2203.05556"],"rankmixer":["RankMixer","2025","https://arxiv.org/abs/2507.15551"],"realmlp":["RealMLP","NeurIPS 2024","https://arxiv.org/abs/2407.04491"],"san":["RevIN / SAN 非平稳综述","IEEE TKDE 2026","https://www.computer.org/csdl/journal/tk/2026/12/11732182/2krXwOkagDu"],"scjepa":["SC-JEPA（报告记作 MTS-JEPA）","2026","https://arxiv.org/abs/2602.04643"],"ssl_transfer":["SSL 何时迁移到时序任务","2026","https://arxiv.org/abs/2605.19462"],"sum":["Meta SUM 在线用户表示","2023","https://arxiv.org/abs/2311.09544"],"sundial":["Sundial","ICML 2025","https://arxiv.org/abs/2502.00816"],"tabarena":["TabArena","NeurIPS 2025","https://arxiv.org/abs/2506.16791"],"tabicl":["TabICL","ICML 2025","https://arxiv.org/abs/2502.05564"],"tabm":["TabM","ICLR 2025","https://arxiv.org/abs/2410.24210"],"tabpfn":["TabPFN-2.5 技术报告","2025–2026","https://storage.googleapis.com/prior-labs-tabpfn-public/reports/TabPFN_2_5_tech_report.pdf"],"tapes":["TAPES","2026","https://arxiv.org/abs/2611.04747"],"tdmpc2":["TD-MPC2","ICLR 2024","https://arxiv.org/abs/2310.16828"],"tencent_decay":["腾讯长序列建模实践","2025","https://arxiv.org/abs/2510.21714"],"timedart":["TimeDART","2024","https://arxiv.org/abs/2410.05711"],"timemae":["TimeMAE","2023","https://arxiv.org/abs/2303.00320"],"timemixer":["TimeMixer / TimeXer（Time-Series-Library）","ICLR 2024/2025","https://github.com/thuml/Time-Series-Library"],"timemoe":["Time-MoE","ICLR 2025","https://openreview.net/forum?id=e1wDDFmlVu"],"timesfm":["TimesFM","2024–2026","https://github.com/google-research/timesfm"],"tirex":["TiRex（thuml/Time-Series-Library）","NeurIPS 2025","https://github.com/thuml/Time-Series-Library"],"tjepa":["T-JEPA（表格）","ICLR 2025","https://arxiv.org/abs/2410.05016"],"tjepa_time":["T-JEPA 时间间隔条件化（遥感）","2026","https://arxiv.org/abs/2610.05731"],"toto":["Toto 2.0","2026","https://arxiv.org/abs/2605.20119"],"transact_v2":["TransAct V2","Pinterest 2025","https://arxiv.org/abs/2506.02267"],"ttm":["Tiny Time Mixers","NeurIPS 2024","https://arxiv.org/abs/2401.03955"],"ultrahstu":["ULTRA-HSTU","2026","https://arxiv.org/abs/2602.16986"]},"report":"doc/algorithms/research-map.md","roadmap":[["P0","止血与破冰 G0","聚焦 W11 / W19 三任务，验证成本最低","首次稳定达成 G0：预训练跨多任务、多种子优于随机初始化",["H-A1","H-A2"]],["P1","端到端模型硬刚强树 G2 / G3","聚焦密集多窗与同输入强树双对照","神经网络模型跨期稳过 G2，并向 G3 推进",["H-B1","H-B2","H-B3"]],["P2","规模化正迁移与抗漂移 G3 / G4","全量无标签多窗、Sample-Age / LAIN 与双域","通用预训练模型双域复现，跨窗、跨任务、跨域达标",["H-C1","H-C2"]],["P3","双流范式跃迁与回网","稠密周期用量流加稀疏突变事件流","700 列周月数据原生验收",["H-D1"]]],"routes":[{"cons":"人工聚合损失事件级顺序与会话结构，也给同输入强树制造主场。","dim":"d1","id":"d1.panel","idea":"把用户历史整理成 [B, T, F] 周期面板，如 12 周 × 346 列，目标域 26 周 × 700 列。","innovation":"内生/外生特征语义分层；个人基准 + 相对轨迹双轨表示。","lum":5,"name":"固定周期聚合宽表（当前主线）","pros":"协议统一、脱敏友好、推理极快、跨周月易对齐。","refs":[],"works":"M4 / PWM / NEXT"},{"cons":"数据管道与显存开销大；须严格核验事件时间因果边界与同输入树口径。","dim":"d1","id":"d1.dual","idea":"稠密周期用量流与稀疏关键突变/账户事件流并行建模，慢变属性压缩为变化事件 Token。","innovation":"长期跃迁方向：周期用量流 + 稀疏关键事件流双轨。","lum":3,"name":"周期状态 + 稀疏事件双流分治","pros":"打破聚合信息上界；避免低价值高频事件挤占上下文；形成对强树的结构非对称。","refs":["nuformer","lum","hstu","netflix"],"works":"NuFormer 2.0、Alibaba LUM、HSTU、TransAct V2"},{"cons":"ODE/连续核在昇腾上效率低；纯周面板步数短，收益有限。","dim":"d1","id":"d1.ct","idea":"把缺席与间隔 Δt 作为连续时间核函数输入，而非离散补零网格。","innovation":"在离散物理期距上融入连续化衰减核或间隔调制门控。","lum":4,"name":"连续时间与不规则事件点过程","pros":"能刻画沉睡、回流、爆发间隔的连续动力学。","refs":["tjepa_time"],"works":"ContiFormer、Temporal T-JEPA、Neural Hawkes"},{"cons":"全表交叉注意力成本高；须严防训练/验证/跨期人群泄漏。","dim":"d1","id":"d1.retr","idea":"推理时参考训练库中相似用户原型或群体分布统计。","innovation":"可学习原型银行，或锚点内无标签群体上下文 Token。","lum":4,"name":"跨用户与群体上下文检索增强","pros":"抗跨期日历偏移与分布漂移；提升小样本泛化。","refs":["tabpfn","tabicl","modernnca"],"works":"TabPFN v2、TabICL、ModernNCA"},{"cons":"零膨胀列分位箱大量塌缩；跨期/人群偏移时冻结统计量掉分。","dim":"d2","id":"d2.ple","idea":"按训练人群分位点构造 K 段线性斜坡，再按列线性投影。","innovation":"与下面 PLR、零膨胀解耦、双轨归一化融合。","lum":5,"name":"位置 Z-score + 分位点 PLE（当前主线）","pros":"保留阈值附近的局部非线性分辨率；离群值天然截断。","refs":["ple"],"works":"Gorishniy 2022、M4 / NEXT"},{"cons":"对极端离群值敏感，需先做 Symlog 或分位正态化。","dim":"d2","id":"d2.plr","idea":"PLR(x)=ReLU(W[sin(2πcx), cos(2πcx)])，可学习频率，擅长平滑与高频局部响应。","innovation":"Symlog + PLR 与 PLE 双支路融合。","lum":5,"name":"PLR 周期性嵌入 + PLE 混合","pros":"时间切分表格基准上单模超越强树的常见标配。","refs":["ple","realmlp","tabm"],"works":"Gorishniy 2022、RealMLP、TabM"},{"cons":"输入张量略宽；须验证密集列上的边际收益。","dim":"d2","id":"d2.hurdle","idea":"每个数值格拆成“是否非零”与“非零条件下的分位/Symlog 值”，并与整期缺席严格三态分离。","innovation":"只在 x\u003e0 的观测上划 16/32 个条件分位箱，外加非零门控。","lum":5,"name":"零膨胀解耦编码（Hurdle Gate）","pros":"解决高零值列分箱塌缩；区分合法零、微弱非零与缺席。","refs":["dreamerv3"],"works":"DreamerV3 Symlog、Hurdle 模型"},{"cons":"手工缩放会扭曲幅度信息（个人波动缩放曾失败）。","dim":"d2","id":"d2.relative","idea":"沿可见历史前缀计算个人因果均值与尺度，绝对值通道与去平稳相对通道并轨。","innovation":"因果 SAN + 残差门控，保留原始绝对编码主路。","lum":5,"name":"个人基准—相对轨迹双轨归一化","pros":"避免人群/日历偏移使统计量失效，又不丢绝对活跃水平。","refs":["san"],"works":"RevIN、SAN、Non-stationary Transformer"},{"cons":"大组内单一线性层易稀释关键列；分组依赖人工元数据。","dim":"d3","id":"d3.groups","idea":"列按语义切分为 ≤24 组，每组投影为 1 个 Token，外加 STATE Token。","innovation":"组内特征显著性门控或自动相关性聚类分组。","lum":5,"name":"语义分组线性压缩（当前主线）","pros":"序列长度从 T·F 降到 T·(G+1)，控显存且保留语义结构。","refs":["rankmixer"],"works":"NEXT、RankMixer"},{"cons":"700 列 × 26 周 = 18,200 格，全注意力内存爆炸。","dim":"d3","id":"d3.column","idea":"每列独立嵌入保留方向，用线性复杂度或分组交叉注意力聚合。","innovation":"逐列直投残差 + Latent Query 瓶颈注意力，复杂度线性于列数。","lum":5,"name":"逐列独立 Token + 低秩/稀疏交互","pros":"信息零提前压缩，保留每列细微阈值信号。","refs":["tabpfn"],"works":"FT-Transformer、TabPFN v2"},{"cons":"12 周短序列切大 Patch 后步数过少。","dim":"d3","id":"d3.patch","idea":"把相邻 2 周、4 周拼为 Patch Token，显式表征“近期 4 周 vs 前 4 周”。","innovation":"1/2/4 周重叠滑动并行 Patch，严格左对齐因果掩码。","lum":5,"name":"多尺度 Temporal Patching","pros":"对齐下游 4 周任务尺度，压制单周噪声。","refs":["patchtst","timesfm","toto","chronos2","sundial"],"works":"PatchTST、TimesFM、Toto 2.0、TimeMAE"},{"cons":"用于逐期自回归预训练需做因果前缀倒置改造。","dim":"d3","id":"d3.inverted","idea":"把每列（或语义组）的完整历史压成一个变量 Token，再做跨变量注意力。","innovation":"在每个锚点上先做多尺度时间卷积/SSM 提轨迹，再做变量交互。","lum":5,"name":"倒置变量轴 Tokenization","pros":"天然捕获每列自身的斜率、断崖与周期。","refs":["itransformer"],"works":"iTransformer"},{"cons":"深层在单窗监督下过拟合与欠优化并存；Softmax 归一掉活跃幅度。","dim":"d4","id":"d4.block","idea":"6 层 8 头 RMSNorm + SwiGLU + 相对期距偏置。","innovation":"升级为混合、门控或隐式集成架构。","lum":5,"name":"块因果/分解式标准 Transformer（当前主线）","pros":"通用表达强、易扩展预训练。","refs":["moirai","timemoe","sundial"],"works":"NEXT（block / factored）、Moirai"},{"cons":"激活显存随 K 线性增长，可只施加在顶层与读出头。","dim":"d4","id":"d4.tabm","idea":"同一模型内对线性层/头施加 K 组秩一乘性适配器，一次前向出 K 个子预测、独立算损失、推理取均值。","innovation":"把 TabM 嫁接到时序 Transformer 顶层与交互层。","lum":5,"name":"参数高效隐式集成（Panel-TabM）","pros":"强抗过拟合与方差缩减，且满足纯单网契约（04§2）。","refs":["tabm"],"works":"TabM、BatchEnsemble"},{"cons":"须控制归一化尺度防止深层梯度爆炸。","dim":"d4","id":"d4.hstu","idea":"用 SiLU(QKᵀ+B_Δt)·V/N 替代 Softmax，再乘输出门控。","innovation":"周期面板上对照 SiLU 门控 vs Softmax，区分高活平稳与低活衰减。","lum":5,"name":"无 Softmax 逐点门控注意力（HSTU）","pros":"保留行为频次与激活强度的绝对幅值。","refs":["hstu","ultrahstu"],"works":"Meta HSTU"},{"cons":"12 周短序列上的吞吐优势不如长序列显著。","dim":"d4","id":"d4.hybrid","idea":"交替堆叠门控增量状态层与全局全注意力层（如 3:1 或 2:1）。","innovation":"构建 DeltaNet-Transformer 混合用户状态骨干。","lum":4,"name":"混合线性注意力 + 全注意力（DeltaNet / SSM）","pros":"线性层天然维护递归衰减状态，全注意力负责精准跨期跳查。","refs":["nuformer2","tirex"],"works":"NuFormer 2.0、Gated DeltaNet、TiRex"},{"cons":"参数随组数线性增加，需配适度正则。","dim":"d4","id":"d4.tsffn","idea":"不同语义组 Token 使用各自的 FFN 或低秩专家，在统一 Transformer 内同步做特征交叉与时序交互。","innovation":"共享主干 FFN + 每组独立低秩增量。","lum":5,"name":"语义组专属 FFN 与统一交互","pros":"避免异质组互相挤压；矩阵利用率高。","refs":["rankmixer","onetrans","fat","llatte","densing"],"works":"RankMixer、OneTrans、FAT"},{"cons":"缺少显式多尺度衰减先验与连续时间变化率建模。","dim":"d5","id":"d5.relpos","idea":"为物理期距学习注意力偏置。","innovation":"多头差异化指数衰减偏置（ALiBi 式遗忘率）。","lum":5,"name":"相对期距偏置 + 因果自注意力（当前主线）","pros":"简单，严格保持物理时间，缺席不压缩。","refs":["tencent_decay"],"works":"NEXT、Transformer-XL、腾讯时间衰减"},{"cons":"早期手工双速/差分未稳定胜出，硬编码切分不如可学习多尺度核。","dim":"d5","id":"d5.trend","idea":"分离长期基线（8–12 周）与近期突变（1–4 周），做结构化差分。","innovation":"多头可学习衰减率门控，自动学 1/4/12 周半衰期。","lum":5,"name":"多尺度趋势—残差分解与对比","pros":"匹配活跃衰退的物理机制（基线 vs 近期跌落）。","refs":["timemixer"],"works":"TimeMixer、Differential Transformer"},{"cons":"需要明确的在场/回访覆盖证明。","dim":"d5","id":"d5.hazard","idea":"把中断、沉默、回访建模为逐期条件风险率与右删失似然。","innovation":"作为通用自监督/辅助动力学头。","lum":4,"name":"离散生存风险与等待时间动力学","pros":"语义最贴近流失/衰减本质。","refs":["deephit"],"works":"DeepHit、SurvFormer"},{"cons":"绝对日期对抗训练曾暴跌，必须用条件化而非对抗抹除。","dim":"d5","id":"d5.calendar","idea":"用合法周期相位调制基线；注入有效在场周数/缺失密度做 FiLM 调制。","innovation":"有效历史长度 FiLM + 可逆周期相位调制。","lum":5,"name":"日历节律与有效历史长度条件化","pros":"缓解日历波动；防止长历史高活样本主导而伤害短历史用户。","refs":["lain","gtslum"],"works":"LAIN、GTS-LUM"},{"cons":"早期两轮预训练出现负迁移。扩量或改变微调时，须重新检查与匹配随机对照的差值。","dim":"d6","id":"d6.dist","idea":"用 HL-Gauss 预测未来 1–2 期全部列的分位分布，加 15% 随机单元重建。","innovation":"分离字段粒度、事件监督、预测尺度和冻结策略的影响。","lum":5,"name":"历史字段分布预测与遮蔽重建","pros":"监督信号密集、通用无任务先验。","refs":["hlgauss","loss_plasticity"],"works":"NEXT（V1+0.5V2+0.5C）、TabBERT"},{"cons":"须验证 SIGReg 权重与预测跨度对下游可分性的敏感度。","dim":"d6","id":"d6.jepa","idea":"弃用观测空间逐列解码，用轻量预测器在潜空间预测未来目标状态与跨组遮蔽潜态，SIGReg 防坍塌。","innovation":"Panel-LeJEPA：跨时间多尺度 + 跨语义组双轴潜空间预测。","lum":5,"name":"潜空间世界模型（JEPA + SIGReg）","pros":"过滤观测噪声；无需笨重解码头与 EMA；非平稳下较稳；解耦避免 [MASK] 偏移。","refs":["lejepa","lewm","tjepa","scjepa","timemae","tdmpc2"],"works":"LeJEPA、LeWorldModel、T-JEPA、SC-JEPA"},{"cons":"通用聚合算子不能依赖 Yambda 特有列号。","dim":"d6","id":"d6.task","idea":"连续块掩码 + 未来多期窗口聚合/变化算子空间，预测变化率、偏离、在场率与组摘要的联合分布。","innovation":"通用多尺度窗口变化预训练（General TAPES-CPM）。","lum":5,"name":"任务对齐的未来窗口联合预测","pros":"消除预训练与 4 周下游任务的时间尺度与语义鸿沟；未来窗口目标更抗过时。","refs":["tapes","toto","pinnerformer","timedart","netflix"],"works":"TAPES、Toto 2.0、PinnerFormer"},{"cons":"需大批量负样本，易学成区分人而非状态变化。","dim":"d6","id":"d6.contrast","idea":"子序列对比保留长期画像，因果动力学预测捕捉短期衰减。","innovation":"改为“同一用户不同时段的状态转移对比”。","lum":5,"name":"混合对比 + 预测（身份 + 动力学）","pros":"弥补纯对比丢动态、纯预测缺身份。","refs":["eafd"],"works":"CoLES、MLEM、SimMTM"},{"cons":"须在独立执行协议下登记全量历史特征投影，不越锚点、不碰测试标签。","dim":"d6","id":"d6.unlabeled","idea":"纳入全量活跃/低活用户与历史多滚动窗，甚至混合合成非平稳轨迹。","innovation":"对照“同人群单窗预训练”与“全量多窗无标签预训练”。","lum":5,"name":"跨窗/全量无标签与合成先验预训练","pros":"释放数据规模红利，从根源上给预训练以额外信息。","refs":["nuformer2","tabpfn"],"works":"NuFormer 2.0、TempoPFN、TabPFN v2"},{"cons":"既限制特征适应（欠拟合），又没解决预训练造成的表征僵化。","dim":"d7","id":"d7.lowlr","idea":"首轮冻结骨干训练头，其后统一极低学习率全量微调。","innovation":"替换为现代迁移优化策略。","lum":5,"name":"单一低学习率全量微调（当前主线）","pros":"实现简单。","refs":[],"works":"NEXT（lr=1e-4，冻结 1 轮）"},{"cons":"预热轮数过长会占用固定微调步数。","dim":"d7","id":"d7.lpft","idea":"先充分预热任务头，再解冻并用顶层高、底层低的学习率加 Warmup + Cosine。","innovation":"结合现有 layerwise 与合理峰值学习率验证。","lum":5,"name":"校准 LP-FT + 分层学习率衰减","pros":"避免随机头在解冻瞬间破坏预训练特征。","refs":["lpft"],"works":"Kumar et al.、model/next_steps.py"},{"cons":"若预训练表征本身有效，过大扰动会损失先验。","dim":"d7","id":"d7.plasticity","idea":"θ₀ = λθ_pre + (1−λ)θ_init，或指向预训练权重的 L2 锚定。","innovation":"作为 G0 的低成本诊断与修复手段。","lum":5,"name":"可塑性恢复微调","pros":"直接针对预训练可塑性丧失与范数膨胀。","refs":["loss_plasticity","plasticity_causes","local_redundancy"],"works":"Ash \u0026 Adams、Dohare et al.、Local Redundancy"},{"cons":"若骨干与下游对齐差，纯冻结上限受限。","dim":"d7","id":"d7.frozen","idea":"冻结或极低学习率/LoRA 微调主干，下游接高表达力适配头。","innovation":"预训练动力学表征 + 原始近期统计直连的 Wide \u0026 Deep-TabM 头。","lum":5,"name":"冻结/半冻结主干 + 强适配头","pros":"避免破坏预训练表征；单份骨干服务多任务。","refs":["ttm","tabm"],"works":"NuFormer 2.0、TTM、Chronos-2 Adapter"},{"cons":"无对齐的稠密重建辅助可能拖累主任务。","dim":"d7","id":"d7.joint","idea":"微调时保留与下游对齐的轻量自监督正则，或用任务 Token 条件化共享骨干。","innovation":"把重建辅助换成轻量 JEPA/SIGReg 或多尺度变化正则。","lum":5,"name":"联合正则与任务提示","pros":"已观测到解冻辅助的正向线索。","refs":["nuformer2","pinrec","onerec"],"works":"NuFormer 2.0、PinRec"},{"cons":"收益量级小，容易与噪声混淆。","dim":"d7","extra":true,"id":"d7.stable","idea":"权重指数平均、批量与调度、读取顺序等训练配方。","innovation":"报告按盘点列出的现有资产，不属于第二节路线。","lum":5,"name":"训练稳定化与优化器","pros":"成本低、与模型结构正交。","refs":[],"works":"现有训练资产（EMA、批量、读取顺序）"},{"cons":"扩到全量无标签预训练→子人群微调时，分位边界偏移会重现。","dim":"d8","id":"d8.stats","idea":"微调时按当前任务训练人群重新拟合归一化统计量，或按位置收缩。","innovation":"预训练用全量分位点，微调端在编码器入口插可学习仿射校准。","lum":5,"name":"任务人群统计重拟合与收缩","pros":"直接挽回大部分人群偏移损失（内网经验）。","refs":[],"works":"06§4#1、model/norm.py"},{"cons":"须在时间外多锚点验证外推稳定性。","dim":"d8","id":"d8.multiwindow","idea":"混合历史滚动锚点训练，并输入样本锚点距训练截止期的相对时间，推理置 0。","innovation":"多窗预训练/微调 + Sample-Age 归零外推。","lum":5,"name":"密集多窗训练与时间年龄条件化","pros":"兼得样本量红利与对最新分布的外推，避开对抗去日期。","refs":[],"works":"多窗实验、Google Sample Age"},{"cons":"周与月数据的噪声比和节律差异很大。","dim":"d8","id":"d8.granularity","idea":"显式接收周期长度与分辨率嵌入；关注重训快照的嵌入漂移。","innovation":"通用架构不写死 12 周或 4 周。","lum":5,"name":"跨周期粒度通用化与快照稳定","pros":"满足回网须同时覆盖周/月局点的要求（05§4）。","refs":["moirai","ttm","sum"],"works":"Moirai、TTM、Meta SUM、05§2"},{"cons":"禁止动态稀疏索引与昇腾不确定算子。","dim":"d8","id":"d8.portable","idea":"核心算子做成无平台依赖的纯张量模块（黄金向量 1e-5 对账），先估上限再扩卡。","innovation":"新假设立项即核对静态形状、确定性与代理天花板。","lum":5,"name":"可移植纯张量内核与天花板预估","pros":"回网 LUM 与昇腾零阻力；避免在饱和任务上耗卡时。","refs":[],"works":"transfer.md、带上限幂律拟合"}],"schema":1,"surveyed":"2026-12-23"}
// </algorithm-catalog>
// <algorithm-core>
// 07§5、02§8。算法地图的状态推导，页面与测试共用这一份。
// 只读已核验批次里公开的逐种子读数，看配对方向；不计算 AUC/AP，不作正式判定或晋级。
const algorithmCore = (() => {
 'use strict'
 const seeds = [17, 29, 43]
 const statusOrder = ['stable', 'early', 'negative', 'mixed', 'active', 'coded', 'untried']
 const statusLabels = {
  stable: '稳定有效', early: '初步有效', active: '研究中', negative: '有负向证据',
  mixed: '证据不足', coded: '已实现待实验', untried: '未探索'
 }
 // 有实验或在研记录即算“已探索”。仅有代码不算。
 const exploredStatuses = new Set(['stable', 'early', 'active', 'negative', 'mixed'])

 const armTable = rows => {
  const table = new Map()
  for (const r of rows ?? []) {
   if (r.state !== 'settled' || !Number.isFinite(r.val_auc) || !Number.isFinite(r.val_ap) || !seeds.includes(r.seed)) continue
   if (!table.has(r.arm)) table.set(r.arm, new Map())
   table.get(r.arm).set(r.seed, [r.val_auc, r.val_ap])
  }
  return table
 }
 // 停发、未核验、排除计分的批次一律不进证据。
 const usable = batches => batches.filter(b => b.verified && !b.stop && !b.excluded)
  .map(b => ({ ...b, table: armTable(b.rows) }))

 const reading = (table, arm) => {
  const got = table.get(arm)
  return got && seeds.every(s => got.has(s)) ? seeds.map(s => got.get(s)) : null
 }
 const verdictOf = per => {
  if (per.every(p => p.d[0] > 0 && p.d[1] > 0)) return 'pos'
  if (per.every(p => p.d[0] < 0 && p.d[1] < 0)) return 'neg'
  return 'mix'
 }
 const paired = (left, right) => {
  const per = seeds.map((seed, i) => ({
   seed, a: left[i], b: right[i], d: [left[i][0] - right[i][0], left[i][1] - right[i][1]]
  }))
  return { verdict: verdictOf(per), per, signature: JSON.stringify([left, right]) }
 }

 const arrowSign = a => a === '↑' ? 1 : a === '↓' ? -1 : 0
 // 早期探索只公开方向箭头。缺对记为不完整，不参与定色。
 function earlyObservation(study, id, invert) {
  if (!study) return null
  const edge = study.groups.flatMap(g => g.edges).find(e => e.id === id)
  if (!edge) return null
  const ends = [edge.a, edge.b].map(arm => Math.max(...(study.models[arm]?.ends ?? [0])))
  const complete = edge.pairs.length === seeds.length && edge.pairs.every(p => !p.missing)
  const per = edge.pairs.map(p => ({
   seed: p.seed, missing: !!p.missing,
   s: p.missing ? null : [arrowSign(p.auc) * (invert ? -1 : 1), arrowSign(p.ap) * (invert ? -1 : 1)]
  }))
  const verdict = !complete ? 'incomplete'
   : per.every(p => p.s[0] > 0 && p.s[1] > 0) ? 'pos'
   : per.every(p => p.s[0] < 0 && p.s[1] < 0) ? 'neg' : 'mix'
  return {
   source: 'early', batch: 'early:' + edge.source, anchor: 'yambda_5b:' + Math.max(...ends), verdict, per,
   edge: id, cand: invert ? edge.a : edge.b, ref: invert ? edge.b : edge.a, title: edge.label,
   q: study.groups.find(g => g.edges.includes(edge))?.id, signature: 'edge:' + id
  }
 }

 function formalObservations(formal, factor) {
  if (!formal?.verified || !Array.isArray(formal.comparisons)) return []
  return formal.comparisons.filter(c => c.factor === factor).map(c => ({
   source: 'formal', batch: 'formal', anchor: 'yambda_5b:' + c.week, week: c.week,
   verdict: c.verdict === '通过' ? 'pos' : c.verdict === '证据不足' ? 'incomplete' : c.direction === '更低' ? 'neg' : 'mix',
   ruling: c.verdict, direction: c.direction, cand: c.candidate, ref: c.reference, auc: c.mean_d_auc, ap: c.mean_d_ap,
   signature: 'formal:' + factor + ':' + c.week
  }))
 }

 function observe(item, batches, study, formal) {
  if (item.type === 'contrast') {
   const out = []
   for (const b of batches) {
    const left = reading(b.table, item.candidate), right = reading(b.table, item.reference)
    if (!left || !right) continue
    out.push({ source: 'pwm', batch: b.key, anchor: b.anchor, cand: item.candidate, ref: item.reference, ...paired(left, right) })
   }
   return out
  }
  if (item.type === 'cross') {
   const first = batches.find(b => b.key === item.batch), second = batches.find(b => b.key === item.against)
   if (!first || !second) return []
   return item.arms.flatMap(arm => {
    const left = reading(first.table, arm), right = reading(second.table, arm)
    return left && right ? [{
     source: 'cross', batch: item.batch, against: item.against, anchor: first.anchor, cand: arm, ref: arm,
     ...paired(left, right)
    }] : []
   })
  }
  if (item.type === 'edges') return item.edges.map(id => earlyObservation(study, id, item.invert)).filter(Boolean)
  if (item.type === 'verdict') return formalObservations(formal, item.factor)
  return []
 }

 // 颜色只由主证据决定。单次正向最多记“初步有效”；稳定须至少两批、两个评测时点同向。
 function decide(node, observations) {
  const done = observations.filter(o => o.verdict !== 'incomplete')
  const p = done.filter(o => o.verdict === 'pos'), q = done.filter(o => o.verdict === 'neg')
  const m = done.length - p.length - q.length
  const items = node.evidence ?? []
  const pending = items.some(e => e.type === 'record' || e.type === 'plan')
  const counts = { pos: p.length, neg: q.length, mix: m, incomplete: observations.length - done.length }
  const anchors = [...new Set(done.map(o => o.anchor))]
  const flags = []
  let status
  if (done.length) {
   if (p.length === done.length) {
    const stable = new Set(p.map(o => o.batch)).size >= 2 && new Set(p.map(o => o.anchor)).size >= 2
    status = stable ? 'stable' : 'early'
   } else if (!q.length && p.length >= 2 * m) status = 'early'
   else if (!p.length && q.length && q.length >= 2 * m) status = 'negative'
   else status = 'mixed'
   if ((status === 'early' || status === 'stable') && m + q.length) flags.push('含混合对照')
   if (anchors.length === 1) flags.push('单一评测时点')
   if (pending) flags.push('另有在研')
  } else if (pending) status = 'active'
  else if (items.some(e => e.type === 'doc') || observations.length || items.some(e => e.role === 'context')) {
   status = 'mixed'
   flags.push(items.some(e => e.type === 'doc') ? '仅历史文档记录' : '仅不完整或多因素对照')
  } else status = node.code?.length ? 'coded' : 'untried'
  return { status, counts, anchors, flags }
 }

 function evaluate(node, batches, study, formal) {
  const primary = [], context = [], seen = new Map()
  for (const item of node.evidence ?? []) {
   const found = observe(item, batches, study, formal)
   for (const o of found) {
    o.label = item.label
    // 完全相同的读数是同一次训练被后续批次复用，只算一次，列出时注明。
    const prior = seen.get(o.signature)
    if (prior) { o.duplicateOf = prior; continue }
    seen.set(o.signature, o.batch)
   }
   ;(item.role === 'context' ? context : primary).push(...found)
  }
  return { ...decide(node, primary.filter(o => !o.duplicateOf)), primary, context }
 }

 // 尚未挂到任何节点的实验臂，提醒维护者补登记。基线与工作对照除外。
 function unclassified(catalog, batches) {
  const used = new Set(['joint_E', 'joint_J', 'pwm_mean'])
  for (const node of catalog.nodes) for (const item of node.evidence ?? []) {
   if (item.type === 'contrast') { used.add(item.candidate); used.add(item.reference) }
  }
  const rest = new Map()
  for (const b of batches) for (const arm of b.table.keys()) {
   if (used.has(arm) || !reading(b.table, arm)) continue
   if (!rest.has(arm)) rest.set(arm, [])
   rest.get(arm).push(b.key)
  }
  return [...rest].map(([arm, keys]) => ({ arm, batches: keys }))
 }

 const tally = list => Object.fromEntries(statusOrder.map(s => [s, list.filter(x => x.status === s).length]))

 function derive(catalog, data) {
  const batches = usable(data.batches)
  const byId = {}
  for (const node of catalog.nodes) {
   const entry = byId[node.id] = evaluate(node, batches, data.study, data.formal), told = data.registered?.[node.id]
   // 本页快照没有配对读数的节点，状态取统一登记里对应问题的结论。
   if (told && !(entry.counts.pos + entry.counts.neg + entry.counts.mix)) Object.assign(entry, { status: told, flags: [...entry.flags, '状态取自研究登记'] })
  }
  // 假设只按自身证据定色，组成部件的状态另列，避免局部阳性把整条假设点亮。
  for (const h of catalog.hypotheses) byId[h.id] = evaluate(h, batches, data.study, data.formal)
  const leaves = catalog.nodes.map(n => ({ node: n, ...byId[n.id] }))
  const summarize = subset => ({
   total: subset.length, explored: subset.filter(x => exploredStatuses.has(x.status)).length, counts: tally(subset)
  })
  const groups = {}
  for (const d of catalog.dimensions) groups[d.id] = summarize(leaves.filter(x => x.node.id.startsWith(d.id + '.')))
  for (const r of catalog.routes) groups[r.id] = summarize(leaves.filter(x => x.node.route === r.id))
  return {
   byId, groups, totals: summarize(leaves), unclassified: unclassified(catalog, batches),
   batches: batches.map(b => ({ key: b.key, anchor: b.anchor }))
  }
 }

 // 高价值空白：尚无实验，且列为 P0/P1 假设部件或标注了高价值。
 function gapScore(catalog, result, id) {
  const status = result.byId[id]?.status
  if (status !== 'untried' && status !== 'coded') return 0
  const node = catalog.nodes.find(n => n.id === id) ?? catalog.hypotheses.find(h => h.id === id)
  if (!node) return 0
  const linked = catalog.hypotheses.filter(h => h.id === id || h.links.includes(id))
  const priority = Math.max(0, ...linked.map(h => ({ P0: 4, P1: 3, P2: 1, P3: 1 }[h.priority] ?? 0)))
  const marked = node.gap ?? 0
  return priority >= 3 || marked >= 2 ? priority * 2 + marked + ((node.goals ?? []).includes('G0') ? 1 : 0) : 0
 }

 return { seeds, statusOrder, statusLabels, exploredStatuses, derive, gapScore }
})()
// </algorithm-core>
// 07§5、02§8。「算法地图」页面：全景统计、筛选、科技树与节点详情。
// 颜色与计数全部来自上面 algorithmCore 对本页已核验快照的推导，这一段只负责呈现，
// 不算 AUC/AP，不作正式判定。页面策略不允许内联样式，尺寸一律在挂载后经 CSSOM 设置。
const algorithmState = {
 expanded: new Set(), q: '', dim: '', status: '', priority: '', goal: '', view: '',
 selected: '', key: undefined, zoom: 1, fitted: false, scroll: [0, 0], wide: false, jump: false
}
let algorithmResult, amContext
const algorithmIndex = Object.fromEntries([
 ...algorithmCatalog.dimensions.map(x => [x.id, { kind: 'dim', item: x }]),
 ...algorithmCatalog.routes.map(x => [x.id, { kind: 'route', item: x }]),
 ...algorithmCatalog.nodes.map(x => [x.id, { kind: 'node', item: x }]),
 ...algorithmCatalog.hypotheses.map(x => [x.id, { kind: 'hypothesis', item: x }])
])
const amGlyph = { stable: '✔', early: '↗', active: '◔', negative: '✕', mixed: '≈', coded: '○', untried: '·' }
const amFilterStatus = { validated: ['stable', 'early'], ...Object.fromEntries(algorithmCore.statusOrder.map(s => [s, [s]])) }
const amViews = [
 ['', '全局地图'], ['validated', '已验证有效'], ['negative', '负向发现'], ['gaps', '高价值空白'],
 ['g0', '当前目标相关候选'], ['current', '在研方向'], ['walked', '走过的路']
]

function amBatches() {
 const out = []
 const add = (key, anchor, info, excluded) => {
  if (info) out.push({ key, anchor, verified: !!info.verified, stop: !!info.stop, excluded: !!excluded, rows: info.rows ?? [] })
 }
 const anchor = 'yambda_5b:' + algorithmCatalog.anchor
 add('pilot', anchor, pilotInfo)
 add('bridge', anchor, bridgeInfo)
 add('grouping', anchor, groupingInfo)
 followups.forEach(r => add(r.key, anchor, r.info))
 monitorData?.batches.forEach((b, i) => {
  const spec = systemCatalog.studies[i]
  const [dataset, , weeks] = systemMonitor.studyWindow(systemCatalog, spec)
  add(spec.key, dataset + ':' + Math.max(...weeks), b.progress, spec.exclusion)
 })
 return out
}
function amDerive() {
 amWalked = rgWalked()
 algorithmResult = algorithmCore.derive(algorithmCatalog, { batches: amBatches(), study, formal: statusInfo, registered: rgNodes() })
 amContext = null
}

let amWalked = {}
const amEntry = id => algorithmResult.byId[id]
const amLabel = s => algorithmCore.statusLabels[s]
const amStatusBadge = s => `<span class="am-status st-${s}"><i aria-hidden="true">${amGlyph[s]}</i>${safe(amLabel(s))}</span>`
const amGap = id => algorithmCore.gapScore(algorithmCatalog, algorithmResult, id)
const amPriority = id => algorithmCatalog.hypotheses.filter(h => h.links.includes(id)).map(h => h.priority).sort()[0] ?? ''
const amCurrent = id => amEntry(id).status === 'active' || amEntry(id).flags.includes('另有在研')
const amRoute = id => algorithmIndex[id].item
const amNodes = route => algorithmCatalog.nodes.filter(n => n.route === route)
const amRoutes = dim => algorithmCatalog.routes.filter(r => r.dim === dim)
const amDimOf = id => id.split('.')[0]
const amOpen = (id, text, cls = '') => `<button type="button" class="${cls}" data-am-open="${safe(id)}">${safe(text)}</button>`
const amAnchor = key => key.replace('yambda_5b:', 'Yambda 第 ').replace('vk_lsvd:', 'VK 第 ') + ' 周'
const amFile = (path, text) => ext(repo + '/blob/main/' + path.split('/').map(encodeURIComponent).join('/'), text ?? path)

const amFiltering = () => !!(algorithmState.q || algorithmState.status || algorithmState.priority || algorithmState.goal || algorithmState.view)
function amMatch(node) {
 const s = algorithmState, entry = amEntry(node.id)
 if (s.dim && amDimOf(node.id) !== s.dim) return false
 if (s.status && !amFilterStatus[s.status].includes(entry.status)) return false
 const priority = amPriority(node.id)
 if (s.priority && (s.priority === 'none' ? priority : priority !== s.priority)) return false
 if (s.goal && !node.goals.includes(s.goal)) return false
 if (s.view === 'validated' && !['stable', 'early'].includes(entry.status)) return false
 if (s.view === 'negative' && entry.status !== 'negative') return false
 if (s.view === 'gaps' && !amGap(node.id)) return false
 if (s.view === 'g0' && !(node.goals.includes(s.goalKey) && !['stable', 'early', 'negative'].includes(entry.status))) return false
 if (s.view.startsWith('doubt:') && !(entry.status === 'mixed' && amDoubts(node, amDoubtContext()).includes(s.view.slice(6)))) return false
 if (s.view === 'current' && !amCurrent(node.id)) return false
 if (s.view === 'walked' && !amWalked[node.id]) return false
 if (s.q) {
  const route = amRoute(node.route), dim = algorithmIndex[amDimOf(node.id)].item
  const refs = [...(node.refs ?? []), ...route.refs].map(k => algorithmCatalog.refs[k].join(' '))
  const hay = [node.id, node.name, node.summary, route.name, route.works, dim.name, ...(node.next ?? []), ...refs].join(' ').toLowerCase()
  if (!s.q.toLowerCase().split(/\s+/).filter(Boolean).every(w => hay.includes(w))) return false
 }
 return true
}
const amTree = () => {
 const filtering = amFiltering()
 const dims = algorithmCatalog.dimensions.filter(d => !algorithmState.dim || d.id === algorithmState.dim).map(d => ({
  d, routes: amRoutes(d.id).map(r => ({ r, nodes: amNodes(r.id).filter(amMatch) })).filter(x => !filtering || x.nodes.length)
 })).filter(x => !filtering || x.routes.length)
 if (!dims.length) return `<p class="am-empty">没有符合当前条件的节点。<button type="button" data-am-view="">清除筛选</button></p>`
 const totals = algorithmResult.totals
 return `<ul class="am-tree"><li class="am-node">
  <div class="am-box am-root"><b>用户行为时序 Transformer</b><span>${totals.explored} / ${totals.total} 已探索</span></div>
  <ul>${dims.map(amDimBranch).join('')}</ul></li></ul>`
}
const amDots = nodes => `<span class="am-dots">${nodes.map(n =>
 `<button type="button" class="st-${amEntry(n.id).status}${algorithmState.selected === n.id ? ' is-selected' : ''}" data-am-open="${n.id}" data-am-tip="${n.id}" aria-label="${safe(n.name + '：' + amLabel(amEntry(n.id).status))}"></button>`).join('')}</span>`
function amBranchBox(kind, id, title, meta, extra, open) {
 const picked = algorithmState.selected === id ? ' is-selected' : ''
 return `<div class="am-box am-${kind}${picked}">
  <div class="am-body"><button type="button" class="am-head" data-am-toggle="${id}" aria-expanded="${open}">
   <span class="am-title">${title}</span><span class="am-meta">${meta}</span>
   <span class="am-chev" aria-hidden="true">${open ? '−' : '+'}</span></button>${extra}</div>
  <button type="button" class="am-info" data-am-open="${id}" aria-label="查看概览与原理">详情</button></div>`
}
const amMini = r => {
 const group = algorithmResult.groups[r.id]
 return `<div class="am-mini-route"><button type="button" data-am-jump="${r.id}"><span>${safe(r.name)}</span><em>${group.explored}/${group.total}</em></button>${amDots(amNodes(r.id))}</div>`
}
function amDimBranch({ d, routes }) {
 const open = amFiltering() || algorithmState.dim === d.id || algorithmState.expanded.has(d.id)
 const group = algorithmResult.groups[d.id]
 const box = amBranchBox('dim', d.id, `<b>${d.id.slice(1).padStart(2, '0')}</b> ${safe(d.name)}`,
  `${group.explored} / ${group.total} 已探索`, amBar(group.counts), open)
 return `<li class="am-node">${box}${open ? `<ul>${routes.map(amRouteBranch).join('')}</ul>`
  : `<div class="am-mini">${amRoutes(d.id).map(amMini).join('')}</div>`}</li>`
}
function amRouteBranch({ r, nodes }) {
 const open = amFiltering() || algorithmState.expanded.has(r.id)
 const group = algorithmResult.groups[r.id]
 const box = amBranchBox('route', r.id, safe(r.name), `${group.explored} / ${group.total}`, open ? '' : amDots(amNodes(r.id)), open)
 return `<li class="am-node">${box}${open ? `<ul>${nodes.map(amLeaf).join('')}</ul>` : ''}</li>`
}
function amLeaf(n) {
 const entry = amEntry(n.id), priority = amPriority(n.id), gap = amGap(n.id)
 const tags = [priority && `<em class="am-tag p">${priority}</em>`, amCurrent(n.id) && '<em class="am-tag now">在研</em>',
  amWalked[n.id] === 'path' && '<em class="am-tag walk">在路上</em>', amWalked[n.id] === 'side' && '<em class="am-tag">支路</em>',
  gap && '<em class="am-tag gap">空白</em>', n.goals.includes('G0') && '<em class="am-tag">G0</em>'].filter(Boolean).join('')
 return `<li class="am-node"><button type="button" class="am-box am-leaf st-${entry.status}${algorithmState.selected === n.id ? ' is-selected' : ''}${gap ? ' is-gap' : ''}${amWalked[n.id] === 'path' ? ' is-walked' : ''}"
  data-am-open="${n.id}" data-am-tip="${n.id}"><span class="am-glyph" aria-hidden="true">${amGlyph[entry.status]}</span>
  <span class="am-title">${safe(n.name)}</span><span class="am-tags">${tags}</span><span class="am-sr">状态：${amLabel(entry.status)}</span></button></li>`
}

const amBar = counts => `<span class="am-bar" aria-hidden="true">${algorithmCore.statusOrder.filter(s => counts[s])
 .map(s => `<i class="am-seg st-${s}" data-n="${counts[s]}"></i>`).join('')}</span>`
function amOverview() {
 const { totals } = algorithmResult
 const gaps = algorithmCatalog.nodes.filter(n => amGap(n.id)).length
 const stat = (view, value, label, cls = '') =>
  `<button type="button" class="am-stat ${cls}" data-am-view="${view}"><strong>${value}</strong><span>${label}</span></button>`
 const legend = algorithmCore.statusOrder.map(s => `<button type="button" class="am-key" data-am-status="${s}"
  aria-pressed="${algorithmState.status === s}">${amStatusBadge(s)}<b>${totals.counts[s]}</b></button>`).join('')
 return `<section class="am-overview" aria-label="研究全景">
  <div class="am-stats">
   ${stat('', totals.total, '算法节点')}
   ${stat('', Math.round(100 * totals.explored / totals.total) + '%', `探索覆盖 ${totals.explored}/${totals.total}`)}
   ${stat('validated', totals.counts.stable, '稳定有效', 'good')}
   ${stat('validated', totals.counts.early, '初步有效', 'early')}
   ${stat('negative', totals.counts.negative, '有负向证据', 'bad')}
   ${stat('gaps', gaps, '高价值空白', 'gap')}
  </div>
  <div class="am-legend" role="group" aria-label="状态图例与筛选">${legend}</div>
  <p class="am-jumps">${a('research', '登记的研究问题 →')}${a('routes', '研究路线 →')}</p>
 </section>`
}
function amToolbar() {
 const s = algorithmState
 const select = (id, label, items, value) => `<label class="am-select"><span>${label}</span><select id="${id}">${items.map(([k, v]) =>
  `<option value="${safe(k)}"${k === value ? ' selected' : ''}>${safe(v)}</option>`).join('')}</select></label>`
 const act = (name, text, label = text) => `<button type="button" data-am-act="${name}" aria-label="${label}">${text}</button>`
 return `<div class="am-toolbar">
  <div class="am-filters">
   <label class="am-search"><span class="am-sr">搜索算法、论文或机制</span>
    <input id="am-search" type="search" placeholder="搜索算法、机制、论文…" value="${safe(s.q)}" autocomplete="off"></label>
   ${select('am-dim', '方向', [['', '全部方向'], ...algorithmCatalog.dimensions.map(d => [d.id, d.name])], s.dim)}
   ${select('am-status', '状态', [['', '全部状态'], ['validated', '有效（稳定+初步）'],
     ...algorithmCore.statusOrder.map(k => [k, amLabel(k)])], s.status)}
   ${select('am-priority', '优先级', [['', '全部优先级'], ['P0', 'P0'], ['P1', 'P1'], ['P2', 'P2'], ['P3', 'P3'], ['none', '未列入假设']], s.priority)}
   ${select('am-goal', '目标', [['', '全部目标'], ...algorithmCatalog.goals.map(g => [g[0], g[0] + ' · ' + g[1]])], s.goal)}
  </div>
  <div class="am-bottom"><div class="am-views" role="group" aria-label="快捷视图">${amViews.map(([k, v]) =>
   `<button type="button" data-am-view="${k}" aria-pressed="${s.view === k && (k !== '' || !amFiltering() && !s.dim)}">${k === 'g0' ? safe(s.goalKey) + ' 相关候选' : v}</button>`).join('')}</div>
  <div class="am-controls" role="group" aria-label="树图控制">
   ${act('expand', '全部展开')}${act('collapse', '全部收起')}${act('locate', '定位在研', '定位当前研究方向')}
   <span class="am-zoom">${act('out', '−', '缩小')}<output id="am-zoom">100%</output>${act('in', '+', '放大')}${act('fit', '适配')}</span>
   ${act('reset', '复位')}${act('full', s.wide ? '退出全屏' : '全屏')}
  </div></div>
 </div>`
}

// ——— 详情侧栏 ———
const amSection = (title, body) => body ? `<section><h3>${title}</h3>${body}</section>` : ''
const amList = items => items?.length ? `<ul>${items.map(x => `<li>${safe(x)}</li>`).join('')}</ul>` : ''
const amFacts = rows => `<dl>${rows.filter(r => r[1]).map(([k, v]) => `<dt>${k}</dt><dd>${safe(v)}</dd>`).join('')}</dl>`
const amRefs = keys => keys.length ? `<ul class="am-refs">${[...new Set(keys)].map(k => {
 const [title, venue, url] = algorithmCatalog.refs[k]
 return `<li>${ext(url, title)}<small>${safe(venue)}</small></li>`
}).join('')}</ul>` : ''
const amNodeChips = ids => `<div class="am-chips">${ids.map(id =>
 `<button type="button" class="am-chip st-${amEntry(id).status}" data-am-open="${id}" data-am-tip="${id}"><i aria-hidden="true">${amGlyph[amEntry(id).status]}</i>${safe(algorithmIndex[id].item.name)}</button>`).join('')}</div>`

function amBatchName(key) {
 const round = lookupRound(key)
 if (round) return round.number + ' · ' + round.title
 const meta = algorithmCatalog.batches[key]
 if (meta?.title) return meta.title
 const spec = systemCatalog.studies.find(s => s.key === key)
 return spec ? windowTitle(spec) : key
}
function amBatchLinks(key) {
 if (key === 'formal') return a('round', '跨期正式判定')
 const meta = algorithmCatalog.batches[key]
 const windowed = !lookupRound(key) && systemCatalog.studies.some(s => s.key === key)
 const links = windowed
  ? [a('pwm/window-study/' + key, '实验详情'), a('timeline/window-study/' + key, '实验时间线'), a('decisions/window-study/' + key, '决策回放')]
  : [a(meta?.route ?? 'pwm/' + key, '实验详情'), a('timeline/' + key, '实验时间线'), a('decisions/' + key, '决策回放')]
 if (meta?.doc) links.push(amFile(meta.doc, '轮次说明'))
 return links.join('')
}
const amVerdict = { pos: ['两项全部提高', 'up'], neg: ['两项全部降低', 'down'], mix: ['方向未一致', 'same'], incomplete: ['记录不完整', 'same'] }
function amObservation(o) {
 const [text, cls] = amVerdict[o.verdict]
 const tag = `<em class="am-verdict ${cls}">${o.source === 'formal' ? safe(o.ruling) : text}</em>`
 if (o.source === 'formal') {
  return `<article class="am-obs"><header><b>${amAnchor(o.anchor)}</b>${tag}</header>
   <p>${code(o.cand)} − ${code(o.ref)}　ΔAUC ${signed(o.auc)}　ΔAP ${signed(o.ap)}</p><div class="am-links">${amBatchLinks('formal')}</div></article>`
 }
 if (o.source === 'early') {
  const arrows = o.per.map(p => `<td>${p.missing ? '缺' : p.s.map(v => v > 0 ? '↑' : v < 0 ? '↓' : '→').join(' ')}</td>`).join('')
  return `<article class="am-obs"><header><b>${a('question/' + o.q + '/' + o.edge, o.title)}</b>${tag}</header>
   <p class="am-meta">${amAnchor(o.anchor)} · ${code(o.cand)} 对 ${code(o.ref)} · 只公开方向箭头（AUC AP）</p>
   <table><tr><th>种子</th>${o.per.map(p => `<th>${p.seed}</th>`).join('')}</tr><tr><th>方向</th>${arrows}</tr></table></article>`
 }
 const row = (i, label) => `<tr><th>${label}</th>${o.per.map(p => `<td class="${p.d[i] < 0 ? 'negative' : ''}">${signed(p.d[i])}</td>`).join('')}<td>${signed(o.per.reduce((t, p) => t + p.d[i], 0) / o.per.length)}</td></tr>`
 const pair = o.source === 'cross'
  ? `${code(o.cand)}：${safe(amBatchName(o.batch))} 减 ${safe(amBatchName(o.against))}`
  : `${code(o.cand)} − ${code(o.ref)}`
 return `<article class="am-obs"><header><b>${safe(amBatchName(o.batch))}</b>${tag}</header>
  <p class="am-meta">${amAnchor(o.anchor)} · ${pair}${o.duplicateOf ? ` · 读数与 ${safe(amBatchName(o.duplicateOf))} 相同，不重复计数` : ''}</p>
  <div class="am-scroll"><table><tr><th>种子</th>${o.per.map(p => `<th>${p.seed}</th>`).join('')}<th>均值</th></tr>${row(0, 'ΔAUC')}${row(1, 'ΔAP')}</table></div>
  <div class="am-links">${amBatchLinks(o.batch)}${o.against ? a('pwm/window-study/' + o.against, '对照批次') : ''}</div></article>`
}
function amEvidence(item, entry) {
 const found = [...entry.primary.map(o => [o, false]), ...entry.context.map(o => [o, true])]
 const items = item.evidence ?? []
 if (!items.length) return '<p class="am-none">尚无实验记录。颜色不代表判断其无效。</p>'
 return items.map(e => {
  const role = e.role === 'context' ? '<span class="am-context">对照参考，不参与定色</span>' : ''
  const head = e.label ? `<h4>${safe(e.label)}${role}</h4>` : ''
  if (['contrast', 'edges', 'cross', 'verdict'].includes(e.type)) {
   const mine = found.filter(([o, context]) => o.label === e.label && context === (e.role === 'context')).map(([o]) => o)
   return head + (mine.length ? mine.map(amObservation).join('') : '<p class="am-none">当前快照里没有已核验的读数。</p>')
  }
  if (e.type === 'record') {
   return `<article class="am-obs"><header><b>研究站批次 ${e.batches.map(safe).join('、')}</b><em class="am-verdict same">在研记录</em></header>
    <p>${safe(e.text)}</p><div class="am-links">${amFile(e.doc, '研究记录')}</div></article>`
  }
  if (e.type === 'plan') {
   return `<article class="am-obs"><header><b>预登记计划</b><em class="am-verdict same">待回传</em></header>
    <p>${safe(e.text)}</p><div class="am-links">${amFile(e.recipe, '查看配方')}</div></article>`
  }
  return `<article class="am-obs"><header><b>历史文档</b><em class="am-verdict ${e.lean === 'positive' ? 'up' : 'down'}">${e.lean === 'positive' ? '记录为正向' : '记录为负向'}</em></header>
   <p>${safe(e.text)}</p><p class="am-meta">旧口径开发记录，未经本页快照核验，只能记为不确定。</p><div class="am-links">${amFile(e.doc, '查看原文')}</div></article>`
 }).join('')
}
function amReason(entry) {
 const c = entry.counts, anchors = entry.anchors.map(amAnchor).join('、')
 const flags = entry.flags.map(f => `<em class="am-tag">${safe(f)}</em>`).join('')
 const text = entry.flags.includes('状态取自研究登记') ? '本页快照没有配对读数。状态取自登记的研究问题，读数见问题页。' : c.pos + c.neg + c.mix
  ? `已核验对照：正向 ${c.pos}、负向 ${c.neg}、混合 ${c.mix}${c.incomplete ? `、不完整 ${c.incomplete}` : ''}；评测时点：${safe(anchors)}。`
  : { active: '已登记或正在研究，还没有可读的回传结果。', coded: '仓库里已有实现，尚无实验记录。', untried: '尚无实现与实验记录。', mixed: '只有历史文档或多因素对照，无法单独归因。' }[entry.status] ?? ''
 return `<p>${text}</p>${flags ? `<p class="am-flags">${flags}</p>` : ''}`
}
const amPanelHead = (crumb, title, tags) => `<header class="am-panel-head">
 <button type="button" class="am-close" data-am-act="close" aria-label="关闭详情">×</button>
 <div class="am-crumb">${crumb}</div><h2 id="am-panel-title" tabindex="-1">${safe(title)}</h2><div class="am-chips">${tags}</div></header>`
const amGoals = goals => goals.map(g => {
 const row = algorithmCatalog.goals.find(x => x[0] === g)
 return `<em class="am-tag" title="${safe(row[1] + '：' + row[2])}">${safe(g)}</em>`
}).join('')

function amNodeDetail(n) {
 const entry = amEntry(n.id), route = amRoute(n.route), dim = algorithmIndex[amDimOf(n.id)].item
 const priority = amPriority(n.id), hypotheses = algorithmCatalog.hypotheses.filter(h => h.links.includes(n.id))
 const doubts = amDoubts(n, amDoubtContext())
 const next = [...(n.next ?? []).map(safe), ...hypotheses.map(h => amOpen(h.id, h.id + ' · ' + h.name, 'am-link'))]
 const files = [...(n.code ?? []), ...(n.docs ?? [])]
 const siblings = amNodes(route.id).filter(x => x.id !== n.id)
 const goals = n.goals.map(g => algorithmCatalog.goals.find(x => x[0] === g))
 const missing = text => `<p class="am-none">${text}</p>`
 return amPanelHead(`${amOpen(dim.id, dim.short, 'am-link')} › ${amOpen(route.id, route.name, 'am-link')}`, n.name,
  amStatusBadge(entry.status) + (priority ? `<em class="am-tag p">${priority}</em>` : '') + amGoals(n.goals) + (amGap(n.id) ? '<em class="am-tag gap">高价值空白</em>' : '')) +
  amSection('算法原理', `<p class="am-lead">${safe(n.summary)}</p><p>所属路线的核心思想：${safe(route.idea)}</p>`) +
  amSection('要解决的科研问题', goals.length ? `<ul>${goals.map(g => `<li>${safe(g[0])}：${safe(g[1])}</li>`).join('')}</ul>` : missing('尚未登记对应的目标。')) +
  amSection('对应研究假设', hypotheses.length ? `<ul>${hypotheses.map(h => `<li>${amOpen(h.id, h.id + ' · ' + h.name, 'am-link')}<br><small>${safe(h.short)}</small></li>`).join('')}</ul>` : missing('尚未登记假设。')) +
  amSection('与已有算法的区别', (route.innovation ? `<p>路线创新空间：${safe(route.innovation)}</p>` : missing('尚未登记区别说明。')) +
   (siblings.length ? `<p>同一路线的相关节点：</p>${amNodeChips(siblings.map(x => x.id))}` : '')) +
  rgNodeSection(n.id) + (amWalked[n.id] ? amSection('在实战路线里', `<p>${amWalked[n.id] === 'path' ? '在演进路径上' : '在支路上试过，没有走下去'}。${a('routes', '看整条路 →')}</p>`) : '') + amSection('实验与有效对照', amCounts(entry)) +
  amSection('最佳有效结果与基线', amBest(entry)) +
  amSection('跨窗口、跨任务稳定性', amStability(entry)) +
  amSection('当前结论与证据等级', `<p>${amStatusBadge(entry.status)}　证据等级：${safe(amEvidenceLevel(n, entry))}</p><p>状态依据：</p>${amReason(entry)}`) +
  amSection('失败原因与已有反例', amCounter(n, entry, doubts)) +
  amSection('后续建议', next.length ? `<ul>${next.map(x => `<li>${x}</li>`).join('')}</ul>` : missing('尚未登记后续建议。')) +
  amSection('关联实验及研究轮次', amNodeRounds(n) + amEvidence(n, entry)) +
  amSection('路线原理', amFacts([['优点', route.pros], ['缺点', route.cons], ['代表工作', route.works]])) +
  amSection('论文与开源项目', amRefs([...(n.refs ?? []), ...route.refs])) +
  amSection('代码与文档', files.length ? `<ul>${files.map(p => `<li>${amFile(p)}</li>`).join('')}</ul>` : '') +
  `<p class="am-id">编号 ${code(n.id)} · ${a('algorithm-map/' + n.id, '固定链接')}</p>`
}
function amRouteDetail(r) {
 const dim = algorithmIndex[r.dim].item, group = algorithmResult.groups[r.id]
 return amPanelHead(amOpen(dim.id, dim.name, 'am-link'), r.name,
  `<em class="am-tag">已探索 ${group.explored} / ${group.total}</em>${r.lum ? `<em class="am-tag" title="LUM 统一模型下的通用性评分（调研报告）">LUM ${'★'.repeat(r.lum)}${'☆'.repeat(5 - r.lum)}</em>` : ''}`) +
  amBar(group.counts) +
  amSection('路线原理', amFacts([['代表工作', r.works], ['核心思想', r.idea], ['优点', r.pros], ['缺点', r.cons], ['创新空间', r.innovation]])) +
  amSection('具体算法与机制', amNodeChips(amNodes(r.id).map(n => n.id))) +
  amSection('论文与开源项目', amRefs(r.refs)) +
  `<p class="am-id">编号 ${code(r.id)} · ${a('algorithm-map/' + r.id, '固定链接')}</p>`
}
function amDimDetail(d) {
 const group = algorithmResult.groups[d.id]
 return amPanelHead('研究维度', d.name, `<em class="am-tag">已探索 ${group.explored} / ${group.total}</em>`) +
  `<p class="am-lead">${safe(d.summary)}</p>` + amBar(group.counts) +
  `<p><button type="button" class="am-focus" data-am-dim="${d.id}">${algorithmState.dim === d.id ? '取消聚焦' : '只看这个维度'}</button></p>` +
  amSection('现状盘点', amFacts([['项目资产', d.assets], ['已验证做法', d.proven], ['应避免', d.avoid], ['研究空白', d.gaps]])) +
  amSection('技术路线', `<ul class="am-routes">${amRoutes(d.id).map(r => {
   const g = algorithmResult.groups[r.id]
   return `<li>${amOpen(r.id, r.name, 'am-link')}<small>${g.explored} / ${g.total}</small>${amBar(g.counts)}</li>`
  }).join('')}</ul>`) +
  `<p class="am-id">${a('algorithm-map/' + d.id, '固定链接')} · ${amFile(algorithmCatalog.report, '调研报告原文')}</p>`
}
const amValue = { research: '研究价值', novelty: '新颖性', cheap: '成本友好', lum: 'LUM 适配' }
function amHypothesisDetail(h) {
 const entry = amEntry(h.id)
 return amPanelHead('原创研究假设 · ' + safe(h.id), h.name,
  `<em class="am-tag p">${h.priority}</em>${amStatusBadge(entry.status)}${amGoals(h.goals)}`) +
  `<p class="am-lead">${safe(h.short)}</p>` +
  `<div class="am-values">${Object.entries(amValue).map(([k, v]) => `<span>${v}<b aria-label="${h.value[k]} / 5">${'●'.repeat(h.value[k])}${'○'.repeat(5 - h.value[k])}</b></span>`).join('')}</div>` +
  amSection('机制设计', amList(h.mechanism)) +
  amSection('依据、消融与证伪', amFacts([['依据', h.basis], ['消融设计', h.ablation], ['证伪条件', h.falsify], ['LUM 适配', h.lum]])) +
  amSection('组成部件（状态各自独立）', amNodeChips(h.links)) +
  amSection('本假设自身的证据', h.evidence?.length ? amEvidence(h, entry) : '<p class="am-none">尚无针对整条假设的实验。部件的阳性不会点亮假设。</p>') +
  amSection('论文与开源项目', amRefs(h.refs)) +
  `<p class="am-id">${a('algorithm-map/' + h.id, '固定链接')}</p>`
}
function amDetail(id) {
 const { kind, item } = algorithmIndex[id]
 return ({ node: amNodeDetail, route: amRouteDetail, dim: amDimDetail, hypothesis: amHypothesisDetail })[kind](item)
}

// ——— 树下方：机会与归因 ———
function amOpportunities() {
 const hypotheses = [...algorithmCatalog.hypotheses].sort((x, y) => x.priority.localeCompare(y.priority) || x.id.localeCompare(y.id))
 const cards = hypotheses.map(h => `<article class="am-hypo">
  <header><em class="am-tag p">${h.priority}</em>${amStatusBadge(amEntry(h.id).status)}${amGoals(h.goals)}</header>
  <h3>${amOpen(h.id, h.name, 'am-link')}</h3><p>${safe(h.short)}</p>
  <div class="am-parts"><span>部件</span>${h.links.map(id => `<button type="button" class="am-dot st-${amEntry(id).status}" data-am-open="${id}" data-am-tip="${id}" aria-label="${safe(algorithmIndex[id].item.name + '：' + amLabel(amEntry(id).status))}">${amGlyph[amEntry(id).status]}</button>`).join('')}</div></article>`).join('')
 const gaps = algorithmCatalog.nodes.map(n => [amGap(n.id), n]).filter(x => x[0]).sort((x, y) => y[0] - x[0] || x[1].id.localeCompare(y[1].id))
 const why = n => [amPriority(n.id) && amPriority(n.id) + ' 假设部件', n.goals.includes('G0') && '面向 G0', (n.gap ?? 0) >= 2 && '调研标注高价值'].filter(Boolean).join(' · ')
 const rank = gaps.slice(0, 12).map(([, n]) => `<li>${amOpen(n.id, n.name, 'am-link')}<small>${safe(amLabel(amEntry(n.id).status))} · ${safe(why(n))}</small></li>`).join('')
 const layers = algorithmCatalog.diagnosis.map(([title, text, ids], i) => `<li><b>${i + 1}. ${safe(title)}</b><p>${safe(text)}</p>${amNodeChips(ids)}</li>`).join('')
 const rules = [
  ['稳定有效', '所有已核验配对对照两项指标全部提高，且至少两批、两个评测时点。'],
  ['初步有效', '正向对照占优（无负向，正向不少于混合的两倍），或全部正向但只有一批或一个时点。'],
  ['有负向证据', '负向对照占优且没有正向。只否定表中列出的配方，不否定整个方向。是否充分证伪须由评测判定，本页不认定。'],
  ['证据不足', '方向混杂，或只有历史文档、多因素、不完整对照。缺什么见节点详情。'],
  ['研究中', '有预登记或研究站记录，尚无可读回传。'],
  ['已实现待实验', '仓库里有代码，没有实验记录。'],
  ['未探索', '没有代码与记录。']
 ]
 const loose = algorithmResult.unclassified
 return `<section class="am-next" aria-label="下一步机会">
  <h2>分阶段演进路线图</h2><p class="note">${safe(algorithmCatalog.surveyed)} 调研报告的研究规划，按当时的目标分期，不代表现在的进度，也不代表已获授权或已排期。</p><ol class="am-roadmap">${algorithmCatalog.roadmap.map(([phase, title, focus, outcome, ids]) =>
   `<li><header><em class="am-tag p">${phase}</em><b>${safe(title)}</b></header><p>${safe(focus)}</p><div class="am-chips">${ids.map(id =>
    `<button type="button" class="am-chip st-${amEntry(id).status}" data-am-open="${id}" data-am-tip="${id}"><i aria-hidden="true">${amGlyph[amEntry(id).status]}</i>${safe(id + ' ' + algorithmIndex[id].item.short)}</button>`).join('')}</div><small>阶段产出：${safe(outcome)}</small></li>`).join('')}</ol>
  <h2>原创假设与优先级</h2><div class="am-hypos">${cards}</div>
  <div class="am-two"><div><h2>高价值研究空白</h2><p class="note">尚无实验，且是 P0/P1 假设部件或调研标注高价值。按优先级与是否面向 G0 排序。</p><ol class="am-rank">${rank}</ol></div>
  <div><h2>G0 归因：NEXT 负迁移分层</h2><p class="note">${rgPassed('G0') ? 'G0 已在训练内稳定复验，当前目标见上方焦点区。这里保留调研时的归因，供解释早期负迁移。' : '预训练稳定优于随机初始化是首要关口。各层分别验证，不能互相顶替。'}</p><ol class="am-layers">${layers}</ol></div></div>
  <h2>突破强树的目标阶梯</h2>${table(['目标', '需要突破什么', '现有输入能否做到'], algorithmCatalog.ladder.map(r => r.map(safe)), 'am-ladder')}
  <p class="note">阶梯与可行性是调研判断，尚未由实验证实。</p>
  ${details('目标层级与判据', table(['层级', '含义', '判据'], algorithmCatalog.goals.map(g => g.map(safe))))}
  ${details('状态规则与数据口径', `${table(['状态', '规则'], rules.map(([k, v]) => [k, safe(v)]))}
   <p class="note">只用本页已核验批次里公开的逐种子读数看配对方向，差值为两臂公开读数直接相减，不另算指标、不作正式判定。停发、未核验和排除计分的批次不进证据。读数完全相同的复用训练只计一次。首四轮与后续轮次的末窗为 Yambda 第 ${algorithmCatalog.anchor} 周。已探索指有实验或在研记录。</p>
   ${loose.length ? `<p class="note">尚未挂到节点的实验臂（提醒维护者补登记）：${loose.map(x => code(x.arm)).join('、')}</p>` : ''}
   <p class="note">${amFile(algorithmCatalog.report, '调研报告')} · ${amFile('doc/research/algorithm-map.json', '节点目录')} · ${amFile('doc/research/algorithm-map.md', '维护方法')}</p>`)}
 </section>`
}

// ——— 当前研究焦点与节点详情（07§5）———
// 只把已核验读数、轮次核对结论和停发记录换个角度排给读者看，不改节点状态。
const amDoubtText = {
 control: '缺少匹配对照', seeds: '种子数量不足（有对照缺对或缺种子）', split: '同一对照内种子或指标方向不一致',
 windows: '跨批次、跨窗口结果不一致', single: '只有一个评测时点，未跨窗口复验', independent: '尚未完成独立验证',
 technical: '另有实验因技术故障中止，读数无效', prereg: '作为主候选的轮次未达到预登记标准'
}
// 轮次核对算一次就够，快照重推导时作废。
function amDoubtContext() {
 if (amContext) return amContext
 const stopped = new Set()
 monitorData?.batches.forEach((b, i) => {
  if (b.progress.stop) windowPlan(systemCatalog.studies[i]).design.forEach(([arm]) => stopped.add(arm))
 })
 for (const info of [pilotInfo, bridgeInfo, groupingInfo, ...followups.map(r => r.info)])
  if (info?.stop) info.rows.forEach(r => stopped.add(r.arm))
 const weak = new Set(trailRounds().filter(n => n.status === 'insufficient' || n.status === 'exclude')
  .map(n => n.key + '\n' + n.r.primary))
 return amContext = { stopped, weak }
}
function amDoubts(n, context) {
 const entry = amEntry(n.id)
 const arms = (n.evidence ?? []).filter(e => e.type === 'contrast' && e.role !== 'context').map(e => e.candidate)
 return missionCore.doubts(entry, {
  stopped: arms.some(arm => context.stopped.has(arm)),
  prereg: entry.primary.some(o => context.weak.has(o.batch + '\n' + o.cand))
 })
}
const amDone = entry => entry.primary.filter(o => !o.duplicateOf && o.verdict !== 'incomplete')
function amEvidenceLevel(n, entry) {
 const done = amDone(entry)
 if (done.some(o => o.source === 'formal')) return '含独立跨期判定'
 if (done.length) return new Set(done.map(o => o.anchor)).size > 1 ? '训练内配对 · 多个评测时点' : '训练内配对 · 单一评测时点'
 if ((n.evidence ?? []).some(e => e.type === 'doc')) return '仅历史文档（旧口径，未经本页核验）'
 return entry.primary.length || (n.evidence ?? []).length ? '仅登记记录，尚无可读读数' : '无实验证据'
}
const amMean = (o, i) => o.source === 'formal' ? [o.auc, o.ap][i] : o.per.reduce((t, p) => t + p.d[i], 0) / o.per.length
function amBest(entry) {
 const numeric = amDone(entry).filter(o => o.source !== 'early')
 if (!numeric.length) return amDone(entry).length ? '<p>只有方向记录（早期探索不公开数值）。</p>' : '<p class="am-none">还没有可用的配对读数。</p>'
 const best = numeric.reduce((x, y) => amMean(y, 0) > amMean(x, 0) ? y : x)
 const where = best.source === 'formal' ? amAnchor(best.anchor) + '跨期判定' : safe(amBatchName(best.batch))
 const note = amMean(best, 0) > 0 ? '' : '<p class="am-none">没有均值为正的有效读数，上面是读数最高的一组。</p>'
 return `<p>${code(best.cand)} 对基线 ${code(best.ref)}${best.source === 'cross' ? '（跨批次同臂）' : ''}<br>${where} · ${amVerdict[best.verdict][0]}<br>` +
  `ΔAUC ${signed(amMean(best, 0))}　ΔAP ${signed(amMean(best, 1))}（三种子均值）</p>${note}`
}
function amStability(entry) {
 const done = amDone(entry)
 const anchors = [...new Set(done.map(o => o.anchor))]
 if (!done.length) return '<p class="am-none">没有读数，无法判断稳定性。</p>'
 const each = anchors.map(at => {
  const set = new Set(done.filter(o => o.anchor === at).map(o => o.verdict))
  return `<li>${safe(amAnchor(at))}：${set.size === 1 ? amVerdict[[...set][0]][0] : '结论不一致'}</li>`
 }).join('')
 return `<p>评测时点 ${anchors.length} 个${anchors.length < 2 ? '，尚未跨窗口复验' : ''}。</p><ul>${each}</ul>` +
  '<p class="am-none">任务：目前只有 drop_50，跨任务稳定性尚未验证。</p>'
}
function amCounts(entry) {
 const all = entry.primary
 if (!all.length) return '<p class="am-none">实验 0 批，有效对照 0 组。</p>'
 const own = all.filter(o => !o.duplicateOf)
 return `<p>涉及批次 ${new Set(own.map(o => o.batch)).size} 个 · 配对读数 ${own.length} 组（有效 ${amDone(entry).length}，记录不完整 ${own.filter(o => o.verdict === 'incomplete').length}）` +
  `${all.length > own.length ? ` · 另有 ${all.length - own.length} 组复用读数不重复计数` : ''}</p>`
}
function amCounter(n, entry, doubts) {
 const against = amDone(entry).filter(o => o.verdict === 'neg' || o.verdict === 'mix')
 const docs = (n.evidence ?? []).filter(e => e.type === 'doc' && e.lean !== 'positive')
 const items = [
  ...against.slice(0, 4).map(o => `<li>${o.source === 'formal' ? amAnchor(o.anchor) + '跨期判定' : safe(o.source === 'early' ? o.title : amBatchName(o.batch))}：${amVerdict[o.verdict][0]}</li>`),
  ...docs.map(e => `<li>历史文档：${safe(e.text)}</li>`)
 ]
 const lead = { negative: '要认定为充分证伪还缺：', early: '要认定为稳定有效还缺：' }[entry.status] ?? '结论还不能定的缺口：'
 const why = doubts.length && entry.status !== 'stable' ? `<p>${lead}</p><ul>${doubts.map(k => `<li>${amDoubtText[k]}</li>`).join('')}</ul>` : ''
 const notes = n.notes?.length ? `<p>登记的待解决问题：</p>${amList(n.notes)}` : ''
 const list = items.length ? `<p>反例与未胜出的对照（${against.length + docs.length} 项）：</p><ul>${items.join('')}</ul>` : ''
 return why + list + notes || '<p class="am-none">没有登记失败原因，也没有反例读数。</p>'
}
// 只有进入成果清单的节点才给研究路径入口，清单与研究路线页同一份。
const amPathLink = n => trailGraph().list.some(x => x.id === n.id) ? a('routes/path/' + n.id, '查看研究路径 →') : ''
function amNodeRounds(n) {
 const rounds = trailRounds(), index = trailIndex(rounds)
 const hit = rounds.filter(r => index.get(r.key)?.has(n.id))
 const list = hit.map(r => `<a class="evo-ref st-${evoStatus[r.status][1]}" href="#routes/evolution/${safe(r.key)}" title="${safe(evoTitle(r) + ' · ' + evoStatus[r.status][0])}">${safe((r.external ? 'V' : 'R') + r.r.number + ' ' + r.r.tag)}</a>`).join('')
 return (hit.length ? `<div class="am-rounds">${list}</div>` : '<p class="am-none">没有登记到研究轮次。</p>') +
  `<div class="am-links">${amPathLink(n)}${a('routes/node/' + n.id, '在研究路线中定位实验轮次 →')}${a('research-health/explore', '早期的覆盖与空白统计 →')}</div>`
}

// ——— 当前研究焦点 ———
function amBatchDates() {
 const dates = new Map()
 const put = (key, info) => { if (info?.date) dates.set(key, Date.parse(info.date)) }
 put('pilot', pilotInfo)
 put('bridge', bridgeInfo)
 put('grouping', groupingInfo)
 followups.forEach(r => put(r.key, r.info))
 monitorData?.batches.forEach((b, i) => put(systemCatalog.studies[i].key, b.progress))
 put('formal', statusInfo)
 return dates
}
function amFocusBand() {
 const state = missionState(), goal = algorithmState.goalKey
 const nodes = algorithmCatalog.nodes
 const dates = amBatchDates()
 const latest = (n, verdict) => Math.max(0, ...amDone(amEntry(n.id)).filter(o => o.verdict === verdict).map(o => dates.get(o.batch) ?? 0))
 const recent = (statuses, verdict) => nodes.filter(n => statuses.includes(amEntry(n.id).status))
  .map(n => [latest(n, verdict), n]).sort((x, y) => y[0] - x[0] || x[1].id.localeCompare(y[1].id)).map(x => x[1])
 const rounds = trailRounds()
 const conclusions = status => rounds.filter(n => n.status === status).sort((x, y) => Date.parse(y.r.date) - Date.parse(x.r.date)).slice(0, 2)
  .map(n => `<li>${a('routes/evolution/' + n.key, evoTitle(n))}</li>`).join('')
 const current = nodes.filter(n => amCurrent(n.id))
 const routes = [...new Set(current.map(n => n.route))]
 const related = nodes.filter(n => n.goals.includes(goal) && !['stable', 'early', 'negative'].includes(amEntry(n.id).status))
  .sort((x, y) => (amPriority(x.id) || 'P9').localeCompare(amPriority(y.id) || 'P9') || x.id.localeCompare(y.id))
 const gaps = nodes.map(n => [amGap(n.id), n]).filter(x => x[0]).sort((x, y) => y[0] - x[0] || x[1].id.localeCompare(y[1].id)).map(x => x[1])
 const more = (list, limit) => list.length > limit ? `<small>另有 ${list.length - limit} 个</small>` : ''
 const chips = (list, limit = 5) => list.length ? amNodeChips(list.slice(0, limit).map(n => n.id)) + more(list, limit) : '<p class="am-none">暂无。</p>'
 const card = (title, body, view, extra = '') => `<article><h3>${title}</h3>${body}<div class="am-focus-acts">${view ? `<button type="button" class="am-go" data-am-view="${view}">在树上筛出</button>` : ''}${extra}</div></article>`
 const context = amDoubtContext()
 const unsure = nodes.filter(n => amEntry(n.id).status === 'mixed')
 const counted = Object.keys(amDoubtText).map(k => [k, unsure.filter(n => amDoubts(n, context).includes(k)).length]).filter(x => x[1])
 return `<section class="am-focus-band" aria-label="当前研究焦点">
  <div class="am-focus-head"><h2>当前研究焦点</h2><p>当前攻坚 <b>${safe(goal)}</b> · ${safe(missionProblem(state.current))}</p></div>
  ${rgLoose()}
  <div class="am-focus-grid">
   ${card('正在攻坚的算法分支', routes.length ? `<ul>${routes.map(id => `<li><button type="button" class="am-link" data-am-jump="${id}">${safe(amRoute(id).name)}</button></li>`).join('')}</ul>${chips(current, 4)}` : '<p class="am-none">快照里没有在研节点。</p>', 'current', current.length ? '<button type="button" data-am-act="locate">定位</button>' : '')}
   ${card(`与 ${safe(goal)} 直接相关、尚未有定论`, chips(related), 'g0')}
   ${card('有效结果', chips(recent(['stable', 'early'], 'pos'), 4) + `<ul>${conclusions('support')}</ul><small>轮次取自早期窗口实验。</small>`, 'validated')}
   ${card('负向结果', chips(recent(['negative'], 'neg'), 4) + `<ul>${conclusions('exclude')}</ul><small>轮次取自早期窗口实验。训练内排除假设，尚未正式证伪。</small>`, 'negative')}
   ${card('值得优先探索的空白', chips(gaps, 4), 'gaps')}
  </div>
  ${counted.length ? `<div class="am-doubts"><span>${unsure.length} 个“证据不足”节点缺什么（可多项，点击筛出）</span>${counted.map(([k, n]) =>
   `<button type="button" class="am-go" data-am-view="doubt:${k}">${amDoubtText[k]} <b>${n}</b></button>`).join('')}</div>` : ''}
 </section>`
}

function algorithmPage(key, arg) {
 amDerive()
 const s = algorithmState
 s.goalKey = missionState().current?.key ?? missionCatalog.focus
 const route = key === 'view' ? 'view/' + arg : key
 if (route !== s.key) {
  s.key = route
  s.selected = key && Object.hasOwn(algorithmIndex, key) ? key : ''
  // algorithm-map/view/<视图或状态> 直接带着筛选打开。
  if (key === 'view') {
   amClear()
   if (amViews.some(([k]) => k === arg) || Object.hasOwn(amDoubtText, arg?.slice('doubt:'.length))) s.view = arg
   else if (algorithmCore.statusOrder.includes(arg)) s.status = arg
  }
  s.jump = !!(s.selected || s.view && key === 'view' || s.status && key === 'view')
  if (s.selected) amReveal(s.selected)
 }
 return `<div class="am-page"><div class="am-title-row"><h1>算法地图</h1>
  <p>用户行为时序 Transformer 的研究全景。节点按${amFile(algorithmCatalog.report, '调研报告')}（${safe(algorithmCatalog.surveyed)} 调研）整理，颜色由本页已核验的实验记录和研究登记里的结论点亮。</p></div>
  ${amFocusBand()}
  ${amOverview()}
  <div class="am-workspace${s.selected ? ' has-panel' : ''}${s.wide ? ' am-full' : ''}" id="am-workspace">
   ${amToolbar()}
   <div class="am-main">
    <div class="am-viewport" id="am-viewport" tabindex="0" role="region" aria-label="算法科技树，可拖动平移"><div class="am-canvas" id="am-canvas">${amTree()}</div></div>
    <aside class="am-panel" id="am-panel" aria-labelledby="am-panel-title"${s.selected ? '' : ' hidden'}>${s.selected ? amDetail(s.selected) : ''}</aside>
   </div>
   <div class="am-tip" id="am-tip" role="tooltip" hidden></div>
  </div>
  ${amOpportunities()}</div>`
}
function amReveal(id) {
 const kind = algorithmIndex[id].kind, expanded = algorithmState.expanded
 if (kind === 'hypothesis') return
 expanded.add(amDimOf(id))
 if (kind === 'node') expanded.add(algorithmIndex[id].item.route)
 if (kind === 'route') expanded.add(id)
}
function amStyles(scope) {
 scope.querySelectorAll('.am-seg').forEach(el => { el.style.flexGrow = el.dataset.n })
}
function amZoom(value) {
 const s = algorithmState
 s.zoom = Math.min(1.6, Math.max(.5, Math.round(value * 100) / 100))
 $('am-canvas').style.zoom = s.zoom
 $('am-zoom').textContent = Math.round(s.zoom * 100) + '%'
}
// whole 为真时整张图放进视口，否则只按宽度缩放。
function amFit(whole) {
 const canvas = $('am-canvas'), view = $('am-viewport')
 canvas.style.zoom = 1
 const tree = canvas.firstElementChild
 const across = view.clientWidth / ((tree?.scrollWidth ?? 0) + 40)
 const down = whole ? view.clientHeight / ((tree?.scrollHeight ?? 0) + 32) : 1
 amZoom(Math.min(1, across, down))
}
const amNarrow = () => matchMedia('(max-width: 680px)').matches
function amShow(id) {
 // 只挪动树图视口，不带着整页跳动。
 const view = $('am-viewport')
 const el = view.querySelector(`[data-am-open="${id}"],[data-am-toggle="${id}"]`)
 if (!el) return
 const box = el.getBoundingClientRect(), frame = view.getBoundingClientRect()
 if (box.left < frame.left || box.right > frame.right) view.scrollLeft += box.left - frame.left - Math.max(12, (frame.width - box.width) / 2)
 if (box.top < frame.top || box.bottom > frame.bottom) view.scrollTop += box.top - frame.top - Math.max(12, (frame.height - box.height) / 2)
}
function algorithmMounted() {
 const view = $('am-viewport')
 if (!view) return
 const s = algorithmState
 amStyles($('paper'))
 if (!s.fitted && !amNarrow()) {
  amFit()
  if (s.zoom < .8) amZoom(.8)
  s.fitted = true
 } else amZoom(s.zoom)
 ;[view.scrollLeft, view.scrollTop] = s.scroll
 view.addEventListener('scroll', () => { s.scroll = [view.scrollLeft, view.scrollTop] }, { passive: true })
 view.addEventListener('wheel', event => {
  if (!event.ctrlKey && !event.metaKey) return
  event.preventDefault()
  amZoom(s.zoom * (event.deltaY < 0 ? 1.08 : 1 / 1.08))
 }, { passive: false })
 let drag
 view.addEventListener('pointerdown', event => {
  if (event.pointerType !== 'mouse' || event.button !== 0 || event.target.closest('button,a')) return
  drag = [event.clientX, event.clientY, view.scrollLeft, view.scrollTop]
  view.setPointerCapture(event.pointerId)
  view.classList.add('dragging')
 })
 view.addEventListener('pointermove', event => {
  if (!drag) return
  view.scrollLeft = drag[2] - (event.clientX - drag[0])
  view.scrollTop = drag[3] - (event.clientY - drag[1])
 })
 const release = () => { drag = undefined; view.classList.remove('dragging') }
 view.addEventListener('pointerup', release)
 view.addEventListener('pointercancel', release)
 if (s.jump) {
  s.jump = false
  $('am-workspace').scrollIntoView({ block: 'start' })
  amShow(s.selected)
 }
}
function amRedraw() {
 const focused = document.activeElement
 const mark = focused?.closest?.('.am-page') && ['amOpen', 'amToggle', 'amJump', 'amView', 'amStatus', 'amDim', 'amAct'].find(k => focused.dataset?.[k] !== undefined)
 const value = mark && focused.dataset[mark]
 const inPanel = focused?.closest?.('#am-panel')
 const view = $('am-viewport'), at = [view.scrollLeft, view.scrollTop]
 $('am-canvas').innerHTML = amTree()
 const overview = $('paper').querySelector('.am-overview'), toolbar = $('paper').querySelector('.am-toolbar')
 overview.outerHTML = amOverview()
 const search = $('am-search'), typing = document.activeElement === search, caret = typing && search.selectionStart
 toolbar.outerHTML = amToolbar()
 if (typing) { $('am-search').focus({ preventScroll: true }); $('am-search').setSelectionRange(caret, caret) }
 amStyles($('paper'))
 amZoom(algorithmState.zoom)
 ;[view.scrollLeft, view.scrollTop] = at
 if (mark && !inPanel) {
  const attr = 'data-' + mark.replace(/[A-Z]/g, c => '-' + c.toLowerCase())
  $('paper').querySelector(`.am-page [${attr}="${CSS.escape(value)}"]`)?.focus({ preventScroll: true })
 }
}
function amSelect(id, focus = true) {
 const s = algorithmState, panel = $('am-panel')
 s.selected = id
 s.key = id || undefined
 currentPath = id ? 'algorithm-map/' + id : 'algorithm-map'
 history.replaceState(null, '', '#' + currentPath)
 $('am-workspace').classList.toggle('has-panel', !!id)
 panel.hidden = !id
 panel.innerHTML = id ? amDetail(id) : ''
 panel.scrollTop = 0
 if (id) amReveal(id)
 amRedraw()
 if (id) {
  amShow(id)
  if (focus) $('am-panel-title').focus({ preventScroll: true })
  const box = $('am-workspace').getBoundingClientRect()
  if (!s.wide && !amNarrow() && (box.bottom < 200 || box.top > innerHeight - 200)) $('am-workspace').scrollIntoView({ block: 'start' })
  // 并排侧栏的标题滚出屏幕上沿时，只补齐露出它的那段距离。
  const top = panel.getBoundingClientRect().top
  if (!s.wide && top < 0 && getComputedStyle(panel).position !== 'fixed') scrollBy(0, top - 8)
 }
}
function amWide(on) {
 algorithmState.wide = on
 const space = $('am-workspace')
 space.classList.toggle('am-full', on)
 document.body.classList.toggle('am-locked', on)
 if (on) space.requestFullscreen?.().catch(() => {})
 else if (document.fullscreenElement) document.exitFullscreen().catch(() => {})
 amRedraw()
}
function amClear() {
 Object.assign(algorithmState, { q: '', dim: '', status: '', priority: '', goal: '', view: '' })
}
function amAct(name) {
 const s = algorithmState
 if (name === 'close') return amSelect('', false)
 if (name === 'in') return amZoom(s.zoom + .1)
 if (name === 'out') return amZoom(s.zoom - .1)
 if (name === 'fit') { amFit(true); return $('am-viewport').scrollTo(0, 0) }
 if (name === 'full') return amWide(!s.wide)
 if (name === 'expand') {
  algorithmCatalog.dimensions.forEach(d => s.expanded.add(d.id))
  algorithmCatalog.routes.forEach(r => s.expanded.add(r.id))
 }
 if (name === 'collapse') { s.expanded.clear(); amClear() }
 if (name === 'reset') {
  s.expanded.clear()
  amClear()
  s.zoom = 1
  s.scroll = [0, 0]
  if (s.selected) amSelect('', false)
  else amRedraw()
  $('am-viewport').scrollTo(0, 0)
  if (!amNarrow()) amFit()
  return
 }
 if (name === 'locate') {
  amClear()
  const ids = algorithmCatalog.nodes.filter(n => amCurrent(n.id)).map(n => n.id)
  if (!ids.length) { message('当前快照里没有在研节点。'); return amRedraw() }
  s.expanded.clear()
  ids.forEach(amReveal)
  if (s.zoom < .9) s.zoom = 1
  amRedraw()
  ids.forEach(id => $('am-canvas').querySelector(`[data-am-open="${id}"]`)?.classList.add('is-located'))
  const view = $('am-viewport')
  view.scrollTo(0, 0)
  amShow(ids[0])
  return
 }
 amRedraw()
}
function amTooltip(id, x, y) {
 const tip_ = $('am-tip')
 if (!tip_) return
 if (!id) { tip_.hidden = true; return }
 const entry = amEntry(id), n = algorithmIndex[id].item, c = entry.counts
 tip_.innerHTML = `<b>${safe(n.name)}</b>${amStatusBadge(entry.status)}<p>${safe(n.summary ?? n.short)}</p>${c.pos + c.neg + c.mix
  ? `<small>已核验对照：正向 ${c.pos} · 负向 ${c.neg} · 混合 ${c.mix}</small>` : ''}`
 tip_.hidden = false
 const box = tip_.getBoundingClientRect()
 tip_.style.left = Math.max(8, Math.min(x + 14, innerWidth - box.width - 8)) + 'px'
 tip_.style.top = Math.max(8, y + 18 + box.height > innerHeight ? y - box.height - 12 : y + 18) + 'px'
}
function algorithmEvents(main) {
 main.addEventListener('click', event => {
  if (!event.target.closest('.am-page')) return
  const btn = event.target.closest('button')
  if (!btn) return
  const d = btn.dataset, s = algorithmState
  amTooltip('')
  if (d.amToggle !== undefined) {
   const id = d.amToggle, open = btn.getAttribute('aria-expanded') === 'true'
   // 筛选时整棵树保持展开。聚焦单个维度时只锁住维度框，路线仍可收起。
   if (amFiltering() || (s.dim && algorithmIndex[id].kind === 'dim')) return
   if (open) s.expanded.delete(id)
   else {
    s.expanded.add(id)
    // 打开维度时连同其下路线一起展开，避免逐条点开。
    if (algorithmIndex[id].kind === 'dim') amRoutes(id).forEach(r => s.expanded.add(r.id))
   }
   amRedraw()
   if (!open) amShow(id)
  } else if (d.amJump !== undefined) {
   const fromOutside = !btn.closest('#am-workspace')
   if (fromOutside) amClear()
   s.expanded.add(amDimOf(d.amJump))
   s.expanded.add(d.amJump)
   amRedraw()
   if (fromOutside) $('am-workspace').scrollIntoView({ block: 'start' })
   amShow(d.amJump)
  } else if (d.amOpen !== undefined) {
   const fromOutside = !btn.closest('#am-workspace')
   if (fromOutside) amClear()
   amSelect(d.amOpen)
   if (fromOutside) { $('am-workspace').scrollIntoView({ block: 'start' }); amShow(d.amOpen) }
  } else if (d.amView !== undefined) {
   amClear()
   s.view = d.amView
   if (d.amView === '') s.expanded.clear()
   amRedraw()
   $('am-viewport').scrollTo(0, 0)
   if (btn.classList.contains('am-stat') || btn.classList.contains('am-go')) $('am-workspace').scrollIntoView({ block: 'start' })
  } else if (d.amStatus !== undefined) {
   const next = s.status === d.amStatus ? '' : d.amStatus
   s.view = ''
   s.status = next
   amRedraw()
  } else if (d.amDim !== undefined) {
   const next = s.dim === d.amDim ? '' : d.amDim
   s.dim = next
   if (next) { s.expanded.add(next); amRoutes(next).forEach(r => s.expanded.add(r.id)) }
   if (s.selected) amSelect(s.selected, false)
   else amRedraw()
   if (next) { $('am-viewport').scrollTo(0, 0); $('am-workspace').scrollIntoView({ block: 'start' }) }
  } else if (d.amAct !== undefined) amAct(d.amAct)
 })
 main.addEventListener('change', ({ target: t }) => {
  const key = { 'am-dim': 'dim', 'am-status': 'status', 'am-priority': 'priority', 'am-goal': 'goal' }[t.id]
  if (!key) return
  algorithmState[key] = t.value
  algorithmState.view = ''
  if (key === 'dim' && t.value) amRoutes(t.value).forEach(r => algorithmState.expanded.add(r.id))
  amRedraw()
  $(t.id)?.focus({ preventScroll: true })
 })
 main.addEventListener('input', ({ target: t }) => {
  if (t.id !== 'am-search') return
  algorithmState.q = t.value.trim() ? t.value : ''
  algorithmState.view = ''
  amRedraw()
 })
 for (const type of ['pointerover', 'focusin']) {
  main.addEventListener(type, event => {
   const point = event.target.closest?.('.am-page [data-am-tip]')
   if (!point || event.pointerType === 'touch') return
   if (type === 'focusin' && !point.matches(':focus-visible')) return
   const box = point.getBoundingClientRect()
   amTooltip(point.dataset.amTip, type === 'focusin' ? box.left : event.clientX, type === 'focusin' ? box.bottom : event.clientY)
  })
 }
 for (const type of ['pointerout', 'focusout']) {
  main.addEventListener(type, event => { if (event.target.closest?.('.am-page [data-am-tip]')) amTooltip('') })
 }
 document.addEventListener('keydown', event => {
  if (event.key !== 'Escape' || !currentPath.startsWith('algorithm-map') || !$('am-workspace')) return
  amTooltip('')
  if (algorithmState.selected) amSelect('', false)
  else if (algorithmState.wide) amWide(false)
 })
 document.addEventListener('fullscreenchange', () => {
  if (!document.fullscreenElement && algorithmState.wide && $('am-workspace')) amWide(false)
 })
}
// ——— 算法地图结束 ———
// ——— 研究历程：演进图、研究路径与三页联动（07§5、02§8）———
// 只画有依据的事实：研究轮次、早期批次、现有结论状态、原文写明的演进关系，以及研究登记里的引用、
// 历史对照复用和技术续跑。节点颜色是实验自身结论，连线颜色和粗细是路径价值，两者分开。
// 演进关系登记的副本。改 lineage.json 后运行 python3 doc/research/lineage.py 同步，勿手改。
// <lineage-catalog>
const lineageCatalog={"lanes":[{"key":"input","title":"早期输入","batches":[1,2,3,4,5,7,8,20]},{"key":"ema","title":"早期训练","batches":[6,9,10,11,12,13,14,15,16,17,18,19,21,22]}],"edges":[{"from":"early:1","to":"early:2","type":"inherit","mechanism":"T0 主干结构","evidence":[{"batch":2,"field":"explanation","quote":"沿用 T0 的结构。"},{"batch":1,"field":"design","quote":"G0 vs T0"}]},{"from":"early:2","to":"early:3","type":"improve","mechanism":"有效次数读出支路","evidence":[{"batch":3,"field":"design","quote":"仅把活动分支从合格播放扩充到前三类计数"},{"batch":2,"field":"design","quote":"B→H 加入近四周状态编码"}]},{"from":"early:2","to":"early:4","type":"ablation","mechanism":"有效次数读出支路","evidence":[{"batch":4,"field":"design","quote":"仅关闭专用活动分支"},{"batch":2,"field":"design","quote":"B→H 加入近四周状态编码"}]},{"from":"early:2","to":"early:5","type":"inherit","mechanism":"合格播放曲目方向","evidence":[{"batch":5,"field":"design","quote":"Q0→U0 与 Q1→U1 仅将三窗训练用户由分片混排改为全局置乱"},{"batch":2,"field":"design","quote":"A→Q 单独引入合格播放方向"}]},{"from":"early:2","to":"early:6","type":"inherit","mechanism":"三窗全列共享主干","evidence":[{"batch":6,"field":"design","quote":"D0→V0 与 D1→V1 仅改为三窗训练侧全局置乱"},{"batch":2,"field":"design","quote":"D→R 换成显式复听与时距表示"}]},{"from":"early:2","to":"early:7","type":"retest","mechanism":"全部播放曲目方向","evidence":[{"batch":7,"field":"design","quote":"A0→I0 与 A1→I1 只把全部播放曲目分支改用全局置乱"},{"batch":7,"field":"title","quote":"换读序复核全播放表示"},{"batch":2,"field":"design","quote":"C→A 加入全部播放方向"}]},{"from":"early:2","to":"early:8","type":"retest","mechanism":"曲目覆盖率对照","evidence":[{"batch":8,"field":"title","quote":"补齐覆盖率对照"},{"batch":8,"field":"design","quote":"C0→K0 与 C1→K1 仅改变训练顺序，保留曲目覆盖率。"},{"batch":2,"field":"design","quote":"R→C 仅引入覆盖率"}]},{"from":"early:2","to":"early:9","type":"inherit","mechanism":"全部播放曲目方向","evidence":[{"batch":9,"field":"design","quote":"仅启用按片暂存，保留全播放曲目方向和原始顺序。"},{"batch":2,"field":"design","quote":"C→A 加入全部播放方向"}]},{"from":"early:2","to":"early:10","type":"inherit","mechanism":"五窗共享主干","evidence":[{"batch":10,"field":"design","quote":"B0→W0 与 B1→W1 仅将五窗训练用户改为全局置乱"},{"batch":2,"field":"design","quote":"B→H 加入近四周状态编码"}]},{"from":"early:9","to":"early:11","type":"inherit","mechanism":"全部播放方向配置","evidence":[{"batch":11,"field":"design","quote":"L0→X0 和 L1→X1 将全播放方向的 d_model 由 64 改为 96"},{"batch":9,"field":"design","quote":"A0→L0 和 A1→L1 仅启用按片暂存"}]},{"from":"early:2","to":"early:12","type":"inherit","mechanism":"五窗共享主干","evidence":[{"batch":12,"field":"design","quote":"仅启用按片暂存，保留五窗共享主干和原始顺序。"},{"batch":2,"field":"design","quote":"B→H 加入近四周状态编码"}]},{"from":"early:7","to":"early:13","type":"inherit","mechanism":"全局置乱下的全播放分支","evidence":[{"batch":13,"field":"design","quote":"仅把隐藏宽度由 64 改为 96，保持全播放分支和全局置乱。"},{"batch":7,"field":"design","quote":"A0→I0 与 A1→I1"}]},{"from":"early:6","to":"early:14","type":"inherit","mechanism":"三窗全列主干","evidence":[{"batch":14,"field":"design","quote":"V0→O0 和 V1→O1 仅把三窗全列时间注意力由一层加深为两层。"},{"batch":6,"field":"design","quote":"D0→V0 与 D1→V1"}]},{"from":"early:10","to":"early:15","type":"inherit","mechanism":"五窗主干","evidence":[{"batch":15,"field":"design","quote":"W0→Z0 单独把五窗时间注意力从一层增为两层"},{"batch":10,"field":"design","quote":"B0→W0 与 B1→W1"}]},{"from":"early:15","to":"early:16","type":"inherit","mechanism":"双层时间注意力","evidence":[{"batch":16,"field":"design","quote":"W1→Z1 只把五窗时间注意力增加一层，保持参数平均开启。"},{"batch":15,"field":"design","quote":"W0→Z0 单独把五窗时间注意力"}]},{"from":"early:2","to":"early:17","type":"inspire","mechanism":"样本指数平均","evidence":[{"batch":2,"field":"reading","quote":"全播放向量和参数平均值得继续。"},{"batch":17,"field":"title","quote":"将三窗 EMA 延长至一轮"}]},{"from":"early:9","to":"early:17","type":"improve","mechanism":"按有效样本量延长参数平均时间常数","evidence":[{"batch":17,"field":"design","quote":"L1→L2→L3 只调整训练参数平均的时间常数"},{"batch":9,"field":"design","quote":"A0→L0 和 A1→L1 仅启用按片暂存"}]},{"from":"early:17","to":"early:18","type":"improve","mechanism":"按有效样本量延长参数平均时间常数","evidence":[{"batch":18,"field":"explanation","quote":"L3 的设置早已写进 B17"},{"batch":18,"field":"title","quote":"将三窗 EMA 延长至两轮"}]},{"from":"early:12","to":"early:19","type":"improve","mechanism":"按有效样本量延长参数平均时间常数","evidence":[{"batch":19,"field":"design","quote":"S1→S2 只把五窗参数平均的时间常数由 466,000 改为"},{"batch":12,"field":"design","quote":"B0→S0 和 B1→S1"}]},{"from":"early:17","to":"early:19","type":"replicate","mechanism":"按有效样本量延长参数平均时间常数","evidence":[{"question":"H07","field":"title","quote":"按完整训练轮延长 EMA，收益能否跨结构复现？"},{"batch":19,"field":"reading","quote":"三对 AUC、AP 同时提高，支持按有效样本量设定时间常数的开发假设。"}]},{"from":"early:19","to":"early:21","type":"improve","mechanism":"按有效样本量延长参数平均时间常数","evidence":[{"batch":21,"field":"design","quote":"S2→S3 只把五窗参数平均时间常数从一整轮改为两整轮"},{"batch":19,"field":"design","quote":"S1→S2 只把五窗参数平均的时间常数"}]},{"from":"early:17","to":"early:20","type":"combine","mechanism":"一轮参数平均 + 区分合格播放","evidence":[{"batch":17,"field":"reading","quote":"后续 B20 明确使用这一现象。"},{"batch":20,"field":"design","quote":"只把曲目方向从全部播放扩展到区分合格播放，保持一轮参数平均"}]},{"from":"early:14","to":"early:22","type":"inherit","mechanism":"双层全列网络","evidence":[{"batch":22,"field":"title","quote":"双层全列网络复验一轮 EMA"},{"batch":14,"field":"design","quote":"V0→O0 和 V1→O1"}]},{"from":"early:17","to":"early:22","type":"replicate","mechanism":"按有效样本量延长参数平均时间常数","evidence":[{"batch":22,"field":"title","quote":"双层全列网络复验一轮 EMA"},{"batch":22,"field":"reading","quote":"提供不同结构上的同向证据。"}]},{"from":"early:4","to":"volume","type":"combine","mechanism":"有效次数读出支路","evidence":[{"file":"doc/pwm/volume.md","quote":"移除有效次数支路后，关闭 EMA 的三对种子平均 AUC 下降 0.002461"},{"file":"doc/pwm/yambda-11.md","quote":"AK 在锚点读出端接入 E、J 原有的有效次数支路。"},{"question":"H02","field":"finding","quote":"移除专门分支的六对 AUC、AP 都下降。"}]},{"from":"pilot","to":"bridge","type":"ablation","mechanism":"组均值的传递位置","evidence":[{"file":"doc/pwm/yambda-01.md","quote":"先验证组均值的优势是否主要来自跨周传递。"}]},{"from":"bridge","to":"grouping","type":"inherit","mechanism":"字段组均值传递与读出（N）","evidence":[{"file":"doc/pwm/grouping.md","quote":"沿用无独立 STATE 令牌、按字段组均值传递和读出的 N。"}]},{"from":"grouping","to":"windows","type":"inherit","mechanism":"字段组均值传递与读出（N）","evidence":[{"file":"doc/pwm/windows.md","quote":"保留语义分组 N"}]},{"from":"grouping","to":"windows","type":"pivot","evidence":[{"file":"doc/pwm/windows.md","quote":"按预登记停止 G，保留语义分组 N，转向分离近期水平和相邻窗口变化。"}]},{"from":"windows","to":"grid","type":"pivot","evidence":[{"file":"doc/pwm/grid.md","quote":"四周差分与水平输入都没能稳定胜过 N。保留语义十组 N，改查数值刻度。"}]},{"from":"grid","to":"history","type":"pivot","evidence":[{"file":"doc/pwm/history.md","quote":"第五轮的逐列回退对原编码没有一致收益，保留 N。"}]},{"from":"windows","to":"history","type":"inspire","mechanism":"只看上一周的短历史","evidence":[{"file":"doc/pwm/history.md","quote":"第四轮一周差分稳定优于四周差分，所以短历史只看上一周"}]},{"from":"history","to":"memory","type":"pivot","evidence":[{"file":"doc/pwm/memory.md","quote":"两者都全面落后 J，保留原配方 N。"}]},{"from":"memory","to":"match","type":"pivot","evidence":[{"file":"doc/pwm/match.md","quote":"主候选 FS 未稳定超过双等权，保留 N。"}]},{"from":"match","to":"pool","type":"pivot","evidence":[{"file":"doc/pwm/pool.md","quote":"未稳定超过仅用时距的对照，保留 N。"}]},{"from":"grouping","to":"pool","type":"inspire","mechanism":"保留多个语义组","evidence":[{"file":"doc/pwm/pool.md","quote":"支持保留多个语义组。"}]},{"from":"pool","to":"axis","type":"pivot","evidence":[{"file":"doc/pwm/axis.md","quote":"也未稳定超过仅缩放整组的对照，继续用组内均值 N。"}]},{"from":"grouping","to":"axis","type":"inspire","mechanism":"保留多个语义组","evidence":[{"file":"doc/pwm/axis.md","quote":"第三轮发现保留十个语义组优于直接合成一组。"}]},{"from":"bridge","to":"volume","type":"inherit","mechanism":"字段组均值传递与读出（N）","evidence":[{"file":"doc/pwm/volume.md","quote":"保留 N，检查它和主网在计数读出上的差别。"},{"file":"doc/pwm/grouping.md","quote":"沿用无独立 STATE 令牌、按字段组均值传递和读出的 N。"}]},{"from":"axis","to":"volume","type":"pivot","evidence":[{"file":"doc/pwm/volume.md","quote":"对相同计算量的 XS 也未能改善。"}]},{"from":"bridge","to":"paths","type":"inspire","mechanism":"跨周消息来源","evidence":[{"file":"doc/pwm/paths.md","quote":"把跨周注意力限制到当前周，仍然看到组均值相对单独的状态令牌有改善。"}]},{"from":"volume","to":"paths","type":"pivot","evidence":[{"file":"doc/pwm/paths.md","quote":"但对 J 六项均低。按原登记保留 N。"}]},{"from":"paths","to":"contrast","type":"pivot","evidence":[{"file":"doc/pwm/contrast.md","quote":"但逐组都有反例。按预登记保留 N。"}]},{"from":"windows","to":"contrast","type":"inspire","mechanism":"不同跨度的变化","evidence":[{"file":"doc/pwm/contrast.md","quote":"两者均未在跨周注意力内部固定值投影后单独改变符号。"}]},{"from":"memory","to":"contrast","type":"inspire","mechanism":"快慢记忆","evidence":[{"file":"doc/pwm/contrast.md","quote":"两者均未在跨周注意力内部固定值投影后单独改变符号。"}]},{"from":"contrast","to":"refine","type":"pivot","evidence":[{"file":"doc/pwm/refine.md","quote":"保留 N，不用旁支代替主候选。"}]},{"from":"axis","to":"refine","type":"inspire","mechanism":"同期与跨周的信息回路","evidence":[{"file":"doc/pwm/refine.md","quote":"跨周路径的输出无法回到同期注意力。"}]},{"from":"refine","to":"weekpair","type":"pivot","evidence":[{"file":"doc/pwm/yambda-14.md","quote":"回到第十一轮的 AV 和第四轮的 D1。"}]},{"from":"volume","to":"weekpair","type":"combine","mechanism":"四周总量读出（AV）","evidence":[{"file":"doc/pwm/weekpair.md","quote":"沿用[第十一轮的 AV](yambda-11.md)和[第四轮的 D1、A1](yambda-04.md)做独立支线。"}]},{"from":"windows","to":"weekpair","type":"combine","mechanism":"一周差分（D1）","evidence":[{"file":"doc/pwm/weekpair.md","quote":"沿用[第十一轮的 AV](yambda-11.md)和[第四轮的 D1、A1](yambda-04.md)做独立支线。"}]},{"from":"weekpair","to":"y9","type":"retest","mechanism":"四周总量读出（AV）","evidence":[{"file":"doc/pwm/yambda-15.md","quote":"验证改变监督密度后，保留总量读出的收益是否稳定。"}]},{"from":"y9","to":"y3","type":"retest","mechanism":"四周总量读出（AV）","evidence":[{"file":"doc/pwm/yambda-16.md","quote":"下一步检验监督重叠。"}]},{"from":"y3","to":"y4","type":"retest","mechanism":"四周总量读出（AV）","evidence":[{"file":"doc/pwm/yambda-17.md","quote":"下一步检验较近的监督样本。"}]},{"from":"y4","to":"y9r","type":"pivot","evidence":[{"file":"doc/pwm/yambda-18.md","quote":"下一步区分变化参照和个人波动。"}]},{"from":"y9","to":"y9r","type":"inherit","mechanism":"四周总量读出（AV）","evidence":[{"file":"doc/pwm/rhythm.md","quote":"保留 AV 的因果分解 Transformer"}]},{"from":"y9r","to":"y9c","type":"pivot","evidence":[{"file":"doc/pwm/yambda-19.md","quote":"停止增加周级缩放变体。"}]},{"from":"y9r","to":"y9z","type":"pivot","evidence":[{"file":"doc/pwm/yambda-19.md","quote":"停止增加周级缩放变体。"}]},{"from":"y9","to":"y9c","type":"inherit","mechanism":"四周总量读出（AV）","evidence":[{"file":"doc/pwm/cadence.md","quote":"继续保留九窗和 AV"}]},{"from":"y9c","to":"y9z","type":"pivot","evidence":[{"file":"doc/pwm/yambda-20.md","quote":"不再扩展 RT 的组合"}]},{"from":"y9","to":"y9z","type":"inherit","mechanism":"四周总量读出（AV）","evidence":[{"file":"doc/pwm/projection.md","quote":"因此固定连续九窗、AV 的读出和单层分解式因果 Transformer"}]},{"from":"y9z","to":"y9p","type":"pivot","evidence":[{"file":"doc/pwm/yambda-21.md","quote":"停止加深“原语义对齐一定有益”这一组合。"}]},{"from":"y9","to":"y9p","type":"inherit","mechanism":"四周总量读出（AV）","evidence":[{"file":"doc/pwm/yambda-21.md","quote":"仍使用事先固定的 AV"}]},{"from":"y9p","to":"y9t","type":"pivot","evidence":[{"file":"doc/pwm/yambda-22.md","quote":"下一批回到[减半界线](boundary.md)"}]},{"from":"y9","to":"y9t","type":"inherit","mechanism":"四周总量读出（AV）","evidence":[{"file":"doc/pwm/boundary.md","quote":"本次回到 AV，检验一个不同的问题。"}]},{"from":"y9t","to":"vt","type":"replicate","mechanism":"减半界线读出","evidence":[{"file":"doc/pwm/terminal-window.md","quote":"提出一个可在不同来源分别证伪的假设。"}]},{"from":"y9t","to":"yf","type":"pivot","evidence":[{"file":"doc/pwm/yambda-23.md","quote":"随后优先检验用户状态模型的同窗预训练。"}]},{"from":"yf","to":"y15","type":"replicate","mechanism":"历史分布预训练","evidence":[{"file":"doc/pwm/yambda-27.md","quote":"前移四周，在不同的四周目标期中，两个差异是否仍分别为负和正？"}]},{"from":"yf","to":"y11","type":"replicate","mechanism":"历史分布预训练","evidence":[{"file":"doc/pwm/yambda-29.md","quote":"更早的历史窗口里，继承权重是否仍然不利？"}]},{"from":"y11","to":"y11lr","type":"ablation","mechanism":"微调学习率","evidence":[{"file":"doc/pwm/next_rate.md","quote":"这个差值还包含冻结、优化器分组等差异，不能直接归因于预训练。"}]},{"from":"match","to":"y9a","type":"inspire","mechanism":"检索相似周","evidence":[{"file":"doc/pwm/analog.md","quote":"给相似周更大权重，没有稳定超过按时间远近或平均读取的对照。"}]},{"from":"y9","to":"y9a","type":"inherit","mechanism":"四周总量读出（AV）","evidence":[{"file":"doc/pwm/analog.md","quote":"继续用原 AV 读出，移除其他新机制"}]},{"from":"bridge","to":"y3q","type":"inspire","mechanism":"字段组均值传递与读出（N）","evidence":[{"file":"doc/pwm/query.md","quote":"的组均值比单个状态令牌更有利。"}]},{"from":"pool","to":"y3q","type":"inspire","mechanism":"组内加权","evidence":[{"file":"doc/pwm/query.md","quote":"对原始列加权没有带来稳定改善。"}]}]}
// </lineage-catalog>
// <lineage-core>
// 研究路径的推导。只走登记过的关系和已核验的结论方向，不算指标，不打分。
const lineageCore = (() => {
 // 组别：line 机制传承，check 消融与复验，turn 决策转折，ref 只是往来记录，不算演进。
 const types = {
  inherit: ['机制继承', 'line'], improve: ['改进演化', 'line'], combine: ['机制组合', 'line'],
  ablation: ['消融验证', 'check'], retest: ['条件复验', 'check'], replicate: ['独立复验', 'check'],
  pivot: ['失败转向', 'turn'], inspire: ['假设启发', 'turn'],
  reuse: ['对照复用', 'ref'], retry: ['技术续跑', 'ref'], cite: ['研究登记引用', 'ref']
 }
 const group = type => types[type][1]
 const carries = type => group(type) === 'line' || group(type) === 'check'
 const views = { all: '全部路径', proven: '已产生成果', potential: '潜力路径', turns: '失败转向', current: '当前研究路径' }

 function closure(edges, seeds, keep, reverse) {
  const found = new Set(seeds), queue = [...found]
  while (queue.length) {
   const at = queue.pop()
   for (const e of edges) {
    if (!keep(e.type) || (reverse ? e.to : e.from) !== at) continue
    const next = reverse ? e.from : e.to
    if (!found.has(next)) { found.add(next); queue.push(next) }
   }
  }
  return found
 }

 // 从成果实验出发：前序沿传承与复验回溯，转折只取指向路径的那一步，复验与衍生向后找。
 function trace(edges, seeds) {
  const core = new Set(seeds)
  const path = closure(edges, core, carries, true)
  const turns = new Set(edges.filter(e => group(e.type) === 'turn' && path.has(e.to) && !path.has(e.from)).map(e => e.from))
  const retests = new Set([...closure(edges, core, t => t === 'retest' || t === 'replicate', false)].filter(k => !path.has(k)))
  const derived = new Set([...closure(edges, core, t => group(t) === 'line', false)].filter(k => !path.has(k) && !retests.has(k)))
  const role = new Map()
  for (const k of turns) role.set(k, 'turn')
  for (const k of derived) role.set(k, 'derived')
  for (const k of retests) role.set(k, 'retest')
  for (const k of path) role.set(k, core.has(k) ? 'core' : 'prior')
  const after = k => core.has(k) || retests.has(k) || derived.has(k)
  const used = edges.filter(e => {
   if (group(e.type) === 'ref') return false
   if (path.has(e.from) && path.has(e.to)) return true
   if (group(e.type) === 'turn') return turns.has(e.from) && path.has(e.to)
   return after(e.from) && (retests.has(e.to) || derived.has(e.to))
  })
  return { core, path, turns, retests, derived, role, edges: used }
 }

 // 成果以算法地图的节点状态为准。成果实验是给出两项全部提高读数的批次，重复读数不另算。
 // “值得继续”只看两条登记事实：还停在初步有效，并且目录写了后续动作或挂着 P0/P1 假设。
 function achievements(catalog, entries, known) {
  const rank = { stable: 0, early: 1 }
  return catalog.nodes.flatMap(node => {
   const entry = entries[node.id]
   if (!entry || !Object.hasOwn(rank, entry.status)) return []
   const core = [...new Set(entry.primary.filter(o => o.verdict === 'pos' && !o.duplicateOf).map(o => o.batch))].filter(k => known.has(k))
   if (!core.length) return []
   const open = catalog.hypotheses.filter(h => /^P[01]$/.test(h.priority) && h.links.includes(node.id))
   const potential = entry.status === 'early' && !!(node.next?.length || open.length)
   return [{ id: node.id, name: node.name, status: entry.status, core, potential, next: node.next ?? [], open }]
  }).sort((a, b) => rank[a.status] - rank[b.status] || b.potential - a.potential)
 }

 // 连线价值只看它是否位于某条成果路径的传承链上，不代表沿途实验单独有效。
 function values(edges, list) {
  const value = new Map()
  for (const item of [...list].sort(a => a.status === 'stable' ? 1 : -1)) {
   const { path } = trace(edges, item.core)
   for (const e of edges) if (carries(e.type) && path.has(e.from) && path.has(e.to)) value.set(e, item.status)
  }
  return value
 }

 // 早期批次自身的结论：按算法地图里归一过方向的配对读数归纳。
 function verdict(readings) {
  const set = new Set(readings.map(o => o.verdict).filter(v => v !== 'incomplete'))
  if (!set.size) return 'unknown'
  return set.size === 1 && set.has('pos') ? 'support' : set.size === 1 && set.has('neg') ? 'exclude' : 'insufficient'
 }

 const plain = text => String(text).replace(/\[([^\]]*)\]\([^)]*\)/g, '$1').replace(/\*\*/g, '')
 return { types, group, carries, views, trace, achievements, values, verdict, plain }
})()
// </lineage-core>
const evoStatus = {
 support: ['支持假设', 'stable'], exclude: ['排除假设', 'negative'], insufficient: ['证据不足', 'mixed'],
 running: ['在途或待核验', 'active'], stopped: ['技术中止', 'untried'], technical: ['技术失败', 'untried'],
 unknown: ['未核齐证据', 'coded'], pending: ['待复验', 'coded']
}
// 早期批次常常一次做多组对照，单独用一套说法，不冒充整轮假设结论。
const evoEarlyStatus = { support: ['对照支持', 'stable'], exclude: ['对照否定', 'negative'], insufficient: ['对照不一', 'mixed'], unknown: ['无配对记录', 'coded'] }
const evoRole = { core: '成果实验', prior: '前序', turn: '关键转折', retest: '后续复验', derived: '衍生研究' }
const evoState = { view: 'all', focus: null, selected: '' }
const evoBadge = n => (n.early ? evoEarlyStatus : evoStatus)[n.status]
const evoStatusChip = n => `<span class="am-status st-${evoBadge(n)[1]}">${evoBadge(n)[0]}</span>`
const evoNo = n => String(n).padStart(2, '0')
const evoName = n => n.early ? 'B' + evoNo(n.early) : (n.external ? 'V' : 'R') + n.r.number + ' ' + n.r.tag
const evoHeading = n => n.early ? B[n.early].title : n.r.title

function trailRounds() {
 return healthData().concat(healthWindowSeries()).flat().map(r => {
  const status = r.stop ? 'stopped' : !r.complete ? 'running' : r.conclusion?.status ?? 'unknown'
  const external = !!r.window && r.scope.dataset !== 'Yambda 5B'
  const lane = external ? 'external' : r.direction === researchHealth.unknown ? 'base' : r.direction
  return { r, key: r.key, status, lane, external }
 }).sort((x, y) => x.external - y.external || x.r.number - y.r.number)
}

function trailIndex(rounds = trailRounds()) {
 amDerive()
 const byBatch = new Map()
 // 同一节点的多种对应只留最强的一种：主证据 > 对照参考 > 仅按实验臂。
 const rank = { evidence: 3, context: 2, design: 1 }
 const put = (key, id, basis) => {
  if (!key) return
  if (!byBatch.has(key)) byBatch.set(key, new Map())
  const got = byBatch.get(key)
  if (!(rank[got.get(id)] >= rank[basis])) got.set(id, basis)
 }
 for (const node of algorithmCatalog.nodes) {
  const entry = amEntry(node.id)
  for (const [list, basis] of [[entry.primary, 'evidence'], [entry.context, 'context']])
   for (const o of list) { put(o.batch, node.id, basis); put(o.against, node.id, basis) }
 }
 // 停发、在途和排除计分的批次没有可采信读数，只按实验臂指出关联节点，不改变节点颜色。
 const designs = new Map(rounds.map(n => [n.key, n.r.arms]))
 for (const b of monitorData?.batches.map((_, i) => systemCatalog.studies[i]) ?? [])
  if (!designs.has(b.key)) designs.set(b.key, windowPlan(b).design.map(([arm]) => arm))
 for (const [key, arms] of designs) {
  if (byBatch.has(key)) continue
  for (const node of algorithmCatalog.nodes)
   if ((node.evidence ?? []).some(e => e.type === 'contrast' && arms.includes(e.candidate))) put(key, node.id, 'design')
 }
 return byBatch
}

const trailBasis = { design: '按实验臂', context: '对照' }
function trailChips(links) {
 if (!links?.size) return '<p class="evo-none">算法地图还没有登记与这一批对应的节点。</p>'
 return `<div class="am-chips">${[...links].sort(([x], [y]) => x.localeCompare(y)).map(([id, basis]) => {
  const status = amEntry(id).status
  return `<a class="am-chip st-${status}" href="#algorithm-map/${safe(id)}" title="${safe(amLabel(status))}">` +
   `<i aria-hidden="true">${amGlyph[status]}</i>${safe(algorithmIndex[id].item.name)}${trailBasis[basis] ? `<small>${trailBasis[basis]}</small>` : ''}</a>`
 }).join('')}</div>`
}

// 引用、对照复用和技术续跑由研究登记自动识别。它们只说明两轮之间有往来，不算算法演进。
function evoRefs(rounds) {
 const known = new Set(rounds.map(n => n.key)), found = new Map()
 const rank = { cite: 1, reuse: 2, retry: 3 }
 const add = (from, to, type) => {
  const key = from + '>' + to
  if (known.has(from) && known.has(to) && !(rank[found.get(key)?.type] >= rank[type])) found.set(key, { from, to, type })
 }
 for (const n of rounds) {
  for (const p of n.r.note?.previous ?? []) add(p, n.key, 'cite')
  for (const item of Object.values(n.r.note?.repeat ?? {})) add(item.source, n.key, 'reuse')
  const spec = n.r.window
  if (!spec) continue
  for (const p of new Set((spec.memory?.use ?? []).map(u => u[0]))) add(p, n.key, 'reuse')
  if (Object.hasOwn(spec, 'after_failure'))
   add(systemCatalog.studies[systemCatalog.studies.indexOf(spec) - 1]?.key, n.key, 'retry')
 }
 return [...found.values()]
}

function trailEarly() {
 const seen = new Map()
 for (const node of algorithmCatalog.nodes)
  for (const o of amEntry(node.id).primary) {
   if (o.source !== 'early') continue
   if (!seen.has(o.batch)) seen.set(o.batch, new Map())
   seen.get(o.batch).set(o.signature + o.verdict, o)
  }
 return lineageCatalog.lanes.flatMap(lane => lane.batches.filter(n => Object.hasOwn(B, n)).map(n => {
  const key = 'early:' + n, readings = [...(seen.get(key)?.values() ?? [])]
  return { key, early: n, lane: 'early-' + lane.key, readings, status: lineageCore.verdict(readings) }
 }))
}

// 早期探索的引句来自研究摘录。当前快照里找不到原句，这条关系就不画也不进路径。
const evoText = value => Array.isArray(value) ? value.join('\n') : String(value ?? '')
const evoQuoteHolds = item => 'file' in item ||
 evoText('batch' in item ? B[item.batch]?.[item.field] : Q[item.question]?.[item.field]).includes(item.quote)

function trailGraph() {
 const rounds = trailRounds(), index = trailIndex(rounds), early = trailEarly(), nodes = [...early, ...rounds]
 const byKey = new Map(nodes.map(n => [n.key, n])), order = new Map(nodes.map((n, i) => [n.key, n.early ?? 100 + i]))
 const evolved = lineageCatalog.edges.filter(e => byKey.has(e.from) && byKey.has(e.to) && e.evidence.every(evoQuoteHolds))
 const paired = new Set(evolved.map(e => e.from + '>' + e.to))
 const edges = [...evolved, ...evoRefs(rounds).filter(e => !paired.has(e.from + '>' + e.to))]
 const list = lineageCore.achievements(algorithmCatalog, algorithmResult.byId, byKey)
 return { rounds, early, nodes, byKey, order, index, evolved, edges, list, values: lineageCore.values(evolved, list) }
}

const evoTitle = n => n.early ? '早期 ' + evoName(n) + ' · ' + B[n.early].title
 : (n.external ? 'VK-LSVD 第 ' : '第 ') + n.r.number + ' 轮 · ' + n.r.tag + ' · ' + n.r.title
const evoSorted = (g, keys) => [...keys].sort((p, q) => g.order.get(p) - g.order.get(q)).map(k => g.byKey.get(k))
// 当前研究路径：在途轮次和最新登记的一轮。
function evoCurrent(g) {
 const main = g.rounds.filter(n => !n.external)
 return [...new Set([...main.filter(n => n.status === 'running'), main.at(-1)])].map(n => n.key)
}

// 决定哪些节点和连线保持明亮；返回 null 表示全部照常。
function evoLight(g) {
 const f = evoState.focus
 if (f?.type === 'status') return { nodes: new Set(g.rounds.filter(n => n.status === f.key).map(n => n.key)) }
 if (f?.type === 'algorithm') return { nodes: new Set(g.nodes.filter(n => g.index.get(n.key)?.has(f.key)).map(n => n.key)) }
 if (f?.type === 'node' || f?.type === 'path') {
  const seeds = f.type === 'node' ? [f.key] : g.list.find(x => x.id === f.key)?.core
  if (!seeds) return null
  const t = lineageCore.trace(g.evolved, seeds)
  return { nodes: new Set(t.role.keys()), edges: new Set(t.edges), role: t.role }
 }
 if (evoState.view === 'all') return null
 if (evoState.view === 'turns') {
  const turns = g.evolved.filter(e => e.type === 'pivot')
  return { nodes: new Set(turns.flatMap(e => [e.from, e.to])), edges: new Set(turns) }
 }
 const sets = evoState.view === 'current' ? [evoCurrent(g)]
  : g.list.filter(x => evoState.view !== 'potential' || x.potential).map(x => x.core)
 // 总览只亮前序、转折和复验。衍生研究点开单条路径再看。
 const nodes = new Set()
 for (const seeds of sets) {
  const t = lineageCore.trace(g.evolved, seeds)
  for (const k of [...t.path, ...t.turns, ...t.retests]) nodes.add(k)
 }
 return { nodes, edges: new Set(g.evolved.filter(e => nodes.has(e.from) && nodes.has(e.to))) }
}

function evoGraph(g, light) {
 const col = 38, left = 84, row = 58, earlyRow = 50, earlyTop = 6
 const rounds = g.rounds, main = rounds.filter(n => !n.external)
 const last = Math.max(1, ...main.map(n => n.r.number))
 const earlyLanes = g.early.length ? lineageCatalog.lanes : []
 const slots = Math.max(1, ...earlyLanes.flatMap(l => l.batches))
 const top = earlyTop + earlyLanes.length * earlyRow + 22
 const lanes = [['base', '结构基础'], ...branchFamilies.map(([k, t]) => [k, t]), ['external', 'VK-LSVD']]
  .filter(([k]) => rounds.some(n => n.lane === k))
 const laneY = Object.fromEntries([...earlyLanes.map((l, i) => ['early-' + l.key, earlyTop + i * earlyRow + earlyRow / 2]),
  ...lanes.map(([k], i) => [k, top + i * row + row / 2])])
 const width = left + col * last + 6
 // 早期批次按批次号均匀铺开；另一数据集单独编号，横向位置按核对时间插在同期轮次之间。
 const x = n => n.early ? left + (width - left - 6) * (n.early - .5) / slots
  : n.external ? left + col * main.filter(m => Date.parse(m.r.date) <= Date.parse(n.r.date)).length
  : left + col * (n.r.number - .5)
 const at = Object.fromEntries(g.nodes.map(n => [n.key, [x(n), laneY[n.lane]]]))
 const bars = top + lanes.length * row + 4, height = bars + 52
 const bands = []
 for (const n of main) {
  const v = n.r.scope.contract
  if (bands.at(-1)?.[0] === v) bands.at(-1)[2] = x(n)
  else bands.push([v, x(n), x(n)])
 }
 const lane = (kind, title, y, h) => `<g class="evo-lane rh-${kind}">` +
  `<rect class="evo-band" x="0" y="${y + 2}" width="${width}" height="${h - 4}" rx="9"/>` +
  `<rect class="evo-mark" x="0" y="${y + 13}" width="3" height="${h - 26}"/>` +
  `<text x="11" y="${y + h / 2 + 4}">${safe(title)}</text></g>`
 const grid = earlyLanes.map((l, i) => lane('unclassified', l.title, earlyTop + i * earlyRow, earlyRow)).join('') +
  lanes.map(([k, title], i) => lane(k === 'base' || k === 'external' ? 'unclassified' : k, title, top + i * row, row)).join('')
 const versions = bands.map(([v, a, b]) => `<g class="evo-version"><path d="M${a - 13} ${top - 4}H${b + 13}"/><text x="${(a + b) / 2}" y="${top - 9}">${safe(b - a > 20 ? '契约 ' + v : v)}</text></g>`).join('')

 const pairs = new Map()
 for (const e of g.edges) {
  const key = e.from + '>' + e.to
  if (!pairs.has(key)) pairs.set(key, [])
  pairs.get(key).push(e)
 }
 const weight = { line: 3, check: 2, turn: 1, ref: 0 }
 const drawn = [...pairs.values()].map(list => {
  list.sort((p, q) => weight[lineageCore.group(q.type)] - weight[lineageCore.group(p.type)])
  const e = list[0], group = lineageCore.group(e.type)
  const value = ['stable', 'early'].find(v => list.some(x => g.values.get(x) === v)) ?? ''
  const off = !light ? false : light.edges ? !list.some(x => light.edges.has(x)) : !(light.nodes.has(e.from) && light.nodes.has(e.to))
  const [x1, y1] = at[e.from], [x2, y2] = at[e.to]
  const dx = Math.max(14, Math.abs(x2 - x1) / 2)
  const lift = y1 === y2 && Math.abs(x2 - x1) > 70 ? -24 : 0
  const title = list.map(x => lineageCore.types[x.type][0] + (x.mechanism ? '：' + x.mechanism : '')).join('；')
  return [(value === 'stable' ? 20 : value ? 10 : 0) + weight[group], `<path class="evo-edge evo-g-${group} evo-t-${e.type}${value ? ' evo-v-' + value : ''}${off ? ' evo-off' : ''}" ` +
   `data-from="${safe(e.from)}" data-to="${safe(e.to)}" data-types="${list.map(x => x.type).join(' ')}" d="M${x1} ${y1}C${x1 + dx} ${y1 + lift} ${x2 - dx} ${y2 + lift} ${x2} ${y2}"><title>${safe(title)}</title></path>`]
 }).sort((p, q) => p[0] - q[0]).map(x => x[1]).join('')

 // 另一数据集的卡时在节点详情里看。柱图只排 Yambda 轮次，免得两根柱叠在一起。
 const peak = Math.max(1e-9, ...main.map(n => n.r.cost).filter(Number.isFinite))
 const cost = main.map(n => {
  if (!Number.isFinite(n.r.cost)) return ''
  const h = Math.max(2, 32 * n.r.cost / peak)
  return `<rect class="evo-cost" data-cost="${safe(n.key)}" x="${x(n) - 7}" y="${bars + 40 - h}" width="14" height="${h}" rx="2"><title>${safe(evoTitle(n))} · ${hoursText(n.r.cost)}</title></rect>`
 }).join('')
 const dots = g.nodes.map(n => {
  const [cx, cy] = at[n.key], [label, tone] = evoBadge(n)
  const role = light?.role?.get(n.key)
  const cls = ['evo-node', 'st-' + tone, 'evo-is-' + n.status, n.early ? 'evo-b' : '', role ? 'evo-r-' + role : '',
   light && !light.nodes.has(n.key) ? 'evo-off' : '', evoState.selected === n.key ? 'evo-on' : ''].filter(Boolean).join(' ')
  const tag = String(n.early ? '' : n.r.tag)
  const box = n.early
   ? `<rect x="${cx - 9}" y="${cy - 9}" width="18" height="18" rx="3" transform="rotate(45 ${cx} ${cy})"/><text class="evo-no" x="${cx}" y="${cy + 3.5}">${n.early}</text>`
   : `<rect x="${cx - 13}" y="${cy - 13}" width="26" height="26" rx="${n.r.window ? 6 : 13}"/><text class="evo-no" x="${cx}" y="${cy + 4}">${n.external ? 'V' + n.r.number : n.r.number}</text>` +
     `<text class="evo-tag" x="${cx}" y="${cy + 24}">${safe(tag.length > 5 ? tag.slice(0, 4) + '…' : tag)}</text>`
  const full = evoTitle(n) + ' · ' + label + (role ? ' · ' + evoRole[role] : '')
  return `<a class="${cls}" href="#routes/evolution/${safe(n.key)}" data-evo="${safe(n.key)}" data-status="${n.early ? 'early-' : ''}${n.status}" aria-label="${safe(full)}">` +
   `<title>${safe(full)}</title>${box}</a>`
 }).join('')
 return `<svg class="evo-svg" viewBox="0 0 ${width} ${height}" data-width="${width}" role="group" aria-label="研究路径与演进图">` +
  `${grid}${versions}<g class="evo-edges">${drawn}</g>${dots}<text class="evo-axis" x="11" y="${bars + 34}">结算卡时</text>${cost}</svg>`
}

const evoJump = (n, text) => `<a href="#routes/evolution/${safe(n.key)}" data-evo="${safe(n.key)}">${safe(text ?? evoName(n))}</a>`

function evoQuote(item) {
 const source = 'file' in item ? amFile(item.file, item.file.split('/').pop())
  : 'batch' in item ? a('decisions/' + item.batch, 'B' + evoNo(item.batch) + ' 批次记录')
  : a('question/' + item.question, item.question + ' 研究问题')
 return `<blockquote>${safe(lineageCore.plain(item.quote))}</blockquote><cite>${source}</cite>`
}
// 一条关系的说明和依据。引用、复用和续跑来自研究登记，没有原句可引。
function evoRelation(g, e, other) {
 const [label, group] = lineageCore.types[e.type]
 const proof = e.evidence ? `<details class="evo-proof"><summary>原文依据</summary>${e.evidence.map(evoQuote).join('')}</details>`
  : '<small class="evo-weak">研究登记自动识别，不代表算法演进</small>'
 return `<li><span class="evo-kind evo-k-${group}">${label}</span> ${evoJump(g.byKey.get(e[other]))} ${safe(evoHeading(g.byKey.get(e[other])))}` +
  `${e.mechanism ? `<em class="am-tag">${safe(e.mechanism)}</em>` : ''}${proof}</li>`
}

// 一轮研究的因果链。只用登记的问题、命题、决策、关系和本页已核验读数；没有记录的环节写明缺失，不补编因果。
function missionChain(n, g) {
 const r = n.r, tags = healthLabels(r)
 const followup = r.window ? null : lookupRound(n.key)
 const mechanism = r.window ? windowMechanism(r.window) : null
 const missing = '<p class="am-none">登记里没有记录。</p>'
 const tag = arm => safe(tags[arm] ?? arm)
 const related = (side, other) => g.edges.filter(e => e[side] === n.key).map(e => evoRelation(g, e, other)).join('')
 const before = related('to', 'from'), after = related('from', 'to')
 const why = [followup?.prior, mechanism?.intro].filter(Boolean).map(x => `<p>${safe(x)}</p>`).join('') +
  (before ? `<p>依据的前序研究：</p><ul class="evo-rels">${before}</ul>` : '<p class="am-none">没有记录到前序研究。</p>')
 const pairs = r.note?.test ?? []
 const design = r.window ? windowPlan(r.window).design : ({ pilot: pilotDesign, bridge: bridgeDesign, grouping: groupingDesign })[n.key] ?? followup?.design
 // 实验臂设计第三项是登记的机制说明。五窗轮次另有整轮摘要。
 const text = design?.find(([arm]) => arm === r.primary)?.[2]
 const change = [mechanism?.method, followup?.summary].filter(Boolean).map(x => `<p>${safe(x)}</p>`).join('') +
  (text ? `<p>主候选 <b>${tag(r.primary)}</b>：${safe(text)}</p>` : '')
 const controls = pairs.length
  ? `<p>${pairs.map(([x, y]) => tag(x) + ' 对 ' + tag(y)).join('、')}</p>${mechanism?.controls ? `<p>对照设置：${safe(mechanism.controls)}</p>` : ''}`
  : missing
 const readings = pairs.map(([x, y]) => [x, y, researchHealth.differences(r, x, y)])
 const verdict = d => !d ? ['缺读数', 'coded'] : d.positive ? ['支持该比较', 'stable'] : d.negative ? ['否定该比较', 'negative'] : ['未确立', 'mixed']
 const result = r.stop ? '<p>批次技术中止，没有可采信的读数，不计入科研成果。</p>'
  : r.window?.exclusion ? '<p>该批次排除计分，读数不进入结论。</p>'
  : readings.some(x => x[2])
   ? `<div class="am-scroll"><table class="evo-result"><tr><th>主候选对基线</th><th>ΔAUC</th><th>ΔAP</th><th>三种子</th></tr>${readings.map(([x, y, d]) => {
     const [label, tone] = verdict(d)
     return `<tr><td>${tag(x)} 对 ${tag(y)}</td><td>${d ? signed(d.auc) : '缺'}</td><td>${d ? signed(d.ap) : '缺'}</td><td><span class="am-status st-${tone}">${label}</span></td></tr>`
    }).join('')}</table></div><p class="am-none">训练内留出，三种子均值；“支持”须六项读数全部提高。</p>`
   : '<p class="am-none">还没有整批核验的读数。</p>'
 const [label, tone] = evoStatus[n.status]
 const conclusion = `<p><span class="am-status st-${tone}">${label}</span></p>` +
  (r.decision ? `<p>${safe(r.decision)}</p>` : r.stop ? '<p>费用保留，不计模型结论。</p>' : '<p class="am-none">还没有已核对的决策记录。</p>')
 const action = r.note?.reviewed && r.decision ? healthAction[r.note.action] : null
 const next = (action ? `<p>登记的行动：<b>${action}</b></p>` : '<p class="am-none">没有登记下一轮行动。</p>') +
  (after ? `<p>后续研究：</p><ul class="evo-rels">${after}</ul>` : '<p class="am-none">还没有后续研究引用本轮。</p>')
 const step = (title, body) => `<li><h4>${title}</h4>${body}</li>`
 return '<ol class="evo-chain">' +
  step('研究问题', r.question ? `<p>${safe(r.question)}</p>` : missing) +
  step('为什么做', why) +
  step('提出假设', pairs.length ? `<p>${safe(healthTest(r))}：主候选对每个基线三个种子的 AUC、AP 都要提高。</p>` : missing) +
  step('算法改进', change || missing) +
  step('对照实验', controls) +
  step('实验结果', result) +
  step('科研结论', conclusion) +
  step('下一轮决策', next) + '</ol>'
}

// 节点所在的成果路径和它在其中的角色。
function evoMemberships(g, key) {
 const rows = g.list.flatMap(x => {
  const role = lineageCore.trace(g.evolved, x.core).role.get(key)
  return role ? [`<li><a href="#routes/path/${safe(x.id)}" data-evo-path="${safe(x.id)}">${safe(x.name)}</a> ${amStatusBadge(x.status)}<small>${evoRole[role]}</small></li>`] : []
 })
 return rows.length ? `<ul class="evo-member">${rows.join('')}</ul><p class="am-none">路径成果不代表本实验单独有效，本实验结论见上方状态。</p>`
  : '<p class="am-none">还没有通向已确认成果的路径经过这里。</p>'
}

function evoEarlyPanel(n, g) {
 const b = B[n.early]
 const related = (side, other) => g.edges.filter(e => e[side] === n.key).map(e => evoRelation(g, e, other)).join('')
 const before = related('to', 'from'), after = related('from', 'to')
 const design = Array.isArray(b.design) ? b.design : b.design ? [b.design] : []
 const block = (title, body) => `<h4>${title}</h4>${body || '<p class="am-none">登记里没有记录。</p>'}`
 return `<header><div><small>早期探索 · 神经网络模型 · 只公开方向</small><h3>${safe(evoTitle(n))}</h3></div>${evoStatusChip(n)}</header>` +
  `<div class="evo-cols"><section>` +
  block('登记的改动', design.length ? `<ul>${design.map(x => `<li>${safe(x)}</li>`).join('')}</ul>` : '') +
  block('登记时的说明', b.explanation ? `<p>${safe(b.explanation)}</p>` : '') +
  block('批次结论', b.reading ? `<p>${safe(b.reading)}</p>` : '') +
  block('依据的前序研究', before ? `<ul class="evo-rels">${before}</ul>` : '') +
  block('后续研究', after ? `<ul class="evo-rels">${after}</ul>` : '') +
  `</section><section class="evo-side"><h4>记录与证据</h4><div class="links">${a('decisions/' + n.early, '决策回放')}${a('timeline/' + n.early, '实验记录')}</div>` +
  `<h4>所在研究路径</h4>${evoMemberships(g, n.key)}<h4>关联算法节点</h4>${trailChips(g.index.get(n.key))}</section></div>`
}

function evoPanel(g, key) {
 const n = g.byKey.get(key)
 if (!n) return '<p class="evo-none">点选图中的节点查看假设、记录和关联的算法节点。</p>'
 if (n.early) return evoEarlyPanel(n, g)
 const r = n.r
 const lane = n.lane === 'base' ? '结构基础' : n.external ? familyName(r.direction) + ' · VK-LSVD' : familyName(r.direction)
 return `<header><div><small>${safe(lane)} · ${safe(healthScopeLabel(r))} · ${hoursText(r.cost)}</small>` +
  `<h3>${safe(evoTitle(n))}</h3></div>${evoStatusChip(n)}</header>` +
  `<div class="evo-cols">${missionChain(n, g)}` +
  `<section class="evo-side"><h4>记录与证据</h4><div class="links">${healthLink(r, 'pwm', '假设与方案')}${healthLink(r, 'timeline', '实验记录')}${healthLink(r, 'decisions', '决策回放')}${a('research-health/' + r.scope.id + '/all', '评测范围')}</div>` +
  `<h4>所在研究路径</h4>${evoMemberships(g, key)}<h4>关联算法节点</h4>${trailChips(g.index.get(key))}</section></div>`
}

// 路径起点和成果实验各自要回答的问题，照登记抄录。
function evoQuestion(g, n, observations) {
 if (n.early) {
  const group = Q[observations.find(o => o.batch === n.key)?.q]
  return `<p>${evoJump(n)} ${safe(group?.title ?? B[n.early].title)}</p>${B[n.early].explanation ? `<p class="am-none">登记时的说明：${safe(B[n.early].explanation)}</p>` : ''}`
 }
 return `<p>${evoJump(n)} ${safe(n.r.question || n.r.title)}</p>${n.r.note?.test?.length ? `<p class="am-none">登记的判断标准：${safe(healthTest(n.r))}，主候选对每个基线三个种子的 AUC、AP 都要提高。</p>` : ''}`
}

function evoSummary(g, item) {
 const t = lineageCore.trace(g.evolved, item.core)
 const node = algorithmIndex[item.id].item, entry = amEntry(item.id)
 const core = evoSorted(g, t.core), path = evoSorted(g, t.path), steps = evoSorted(g, new Set([...t.path, ...t.turns]))
 const block = (title, body) => `<section><h4>${title}</h4>${body || '<p class="am-none">没有登记。</p>'}</section>`
 const step = n => {
  const into = t.edges.filter(e => e.to === n.key && t.role.has(e.from))
  return `<li class="evo-r-${t.role.get(n.key)}"><div>${evoJump(n)} <b>${safe(evoHeading(n))}</b>${evoStatusChip(n)}<small>${evoRole[t.role.get(n.key)]}</small></div>` +
   (into.length ? `<ul class="evo-rels">${into.map(e => evoRelation(g, e, 'from')).join('')}</ul>` : '') + '</li>'
 }
 // 同一机制的几步传递合成一条，写全每一步。
 const carried = new Map()
 for (const e of t.edges) {
  if (lineageCore.group(e.type) !== 'line' || !t.path.has(e.to)) continue
  const key = e.type + ' ' + e.mechanism
  if (!carried.has(key)) carried.set(key, [])
  carried.get(key).push(e)
 }
 const mechanisms = [...carried.values()].map(list => `<li><span class="evo-kind evo-k-line">${lineageCore.types[list[0].type][0]}</span> ${safe(list[0].mechanism)} ` +
  `<small>${list.map(e => `${evoJump(g.byKey.get(e.from))} → ${evoJump(g.byKey.get(e.to))}`).join('；')}</small></li>`)
 // 后续研究连同当时登记的结论一起列出，没胜出的尝试不能只剩一个编号。
 const brief = n => {
  const said = n.early ? B[n.early].reading : n.r.decision
  return `<li>${evoJump(n)} ${safe(evoHeading(n))} ${evoStatusChip(n)}${said ? `<small class="evo-weak">${safe(said)}</small>` : ''}</li>`
 }
 const later = [['后续复验', evoSorted(g, t.retests)], ['衍生研究', evoSorted(g, t.derived)]]
  .filter(([, list]) => list.length).map(([title, list]) => `<p>${title}：</p><ul>${list.map(brief).join('')}</ul>`).join('')
 const dead = n => `<li>${evoJump(n)} ${evoStatusChip(n)} ${safe((n.early ? B[n.early].reading : n.r.decision) || (n.status === 'stopped' ? '批次技术中止，没有可采信读数。' : evoHeading(n)))}</li>`
 const failed = [...new Set([...t.turns, ...[...t.retests, ...t.derived].filter(k => g.byKey.get(k).status === 'exclude')])]
 const touched = new Set([...t.path, ...t.turns, ...t.derived])
 const refuted = algorithmCatalog.nodes.filter(x => amEntry(x.id).status === 'negative' && amEntry(x.id).primary.some(o => touched.has(o.batch)))
 const won = entry.primary.filter(o => o.verdict === 'pos' && !o.duplicateOf && t.core.has(o.batch))
 const arms = [...new Map(won.filter(o => o.cand).map(o => [o.cand + ' ' + o.ref, `<li>${code(o.cand)} 对 ${code(o.ref)}</li>`])).values()]
 const files = [...(node.code ?? []), ...(node.docs ?? [])]
 const last = core.filter(n => !n.early).at(-1)
 const action = last?.r.note?.reviewed && last.r.decision ? healthAction[last.r.note.action] : null
 const next = [...item.next.map(safe), ...item.open.map(h => a('algorithm-map/' + h.id, h.id + ' · ' + h.name, 'am-link')),
  ...(action ? [`${evoName(last)} 登记的行动：<b>${action}</b>`] : [])]
 const formal = entry.primary.some(o => o.source === 'formal')
 return `<header><div><small>研究路径摘要 · 依据真实研究记录</small><h3>${safe(item.name)}</h3></div>${amStatusBadge(item.status)}</header>` +
  `<div class="links">${a('algorithm-map/' + item.id, '在算法地图中查看 →')}${a('routes/node/' + item.id, '查看全部关联轮次 →')}${last ? healthLink(last.r, 'decisions', '决策回放 →') : a('decisions/' + core.at(-1).early, '决策回放 →')}</div>` +
  block('核心科学问题与最初假设', `<p><b>首个成果实验要回答：</b></p>${evoQuestion(g, core[0], entry.primary)}` +
   (core[0].key === path[0].key ? '' : `<p><b>这条路径从这里起步：</b></p>${evoQuestion(g, path[0], entry.primary)}`)) +
  block('演进过程与关键转折', `<ol class="evo-steps">${steps.map(step).join('')}</ol>`) +
  block('继承、改进与组合的机制', mechanisms.length ? `<ul>${mechanisms.join('')}</ul>` : '') +
  block('最终成果、关键指标与验证范围', `<p>${safe(node.summary)}</p><p>证据等级：${safe(amEvidenceLevel(node, entry))}${formal ? '' : '。尚无跨期正式判定。'}</p>${amBest(entry)}${amStability(entry)}` +
   `<details class="evo-proof"><summary>成果实验的配对读数（${won.length} 项）</summary>${won.map(amObservation).join('')}</details>`) +
  block('后续复验与衍生研究', later && later + '<p class="am-none">后续结果不追认前序实验单独有效。</p>') +
  block('已排除的分支与失败经验', (failed.length ? `<ul>${evoSorted(g, failed).map(dead).join('')}</ul>` : '') +
   (refuted.length ? `<p>沿途已有负向证据的机制：</p>${amNodeChips(refuted.map(x => x.id))}` : '')) +
  block('可复用配方与下一步', (arms.length ? `<p>胜出的实验臂与基线：</p><ul>${arms.join('')}</ul>` : '') +
   (files.length ? `<p>代码与记录：</p><ul>${files.map(p => `<li>${amFile(p)}</li>`).join('')}</ul>` : '') +
   (next.length ? `<p>下一步机会：</p><ul>${next.map(x => `<li>${x}</li>`).join('')}</ul>` : '<p class="am-none">没有登记下一步。</p>'))
}

function evoCard(g, item) {
 const t = lineageCore.trace(g.evolved, item.core)
 const on = evoState.focus?.type === 'path' && evoState.focus.key === item.id
 const names = keys => evoSorted(g, keys).map(n => n.early ? evoName(n) : 'R' + n.r.number)
 const prior = names([...t.path].filter(k => !t.core.has(k)))
 return `<button type="button" class="evo-card st-${item.status}" data-evo-path="${safe(item.id)}" aria-pressed="${on}">` +
  `<span>${amStatusBadge(item.status)}${item.potential ? '<em class="am-tag gap">值得继续</em>' : ''}</span><b>${safe(item.name)}</b>` +
  `<small>成果实验 ${safe(names(t.core).join('、'))}</small><small>${prior.length ? '前序 ' + safe(prior.join(' → ')) : '没有记录到前序'}</small></button>`
}

// 当前视图下的路径清单。
function evoList(g) {
 const view = evoState.view
 if (view === 'turns') {
  const rows = g.evolved.filter(e => e.type === 'pivot').map(e => {
   const from = g.byKey.get(e.from), to = g.byKey.get(e.to)
   return `<li>${evoJump(from)} ${evoStatusChip(from)} → ${evoJump(to)} ${safe(evoHeading(to))}<small>${safe((from.r?.decision) || lineageCore.plain(e.evidence[0].quote))}</small></li>`
  })
  return `<ul class="evo-turns">${rows.reverse().join('')}</ul>`
 }
 if (view === 'current') {
  const t = lineageCore.trace(g.evolved, evoCurrent(g))
  const steps = evoSorted(g, new Set([...t.path, ...t.turns]))
  return `<p class="evo-now">当前研究路径：${steps.map(n => evoJump(n)).join(' → ')}</p>` +
   `<p class="am-none">取在途轮次和最新登记的一轮，沿有依据的关系回溯。后续安排见${a('process', '任务计划')}。</p>`
 }
 const list = g.list.filter(x => view !== 'potential' || x.potential)
 const hint = view === 'potential' ? '<p class="am-none">“值得继续”指仍停在初步有效，并且目录登记了后续动作或挂着 P0、P1 假设。</p>' : ''
 return (list.length ? `<div class="evo-cards">${list.map(x => evoCard(g, x)).join('')}</div>` : '<p class="am-none">当前快照里没有符合条件的路径。</p>') + hint
}

function evoMarkup() {
 const g = trailGraph()
 if (!g.rounds.length) return '<p class="evo-none">当前快照里还没有可展示的研究轮次。</p>'
 if (!g.byKey.has(evoState.selected)) evoState.selected = g.rounds.filter(n => !n.external).at(-1).key
 const light = evoLight(g), f = evoState.focus
 const count = s => g.rounds.filter(n => n.status === s).length
 const filters = ['support', 'exclude', 'insufficient', 'running', 'stopped', 'unknown'].filter(count).map(s =>
  `<button type="button" data-evo-filter="${s}" aria-pressed="${f?.type === 'status' && f.key === s}"><span class="am-status st-${evoStatus[s][1]}">${evoStatus[s][0]}</span><b>${count(s)}</b></button>`).join('')
 const views = Object.entries(lineageCore.views).map(([key, label]) =>
  `<button type="button" data-evo-view="${key}" aria-pressed="${evoState.view === key}">${label}</button>`).join('')
 const stat = (value, label) => `<div><strong>${value}</strong><span>${label}</span></div>`
 const proven = s => g.list.filter(x => x.status === s).length
 const picked = f?.type === 'path' ? g.list.find(x => x.id === f.key) : null
 let banner = ''
 if (f?.type === 'algorithm') {
  const rounds = g.rounds.filter(n => light.nodes.has(n.key)).length
  banner = `<p class="evo-banner"><span>正在查看算法节点 <b>${safe(algorithmIndex[f.key].item.name)}</b>：出现在 ${rounds} 个研究轮次${g.index.get('formal')?.has(f.key) ? '和跨期验证' : ''}中。</span>` +
   `${g.list.some(x => x.id === f.key) ? a('routes/path/' + f.key, '查看研究路径') : ''}${a('algorithm-map/' + f.key, '回到算法地图')}${a('routes/graph', '清除定位')}</p>`
 } else if (f?.type === 'node' || picked) {
  const name = picked ? picked.name : evoTitle(g.byKey.get(f.key))
  banner = `<p class="evo-banner"><span>正在高亮 <b>${safe(name)}</b> 的前序、转折、复验与衍生，其余淡化。</span>${picked ? '<button type="button" data-evo-summary>看路径摘要</button>' : ''}<button type="button" data-evo-clear>清除高亮</button></p>`
 }
 return `<section class="evo" aria-label="研究演进">
  <div class="evo-stats">${stat(proven('stable'), '稳定成果路径')}${stat(proven('early'), `初步成果路径，${g.list.filter(x => x.potential).length} 条值得继续`)}${stat(g.evolved.filter(e => e.type === 'pivot').length, '次失败转向')}${stat(g.evolved.length, '条有原文依据的演进关系')}</div>
  <div class="evo-views" role="group" aria-label="研究路径筛选">${views}</div>
  <div class="evo-list-box">${evoList(g)}</div>
  ${banner}
  <div class="evo-tools" role="group" aria-label="按轮次结论筛选">${filters}</div>
  <div class="evo-scroll" tabindex="0" role="region" aria-label="演进图，可横向滚动">${evoGraph(g, light)}</div>
  <p class="evo-legend"><b>节点颜色是实验自身结论</b><span><i class="evo-round"></i>五窗轮次</span><span><i class="evo-window"></i>独立窗口批次</span><span><i class="evo-diamond"></i>早期批次</span></p>
  <p class="evo-legend"><b>连线</b><span><i class="evo-l-stable"></i>稳定成果的传承链</span><span><i class="evo-l-early"></i>初步成果的传承链</span><span><i class="evo-l-line"></i>机制继承、改进演化</span><span><i class="evo-l-combine"></i>机制组合</span><span><i class="evo-l-check"></i>消融与复验</span><span><i class="evo-l-turn"></i>失败转向</span><span><i class="evo-l-inspire"></i>假设启发</span><span><i class="evo-l-ref"></i>引用、复用、续跑（不算演进）</span></p>
  ${picked ? `<article class="paper evo-panel evo-summary" id="evo-path">${evoSummary(g, picked)}</article>` : ''}
  <article class="paper evo-panel" id="evo-panel" aria-live="polite">${evoPanel(g, evoState.selected)}</article>
  <p class="note">${a('round', '跨期验证 W23 / W27 →')}　节点颜色沿用 ${a('research-health/history', '早期科研健康度')} 的逐轮主假设结论；成果按其中支持某机制的配对读数认定，状态沿用${a('algorithm-map', '算法地图')}。两者可以不同。均为训练内留出证据，不是跨期判定，路径价值不代表沿途实验单独有效。</p>
 </section>`
}

// focus 来自地址栏：algorithm 节点定位、某个实验，或某条成果路径。
function evoSection(focus) {
 const [kind, id] = focus ?? []
 evoState.focus = null
 if (kind === 'node' && algorithmIndex[id]?.kind === 'node') evoState.focus = { type: 'algorithm', key: id }
 const g = trailGraph()
 if (kind === 'evolution' && g.byKey.has(id)) { evoState.selected = id; evoState.focus = { type: 'node', key: id } }
 if (kind === 'path' && g.list.some(x => x.id === id)) {
  evoState.focus = { type: 'path', key: id }
  evoState.selected = evoSorted(g, g.list.find(x => x.id === id).core).at(-1).key
  evoState.view = 'all'
 }
 if (evoState.focus?.type === 'algorithm') {
  const hit = g.rounds.filter(n => g.index.get(n.key)?.has(id))
  if (hit.length && !hit.some(n => n.key === evoState.selected)) evoState.selected = hit.at(-1).key
  evoState.view = 'all'
 }
 return evoMarkup()
}

// 窄屏上演进图需要横向滚动。从别处定位过来时，把目标节点滚进可见范围。
function evoReveal() {
 const card = document.querySelector('.evo-card[aria-pressed="true"]'), cards = card?.closest('.evo-cards')
 if (cards) cards.scrollTop += card.getBoundingClientRect().top - cards.getBoundingClientRect().top - 4
 const box = document.querySelector('.evo-scroll'), dot = box?.querySelector('.evo-on rect')
 if (!dot || box.scrollWidth <= box.clientWidth) return
 box.scrollLeft += dot.getBoundingClientRect().left - box.getBoundingClientRect().left - box.clientWidth * .6
}

// 就地重画演进区。保住图的横向滚动位置和键盘焦点。
function evoRender(main, hash, refocus) {
 const box = main.querySelector('.evo')
 if (!box) return
 const left = box.querySelector('.evo-scroll')?.scrollLeft ?? 0
 if (hash) { currentPath = hash; history.replaceState(null, '', '#' + hash) }
 box.outerHTML = evoMarkup()
 const scroll = main.querySelector('.evo-scroll')
 if (scroll) scroll.scrollLeft = left
 if (refocus) main.querySelector(refocus)?.focus({ preventScroll: true })
}

function evoEvents(main) {
 main.addEventListener('click', e => {
  if (e.ctrlKey || e.metaKey || e.shiftKey || !main.querySelector('.evo')) return
  const hit = e.target.closest?.('[data-evo],[data-evo-path],[data-evo-view],[data-evo-filter],[data-evo-clear],[data-evo-summary]')
  if (!hit) return
  e.preventDefault()
  if (Object.hasOwn(hit.dataset, 'evoSummary')) { $('evo-path')?.scrollIntoView({ block: 'start' }); return }
  const { evo, evoPath, evoView, evoFilter } = hit.dataset
  if (evo) {
   evoState.selected = evo
   evoState.focus = { type: 'node', key: evo }
   // 从图下方的摘要或详情里跳转时，重画后停在新节点的详情上。
   const below = hit.closest('#evo-path,#evo-panel')
   evoRender(main, 'routes/evolution/' + evo, `.evo-node[data-evo="${CSS.escape(evo)}"]`)
   if (!hit.closest('svg')) evoReveal()
   if (below) $('evo-panel')?.scrollIntoView({ block: 'start' })
   return
  }
  if (evoPath) {
   const same = evoState.focus?.type === 'path' && evoState.focus.key === evoPath
   const g = trailGraph(), item = g.list.find(x => x.id === evoPath)
   evoState.focus = same || !item ? null : { type: 'path', key: evoPath }
   if (evoState.focus) evoState.selected = evoSorted(g, item.core).at(-1).key
   const below = hit.closest('#evo-panel')
   evoRender(main, same ? 'routes/graph' : 'routes/path/' + evoPath, `[data-evo-path="${CSS.escape(evoPath)}"]`)
   evoReveal()
   if (below) $('evo-path')?.scrollIntoView({ block: 'start' })
   return
  }
  if (evoView) {
   evoState.view = evoView
   evoState.focus = null
   evoRender(main, 'routes/graph', `[data-evo-view="${evoView}"]`)
   return
  }
  if (evoFilter) {
   const same = evoState.focus?.type === 'status' && evoState.focus.key === evoFilter
   evoState.focus = same ? null : { type: 'status', key: evoFilter }
   evoRender(main, 'routes/graph', `[data-evo-filter="${evoFilter}"]`)
   return
  }
  evoState.focus = null
  evoState.view = 'all'
  evoRender(main, 'routes/graph')
 })
}

// 任务计划、实验记录、决策回放和整轮页面顶部指向对应的算法节点。
function trailKey(route, k, p) {
 if (route === 'process') return sysItem()?.spec.key ?? null
 if (route === 'round') return 'formal'
 if (route !== 'timeline' && route !== 'decisions' && route !== 'pwm') return null
 if (k === 'window-study') return p ?? null
 if (lookupRound(k)) return k
 const early = { pilot: 'pilot', yambda: 'pilot', bridge: 'bridge', grouping: 'grouping' }[k]
 if (early) return early
 if (route === 'pwm') return null
 if (k === 'round') return 'formal'
 if (k && Object.hasOwn(B, k)) return 'early:' + k
 return !k && route === 'decisions' ? 'early:20' : null
}
function trailStrip(key) {
 if (!key || !study) return ''
 const rounds = trailRounds(), links = trailIndex(rounds).get(key)
 const placed = rounds.some(n => n.key === key) || key.startsWith('early:') && Object.hasOwn(B, key.slice(6))
 if (!links && !placed) return ''
 return `<aside class="trail-strip" aria-label="关联算法节点"><div><b>关联算法节点</b>` +
  `${placed ? a('routes/evolution/' + key, '在研究路线中定位 →') : ''}</div>${trailChips(links)}</aside>`
}

// ——— 目标阶梯与当前状态（07§5、04§4）———
// 下面的阶梯与声明是 mission.json 和 rsi/goals.py 等来源的副本。改来源后运行
// python3 doc/research/mission.py 同步，勿手改。
// <mission-catalog>
const missionCatalog={"aim":"探索具有通用行为表征能力和跨任务迁移能力的 Transformer 时序预训练模型，在跨期验证与独立锁定评测中稳定超越强 GBDT 基线。","challenge":{"sentence":"每个判定期和独立锁定期均须通过，且每一期对两棵树各自的种子平均 ΔAUC 都严格大于 0.200。","threshold":0.2},"declared":"2026-12-23","focus":"G2","pretraining":{"contrasts":[["pwm_next_initialized","pwm_next_random","迁移预训练权重"],["pwm_next_full","pwm_next_random","完整预训练方案"],["pwm_next_initialized_lr","pwm_next_random_lr","迁移权重 · 微调学习率 3e-4"],["pwm_next_full_lr","pwm_next_random_lr","完整方案 · 微调学习率 3e-4"]],"name":"NEXT"},"reported":[{"batches":"训练内，第 53、55 批","declared":"2026-12-24","limit":"冻结对冻结的比较，只说明预训练表征强于随机表征；能否追平同输入强树还没有公开读数","records":[263,264],"stage":"G0","text":"冻结骨干的预训练模型在两个时间窗上都高过匹配的随机初始化"}],"source":"研究负责人指示","stage":"阶段二 · 自主算法创新与发现","stages":[{"formal":false,"key":"G0","note":"预训练模型稳定优于匹配的随机初始化对照","reference":"random_init","strict":true,"threshold":0.0},{"formal":false,"key":"G1","note":"追平同输入强树基线","reference":"tree","strict":false,"threshold":0.0},{"formal":false,"key":"G2","note":"相对同输入强树 ΔAUC ≥ 0.004","reference":"tree","strict":false,"threshold":0.004},{"formal":false,"key":"G3","note":"相对同输入强树 ΔAUC ≥ 0.010","reference":"tree","strict":false,"threshold":0.01},{"formal":false,"key":"G4","note":"相对同输入强树 ΔAUC ≥ 0.020","reference":"tree","strict":false,"threshold":0.02},{"formal":false,"key":"G5","note":"相对同输入强树 ΔAUC ≥ 0.050","reference":"tree","strict":false,"threshold":0.05},{"formal":true,"key":"final","note":"最终挑战：ΔAUC > 0.200，达成与否由正式评测体系判定","reference":"tree","strict":true,"threshold":0.2}],"vision":"面向用户行为时序 Transformer 预训练模型的 AI 驱动自主算法研究与发现平台"}
// </mission-catalog>
// 04 §4。历史快照由 doc/research/snapshots.py 从 doc/snapshots/ 抄入，不要手改。
// <snapshot-catalog>
const snapshotCatalog=[{"backfilled":true,"batches":19,"commit":"773ac66d3d3725c619e1ba0d6b65d0ab68ddb346","formed":"2026-12-20T15:58:13+00:00","id":"00000001","kind":"首个可恢复时点","last":"y9r","parts":{"algorithms":"c8c7edc17c39","experience":"dc90c80db278","strategy":"fd5f416057c5"},"recorded":"2026-12-24T07:50:27+00:00","unknown":["memory","deliveries","agent","environment"]},{"backfilled":true,"batches":28,"commit":"781204a8a3250159085d12b321ef8f286130f33a","formed":"2026-12-21T15:54:18+00:00","id":"00000002","kind":"策略变化","last":"y15","parts":{"algorithms":"4bc3a0cb4463","experience":"e159c11ae08f","strategy":"562ea663e7c4"},"recorded":"2026-12-24T07:50:27+00:00","unknown":["memory","deliveries","agent","environment"]},{"backfilled":true,"batches":31,"commit":"8781fb15e6e6cf454c5218bc708d651333f7a483","formed":"2026-12-22T15:41:03+00:00","id":"00000003","kind":"策略变化","last":"y11lr","parts":{"algorithms":"91d204426fe7","experience":"240ea7ddd26a","strategy":"daa219e1aeb7"},"recorded":"2026-12-24T07:50:27+00:00","unknown":["memory","deliveries","agent","environment"]},{"backfilled":true,"batches":31,"commit":"fa49ccedbeb438e2079d9a8fe1aa12d0baf948cc","formed":"2026-12-23T12:34:49+00:00","id":"00000004","kind":"策略变化","last":"y11lr","parts":{"algorithms":"5c617607a8e6","experience":"4c6bed17e18f","strategy":"4e7b841a8e2a"},"recorded":"2026-12-24T07:50:27+00:00","unknown":["memory","deliveries","agent","environment"]},{"backfilled":false,"batches":31,"commit":"ecb3436b5404bdfa96f3ce2b0157ba16ceef8a14","formed":"2026-12-24T07:43:30+00:00","id":"00000005","kind":"能力基准","last":"y11lr","parts":{"algorithms":"b855e5549127","experience":"5e2a15baf403","strategy":"a8779c2e9341"},"recorded":"2026-12-24T07:50:27+00:00","unknown":["memory","deliveries","agent","environment"]}]
// </snapshot-catalog>
// <mission-core>
// 页面与测试共用。只把本页已公开的读数与 rsi/goals.py 的门槛相比，不算 AUC/AP，不作评测判定。
const missionCore = (() => {
 'use strict'
 const seeds = [17, 29, 43]
 // 强弱次序。上一档不含下一档的结论。
 const rank = { none: 0, unmet: 1, mixed: 2, observed: 3, replicated: 4 }
 const meets = (delta, stage) => !Number.isFinite(delta) ? null : stage.strict ? delta > stage.threshold : delta >= stage.threshold - 1e-12
 const mean = xs => xs.reduce((t, x) => t + x, 0) / xs.length
 // 同批同种子配对。停发、未核验、排除计分或缺种子的读数一律不用；复用同一训练只计一次。
 function paired(batches, candidate, reference) {
  const seen = new Set(), out = []
  for (const b of batches) {
   if (!b.verified || b.stop || b.excluded) continue
   const pick = arm => seeds.map(s => b.rows.find(r => r.arm === arm && r.seed === s && r.state === 'settled' &&
    Number.isFinite(r.val_auc) && Number.isFinite(r.val_ap)))
   const left = pick(candidate), right = pick(reference)
   if (!left.every(Boolean) || !right.every(Boolean)) continue
   const signature = JSON.stringify([...left, ...right].map(r => [r.val_auc, r.val_ap]))
   if (seen.has(signature)) continue
   seen.add(signature)
   const auc = left.map((r, i) => r.val_auc - right[i].val_auc), ap = left.map((r, i) => r.val_ap - right[i].val_ap)
   out.push({ batch: b.key, period: b.anchor, auc: mean(auc), ap: mean(ap),
    up: auc.filter((x, i) => x > 0 && ap[i] > 0).length, down: auc.filter((x, i) => x < 0 && ap[i] < 0).length })
  }
  return out
 }
 // 同一候选在若干批次上的读数对某级门槛的状态。至少两批、两个评测时点全部够到才算稳定复验。
 function level(readings, stage) {
  if (!readings.length) return 'none'
  const hit = readings.filter(r => meets(r.auc, stage))
  if (!hit.length) return 'unmet'
  if (hit.length < readings.length) return 'mixed'
  return new Set(hit.map(r => r.batch)).size >= 2 && new Set(hit.map(r => r.period)).size >= 2 ? 'replicated' : 'observed'
 }
 const best = list => list.reduce((x, y) => rank[y] > rank[x] ? y : x, 'none')
 // 阶梯按 rsi/goals.py 的顺序。当前攻坚取最低、尚未稳定复验的一级，不写死。
 // 只登记目标的层级（formal）最多记到“读数够到”，达成与否不在这里判。
 function ladder(stages, { schemes, trees, cross }) {
  const rows = stages.map(stage => {
   const onRandom = stage.reference === 'random_init'
   const dev = best((onRandom ? schemes : trees).map(g => level(g.readings, stage)))
   const crossRows = onRandom ? [] : cross.filter(r => stage.formal || r.factor === 'same_input')
   const indep = level(crossRows, stage)
   let status = best([dev, indep])
   if (stage.formal && rank[status] > rank.observed) status = 'observed'
   return { key: stage.key, stage, dev, indep, status, crossRows }
  })
  return { rows, current: rows.find(r => rank[r.status] < rank.replicated)?.key ?? null }
 }
 // 最近一批的运行状态。历史记录不能推成“正在运行”：快照过期记为未知。
 function batchState(run, queue, stale) {
  if (!run) return 'none'
  if (run.stop) return queue.started || queue.reserved ? 'settling' : 'blocked'
  if (run.verified) return 'idle'
  if (stale) return 'unknown'
  return queue.started ? 'running' : queue.queued + queue.reserved ? 'waiting' : 'receipt'
 }
 // 结论为什么还不能定。只列本页记录能直接看出来的缺口，不改节点状态。
 function doubts(entry, facts = {}) {
  const done = entry.primary.filter(o => !o.duplicateOf && o.verdict !== 'incomplete')
  const out = []
  if (!done.length) out.push('control')
  if (entry.counts.incomplete) out.push('seeds')
  if (done.some(o => o.verdict === 'mix')) out.push('split')
  if (new Set(done.map(o => o.verdict)).size > 1) out.push('windows')
  if (done.length && new Set(done.map(o => o.anchor)).size < 2) out.push('single')
  if (!done.some(o => o.source === 'formal')) out.push('independent')
  if (facts.stopped) out.push('technical')
  if (facts.prereg) out.push('prereg')
  return out
 }
 return { rank, meets, paired, level, ladder, batchState, doubts }
})()
// </mission-core>

const msLevelText = { none: '暂无可比读数', unmet: '未达成', mixed: '结果不一致', observed: '读数够到 · 待复验', replicated: '稳定复验' }
const msLevelTone = { none: 'untried', unmet: 'mixed', mixed: 'mixed', observed: 'early', replicated: 'stable' }
const msBadge = level => `<span class="am-status st-${msLevelTone[level]}">${msLevelText[level]}</span>`
const msStateText = {
 none: ['暂无数据', 'untried'], running: ['运行中', 'active'], waiting: ['等待领取', 'coded'], receipt: ['等待回执', 'coded'],
 settling: ['已停发 · 仍有在途记录', 'mixed'], blocked: ['已暂停 · 有阻塞', 'mixed'], idle: ['无在途实验', 'untried'], unknown: ['状态未知', 'untried']
}
const msThreshold = x => x.toFixed(3)

function missionEvidence() {
 const batches = amBatches()
 const schemes = missionCatalog.pretraining.contrasts.map(([candidate, reference, label]) =>
  ({ label, candidate, reference, readings: missionCore.paired(batches, candidate, reference) }))
 const trees = new Map()
 for (const r of homeRounds()) for (const x of r.arms ?? []) {
  if (x.arm.startsWith('joint_')) continue
  if (!trees.has(x.arm)) trees.set(x.arm, { label: x.tag, arm: x.arm, readings: [] })
  trees.get(x.arm).readings.push({ batch: r.key, period: 'yambda_5b:' + algorithmCatalog.anchor, auc: x.gain })
 }
 const judged = statusInfo?.verified && !statusInfo.stop ? statusInfo.evidence ?? [] : []
 const cross = judged.filter(r => r.factor !== 'moe').map(r => ({ batch: 'formal', period: 'yambda_5b:' + r.week,
  auc: r.mean_d_auc, factor: r.factor, week: r.week, direction: r.direction, ruling: r.verdict }))
 return { schemes, trees: [...trees.values()], cross, judged }
}
function missionState() {
 const evidence = missionEvidence(), ladder = missionCore.ladder(missionCatalog.stages, evidence)
 // 算法地图的“当前目标”与首页一致，都取登记推导出的那一级。
 if (researchBook) ladder.current = registryCore.current(researchBook, missionCatalog.stages, datasetCatalog.main)?.goal ?? null
 return { evidence, ladder, current: ladder.rows.find(r => r.key === ladder.current) }
}
// 手工写的“记录已过”只供没有登记的旧快照用。有登记后读数和状态都以登记为准。
const missionReported = key => (researchBook ? [] : missionCatalog.reported ?? []).find(r => r.stage === key) ?? null
const msRecords = r => r.records.map(n => ext(repo + '/pull/' + n, 'PR #' + n)).join(' ')
function missionProblem(row) {
 if (researchBook) return rgProblem()
 const name = missionCatalog.pretraining.name
 const record = row && missionReported(row.key)
 if (record) {
  return `记录显示${record.text}（${record.batches}），读数还没进公开快照。下一步看它能否追平同输入强树。`
 }
 if (!row) return '阶梯各级开发读数均已稳定复验。正式达成仍以评测判定为准。'
 if (row.stage.reference === 'random_init') {
  if (row.status === 'none') return name + ' 预训练还没有可比的随机初始化对照读数。'
  return row.status === 'observed' ? name + ' 预训练相对随机初始化的开发读数为正，尚待复验。'
   : name + ' 预训练尚未稳定优于匹配条件下的随机初始化。'
 }
 return row.status === 'none' ? row.key + ' 还没有可比读数。' : '尚未稳定达到 ' + row.key + '：' + row.stage.note + '。'
}
const msDirection = r => r.up === 3 ? '两项指标全部提高' : r.down === 3 ? '两项指标全部降低' : `方向不一致（${r.up} / 3 个种子两项同时提高）`
// 当前目标下读数最好的一组有效对照。“最好”只按三种子 ΔAUC 均值排，停发批次不参与。
function missionBest({ evidence, current }) {
 if (!current) return null
 const onRandom = current.stage.reference === 'random_init'
 const all = (onRandom ? evidence.schemes : evidence.trees).flatMap(g => g.readings.map(r => ({ ...r, label: g.label })))
 const top = all.reduce((x, y) => !x || y.auc > x.auc ? y : x, null)
 return top && { ...top, onRandom }
}
const msBatchPage = key => systemCatalog.studies.some(s => s.key === key) && !lookupRound(key) ? 'pwm/window-study/' + key : 'pwm/' + key
function msDev({ evidence }, row) {
 const onRandom = row.stage.reference === 'random_init'
 const groups = onRandom ? evidence.schemes : evidence.trees
 const readings = groups.flatMap(g => g.readings)
 if (!readings.length) return '尚无整批核验的对照'
 const hit = readings.filter(r => missionCore.meets(r.auc, row.stage))
 if (onRandom) {
  // 首页首屏不露数值差，只列方向；数值在对照记录里。
  const list = groups.flatMap(g => g.readings.map(r => `<li>${a(msBatchPage(r.batch), safe(g.label) + ' · ' + amAnchor(r.period))}<span>${msDirection(r)}</span></li>`)).join('')
  return `已核验对照 ${readings.length} 组，来自 ${new Set(readings.map(r => r.batch)).size} 批；够到门槛 ${hit.length} 组。<ul class="ms-pairs">${list}</ul>`
 }
 const models = groups.filter(g => g.readings.some(r => missionCore.meets(r.auc, row.stage))).length
 return `第 ${algorithmCatalog.anchor} 周训练内：${groups.length} 个状态模型配置中 ${models} 个够到门槛　` + a('pwm/baseline-guide', '强树对照 →')
}
function msIndep(row) {
 if (row.stage.reference === 'random_init') return '还没有跨期或独立锁定的预训练对照'
 if (!row.crossRows.length) return '尚无跨期读数'
 const weeks = [...new Set(row.crossRows.map(r => 'W' + r.week))].join(' / ')
 const direction = [...new Set(row.crossRows.map(r => r.direction))].join('、')
 return `${weeks} 主力模型 E：评测结论“${safe(direction)}”，读数${row.crossRows.every(r => missionCore.meets(r.auc, row.stage)) ? '够到' : '未到'}门槛　` +
  a('round', '跨期记录 →')
}
function missionHero(state) {
 const best = missionBest(state)
 const link = best?.onRandom ? a(msBatchPage(best.batch), '对照证据 →') + a('algorithm-map/d6.dist.next', '负迁移分层归因 →')
  : a('routes', '研究路线 →') + a('algorithm-map/view/focus', '相关算法节点 →')
 return `<section class="hero ms-hero"><div class="lede"><div class="eyebrow"><i></i> ${safe(missionCatalog.stage)}</div>
  <h1 class="ms-vision">${safe(missionCatalog.vision)}</h1>
  <div class="ms-core"><span>当前核心问题${nextLink("ms-next-link")}</span><strong>${safe(missionProblem(state.current))}</strong>
  <p>主任务：用户会减少收听吗？从过去的收听行为预测未来四周合格播放次数是否下降过半。</p>
  <div class="links">${link}</div></div></div>${sound()}</section>`
}
function missionRoute(state) {
 const rank = missionCore.rank
 const rows = state.ladder.rows, at = rows.findIndex(r => r.key === state.ladder.current)
 const recorded = at >= 0 && !!missionReported(rows[at].key)
 const role = (row, i) => row.stage.formal ? ['ms-long', '长期挑战'] : at < 0 || i < at ? ['ms-past', '已稳定复验']
  : i === at ? ['ms-current', recorded ? '待核对' : '当前攻坚'] : ['ms-next', recorded && i === at + 1 ? '下一关' : '后续目标']
 const title = row => row.key === 'G0' ? '预训练稳定优于匹配的随机初始化'
  : row.key === 'G1' ? '追平同输入强 GBDT'
  : row.stage.formal ? '相对两种强树基线，ΔAUC 均超过 ' + msThreshold(row.stage.threshold)
  : '相对同输入强 GBDT，ΔAUC ≥ ' + msThreshold(row.stage.threshold)
 const card = (row, i) => {
  const [cls, label] = role(row, i)
  const rule = row.stage.formal ? `判据：ΔAUC > ${msThreshold(row.stage.threshold)}，对冻结强树与同输入强树，每个判定期和独立锁定期均须通过（契约 04 §3）。` : ''
  // 公开读数还没到稳定复验、研究记录已经写明通过时，两样分开写。
  const record = rank[row.status] < rank.replicated ? missionReported(row.key) : null
  const badge = record ? '<span class="am-status st-active">记录已过 · 待核对</span>' : msBadge(row.status)
  const dev = !record ? msDev(state, row) : `<span class="ms-reported">${safe(record.text)}（${safe(record.batches)}）。${safe(record.limit)}。${msRecords(record)}</span>` +
   `<span>公开快照内的更早批次：${msLevelText[row.dev]}。</span>${msDev(state, row)}`
  return `<li class="ms-stage ${cls}"><header><b>${safe(row.stage.formal ? '最终' : row.key)}</b><em>${label}</em></header>
   <h3>${safe(title(row))}</h3>${badge}
   <dl><div><dt>开发</dt><dd>${dev}</dd></div><div><dt>独立验证</dt><dd>${msIndep(row)}</dd></div>
   <div><dt>正式达成</dt><dd>尚无${row.stage.formal ? '。' + rule : ''}</dd></div></dl></li>`
 }
 const middle = rows.map((row, i) => [row, i]).filter(([row]) => !['G0', 'G1', 'G2'].includes(row.key) && !row.stage.formal)
 const minor = middle.length ? `<li class="ms-stage ms-minor"><header><b>${safe(middle[0][0].key)}–${safe(middle.at(-1)[0].key)}</b><em>${middle.some(([, i]) => i === at) ? '当前攻坚' : '后续目标'}</em></header>
  <ul>${middle.map(([row]) => `<li><b>${safe(row.key)}</b> ΔAUC ≥ ${msThreshold(row.stage.threshold)}${msBadge(row.status)}</li>`).join('')}</ul></li>` : ''
 const main = rows.map((row, i) => ['G0', 'G1', 'G2'].includes(row.key) ? card(row, i) : '').join('')
 const long = rows.map((row, i) => row.stage.formal ? card(row, i) : '').join('')
 return `<section class="ms-route" aria-label="科研目标路线"><div class="linehead"><h2>科研目标路线</h2>${a('method', '口径与证据全文 →')}</div>
  <ol class="ms-ladder">${main}${minor}${long}</ol>
  <p class="note">「当前攻坚」取阶梯上最低、尚未稳定复验的一级，随证据移动。RSI 排实验优先级用的重点层级是 ${safe(missionCatalog.focus)}（rsi/goals.py）。“读数够到”是开发读数与门槛相比，不是评测判定。“记录已过”指研究记录写明通过而读数还没进公开快照，本页没有核对，不计入达成层级。</p></section>`
}
function missionSummary(state) {
 amDerive()
 const totals = algorithmResult.totals, batches = amBatches()
 const usable = batches.filter(b => b.verified && !b.stop && !b.excluded)
 const known = usable.length > 0
 const gaps = algorithmCatalog.nodes.filter(n => amGap(n.id)).length
 const tile = (view, value, label, tone = '') => `<a class="ms-tile ${tone}" href="#algorithm-map${view ? '/view/' + view : ''}"><strong>${known ? value : '暂无数据'}</strong><span>${label}</span></a>`
 const runs = batches.flatMap(b => b.rows.filter(r => r.state === 'settled' || r.state === 'failed'))
 const failed = runs.filter(r => r.state === 'failed' || r.exit_code).length
 const configs = batches.reduce((n, b) => n + new Set(b.rows.map(r => r.arm)).size, 0)
 const pairs = new Set(Object.values(algorithmResult.byId).flatMap(e => e.primary
  .filter(o => !o.duplicateOf && o.verdict !== 'incomplete' && o.source !== 'formal').map(o => o.signature)))
 const judged = state.evidence.judged, passed = judged.filter(r => r.verdict === '通过').length
 const won = trailRounds().filter(n => n.status === 'support').sort((x, y) => Date.parse(x.r.date) - Date.parse(y.r.date)).at(-1)
 const best = missionBest(state)
 const fact = (k, v) => `<div><dt>${k}</dt><dd>${v}</dd></div>`
 return `<section class="ms-results" aria-label="科研成果摘要"><div class="linehead"><h2>早期成果摘要</h2><span>按本页已核验快照，停发与排除批次不计</span></div>
  <div class="ms-tiles">${tile('', `${totals.explored} / ${totals.total}`, `已探索算法节点 · ${Math.round(100 * totals.explored / totals.total)}%`)}
  ${tile('stable', totals.counts.stable, '稳定有效节点', 'good')}${tile('early', totals.counts.early, '初步有效节点', 'early')}
  ${tile('negative', totals.counts.negative, '有负向证据的节点', 'bad')}${tile('gaps', gaps, '高价值研究空白', 'gap')}</div>
  ${monitorData ? '' : '<p class="note">本次快照缺少窗口批次，以上计数和下面的读数不完整。</p>'}
  <dl class="ms-facts">
  ${fact('最近一次有效科研突破', won ? a('routes/evolution/' + won.key, evoTitle(won)) + '<small>最近一轮支持预登记假设，训练内证据</small>' : '暂无记录')}
  ${fact(`早期实验里 ${safe(state.ladder.current ?? '—')} 的最好有效对照`, best
   ? a(msBatchPage(best.batch), safe(amBatchName(best.batch)) + ' · ' + safe(best.label)) + `<small>${best.onRandom ? '对匹配随机初始化：' + msDirection(best) : '对强树，开发读数'}</small>`
   : '暂无有效对照')}
  ${fact('工作量与证据（不是算法成果数）', `批次内实验配置 ${configs} 个 · ${a('system-monitor', '已结算训练 ' + runs.length + ' 次')}（失败 ${failed}） · ` +
   `${a('algorithm-map', '有效配对对照 ' + pairs.size + ' 组')} · ${a('round', judged.length ? '独立验证通过 ' + passed + ' / ' + judged.length + ' 项跨期判定' : '尚无独立验证记录')}`)}
  </dl></section>`
}
// ——— 统一登记（04§4、07§5.4）———
// 研究主机的登记投影是问题、结论、目标层级和待处理事项的唯一来源，格式见 rsi/registry_public.py。
// 线上旧快照没有这一项时，下面各处退回早期窗口实验的显示，不混用两套状态。
// <registry-core>
// 只读登记里已推导好的字段，不重算指标，不另作判定。页面与测试共用。
const registryCore = (() => {
 'use strict'
 const primary = 'drop_50'
 const noise = .004   // 看得出差别的最小量，取 rsi/goals.py 的 G2 步长。只作阅读参考。
 const order = ['missing_control', 'incomplete', 'not_reached', 'reached']
 const strength = r => order.indexOf(r.result) * 10 + (r.confirmation === '稳定复验' ? 2 : r.confirmation === '初步观察' ? 0 : r.confirmation ? 1 : 0)
 // 一级目标的最好状态：逐问题取，再取其中最强的一条。能过与证据多强分开写。
 // 不同数据集的人群和任务定义不同，层级只在同一个数据集内比较。
 function level(book, goal, dataset, task = primary) {
  const rows = book.questions.flatMap(q => q.ladder.filter(r => r.goal === goal && r.task === task && r.dataset === dataset).map(r => ({ ...r, question: q.id })))
  const best = rows.reduce((x, y) => !x || strength(y) > strength(x) ? y : x, null)
  return { goal, best, reached: rows.filter(r => r.result === 'reached'), missed: rows.filter(r => r.result === 'not_reached'),
   missing: rows.filter(r => ['missing_control', 'incomplete'].includes(r.result)), stable: rows.some(r => r.result === 'reached' && r.confirmation === '稳定复验') }
 }
 // 当前攻坚：从低到高第一级还没有稳定复验的目标。
 const current = (book, stages, dataset) => stages.filter(s => !s.formal).map(s => level(book, s.key, dataset)).find(x => !x.stable) ?? null
 const direction = effect => {
  const d = effect.deltas
  if (!d) return '逐种子未公开'
  const up = d.filter(v => v > 0).length, down = d.filter(v => v < 0).length
  return up === d.length ? '各种子均升' : down === d.length ? '各种子均降' : `${up} 升 ${down} 降`
 }
 const size = v => Math.abs(v) < noise ? 'flat' : v > 0 ? 'up' : 'down'
 // 执行 → 数据集。比较本身不带数据集，从它的设计取。
 const homes = book => new Map(book.questions.flatMap(q => (q.executions ?? []).map(x => [x.id, q.designs.find(d => d.id === x.design)?.dataset ?? null])))
 // 评测表一行：同一次执行、同一任务、同一臂，把各对照排在一起。
 function rows(book, task, main = true, dataset = null) {
  const out = new Map(), home = homes(book)
  for (const c of book.comparisons) {
   if (c.task !== task || main && !c.arm.startsWith('candidate') || dataset && home.get(c.execution) !== dataset) continue
   const key = c.execution + ' ' + c.arm
   if (!out.has(key)) out.set(key, { question: c.question, execution: c.execution, batch: c.batch, anchor: c.anchor, arm: c.arm, dataset: home.get(c.execution) ?? null, usable: true, by: {} })
   const row = out.get(key)
   row.usable &&= c.usable
   const old = row.by[c.reference]
   // 引述的读数让位给有回执的读数。
   if (!old || !c.quoted && old.quoted || c.usable && !old.usable) row.by[c.reference] = c
  }
  return [...out.values()].sort((x, y) => y.batch - x.batch || x.arm.localeCompare(y.arm))
 }
 // 最近的一条决定，跨问题比较时间。
 const latest = book => book.questions.flatMap(q => q.decisions.map(d => ({ ...d, question: q.id })))
  .sort((x, y) => Date.parse(y.at) - Date.parse(x.at) || y.id.localeCompare(x.id))[0] ?? null
 // 后来找到原始回执的批次会另登记一次执行。只有文字出处的旧登记不再计数，仍可在问题页查到。
 function runs(book) {
  const all = book.questions.flatMap(q => q.executions.map(x => ({ ...x, question: q.id, role: q.designs.find(d => d.id === x.design)?.role })))
  const proven = new Set(all.filter(x => !x.missing.includes('evidence')).map(x => x.batch))
  const halted = x => ['stopped', 'failed'].includes(x.progress)
  // 登记里两种原因共用一个字段。中止的原因不能当成重跑原因。
  return all.map(x => ({ ...x, cause: halted(x) ? null : x.cause, halt: halted(x) ? x.cause : null, superseded: x.batch !== null && x.missing.includes('evidence') && x.validity === 'incomparable' && proven.has(x.batch) }))
 }
 // 重跑：登记过原因或次数大于 1，加上身份缺失、只能按同一份设计认出的历史重复。
 function again(book) {
  const repeated = new Set(book.gaps.unexplained_repeats.flatMap(r => r.batches.slice(1)))
  return runs(book).filter(x => !x.superseded && (x.attempt > 1 || x.cause || x.rerun || repeated.has(x.batch)))
 }
 // 同一因素、候选与消融对调，是同一个比较的反方向。登记只追加不合并，页面上互相指明。
 const reverse = (book, q) => !q.change ? [] : book.questions.filter(o => o.id !== q.id && o.change?.factor === q.change.factor &&
  JSON.stringify([o.change.value, o.change.control]) === JSON.stringify([q.change.control, q.change.value]))
 const decided = q => ['support', 'oppose', 'insufficient', 'pause'].includes(q.status)
 // 科研效能。每项给分子和分母，数据不足给 null。卡时和回传时间取公开回传，按批次号对应，对不上的列出来。
 const registration = (book, q) => q.origin === 'history' ? 'history' : book.registration?.[q.id] ?? 'unknown'
 const inflight = (book, q) => (book.flying ?? []).filter(x => x.question === q.id)
 function efficiency(book, feed, now) {
  const live = runs(book).filter(x => !x.superseded && x.role === 'network')
  const returned = live.filter(x => x.validity === 'usable'), over = live.filter(x => ['closed', 'stopped', 'failed'].includes(x.progress))
  const sent = new Map((feed?.runs ?? []).filter(x => x.batch !== null).map(x => [x.batch, x]))
  const hours = list => feed && (!list.length || list.some(x => sent.has(x.batch))) ? list.reduce((n, x) => n + (sent.get(x.batch)?.hours ?? 0), 0) : null
  const designs = [...new Set(returned.map(x => x.design))]
  const short = new Set(book.questions.flatMap(q => q.missing_controls.map(m => m.design)))
  const repeats = again(book).filter(x => x.role === 'network'), factors = new Map()
  for (const x of feed?.runs ?? []) factors.set(x.factor, (factors.get(x.factor) ?? 0) + x.hours)
  const waits = book.questions.filter(q => !decided(q)).map(q => {
   const mine = live.filter(x => x.question === q.id), first = Math.min(...mine.filter(x => sent.has(x.batch)).map(x => Date.parse(sent.get(x.batch).date)))
   return { id: q.id, ready: q.undecided, days: Number.isFinite(first) ? Math.max(0, (now - first) / 864e5) : null, hours: hours(mine) }
  }).sort((x, y) => (y.days ?? -1) - (x.days ?? -1) || x.id.localeCompare(y.id))
  return {
   decided: [book.questions.filter(decided).length, book.questions.length],
   planned: [book.questions.filter(q => registration(book, q) === 'before').length, book.questions.length],
   unverified: book.questions.filter(q => registration(book, q) === 'unknown').length,
   controls: [designs.filter(d => !short.has(d)).length, designs.length],
   lost: [over.filter(x => x.progress !== 'closed').length, over.length], lostBatches: over.filter(x => x.progress !== 'closed').map(x => x.batch).sort((x, y) => x - y),
   repeats: [repeats.length, over.length], repeatHours: hours(repeats), total: feed ? feed.runs.reduce((n, x) => n + x.hours, 0) : null,
   factors: [...factors].sort((x, y) => y[1] - x[1]), waits,
   unmatched: feed ? { feed: [...sent.keys()].filter(b => !live.some(x => x.batch === b)), book: returned.filter(x => !sent.has(x.batch)).map(x => x.batch) } : null
  }
 }
 // 研究路线。登记里还没有路线的旧快照，按同一份历史归类规则临时归类，不写结论。
 function routes(book, seeds) {
  const list = book.routes ?? seeds.map((s, i) => ({ id: 'S-' + (i + 1), title: s.title, aim: s.aim, parent: s.parent && 'S-' + (seeds.findIndex(x => x.title === s.parent) + 1),
   questions: book.questions.filter(q => q.change && s.factors.includes(q.change.factor)).map(q => q.id), current: {}, verdicts: [] }))
  const under = id => list.filter(r => r.parent === id).flatMap(r => [r.id, ...under(r.id)])
  const all = list.map(r => {
   const own = new Set([r.id, ...under(r.id)]), ids = new Set(list.filter(x => own.has(x.id)).flatMap(x => x.questions))
   return { ...r, family: book.questions.filter(q => ids.has(q.id)), depth: r.parent ? 1 + (list.find(x => x.id === r.parent)?.parent ? 1 : 0) : 0 }
  })
  // 分支紧跟上级，页面按这个次序排。
  const order = parent => all.filter(r => r.parent === parent).flatMap(r => [r, ...order(r.id)])
  const placed = new Set(list.flatMap(r => r.questions))
  return { list: order(null), loose: book.questions.filter(q => !placed.has(q.id)), provisional: !book.routes }
 }
 const verdict = (route, dataset) => {
  const now = route.current[dataset], v = now && route.verdicts.find(x => x.id === now.verdict)
  return v ? { ...v, status: now.status } : null
 }
 // 演进路径。登记给出每一步从哪来（rsi/path.py），这里接上读数，从走得最远的一步往回连成路，其余收成支路。
 // 一步自己成不成立，和它在不在路上，是两件事，分开给。
 const same = (x, y) => JSON.stringify(x) === JSON.stringify(y)
 const sign = pairs => {
  const all = pairs.flatMap(c => c.auc.deltas ?? [c.auc.mean])
  return !all.length ? 'none' : all.every(v => v > 0) ? 'up' : all.every(v => v < 0) ? 'down' : 'mixed'
 }
 function stepFacts(book, n) {
  const designs = book.questions.flatMap(q => q.designs).filter(d => n.designs.includes(d.id)), recipes = designs.map(d => d.recipe)
  const ladder = goal => book.questions.flatMap(q => q.ladder).filter(r => r.goal === goal && r.task === primary && r.dataset === n.dataset && recipes.includes(r.recipe))
   .sort((x, y) => strength(y) - strength(x))[0] ?? null
  const all = runs(book).filter(x => !x.superseded && n.designs.includes(x.design)), ids = new Set(all.map(x => x.id))
  const read = (reference, arm = 'candidate') => book.comparisons.filter(c => c.usable && c.task === primary && c.reference === reference && ids.has(c.execution) && c.arm.replace(/-[^-]*$/, '') === arm)
  const live = designs.filter(d => all.some(x => x.design === d.id && x.validity === 'usable'))
  const stages = [...new Set(book.questions.flatMap(q => q.ladder.map(r => r.goal)))].sort()
  // 从 G0 起连续稳定复验到哪一级。中间断了不越级。
  const passed = stages.slice(0, stages.findIndex(s => { const r = ladder(s); return r?.result !== 'reached' || r.confirmation !== '稳定复验' }) >>> 0)
  return { ...n, batches: [...new Set(all.map(x => x.batch).filter(b => b !== null))].sort((x, y) => x - y), stopped: all.length > 0 && all.every(x => x.progress === 'stopped'),
   windows: [...new Set(live.map(d => d.anchor))].sort((x, y) => x - y), seeds: new Set(live.map(d => d.seeds.join())).size,
   g0: ladder('G0'), g1: ladder('G1'), level: passed.at(-1) ?? null, score: passed.length, random: read('random_init'), tree: read('tree'), pair: sign(read('ablation')), read }
 }
 // 离强树的差距取最差的一次。没有强树对照的排在后面。
 const behind = n => n.tree.length ? Math.min(...n.tree.map(c => c.auc.mean)) : -1
 const farther = (x, y) => x.score - y.score || (x.g0 ? strength(x.g0) : -1) - (y.g0 ? strength(y.g0) : -1) ||
  behind(x) - behind(y)
 // 终点仍在沿用的改动，逐项看有没有配对证据。中途换掉的不用查。
 function doubts(line, end) {
  const out = []
  line.forEach((n, i) => {
   const q = n.change
   const kept = (factor, value) => end.settings && same(end.settings[factor] ?? null, value)
   const found = i ? n.changes : q ? [{ ...q, after: q.value, before: q.control, tested: true }] : []
   for (const c of found) if (kept(c.factor, c.after) && !(c.tested && n.pair === 'up')) out.push({ step: n.id, factor: c.factor, value: c.after, why: c.tested ? n.pair : 'untested' })
   if (!i || !n.via_changes.length) return
   // 从前一步的变体接着走：变体比主候选好，才说明换过去有依据。从消融臂走时方向相反。
   const last = line[i - 1], back = n.via === 'ablation', verdict = back ? { up: 'down', down: 'up' }[last.pair] ?? last.pair : sign(last.read('ablation', n.via))
   for (const c of n.via_changes) if (kept(c.factor, c.after) && verdict !== 'up') out.push({ step: n.id, factor: c.factor, value: c.after, why: verdict })
  })
  return out.filter((x, i) => out.findIndex(y => y.factor === x.factor) === i)
 }
 function paths(book) {
  if (!book.steps) return null
  const change = id => book.questions.find(q => q.id === id)?.change ?? null
  const all = book.steps.map(s => ({ ...stepFacts(book, s), change: change(s.question) })), by = new Map(all.map(n => [n.id, n]))
  const top = n => n.after ? top(by.get(n.after)) : n
  const list = [], idle = []
  for (const root of all.filter(n => !n.after)) {
   const tree = all.filter(n => top(n) === root), done = tree.filter(n => n.dataset === root.dataset && n.windows.length)
   if (!done.length) { idle.push(...tree); continue }
   const end = done.reduce((x, y) => farther(y, x) > 0 ? y : x), line = []
   for (let n = end; n; n = by.get(n.after)) line.unshift(n)
   const on = new Set(line.map(n => n.id)), join = n => on.has(n.after) ? n.after : join(by.get(n.after))
   const steps = line.map((n, i) => ({ ...n, turn: i > 0 && n.g0?.result === 'reached' && line[i - 1].g0?.result === 'not_reached' }))
   list.push({ id: root.id, dataset: root.dataset, steps, end, doubts: doubts(line, end), branches: tree.filter(n => !on.has(n.id)).map(n => ({ ...n, join: join(n) })) })
  }
  return { list: list.sort((x, y) => farther(y.end, x.end)), idle }
 }
 // 批次按完成先后排。时间取公开回传，中止批次没有回传时间，另列。
 const day = date => new Date(Date.parse(date) + 288e5).toISOString().slice(0, 10)
 function calendar(book, feed) {
  const sent = new Map((feed?.runs ?? []).filter(x => x.batch !== null).map(x => [x.batch, x])), home = homes(book)
  const list = runs(book).filter(x => !x.superseded).map(x => ({ ...x, dataset: home.get(x.id), date: sent.get(x.batch)?.date ?? null, hours: sent.get(x.batch)?.hours ?? null }))
  return { dated: list.filter(x => x.date).sort((x, y) => Date.parse(y.date) - Date.parse(x.date) || y.batch - x.batch), undated: list.filter(x => !x.date).sort((x, y) => (y.batch ?? 0) - (x.batch ?? 0)) }
 }
 // 投入与成绩：横轴是同一数据集的累计卡时，每批取预登记主候选的主任务均差，另给到当时为止的最好一次。
 function trend(book, feed, reference, dataset) {
  const read = new Map(rows(book, primary, true, dataset).map(r => [r.execution, r]))
  let spent = 0, best = null
  return calendar(book, feed).dated.filter(x => x.dataset === dataset && x.role === 'network').reverse().flatMap(x => {
   spent += x.hours
   const c = read.get(x.id)?.by[reference]
   if (!c?.usable) return []
   best = best === null ? c.auc.mean : Math.max(best, c.auc.mean)
   return [{ batch: x.batch, question: x.question, spent, value: c.auc.mean, best }]
  })
 }
 // 逐日投入和产出。同一问题当天改过几次结论只算一次。
 function daily(book, feed) {
  const out = new Map(), at = d => out.get(d) ?? out.set(d, { day: d, batches: 0, hours: 0, repeatHours: 0, decided: new Set() }).get(d)
  const again_ = new Set(again(book).map(x => x.id))
  for (const x of calendar(book, feed).dated) { const d = at(day(x.date)); d.batches++; d.hours += x.hours; if (again_.has(x.id)) d.repeatHours += x.hours }
  for (const q of book.questions) for (const v of q.decisions) if (v.outcome !== 'open') at(day(v.at)).decided.add(q.id)
  return [...out.values()].map(d => ({ ...d, decided: d.decided.size })).sort((x, y) => y.day.localeCompare(x.day))
 }
 // 分母小于 5 时百分比没有意义，只写分子和分母。
 const share = ([n, m]) => m ? `${n} / ${m}${m >= 5 ? `，${(100 * n / m).toFixed(1)}%` : ''}` : '还没有数据'
 return { primary, noise, strength, level, current, direction, size, rows, latest, runs, again, reverse, registration, inflight, efficiency, share, homes, routes, paths, verdict, day, calendar, trend, daily }
})()
// </registry-core>
let researchBook = null, rgTask = registryCore.primary, rgAll = false, rgSet = datasetCatalog.main
const checkedBook = doc => doc?.schema === 'research-registry-public-v1' && Number.isInteger(doc.at) && Array.isArray(doc.questions) &&
 Array.isArray(doc.comparisons) && Array.isArray(doc.pending) && Array.isArray(doc.problems) ? doc : null
const rgOutcome = { open: ['待下结论', 'active'], support: ['支持', 'stable'], oppose: ['不支持', 'negative'], insufficient: ['证据不足', 'mixed'],
 pause: ['暂停', 'coded'], needs_review: ['结论待复核', 'mixed'] }
const rgResult = { reached: ['够到', 'stable'], not_reached: ['没够到', 'negative'], incomplete: ['窗口不全', 'mixed'], missing_control: ['缺对照', 'untried'] }
const rgReference = { ablation: '消融', random_init: '匹配随机初始化', supervised: '充分训练的同结构模型', tree: '同输入强树' }
const rgFactor = { 'finetune.lr': '微调学习率', 'finetune.freeze_epochs': '冻结骨干的轮数', 'model.tokenizer': '字段编码', 'model.backbone': '骨干结构',
 'model.group_size': '分组大小', 'pretrain.objective': '预训练目标', 'pretrain.epochs': '预训练轮数', 'finetune.history_aux': '微调时的历史辅助目标',
 'finetune.scheduler': '微调调度', 'finetune.epochs': '微调轮数', 'model.width': '模型宽度', 'finetune.batch_size': '微调批大小', 'pretrain.batch_size': '预训练批大小',
 'pretrain.lr': '预训练学习率', 'pretrain.scheduler': '预训练调度', 'finetune.aux_objective': '辅助目标', 'finetune.aux_init': '辅助头初始化', 'model.event_token': '事件 Token',
 'model.trajectory': '逐列因果轨迹', 'model.absence_state': '缺席状态演化', 'model.interaction': '期内跨槽门控',
 'finetune.readout': '下游读出结构', 'finetune.ema_samples': '微调参数平均', 'finetune.drop_path': '随机深度', 'finetune.objective': '微调损失目标' }
const rgCause = { replay: '重放核对', recovery: '故障恢复', stability: '检验稳定性', implementation: '实现变化', unrecorded: '原因没有记录' }
const rgHalt = { technical: '技术故障', priority: '优先级让位', unrecorded: '原因没有记录' }
const rgProgress = { frozen: '配方已冻结', accepted: '已签收', running: '执行中', returned: '已回传', closed: '已清账', stopped: '已中止', failed: '执行失败' }
const rgValidity = { pending: '等核对', incomparable: '不可比', defective: '有缺陷' }
const rgLost = { inputs: '输入', implementation: '实现', environment: '环境', evidence: '原始回执' }
const rgBadge = ([label, tone]) => `<span class="am-status st-${tone}">${safe(label)}</span>`
const rgSigned = v => (v > 0 ? '+' : v < 0 ? '−' : '') + Math.abs(v).toFixed(4)
const rgLink = (id, text) => a('research/' + id, text ?? id)
const rgFind = id => researchBook.questions.find(q => q.id === id)
const rgFactorName = k => rgFactor[k] ?? k
const rgName = q => q.change ? `${rgFactorName(q.change.factor)}：${q.change.control} 改为 ${q.change.value}` : q.hypothesis.split(/[。；]/)[0]
const rgStage = key => missionCatalog.stages.find(s => s.key === key)
// 批次的完成时间取公开回传。登记时间在历史补登时全是同一刻，不能当时间轴。
const rgSent = n => n === null ? null : researchFeed?.runs.find(r => r.batch === n)?.date ?? null
const rgPassed = goal => !!researchBook && registryCore.level(researchBook, goal, datasetCatalog.main).stable
const rgHours = () => Math.max(0, Math.floor((Date.now() / 1000 - researchBook.at) / 3600))
const rgFresh = () => `登记同步于 ${stamp(new Date(researchBook.at * 1000).toISOString())} 北京时间`
const rgWeek = n => '第 ' + n + ' 周'
const rgBatch = n => n === null ? '批次号缺失' : '第 ' + n + ' 批'

// 缺对照、待决定、依据失效，按问题逐条列。没有同步的回传也算待处理。
function rgPending() {
 const line = p => {
  if (p.route) {
   const r = researchBook.routes?.find(x => x.id === p.route), sets = p.items.map(rgSetName).join('、')
   return `${a('routes/' + p.route, `${p.route} ${r?.title ?? ''}`)}<small>${p.kind === 'route_review' ? `${safe(sets)} 上引用的问题结论已更新，须重新判断` : `${safe(sets)} 上的问题都有结论，路线还没有`}</small>`
  }
  const q = rgFind(p.question), name = q ? rgLink(q.id, `${q.id} ${rgName(q)}`) : safe(p.question)
  if (p.kind === 'missing_control') {
   const needs = [...new Set(q.missing_controls.map(m => m.reference))].map(r => rgReference[r]).join('、')
   return `${name}<small>缺${safe(needs)}对照，${new Set(q.missing_controls.map(m => m.design)).size} 份设计受影响</small>`
  }
  if (p.kind === 'needs_review') return `${name}<small>结论引用的执行已失效，须重新决定</small>`
  if (p.kind === 'no_step') return `${name}<small>${p.items.length} 份设计没写从哪一步来，补写前不能开票据</small>`
  if (p.kind === 'no_node') return `${name}<small>没写对应算法地图的哪个节点</small>`
  if (p.kind === 'no_cause') return `${name}<small>${p.items.map(id => rgBatch(q?.executions.find(x => x.id === id)?.batch ?? null)).join('、')}中止，还没写原因</small>`
  if (p.kind === 'no_route') return `${name}<small>立项时没有写属于哪条路线</small>`
  return `${name}<small>${p.items.length} 次执行清账超过一天，还没有结论</small>`
 }
 const group = (kind, title) => {
  const rows = researchBook.pending.filter(p => p.kind === kind)
  return rows.length ? `<article><h3>${title}<b>${rows.length}</b></h3><ul>${rows.map(p => `<li>${line(p)}</li>`).join('')}</ul></article>` : ''
 }
 const broken = researchBook.problems.length ? `<article><h3>没能登记的回传<b>${researchBook.problems.length}</b></h3><ul>${researchBook.problems
  .map(p => `<li>${rgBatch(p.batch)}<small>${safe(p.reason)}</small></li>`).join('')}</ul></article>` : ''
 return group('no_step', '没写从哪一步来') + group('needs_review', '结论待复核') + group('route_review', '路线结论待复核') + broken + group('no_decision', '等结论') + group('no_verdict', '等路线结论') +
  group('no_route', '没有归入路线') + group('no_node', '没有对应算法地图') + group('no_cause', '中止没写原因') + group('missing_control', '缺对照')
}
function rgProblem() {
 const now = registryCore.current(researchBook, missionCatalog.stages, datasetCatalog.main)
 if (!now) return '训练内各级目标都已稳定复验。最终挑战只由评测判定。'
 const stage = rgStage(now.goal), against = rgReference[stage.reference] ?? '强树'
 if (!now.best || now.best.result === 'missing_control') return `${now.goal} 还没有${against}对照，无法判断。`
 if (now.best.result === 'incomplete') return `${now.goal} 只有部分窗口做了${against}对照。`
 if (now.best.result === 'reached') return `${now.goal} 已有${now.best.confirmation}，还没有稳定复验。`
 return `相对${against}还没够到 ${now.goal}：${stage.note}。`
}
function rgStagePeak(reached) {
 const vals = reached.flatMap(r => {
  const ws = Object.values(r.windows ?? {}).filter(Number.isFinite)
  return ws.length ? [Math.min(...ws)] : []
 })
 return vals.length ? Math.max(...vals) : null
}
function rgDatasetLadder(dataset) {
 const info = rgSetInfo(dataset), isMain = dataset === datasetCatalog.main
 const now = registryCore.current(researchBook, missionCatalog.stages, dataset)?.goal, keys = missionCatalog.stages.map(s => s.key)
 const cards = missionCatalog.stages.map(s => {
  if (s.formal) return `<li class="rg-stage rg-final"><header><b>最终</b><em>长期挑战</em></header><h3>ΔAUC > ${msThreshold(s.threshold)}</h3>
   <p>相对两种强树，每个判定期和锁定期都要超过。只由评测判定。</p>${isMain ? `<p>${a('routes/predictability', '历史行为够不够预测到这一步？还没有答案 →')}</p>` : ''}</li>`
  const x = registryCore.level(researchBook, s.key, dataset)
  const title = s.key === 'G0' ? '预训练优于匹配的随机初始化' : s.key === 'G1' ? '追平同输入强树' : `对强树 ΔAUC ≥ ${msThreshold(s.threshold)}`
  // 低一级还没过且本级也没有达成时，后面几级折叠；越级达到更高一层照常展示（rsi/goals.py）。
  if (now && keys.indexOf(s.key) > keys.indexOf(now) && !x.reached.length) return `<li class="rg-stage"><header><b>${s.key}</b><em>后续目标</em></header><h3>${safe(title)}</h3></li>`
  const ids = list => [...new Set(list.map(r => r.question))].map(id => rgLink(id)).join('、')
  const missed = x.missed.filter(r => !x.reached.some(y => y.question === r.question))
  const peak = rgStagePeak(x.reached)
  const facts = [x.reached.length ? `够到：${ids(x.reached)}${peak !== null ? `（最高 ΔAUC ${rgSigned(peak)}）` : ''}` : '',
   missed.length ? `没够到：${ids(missed)}` : '',
   x.missing.length ? `缺对照或窗口的配方 ${x.missing.length} 份` : ''].filter(Boolean)
  const state = !x.best ? ['没有读数', 'untried'] : x.best.result === 'reached' ? [x.best.confirmation, x.stable ? 'stable' : 'early'] : rgResult[x.best.result]
  return `<li class="rg-stage${s.key === now ? ' rg-now' : ''}"><header><b>${s.key}</b><em>${s.key === now ? '当前攻坚' : x.stable ? '已稳定复验' : ''}</em></header>
   <h3>${safe(title)}</h3>${rgBadge(state)}<p>${facts.join('<br>') || '还没有登记'}</p></li>`
 }).join('')
 const task = info?.task ?? registryCore.primary
 const caveat = info?.caveat ? `<p class="note rg-stale">${safe(info.caveat.title)}：${safe(info.caveat.text)}</p>` : ''
 return `<section class="rg-block" aria-label="训练内目标阶梯 · ${safe(rgSetName(dataset))}"><div class="linehead"><h2>目标走到哪一级 · ${safe(rgSetName(dataset))}</h2>${a('benchmark/' + dataset, '查看全部比较 →')}</div>
  <ol class="rg-ladder">${cards}</ol>
  <p class="note">看主任务 ${safe(task)}，只用训练内留出，由登记自动推导。同一窗口跑过多次时取最低的一次。${isMain ? '' : '单独列出，不与主数据集求平均。'}这不是正式判定。</p>${caveat}</section>`
}
function rgLadder() {
 return rgSets().map(rgDatasetLadder).join('')
}
// 数据集目录与登记合起来看。登记里出现、目录还没有说明的数据集照样列出，不隐藏。
const rgSets = () => [...new Set([datasetCatalog.main, ...datasetCatalog.datasets.map(d => d.key), ...(researchBook?.questions ?? []).flatMap(q => q.designs.map(d => d.dataset))])]
const rgSetInfo = key => datasetCatalog.datasets.find(d => d.key === key) ?? null
const rgSetName = key => rgSetInfo(key)?.name ?? key
const rgNothing = '<span class="rg-none">尚无结果</span>'
function rgSetLevel(goal, dataset) {
 const x = researchBook && registryCore.level(researchBook, goal, dataset)
 return !x?.best ? rgNothing : rgBadge(rgResult[x.best.result]) + (x.best.confirmation ? `<small>${safe(x.best.confirmation)}</small>` : '')
}
// 跨期与锁定只抄评测器的判定。多期多对照里有一项没过就写没过。
function rgSetFormal(dataset, phase) {
 const all = bmData().find(d => d.key === dataset)?.groups.filter(g => g.phase === phase) ?? [], last = all[0]
 if (!last?.periods?.length) return rgNothing
 const found = last.periods.flatMap(p => Object.values(p.contrasts)), ok = found.every(x => x.verdict === '通过')
 return rgBadge(ok ? ['通过', 'stable'] : [`${[...new Set(found.map(x => x.direction))].join('、')}，未通过`, 'mixed']) + `<small>第 ${last.periods.map(p => p.anchor).join('、')} 期，${stamp(last.date).slice(0, 10)}</small>`
}
function rgSetTable(list, chosen = null) {
 return table(['数据集', '训练内对匹配随机初始化', '训练内对同输入强树', '跨期', '独立锁定'], list.map(k => {
  const d = rgSetInfo(k)
  return [`<b><a href="#benchmark/${safe(k)}"${k === chosen ? ' aria-current="true"' : ''}>${safe(rgSetName(k))}</a></b><small>${d ? safe(d.about + ' · ' + d.tasks[d.task]) : '还没有写进数据集目录'}</small>` +
   (d?.caveat ? `<small class="rg-stale">${safe(d.caveat.title)}</small>` : ''), rgSetLevel('G0', k), rgSetLevel('G1', k), rgSetFormal(k, 'out_of_time'), rgSetFormal(k, 'locked')]
 }), 'rg-table rg-sets')
}
function rgHero() {
 const last = registryCore.latest(researchBook)
 const waiting = researchBook.questions.filter(q => q.status === 'open').length
 const hours = rgHours()
 return `<section class="hero ms-hero"><div class="lede"><div class="eyebrow"><i></i> ${safe(missionCatalog.stage)}</div>
  <h1 class="ms-vision">${safe(missionCatalog.vision)}</h1>
  <div class="ms-core"><span>现在卡在哪</span><strong>${safe(rgProblem())}</strong>
  <p>${last ? `最新决定：${rgLink(last.question)} ${safe(rgOutcome[last.outcome][0])}。${safe(last.text)} 下一步：${safe(last.next)}` : '登记里还没有结论。'}${waiting ? ` ${waiting} 个问题等结论。` : ''}</p>
  <p>主任务：用户会减少收听吗？从过去的收听行为预测未来四周合格播放次数是否下降过半。</p>
  <div class="links">${a('research', '全部研究问题 →')}${a('benchmark', '全部比较 →')}</div></div>
  <p class="note${hours >= 12 ? ' rg-stale' : ''}">${rgFresh()}${hours >= 12 ? `，已 ${hours} 小时没有更新，请检查主机定时任务` : ''}。</p></div>${sound()}</section>`
}
function rgHome() {
 const pending = rgPending()
 return rgHero() + rgLadder() + rgNext() + sysTransferTeaser() +
  `<section class="rg-block" aria-label="待处理事项"><div class="linehead"><h2>待处理事项</h2>${a('system-monitor', '执行与重跑 →')}</div>
   ${pending ? `<div class="rg-todo">${pending}</div>` : '<p class="note">没有待处理事项。</p>'}</section>
  <section class="rg-block" aria-label="研究问题"><div class="linehead"><h2>研究问题</h2>${a('research', '假设与依据 →')}</div>${rgQuestions()}</section>`
}
// 在途批次。旧快照只公开了个数，就只写个数。
function rgFlying() {
 const n = researchBook.waiting, list = researchBook.flying
 if (!n && !list?.length) return '<p class="note">没有在途批次。</p>'
 if (!list?.length) return `<p>有 ${n} 批在途。<small class="note">主机还没有公开它们各自在回答哪个问题，下次同步后显示。</small></p>`
 return `<ul class="rg-list">${list.map(x => {
  const q = x.question && rgFind(x.question), what = q ? rgLink(q.id, q.id + ' ' + rgName(q)) : x.change ? safe(rgName(x)) : '没有登记研究问题'
  return `<li><b>${rgBatch(x.batch)}</b>　${what}<small>${[x.dataset && rgSetName(x.dataset), x.anchor !== null && rgWeek(x.anchor), x.phase === 'await_closing' ? '已回传，等清账' : '执行中'].filter(Boolean).map(safe).join(' · ')}</small></li>`
 }).join('')}</ul>`
}
// 每条直接带问题的路线给一条下一步：先用路线结论，没有时用最近一个问题结论。
const rgLastDecision = list => list.flatMap(q => q.decisions.filter(d => d.id === q.decision).map(d => ({ ...d, question: q.id })))
 .sort((x, y) => Date.parse(y.at) - Date.parse(x.at) || y.id.localeCompare(x.id))[0] ?? null
function rgRouteNext(r, dataset = datasetCatalog.main) {
 const v = registryCore.verdict(r, dataset), d = v || !r.questions.length ? null : rgLastDecision(r.family)
 return v ? { text: v.next, from: '路线结论 ' + v.id } : d ? { text: d.next, from: null, question: d.question } : null
}
function rgNext() {
 const { list } = registryCore.routes(researchBook, routeSeeds)
 const next = list.filter(r => r.questions.length && registryCore.verdict(r, datasetCatalog.main)?.status !== 'stop').map(r => ({ r, n: rgRouteNext(r) })).filter(x => x.n)
 const planned = researchBook.questions.filter(q => q.origin === 'registered' && !q.executions.length && !registryCore.inflight(researchBook, q).length)
 return `<section class="rg-block" aria-label="正在做和下一步"><div class="linehead"><h2>正在做和下一步</h2>${a('routes', '研究路线 →')}</div>
  <div class="rg-now-next"><article><h3>正在跑</h3>${rgFlying()}${planned.length ? `<h3>已立项，尚未关联执行</h3><ul class="rg-list">${planned.map(q => `<li>${rgLink(q.id, q.id + ' ' + rgName(q))}</li>`).join('')}</ul>` : ''}</article>
  <article><h3>下一步</h3>${next.length ? `<ul class="rg-list">${next.map(({ r, n }) => `<li><b>${a('routes/' + r.id, r.title)}</b><p>${safe(n.text)}</p><small>${n.question ? '出自问题 ' + rgLink(n.question) : safe(n.from)}</small></li>`).join('')}</ul>` : '<p class="note">登记里还没有下一步。</p>'}</article></div></section>`
}
const rgHead = (q, dataset = null) => {
 const row = goal => q.ladder.filter(r => r.goal === goal && r.task === registryCore.primary && (!dataset || r.dataset === dataset))
 const best = goal => row(goal).sort((x, y) => registryCore.strength(y) - registryCore.strength(x))[0]
 const cell = r => !r ? '—' : rgBadge(rgResult[r.result]) + (r.result === 'reached' ? `<small>${safe(r.confirmation)}${r.seeds === 'mixed' ? '，种子方向不一' : ''}</small>` : '')
 return [cell(best('G0')), cell(best('G1'))]
}
const rgReverse = q => {
 const list = registryCore.reverse(researchBook, q)
 return list.length ? `<small>与${list.map(o => rgLink(o.id)).join('、')}是同一比较的反方向，两边的证据要一起看</small>` : ''
}
function rgInFlight(q) {
 return registryCore.inflight(researchBook, q).map(x => rgBatch(x.batch) + (x.phase === 'await_closing' ? '已回传，等清账' : '执行中')).join('、')
}
function rgQuestions(list = researchBook.questions) {
 const runs = registryCore.runs(researchBook).filter(x => !x.superseded)
 return table(['问题', '状态', '对随机初始化', '对同输入强树', '执行'], list.map(q => {
  const mine = runs.filter(x => x.question === q.id), batches = mine.map(x => x.batch).filter(n => n !== null).sort((x, y) => x - y)
  return [`<b>${rgLink(q.id, q.id + ' ' + rgName(q))}</b><small>${safe(q.hypothesis)}</small>${rgReverse(q)}<small>${[...new Set(q.designs.map(d => d.dataset))].map(k => safe(rgSetName(k))).join('、')}</small>`, rgBadge(rgOutcome[q.status]), ...rgHead(q),
   [mine.length ? `${mine.length} 次<small>${batches.length ? '第 ' + batches.join('、') + ' 批' : '批次号缺失'}</small>` : '', safe(rgInFlight(q))].filter(Boolean).join(' ') || '尚未关联执行']
 }), 'rg-table')
}
function rgCell(c) {
 if (!c) return '<span class="rg-none">没有对照</span>'
 const line = (name, v) => `${name} <b class="rg-${registryCore.size(v.mean)}">${rgSigned(v.mean)}</b>`
 const origin = c.reference === 'tree' && Number.isSafeInteger(c.control_batch) && c.control_batch !== c.batch
  ? `<small>强树来自${rgBatch(c.control_batch)}</small>` : ''
 return `<div class="rg-pair${c.usable ? '' : ' rg-void'}">${line('AUC', c.auc)}<br>${line('AP', c.ap)}<small>${registryCore.direction(c.auc)}${c.quoted ? ' · 引自文档' : ''}${c.usable ? '' : ' · 不可用'}</small>${origin}</div>`
}
const rgReferences = ['ablation', 'random_init', 'supervised', 'tree']
function rgCompare(rows, own = false) {
 const shown = rgReferences.filter(r => r !== 'supervised' || rows.some(x => x.by.supervised))
 return table([own ? '批次' : '问题与批次', '窗口', ...shown.map(r => '对' + rgReference[r])], rows.map(x => [
  (own ? '' : `<b>${rgLink(x.question, x.question + ' ' + rgName(rgFind(x.question)))}</b><br>`) + rgBatch(x.batch) + (x.arm.startsWith('candidate') ? '' : ' ' + code(x.arm)),
  rgWeek(x.anchor), ...shown.map(r => rgCell(x.by[r]))]), 'rg-table')
}
const rgTasks = (dataset = null) => [...new Set(researchBook.comparisons.filter(c => !dataset || registryCore.homes(researchBook).get(c.execution) === dataset).map(c => c.task))].sort((x, y) => (y === registryCore.primary) - (x === registryCore.primary) || x.localeCompare(y))
function rgBenchmark(chosen) {
 if (chosen) rgSet = chosen
 const head = intro('模型评测', '训练内比较', `候选模型比各个对照高多少。正式判定见${a('benchmark/formal', '跨期与锁定')}，研究过程的效率见${a('research-health', '科研效能')}。`)
 if (!rgSets().includes(rgSet)) return head + tip('没有这个数据集', a('benchmark', '查看全部数据集'))
 const about = rgSetInfo(rgSet), overview = `<section class="rg-block" aria-label="各数据集"><div class="linehead"><h2>各数据集走到哪一步</h2><span>点数据集只看它的比较</span></div>${rgSetTable(rgSets(), rgSet)}
  <p class="note">人群和任务定义不同，数据集之间不求平均，也不排名。</p></section>`
 if (!researchBook) return head + overview + rgAbsent()
 const tasks = rgTasks(rgSet), task = tasks.includes(rgTask) ? rgTask : registryCore.primary
 const rows = registryCore.rows(researchBook, task, !rgAll, rgSet)
 const caveat = about?.caveat ? `<aside class="bm-caveat"><strong>${safe(about.caveat.title)}</strong><p>${safe(about.caveat.text)}</p>${ext(about.caveat.link, about.caveat.label)}</aside>` : ''
 const named = t => (about?.tasks[t] ? `${t} · ${about.tasks[t]}` : t) + (t === (about?.task ?? registryCore.primary) ? '（主任务）' : '')
 if (!tasks.length) return head + overview + `<section class="rg-block" aria-label="训练内全部比较"><h2>${safe(rgSetName(rgSet))} · 训练内全部比较</h2>${caveat}<p class="note">尚无结果。${rgFlyingOn(rgSet)}</p></section>`
 return head + overview + `<section class="rg-block" aria-label="训练内全部比较"><div class="linehead"><h2>${safe(rgSetName(rgSet))} · 训练内全部比较</h2><span>${rgFresh()}</span></div>${caveat}
  <div class="rg-tools">${pick('rg-task', '任务', tasks.map(t => [t, named(t)]), task)}
   <label><input type="checkbox" id="rg-all"${rgAll ? ' checked' : ''}> 同时看变体</label><span>${rows.length} 行</span></div>
  ${rows.length ? rgCompare(rows) : '<p class="note">这个任务还没有比较。</p>'}
  <p class="note">数字是候选减对照的种子平均差，正数代表候选更高。绝对值小于 ${registryCore.noise.toFixed(3)} 的用灰色，多半分不清是不是种子波动。只看训练内留出，不是正式判定。</p></section>`
}
const rgFlyingOn = key => { const n = (researchBook.flying ?? []).filter(x => x.dataset === key).length; return n ? `有 ${n} 批在途。` : '' }
// 对照说明：每一种对照是什么、能说明什么、不能说明什么。正式判定用的强树另有来源说明。
function rgControls() {
 return intro('模型评测', '对照说明', '一个差值能说明什么，取决于它跟谁比。') +
  `<section class="rg-block" aria-label="各种对照">${table(['对照', '是什么', '能回答', '用在哪里'], [
   ['<b>消融</b>', '同一配方，只把要检验的那一处改回去', '这一处改动有没有用。说明不了预训练有没有用', '训练内'],
   ['<b>匹配随机初始化</b>', '同一结构、同一微调配方和种子，只是不加载预训练权重', '收益是不是来自预训练（G0）', '训练内'],
   ['<b>充分训练的同结构模型</b>', '同一结构从头训练到充分收敛', '预训练胜出是不是因为对照没训够。单独显示，不改写 G0', '训练内'],
   ['<b>同输入强树</b>', '看同样的输入、人群和种子，按这份输入另行选参的 LightGBM', '神经网络有没有超过成熟方法（G1 至 G5）', '训练内与跨期'],
   ['<b>冻结强树</b>', '事先选定、之后不再改动的一份 LightGBM 配方', '进步是不是来自对照变弱', '跨期与锁定'],
   ['<b>E 和 J</b>', '项目早期建立的神经网络主网和它的容量参照', '新结构有没有超过已有网络。跨期报告的候选是 E', '跨期与早期实验']], 'rg-table')}
  <p class="note">最终挑战要求对冻结强树和同输入强树，在每个判定期和锁定期都超过。</p></section>` +
  (groupingInfo ? `<section class="rg-block" aria-label="强树来源"><div class="linehead"><h2>跨期报告里的强树从哪来</h2>${a('pwm/baseline-guide', 'E 和 J 的来源、选参全过程 →')}</div>
  <p class="note">冻结强树来自 Yambda 早期五窗。训练内的同输入强树每批另选，读数见${a('benchmark', '训练内比较')}。</p>${treeReference()}</section>` : '')
}
// 研究路线：跑过的每条路走到哪、通没通、为什么停。
const rgState = { works: ['训练内走通', 'stable'], active: ['进行中', 'active'], pause: ['搁置', 'coded'], stop: ['终止', 'negative'], needs_review: ['结论待复核', 'mixed'] }
const rgStop = { refuted: '效果被否定', insufficient: '证据不足', technical: '技术故障', priority: '优先级让位' }
const rgTally = list => Object.entries(list.reduce((n, q) => ({ ...n, [q.status]: (n[q.status] ?? 0) + 1 }), {})).map(([k, n]) => `${n} 个${rgOutcome[k][0]}`).join('，')
const rgWhy = v => (v.cause ? `<b>${rgStop[v.cause]}</b>　` : '') + safe(v.text)
function rgRouteRow(r) {
 const main = datasetCatalog.main, v = registryCore.verdict(r, main), n = rgRouteNext(r)
 const others = rgSets().filter(k => k !== main).map(k => { const o = registryCore.verdict(r, k); return `${safe(rgSetName(k))} ${o ? rgState[o.status][0] : r.family.some(q => q.designs.some(d => d.dataset === k)) ? '进行中' : '未验证'}` })
 const [g0, g1] = rgHead({ ladder: r.family.flatMap(q => q.ladder) }, main)
 return [`<div class="rg-depth-${r.depth}"><b>${a('routes/' + r.id, r.title)}</b><small>${safe(r.aim)}</small><small>${r.family.length} 个问题</small></div>`,
  `<small>对随机初始化</small>${g0}<small>对强树</small>${g1}`, rgBadge(rgState[v?.status ?? 'active']) + `<small>${safe(rgSetName(main))}</small><small>${others.join('<br>')}</small>`,
  v ? rgWhy(v) : `还没有路线结论。<small>${rgTally(r.family) || '还没有问题'}</small>`, n ? safe(n.text) + (n.question ? `<small>出自问题 ${rgLink(n.question)}</small>` : '') : r.questions.length ? '—' : '<span class="rg-none">见各分支</span>']
}
const mlState = l => l.outcome.state === 'works' ? ['训练内走通', 'stable'] : rgState[l.outcome.state]
// 早期路线由研究 Agent 读记录归纳，不在登记里。试过又放弃的分支单独列出，每处写明原因。
function rgEarly() {
 const lost = l => l.nodes.filter(n => ['fail', 'tech'].includes(n.kind))
 return `<section class="rg-block" aria-label="早期记录"><div class="linehead"><h2>早期记录</h2>${a('routes/early', '演进图与逐种子读数 →')}</div>
  <p class="note">统一登记启用之前的 ${mainlineCatalog.lines.length} 条路线，归纳到 ${safe(mainlineCatalog.asOf)}，之后不再更新。</p>
  ${table(['路线', '结局', '原因', '试过又放弃的分支'], mainlineCatalog.lines.map(l => [`<b>${a('routes/line/' + l.id, l.title)}</b><small>${safe(l.question)}</small>`,
   rgBadge(mlState(l)) + `<small>${l.ladder.cross === 'none' ? '跨期未验证' : ''}</small>`, (l.outcome.cause ? `<b>${rgStop[l.outcome.cause]}</b>　` : '') + safe(l.outcome.text),
   details(`${lost(l).length} 处`, `<ul class="rg-list">${lost(l).map(n => `<li><b>${safe(n.title)}</b><small>${n.kind === 'tech' ? '技术故障，不算路线失败。' : ''}${safe(n.note)}</small></li>`).join('')}</ul>`)]), 'rg-table rg-routes')}</section>`
}
// 演进路径的取名。登记写了名称就用登记的，没写就把配方翻成做法，不用编号或字母代替。
const rgOrder = ['pretrain.objective', 'model.backbone', 'model.width', 'model.tokenizer', 'model.group_size', 'finetune.history_aux', 'pretrain.epochs', 'finetune.epochs', 'finetune.freeze_epochs', 'finetune.lr']
const rgValue = {
 'pretrain.objective': { distribution: '预训练预测分布', huber: '预训练预测数值', change: '预训练预测变化', window: '预训练预测窗口', events: '预训练预测事件' },
 'model.backbone': { block: '块注意力', factored: '分解注意力', block4: '4 层块注意力', block8: '8 层块注意力', factored4: '4 层分解注意力', factored8: '8 层分解注意力' }, 'model.tokenizer': { piecewise: '分段编码', threshold: '阈值编码' }
}
function rgDoes(factor, value, all = {}) {
 const known = rgValue[factor]?.[value]
 if (known) return known
 if (factor === 'finetune.epochs') return `微调 ${value} 轮`
 if (factor === 'pretrain.epochs') return `预训练 ${value} 轮`
 if (factor === 'finetune.freeze_epochs') return value >= (all['finetune.epochs'] ?? Infinity) ? '全程冻结骨干' : value === 0 ? '不冻结骨干' : value === 1 ? '只冻首轮' : `冻结前 ${value} 轮`
 if (factor === 'model.group_size') return value ? `每 ${value} 列分组` : '不分组'
 if (factor === 'finetune.history_aux') return value ? '微调时保留历史辅助目标' : '微调时关闭历史辅助目标'
 return `${rgFactorName(factor)} ${value ?? '默认'}`
}
// 相对另一份做法说出不同之处，最多三项。没有参照时说微调怎么做。
function rgPractice(settings, before = null, first = null) {
 const differs = k => before ? JSON.stringify(settings[k] ?? null) !== JSON.stringify(before[k] ?? null) : ['finetune.epochs', 'finetune.freeze_epochs'].includes(k)
 const list = [...new Set([...(first ? [first] : []), ...rgOrder])].filter(k => k in settings && differs(k))
 return list.slice(0, 3).map(k => rgDoes(k, settings[k], settings)).join('，') + (list.length > 3 ? ` 等 ${list.length} 项` : '')
}
const rgStepById = id => researchBook.steps.find(s => s.id === id)
function rgStepName(n, ref = n.after ? rgStepById(n.after) : null) {
 return n.title ?? ((n.settings && rgPractice(n.settings, ref?.settings ?? null, ref ? n.changes?.find(c => c.tested)?.factor : null)) || rgName(rgFind(n.question)))
}
const rgSpan = list => { const v = list.map(c => c.auc.mean), lo = Math.min(...v), hi = Math.max(...v), f = x => (x > 0 ? '+' : x < 0 ? '−' : '') + Math.abs(x).toFixed(3); return f(lo) === f(hi) ? f(lo) : `${f(lo)} 至 ${f(hi)}` }
const rgPair = { up: ['配对各种子都提高', 'stable'], down: ['配对各种子都变差', 'negative'], mixed: ['配对方向不一', 'mixed'], none: ['没有配对结果', 'untried'], untested: ['没有单独检验', 'untried'] }
const rgOwn = n => n.g0?.result === 'reached' ? [n.g0.confirmation === '稳定复验' ? '稳定胜过随机初始化' : '初步胜过随机初始化', n.g0.confirmation === '稳定复验' ? 'stable' : 'early'] :
 n.g0?.result === 'not_reached' ? ['没胜过随机初始化', 'negative'] : n.g0?.result === 'incomplete' ? ['窗口不全', 'mixed'] : n.stopped ? ['中止，没有结果', 'untried'] : ['还没有结果', 'untried']
const rgRuns_ = n => n.batches.length ? `第 ${n.batches.join('、')} 批${n.windows.length ? `，${n.windows.map(rgWeek).join('、')}` : ''}` : '还没有回传'
const rgNodesOf = n => (rgFind(n.question)?.nodes ?? []).filter(id => Object.hasOwn(algorithmIndex, id))
const rgOnMap = n => rgNodesOf(n).map(id => a('algorithm-map/' + id, '地图：' + algorithmIndex[id].item.name)).join('　')
const rgFlyingIn = n => (researchBook.flying ?? []).filter(x => n.designs.includes(x.design))
// 一步：先说做了什么，再说读数，自身结论和在路上的作用分开标。
function rgStep(n, i, p) {
 const next = p.steps[i + 1], arm = next?.via?.startsWith('variant') ? next.via : null, side = arm ? n.read('random_init', arm) : []
 const role = [i === 0 ? '起点' : n.turn ? '转折点' : '', n.id === p.end.id ? '目前走到这里' : ''].filter(Boolean)
 const change = i ? `<div class="rg-link"><b>${n.via === 'ablation' ? '沿用上一步的对照做法，再改' : arm_(n) ? '沿用上一步的另一种做法，再改' : '改了'}</b>${n.changes.map(c =>
  `<span>${safe(rgFactorName(c.factor))} ${safe(c.before ?? '默认')} → ${safe(c.after ?? '默认')}</span>${rgBadge(rgPair[c.tested ? n.pair : 'untested'])}`).join('')}</div>` : ''
 return `<li class="${n.id === p.end.id ? 'rg-end' : ''}">${change}<article><h4>${safe(rgStepName(n, i ? p.steps[i - 1] : p.ref))}</h4>
  <p>${rgBadge(rgOwn(n))}${role.map(r => `<em class="rg-role">${r}</em>`).join('')}</p>
  ${n.random.length ? `<p>对随机初始化 <b>${rgSpan(n.random)}</b>${n.tree.length ? `，对强树 <b>${rgSpan(n.tree)}</b>` : ''}</p>` : ''}
  ${side.length ? `<p>同批另试“${safe(rgPractice(rgArm(n, next), n.settings))}”，对随机初始化 <b>${rgSpan(side)}</b>，下一步从它出发。</p>` : ''}
  ${n.reason ? `<p>为什么走这一步：${safe(n.reason)}</p>` : ''}
  <small>${rgRuns_(n)}</small><small>${rgLink(n.question, n.question + ' 结论与依据')}　${rgOnMap(n)}</small></article></li>`
}
const arm_ = n => n.via?.startsWith('variant')
const rgArm = (n, next) => ({ ...n.settings, ...Object.fromEntries(next.via_changes.map(c => [c.factor, c.after])) })
const rgPathState = (p, i) => p.end.level ? (i ? ['训练内有效', 'early'] : ['训练内领先', 'stable']) : p.end.g0?.result === 'reached' ? ['初步观察', 'early'] : p.end.g0?.result === 'not_reached' ? ['还没有效果', 'negative'] : ['证据不全', 'mixed']
function rgPath(p, i) {
 const n = p.end, fact = (k, v) => `<div><dt>${k}</dt><dd>${v}</dd></div>`, goal = missionCatalog.stages[missionCatalog.stages.findIndex(s => s.key === n.level) + 1]
 const flying = p.branches.filter(b => rgFlyingIn(b).length), tried = p.branches.filter(b => !flying.includes(b)), good = tried.filter(b => b.level)
 const from = id => rgStepName(...(k => [p.steps[k], k ? p.steps[k - 1] : p.ref])(p.steps.findIndex(s => s.id === id)))
 return `<article class="rg-path" aria-label="演进路径"><header><div><h3>${safe(p.name)}</h3>${rgBadge(rgPathState(p, i))}</div>
  <dl>${fact('走到哪一级', n.level ? n.level + ' 稳定复验' : n.g0?.result === 'reached' ? 'G0 初步观察' : '还没到 G0')}${fact('复验', `${n.windows.length} 个窗口，${n.seeds} 组种子`)}
   ${fact('离强树', n.tree.length ? rgSpan(n.tree) : '缺对照')}${fact('没查清', p.doubts.length ? p.doubts.length + ' 处' : '没有')}</dl></header>
  <ol>${p.steps.map((s, k) => rgStep(s, k, p)).join('')}${goal && !goal.formal ? `<li class="rg-goal"><article><h4>下一级 ${goal.key}</h4><p>${safe(goal.note)}</p></article></li>` : ''}</ol>
  ${flying.length ? `<p><b>正在往下试</b>　${flying.map(b => `${safe(rgStepName(b))}（${rgFlyingIn(b).map(x => rgBatch(x.batch)).join('、')}）`).join('；')}</p>` : ''}
  ${p.doubts.length ? `<p class="rg-doubt"><b>沿用至今、还没查清</b>　${p.doubts.map(d => `${safe(rgFactorName(d.factor))} ${safe(d.value ?? '默认')}：${rgPair[d.why][0]}`).join('；')}</p>` : ''}
  ${tried.length ? details(`没有走下去的支路 ${tried.length} 条${good.length ? `，其中 ${good.length} 条也稳定胜过随机初始化` : ''}`, table(['试了什么', '从哪一步分出', '自身结论', '这项改动', '批次'], tried.map(b => [
   `<b>${safe(rgStepName(b))}</b>${b.reason ? `<small>${safe(b.reason)}</small>` : ''}<small>${rgLink(b.question)}　${rgOnMap(b)}</small>`, safe(from(b.join)),
   rgBadge(rgOwn(b)) + (b.random.length ? `<small>${rgSpan(b.random)}${b.tree.length ? `，对强树 ${rgSpan(b.tree)}` : ''}</small>` : ''), rgBadge(rgPair[b.pair]), rgRuns_(b)]), 'rg-table rg-routes')) : ''}</article>`
}
// 地图上与走过的路同属一个方向、还没有试过的节点。排序沿用地图自己的空白分，这里不另定优先级。
function rgNearby(list) {
 amDerive()
 const walked = new Set(list.flatMap(p => p.steps.flatMap(rgNodesOf))), near = new Set([...walked].map(amDimOf))
 const free = algorithmCatalog.nodes.filter(n => near.has(amDimOf(n.id)) && !amWalked[n.id] && ['untried', 'coded'].includes(amEntry(n.id).status)).sort((x, y) => amGap(y.id) - amGap(x.id))
 return free.length ? `<p class="rg-loose"><b>算法地图上同一方向、还没试过的做法</b>　${free.slice(0, 6).map(n => a('algorithm-map/' + n.id, n.name)).join('　')}${free.length > 6 ? `　等 ${free.length} 个，见${a('algorithm-map', '算法地图')}` : ''}</p>` : ''
}
const rgNamed = found => found.list.map(p => {
 const lead = found.list.filter(x => x.dataset === p.dataset).reduce((x, y) => y.id < x.id ? y : x), ref = p === lead ? null : lead.steps[0]
 return { ...p, ref, name: p.end.title ?? ((p.end.settings && rgPractice(p.end.settings, (ref ?? (p.steps.length > 1 ? p.steps[0] : null))?.settings ?? null)) || rgStepName(p.end)) }
})
function rgPaths() {
 const found = registryCore.paths(researchBook)
 if (!found) return `<section class="rg-block" aria-label="演进路径"><h2>演进路径</h2><p class="note">这份快照还没有每一步的来历，研究主机下次同步后显示。</p></section>`
 const list = rgNamed(found), sets = [...new Set([datasetCatalog.main, ...list.map(p => p.dataset)])]
 const guessed = researchBook.steps.filter(s => s.source === 'recipe').length
 return sets.map(k => { const mine = list.filter(p => p.dataset === k); return `<section class="rg-block" aria-label="演进路径"><div class="linehead"><h2>演进路径 · ${safe(rgSetName(k))}</h2><span>${rgFresh()}</span></div>
  ${mine.map(rgPath).join('') || '<p class="note">还没有结果。</p>'}${rgNearby(mine)}</section>` }).join('') +
  (found.idle.length ? `<p class="rg-loose"><b>还没有结果的做法</b>　${found.idle.map(n => `${rgLink(n.question, n.question + ' ' + rgStepName(n))}${rgFlyingIn(n).map(x => `（${rgBatch(x.batch)}在途）`).join('')}${n.source === 'unknown' ? '，还没写从哪一步来' : ''}`).join('　')}</p>` : '') +
  `<p class="note">读数是主任务 drop_50 训练内留出的平均 ΔAUC。路径按走到哪一级、复验强弱、离强树多远排序，不打总分。每一步自己不成立，也会因为引出后面的结果而保留。训练内领先不等于有效，跨期和锁定见${a('benchmark/formal', '正式判定')}。${guessed ? `有 ${guessed} 步的来历由配方比对得出，Agent 还没有确认。` : ''}</p>`
}
// 算法地图用：节点在走通的那段路上，还是只在支路上试过。
function rgWalked() {
 const found = researchBook && registryCore.paths(researchBook), all = {}
 for (const p of found?.list ?? []) {
  for (const n of p.branches) for (const id of rgNodesOf(n)) all[id] ??= 'side'
  for (const n of p.steps) for (const id of rgNodesOf(n)) all[id] = 'path'
 }
 return all
}
const rgViews = here => `<div class="ml-views" role="group" aria-label="研究路线视图"><a href="#routes"${here === 'routes' ? ' aria-current="page"' : ''}>按路径看</a><a href="#routes/time"${here === 'time' ? ' aria-current="page"' : ''}>按时间看</a></div>`
function rgRoutes(id) {
 const head = intro('研究', '研究路线', '每条路怎样一步步走到现在，哪条更有希望，哪些没有走下去。算法地图是总体指南，这里是实际走过的记录。', rgViews('routes'))
 const open = `<section class="rg-block" aria-label="诊断"><h2>还没有答案的前提问题</h2>${table(['问题', '状态', '说明'], [[`<b>${a('routes/predictability', '任务可预测性')}</b><small>只靠历史行为，有没有可能领先强树 0.2 AUC？</small>`,
  rgBadge(['没有答案', 'mixed']), '现有证据只能排除个别方案，不能给出整个数据的上限。它不是一条建模路线，但决定最终挑战是否可行。']], 'rg-table')}</section>`
 if (!researchBook) return head + rgAbsent() + rgEarly() + open
 const { list, loose, provisional } = registryCore.routes(researchBook, routeSeeds)
 if (id) {
  const r = list.find(x => x.id === id)
  return r ? rgRoute(r, list) : head + tip('没有这条路线', a('routes', '查看全部研究路线'))
 }
 return head + rgPaths() + `<section class="rg-block" aria-label="按主题看结论"><div class="linehead"><h2>按主题看结论</h2>${a('research', '全部研究问题 →')}</div>
  ${provisional ? '<p class="note">主机还没有登记路线，这里先按改动因素归类，所以都显示为进行中。</p>' : ''}
  ${table(['路线', '走到哪一步', '结局', '原因', '下一步'], list.map(rgRouteRow), 'rg-table rg-routes')}
  ${loose.length ? `<p class="rg-loose"><b>还没有归入路线的问题</b>　${loose.map(q => rgLink(q.id, q.id + ' ' + rgName(q))).join('　')}</p>` : ''}
  <p class="note">走到哪一步看主任务的训练内留出。路线里有问题不被支持，不等于整条路走不通，所以结局由研究 Agent 引用问题结论另行登记，页面不推断。</p></section>` + rgEarly() + open
}
function rgRoute(r, list) {
 const fact = (k, v) => `<div><dt>${k}</dt><dd>${v}</dd></div>`, up = list.find(x => x.id === r.parent), kids = list.filter(x => x.parent === r.id)
 const sets = [...new Set([datasetCatalog.main, ...r.family.flatMap(q => q.designs.map(d => d.dataset))])]
 const ids = new Set(r.family.map(q => q.id)), old = r.verdicts.filter(v => !Object.values(r.current).some(c => c.verdict === v.id)).reverse()
 return `<div class="crumb">${a('routes', '← 研究路线')}${up ? `<span>/</span>${a('routes/' + up.id, up.title)}` : ''}</div>
  ${intro('研究路线' + (/^R-/.test(r.id) ? ' · ' + r.id : ''), safe(r.title), safe(r.aim))}
  <section class="rg-block" aria-label="结局"><h2>结局</h2>${sets.map(k => {
   const v = registryCore.verdict(r, k)
   return `<article class="rg-verdict">${rgBadge(rgState[v?.status ?? 'active'])} <b>${safe(rgSetName(k))}</b>${v
    ? `<p>${rgWhy(v)}</p>${v.status === 'needs_review' ? '<p class="rg-stale">引用的问题结论已更新，这条路线结论需要重新判断。</p>' : ''}<dl class="rg-facts">${fact('下一步', safe(v.next))}${fact('谁在何时决定', `${v.author === 'owner' ? '负责人' : 'Agent'} · ${stamp(v.at)}`)}
      ${fact('依据', v.basis.length ? researchBook.questions.filter(q => q.decisions.some(d => v.basis.includes(d.id))).map(q => rgLink(q.id)).join('、') : '没有引用问题结论')}</dl>`
    : `<p>还没有路线结论。${rgTally(r.family)}</p>`}</article>`
  }).join('')}${old.length ? details('以前的路线结论', `<ol>${old.map(v => `<li>${stamp(v.at)} ${safe(rgSetName(v.dataset))} ${rgBadge(rgState[v.state])} ${rgWhy(v)}</li>`).join('')}</ol>`) : ''}</section>
  ${kids.length ? `<section class="rg-block" aria-label="分支"><h2>分支</h2>${table(['路线', '走到哪一步', '结局', '原因', '下一步'], kids.map(x => rgRouteRow({ ...x, depth: 0 })), 'rg-table rg-routes')}</section>` : ''}
  <section class="rg-block" aria-label="问题"><h2>问题</h2>${r.family.length ? rgQuestions(r.family) : '<p class="note">还没有问题。</p>'}</section>
  <section class="rg-block" aria-label="批次"><h2>批次</h2>${rgCalendar(x => ids.has(x.question))}</section>`
}
// 按时间看：每批什么时候回传、回答哪个问题、花了多少卡时、主任务读数怎样。
function rgCalendar(keep = () => true) {
 const all = registryCore.calendar(researchBook, researchFeed), read = new Map(registryCore.rows(researchBook, registryCore.primary).map(r => [r.execution, r]))
 const cell = c => !c ? '<span class="rg-none">—</span>' : `<b class="rg-${registryCore.size(c.auc.mean)}">${rgSigned(c.auc.mean)}</b><small>${registryCore.direction(c.auc)}</small>`
 const line = x => {
  const by = read.get(x.id)?.by ?? {}, q = rgFind(x.question), d = q.designs.find(y => y.id === x.design), why = x.cause ?? x.rerun?.reason
  return [`${x.date ? stamp(x.date).slice(11, 16) : '—'}`, `<b>${rgBatch(x.batch)}</b><small>${x.role === 'tree' ? '强树对照' : ''}${why ? '重跑，' + safe(rgCause[why] ?? why) : ''}</small>`, rgLink(q.id, q.id + ' ' + rgName(q)),
   `${safe(rgSetName(x.dataset))}<small>${rgWeek(d.anchor)}</small>`, x.hours === null ? '没有公开' : x.hours.toFixed(1), cell(by.random_init), cell(by.tree), safe(rgProgress[x.progress])]
 }
 const head = ['时间', '批次', '问题', '数据集', '卡时', '对随机 ΔAUC', '对强树 ΔAUC', '进度'], dated = all.dated.filter(keep), undated = all.undated.filter(keep)
 const days = [...new Set(dated.map(x => registryCore.day(x.date)))]
 return days.map(d => { const mine = dated.filter(x => registryCore.day(x.date) === d); return `<h3>${d}<small>　${mine.length} 批，${mine.reduce((n, x) => n + x.hours, 0).toFixed(1)} 卡时</small></h3>${table(head, mine.map(line), 'rg-table rg-time')}` }).join('') +
  (undated.length ? `<h3>没有回传时间</h3>${table(head, undated.map(line), 'rg-table rg-time')}<p class="note">中止的批次没有回传，强树批次的时间没有公开，都无法排进上面的日期。</p>` : '') || '<p class="note">还没有批次。</p>'
}
function rgTimeline() {
 const head = intro('研究', '研究路线', '按回传时间倒序，看先后跑了什么、花了多少、结果怎样。', rgViews('time'))
 if (!researchBook) return head + rgAbsent()
 return head + `<section class="rg-block" aria-label="在途"><div class="linehead"><h2>正在跑</h2><span>${rgFresh()}</span></div>${rgFlying()}</section>
  <section class="rg-block" aria-label="已结束"><h2>已结束</h2>${rgCalendar()}
  <p class="note">时间是北京时间的回传时刻。ΔAUC 看主任务 drop_50 的训练内留出，是种子平均差。登记启用之前的批次见${a('timeline', '早期实验时间线')}。</p></section>`
}
// 投入与成绩的走势。点是每批的读数，阶梯线是到当时为止的最好一次。
function rgTrend(points, title, max) {
 if (points.length < 2) return `<figure class="rg-trend"><figcaption>${title}</figcaption><p class="note">可比的批次不足两批，暂不画图。</p></figure>`
 const W = 460, H = 210, L = 52, R = 12, T = 14, B = 34, values = points.map(p => p.value)
 const lo = Math.min(0, ...values), hi = Math.max(0, ...values), pad = (hi - lo) * .08 || .01
 const x = v => L + v / max * (W - L - R), y = v => T + (hi + pad - v) / (hi - lo + 2 * pad) * (H - T - B)
 const steps = points.map((p, i) => i ? `H${x(p.spent).toFixed(1)}V${y(p.best).toFixed(1)}` : `M${x(p.spent).toFixed(1)} ${y(p.best).toFixed(1)}`).join('') + `H${W - R}`
 const mark = v => `<line class="rg-grid" x1="${L}" x2="${W - R}" y1="${y(v).toFixed(1)}" y2="${y(v).toFixed(1)}"/><text x="${L - 6}" y="${(y(v) + 4).toFixed(1)}" text-anchor="end">${v ? rgSigned(v).slice(0, -1) : '0'}</text>`
 const best = points.reduce((m, p) => p.value > m.value ? p : m)
 return `<figure class="rg-trend"><figcaption>${title}<small>最好一次 ${rgSigned(best.value)}，第 ${best.batch} 批</small></figcaption>
  <svg viewBox="0 0 ${W} ${H}" role="img" aria-label="${title}：${points.map(p => `第 ${p.batch} 批 ${rgSigned(p.value)}`).join('，')}">
  ${[...new Set([lo, 0, hi])].map(mark).join('')}<text x="${L}" y="${H - 10}">0</text><text x="${W - R}" y="${H - 10}" text-anchor="end">累计 ${max.toFixed(0)} 卡时</text>
  <path class="rg-best" d="${steps}"/>${points.map(p => `<circle cx="${x(p.spent).toFixed(1)}" cy="${y(p.value).toFixed(1)}" r="4"><title>第 ${p.batch} 批，累计 ${p.spent.toFixed(1)} 卡时，ΔAUC ${rgSigned(p.value)}</title></circle>`).join('')}</svg></figure>`
}
function rgTrends(e) {
 if (!researchFeed) return ''
 const main = datasetCatalog.main, days = registryCore.daily(researchBook, researchFeed), done = e.decided[0]
 const [random, tree] = ['random_init', 'tree'].map(k => registryCore.trend(researchBook, researchFeed, k, main))
 // 两张图共用横轴，才看得出强树对照是在投入多少之后才有的。
 const max = Math.max(1, random.at(-1)?.spent ?? 0, tree.at(-1)?.spent ?? 0)
 return `<section class="rg-block" aria-label="投入与成绩"><div class="linehead"><h2>投入增加后，成绩有没有跟着提高</h2><span>${safe(rgSetName(main))} · drop_50</span></div>
  <div class="rg-trends">${rgTrend(random, '对匹配随机初始化 ΔAUC', max)}${rgTrend(tree, '对同输入强树 ΔAUC', max)}</div>
  <p class="note">每点一批，取预登记主候选的种子均差。线是到当时为止的最好一次，只说明有没有刷新，不代表稳定复验。各批窗口和配方不同，单批高低不能直接归因。</p></section>
  <section class="rg-block" aria-label="逐日投入和产出"><div class="linehead"><h2>逐日投入和产出</h2><span>${e.total ? `百卡时结论数 ${(100 * done / e.total).toFixed(1)}` : ''}</span></div>
  ${table(['日期', '回传批次', '卡时', '其中重跑', '新写或改写结论的问题'], days.map(d => [d.day, String(d.batches), d.hours.toFixed(1), d.repeatHours ? d.repeatHours.toFixed(1) : '—', String(d.decided)]), 'rg-table rg-days')}
  <p class="note">百卡时结论数是有结论的问题 ÷ 已公开卡时 × 100，负结果也算。历史结论是集中补写的，补写当天的数字不代表当天效率。</p></section>`
}
function rgRuns(q) {
 const all = registryCore.runs(researchBook).filter(x => x.question === q.id).sort((x, y) => (x.batch ?? 0) - (y.batch ?? 0)), old = all.filter(x => x.superseded)
 const show = list => table(['执行', '进度', '第几次', '缺什么'], list.map(x => {
  const why = x.cause ?? x.rerun?.reason, sent = rgSent(x.batch)
  // 中止和在途的执行本来就没有结果，不写成等核对。
  const validity = x.validity === 'usable' || x.validity === 'pending' && x.progress !== 'closed' ? '' : `<small>${rgValidity[x.validity]}</small>`
  return [`${rgBatch(x.batch)}<small>${sent ? stamp(sent) + ' 回传' : stamp(x.at) + ' 登记，没有回传时间'}</small>`,
   safe(rgProgress[x.progress] ?? x.progress ?? '—') + validity + (x.halt ? `<small>${rgHalt[x.halt]}</small>` : ''),
   `${x.attempt}${why ? `<small>${safe(rgCause[why] ?? why)}</small>` : ''}`,
   x.missing.length ? safe(x.missing.map(m => rgLost[m] ?? m).join('、')) + '记录' : '—']
 }), 'rg-table')
 return show(all.filter(x => !x.superseded)) + (old.length ? details(`已被原始回执取代的旧登记 ${old.length} 次，不计数`, show(old)) : '')
}
const rgHome_ = q => { const r = registryCore.routes(researchBook, routeSeeds).list.find(x => x.questions.includes(q.id)); return r ? a('routes/' + r.id, r.title) : '还没有归入' }
function rgQuestion(q) {
 const last = q.decisions.find(d => d.id === q.decision)
 const flying = rgInFlight(q)
 const registration = {history:'由历史回传补登', after:'签收后补登', before:'事先登记', unknown:'登记时点待核实'}[registryCore.registration(researchBook, q)]
 const fact = (k, v) => `<div><dt>${k}</dt><dd>${v}</dd></div>`
 const nodes = q.nodes.filter(id => Object.hasOwn(algorithmIndex, id)).map(id => a('algorithm-map/' + id, algorithmIndex[id].item.name)).join('　')
 const rows = registryCore.rows(researchBook, rgTask, !rgAll).filter(x => x.question === q.id)
 const tasks = [...new Set(q.ladder.map(r => r.task))], ladder = q.ladder.filter(r => r.task === (tasks.includes(rgTask) ? rgTask : registryCore.primary))
 const recipes = [...new Set(ladder.map(r => r.recipe))]
 const goals = table(['配方', ...new Set(ladder.map(r => r.goal))], recipes.map(k => {
  const mine = ladder.filter(r => r.recipe === k), weeks = q.designs.filter(d => d.recipe === k && d.role === 'network').map(d => d.anchor)
  return [`${code(k.slice(0, 8))}<small>${[...new Set(weeks)].map(rgWeek).join('、')}</small>`, ...mine.map(r => rgBadge(rgResult[r.result]) + (r.confirmation ? `<small>${safe(r.confirmation)}</small>` : ''))]
 }), 'rg-table')
 return `${intro('研究问题 · ' + q.id, rgName(q), safe(q.hypothesis), rgBadge(rgOutcome[q.status]))}
  ${rgReverse(q)}
  <section class="rg-block" aria-label="结论"><h2>结论</h2>${last
   ? `<article class="rg-verdict">${rgBadge(rgOutcome[last.outcome])}<p>${safe(last.text)}</p><dl class="rg-facts">${fact('适用范围', safe(last.scope))}${fact('下一步', safe(last.next))}
     ${fact('谁在何时决定', `${last.author === 'owner' ? '负责人' : 'Agent'} · ${stamp(last.at)}`)}${fact('依据', `${last.basis.length} 组比较`)}</dl>${q.status === 'needs_review' ? '<p class="rg-stale">依据里有执行已失效，这条结论需要重新决定。</p>' : ''}</article>`
   : `<p class="note">还没有结论。${q.undecided ? `已有 ${q.undecided} 组比较可以引用。` : '也没有可引用的比较。'}</p>`}
   ${q.decisions.length > 1 ? details('以前的决定', `<ol>${q.decisions.filter(d => d.id !== q.decision).reverse().map(d => `<li>${stamp(d.at)} ${rgBadge(rgOutcome[d.outcome])} ${safe(d.text)}</li>`).join('')}</ol>`) : ''}</section>
  <section class="rg-block" aria-label="立项时的约定"><h2>立项时怎么说的</h2><dl class="rg-facts">${fact('目标', safe(q.goal))}${fact('什么算反例', safe(q.counterexample))}${fact('何时停', safe(q.stop))}
   ${fact('研究路线', rgHome_(q))}${fact('承接', q.parent ? rgLink(q.parent) : '独立问题')}${fact('算法地图', nodes || '没有对应节点')}${fact('登记方式', registration)}</dl></section>
  <section class="rg-block" aria-label="证据"><div class="linehead"><h2>证据</h2></div>
   <div class="rg-tools">${pick('rg-task', '任务', rgTasks().map(t => [t, t]), rgTask)}<label><input type="checkbox" id="rg-all"${rgAll ? ' checked' : ''}> 同时看变体</label></div>
   ${rows.length ? rgCompare(rows, true) : '<p class="note">这个任务还没有比较。</p>'}
   ${q.missing_controls.length ? `<p class="rg-stale">还缺：${[...new Set(q.missing_controls.map(m => `${rgReference[m.reference]}（${m.task}）`))].map(safe).join('、')}。</p>` : ''}
   <h3>各级目标</h3>${goals}</section>
  <section class="rg-block" aria-label="执行"><h2>执行</h2>${flying ? `<p>${safe(flying)}</p>` : ''}${q.executions.length ? rgRuns(q) : flying ? '' : '<p class="note">尚未关联执行。</p>'}</section>
  <p class="note">${rgFresh()}。${a('research', '全部研究问题')}</p>`
}
const rgAbsent = () => tip('这份快照还没有研究登记', '研究主机下次同步后会出现。登记之前的实验见' + a('archive', '早期档案') + '。')
function researchPage(id) {
 if (!researchBook) return intro('研究', '研究问题') + rgAbsent()
 if (id) {
  const q = rgFind(id)
  return q ? rgQuestion(q) : intro('研究', '研究问题') + tip('没有这个问题', a('research', '查看全部研究问题'))
 }
 return intro('研究', '研究问题', '一个问题一页，从假设、对照、执行到结论。状态全部取自研究主机的登记。') + rgQuestions() + `<p class="note">${rgFresh()}。各问题属于哪条路见${a('routes', '研究路线')}，登记之前的窗口实验见${a('archive', '早期档案')}。</p>`
}
// 执行进度、重跑和缺口。设备读数在下面的系统监控里。
function rgOperations() {
 const head = intro('运行与效能', '执行与设备', '任务跑到哪一步，哪些中止或重跑，设备最近一次采样是什么样。')
 if (!researchBook) return head + rgAbsent()
 const runs = registryCore.runs(researchBook).filter(x => !x.superseded), g = researchBook.gaps, again = registryCore.again(researchBook)
 const byBatch = (x, y) => (x.batch ?? 0) - (y.batch ?? 0)
 // 同一批在途任务可能同时出现在登记和回传队列，取较大的一个，不相加。
 const flying = Math.max(runs.filter(x => ['accepted', 'running', 'returned'].includes(x.progress)).length, researchBook.waiting)
 const lost = runs.filter(x => ['stopped', 'failed'].includes(x.progress)), stopped = lost.length, bad = runs.filter(x => ['incomparable', 'defective'].includes(x.validity)).length
 const stat = (n, t) => `<div><dt>${t}</dt><dd>${n}</dd></div>`
 const gaps = [
  g.absent_batches.length ? `第 ${g.absent_batches.join('、')} 批没有任何记录` : '',
  ...g.unexplained_repeats.map(r => `第 ${r.batches.join('、')} 批是同一份设计，${r.identical ? '读数完全相同' : '读数不同'}，重跑原因没有记录`),
  g.quoted_only.length ? `第 ${g.quoted_only.join('、')} 批只有文档里的数字，没有原始回执` : ''].filter(Boolean)
 return head + `<section class="rg-block" aria-label="研究执行"><div class="linehead"><h2>研究执行</h2><span>${rgFresh()}${rgHours() >= 12 ? ` · 已 ${rgHours()} 小时没有更新` : ''}</span></div>
  <dl class="rg-stats">${stat(runs.length, '登记的执行')}${stat(flying, '在途')}${stat(again.length, '重跑')}${stat(stopped, '中止或失败')}${stat(bad, '结果不可用')}</dl>
  ${flying ? '<h3>在途</h3>' + rgFlying() : ''}
  ${sysTransferSummary()}
  ${again.length ? '<h3>重跑</h3>' + table(['批次', '问题', '原因'], again.sort(byBatch).map(x => [rgBatch(x.batch) + (x.attempt > 1 ? `<small>第 ${x.attempt} 次</small>` : ''), rgLink(x.question, x.question + ' ' + rgName(rgFind(x.question))),
   safe(rgCause[x.cause ?? x.rerun?.reason] ?? rgCause.unrecorded)]), 'rg-table rg-batch') : ''}
  ${lost.length ? '<h3>中止或失败</h3>' + table(['批次', '问题', '进度', '原因'], lost.sort(byBatch).map(x => [rgBatch(x.batch), rgLink(x.question, x.question + ' ' + rgName(rgFind(x.question))), rgProgress[x.progress], rgHalt[x.halt] ?? '还没写']), 'rg-table rg-batch') : ''}
  ${gaps.length ? `<h3>历史缺口</h3><ul class="rg-gaps">${gaps.map(t => `<li>${safe(t)}</li>`).join('')}</ul>` : ''}</section>`
}
// 设备采样有自己的时间。超过两天没有新采样就收起，标题写明是哪一次，不当成现在的设备状态。
function rgDevices() {
 const item = sysItem(), page = systemPage()
 if (!item) return devicePools.length ? '' : page
 const end = systemMonitor.report(item.b, item.spec, 0, -1, !item.regular && item.diag).end
 const note = '<p class="note">这是登记启用之前窗口批次的采样和队列，不代表设备现在的状态。</p>'
 if (devicePools.length) return details('早期窗口采样与队列', note + page)
 if (!end) return details('设备 · 最近 7 天没有采样', note + page)
 return Date.now() / 1000 - end > 48 * 3600 ? details(`设备 · 最近一次采样 ${stamp(new Date(end * 1000).toISOString())} 北京时间`, note + page) : page
}
// 科研效能：只评研究过程，不放模型差值。口径见 registryCore.efficiency 和 doc/research/README.md。
function efficiencyPage() {
 const head = intro('运行与效能', '科研效能', `投入换来了多少结论，浪费在哪里。模型好不好见${a('benchmark', '模型评测')}。`)
 if (!researchBook) return head + rgAbsent()
 const e = registryCore.efficiency(researchBook, researchFeed, Date.now()), late = e.waits.filter(w => w.days !== null), share = registryCore.share
 const hours = n => n === null ? '暂不能算' : n.toFixed(1) + ' 卡时', open = e.waits.length, ready = e.waits.filter(w => w.ready).length
 const lead = !e.decided[1] ? '还没有登记研究问题。' : !open ? `${e.decided[1]} 个问题都有结论。`
  : `${e.decided[1]} 个问题${open === e.decided[1] ? '都' : `里有 ${open} 个`}还没有结论，其中 ${ready} 个已经有可用的比较，缺的是看证据后写决定。`
 const batches = list => list.length ? '第 ' + list.map(n => n ?? '？').join('、') + ' 批' : ''
 const line = (name, value, text) => [`<b>${name}</b>`, `<span class="rg-figure">${value}</span>`, text]
 const top = e.factors[0]?.[1] ?? 1, off = e.unmatched
 const wrong = off ? [off.feed.length ? `回传里的${batches(off.feed)}没有登记` : '', off.book.length ? `登记里的${batches(off.book)}没有回传，卡时没有计入` : ''].filter(Boolean) : []
 return head + `<section class="rg-block" aria-label="科研效能指标"><p class="rg-lead">${lead}</p>
  <p class="note${rgHours() >= 12 ? ' rg-stale' : ''}">${rgFresh()}${rgHours() >= 12 ? `，已 ${rgHours()} 小时没有更新` : ''}。${researchFeed ? `卡时来自 ${stamp(new Date(researchFeed.at * 1000).toISOString())} 的公开回传。` : '没有公开回传，卡时和等待时间暂不能算。'}</p>
  ${table(['指标', '读数', '怎么算'], [
   line('有结论的问题', share(e.decided), '当前决定有效的问题 ÷ 全部问题'),
   line('结论等了多久', late.length ? `最长 ${late[0].days.toFixed(1)} 天` : open ? '暂不能算' : '没有在等的', '没有结论的问题，从最早一批回传算到现在'),
   line('对照齐全的设计', share(e.controls), '必需对照都有可用比较的设计 ÷ 已有结果的网络设计。历史设计早于这条规则，缺强树不算违规'),
   line('没有产出的批次', share(e.lost), `中止或失败的批次 ÷ 已结束的网络批次。${e.lostBatches.length ? batches(e.lostBatches) + '，卡时没有公开，按未知处理' : ''}`),
   line('重跑', share(e.repeats) + (e.repeatHours !== null && e.repeats[0] ? `<small>${hours(e.repeatHours)}${e.total ? `，占全部卡时 ${(100 * e.repeatHours / e.total).toFixed(1)}%` : ''}</small>` : ''), `首次之后的执行 ÷ 已结束的网络批次。${a('system-monitor', '逐批原因')}`),
   line('事先登记的问题', e.unverified ? `已核实 ${e.planned.join(' / ')}，另有 ${e.unverified} 个待核实` : share(e.planned), '首次执行票据可核对的问题 ÷ 全部问题。补登不计入分子')], 'rg-table rg-metrics')}</section>
  <section class="rg-block" aria-label="卡时分布"><div class="linehead"><h2>卡时花在哪些方向</h2><span>${hours(e.total)}</span></div>
  ${e.factors.length ? table(['改动因素', '卡时', '占比'], e.factors.map(([k, n]) => [safe(rgFactorName(k)), n.toFixed(1),
   `<span class="rg-share"><svg viewBox="0 0 100 8" preserveAspectRatio="none" aria-hidden="true"><rect width="${(100 * n / top).toFixed(1)}" height="8"/></svg>${e.total ? (100 * n / e.total).toFixed(1) + '%' : '—'}</span>`]), 'rg-table rg-hours') : '<p class="note">暂不能算。</p>'}
  <p class="note">只含已回传的批次，强树和中止批次的卡时没有公开。${wrong.map(t => safe(t) + '。').join('')}</p></section>
  ${rgTrends(e)}
  ${open ? `<section class="rg-block" aria-label="等待结论"><div class="linehead"><h2>还没有结论的问题</h2><span>等得最久的在前</span></div>
  ${table(['问题', '可用比较', '等了多久', '已用卡时'], e.waits.map(w => [`<b>${rgLink(w.id, w.id + ' ' + rgName(rgFind(w.id)))}</b>`, w.ready ? w.ready + ' 组' : '没有', w.days === null ? '没有回传' : w.days.toFixed(1) + ' 天', w.hours === null ? '未知' : w.hours.toFixed(1)]), 'rg-table')}</section>` : ''}`
}
// 登记过但地图上没有节点的问题。节点由研究 Agent 立项时写或事后补写，这里如实列出，不替它猜一个。
function rgLoose() {
 const list = (researchBook?.questions ?? []).filter(q => !q.nodes.some(id => Object.hasOwn(algorithmIndex, id)))
 return list.length ? `<p class="rg-loose"><b>还没有归入地图的问题</b>　${list.map(q => rgLink(q.id, q.id + ' ' + rgName(q))).join('　')}</p>` : ''
}
// 算法地图：登记过的问题点亮节点。已有配对证据的节点保持原状态，只补上问题链接。
const rgNodeStatus = { support: 'early', oppose: 'negative', insufficient: 'mixed', needs_review: 'mixed', pause: 'coded', open: 'active' }
// 一个节点挂多个问题时，先看结论：方向相反记证据不足，都没有结论才算在研。
function rgNodes() {
 const all = {}
 for (const q of researchBook?.questions ?? []) for (const id of q.nodes) (all[id] ??= new Set()).add(rgNodeStatus[q.status])
 return Object.fromEntries(Object.entries(all).map(([id, set]) => {
  const told = ['early', 'negative', 'mixed', 'coded'].filter(s => set.has(s))
  return [id, set.has('early') && set.has('negative') ? 'mixed' : told[0] ?? 'active']
 }))
}
const rgOnNode = id => researchBook ? researchBook.questions.filter(q => q.nodes.includes(id)) : []
const rgNodeSection = id => {
 const list = rgOnNode(id)
 return list.length ? amSection('登记的研究问题', `<ul>${list.map(q => `<li>${rgLink(q.id, q.id + ' ' + rgName(q))} ${rgBadge(rgOutcome[q.status])}</li>`).join('')}</ul>`) : ''
}
// 07 §5.4。一级菜单五项。登记推导的现状和早期内容分在不同页面，旧链接照常可用。
const bmEarly = 'benchmark/yambda_5b/train_holdout'
// 归档一页之前先写明由哪一页接替它回答的问题，没有接替的不归档。对照表见 doc/research/README.md。
const archived = ['archive', 'process', 'timeline', 'decisions', 'routes']
const areaPages = {
 research: [['routes', '研究路线'], ['research', '研究问题'], ['archive', '早期档案']],
 benchmark: [['benchmark', '训练内比较'], ['benchmark/formal', '跨期与锁定'], ['benchmark/controls', '对照说明']],
 'system-monitor': [['system-monitor', '执行与设备'], ['research-health', '科研效能']]
}
const areaTab = { lines: 'routes', formal: 'benchmark/formal', controls: 'benchmark/controls' }
const areaOf = nav => archived.includes(nav) || nav === 'lines' ? 'research' : ['formal', 'controls'].includes(nav) ? 'benchmark' : nav === 'research-health' ? 'system-monitor' : nav
const areaTabs = nav => {
 const area = areaPages[areaOf(nav)], here = archived.includes(nav) ? 'archive' : areaTab[nav] ?? nav
 return area ? `<div class="area-pages" role="group" aria-label="本区页面">${area.map(([k, name]) => `<a href="#${k}"${k === here ? ' aria-current="page"' : ''}>${name}</a>`).join('')}</div>` : ''
}
// 档案页统一说明截止时间。手写内容取自己的复核日期，其余取早期数据里最晚的一次核对。
function archiveNote(nav, here) {
 if (!archived.includes(nav)) return ''
 const last = [statusInfo, pilotInfo, bridgeInfo, groupingInfo, ...followups.map(r => r.info), ...(monitorData?.batches ?? []).map(b => b.progress)]
  .map(x => x?.date).filter(Boolean).sort((x, y) => Date.parse(y) - Date.parse(x))[0]
 const until = here === nextRoute ? '第 61 批' : here === 'process' ? stamp(workPlan.reviewed).slice(0, 10) : here === 'routes/early' || here.startsWith('routes/line') ? mainlineCatalog.asOf : last ? stamp(last).slice(0, 10) : '登记启用之前'
 return `<p class="rg-archive" role="note"><b>早期档案</b>　内容截至 ${safe(until)}，不代表现状。现在的目标和结论见${a('home', '现状')}和${a('research', '研究问题')}。</p>`
}
function registryEvents(root) {
 root.addEventListener('change', event => {
  const el = event.target
  if (el.id === 'rg-task') rgTask = el.value
  else if (el.id === 'rg-all') rgAll = el.checked
  else return
  const id = el.id, at = scrollY
  render(true)
  $(id)?.focus({ preventScroll: true })
  window.scrollTo(0, at)
 })
}
// 研究主机从已核验回传自动生成的摘录。旧快照没有这一项时整节不显示，字段不认识时按没有处理。
function checkedFeed(feed) {
 return feed?.schema === 'research-feed-v1' && Number.isInteger(feed.at) && Array.isArray(feed.runs) && Array.isArray(feed.excluded) ? feed : null
}
function statusNow() {
 const head = note => `<section class="rh-now" aria-label="当前运行状态"><div class="linehead"><h2>当前运行状态</h2><span>${note}</span></div>`
 const item = sysItem()
 if (!item) return head('暂无同步记录') + '<p class="note">本次快照没有窗口批次，无法判断当前是否有实验在运行。</p></section>'
 const { spec, run, q } = item
 const hours = Math.max(0, Math.floor((Date.now() - Date.parse(run.date)) / 3600000))
 const age = hours < 48 ? hours + ' 小时' : Math.floor(hours / 24) + ' 天'
 const state = missionCore.batchState(run, q, overdue(run))
 const [label, tone] = msStateText[state]
 const rounds = trailRounds(), latest = rounds.find(n => n.key === spec.key)
 const valid = [...monitorData.batches.keys()].reverse().map(i => [systemCatalog.studies[i], monitorData.batches[i].progress])
  .find(([s, p]) => p.verified && !p.stop && !s.exclusion)?.[0]
 const roundLink = key => {
  const n = rounds.find(x => x.key === key)
  return n ? a('routes/evolution/' + key, evoTitle(n)) : a('pwm/window-study/' + key, windowTitle(systemCatalog.studies.find(s => s.key === key)))
 }
 const flying = state === 'running' ? `${q.started} 项执行中，${q.queued + q.reserved} 项排队` + startedArms(spec, run)
  : state === 'unknown' ? '未知：快照超过 2 小时未更新' : state === 'settling' ? `停发结清中：${q.started} 项在途记录，${q.reserved} 项预留`
  : state === 'waiting' ? `${q.queued + q.reserved} 项等待领取` : state === 'receipt' ? '全部结算，等待整批回执核验' : '无'
 const blocks = [
  run.stop ? `${a('timeline/window-study/' + spec.key, '最近一批技术中止')}，原因待核对（失败 ${q.failed} 项，未派发 ${q.queued} 项）` : '',
  ...workPlan.engineering.filter(e => e.state === 'blocked').map(e => `${safe(workLabels[e.work][0])}受阻：${safe(workNeeds[e.needs])}`)
 ].filter(Boolean)
 const plan = workView(workPlan, monitorData, systemCatalog.studies, Date.now() / 1000)
 const mission = missionState(), current = mission.current
 const ideas = algorithmCatalog.hypotheses.filter(h => h.priority === 'P0' && h.goals.includes(mission.ladder.current))
 const next = (plan.pending.length ? `任务计划待接续 ${plan.pending.length} 项 ` + a('process', '查看 →') : '任务计划里没有待派发的实验。' + a('process', '任务计划 →')) +
  (ideas.length ? `<div class="rh-ideas"><small>调研提出的 P0 假设（未排期）</small>${ideas.map(h => a('algorithm-map/' + h.id, h.id + ' ' + h.name)).join('')}</div>` : '')
 const cell = (k, v, wide = '') => `<div class="${wide}"><dt>${k}</dt><dd>${v}</dd></div>`
 return head(`最近一次同步 ${stamp(run.date)} 北京时间 · 距今 ${age}`) +
  `<p class="note">页面没有实时数据源。下面是最近一次同步的记录，不代表此刻设备上在做什么。本节只含早期窗口实验。</p><dl class="rh-now-grid">
  ${cell('运行状态', `<span class="am-status st-${tone}">${label}</span>`)}
  ${cell('当前科研目标', current ? `${safe(current.key)} · ${safe(current.stage.note)}${missionReported(current.key) ? '（记录已过，待核对）' : ''}` : '阶梯各级开发读数均已复验')}
  ${cell('当前研究主题', safe(missionProblem(current)), 'wide')}
  ${cell('最近研究轮次', roundLink(latest ? latest.key : spec.key) + `<small>${safe(windowQuestion(spec))}</small>`, 'wide')}
  ${cell('在途实验', flying)}
  ${cell('最近一次有效实验', valid ? roundLink(valid.key) : '暂无')}
  ${cell('当前阻塞问题', blocks.length ? `<ul>${blocks.map(x => `<li>${x}</li>`).join('')}</ul>` : '没有登记的阻塞', 'wide')}
  ${cell('下一步研究方向', next, 'wide')}
  </dl></section>`
}
// 历史评测范围的身份。切换范围和轮数时，这里与下面各节一起更新。
function healthScope(d, series, span) {
 const s = d.scope, rounds = d.rounds, anchors = s.anchors
 const contiguous = anchors.every((x, i) => !i || x === anchors[i - 1] + 1)
 const weeks = anchors.length === 1 ? `第 ${anchors[0]} 周` : contiguous ? `第 ${anchors[0]}–${anchors.at(-1)} 周` : `第 ${anchors.join('、')} 周`
 const rows = rounds.flatMap(r => r.rows)
 const settled = rows.filter(t => t.state === 'settled' || t.state === 'failed')
 const failed = settled.filter(t => t.state === 'failed' || t.exit_code).length
 const cut = rounds.map(r => r.date).filter(Boolean).sort((x, y) => Date.parse(x) - Date.parse(y)).at(-1)
 const task = s.task === 'drop_50' ? 'drop_50 · 未来四周合格播放是否下降过半' : s.task
 const total = series.find(x => x[0].scope.id === s.id)?.length ?? rounds.length
 const fact = (k, v) => `<div><dt>${k}</dt><dd>${v}</dd></div>`
 return `<dl class="rh-scope-facts">
  ${fact('数据集', safe(s.dataset))}${fact('任务', safe(task))}
  ${fact('时间窗口', `训练截至${weeks}（${anchors.length} 窗），第 ${s.holdout} 周留出`)}
  ${fact('研究轮次', `${healthRange(rounds)}<small>本范围共 ${total} 轮${span === 'all' ? '' : '，看最近 ' + span + ' 轮'}</small>`)}
  ${fact('契约版本', safe(s.contract))}
  ${fact('统计截止', cut ? stamp(cut) + ' 北京时间' : '缺失')}
  ${fact('有效样本', `完整轮次 ${rounds.filter(r => r.complete).length} / ${rounds.length}<small>结算训练 ${settled.length} 次，失败 ${failed}</small>`)}
 </dl>`
}

function interactions(){
 const main=$('paper')
 healthEvents(main)
 registryEvents(main)
 algorithmEvents(main)
 evoEvents(main)
 mlEvents(main)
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
 // 登记页的时间以登记和回传为准。
 if(researchBook&&(['home','benchmark','system-monitor','research-health','routes','routes/time'].includes(currentPath)||/^(research(\/|$)|routes\/[RS]-|benchmark\/[^/]+$)/.test(currentPath)&&currentPath!=='benchmark/formal')){
   footer.textContent=tag+rgFresh()
   return
 }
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
 if(['home','archive'].includes(currentPath)||document.querySelector('.route-summary')||currentPath==='routes/early'){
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
   const feed=checkedFeed(next.research),book=checkedBook(next.registry),
     feedChanged=JSON.stringify([feed,book])!==JSON.stringify([researchFeed,researchBook])
   const latest=checkFollowups(next.followups===undefined?[]:next.followups,pilot,bridge,grouping)
   const resources=await systemMonitor.validate(next.system,monitorSnapshot,systemCatalog,plans,
     [pilot,bridge,grouping,...latest.map(r=>r.info)],checkTraining,checksum)
   const devices=await systemMonitor.devices(next.devices,deviceSnapshot,book,checksum)
   const now=Math.floor(Date.now()/1000)
   const telemetryChanged=JSON.stringify(systemMonitor.visible(resources,now))!==JSON.stringify(monitorData)||
     JSON.stringify(systemMonitor.retainedDevices(devices,now))!==JSON.stringify(devicePools)
   const checkedReview=await matchesReview(pilot)
   const aligned=await checkedTreeRuns([bridge,grouping,...latest.map(item=>item.info)])
   const pilotChanged=JSON.stringify(pilot)!==JSON.stringify(pilotInfo)||JSON.stringify(bridge)!==JSON.stringify(bridgeInfo)||
     JSON.stringify(grouping)!==JSON.stringify(groupingInfo)||JSON.stringify(latest)!==JSON.stringify(followups)
   const start=!study, changed=telemetryChanged||pilotChanged||feedChanged||JSON.stringify(next.formal)!==JSON.stringify(statusInfo)||revision!==next.study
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
   researchFeed=feed
   researchBook=book
   pilotInfo=pilot
   bridgeInfo=bridge
   groupingInfo=grouping
   followups=latest
   setMonitor(resources,devices)
   treeRuns=aligned
   reviewMatches=checkedReview
   if(start)render(true)
   else if(changed&&(currentPath==='process'||/^research(\/|$)/.test(currentPath)||currentPath.startsWith('benchmark')||currentPath.startsWith('algorithm-map')||currentPath.startsWith('research-health')||currentPath.startsWith('system-monitor')||
     /^(pwm|timeline|decisions)\/window-study/.test(currentPath)||['home','archive'].includes(currentPath)||/^routes(\/|$)/.test(currentPath)||['round','timeline/round','decisions/round'].includes(currentPath)||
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
