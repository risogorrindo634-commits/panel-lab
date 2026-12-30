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

const healthCatalog={"policy":{"findings":0,"share":0.8,"window":5,"wins":0},"records":[{"configs":{"joint_E":"3744a18c1b2c3a8acc065dd84d1319683af759430403f7c1815e9078d51bbc7b","joint_J":"94949e496c86df4de2507ce796d30764f6e46c00d6a896d695fd63f6d9b84709","pwm_base":"325dbe220dcf407040a71fcdf424ead6d31d399b6d3bf7afff9cc44a79ef2765","pwm_block":"2fe517efffb249ed283d3f07b6adddbd5148571781c317375cc408ddd4dd5db6","pwm_mean":"6c530421a4d718521160ce9fc74fad0ef0430d2646cdab0e107949c47e32b4d3","pwm_no_conv":"52a510aaf024f2f341410284f5a70ada4c5cd758c879367bcf5935fc1a9c3490","pwm_single":"463790b3a3b4d4a34d9405324a3e140e9487c120d0166587416cfd0ca74c386b"},"contract":"1.4","key":"pilot","note":{"action":"pause","also":[],"hypothesis":"pilot","method":"structure","previous":[],"repeat":{},"reviewed":true,"stop":{"reference":"joint_J","rule":"all_below","within":null},"test":[["pwm_base","joint_J"]]},"primary":"pwm_base","release":"b560a054563ca1086112de4ee67b24e79094d310","scope":"y5b-weekly-v1-5w-346-h19","study":"b98f05b3980ae27a0fe297c3cc8c1bc831c657e234b838ee649f120dc44fa2df","topic":null,"working":"joint_J"},{"configs":{"joint_E":"3744a18c1b2c3a8acc065dd84d1319683af759430403f7c1815e9078d51bbc7b","joint_J":"94949e496c86df4de2507ce796d30764f6e46c00d6a896d695fd63f6d9b84709","pwm_base":"325dbe220dcf407040a71fcdf424ead6d31d399b6d3bf7afff9cc44a79ef2765","pwm_both_mean":"e5c9d552b877845fffe56fadd345d2293e0c8b90d701bf9643270aca2a5b8fd0","pwm_bridge_mean":"5171dc16ce07398e7f5158c9361a374afc207af416d72a784bdef244dfdd024e","pwm_local_mean":"64a9722753b9f28dc1f61204b56d4e3cd6ffa28207f0691e77962531b9a5142c","pwm_local_state":"d408b3cdbf046fe47cf0d7762831877d295b5b9a52717d982a5f7b19506fb411","pwm_mean":"6c530421a4d718521160ce9fc74fad0ef0430d2646cdab0e107949c47e32b4d3","pwm_readout_mean":"205d75203c0e9cc6e80f1d3e1ea1aa5ea3b2b07eda975e9425606849db556854"},"contract":"1.5","key":"bridge","note":{"action":"pause","also":[],"hypothesis":"bridge","method":"factorial","previous":["pilot"],"repeat":{},"reviewed":true,"stop":{"reference":"joint_J","rule":"all_below","within":null},"test":[["pwm_bridge_mean","pwm_base"]]},"primary":"pwm_bridge_mean","release":"e3b18806ca432ab84ab7e712a1b2531da20fc846","scope":"y5b-weekly-v1-5w-346-h19","study":"d670c7195b7f6d65cfb826049a8703c0cef787815de1a89c6b832680f4d87044","topic":null,"working":"joint_J"},{"configs":{"joint_E":"3744a18c1b2c3a8acc065dd84d1319683af759430403f7c1815e9078d51bbc7b","joint_J":"94949e496c86df4de2507ce796d30764f6e46c00d6a896d695fd63f6d9b84709","pwm_balanced_mean":"1e69c4df4cdb69bee8edbf854a032f32876c68580e3dd15ac2cce52927f2272e","pwm_mean":"6c530421a4d718521160ce9fc74fad0ef0430d2646cdab0e107949c47e32b4d3","pwm_single_mean":"4d0bf97e16755903ba1d9e0bca6e7ec3092972e6555874fa9db810b6f0fdafc4"},"contract":"1.5","key":"grouping","note":{"action":"pause","also":[],"hypothesis":"grouping","method":"capacity","previous":["bridge"],"repeat":{"pwm_mean":{"because":"control","source":"bridge"}},"reviewed":true,"stop":{"reference":"joint_J","rule":"all_below","within":null},"test":[["pwm_balanced_mean","pwm_mean"]]},"primary":"pwm_balanced_mean","release":"8b944009ac758f540d0d45f251f20c51b3152a2a","scope":"y5b-weekly-v1-5w-346-h19","study":"4a3985c2ef0d0547403bc6ca3662b793ec7f0efc2a09e9152ca3e6396de5f52e","topic":null,"working":"joint_J"},{"configs":{"joint_E":"3744a18c1b2c3a8acc065dd84d1319683af759430403f7c1815e9078d51bbc7b","joint_J":"94949e496c86df4de2507ce796d30764f6e46c00d6a896d695fd63f6d9b84709","pwm_delta1":"b2ad0e8ddc2e7cdcf6e59d2c13c0a3962268a93634e8286760a750e78f94e075","pwm_delta4":"0be510471b6efc26d04ff55b5c11ee8ec1eab38b5dfa369722c6973ff5ba1775","pwm_level1":"a887b551aee26e763ff0d1a2a22c660becc652cd3ed7124231df286f3a50b62e","pwm_level4":"76fdf7bdf247c81c0c6bfb854ce82b8b9dd33b5fe9d13b5220e4d18526c2f640","pwm_mean":"6c530421a4d718521160ce9fc74fad0ef0430d2646cdab0e107949c47e32b4d3","pwm_relative4":"7d400cc3a7db28646aa7ade0d204a92adc70a873d24be1d1506d1751859a8a79"},"contract":"1.5","key":"windows","note":{"action":"pause","also":[],"hypothesis":"windows","method":"factorial","previous":["grouping"],"repeat":{"pwm_mean":{"because":"control","source":"grouping"}},"reviewed":true,"stop":{"reference":"joint_J","rule":"all_below","within":null},"test":[["pwm_delta4","pwm_level4"]]},"primary":"pwm_delta4","release":"024763b9679b7bcd953ef3cbe7fce827e4d94e67","scope":"y5b-weekly-v1-5w-346-h19","study":"a84d4fdf3bd5fd2ab0685840b406ba525eb019ad1677ecb7f773cf09d0072455","topic":1,"working":"joint_J"},{"configs":{"joint_E":"3744a18c1b2c3a8acc065dd84d1319683af759430403f7c1815e9078d51bbc7b","joint_J":"94949e496c86df4de2507ce796d30764f6e46c00d6a896d695fd63f6d9b84709","pwm_grid_fixed":"1662f6f361c1ecdb7cd4c8baf4e7119c4b36e6b61e299a77bfaba14ffa892c32","pwm_grid_linear":"18b953d2311bf6d6e121fe2921769a1c20a7e7fb55f868641f4c0dce976f680f","pwm_grid_sparse":"cc7d97e81cc55cd3536d0a3a2791d7c19c113db0b0cec7392753a7ab7c93bdbf","pwm_mean":"6c530421a4d718521160ce9fc74fad0ef0430d2646cdab0e107949c47e32b4d3"},"contract":"1.5","key":"grid","note":{"action":"pause","also":[],"hypothesis":"grid","method":"ablation","previous":["windows"],"repeat":{"pwm_mean":{"because":"control","source":"windows"}},"reviewed":true,"stop":{"reference":"joint_J","rule":"all_below","within":null},"test":[["pwm_grid_sparse","pwm_mean"]]},"primary":"pwm_grid_sparse","release":"4a7a451f93c8096e77366cd269269d4162717b3f","scope":"y5b-weekly-v1-5w-346-h19","study":"67d8917ec88fe1b668583c765b9b0dd0a3473565ca1680f6f81c02a8541b8e0b","topic":2,"working":"joint_J"},{"configs":{"joint_E":"3744a18c1b2c3a8acc065dd84d1319683af759430403f7c1815e9078d51bbc7b","joint_J":"94949e496c86df4de2507ce796d30764f6e46c00d6a896d695fd63f6d9b84709","pwm_field0":"800d0834a9ee4e46eadc78820c225623e9348ea35019d64cf8d536b34febbddc","pwm_field1":"098daf522d58295c9631eba9f2aa496565134fa853a5937933e095cf48c90188","pwm_field11":"4abdf33b4e67c70d6cea64eb5eb2199f3fc1d6857fb3601e76ee9e68c4bf5d78","pwm_group1":"dc1f537cd8854c07005ee933797cf50e527af55b15a4c59d9d1552e70c43d6b9","pwm_group11":"c7b5aa27d39cb494401230874f64fefa2a7d788d821b4f9ca5f59f097502d040","pwm_mean":"6c530421a4d718521160ce9fc74fad0ef0430d2646cdab0e107949c47e32b4d3"},"contract":"1.5","key":"history","note":{"action":"pause","also":[],"hypothesis":"history","method":"factorial","previous":["grid"],"repeat":{"pwm_mean":{"because":"control","source":"grid"}},"reviewed":true,"stop":{"reference":"joint_J","rule":"all_below","within":null},"test":[["pwm_field11","pwm_group11"]]},"primary":"pwm_field11","release":"45bfb799367e3972593287534b1ffde5a396919a","scope":"y5b-weekly-v1-5w-346-h19","study":"575ee8d488ff1174708f6ff4cc05792cc63e3e51c73f4a44f17cacd49820816d","topic":3,"working":"joint_J"},{"configs":{"joint_E":"3744a18c1b2c3a8acc065dd84d1319683af759430403f7c1815e9078d51bbc7b","joint_J":"94949e496c86df4de2507ce796d30764f6e46c00d6a896d695fd63f6d9b84709","pwm_ff":"ab952471d03c360a9c0583485f33fa0ac642ff3b5885e89b0cae5d5a1e1479e5","pwm_fs":"080e4730e6546d9f59cf9384104052dfd8fb4638af8b72448d057d61965501b0","pwm_mean":"6c530421a4d718521160ce9fc74fad0ef0430d2646cdab0e107949c47e32b4d3","pwm_sf":"1228f9a079f4401c2d3e81f57d466a22a1602d44e81ed2fc42461c5c77d4619f","pwm_ss":"fb0b2a436783ddcb4ac6bbd3f32c13ad12c788e7145c40c75f83ab6fcfe48e9b","pwm_uu":"7e28f2eb94eff8ac4cc827e5c211a1e0a6993c07e7cafa625b0a2982168edf4a"},"contract":"1.5","key":"memory","note":{"action":"pause","also":[],"hypothesis":"memory","method":"factorial","previous":["history"],"repeat":{"pwm_mean":{"because":"control","source":"history"}},"reviewed":true,"stop":{"reference":"joint_J","rule":"all_below","within":null},"test":[["pwm_fs","pwm_ff"],["pwm_fs","pwm_ss"],["pwm_fs","pwm_uu"],["pwm_sf","pwm_ff"],["pwm_sf","pwm_ss"],["pwm_sf","pwm_uu"]]},"primary":"pwm_fs","release":"3213927a9c47dd9b92d9b01d9734a32e1382540b","scope":"y5b-weekly-v1-5w-346-h19","study":"02748c3d96b82d6c446819f04f9576bb00240404d7d87cb666de13c34197ac7a","topic":4,"working":"joint_J"},{"configs":{"joint_E":"3744a18c1b2c3a8acc065dd84d1319683af759430403f7c1815e9078d51bbc7b","joint_J":"94949e496c86df4de2507ce796d30764f6e46c00d6a896d695fd63f6d9b84709","pwm_combined":"3f2bd6415cf67f1e047570da025c8b0ebfc947ad8fcf465bac8391982eb5b139","pwm_flat":"fe9f249251b0bb1fe6e2eface50e41820442b56011b90bf7d2d3f967312b234c","pwm_mean":"6c530421a4d718521160ce9fc74fad0ef0430d2646cdab0e107949c47e32b4d3","pwm_opposite":"7ecd611efacbeff829f72059b0250a1fc7b97160dd27aab02c6101666635b7fa","pwm_recent":"1451eb06c9dc3d45c15d32f81bffeeeb46da5185bca6f8b0702ffc5371d11d9f","pwm_similar":"35138b9e2aa49f8eacf9590808514fafe6b81d0c86a7d9beb7c423cea65c1a74"},"contract":"1.5","key":"match","note":{"action":"pause","also":[],"hypothesis":"match","method":"factorial","previous":["memory"],"repeat":{"pwm_mean":{"because":"control","source":"memory"}},"reviewed":true,"stop":{"reference":"joint_J","rule":"all_below","within":null},"test":[["pwm_combined","pwm_recent"],["pwm_similar","pwm_flat"]]},"primary":"pwm_combined","release":"b7f65caa1cb25ed69b4c83a9615369a40231bdad","scope":"y5b-weekly-v1-5w-346-h19","study":"f74c3002c6620af599617a9441d8b75115f7b4352dcb853797fa279cfa9a0e6d","topic":5,"working":"joint_J"},{"configs":{"joint_E":"3744a18c1b2c3a8acc065dd84d1319683af759430403f7c1815e9078d51bbc7b","joint_J":"94949e496c86df4de2507ce796d30764f6e46c00d6a896d695fd63f6d9b84709","pwm_dynamic":"ce33f29f28e5a63b873036b477613c7a4a6d2985be3571d4e793fcb74dfad6f7","pwm_dynamic_raw":"06b24b0282f9b4102faed00ae256349bd2d617a928b51fe2a3add38eaab2d8da","pwm_fixed":"fa71f6ef843171db5c5579a9029f3ec3b5c5012d4b6986b8607d311ea2860459","pwm_fixed_raw":"974d61dfcc87ac415d51dd3b1df284d73ab21a479b3e09bd3b9e03d78da806be","pwm_mean":"6c530421a4d718521160ce9fc74fad0ef0430d2646cdab0e107949c47e32b4d3","pwm_scale":"afff05f5a698cb51906230c5c4555fba04b4e1ed4a4da68082a044900b7f8798"},"contract":"1.5","key":"pool","note":{"action":"pause","also":[],"hypothesis":"pool","method":"factorial","previous":["match"],"repeat":{"pwm_mean":{"because":"control","source":"match"}},"reviewed":true,"stop":{"reference":"joint_J","rule":"all_below","within":null},"test":[["pwm_dynamic","pwm_fixed"],["pwm_dynamic","pwm_scale"]]},"primary":"pwm_dynamic","release":"bea093073e8c3ffa263c3c79cf4ccfc566e419cb","scope":"y5b-weekly-v1-5w-346-h19","study":"20a95e7fb93a4e80cd9e481d79a4c347d5356a84ce51f5fd718101380bf6c63e","topic":7,"working":"joint_J"},{"configs":{"joint_E":"3744a18c1b2c3a8acc065dd84d1319683af759430403f7c1815e9078d51bbc7b","joint_J":"94949e496c86df4de2507ce796d30764f6e46c00d6a896d695fd63f6d9b84709","pwm_linked":"2b72e44c10e08aa5a06208de5f6e65471d4f5dc775ec18cdee96fac767f0a083","pwm_mean":"6c530421a4d718521160ce9fc74fad0ef0430d2646cdab0e107949c47e32b4d3","pwm_pooled":"debfcbd3b57286fa35fb574e43cabd257eb53d5124bc23be5110c88e6ee23850","pwm_shared":"f1458207e4c8232786f4d92f2ba8c9e86a7c5c318818b9a515756fabec6cecc7","pwm_values":"6a9e9a0b0c7b370da60629324514d11942f873a4ce77682910673f40de9ddb5a","pwm_weights":"1aa3e56b79cb6e38dbda8bebd455f3b512f6cc27220f7ebaf0de9fc86ee6918e"},"contract":"1.5","key":"axis","note":{"action":"pause","also":[],"hypothesis":"axis","method":"factorial","previous":["pool"],"repeat":{"pwm_mean":{"because":"control","source":"pool"}},"reviewed":true,"stop":{"reference":"joint_J","rule":"all_below","within":null},"test":[["pwm_linked","pwm_mean"],["pwm_linked","pwm_shared"]]},"primary":"pwm_linked","release":"dbb7886d1a3d050f3fe9346e02aeb8c2435f4cc9","scope":"y5b-weekly-v1-5w-346-h19","study":"8494efd15d6a92106bd2990a99e34649c88a3862d5b24cb34be7c0163dd653d6","topic":8,"working":"joint_J"},{"configs":{"joint_E":"3744a18c1b2c3a8acc065dd84d1319683af759430403f7c1815e9078d51bbc7b","joint_J":"94949e496c86df4de2507ce796d30764f6e46c00d6a896d695fd63f6d9b84709","pwm_mean":"6c530421a4d718521160ce9fc74fad0ef0430d2646cdab0e107949c47e32b4d3","pwm_volume_full":"b4678d9cdfcce7fcd78e402d57fccf22d187aea2b0eac9a37e48f38947af35f6","pwm_volume_profile":"6851a3f3967051317af9131558ec881128d3c2f46e744450f8b217718414abc0","pwm_volume_sorted":"46404f33e9e8cb00ff5cd461a621c4a21cf926606b28ae336378c9e11e750efc","pwm_volume_total":"cfbf48783ac2fa41375d84e2364bf1b53da5ed404fd15c141e91e7f6174c2fef","pwm_volume_zero":"2e82e0b0f57cb16d92c65c58a5fff713f36f33a45cce941932d504b1343db560"},"contract":"1.5","key":"volume","note":{"action":"pause","also":[],"hypothesis":"volume","method":"factorial","previous":["axis"],"repeat":{"pwm_mean":{"because":"control","source":"axis"}},"reviewed":true,"stop":{"reference":"joint_J","rule":"all_below","within":null},"test":[["pwm_volume_full","pwm_volume_zero"],["pwm_volume_full","pwm_mean"]]},"primary":"pwm_volume_full","release":"8c32f8667e6c20dfd5900e9d97b9ca9df38605f3","scope":"y5b-weekly-v1-5w-346-h19","study":"4a6ed9bcd73c07f4eaaa957018df377cf5df442679c66eef664b6abe95a1e169","topic":12,"working":"joint_J"},{"configs":{"joint_E":"3744a18c1b2c3a8acc065dd84d1319683af759430403f7c1815e9078d51bbc7b","joint_J":"94949e496c86df4de2507ce796d30764f6e46c00d6a896d695fd63f6d9b84709","pwm_mean":"6c530421a4d718521160ce9fc74fad0ef0430d2646cdab0e107949c47e32b4d3","pwm_paths_flat":"98055c234c81b27a30ccf8b218c85adfb4d3d8a2ab6c82fda4755dc2d2bbb388","pwm_paths_flat_point":"60af2416570c3aa5f9f5bfd89841eab0c9bfe15e7e95396b9f11c89e8d53b760","pwm_paths_learn_point":"221e842c4b5f858936eee407442503801c0af6cd88f372b1eb8dc180d5c53c17","pwm_paths_self":"2d2ec39f127a0fa4dc787c53877f690520f131648e64c22d3516cec22c35a4a2","pwm_paths_self_point":"5c71d869d199e312ca3747684f689532f8e3f2ed4120bf9aa5f1543f6b1e0bab"},"contract":"1.5","key":"paths","note":{"action":"pause","also":[],"hypothesis":"paths","method":"factorial","previous":["volume"],"repeat":{"pwm_mean":{"because":"control","source":"volume"}},"reviewed":true,"stop":{"reference":"joint_J","rule":"all_below","within":null},"test":[["pwm_paths_flat","pwm_mean"],["pwm_paths_flat","pwm_paths_self"]]},"primary":"pwm_paths_flat","release":"dd085e5b1a3f61c8a2ae527f82009dc3ea2d3bd7","scope":"y5b-weekly-v1-5w-346-h19","study":"b7fb534a8cc820cbf002aa32a65ef18250b6f5aca80470c26786c0c2c2eb3315","topic":13,"working":"joint_J"},{"configs":{"joint_E":"3744a18c1b2c3a8acc065dd84d1319683af759430403f7c1815e9078d51bbc7b","joint_J":"94949e496c86df4de2507ce796d30764f6e46c00d6a896d695fd63f6d9b84709","pwm_contrast_fixed_delta":"22df9e6de99af7beef95f948ea7cfef1814740ec1f35a4c8c2f4509fddc0c1a3","pwm_contrast_fixed_mean":"39386247be5383af55e7ba4290f96556c45374fcd44f122d50338874eba55a31","pwm_contrast_learn_delta":"4c623c79ac9ab9d181cfe5a57a6c11d9031b05d8cdc2ec6b01e1fb771fd38ae3","pwm_contrast_learn_mean":"61aaf7f67a56112a1863e37a332e12581c68c7da39250adc679c61830dc2d91c","pwm_contrast_spaced":"17e3a1b4a5c1c3bcd0489b440c6117ed9ec7cdb75518f92cf0fe51bda0b24e72","pwm_mean":"6c530421a4d718521160ce9fc74fad0ef0430d2646cdab0e107949c47e32b4d3"},"contract":"1.5","key":"contrast","note":{"action":"pause","also":[],"hypothesis":"contrast","method":"factorial","previous":["paths"],"repeat":{"pwm_mean":{"because":"control","source":"paths"}},"reviewed":true,"stop":{"reference":"joint_J","rule":"all_below","within":null},"test":[["pwm_contrast_learn_delta","pwm_mean"],["pwm_contrast_learn_delta","pwm_contrast_learn_mean"],["pwm_contrast_learn_delta","pwm_contrast_fixed_delta"]]},"primary":"pwm_contrast_learn_delta","release":"235b8b4243bd20f676940098afb5b8c42d63b38e","scope":"y5b-weekly-v1-5w-346-h19","study":"5d0535a8b1e7ff5f4ee2f9846d0215fae211b69646ed3b615483157f5c5e3c6a","topic":14,"working":"joint_J"},{"configs":{"joint_E":"3744a18c1b2c3a8acc065dd84d1319683af759430403f7c1815e9078d51bbc7b","joint_J":"94949e496c86df4de2507ce796d30764f6e46c00d6a896d695fd63f6d9b84709","pwm_mean":"6c530421a4d718521160ce9fc74fad0ef0430d2646cdab0e107949c47e32b4d3","pwm_refine_both":"4911eb467b82d7adc30efaf7847e9c477065aa7e07d6999455f7772af698c491","pwm_refine_global":"b4be61c892ab47b586d3d7294584f5af2bfa9b6fcafb18110d47228b832a8e11","pwm_refine_keys":"9a0c00b36900fddf4ce099888bc1e4b34b33926391cd4d1a660bc3c11a631cf6","pwm_refine_neither":"1a2f6a034f90837b1367d3ac1977d7784e85fc4052586df34cfdccd63a06b2a2","pwm_refine_values":"5b946371eba69d420a5ad2c0befdec39b0a0d353ab6d6f56342977d83cdf08f6"},"contract":"1.5","key":"refine","note":{"action":"pause","also":[],"hypothesis":"refine","method":"factorial","previous":["contrast"],"repeat":{"pwm_mean":{"because":"control","source":"contrast"}},"reviewed":true,"stop":{"reference":"joint_J","rule":"all_below","within":null},"test":[["pwm_refine_both","pwm_mean"],["pwm_refine_both","pwm_refine_neither"],["pwm_refine_both","pwm_refine_global"]]},"primary":"pwm_refine_both","release":"2c4838639d12f0d18fe3397099ea57702e1b98bf","scope":"y5b-weekly-v1-5w-346-h19","study":"3efaa93422b0b53cc8491ad0bc9397154d99e6c54475c7079d129dd2c9ee8456","topic":15,"working":"joint_J"},{"configs":{"joint_E":"3744a18c1b2c3a8acc065dd84d1319683af759430403f7c1815e9078d51bbc7b","joint_J":"94949e496c86df4de2507ce796d30764f6e46c00d6a896d695fd63f6d9b84709","pwm_delta1":"b2ad0e8ddc2e7cdcf6e59d2c13c0a3962268a93634e8286760a750e78f94e075","pwm_level1":"a887b551aee26e763ff0d1a2a22c660becc652cd3ed7124231df286f3a50b62e","pwm_mean":"6c530421a4d718521160ce9fc74fad0ef0430d2646cdab0e107949c47e32b4d3","pwm_volume_delta1":"031e15088bb32c18fa8a7a865d07b7b7054d3bf78e911598ec21bb663bae483f","pwm_volume_level1":"df062d401f1f37253ac024e5398591bbfa9b49608c0d0679ddd373c872217f51","pwm_volume_total":"cfbf48783ac2fa41375d84e2364bf1b53da5ed404fd15c141e91e7f6174c2fef"},"contract":"1.6","key":"weekpair","note":{"action":"pause","also":[],"hypothesis":"weekpair","method":"factorial","previous":["windows","volume"],"repeat":{},"reviewed":true,"stop":null,"test":[["pwm_volume_delta1","pwm_volume_total"],["pwm_volume_delta1","pwm_delta1"],["pwm_volume_delta1","pwm_volume_level1"]]},"primary":"pwm_volume_delta1","release":"68997c085e359252b6edc2667cd039199fed3d2f","scope":"y5b-weekly-v1-5w-346-h19","study":"ee7fa40c5d98a789487e2cb4c4345f56a7744f91c16e3602fda1233787b44d62","topic":16,"working":"joint_J"}],"replications":[],"schema":1};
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

const memoryLinks=[{"hits":[],"key":"pilot","matches":0},{"hits":[{"components":["pwm_base"],"key":"pilot","mechanisms":["pwm_state"],"pairs":[["pwm_base","joint_J"]],"roles":[],"status":"transfer"}],"key":"bridge","matches":1},{"hits":[],"key":"grouping","matches":0},{"hits":[],"key":"windows","matches":0},{"hits":[],"key":"grid","matches":0},{"hits":[{"components":[],"key":"windows","mechanisms":[],"pairs":[["pwm_delta4","pwm_level4"],["pwm_delta1","pwm_level1"],["pwm_delta4","joint_E"]],"roles":[],"status":"related"}],"key":"history","matches":1},{"hits":[],"key":"memory","matches":0},{"hits":[{"components":[],"key":"memory","mechanisms":[],"pairs":[["pwm_fs","pwm_ff"],["pwm_fs","pwm_ss"],["pwm_fs","pwm_uu"]],"roles":[],"status":"related"}],"key":"match","matches":1},{"hits":[{"components":[],"key":"grid","mechanisms":[],"pairs":[["pwm_grid_sparse","pwm_mean"],["pwm_grid_fixed","pwm_mean"],["pwm_grid_linear","pwm_mean"]],"roles":[],"status":"related"}],"key":"pool","matches":1},{"hits":[{"components":[],"key":"match","mechanisms":[],"pairs":[["pwm_combined","pwm_recent"],["pwm_similar","pwm_flat"],["pwm_combined","joint_E"]],"roles":[],"status":"related"},{"components":[],"key":"memory","mechanisms":[],"pairs":[["pwm_fs","pwm_ff"],["pwm_fs","pwm_ss"],["pwm_fs","pwm_uu"]],"roles":[],"status":"related"}],"key":"axis","matches":2},{"hits":[],"key":"volume","matches":0},{"hits":[{"components":[],"key":"axis","mechanisms":[],"pairs":[["pwm_linked","pwm_mean"],["pwm_linked","pwm_shared"],["pwm_linked","joint_E"]],"roles":[],"status":"related"},{"components":[],"key":"match","mechanisms":[],"pairs":[["pwm_combined","pwm_recent"],["pwm_similar","pwm_flat"],["pwm_combined","joint_E"]],"roles":[],"status":"related"},{"components":[],"key":"memory","mechanisms":[],"pairs":[["pwm_fs","pwm_ff"],["pwm_fs","pwm_ss"],["pwm_fs","pwm_uu"]],"roles":[],"status":"related"}],"key":"paths","matches":3},{"hits":[{"components":[],"key":"paths","mechanisms":[],"pairs":[["pwm_paths_flat","pwm_mean"],["pwm_paths_flat","pwm_paths_self"],["pwm_mean","pwm_paths_learn_point"]],"roles":[],"status":"related"},{"components":[],"key":"axis","mechanisms":[],"pairs":[["pwm_linked","pwm_mean"],["pwm_linked","pwm_shared"],["pwm_linked","joint_E"]],"roles":[],"status":"related"},{"components":[],"key":"match","mechanisms":[],"pairs":[["pwm_combined","pwm_recent"],["pwm_similar","pwm_flat"],["pwm_combined","joint_E"]],"roles":[],"status":"related"},{"components":[],"key":"memory","mechanisms":[],"pairs":[["pwm_fs","pwm_ff"],["pwm_fs","pwm_ss"],["pwm_fs","pwm_uu"]],"roles":[],"status":"related"}],"key":"contrast","matches":4},{"hits":[{"components":[],"key":"contrast","mechanisms":[],"pairs":[["pwm_contrast_learn_delta","pwm_contrast_fixed_delta"],["pwm_contrast_learn_delta","pwm_contrast_learn_mean"],["pwm_contrast_learn_delta","pwm_mean"]],"roles":[],"status":"related"},{"components":[],"key":"paths","mechanisms":[],"pairs":[["pwm_paths_flat","pwm_mean"],["pwm_paths_flat","pwm_paths_self"],["pwm_mean","pwm_paths_learn_point"]],"roles":[],"status":"related"},{"components":[],"key":"axis","mechanisms":[],"pairs":[["pwm_linked","pwm_mean"],["pwm_linked","pwm_shared"],["pwm_linked","joint_E"]],"roles":[],"status":"related"},{"components":[],"key":"match","mechanisms":[],"pairs":[["pwm_combined","pwm_recent"],["pwm_similar","pwm_flat"],["pwm_combined","joint_E"]],"roles":[],"status":"related"}],"key":"refine","matches":5},{"hits":[{"components":["pwm_delta1","pwm_level1"],"key":"windows","mechanisms":["pwm_span","pwm_window"],"pairs":[["pwm_delta1","pwm_level1"],["pwm_delta4","pwm_delta1"],["pwm_level4","pwm_level1"]],"roles":[],"status":"transfer"},{"components":["pwm_volume_total"],"key":"volume","mechanisms":["activity","pwm_volume"],"pairs":[["pwm_volume_total","pwm_volume_zero"],["pwm_volume_full","pwm_volume_total"],["pwm_volume_full","pwm_mean"]],"roles":[],"status":"transfer"}],"key":"weekpair","matches":2}];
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
 if(!d)return '<div class="rh-short">'+a('research-health/history','早期科研健康度 · 暂无可比轮次 →')+'</div>'
 const top=d.directions.find(x=>x.key!==researchHealth.unknown&&x.cardHours>0)
 const {risk,ledger:l,decisions:o}=d
 const text=top?safe(top.title)+'占 '+healthPct(top.fraction):'方向证据不足'
 const claim=o.covered?'复核到 '+o.findings.length+' 条新结论':'结论待核验'
 return '<a class="rh-short" href="#research-health/history"><span><b>早期科研健康度</b> 历史范围 '+safe(d.scope.dataset)+' · '+d.scope.anchors.length+' 窗 · '+healthRange(d.rounds)+' · 契约 '+d.scope.contract+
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
 return msg?'<p class="rh-live">全部范围的未完成批次（历史记录，不是实时状态）：'+msg+'。未核验的成绩不进入趋势和预警。</p>':''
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
   (r.window?windowOrigin(r.window):r.release?ext(repo+'/blob/'+r.release+'/doc/pwm/'+r.key+'.md','原方案'):'')+
   a('routes/evolution/'+r.key,'演进与算法节点')+'</div>'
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
   const touched=[...new Set(g.list.flatMap(r=>[...(healthTrail.get(r.key)??[])].filter(([,basis])=>basis!=='context').map(([id])=>id)))].sort()
   return '<details class="rh-direction"><summary>'+row+'</summary><div><p>'+links+'</p>'+
     (touched.length?'<div class="rh-touched"><span>涉及的算法节点</span>'+healthNodes(touched,16)+'</div>':'')+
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
 return '<section class="paper rh-section" id="rh-trends">'+healthPanelTitle('03','主候选的收益趋势',metric)+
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
 return '<section class="paper rh-section">'+healthPanelTitle('02','训练费用与重复实验',badge('含失败尝试'))+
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
 const title='早期科研健康度'
 if(!d)return intro('Panel Lab / 研究方法',title,'尚无可用的训练内研究记录。')+healthFormal(series)
 d.span=span
 healthTrail=trailIndex()
 const map=healthMap()
 const latest=series.at(-1)
 // 默认范围之后还有较新的范围时说清为什么没默认展示，避免把旧告警读成当前状态。
 const newer=series.slice(series.findIndex(s=>s[0].scope.id===d.scope.id)+1)
 const short=newer.filter(s=>s.filter(r=>r.complete).length<healthCatalog.policy.window).length
 const other=latest[0].scope.id!==d.scope.id?
   '<p class="rh-alt">另有 '+a('research-health/'+healthIndex(latest)+'/5',healthScopeLabel(latest[0])+' · '+healthRange(latest))+
     '，分开统计。默认展示最近达到风险样本量的范围'+(short?'；更新的 '+short+' 个范围完整轮次不足 '+healthCatalog.policy.window+'，不判风险':'')+'。</p>':''
 const sub='训练内留出 · '+healthScopeLabel(d)+' · '+healthRange(d.rounds)
 const nav='<div class="rh-nav" role="navigation" aria-label="评测分节">'+healthSections.map(([k,name])=>healthJump(k,name)).join('')+'</div>'
 const page='<div class="rh" data-span="'+span+'">'+intro('早期档案 / 科研健康度',title,'登记启用之前，窗口实验的投入、结论和重复。现在的统计见'+a('research-health','科研效能')+'。')+
   details('早期窗口实验的最后状态',statusNow())+
   '<section class="rh-history" aria-label="历史科研健康度"><div class="linehead"><h2>历史科研健康度</h2><span>历史评测范围 · '+sub+'</span></div>'+
   '<p class="note">下面的读数和预警只针对所选历史范围内已登记的研究轮次，不表示现在设备上出了故障。</p>'+
   healthControls(series,d,span)+healthScope(d,series,span)+other+'</section>'+nav+healthBrief(d,map)+
   healthBand('health','一　科研健康度','方向是否过度集中，收益和证据是否停滞，有没有无效重复，需要负责人做什么。',
     healthWellness(d,series)+healthStatusList(d,series)+healthOverview(d)+healthSignals(d)+
     '<div class="rh-correction" id="rh-sec-correction">'+healthCorrection(d)+'</div>'+healthDirections(d)+
     '<div id="rh-sec-costs">'+healthCosts(d)+'</div>')+
   healthBand('explore','二　科研探索能力','算法地图覆盖到哪里，本范围新看了什么，还有哪些高价值空白。',healthExplore(d,map))+
   healthBand('discover','三　算法发现能力','有效机制、历史最佳、复验与产出效率。训练内证据不能代替跨期判定。',
     healthDiscover(d,map)+'<div id="rh-sec-trends">'+healthTrends(d)+'</div>'+healthMethods(d))+
   healthBand('improve','四　科研自我改进能力','保留演进空间。',healthImprove(d))+
   healthBand('evidence','证据明细','逐批窗口、逐轮假设与行动、分阶段费用。',
     healthWindows(series)+
     (d.history[0]?.window?'<p class="rh-foot">同一留出范围内核对主候选，整批对照计入方向投入。方向按原方案补录。机制比较与选窗决定分别回放，未引入旧五窗强树。</p>':'')+
     healthAuditTrail(d)+healthFormal(series))+
   '<div class="rh-end">'+a('method','口径与公开证据')+' · '+ext(repo+'/blob/main/doc/research/health.md','指标、限制与登记方式')+
   '<p>只读观察，不给 RSI 打总分。研究趋势本身不能证明系统具备自我进化能力。</p></div></div>'
 return page
}

// 07§5.4。按科研导师的四个问题组织评测页。读数全部来自上面的风险核对和算法地图推导，
// 没有登记口径或证据不足的项标「待评测」，不另造指标，也不打总分。
const healthSections=[['health','科研健康度'],['explore','探索能力'],['discover','发现能力'],['improve','自我改进'],['evidence','证据明细']]
let healthTrail=new Map()

const healthBand=(key,title,lead,body)=>'<section class="rh-band" id="rh-sec-'+key+'" aria-labelledby="rh-h-'+key+'">'+
 '<header><h2 id="rh-h-'+key+'">'+title+'</h2><p>'+lead+'</p></header>'+body+'</section>'
const healthJump=(key,label)=>'<button type="button" class="rh-jump" data-rh-jump="'+key+'">'+label+'</button>'
// 指向研究历程：演进图会同时列出该轮的记录、决策和算法节点。
const healthRounds=list=>list.length?'<span class="rh-rounds">'+list.map(r=>'<a href="#routes/evolution/'+safe(r.key)+'" title="'+safe(healthTitle(r))+'">'+healthID(r)+'</a>').join('')+'</span>':''
const healthTile=(title,value,state,info,foot,tone='')=>'<article class="rh-tile'+(tone?' rh-'+tone:'')+'"><h3>'+title+(state?'<em>'+state+'</em>':'')+
 '</h3><strong>'+value+'</strong><p>'+info+'</p>'+(foot?'<div>'+foot+'</div>':'')+'</article>'
const healthNodes=(ids,limit=10)=>'<div class="am-chips">'+ids.slice(0,limit).map(id=>{
   const status=amEntry(id).status
   return '<a class="am-chip st-'+status+'" href="#algorithm-map/'+safe(id)+'" title="'+safe(amLabel(status))+'"><i aria-hidden="true">'+amGlyph[status]+'</i>'+safe(algorithmIndex[id].item.name)+'</a>'
 }).join('')+(ids.length>limit?'<small>另有 '+(ids.length-limit)+' 个</small>':'')+'</div>'

function healthMap(){
 const nodes=algorithmCatalog.nodes
 const readings=nodes.filter(n=>{const c=amEntry(n.id).counts;return c.pos+c.neg+c.mix>0})
 const effective=nodes.filter(n=>['stable','early'].includes(amEntry(n.id).status))
 // 两个节点若依据完全相同的读数，只算一个独立机制。
 const independent=new Set(effective.map(n=>amEntry(n.id).primary.filter(o=>!o.duplicateOf&&o.verdict!=='incomplete')
   .map(o=>o.signature).sort().join('|')||n.id)).size
 const gaps=nodes.map(n=>[amGap(n.id),n]).filter(x=>x[0]).sort((x,y)=>y[0]-x[0]||x[1].id.localeCompare(y[1].id)).map(x=>x[1])
 return {totals:algorithmResult.totals,readings,effective,independent,gaps,
   stable:effective.filter(n=>amEntry(n.id).status==='stable').length}
}

// 本范围首次触达的节点：它最早一次有批次读数就在所选轮次里。早期探索和跨期判定排在各轮之前。
function healthFresh(d){
 const order=new Map(Object.keys(B).map(n=>['early:'+n,Number(n)-1000]))
 order.set('formal',-500)
 const rounds=trailRounds(),main=rounds.filter(n=>!n.external)
 for(const n of rounds)order.set(n.key,n.external?main.filter(m=>Date.parse(m.r.date)<=Date.parse(n.r.date)).length+.5:n.r.number)
 const first=new Map()
 for(const [key,links] of healthTrail)for(const [id,basis] of links){
   if(basis!=='evidence'||!order.has(key))continue
   if(!first.has(id)||order.get(key)<order.get(first.get(id)))first.set(id,key)
 }
 const range=new Set(d.rounds.map(r=>r.key))
 return [...first].filter(([,key])=>range.has(key)).map(([id])=>id).sort()
}

function healthBrief(d,map){
 const {risk,decisions:o}=d
 const card=(key,title,question,value,info,tone='')=>'<button type="button" class="rh-brief-card'+(tone?' rh-'+tone:'')+'" data-rh-jump="'+key+'">'+
   '<span>'+title+'</span><small>'+question+'</small><strong>'+value+'</strong><em>'+info+'</em></button>'
 const tone=risk.insufficient||risk.unknowns?'na':{normal:'ok',review:'warn',pause:'hit'}[risk.level]
 return '<div class="rh-briefs" aria-label="导师速览">'+
   card('health','科研健康度','本历史范围有没有走偏、停滞或空转？',riskText(risk),'本范围近 '+risk.window.length+' 轮 · 三项预警触发 '+risk.fired+' 项 · 未知 '+risk.unknowns+' 项',tone)+
   card('explore','科研探索能力','看过多大的地方，还漏了什么？',healthPct(map.totals.explored/map.totals.total),
     '全部历史：算法地图已探索 '+map.totals.explored+' / '+map.totals.total+' · 高价值空白 '+map.gaps.length+' 个')+
   card('discover','算法发现能力','找到了多少站得住的东西？',map.independent+' 个机制',
     '全部历史独立有效（稳定 '+map.stable+'）· 本范围百卡时产出 '+(Number.isFinite(o.yieldRate)?num(o.yieldRate,2)+' 条':'证据不足'))+
   card('improve','科研自我改进','研究方法本身在变好吗？','待评测','本阶段保留演进空间，暂不建设评测体系','na')+
   '</div>'
}

function healthWellness(d,series){
 const {risk,ledger:l,decisions:o}=d
 const [A,Bs,C]=risk.signals
 const flag=s=>s.hit===null?['na',risk.insufficient?'样本不足':'证据不足']:s.hit?['hit','已触发']:['ok','未触发']
 const inWindow=healthRounds(risk.window)
 const best=d.curve.filter(t=>t.r.complete).at(-1)
 const stale=Number.isInteger(best?.stale)?best.stale?'最佳成绩（'+healthMetrics.find(([k])=>k===d.metric)[1]+'）已连续 '+best.stale+' 轮未刷新。':'最近一轮刷新或首次建立最佳。':'历史最佳证据不足。'
 const open=series.flatMap(s=>s.filter(r=>!r.complete))
 const stopped=open.filter(r=>r.stop)
 const todo=[stopped.length?'先核对 '+stopped.length+' 个中止批次的原因和账目':'',
   open.length-stopped.length?open.length-stopped.length+' 个批次仍在途或待核验':'',
   o.pending?o.pending+' 次停止条件触发后的行动待核实':''].filter(Boolean)
 const [at,av]=flag(A),[bt,bv]=flag(Bs),[ct,cv]=flag(C)
 return '<div class="rh-tiles">'+
   healthTile('方向集中',healthPct(A.value),av,'投入最高的方向：'+(risk.leader?safe(familyName(risk.leader)):'未确定')+'。提醒线 '+healthPct(A.threshold)+'。',
     (risk.leader?a('routes/branches/'+risk.leader,'查看该方向 →'):'')+inWindow,at)+
   healthTile('收益停滞',Bs.value===null||Bs.hit===null?'—':Bs.value+' 轮胜出',bv,'近 '+risk.window.length+' 轮中主候选六项全正的轮数。'+stale,inWindow,bt)+
   healthTile('证据停滞',C.value===null||C.hit===null?'—':C.value+' 条新增',cv,'近 '+risk.window.length+' 轮新增的可复核支持或排除结论。',
     healthRounds(risk.window.filter(r=>r.conclusion.fresh))||'<small>本窗口没有新增结论的轮次</small>',ct)+
   healthTile('无效重复',healthPct(o.suspectRate),Number.isFinite(o.suspectRate)?o.suspected?'需核对':'未发现':'证据不足',
     '疑似 '+o.suspected+' / 可判断 '+o.measurable+' 次。同配置复训 '+(l.repeated??0)+' 次（含必要对照），占卡时 '+healthPct(l.repeatShare)+'。',
     healthJump('costs','查看复训用途 ↓'),Number.isFinite(o.suspectRate)?o.suspected?'warn':'ok':'na')+
   healthTile('人工介入建议',riskText(risk),todo.length?todo.length+' 类待办':'','本范围：'+healthAdvice(risk)+(todo.length?'全部范围待办：'+todo.join('；')+'。':''),
     healthRounds(stopped)+healthJump('correction','整理纠偏意见 ↓'),risk.level==='pause'?'hit':risk.level==='review'||stopped.length?'warn':'ok')+
   '</div>'
}

function healthExplore(d,map){
 const fresh=healthFresh(d)
 const freshDims=new Set(fresh.map(amDimOf)).size
 const order=algorithmCore.statusOrder
 const rows=algorithmCatalog.dimensions.map(dim=>{
   const g=algorithmResult.groups[dim.id]
   let x=0
   const bar=order.map(s=>{
     const w=320*(g.counts[s]??0)/g.total,at=x
     x+=w
     return w?'<rect class="st-'+s+'" x="'+at+'" width="'+w+'" height="11"><title>'+amLabel(s)+' '+g.counts[s]+'</title></rect>':''
   }).join('')
   return '<li>'+a('algorithm-map/'+dim.id,dim.name)+'<svg viewBox="0 0 320 11" preserveAspectRatio="none" aria-hidden="true">'+bar+'</svg>'+
     '<b>'+g.explored+' / '+g.total+'</b></li>'
 }).join('')
 const legend=order.map(s=>amStatusBadge(s)+'<small>'+map.totals.counts[s]+'</small>').join('')
 const families=new Set(d.rounds.map(r=>r.direction).filter(x=>x!==researchHealth.unknown)).size
 const top=d.directions.find(x=>x.key!==researchHealth.unknown&&x.cardHours>0)
 const gaps=map.gaps.slice(0,8).map(n=>'<li>'+a('algorithm-map/'+n.id,n.name)+'<small>'+safe(amLabel(amEntry(n.id).status)+
   (amPriority(n.id)?' · '+amPriority(n.id)+' 假设部件':'')+(n.goals.includes('G0')?' · 面向 G0':''))+'</small></li>').join('')
 return '<div class="rh-tiles rh-three">'+
   healthTile('算法地图覆盖率',healthPct(map.totals.explored/map.totals.total),'全历史',
     map.totals.explored+' / '+map.totals.total+' 个机制节点有实验或在研记录。仅有代码不计。',a('algorithm-map','打开算法地图 →'))+
   healthTile('新方向探索数',fresh.length+' 个节点','本范围','首次有批次读数落在 '+healthRange(d.rounds)+' 的算法节点，分布在 '+freshDims+' 个研究维度。',
     fresh.length?healthNodes(fresh,6):'<small>本范围没有首次触达的节点</small>')+
   healthTile('方向多样性',families+' / '+branchFamilies.length+' 个方向',  '本范围',
     top?'投入最高的方向占 '+healthPct(top.fraction)+'。':'缺少可归类的结算。',healthStrip(d)+healthRounds(d.rounds))+
   '</div>'+
   '<div class="rh-split"><article><h3>各研究维度的覆盖与证据状态</h3><ol class="rh-dims">'+rows+'</ol><div class="rh-dim-legend">'+legend+'</div></article>'+
   '<article><h3>高价值研究空白　'+map.gaps.length+' 个</h3><p>尚无实验，且是 P0/P1 假设部件或调研标注高价值。排序与算法地图一致。</p>'+
   '<ol class="rh-gaps">'+gaps+'</ol>'+a('algorithm-map','在算法地图中查看全部空白 →')+'</article></div>'
}

function healthDiscover(d,map){
 const o=d.decisions
 const rate=map.readings.length?map.effective.length/map.readings.length:null
 const curve=d.curve.filter(t=>t.r.complete)
 const best=curve.at(-1),breaks=curve.filter(t=>t.record===t.r.number)
 const measure=healthMetrics.find(([k])=>k===d.metric)[1]
 const replicated=Number.isFinite(o.replicationRate)
 return '<div class="rh-tiles rh-three">'+
   healthTile('有效创新率',rate===null?'待评测':healthPct(rate),'全历史 · 训练内',
     '有已核验配对读数的 '+map.readings.length+' 个机制节点中，'+map.effective.length+' 个判为初步或稳定有效。',
     a('algorithm-map','查看节点状态 →'),rate===null?'na':'')+
   healthTile('历史最佳突破',breaks.length+' 次','本范围',
     best?.record?'最佳 R'+String(best.record).padStart(2,'0')+' · '+measure+' '+healthScore(best.best,d.metric)+'。最佳记录从该训练范围首轮算起。':'没有可追溯的历史最佳。',
     healthRounds(breaks.map(t=>t.r))+healthJump('trends','查看收益趋势 ↓'),best?.record?'':'na')+
   healthTile('独立有效机制',map.independent+' 个','全历史 · 训练内',
     '稳定有效 '+map.stable+' 个。依据完全相同读数的节点只算一个。',healthNodes(map.effective.map(n=>n.id),6))+
   healthTile('跨期复验',replicated?healthPct(o.replicationRate):'待评测','本范围',
     '通过 '+o.passes+' / 可判 '+o.judged+' 条，本范围新增结论 '+o.findings.length+' 条。',
     healthRounds(o.findings)+a('round','跨期验证记录 →'),replicated?'':'na')+
   healthTile('迁移成功率','待评测','','还没有按预登记口径完成的跨数据集迁移评测。VK-LSVD 批次是独立范围，结果不能折算成迁移成功率。',
     a('timeline/window-study/vt','VK-LSVD 批次记录 →'),'na')+
   healthTile('百卡时有效产出',Number.isFinite(o.yieldRate)?num(o.yieldRate,2)+' 条':'证据不足','本范围',
     '新增可复核结论 '+o.findings.length+' 条 ÷ 全部结算卡时 × 100。负结果计入，技术失败只计成本。',
     healthRounds(o.findings),Number.isFinite(o.yieldRate)?'':'na')+
   '</div>'
}

// 04 §4。只列快照的形成时间、版本和范围，供以后做历史版本对照。快照多不代表科研能力提高。
function healthSnapshots(){
 const stamp=t=>new Date(Date.parse(t)+8*3600e3).toISOString().slice(0,16).replace('T',' ')
 const names={memory:'研究记忆',deliveries:'失败批次明细',agent:'底层模型',environment:'执行环境'}
 const rows=[...snapshotCatalog].reverse().map(s=>[
   stamp(s.formed)+'<small>'+safe(s.kind)+(s.backfilled?' · 事后按提交补录':'')+'</small>',
   ext(repo+'/tree/'+s.commit,s.commit.slice(0,7)),
   s.batches+' 批<small>截至 '+code(s.last)+'</small>',
   code(s.parts.strategy)+'<small>经验库 '+code(s.parts.experience)+'</small>',
   ext(repo+'/blob/main/doc/snapshots/'+s.id+'.json','原始记录')])
 const head=['形成时间（北京）','代码版本','当时已登记','策略摘要','记录']
 const latest=snapshotCatalog.at(-1)
 return '<article class="rh-pending rh-snapshots"><h3>历史快照　'+snapshotCatalog.length+' 页</h3>'+
   '<p>保存当时的科研策略、经验库和算法空间，可以分别恢复、交叉组合，留给以后在相同模型和预算下比较。</p>'+
   table(head,rows.slice(0,5),'rh-grid')+(rows.length>5?details('更早的 '+(rows.length-5)+' 页',table(head,rows.slice(5),'rh-grid')):'')+
   (latest.unknown.length?'<p>仓库快照未记录'+latest.unknown.map(k=>names[k]).join('、')+'，按未知处理。运行期由研究工作区另行留存，不在本页公开。</p>':'')+
   '<p>'+a('process/decisions','逐轮决策记录 →')+'　'+ext(repo+'/blob/main/doc/algorithms/research.md#历史快照与决策追溯','恢复方法与记录口径')+'</p></article>'
}

function healthImprove(d){
 const last=d.history.at(-1)
 return '<article class="rh-pending"><strong>待评测</strong><p>系统能否改进自己的研究方法，目前没有登记过可复核的评测口径，也没有足够的对照记录。本阶段只保留位置，不用趋势图代替结论。</p>'+
   '<a class="rm-entry" href="#'+(last?.window?memoryPath(last.key):'research-health/memory')+'"><b>研究记忆</b><span>回看一轮提案能参考哪些旧证据，之后怎样取舍。这是将来评测自我改进的原始材料。</span><strong>按轮追溯 →</strong></a></article>'+healthSnapshots()
}

function healthScroll(key){
 const target=$('rh-sec-'+key)
 if(!target)return
 // 整理纠偏意见默认收起，跳过去时顺手打开。
 if(key==='correction')target.querySelector('details').open=true
 target.scrollIntoView({block:'start'})
}
function healthEvents(main){
 main.addEventListener('click',e=>{
   const jump=e.target.closest?.('[data-rh-jump]')
   if(jump)healthScroll(jump.dataset.rhJump)
 })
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

const systemCatalog={"designs":[{"contrasts":[["R","U"],["L","D"],["R","L"],["U","D"],["R","C"],["C","AV"],["R","AV"],["R","J"],["R","E"],["R","U","L","D"]],"design":[["joint_E","E","主力单网"],["joint_J","J","工作对照"],["pwm_local_scaled","R","相对四周均值，按个人波动缩放"],["pwm_volume_total","AV","仅四周总量"],["pwm_local_plain","U","相对四周均值，不缩放"],["pwm_lag_scaled","L","相对上周，按个人波动缩放"],["pwm_lag_plain","D","相对上周，不缩放"],["pwm_context","C","总量加波动与出席信息，不含偏差"]],"key":"rhythm","primary":"pwm_local_scaled"},{"contrasts":[["RT","RG"],["RB","RD"],["RT","RB"],["RG","RD"],["RD","RW"],["RD","AV"],["RW","AV"],["RT","RD"],["RT","AV"],["RT","J"],["RT","E"],["RT","RG","RB","RD"]],"design":[["joint_E","E","主力单网"],["joint_J","J","工作对照"],["pwm_return_both","RT","历史回访间隔和当前等待偏置"],["pwm_volume_total","AV","仅四周总量"],["pwm_return_duration","RG","仅历史间隔长度"],["pwm_return_risk","RB","仅当前等待偏置"],["pwm_return_days","RD","保留日序，不加间隔或等待偏置"],["pwm_return_bag","RW","周内忽略日期，仅保留每日数量集合"]],"key":"cadence","primary":"pwm_return_both"},{"contrasts":[["ZL","ZG"],["ML","MG"],["ZL","AV"],["ZL","ZR"],["ZL","ML"],["ZG","MG"],["ZG","AV"],["ZR","ZG"],["ZL","J"],["ZL","E"],["ZL","ZG","ML","MG"]],"design":[["joint_E","E","主力单网"],["joint_J","J","工作对照"],["pwm_projection_local","ZL","按正负方向投影到原组"],["pwm_volume_total","AV","仅四周总量"],["pwm_projection_shared","ZG","各组投影取均值广播"],["pwm_projection_magnitude","ML","绝对偏差投影到原组"],["pwm_projection_magnitude_shared","MG","绝对偏差投影取均值广播"],["pwm_projection_rotated","ZR","保留方向，循环错置一组"]],"key":"projection","primary":"pwm_projection_local"},{"contrasts":[["PS","PX"],["BS","BX"],["PS","BS"],["PX","BX"],["PS","PA"],["PA","AV"],["PX","AV"],["PS","AV"],["PS","J"],["PS","E"],["PS","PX","BS","BX"]],"design":[["joint_E","E","主力单网"],["joint_J","J","工作对照"],["pwm_align_same","PS","最近四周每天查询此前八周同一位置"],["pwm_volume_total","AV","仅四周总量"],["pwm_align_shift","PX","历史日位逐周错开"],["pwm_align_all","PA","可见此前八周全部出席日"],["pwm_align_binary_same","BS","同一日位，仅保留活跃与周龄"],["pwm_align_binary_shift","BX","逐周错位，仅保留活跃与周龄"]],"key":"weekalign","primary":"pwm_align_same"},{"contrasts":[["TH","TC"],["LH","LC"],["TH","LH"],["TC","LC"],["TH","TW"],["TW","AV"],["TC","TW"],["LC","TW"],["TH","AV"],["TH","J"],["TH","E"],["TH","TC","LH","LC"]],"design":[["joint_E","E","主力单网"],["joint_J","J","工作对照"],["pwm_boundary_half_step","TH","减半边界与严格指示"],["pwm_volume_total","AV","仅四周总量"],["pwm_boundary_half_smooth","TC","减半边界，无严格指示"],["pwm_boundary_level_step","LH","当前水平与严格指示"],["pwm_boundary_level_smooth","LC","当前水平，无严格指示"],["pwm_boundary_windows","TW","只给滑动四周总量和可见性"]],"key":"boundary","primary":"pwm_boundary_half_step"},{"contrasts":[["NX","NJ"],["NX","NI"],["NI","NR"],["NX","NR"],["NX","J"],["NX","E"]],"design":[["joint_E","E","主力单网"],["joint_J","J","工作对照"],["pwm_next_full","NX","历史分布预测与遮蔽重建，解冻后保留辅助目标"],["pwm_next_joint","NJ","六层块因果联合注意力，随机初始化"],["pwm_next_initialized","NI","迁移同窗历史权重，解冻后关闭辅助目标"],["pwm_next_random","NR","随机初始化，匹配冻结与学习率"]],"key":"next_full","primary":"pwm_next_full"},{"contrasts":[["TF","TX"],["BF","BX"],["TF","BF"],["TX","BX"],["TF","UF"],["UF","AV"],["TX","AV"],["TF","AV"],["TF","J"],["TF","E"],["TF","TX","BF","BX"]],"design":[["joint_E","E","主力单网"],["joint_J","J","工作对照"],["pwm_analog_follow","TF","两周片段与后续四周"],["pwm_volume_total","AV","仅四周总量"],["pwm_analog_rotated","TX","错配键与后续"],["pwm_analog_binary","BF","只按活跃日匹配"],["pwm_analog_binary_rotated","BX","活跃日匹配并错配后续"],["pwm_analog_uniform","UF","等权汇总后续"]],"key":"analog","primary":"pwm_analog_follow"},{"contrasts":[["QG","QM"],["QM","AV"],["QG","AV"],["QG","J"],["QG","E"]],"design":[["joint_E","E","主力单网"],["joint_J","J","工作对照"],["pwm_query_groups","QG","同一周的不同字段组分别打分"],["pwm_volume_total","AV","仅四周总量"],["pwm_query_mean","QM","同周字段组共用平均分数，保留选周能力"]],"key":"query","primary":"pwm_query_groups"},{"contrasts":[["LX","NX"],["LR","NR"],["LI","NI"],["LI","LR"],["LX","LI"],["LX","LR"],["LX","NJ"],["LX","E"],["LX","J"],["NI","NR"],["NX","NI"]],"design":[["joint_E","E","主力单网"],["joint_J","J","工作对照"],["pwm_next_full_lr","LX","完整预训练方案，只提高微调学习率"],["pwm_next_full","NX","预训练并保留解冻辅助，原学习率"],["pwm_next_joint","NJ","从零监督，提供学习率参照"],["pwm_next_initialized","NI","预训练并关闭解冻辅助，原学习率"],["pwm_next_random","NR","随机初始化，匹配冻结与原学习率"],["pwm_next_initialized_lr","LI","关闭解冻辅助，只提高微调学习率"],["pwm_next_random_lr","LR","随机初始化，只提高微调学习率"]],"key":"next_rate","primary":"pwm_next_full_lr"}],"preparations":[["yambda_5b","dense",[11,12,13,14,15,16,17,18,19]],["vk_lsvd","dense",[11,12,13,14,15,16,17,18,19,20]],["yambda_5b","disjoint_targets",[11,15,19]],["yambda_5b","recent",[16,17,18,19]],["vk_lsvd","disjoint_targets",[12,16,20]],["vk_lsvd","recent",[17,18,19,20]],["vk_lsvd","capacity",[20]],["yambda_5b","single",[19]],["yambda_5b","prior",[15]],["yambda_5b","first",[11]]],"selections":[{"decision":{"better_than_dense":[],"feedback_sha256":"9557c8c4ddc4f499e8a1b88d1726912ce8c2c2c4d6f305ffcfd69f2b4a9117e7","missing":[],"next_trial":null,"registrable":false,"selected":"dense","training_authorized":false},"members":["y9","y3","y4"],"sha256":"56ea93d838492e41607215694ec6fb50183a54bf146d94352b9d9fbaf6d675c8"}],"studies":[{"audit":"74d7f100ec93662556d394790dfe00d02fcb7d0db0ba0cc90443ce395b2ac65e","design":"weekpair","diagnostic_until":1797764950,"interval":300,"key":"y9","memory":{"retrieval":"549a9d8fd993fac8d0e85ce643759de471896b13d0bba833b6a849ca6ab47e5f","use":null,"visible":15},"pools":[8,8],"prep":0,"primary":"pwm_volume_delta1","proposal":"3b3aedb45f8ac63d3e9de46b9bb15845a9ac6deb58e1d32b5de56bce7cb25386","release":"68997c085e359252b6edc2667cd039199fed3d2f","study":"188d1c2f7fcdce761f69b40e95cc6e2133bf35bc8b9d47f764e67f18751f36e2","task":"drop_50","version":"1.6"},{"audit":"30a187225dab124540ed178b20499892b0b1d05d473c6ec35263df6fc861ccc2","design":"weekpair","diagnostic_until":0,"interval":300,"key":"y3","memory":{"retrieval":"8509ff6a4bc2f9bbaf10df69df2da46ab62de28f3a0806212f62abecf26ed3fe","use":[["weekpair","pwm_volume_delta1","pwm_volume_total"],["windows","pwm_delta1","pwm_level1"]],"visible":15},"pools":[8,8],"prep":2,"primary":"pwm_volume_delta1","proposal":"2323c9f58cc87ce3aa69d74f23d70e22d696c720b1543ed3b2694b4652447aed","release":"68997c085e359252b6edc2667cd039199fed3d2f","study":"3eaa2473dae6d809f58113b650686efb070543708de3a375875556af1ebc1448","task":"drop_50","version":"1.6"},{"audit":"81bc2089b160f392a95351fe5aba5d642c3eb04ed6891dcf31feb7c8a29dc963","design":"weekpair","diagnostic_until":0,"interval":300,"key":"y4","memory":{"retrieval":"53fdf4ff35e2f912fca402c0ab75332fb16eb5daad0c2345c3c51c4290d350a5","use":[["weekpair","pwm_volume_delta1","pwm_volume_total"],["windows","pwm_delta1","pwm_level1"]],"visible":15},"pools":[8,8],"prep":3,"primary":"pwm_volume_delta1","proposal":"7e8e2679bb10a6db1aec7cdf0c4fff23961338ee138ba65cf9d8a3c7e8aaab79","release":"68997c085e359252b6edc2667cd039199fed3d2f","study":"cca57a841a8b8df30184d4619e504a3e7898a6f3357e0023cfbf171315796393","task":"drop_50","version":"1.6"},{"audit":"26337aeccc3f5e2e85b548fcd2af535f1037af28012e802cf999e750ca05e1e3","design":"rhythm","diagnostic_until":0,"interval":300,"key":"y9r","memory":{"retrieval":"714456ea9dd277d37defc19d82ef11e072d6fa8a3b5bf734935c04247ca79c4b","use":[],"visible":15},"pools":[8,8],"prep":0,"primary":"pwm_local_scaled","proposal":"24ff8eebf343497a79b155cb0c7dc3af3f86cd84f89a9fdf2ffaabb0b98d76d7","release":"2dfb5fd8c42f49bbd208684707a54f6441f89514","study":"17c9e19fc7ac1f4fe936cf0977dd02bbc7428f3bfdd85dae24a054432d134936","task":"drop_50","version":"1.6"},{"audit":"5199dcad0372ffbe9ad742d02f23fbc61ee3919a43ecdac64ddbdcee1232d9a1","design":"weekpair","diagnostic_until":0,"interval":300,"key":"vc","memory":null,"pools":[8,8],"prep":6,"primary":"pwm_volume_delta1","proposal":"57661833d0a5e77ab6a2f5d4d28b8c4c8337e03d809c8ee14d1e527cc32951f6","release":"68997c085e359252b6edc2667cd039199fed3d2f","study":"9b2e0c291b2d94ef282c9c86d27b764fe0abe45570d13c61ccaebc39f565dc64","task":"drop_50","version":"1.6"},{"audit":"da503559698cb347e077e9ff110425534f51020552ae8e7a4b19f7b2bd59ff41","design":"cadence","diagnostic_until":0,"interval":300,"key":"y9c","memory":{"retrieval":"1dcfcc197dab34d836764da05a79858c70979a4649f431b379252e8c52315368","use":[],"visible":15},"pools":[8,8],"prep":0,"primary":"pwm_return_both","proposal":"39de2c8d55cb335362e23ecd7001e4f4611702fea5ee8e8059bfdbb10796a673","release":"773ac66d3d3725c619e1ba0d6b65d0ab68ddb346","study":"ff615e238121f1da8683b517ccfdb7b5c0faca1536042f95b0c9e06c3c683ec3","task":"drop_50","version":"1.6"},{"audit":"fb4b7f081c76651caef50df63fdf1462ea1d50a29519214d1972253af02f6fcb","design":"projection","diagnostic_until":0,"interval":300,"key":"y9z","memory":{"retrieval":"b07b0b410697b67a37db63df48f1b55181dadce8988009ca017272e4095f9f0d","use":[],"visible":15},"pools":[8,8],"prep":0,"primary":"pwm_projection_local","proposal":"a6dc7d2f563b7d07f71c887958a2629f58ab99cddc364d379788a02196d11aa8","release":"b223ff76ad0cf825d4cbf1f020c09a42930496a3","study":"f65929d1ac3a2fdab69c7ee41fb98819c35d9df822185c0c8fa86177cfe81bc1","task":"drop_50","version":"1.6"},{"audit":"c78afed1c1b0103e1202e311144b5b897776c9c76bb3eceaf0230fb607622e55","design":"weekalign","diagnostic_until":0,"interval":300,"key":"y9p","memory":{"retrieval":"4323b22b6ed46de75d3479143e73eefe8ed4889f29934b82be04283c02416f14","use":[],"visible":15},"pools":[8,8],"prep":0,"primary":"pwm_align_same","proposal":"f91e356f609b007c9bbd523674260311a35f742db469adea79f18cd0c28208d5","release":"9d1554c453227e38ea0793b83a168bc50806c21f","study":"2fe19fbdf8c8297303b63cd1b5b5b4a4ac4aa8697d8fca17388c64e15bfd8562","task":"drop_50","version":"1.6"},{"audit":"6869a7cfee688f963c8a433171c4a6af9ff0b8969b3b256023fb2269cb0d8f8e","design":"boundary","diagnostic_until":0,"interval":300,"key":"y9t","memory":{"retrieval":"56f90ce3d12f4b40ac2d39ed28587f5c6ecb4f4ac7fa088e6eab81fb1baaf03a","use":[],"visible":15},"pools":[6,8],"prep":0,"primary":"pwm_boundary_half_step","proposal":"c960f0fc77e9e0abcee30df944da5be0c81585f0c2b40ccbf7398e81572abd50","release":"0d5d4be2d1692085d4025a133345e8fbb8112c5e","study":"5705fab6daf00fb9672a96edcd2440d66e18b8873e36849729d0cb7c2bc85831","task":"drop_50","version":"1.6"},{"audit":"bd8123e0619d5900295a46a66e96f1a1c4423a574f5c9293544517ffab9c4f56","design":"boundary","diagnostic_until":0,"exclusion":"cutoff_and_device","interval":300,"key":"vt","memory":{"retrieval":"81848254d7c1da6130c69cc9eca42a41a823bcf23e41111bcf4fa81806444b8e","use":[],"visible":15},"pools":[6,8],"prep":6,"primary":"pwm_boundary_half_step","proposal":"b07f0e17100df2a61649c1b5b5519f49461413c8f948d02b84ea329b71d819cf","release":"0d5d4be2d1692085d4025a133345e8fbb8112c5e","same_window_as":"vc","study":"36673b38b8234dabac6c4954f80bf7d7f584ad9ae8873be545b007de5766ccec","task":"drop_50","version":"1.6"},{"audit":"344bb0c56ec0a4c4fa08638b92662b015a6dad272906f1b2d7edeccaab84c020","design":"next_full","diagnostic_until":0,"interval":300,"key":"yf","memory":{"retrieval":"d9ed6a7d0fa48dce06cae5e96f838344c1d43a3e93402651fa797943ca73b790","use":[],"visible":15},"pools":[6],"prep":7,"primary":"pwm_next_full","proposal":"d10e5f07505750fcf8f0bee48fa908f2814ee08dee13763d4d60ec6fb5c80e7e","release":"7d31c3bd2cd99b773a4dc1fb751a6f0891d2eac7","study":"ae797dc0f5dc57b65f3ec5cb46a37710744a5d1059d4656b044a2b35a0971a3c","task":"drop_50","version":"1.7"},{"audit":null,"design":"analog","diagnostic_until":0,"interval":300,"key":"y9a","memory":{"retrieval":"5bc5d77f8118542d90189ec9ccf44983cb8466c1011e95d2c80cdef543eae236","use":[],"visible":15},"pools":[6],"prep":0,"primary":"pwm_analog_follow","proposal":"17134d694e340a67e35766285963fec4868b0ae214cd2a958cbba06728135727","release":"6d5559e9f6d071ef8d14d4d775d9a786f2222eb1","study":"ebd2ad295256c0e24f4f2cd3ace715dc8f10f7bb6d577d1955035e830211cc96","task":"drop_50","version":"1.8"},{"after_failure":"28691d7e2b059671c36eca97d37f38a926b30b26b2495aaec1c1a237014e530b","audit":null,"design":"next_full","diagnostic_until":0,"interval":300,"key":"y15","memory":{"retrieval":"d064dce81204867c81b80902514b66c8cb098f837198e957eba3a37472cfb0d7","use":[],"visible":15},"pools":[8,8],"prep":8,"primary":"pwm_next_full","proposal":"de51d5434040c24103e0322ca4342545221bc55f98b2a8aee0551f0485aa2948","release":"4cc3c0352c5cae10a5986b3405179e1847ce9dae","study":"782ac565c89b7c468a9b48c7193fa58fb1fe4ad0f7d062000c941bbf6216bd9f","task":"drop_50","time_check_of":"yf","version":"1.9"},{"after_failure":"c00dd4520070f0caa08631c91937a8e1d67d5919c5102bb694d09e9254134f9d","audit":null,"design":"query","diagnostic_until":0,"interval":300,"key":"y3q","memory":{"retrieval":"356cd136c9a9ab056f8afec425b6d52205ad77392d3f58d0e878f9c1e4a9daa9","use":[],"visible":15},"pools":[8,8],"prep":2,"primary":"pwm_query_groups","proposal":"ea0a08682169aea30b22822918feabcbc6675336ece832a978a095bcc18432b6","release":"781204a8a3250159085d12b321ef8f286130f33a","study":"f68525d9bce056f4ce57c8491a8e2efa6e5a7061e369b341bfa3f02ae1046289","task":"drop_50","version":"1.9"},{"after_failure":"701fd22ec893b558a630c4088dcaeb59051fc4d7504e237a5da6ed1dbfc828d3","audit":"795fc619100289f39fd8b2987af46a44a4ed1f3f519a1a8a8899982eadd03c3b","design":"next_full","diagnostic_until":0,"interval":300,"key":"y11","memory":{"retrieval":"4c7570aa0713b18e0d7f0dfcbca915f4710d0780836b9b0d3efacf9f4d8ab0c7","use":[],"visible":15},"pools":[8,8],"prep":9,"primary":"pwm_next_full","proposal":"6c7823d015d91295a98181b1661e0ebee6bf350bff82a3545af34adf2cf70911","release":"0267833b3dc6e520bcc3cbde830306358c75bdce","study":"873277dcc35f5d88798923d975aed1797d107d04291fb211fc56ee21f1fcba73","task":"drop_50","time_check_of":"yf","version":"1.9"},{"audit":null,"design":"next_rate","diagnostic_until":0,"interval":300,"key":"y11lr","memory":{"retrieval":"f703e1099da3df147c91fe99c7ea8a1c0665064b3eb20f1a1ad36a37300d32ef","use":[],"visible":15},"paired_with":"y11","pools":[8,8],"prep":9,"primary":"pwm_next_full_lr","proposal":"ee148b339fa5a06161b1f2270a7fbc0580b51a5712719b39689828f19507b171","release":"23a475d9318ce17120cccca1bc673da5e065f280","study":"85c6fa916b4075ccf104c33618cbf3a7bd1bdc3f2f55e24e0de001db2b99ca18","task":"drop_50","version":"1.9"}]};
const workPlan={"engineering":[{"needs":"signed_feedback","since":"2026-12-21T12:39:34Z","state":"checking","work":"native_rounds"},{"needs":"paired_rate","since":"2026-12-21T17:27:58Z","state":"checking","work":"next_schedule"},{"needs":"linked_tasks","since":"2026-12-21T12:39:34Z","state":"implementing","work":"downstream"},{"needs":"time_limit","since":"2026-12-21T12:39:34Z","state":"investigating","work":"vk_capacity"},{"needs":"equivalence","since":"2026-12-21T01:57:22Z","state":"investigating","work":"input_preparation"},{"needs":"matched_evaluation","since":"2026-12-21T01:57:22Z","state":"blocked","work":"tree_reference"}],"experiments":[{"condition":"paired","dataset":"yambda_5b","design":"next_rate","index":15,"scope":"yfirst","version":"1.9","weeks":[11]}],"reviewed":"2026-12-22T00:38:58Z","schema":1,"task":"drop_50","version":"1.9"};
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
    next?nextLink():ext(repo+'/blob/main/doc/pwm/'+doc+'.md','方法与反例')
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

const windowHealth={"vt":{"configs":{"joint_E":"cb8e223e9728dfec0bc3b0802c70fbff772916eef06f7d3a5783b582b5175852","joint_J":"64d48d877c8669f62773d53668038a79d556eb441ef923616744af757fa8e2b5","pwm_boundary_half_smooth":"c21416890c3ddcce9470eb91f57619c45a111b1cc8bf4081dc5fb5aae844018e","pwm_boundary_half_step":"71ee393c8aa7895f82cb15e7c32a04f7ef13df5828cdd1ccc458233261dc3725","pwm_boundary_level_smooth":"6c1784c4db705489b48995d22aa3864672b04c833e5ac51c29321db250f34f25","pwm_boundary_level_step":"fbf27c2f1f6deefa0c2a605a80b0cd750c0c71440a8e337ae8900e162bbd5f88","pwm_boundary_windows":"6dcc94576387134a82bbc1ea81b5e4b747556970574d11adceb35ac1608a799a","pwm_volume_total":"91fb79c540ad81b4f7bac8d7a06253b42e05e574baf2ff3ba125f65e0094adbb"},"direction":"target","group":"d472d019f410c4671cf170fed005439ac0aae11428c3122c4fe27d681c7b2990","method":"factorial"},"y11":{"configs":{"joint_E":"cb8e223e9728dfec0bc3b0802c70fbff772916eef06f7d3a5783b582b5175852","joint_J":"64d48d877c8669f62773d53668038a79d556eb441ef923616744af757fa8e2b5","pwm_next_full":"d496f25a9a0fc6410c71e1e9db0873447907099887f29d9fe4406b870c7e6203","pwm_next_initialized":"931c092642cbc5f153cdc133d959537ac13ab0e0380fc5820751d89875aa48d0","pwm_next_joint":"ea001b1674ac35a6e6ac094a862d7ce757dd3e8ee928e237252cc434b737f681","pwm_next_random":"2027da13e0481b64976e0f003cc820ce75b2f550069a5027c6cffc2666955b17"},"direction":"target","group":"cb0d22d76473757c15a868d7f80f2c3edc122fc9675a6256309870ae88be1947","method":"ablation"},"y11lr":{"configs":{"joint_E":"cb8e223e9728dfec0bc3b0802c70fbff772916eef06f7d3a5783b582b5175852","joint_J":"64d48d877c8669f62773d53668038a79d556eb441ef923616744af757fa8e2b5","pwm_next_full":"d496f25a9a0fc6410c71e1e9db0873447907099887f29d9fe4406b870c7e6203","pwm_next_full_lr":"b1f178911e7ab68ae3d52af800683de6fbee7fee09c025811e0dd669c3f8bace","pwm_next_initialized":"931c092642cbc5f153cdc133d959537ac13ab0e0380fc5820751d89875aa48d0","pwm_next_initialized_lr":"cdead2705bb00f1688bbf22e9d3d90d50f5684e56d8d5d711a8f027baf18a881","pwm_next_joint":"ea001b1674ac35a6e6ac094a862d7ce757dd3e8ee928e237252cc434b737f681","pwm_next_random":"2027da13e0481b64976e0f003cc820ce75b2f550069a5027c6cffc2666955b17","pwm_next_random_lr":"05458224d5051d9aa15c0f13152d1ee8f0d48ee87e1060a9f09f38da27f48959"},"direction":"target","group":"4b7c6da6f37a562d67c32ad0df65db09321364e1a790aa4550f9e9aa039331e7","method":"ablation"},"y15":{"configs":{"joint_E":"cb8e223e9728dfec0bc3b0802c70fbff772916eef06f7d3a5783b582b5175852","joint_J":"64d48d877c8669f62773d53668038a79d556eb441ef923616744af757fa8e2b5","pwm_next_full":"d496f25a9a0fc6410c71e1e9db0873447907099887f29d9fe4406b870c7e6203","pwm_next_initialized":"931c092642cbc5f153cdc133d959537ac13ab0e0380fc5820751d89875aa48d0","pwm_next_joint":"ea001b1674ac35a6e6ac094a862d7ce757dd3e8ee928e237252cc434b737f681","pwm_next_random":"2027da13e0481b64976e0f003cc820ce75b2f550069a5027c6cffc2666955b17"},"direction":"target","group":"ab0b32ec26b752b3824798606c1982745886235da6530b9991d782b8ee07e42e","method":"ablation"},"y3":{"configs":{"joint_E":"3744a18c1b2c3a8acc065dd84d1319683af759430403f7c1815e9078d51bbc7b","joint_J":"94949e496c86df4de2507ce796d30764f6e46c00d6a896d695fd63f6d9b84709","pwm_delta1":"b2ad0e8ddc2e7cdcf6e59d2c13c0a3962268a93634e8286760a750e78f94e075","pwm_level1":"a887b551aee26e763ff0d1a2a22c660becc652cd3ed7124231df286f3a50b62e","pwm_mean":"6c530421a4d718521160ce9fc74fad0ef0430d2646cdab0e107949c47e32b4d3","pwm_volume_delta1":"031e15088bb32c18fa8a7a865d07b7b7054d3bf78e911598ec21bb663bae483f","pwm_volume_level1":"df062d401f1f37253ac024e5398591bbfa9b49608c0d0679ddd373c872217f51","pwm_volume_total":"cfbf48783ac2fa41375d84e2364bf1b53da5ed404fd15c141e91e7f6174c2fef"},"direction":"target","group":"b83bcdcec29e01bf2de3da644073f3b2b3b227dc6da4482002a50a749d73ab0d","method":"factorial"},"y3q":{"configs":{"joint_E":"3744a18c1b2c3a8acc065dd84d1319683af759430403f7c1815e9078d51bbc7b","joint_J":"94949e496c86df4de2507ce796d30764f6e46c00d6a896d695fd63f6d9b84709","pwm_query_groups":"b9783433787fb244c35839e18d68b545a6eb510995ae262c0fc54ad593711218","pwm_query_mean":"6a0a7906057a58be4212cad3ff1b7f5ff7b313b4916f3ae749706dcf0cf5e011","pwm_volume_total":"cfbf48783ac2fa41375d84e2364bf1b53da5ed404fd15c141e91e7f6174c2fef"},"direction":"field","group":"56d30fca120a073d6335affde22819df1bd928a03bbfb66a7c57d8c51045a406","method":"capacity"},"y4":{"configs":{"joint_E":"3744a18c1b2c3a8acc065dd84d1319683af759430403f7c1815e9078d51bbc7b","joint_J":"94949e496c86df4de2507ce796d30764f6e46c00d6a896d695fd63f6d9b84709","pwm_delta1":"b2ad0e8ddc2e7cdcf6e59d2c13c0a3962268a93634e8286760a750e78f94e075","pwm_level1":"a887b551aee26e763ff0d1a2a22c660becc652cd3ed7124231df286f3a50b62e","pwm_mean":"6c530421a4d718521160ce9fc74fad0ef0430d2646cdab0e107949c47e32b4d3","pwm_volume_delta1":"031e15088bb32c18fa8a7a865d07b7b7054d3bf78e911598ec21bb663bae483f","pwm_volume_level1":"df062d401f1f37253ac024e5398591bbfa9b49608c0d0679ddd373c872217f51","pwm_volume_total":"cfbf48783ac2fa41375d84e2364bf1b53da5ed404fd15c141e91e7f6174c2fef"},"direction":"target","group":"4b411c0950adaa60d144a3da46eae0b1e77fc623f361413f213bcd62bd3b7ba2","method":"factorial"},"y9":{"configs":{"joint_E":"3744a18c1b2c3a8acc065dd84d1319683af759430403f7c1815e9078d51bbc7b","joint_J":"94949e496c86df4de2507ce796d30764f6e46c00d6a896d695fd63f6d9b84709","pwm_delta1":"b2ad0e8ddc2e7cdcf6e59d2c13c0a3962268a93634e8286760a750e78f94e075","pwm_level1":"a887b551aee26e763ff0d1a2a22c660becc652cd3ed7124231df286f3a50b62e","pwm_mean":"6c530421a4d718521160ce9fc74fad0ef0430d2646cdab0e107949c47e32b4d3","pwm_volume_delta1":"031e15088bb32c18fa8a7a865d07b7b7054d3bf78e911598ec21bb663bae483f","pwm_volume_level1":"df062d401f1f37253ac024e5398591bbfa9b49608c0d0679ddd373c872217f51","pwm_volume_total":"cfbf48783ac2fa41375d84e2364bf1b53da5ed404fd15c141e91e7f6174c2fef"},"direction":"target","group":"40f62753eba1989fea97d0fca0155676157793922b80ac65af44dca970b71ed5","method":"factorial"},"y9a":{"configs":{"joint_E":"3744a18c1b2c3a8acc065dd84d1319683af759430403f7c1815e9078d51bbc7b","joint_J":"94949e496c86df4de2507ce796d30764f6e46c00d6a896d695fd63f6d9b84709","pwm_analog_binary":"03dfcde627c58913ec2087c691abf8a480bb81ad3a6284611ca582a6872c669f","pwm_analog_binary_rotated":"c98ae956c8e446062af39d1d96e531e1ae5321fbb94f3a6a300fe801ab5cc910","pwm_analog_follow":"9573473c0f6ab7225921b34600bc2eae2403103caefb054870c95ec90e34de81","pwm_analog_rotated":"9d01f44292605f2d64873784af247702b585087fe891e13edb3e7b421944bb0d","pwm_analog_uniform":"5fef0f785e5273408e4f1f2cbc70fa10c58b1477df2d16e790f816f5751d2341","pwm_volume_total":"cfbf48783ac2fa41375d84e2364bf1b53da5ed404fd15c141e91e7f6174c2fef"},"direction":"time","group":"b873f1b56b56847133d1d23d583a77fce5b6cb7326a8848daa184643d2a32593","method":"ablation"},"y9c":{"configs":{"joint_E":"3744a18c1b2c3a8acc065dd84d1319683af759430403f7c1815e9078d51bbc7b","joint_J":"94949e496c86df4de2507ce796d30764f6e46c00d6a896d695fd63f6d9b84709","pwm_return_bag":"5ac9152d92e7f71877d3d6d8020aec3de71b076ac1e160b12b564276b13a8e7d","pwm_return_both":"383b0295978b02fa8a3340f853a99ad700052b41821e7d4305c7fd15f66a0966","pwm_return_days":"5a0f118d69a7adfc0c4240e184fb11394e7042690756f58b4fa72df978599a69","pwm_return_duration":"d268bd3a8ea50f23383403d7236436858b873c7f0396779b35ba7d23c10b5c2b","pwm_return_risk":"e7846bf3dabaaae6bee5cf7375fb0363648b90c458a93718b45a64406bfbe6f4","pwm_volume_total":"cfbf48783ac2fa41375d84e2364bf1b53da5ed404fd15c141e91e7f6174c2fef"},"direction":"trajectory","group":"40f62753eba1989fea97d0fca0155676157793922b80ac65af44dca970b71ed5","method":"factorial"},"y9p":{"configs":{"joint_E":"3744a18c1b2c3a8acc065dd84d1319683af759430403f7c1815e9078d51bbc7b","joint_J":"94949e496c86df4de2507ce796d30764f6e46c00d6a896d695fd63f6d9b84709","pwm_align_all":"de6031336101346d768d27cf3afe7330afc1252ba1c0d4bfdcfcbe0b37753a90","pwm_align_binary_same":"1613451f12c3832dcf369626574bf3c74007d3529a62a8cb4e0aabfd5407414b","pwm_align_binary_shift":"80f597a19ff9d54e54a1cfbb07334f64684de96e66c1ec919032f4dda873baa8","pwm_align_same":"1c1c3bed1d0dc3b970390f044c290b09f6b5ac5850c914281f9232d915294a3b","pwm_align_shift":"205c29e908c9c88496684796cb3c89cbb1c5486b89908d85aebb36e2b97c2f6b","pwm_volume_total":"cfbf48783ac2fa41375d84e2364bf1b53da5ed404fd15c141e91e7f6174c2fef"},"direction":"time","group":"40f62753eba1989fea97d0fca0155676157793922b80ac65af44dca970b71ed5","method":"factorial"},"y9r":{"configs":{"joint_E":"3744a18c1b2c3a8acc065dd84d1319683af759430403f7c1815e9078d51bbc7b","joint_J":"94949e496c86df4de2507ce796d30764f6e46c00d6a896d695fd63f6d9b84709","pwm_context":"5dc726f558925599203e59343c3500b4c7dbd6b7f4e2b0716b9ab2f85c82b9eb","pwm_lag_plain":"929b26bb0e11afc719b1358d079e226b7e7c0a83a23b52d7f17f60ee304f0be0","pwm_lag_scaled":"804064f4730c4b7faf0cade92cf5be20c1d5cb1b9e2398c22157a2dba586bcdd","pwm_local_plain":"063e75fb3e2d36c7effef01ce03a725bff797408ee2e180b0fc74a1ea6d095c6","pwm_local_scaled":"8dc09e146792bdc0cc7d6db6bcb311468440015e0589d78355725e1b9c23839b","pwm_volume_total":"cfbf48783ac2fa41375d84e2364bf1b53da5ed404fd15c141e91e7f6174c2fef"},"direction":"trajectory","group":"40f62753eba1989fea97d0fca0155676157793922b80ac65af44dca970b71ed5","method":"factorial"},"y9t":{"configs":{"joint_E":"3744a18c1b2c3a8acc065dd84d1319683af759430403f7c1815e9078d51bbc7b","joint_J":"94949e496c86df4de2507ce796d30764f6e46c00d6a896d695fd63f6d9b84709","pwm_boundary_half_smooth":"cf8e10409bc235d79330cdb03e4dbddae5903a810bd608aa185a4fe5cdd3ea1a","pwm_boundary_half_step":"2c282f8f86cf37b852e6b3e49f19d26e70614ef7c03badabc23c872cb4fbecee","pwm_boundary_level_smooth":"c61c13181c69a3e16ad061b51f4ecc480ce71a0c674f6817f36548144670468a","pwm_boundary_level_step":"fb5ad23467dc61a680247ae2242fbce9eae7171e3dab8d001762040eddc69555","pwm_boundary_windows":"75cf52e22668d5bc0d319f626a5820e23dcc68e01329b8402a3aa1b2b4c20876","pwm_volume_total":"cfbf48783ac2fa41375d84e2364bf1b53da5ed404fd15c141e91e7f6174c2fef"},"direction":"target","group":"40f62753eba1989fea97d0fca0155676157793922b80ac65af44dca970b71ed5","method":"factorial"},"y9z":{"configs":{"joint_E":"3744a18c1b2c3a8acc065dd84d1319683af759430403f7c1815e9078d51bbc7b","joint_J":"94949e496c86df4de2507ce796d30764f6e46c00d6a896d695fd63f6d9b84709","pwm_projection_local":"28980e068921f86ca07099da43bd6daf7de903d34e9373c8fb69148523ebe488","pwm_projection_magnitude":"4b7840f796dec11359a93c63b662544dca48b7718d4dd803bc6859e0e4d10493","pwm_projection_magnitude_shared":"5a429707c8fb54ea12dd15d21754913a236f28e18be4f61fe8f545a355586ac3","pwm_projection_rotated":"5a6ca39eafa9bea4785d042c9046ff92048ea031db8d0d36b5e5d0d80c237920","pwm_projection_shared":"dfa3cded6d85edc1176d0a0d7f31f43b398a59b42e58df893f59c957da5f8805","pwm_volume_total":"cfbf48783ac2fa41375d84e2364bf1b53da5ed404fd15c141e91e7f6174c2fef"},"direction":"field","group":"40f62753eba1989fea97d0fca0155676157793922b80ac65af44dca970b71ed5","method":"factorial"},"yf":{"configs":{"joint_E":"cb8e223e9728dfec0bc3b0802c70fbff772916eef06f7d3a5783b582b5175852","joint_J":"64d48d877c8669f62773d53668038a79d556eb441ef923616744af757fa8e2b5","pwm_next_full":"d496f25a9a0fc6410c71e1e9db0873447907099887f29d9fe4406b870c7e6203","pwm_next_initialized":"931c092642cbc5f153cdc133d959537ac13ab0e0380fc5820751d89875aa48d0","pwm_next_joint":"ea001b1674ac35a6e6ac094a862d7ce757dd3e8ee928e237252cc434b737f681","pwm_next_random":"2027da13e0481b64976e0f003cc820ce75b2f550069a5027c6cffc2666955b17"},"direction":"target","group":"5c4fd50c724aafa5620bffc4b235c8760afe61b3626741270d93cb5b0fb98917","method":"ablation"}};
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

const windowMemory=[{"hits":[{"components":["pwm_volume_total","pwm_delta1","pwm_level1","pwm_volume_level1"],"key":"weekpair","mechanisms":["activity","pwm_span","pwm_volume","pwm_window"],"pairs":[["pwm_volume_delta1","pwm_delta1"],["pwm_volume_delta1","pwm_volume_level1"],["pwm_volume_delta1","pwm_volume_total"]],"roles":["pwm_volume_delta1"],"status":"transfer"},{"components":["pwm_delta1","pwm_level1"],"key":"windows","mechanisms":["pwm_span","pwm_window"],"pairs":[["pwm_delta1","pwm_level1"],["pwm_delta4","pwm_delta1"],["pwm_level4","pwm_level1"]],"roles":[],"status":"transfer"},{"components":["pwm_volume_total"],"key":"volume","mechanisms":["activity","pwm_volume"],"pairs":[["pwm_volume_total","pwm_volume_zero"],["pwm_volume_full","pwm_volume_total"],["pwm_volume_full","pwm_mean"]],"roles":[],"status":"transfer"}],"key":"scheduled","matches":3},{"hits":[{"components":["pwm_volume_total","pwm_delta1","pwm_level1","pwm_volume_level1"],"key":"weekpair","mechanisms":["activity","pwm_span","pwm_volume","pwm_window"],"pairs":[["pwm_volume_delta1","pwm_delta1"],["pwm_volume_delta1","pwm_volume_level1"],["pwm_volume_delta1","pwm_volume_total"]],"roles":["pwm_volume_delta1"],"status":"transfer"},{"components":["pwm_delta1","pwm_level1"],"key":"windows","mechanisms":["pwm_span","pwm_window"],"pairs":[["pwm_delta1","pwm_level1"],["pwm_delta4","pwm_delta1"],["pwm_level4","pwm_level1"]],"roles":[],"status":"transfer"},{"components":["pwm_volume_total"],"key":"volume","mechanisms":["activity","pwm_volume"],"pairs":[["pwm_volume_total","pwm_volume_zero"],["pwm_volume_full","pwm_volume_total"],["pwm_volume_full","pwm_mean"]],"roles":[],"status":"transfer"}],"key":"scheduled","matches":3},{"hits":[{"components":["pwm_volume_total","pwm_delta1","pwm_level1","pwm_volume_level1"],"key":"weekpair","mechanisms":["activity","pwm_span","pwm_volume","pwm_window"],"pairs":[["pwm_volume_delta1","pwm_delta1"],["pwm_volume_delta1","pwm_volume_level1"],["pwm_volume_delta1","pwm_volume_total"]],"roles":["pwm_volume_delta1"],"status":"transfer"},{"components":["pwm_delta1","pwm_level1"],"key":"windows","mechanisms":["pwm_span","pwm_window"],"pairs":[["pwm_delta1","pwm_level1"],["pwm_delta4","pwm_delta1"],["pwm_level4","pwm_level1"]],"roles":[],"status":"transfer"},{"components":["pwm_volume_total"],"key":"volume","mechanisms":["activity","pwm_volume"],"pairs":[["pwm_volume_total","pwm_volume_zero"],["pwm_volume_full","pwm_volume_total"],["pwm_volume_full","pwm_mean"]],"roles":[],"status":"transfer"}],"key":"scheduled","matches":3},{"hits":[{"components":["pwm_volume_total"],"key":"weekpair","mechanisms":["activity","pwm_volume"],"pairs":[["pwm_volume_total","pwm_mean"],["pwm_volume_delta1","pwm_volume_total"],["pwm_volume_level1","pwm_volume_total"]],"roles":[],"status":"transfer"},{"components":["pwm_volume_total"],"key":"volume","mechanisms":["activity","pwm_volume"],"pairs":[["pwm_volume_total","pwm_volume_zero"],["pwm_volume_full","pwm_volume_total"],["pwm_volume_full","pwm_mean"]],"roles":[],"status":"transfer"}],"key":"scheduled","matches":2},null,{"hits":[{"components":["pwm_volume_total"],"key":"weekpair","mechanisms":["activity","pwm_volume"],"pairs":[["pwm_volume_total","pwm_mean"],["pwm_volume_delta1","pwm_volume_total"],["pwm_volume_level1","pwm_volume_total"]],"roles":[],"status":"transfer"},{"components":["pwm_volume_total"],"key":"volume","mechanisms":["activity","pwm_volume"],"pairs":[["pwm_volume_total","pwm_volume_zero"],["pwm_volume_full","pwm_volume_total"],["pwm_volume_full","pwm_mean"]],"roles":[],"status":"transfer"}],"key":"scheduled","matches":2},{"hits":[{"components":["pwm_volume_total"],"key":"weekpair","mechanisms":["activity","pwm_volume"],"pairs":[["pwm_volume_total","pwm_mean"],["pwm_volume_delta1","pwm_volume_total"],["pwm_volume_level1","pwm_volume_total"]],"roles":[],"status":"transfer"},{"components":["pwm_volume_total"],"key":"volume","mechanisms":["activity","pwm_volume"],"pairs":[["pwm_volume_total","pwm_volume_zero"],["pwm_volume_full","pwm_volume_total"],["pwm_volume_full","pwm_mean"]],"roles":[],"status":"transfer"}],"key":"scheduled","matches":2},{"hits":[{"components":["pwm_volume_total"],"key":"weekpair","mechanisms":["activity","pwm_volume"],"pairs":[["pwm_volume_total","pwm_mean"],["pwm_volume_delta1","pwm_volume_total"],["pwm_volume_level1","pwm_volume_total"]],"roles":[],"status":"transfer"},{"components":["pwm_volume_total"],"key":"volume","mechanisms":["activity","pwm_volume"],"pairs":[["pwm_volume_total","pwm_volume_zero"],["pwm_volume_full","pwm_volume_total"],["pwm_volume_full","pwm_mean"]],"roles":[],"status":"transfer"}],"key":"scheduled","matches":2},{"hits":[{"components":["pwm_volume_total"],"key":"weekpair","mechanisms":["activity","pwm_volume"],"pairs":[["pwm_volume_total","pwm_mean"],["pwm_volume_delta1","pwm_volume_total"],["pwm_volume_level1","pwm_volume_total"]],"roles":[],"status":"transfer"},{"components":["pwm_volume_total"],"key":"volume","mechanisms":["activity","pwm_volume"],"pairs":[["pwm_volume_total","pwm_volume_zero"],["pwm_volume_full","pwm_volume_total"],["pwm_volume_full","pwm_mean"]],"roles":[],"status":"transfer"}],"key":"scheduled","matches":2},{"hits":[{"components":[],"key":"weekpair","mechanisms":["activity","pwm_volume"],"pairs":[["pwm_volume_delta1","pwm_delta1"],["pwm_volume_delta1","pwm_volume_level1"],["pwm_volume_delta1","pwm_volume_total"]],"roles":[],"status":"transfer"},{"components":[],"key":"volume","mechanisms":["activity","pwm_volume"],"pairs":[["pwm_volume_full","pwm_mean"],["pwm_volume_full","pwm_volume_zero"],["pwm_volume_full","joint_E"]],"roles":[],"status":"transfer"}],"key":"scheduled","matches":2},{"hits":[{"components":[],"key":"bridge","mechanisms":["pwm_state"],"pairs":[["pwm_bridge_mean","pwm_base"],["pwm_bridge_mean","joint_J"]],"roles":[],"status":"transfer"},{"components":[],"key":"pilot","mechanisms":["pwm_state"],"pairs":[["pwm_base","joint_J"]],"roles":[],"status":"transfer"}],"key":"scheduled","matches":2},{"hits":[{"components":["pwm_volume_total"],"key":"weekpair","mechanisms":["activity","pwm_volume"],"pairs":[["pwm_volume_total","pwm_mean"],["pwm_volume_delta1","pwm_volume_total"],["pwm_volume_level1","pwm_volume_total"]],"roles":[],"status":"transfer"},{"components":["pwm_volume_total"],"key":"volume","mechanisms":["activity","pwm_volume"],"pairs":[["pwm_volume_total","pwm_volume_zero"],["pwm_volume_full","pwm_volume_total"],["pwm_volume_full","pwm_mean"]],"roles":[],"status":"transfer"}],"key":"scheduled","matches":2},{"hits":[{"components":[],"key":"bridge","mechanisms":["pwm_state"],"pairs":[["pwm_bridge_mean","pwm_base"],["pwm_bridge_mean","joint_J"]],"roles":[],"status":"transfer"},{"components":[],"key":"pilot","mechanisms":["pwm_state"],"pairs":[["pwm_base","joint_J"]],"roles":[],"status":"transfer"}],"key":"scheduled","matches":2},{"hits":[{"components":["pwm_volume_total"],"key":"weekpair","mechanisms":["activity","pwm_volume"],"pairs":[["pwm_volume_total","pwm_mean"],["pwm_volume_delta1","pwm_volume_total"],["pwm_volume_level1","pwm_volume_total"]],"roles":[],"status":"transfer"},{"components":["pwm_volume_total"],"key":"volume","mechanisms":["activity","pwm_volume"],"pairs":[["pwm_volume_total","pwm_volume_zero"],["pwm_volume_full","pwm_volume_total"],["pwm_volume_full","pwm_mean"]],"roles":[],"status":"transfer"}],"key":"scheduled","matches":2},{"hits":[{"components":[],"key":"bridge","mechanisms":["pwm_state"],"pairs":[["pwm_bridge_mean","pwm_base"],["pwm_bridge_mean","joint_J"]],"roles":[],"status":"transfer"},{"components":[],"key":"pilot","mechanisms":["pwm_state"],"pairs":[["pwm_base","joint_J"]],"roles":[],"status":"transfer"}],"key":"scheduled","matches":2},{"hits":[{"components":[],"key":"bridge","mechanisms":["pwm_state"],"pairs":[["pwm_bridge_mean","pwm_base"],["pwm_bridge_mean","joint_J"]],"roles":[],"status":"transfer"},{"components":[],"key":"pilot","mechanisms":["pwm_state"],"pairs":[["pwm_base","joint_J"]],"roles":[],"status":"transfer"}],"key":"scheduled","matches":2}];
// 07§5.4。只统计离线摘录中实际可观测的卡和实际覆盖的进程区间，不补零。
const systemMonitor=(()=>{
 const assert=ok=>{if(!ok)throw Error('系统观测与登记、时间或历史不符')}
 const exact=(obj,keys)=>assert(obj&&typeof obj==='object'&&!Array.isArray(obj)&&
   Object.keys(obj).sort().join(' ')===keys.split(' ').sort().join(' '))
 const list=(xs,n)=>assert(Array.isArray(xs)&&xs.length===n)
 const count=(x,limit=Number.MAX_SAFE_INTEGER)=>Number.isSafeInteger(x)&&x>=0&&x<=limit
 const same=(a,b)=>JSON.stringify(a)===JSON.stringify(b)
 const ratio=(a,b)=>b>0?a/b:null
 const week=7*24*3600
 function recent(rows,cutoff){
   const kept=rows.filter(r=>r[0]>cutoff)
   // 窗口左侧的进程计数不再可用。只清首点差量，设备瞬时读数仍然有效。
   if(kept.length&&kept.length<rows.length)kept[0]=kept[0].slice(0,9).concat([0,0,0,0,0])
   return kept
 }
 // 保留已核对的原始快照用于比较和验摘要。显示时再按浏览器时间裁剪，断网也能过期。
 function visible(data,now){
   if(!data)return
   const cutoff=Math.max(data.at,now)-week
   const preparations=data.preparations.map(p=>p&&p[1]<=cutoff?[null,p[1],p[2],null]:p)
   const batches=data.batches.map(b=>({...b,pools:b.pools.map(rows=>recent(rows,cutoff)),
     phases:Date.parse(b.progress.date)/1000<=cutoff?b.phases.map(()=>null):b.phases}))
   return {...data,preparations,batches}
 }
 function series(rows,capacity,step,start,end,old=[]){
   assert(Array.isArray(rows)&&rows.length<=5760&&rows.length>=old.length)
   let last
   for(const [k,row] of rows.entries()){
     list(row,14)
     const [t,train,seen,own,load,inside,busy,used,total,ms,tracked,cpu,read,write]=row
     assert(row.every(x=>count(x))&&t>=start&&t<=end&&(!last||t-last[0]>=step-2)&&(k>=old.length||same(row,old[k])))
     assert(own<=train&&train<=capacity&&own<=seen&&seen<=capacity&&busy<=own)
     assert(busy<=inside&&inside<=busy*100&&load>=inside&&load-inside<=(seen-own)*100)
     assert(used<=total&&total<=own*1024*1024&&(!own===!total))
     assert(ms?last&&Math.abs(t-last[0]-ms/1000)<2&&ms>=step*1000-2000&&ms<=step*1500&&
       tracked<=Math.min(train,last[1]):!tracked)
     assert(cpu<=ms*4096&&Math.max(read,write)<=2**30&&(tracked||!cpu&&!read&&!write))
     last=row
   }
 }
 // 07 §5.4。迁移实验按公开批号关联。强树可以多一个训练进程，不能多一张卡。
 function retainedDevices(data,now){
   if(!data)return []
   const cutoff=Math.max(data.at,now)-week
   return data.pools.flatMap(p=>{
     const rows=recent(p.rows,cutoff)
     return rows.length?[{...p,rows,slots:p.slots.slice(-rows.length)}]:[]
   })
 }
 const devicePayload=d=>[1,d.at,d.pools.map(p=>[p.batch,p.pool,p.slots,p.cpu,p.rows])]
 async function devices(data,old,book,sha){
   if(data===undefined){assert(!old);return}
   exact(data,'schema at pools digest')
   assert(data.schema===1&&count(data.at,4102444800)&&data.at>0&&data.at>=(old?.at??0)&&Array.isArray(data.pools))
   const known=new Set([...(book?.flying??[]),...(book?.questions??[]).flatMap(q=>q.executions)].map(r=>r.batch))
   const key=p=>p.batch*16+p.pool
   const kept=new Map(retainedDevices(old,data.at).map(p=>[key(p),p]))
   let last=0
   for(const p of data.pools){
     exact(p,'batch pool slots cpu rows')
     assert(count(p.batch,1e9)&&p.batch>0&&count(p.pool,15)&&count(p.cpu,1))
     const id=key(p),before=kept.get(id)
     assert(id>last&&(!before||before.cpu===p.cpu))
     series(p.rows,16+p.cpu,300,data.at-week+1,data.at,before?.rows)
     list(p.slots,p.rows.length)
     assert(!before||same(p.slots.slice(0,before.slots.length),before.slots))
     assert(p.rows.length&&p.slots.every((size,i)=>count(size,16)&&size>0&&p.rows[i][2]<=size&&
       (!i||size===p.slots[i-1]||!p.rows[i][9])))
     assert(known.has(p.batch))
     kept.delete(id)
     last=id
   }
   assert(!kept.size&&await sha(JSON.stringify(devicePayload(data)))===data.digest)
   return data
 }
 function floats(values){
   const bytes=new Uint8Array(values.length*8),view=new DataView(bytes.buffer)
   values.forEach((x,i)=>view.setFloat64(8*i,x))
   return Array.from(bytes,b=>b.toString(16).padStart(2,'0')).join('')
 }
 // 03 §4.2。只承接已结清的费用记录，失败批次始终不产生模型成绩。
 function failedTransition(previous,successor){
   assert(previous.stop&&!previous.verified&&previous.study!==successor&&
     previous.predictions===0&&previous.queries===0&&previous.rows.some(r=>r.state==='failed'))
   const rows=previous.rows.map(r=>{
     assert(['queued','failed','settled'].includes(r.state))
     return [r.arm,r.seed,r.state,r.exit_code??null,r.state==='queued'?null:floats([r.card_hours])]
   })
   return ['closed-failure-v1',previous.study,successor,previous.date,rows]
 }
 function audit(rows,capacity=false,excluded=false){
   assert(!(capacity&&excluded))
   return rows.map(r=>{
     const values=capacity||excluded?[r.card_hours]:[r.card_hours,r.val_auc,r.val_ap]
     const hex=floats(values)
     return capacity||excluded?[excluded?'excluded':'capacity',r.arm,r.seed,r.receipt,r.expected_steps,hex]:
       [r.arm,r.seed,r.receipt,r.expected_steps,r.parameters,r.peak_bytes,hex]
   })
 }
 function payload(data){
   return [data.at,data.preparations,data.batches.map(b=>[b.progress.study,b.pools,b.phases])]
 }
 // 04 §4。独立设计不增加旧五窗的轮数。键冲突时拒绝选择任何一份。
 function plan(definitions,plans,spec){
   const found=plans.concat(definitions.designs??[]).filter(p=>p.key===spec.design)
   assert(found.length===1&&(!found[0].primary||found[0].primary===spec.primary))
   return found[0]
 }
 // 04 §4。同一末窗可有新问题，只共享训练视图，不能把容量批次改称模型验证。
 function studyWindow(definitions,spec){
   const fields=definitions.preparations[spec.prep]
   const i=definitions.studies.indexOf(spec)
   assert(i>=0)
   const prior=definitions.studies.slice(0,i).filter(s=>s.prep===spec.prep)
   const single={next_supervised:'pwm_next_joint',next_full:'pwm_next_full',next_rate:'pwm_next_full_lr'}
   const first=fields[1]==='first',earlier=first||fields[1]==='prior'
   const rate=spec.design==='next_rate'
   assert(rate===Object.hasOwn(spec,'paired_with')&&(earlier&&!rate)===Object.hasOwn(spec,'time_check_of'))
   assert((fields[1]==='single'||earlier)===Object.hasOwn(single,spec.design))
   if(earlier||fields[1]==='single'){
     const dense=definitions.preparations.filter(([d,k])=>d===fields[0]&&k==='dense')
     assert(dense.length===1)
     const full=dense[0][2]
     const options=first?full.slice(0,1):earlier?full.filter(w=>w+4<=full.at(-1)):full
     if(rate){
       // 04 §4。只链接原批次。下方照常核对独立身份、任务、版本和回执。
       assert(first&&['1.9','1.10','1.11','1.12'].includes(spec.version)&&prior.length===1&&spec.paired_with===prior[0].key&&
         prior[0].design==='next_full'&&!prior[0].exclusion&&
         prior[0].proposal==='6c7823d015d91295a98181b1661e0ebee6bf350bff82a3545af34adf2cf70911')
     }else if(earlier){
       const origin=definitions.studies.slice(0,i).filter(p=>p.key===spec.time_check_of)
       const old=origin[0]
       if(first){
         const anchors=definitions.studies.slice(0,i).filter(p=>p.time_check_of===spec.time_check_of&&
           same(definitions.preparations[p.prep].slice(0,2),[fields[0],'prior']))
         assert(['1.9','1.10','1.11','1.12'].includes(spec.version)&&anchors.length===1&&options[0]+4<=definitions.preparations[anchors[0].prep][2][0])
       }
       assert(['1.8','1.9','1.10','1.11','1.12'].includes(spec.version)&&spec.design==='next_full'&&!prior.length&&origin.length===1&&
         old.audit&&old.audit!==spec.audit&&!old.exclusion&&['task','design','primary'].every(k=>old[k]===spec[k])&&
         same(definitions.preparations[old.prep].slice(0,2),[fields[0],'single']))
     }
     assert(options.length&&same(options.slice(-1),fields[2])&&
       definitions.preparations.filter(([d,,w])=>d===fields[0]&&same(w,fields[2])).length===1&&
       spec.primary===single[spec.design]&&same(spec.memory?.use,[])&&!Object.hasOwn(spec,'same_window_as'))
     assert(prior.every(p=>Object.hasOwn(single,p.design)&&p.design!==spec.design&&p.audit&&p.audit!==spec.audit&&
       p.version===spec.version&&p.task===spec.task&&['key','study','proposal'].every(k=>p[k]!==spec[k])))
   }
   if(!Object.hasOwn(spec,'same_window_as')){
     if(fields[1]==='capacity')assert(!prior.length&&spec.design==='weekpair'&&spec.memory===null)
     return fields
   }
   const old=prior[0]
   assert(fields[1]==='capacity'&&prior.length===1&&old.key===spec.same_window_as&&
     old.design==='weekpair'&&old.memory===null&&old.audit&&old.audit!==spec.audit&&
     old.version===spec.version&&old.task===spec.task&&
     ['key','study','proposal'].every(k=>old[k]!==spec[k])&&
     spec.design==='boundary'&&spec.primary==='pwm_boundary_half_step'&&same(spec.memory?.use,[]))
   return [fields[0],'single',fields[2]]
 }
 async function validate(data,old,definitions,plans,history,checkTraining,sha){
   if(data===undefined){assert(!old);return}
   exact(data,'schema at preparations batches digest')
   assert(data.schema===1&&count(data.at,4102444800)&&data.at>0&&data.at>=(old?.at??0))
   const retained=visible(old,data.at)
   list(data.preparations,definitions.preparations.length)
   data.preparations.forEach((p,i)=>{
     const was=retained?.preparations[i]
     if(p===null){assert(!was);return}
     list(p,4)
     const [start,until,status,cpu]=p
     assert(count(until,data.at)&&until>0&&['done','running','failed'].includes(status))
     if(until<=data.at-week)assert(start===null&&cpu===null)
     else{
       assert(count(start,until)&&start>0)
       assert(cpu===null||count(cpu,(until-start+1)*4096))
     }
     if(was)assert((start===was[0]||(was[0]===null&&start!==null&&start<=was[1]))&&
       until>=was[1]&&(was[2]==='running'||same(was,p)))
   })
   assert(Array.isArray(data.batches)&&data.batches.length<=definitions.studies.length&&
     data.batches.length>=(old?.batches.length??0))
   const prior=history.slice()
   if(data.batches.length)assert(history.length===plans.length+3&&history.every(x=>x?.verified))
   for(const [i,b] of data.batches.entries()){
     exact(b,'progress pools phases')
     const spec=definitions.studies[i], run=b.progress, was=retained?.batches[i]
     const design=plan(definitions,plans,spec).design
     const parent=prior.at(-1),closed=Object.hasOwn(spec,'after_failure')
     if(closed){
       assert(i>0&&['1.9','1.10','1.11','1.12'].includes(spec.version)&&definitions.studies[i-1].audit===null&&
         await sha(JSON.stringify(failedTransition(parent,spec.study)))===spec.after_failure)
     }else assert(parent?.verified)
     assert(run&&/^\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ$/.test(run.date))
     const capacity=studyWindow(definitions,spec)[1]==='capacity'
     const excluded=Object.hasOwn(spec,'exclusion')
     assert(!excluded||(!capacity&&spec.exclusion==='cutoff_and_device'))
     checkTraining(run,parent,was?.progress,spec.study,design,'新窗口',prior.slice(0,-1).flatMap(p=>p.rows),capacity||excluded,closed,spec.version)
     if(was){
       const order={queued:0,reserved:1,started:2,settled:3,failed:3}
       assert(!was.progress.stop||run.stop)
       assert(was.progress.rows.every((r,k)=>order[r.state]<=order[run.rows[k].state]))
     }
     const end=Date.parse(run.date)/1000,prep=data.preparations[spec.prep]
     assert(prep?.[2]==='done'&&end>=prep[1]&&end<=data.at&&new Date(end*1000).toISOString().replace('.000','')===run.date)
     if(run.verified)assert(await sha(JSON.stringify(audit(run.rows,capacity,excluded)))===spec.audit)
     list(b.pools,spec.pools.length)
     b.pools.forEach((rows,j)=>{
       const cut=spec.diagnostic_until, oldRows=was?.pools[j]??[]
       assert(Array.isArray(rows)&&rows.length>=oldRows.length&&oldRows.every((x,k)=>same(x,rows[k])))
       assert(!rows.length||rows[0][0]>data.at-week)
       const index=rows.filter(r=>r[0]<=cut).length
       series(rows.slice(0,index),spec.pools[j],15,prep[1],Math.min(end,cut))
       series(rows.slice(index),spec.pools[j],spec.interval,Math.max(prep[1],cut+1),end)
     })
     list(b.phases,run.rows.length)
     b.phases.forEach((row,k)=>{
       if(was?.phases[k])assert(same(row,was.phases[k]))
       if(row!==null){
         assert(end>data.at-week)
         list(row,5)
         const sum=row.reduce((s,a)=>s+a,0)
         assert(run.rows[k].state==='settled'&&row.every(x=>count(x,['1.10','1.11','1.12'].includes(spec.version)?Number.MAX_SAFE_INTEGER:7200000))&&sum>0&&
           sum<=run.rows[k].card_hours*3600000+10)
       }
     })
     prior.push(run)
   }
   assert(await sha(JSON.stringify(payload(data)))===data.digest)
   for(const s of definitions.selections||[])selection(data,definitions,s.members[0])
   return data
 }
 function stats(rows,cap,step){
   const n=rows.length
   const sum=idx=>rows.reduce((a,r)=>a+r[idx],0)
   const seen=sum(2), own=sum(3), duration=sum(9)/1000
   const span=n?rows.at(-1)[0]-rows[0][0]:0
   const available=rows.reduce((s,r,i)=>s+(r[9]?Math.max(r[1],rows[i-1]?.[1]??0):0),0)
   const expected=n?Math.max(n,1+Math.round(span/step)):0
   return {n,expected,span,cap,seen,own,duration,coverage:ratio(seen,expected*cap),
     load:sum(4),work:sum(5),used:sum(7),total:sum(8),active:sum(6),
     linked:sum(10),possible:available,cpu:sum(10)?sum(11)/1000:null,
     read:sum(10)?sum(12):null,write:sum(10)?sum(13):null,
     latest:rows.at(-1),start:rows[0]?.[0],end:rows.at(-1)?.[0]}
 }
 function combine(parts,step=300){
   const sum=k=>parts.reduce((v,p)=>v+(p[k]??0),0)
   const own=sum('own'), seen=sum('seen'), linked=sum('linked')
   const ends=parts.filter(p=>p.n).map(p=>p.end), starts=parts.filter(p=>p.n).map(p=>p.start)
   // 一个节点断线不能缩短该节点的应采区间。多机时共用整个观测跨度。
   const span=ends.length?Math.max(...ends)-Math.min(...starts):0
   const ticks=ends.length?Math.max(1+Math.round(span/step),...parts.map(p=>p.n)):0
   const expected=ticks*sum('cap')
   return {load:ratio(sum('load'),seen),work:ratio(sum('work'),own),occupancy:ratio(own,seen),
     active:ratio(sum('active'),own),memory:ratio(sum('used'),sum('total')),seen,own,
     cpu:linked?sum('cpu'):null,read:linked?sum('read'):null,write:linked?sum('write'):null,
     linked,possible:sum('possible'),coverage:ratio(seen,expected),
     start:starts.length?Math.min(...starts):null,end:ends.length?Math.max(...ends):null}
 }
 // 07 §5.4。末次只取每个节点的一条记录。按半个采样周期对齐，不能用断线前的数据凑足设备。
 function lastReadings(groups,step,end){
   if(!end)return null
   const rows=groups.map(g=>g.latest).filter(row=>row&&end-row[0]<=step/2)
   const sum=i=>rows.reduce((s,row)=>s+row[i],0)
   const seen=sum(2),own=sum(3),cap=groups.reduce((s,g)=>s+g.cap,0)
   return {start:Math.min(...rows.map(row=>row[0])),end,matched:rows.length,nodes:groups.length,
     cap,seen,unseen:cap-seen,own,active:sum(6),train:sum(1),load:ratio(sum(4),seen),work:ratio(sum(5),own)}
 }
 function report(batch,spec,minutes=0,pool=-1,diagnostic=false){
   const step=diagnostic?15:spec.interval
   const streams=batch.pools.map(s=>s.filter(r=>(r[0]<=spec.diagnostic_until)===diagnostic))
   const latest=Math.max(0,...streams.map(s=>s.at(-1)?.[0]??0))
   const cutoff=minutes?latest-minutes*60:0
   const groups=streams.flatMap((series,i)=>{
     if(pool!==-1&&pool!==i)return []
     const rows=series.filter(r=>r[0]>=cutoff).map((r,k)=>k?r:r.slice(0,9).concat([0,0,0,0,0]))
     const slots=spec.sampleSizes&&rows.length?spec.sampleSizes[i].slice(-rows.length):null
     return [{i,rows,slots,...stats(rows,spec.pools[i],step)}]
   })
   const result=combine(groups,step)
   // 采样范围切换时，断档内何时扩卡未知。保留按实际卡次计算的均值，不能推算整段覆盖率。
   if(groups.some(g=>g.slots&&g.slots.some(n=>n!==g.cap))){
     result.variable=true
     result.coverage=null
   }
   for(const g of groups)g.expected=result.end?Math.max(g.n,1+Math.round((result.end-result.start)/step)):0
   return {groups,step,...result,latest:lastReadings(groups,step,result.end)}
 }
 // 07§5.4。长曲线保留全部折线坐标，按相邻区段的极值限制可交互圆点数。
 function markers(rows,get,limit=96){
   const indices=new Set()
   const width=Math.max(1,Math.ceil(rows.length/Math.floor(limit/2)))
   for(let start=0;start<rows.length;start+=width){
     let lo=-1,hi=-1
     for(let i=start;i<Math.min(start+width,rows.length);i++){
       const value=get(rows[i])
       if(!Number.isFinite(value))continue
       if(lo<0||value<get(rows[lo]))lo=i
       if(hi<0||value>=get(rows[hi]))hi=i
     }
     if(lo>=0){indices.add(lo);indices.add(hi)}
   }
   return indices
 }
 function queue(progress){
   const q={settled:0,failed:0,reserved:0,started:0,queued:0,cost:0}
   for(const row of progress.rows){q[row.state]++;q.cost+=row.card_hours??0}
   return q
 }
 // 04 §4。只读已经登记且各批都到齐的选择。展示回传指标的配对方向，不产生新的决定。
 function selection(data,definitions,key){
   const set=definitions.selections?.find(x=>x.members.includes(key))
   if(!set||!data)return null
   const rows=[],{decision}=set
   let origin=null
   for(const k of set.members){
     const i=definitions.studies.findIndex(s=>s.key===k), spec=definitions.studies[i]
     const run=data.batches[i]?.progress
     if(!run?.verified||run.stop||spec.exclusion)return null
     const [dataset,kind,weeks]=definitions.preparations[spec.prep]
     assert(spec.audit&&run.study===spec.study&&!['capacity','single','prior','first'].includes(kind))
     const scope=[dataset,weeks.at(-1),spec.version,spec.release,spec.task,spec.design,spec.primary]
     if(!origin){assert(kind==='dense');origin={scope,base:run.rows}}
     const {base}=origin
     assert(same(scope,origin.scope)&&run.rows.length>0&&run.rows.length===base.length)
     let auc=0,ap=0,both=0
     run.rows.forEach((r,j)=>{
       const ref=base[j]
       assert(r.arm===ref.arm&&r.seed===ref.seed&&r.parameters===ref.parameters)
       const a=r.val_auc>ref.val_auc,b=r.val_ap>ref.val_ap
       auc+=Number(a);ap+=Number(b);both+=Number(a&&b)
     })
     const n=run.rows.length
     assert(decision.better_than_dense.includes(kind)===(both===n))
     rows.push({key:k,prep:spec.prep,kind,auc,ap,both,n,hours:queue(run).cost,
       chosen:kind===decision.selected,steps:run.rows[0].expected_steps})
   }
   assert(rows.filter(r=>r.chosen).length===1)
   return {rows,sha:set.sha256}
 }
 // 03 §4。分母仅含有完整分段的成功项。各阶段 P90 取升序第 ceil(0.9n) 个值，不能相加。
 function timing(batch){
   const rows=batch.phases.filter(r=>r!==null)
   if(!rows.length)return null
   const reduce=values=>{
     values.sort((a,b)=>a-b)
     const total=values.reduce((a,b)=>a+b,0)
     return {total,mean:total/values.length,p90:values[Math.ceil(.9*values.length)-1]}
   }
   const parts=Array.from({length:5},(_,i)=>reduce(rows.map(r=>r[i])))
   const before=reduce(rows.map(r=>r.slice(0,4).reduce((a,b)=>a+b,0)))
   const total=before.total+parts[4].total
   if(!total)return null
   return {parts,before,total,count:rows.length,settled:batch.progress.rows.filter(r=>r.state==='settled').length}
 }
 return {series,stats,combine,report,queue,markers,validate,payload,audit,visible,week,selection,plan,timing,studyWindow,
   devices,devicePayload,retainedDevices}
})()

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

const benchmarkCatalog={"datasets":{"vk_lsvd":"VK-LSVD","yambda_5b":"Yambda 5B"},"reports":[],"schema":1};
const benchmarkIdeas=[{"caution":"检验能否学到主动表态。按动作时间统计，撤销本身不算，核实事件时点。","dataset":"yambda_5b","population":"最近四周有效收听至少 20 次，十二周内无喜欢动作。","positive":"至少标记喜欢一次，之后撤销仍算发生过。","role":"首选","task":"new_like_4w","title":"新表达喜欢","version":1,"weeks":4},{"caution":"覆盖主任务排除的人群。须按历史建立清单，保留未来完全没有记录的用户。","dataset":"yambda_5b","population":"最近四周没有有效收听，此前四周有至少 20 次。","positive":"至少有一次有效收听。","role":"首选","task":"reactivate_2w","title":"沉默后回流","version":1,"weeks":2},{"caution":"区分收听来源。须在同一条事件上核对有效收听和来源，不从周平均比例推算。","dataset":"yambda_5b","population":"最近四周有效收听至少 20 次，其中自主收听为零。","positive":"有一次或更多标为自主来源的有效收听。","role":"候选","task":"organic_start_1w","title":"开始自主收听","version":1,"weeks":1},{"caution":"按完整可见前缀去重。与新视频接触配对研究，不能据此断言用户喜欢这首歌。","dataset":"yambda_5b","population":"最近四周至少有一条用户与歌曲的首次收听记录。","positive":"至少首次收听一首曲目，不限播放比例。","role":"跨域对照","task":"new_pair_1w","title":"接触新歌曲","version":1,"weeks":1},{"caution":"它是活跃衰减的子集。用于检查稀少正例，不能单独证明跨任务泛化。","dataset":"yambda_5b","population":"最近四周有效收听至少 20 次。","positive":"没有有效收听。","role":"诊断","task":"silent_4w","title":"四周完全沉默","version":1,"weeks":4},{"caution":"只用首次出现周。核实去重、覆盖与入样规则，排除累计时长和事后反馈及其派生量。","dataset":"vk_lsvd","population":"最近四周至少有一条用户与视频的首次交互记录。","positive":"至少出现一对新的用户与视频配对。","role":"首选","task":"new_pair_1w","title":"接触新视频","version":1,"weeks":1},{"caution":"衡量作者层面的重复接触。核实视频与作者映射在当时已知，映射不完整时不能推定没有。","dataset":"vk_lsvd","population":"最近四周有新配对，十二周内接触过至少两位作者。","positive":"至少接触一条此前未接触过、且作者在过去十二周出现过的视频。","role":"待核时点","task":"known_author_1w","title":"再看熟悉作者","version":1,"weeks":1},{"caution":"检验主动传播。必须知道动作发生周，首次曝光周不能代替分享周。","dataset":"vk_lsvd","population":"最近四周有新配对，十二周内没有分享动作。","positive":"至少发生一次分享动作。","role":"待核时点","task":"new_share_4w","title":"首次出现分享","version":1,"weeks":4}];
// 02 §3、04 §1、07 §5.4。只排列已核验的公开指标。判定按原报告逐期、逐对照保留。
const researchBenchmark=(()=>{
 'use strict'
 const roles=['frozen','same_input']
 const phases=['out_of_time','train_holdout','locked']
 const target=0.200
 const unit=x=>Number.isFinite(x)&&x>=0&&x<=1
 const diff=x=>Number.isFinite(x)&&Math.abs(x)<=1
 const scores=x=>!!x&&unit(x.auc)&&unit(x.ap)
 const usable=x=>x?.verified===true&&x.stop===false
 const training=x=>usable(x)&&x.queries===0&&x.predictions===0
 const tie=x=>x.contrasts.frozen.reference===x.contrasts.same_input.reference
 const gap=contrast=>diff(contrast?.mean_d_auc)?target-contrast.mean_d_auc:null
 const base='yambda_5b'

 // 原跨期摘要只含配对差。专家消融与强树是不同问题，不能充当第三份树证据。
 function historical(x){
   if(!usable(x)||!Array.isArray(x.evidence)||x.evidence.length!==6)return null
   const periods=[]
   for(const anchor of [23,27]){
     const contrasts={}
     for(const role of roles){
       const found=x.evidence.filter(z=>z.week===anchor&&z.factor===role)
       const p=found[0]
       if(found.length!==1||p.candidate!=='joint_E'||p.n_pairs!==3||
         !p.reference||!diff(p.mean_d_auc)||!diff(p.mean_d_ap)||!p.verdict||!p.direction)return null
       contrasts[role]=p
     }
     periods.push({anchor,metrics:null,contrasts})
   }
   return {id:'e',dataset:base,task:'drop_50',contract:'1.1',phase:'out_of_time',
     candidate:'joint_E',seed_count:3,date:x.date,periods,route:'round'}
 }

 // 先按研究评测中含人群、特征和配方的完整比较键分组。即使展示名相同也不并线。
 function history(series,scopeKey){
   return series.flatMap(rows=>{
     if(!rows.length)return []
     const s=rows[0].scope
     if(s.dataset!=='Yambda 5B'||s.split!=='train_holdout'||s.task!=='drop_50')return []
     const key=scopeKey(s)
     if(!rows.every(r=>scopeKey(r.scope)===key)||new Set(rows.map(r=>r.study)).size!==rows.length)return []
     const points=rows.map(r=>{
       const ok=training(r)&&r.ready===true&&r.complete===true&&r.bound===true&&
         !!r.primary&&r.arms[2]===r.primary&&scores(r.scores)
       return {id:r.key,study:r.study,name:r.title,candidate:r.primary,tag:r.tag,number:r.number,
         date:r.date,route:'timeline/'+r.key,decision:'decisions/'+r.key,
         metrics:ok?{auc:r.scores.auc,ap:r.scores.ap}:null,
         fixed:ok&&diff(r.scores.fixedAuc)&&diff(r.scores.fixedAp)?
           {auc:r.scores.fixedAuc,ap:r.scores.fixedAp}:null,
         tree:ok&&r.audited===true&&diff(r.scores.treeAuc)?r.scores.treeAuc:null,
         steps:r.steps,reason:ok?'':r.stop?'已停止':r.verified?'身份或指标待核对':'待整批核验'}
     })
     return [{id:'series-'+s.id,dataset:base,phase:'train_holdout',task:s.task,contract:s.contract,
       name:'五窗 · 第 '+rows[0].number+'–'+rows.at(-1).number+' 轮',weeks:s.anchors,
       seed_count:s.seeds.length,holdout:s.holdout,points,date:points.at(-1).date}]
   })
 }

 // 换窗会变更训练行、步数和可见范围。每种方案独立成组，绝不继承五窗强树。
 function windowStudy(spec,prep,run,means,mechanism){
   const [dataset,layout,weeks]=prep
   if(layout==='capacity'||!run||spec.study!==run.study)return null
   const main=means?.find(x=>x.arm===spec.primary),e=means?.find(x=>x.arm==='joint_E')
   const ok=!spec.exclusion&&training(run)&&!!spec.audit&&scores(main)&&scores(e)&&means.every(scores)&&
     new Set(means.map(x=>x.arm)).size===means.length
   const label=({dense:'连续',disjoint_targets:'错开目标周',recent:'最近',single:'独立末窗',prior:'独立前窗',first:'记录起点'})[layout]||'单独登记'
   const name=label+' · '+weeks.length+' 窗'+(mechanism?' · '+mechanism:'')
   const point={id:spec.key,study:spec.study,name,candidate:spec.primary,tag:main?.tag||spec.primary,
     date:run.date,route:'timeline/window-study/'+spec.key,decision:'decisions/window-study/'+spec.key,
     metrics:ok?{auc:main.auc,ap:main.ap}:null,
     fixed:ok?{auc:main.auc-e.auc,ap:main.ap-e.ap}:null,tree:null,
     steps:ok?run.rows[0].expected_steps:null,arms:ok?means:null,
     reason:ok?'':spec.exclusion?'证据不足，仅保留成本':run.stop?'已停止派发':'待整批核验'}
   return {id:spec.key,dataset,task:spec.task,contract:spec.version,phase:'train_holdout',name,weeks,
     holdout:weeks.at(-1),date:run.date,seed_count:3,points:[point]}
 }

 function assemble(catalog,previous,series,windows,preparations){
   const all=new Map(Object.entries(catalog.datasets).map(([key,name])=>
     [key,{key,name,groups:[],preparations:[]}]))
   for(const entry of preparations){
     if(!all.has(entry.dataset))all.set(entry.dataset,{key:entry.dataset,name:entry.dataset,groups:[],preparations:[]})
     all.get(entry.dataset).preparations.push(entry)
   }
   const entries=[historical(previous),...catalog.reports.map(r=>({...r,id:'report-'+r.evidence})),
     ...series,...windows]
   const seen=new Set()
   for(const r of entries.filter(Boolean)){
     const d=all.get(r.dataset)
     const k=JSON.stringify([r.dataset,r.phase,r.id])
     if(!d||!phases.includes(r.phase)||seen.has(k))throw Error('07 §5.4 基准来源不明或重复')
     seen.add(k)
     d.groups.push(r)
   }
   for(const d of all.values())d.groups.sort((a,b)=>Date.parse(b.date)-Date.parse(a.date))
   return [...all.values()]
 }
 function select(all,parts){
   const [key,phase='out_of_time',group,anchor]=parts
   const d=all.find(r=>r.key===(key??base))
   if(!d||!phases.includes(phase)||parts.length>4)return null
   const options=d.groups.filter(r=>r.phase===phase)
   const chosen=group!==undefined?options.find(r=>r.id===group):
     options.find(r=>!r.points||r.points.some(t=>t.metrics))??options[0]
   if(group!==undefined&&!chosen)return null
   const periods=chosen?.periods||[]
   const period=anchor!==undefined?periods.find(p=>String(p.anchor)===anchor):periods.at(-1)
   if(anchor!==undefined&&!period)return null
   return {d,phase,options,chosen,period}
 }
 // 只给连续且同口径的已登记主候选画线。未完成、未对齐的轮次留白。
 function segments(points,field){
   const chunks=[]
   let run=[]
   for(const [i,t] of points.entries()){
     const val=t.metrics?.[field]
     if(unit(val))run.push({i,val})
     else if(run.length){chunks.push(run);run=[]}
   }
   if(run.length)chunks.push(run)
   return chunks
 }
 return {phases,roles,target,tie,gap,historical,history,windowStudy,assemble,select,segments}
})()

// 07 §5.4。首屏先给出证据所在阶段和对照，再展示可解释的差值。
const bmLabel={out_of_time:'跨期验证',train_holdout:'训练内留出',locked:'独立锁定'}
const bmRef={frozen:'冻结强树',same_input:'同输入强树'}
const bmGoal='+'+num(researchBenchmark.target,3)
const bmPct=x=>Number.isFinite(x)?num(100*x,2)+'%':'未公开'
const bmArm=x=>x?.startsWith('joint_')?x.slice(6):x
// 01 §8、07 §5.4。任务定义来自面板适配器，不从分数、字段名或页面上的选项猜测。
// 只解释已核对过的数据集与任务组合。定义本身不能产生一条评测记录。
// 定义集中在 datasets.json。没有写进目录的数据集不猜标签定义。
const bmEvents=new Map(datasetCatalog.datasets.map(d=>[d.key,d]))
const bmTask=(d,task)=>bmEvents.get(d.key)?.tasks[task]??task
function bmDefaultTask(d){
 const tasks=new Set(d.groups.map(g=>g.task))
 if(!tasks.size&&bmEvents.has(d.key))return bmEvents.get(d.key).task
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
 const event=bmEvents.get(d.key)
 if(!event?.caveat||task!==event.task)return ''
 return `<aside class="bm-caveat"><strong>${safe(event.caveat.title)}</strong>
  <p>${safe(event.caveat.text)}</p>
  ${ext(event.caveat.link,event.caveat.label)}</aside>`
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
   <p>${safe(event.features)}${Object.keys(event.tasks).length>1?'':'当前面板只生成主任务标签。'}</p>
   ${['yambda_5b','vk_lsvd'].includes(d.key)?bmOrigin(music):''}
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
 return researchBenchmark.assemble({...benchmarkCatalog,datasets:{...benchmarkCatalog.datasets,...Object.fromEntries(datasetCatalog.datasets.map(d=>[d.key,d.name]))}},statusInfo,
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
const treeSource={"anchor":19,"coverage":[["d670c7195b7f6d65cfb826049a8703c0cef787815de1a89c6b832680f4d87044","717a676f3f3eb712cb7794fbe3805d0ed93879247aa9f7ac2a280011f08324f4"],["4a3985c2ef0d0547403bc6ca3662b793ec7f0efc2a09e9152ca3e6396de5f52e","1eea040e2a72e3b2abbbf50eb43787af3771dcabf980a730f198556953092ae3"],["a84d4fdf3bd5fd2ab0685840b406ba525eb019ad1677ecb7f773cf09d0072455","036ce599fbaea4c00418486ff62029c26a183199bc9782468a1db0fa55b45c96"],["67d8917ec88fe1b668583c765b9b0dd0a3473565ca1680f6f81c02a8541b8e0b","97c9911c5402b311cb24c5453abf1c92f60168499febcd1374cb8d02d566e398"],["575ee8d488ff1174708f6ff4cc05792cc63e3e51c73f4a44f17cacd49820816d","03c8bc2b0953c0907cabd66fd3dea6df6af4e603189df246f44edd8fe209e05a"],["02748c3d96b82d6c446819f04f9576bb00240404d7d87cb666de13c34197ac7a","5e1a839c0d8bd84117cdaa0bba50d3db34074864f2e112cb1111fb5bcadee2ec"],["f74c3002c6620af599617a9441d8b75115f7b4352dcb853797fa279cfa9a0e6d","35cc98a1eca36c827ae99ed27f4ff89b95e2d3e651720db16ade03908451d5c7"],["20a95e7fb93a4e80cd9e481d79a4c347d5356a84ce51f5fd718101380bf6c63e","e7b0f3e913e8357ac22b9c331497e72bc3658d76380931053b2bc96476071ff4"],["8494efd15d6a92106bd2990a99e34649c88a3862d5b24cb34be7c0163dd653d6","5cef95bfa54f3c75f71e94cf10c2ad083b75a729abd6bd8ec62e9a3ebe73dba5"],["4a6ed9bcd73c07f4eaaa957018df377cf5df442679c66eef664b6abe95a1e169","412de9a71b468489df7bcdf65d7004a16d09e7e50f4825298413510eae1c19fa"],["b7fb534a8cc820cbf002aa32a65ef18250b6f5aca80470c26786c0c2c2eb3315","24bf2b4380ba7eed3fdfc6d97e0870c9362a5340938fc0800c8f7f6f61e458b6"],["5d0535a8b1e7ff5f4ee2f9846d0215fae211b69646ed3b615483157f5c5e3c6a","aa871235627c9d50745234e3784378bb29353376946b01c7bf0ea23a1c424431"],["3efaa93422b0b53cc8491ad0bc9397154d99e6c54475c7079d129dd2c9ee8456","752f71f490fa41e6e0fd751bf509deb22aa99bfdf3a62d998161fa3f95c1fe2b"],["ee7fa40c5d98a789487e2cb4c4345f56a7744f91c16e3602fda1233787b44d62","4267792a0d17574a6bd85342fe947bf654b4a3e13ced3248bb872b13145c3849"]],"graph":"d32f1f6dcb3f02b49cd9f89b547641b037abe6f4dcb9140fe017d088261a0c98","name":"qualified_statistics_63","recipe":"92312573861ea2c49851ac0626d63b8187b54a9e344fbed149def9df68303095","release":"cd12bdfc2ca3cf931eb4b86916941d8c63e221cc","reports":"52dbf4eac1751817951f9b03dad5bbee2cf24882595fcfacc8875805ce9cbaf3","scores":[0.7362249030321703,0.7361360910589215,0.7363034765230972],"seeds":[17,29,43]}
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

const plans=[{"contract":"1.5","contrasts":[["D4","A4"],["D1","A1"],["D4","D1"],["A4","A1"],["D4","A4","D1","A1"],["Q4","D4"],["D4","N"],["A4","N"],["D4","J"],["D4","E"]],"criteria":[["变化量","两段均有观测时，D4 与 A4 能线性互换。只有 D4 对 A4 的三对种子、两项指标全部提高，才支持显式差分这种表示。"],["时间尺度","同时观察 D4 对 D1 和两组差分的交互差。两项与 D4 对 A4 均一致提高，才支持继续研究四周特有效应。"],["成本与参照","D4 和 A4 各增加 11,072 个参数。若两者都不能稳定超过 N，停止扩大类似窗口。D4 若对 J 全部落后，也停止追加 D4。"]],"design":[["joint_E","E","原主力单网",138197],["joint_J","J","容量对照",104577],["pwm_delta4","D4","两段四周 · 近期水平与差值",115769],["pwm_mean","N","上一轮保留的语义十组",104697],["pwm_level4","A4","两段四周 · 分别输入水平",115769],["pwm_relative4","Q4","两段四周 · 近期水平与有界差",115769],["pwm_delta1","D1","相邻两周 · 近期水平与差值",115769],["pwm_level1","A1","相邻两周 · 分别输入水平",115769]],"key":"windows","prior":"第三轮语义十组比单组的 AUC 高 0.001811，三个种子的 AP 也全部提高。改为均衡分组未超过语义分组，且相对 J 六项全负。保留语义组 N，检验能否通过近期行为变化缩小它与主网 E 的 0.002360 差距。","question":"显式差分能改善收听量下降预测吗？","release":"024763b9679b7bcd953ef3cbe7fce827e4d94e67","steps":31040,"study":"a84d4fdf3bd5fd2ab0685840b406ba525eb019ad1677ecb7f773cf09d0072455","summary":"固定字段分组，只使用相同的 12 周历史。把相邻两段的水平、差值和有界差分开比较，再看一周与四周是否不同。","title":"近期水平与变化","topic":1},{"contract":"1.5","contrasts":[["H","N"],["F","N"],["H","F"],["L","N"],["H","L"],["H","J"],["H","E"]],"criteria":[["分段拥挤","H 与原八段配方相比，若不能在三个种子的 AUC 和 AP 上均提高，就停止扩大刻度搜索。拥挤段数不能当作零值率。"],["逐列选择","若 H 对 F 没有一致优势，不能说按列选择更好。如果统一固定已优于原八段，优先考虑更简单的方案。"],["效果与成本","L 减少 19,376 个参数。L 和 F 少一遍统计读取，耗时差不能只归给网络计算。H 对 J 全面落后时停止追加。"]],"design":[["joint_E","E","原主力单网",138197],["joint_J","J","容量参照",104577],["pwm_grid_sparse","H","八段中至少四段过窄的列改用固定刻度",104697],["pwm_mean","N","上轮保留的 N 原配方复训",104697],["pwm_grid_linear","L","线性投影，不拟合分位点",85321],["pwm_grid_fixed","F","所有列固定为同样的八段",104697]],"key":"grid","prior":"第四轮的四周差分比一周差分低 0.000736 AUC，三种子 AUC 和 AP 全部下降。四周差分与水平输入都没能稳定胜过 N。保留语义十组 N，改查数值刻度。","question":"重复值很多时，分位数刻度还合适吗？","release":"4a7a451f93c8096e77366cd269269d4162717b3f","steps":31040,"study":"67d8917ec88fe1b668583c765b9b0dd0a3473565ca1680f6f81c02a8541b8e0b","summary":"保留分组、时间路径和主任务，单独改变八段编码的边界。再用标量投影检查额外计算的价值。","title":"数值分段刻度","topic":2},{"contract":"1.5","contrasts":[["F11","G11"],["F1","G1"],["F11","G11","F1","G1"],["F11","F1"],["G11","G1"],["F11","F0"],["F11","N"],["F1","F0"],["F1","N"],["F1","J"],["F1","E"],["F11","J"],["F11","E"]],"criteria":[["同组抵消","F11 对 G11 的三对种子、两项指标全部提高，才支持先逐列算幅度。二者参数相同，计算量不同。"],["历史长度","比较短窗、长窗和配对交互差。若长窗没有稳定优势，就不把收益归给更长历史。短历史改为紧邻一周。F1 也要和 F0 对照，排除当期投影本身的收益。"],["整体对照","与原配方相比，多了 128 个参数。F11 对 J 若六个差值全负，停止追加 F11。"]],"design":[["joint_E","E","原主力单网",138197],["joint_J","J","容量参照",104577],["pwm_field11","F11","最多 11 周 · 先计算逐列幅度",104825],["pwm_mean","N","上轮保留的 N 原配方复训",104697],["pwm_group11","G11","最多 11 周 · 先取组均值",104825],["pwm_field1","F1","只看前一周 · 先计算逐列幅度",104825],["pwm_group1","G1","只看前一周 · 先取组均值",104825],["pwm_field0","F0","同参数，只投影当期水平",104825]],"key":"history","prior":"第五轮的逐列回退对原编码没有一致收益，保留 N。第四轮一周差分稳定优于四周差分，所以短历史只看上一周，并和同参数的当期投影比较。","question":"各列一升一降，会在求均值时抵消吗？","release":"45bfb799367e3972593287534b1ffde5a396919a","steps":31040,"study":"575ee8d488ff1174708f6ff4cc05792cc63e3e51c73f4a44f17cacd49820816d","summary":"保留原有逐列时间卷积。改变计算变化幅度与合并字段的先后顺序，对比全部可见历史、上一周和当期投影。","title":"逐列变化幅度","topic":3},{"contract":"1.5","contrasts":[["FS","FF"],["FS","SS"],["FS","UU"],["SF","FF"],["SF","SS"],["SF","UU"],["FS","SF"],["FS","N"],["FS","J"],["FS","E"]],"criteria":[["时间尺度","分别比较 FS 和 SF 相对 FF、SS、UU 的表现。只有六组比较在三个种子上 AUC 与 AP 都提高，才支持快慢互补。"],["位置与容量","检查 FS − SF 的方向。同速通道也有独立的非线性变换。与原配方相比每种新结构都多 256 个参数。"],["整体对照","FS 对 J 若六个差值均为负，停止追加 FS。若差异取决于顺序，不把提升归因给时间尺度。"]],"design":[["joint_E","E","原主力单网",138197],["joint_J","J","容量参照",104577],["pwm_fs","FS","并行快慢 · 半衰期一周与四周",104953],["pwm_mean","N","上轮保留的 N 原配方复训",104697],["pwm_sf","SF","并行慢快 · 交换两个通道",104953],["pwm_ff","FF","双快 · 都是一周",104953],["pwm_ss","SS","双慢 · 都是四周",104953],["pwm_uu","UU","双等权 · 不按周距衰减",104953]],"key":"memory","prior":"第六轮先逐列算变化，相对先合并再算，11 周和 1 周的 AUC 在三个种子上都提高了，但 AP 不一致。两者都全面落后 J，保留原配方 N。","question":"用户近期行为与长期习惯能否互补？","release":"3213927a9c47dd9b92d9b01d9734a32e1382540b","steps":31040,"study":"02748c3d96b82d6c446819f04f9576bb00240404d7d87cb666de13c34197ac7a","summary":"保留原状态网络和读出，用两条并行通道总结历史。快通道每过一周权重减半，慢通道每过四周减半，并交换通道位置检查初始化的影响。","title":"快慢状态记忆","topic":4},{"contract":"1.5","contrasts":[["CM","CT"],["CS","CU"],["CM","CT","CS","CU"],["CM","CS"],["CT","CU"],["CM","CX"],["CM","N"],["CM","J"],["CM","E"]],"criteria":[["内容与时间","CM 对 CT、CS 对 CU 分别检验有无时距衰减时的相似度价值。两组都在三个种子的 AUC 与 AP 上提高，才支持稳定的相似度增益。"],["方向与交互","CM 和 CX 比较相似与相反方向。交互差大于零且三个种子两项指标一致才支持时距衰减放大相似度作用。"],["完整单网","若 CM 对 J 六项全负，停止追加 CM。已存在跨期注意力，不能把差异解释为历史的全部价值。"]],"design":[["joint_E","E","原主力单网",138197],["joint_J","J","容量参照",104577],["pwm_combined","CM","相似度加周距衰减",104761],["pwm_mean","N","上轮保留的 N 原配方复训",104697],["pwm_similar","CS","只按相似度",104761],["pwm_recent","CT","只按周距",104761],["pwm_flat","CU","等权",104761],["pwm_opposite","CX","反转相似度，保留周距",104761]],"key":"match","prior":"第七轮六组快慢配对中，只有 SF 对双慢 SS 在三个种子的 AUC 和 AP 上都提高。主候选 FS 未稳定超过双等权，保留 N。","question":"过去哪几周最能说明用户的当前状态？","release":"b7f65caa1cb25ed69b4c83a9615369a40231bdad","steps":31040,"study":"f74c3002c6620af599617a9441d8b75115f7b4352dcb853797fa279cfa9a0e6d","summary":"只在同一用户更早且有效的历史周上计算权重。把周距、余弦相似度和反向相似度分别比较，不引入外部行为或额外标签。","title":"相似周与邻近周","topic":5},{"contract":"1.5","contrasts":[["WD","WF"],["RD","RF"],["WD","WF","RD","RF"],["WD","RD"],["WF","RF"],["WD","WS"],["WD","N"],["WD","J"],["WD","E"]],"criteria":[["相对贡献","WD − WF 与 WD − WS 同时在三个种子的 AUC 和 AP 上为正，才支持动态选择。分组本身保持不变。"],["权重总量","对比不归一的 RD − RF 和配对交互。若归一权重与原始权重有分歧，则单独报告幅度的作用。"],["完整单网","WD 与原配方相比额外增加 346 个参数。WD 对 J 若六个差值均为负，停止追加 WD。"]],"design":[["joint_E","E","原主力单网",138197],["joint_J","J","容量参照",104577],["pwm_dynamic","WD","按当周表示动态分配，组内归一",105043],["pwm_mean","N","上轮保留的 N 原配方复训",104697],["pwm_fixed","WF","仅固定列权重，组内归一",105043],["pwm_dynamic_raw","RD","动态权重，保留幅度",105043],["pwm_fixed_raw","RF","固定权重，保留幅度",105043],["pwm_scale","WS","只缩放整组",105043]],"key":"pool","prior":"第八轮在时距上加入相似度后，AUC 均值提高 0.000243，AP 均值降低 0.000010。未稳定超过仅用时距的对照，保留 N。","question":"同一个语义组中的字段应该同等重要吗？","release":"bea093073e8c3ffa263c3c79cf4ccfc566e419cb","steps":31040,"study":"20a95e7fb93a4e80cd9e481d79a4c347d5356a84ce51f5fd718101380bf6c63e","summary":"保留原有语义组，分别验证每列的固定偏好、随当周表示变化的权重、总量归一和整组缩放。","title":"组内加权","topic":7},{"contract":"1.5","contrasts":[["XL","XV"],["XW","XS"],["XL","XV","XW","XS"],["XL","XW"],["XV","XS"],["XL","XS"],["XL","XP"],["XS","N"],["XL","N"],["XL","J"],["XL","E"]],"criteria":[["分开选周","比较 XL − XV 和 XW − XS。若两者没有一致改善，不能笼统地说每组都应该独立选周。"],["内容与投递","比较 XL − XW 和 XV − XS 分解内容贡献。若 XL − XP 没有一致优势，不能归因于消息传回对应组。"],["计算对照","XL 需同时稳定超过原配方与等计算的 XS，才继续分组扩展。XL 对 J 全面落后就停止。"]],"design":[["joint_E","E","原主力单网",138197],["joint_J","J","容量参照",104577],["pwm_linked","XL","查询键与内容都按组，传给对应组",104697],["pwm_mean","N","上轮保留的 N 原配方复训",104697],["pwm_weights","XW","按组选周，传递同期平均内容",104697],["pwm_values","XV","以均值选周，传递各组内容",104697],["pwm_shared","XS","以均值选周，传递同期平均内容",104697],["pwm_pooled","XP","各组选周和取值后，消息平均传回",104697]],"key":"axis","prior":"第九轮动态加权相对固定列偏好平均 AUC 降低 0.000437，AP 降低 0.000228。也未稳定超过仅缩放整组的对照，继续用组内均值 N。","question":"各组需要各自选择历史周、传回各自的内容吗？","release":"dbb7886d1a3d050f3fe9346e02aeb8c2435f4cc9","steps":31040,"study":"8494efd15d6a92106bd2990a99e34649c88a3862d5b24cb34be7c0163dd653d6","summary":"沿用同一组参数。拆开哪些组能单独选周、传递什么内容以及消息加回哪一组。保留本轮复训与同等计算消耗的对照。","title":"分组跨周注意力","topic":8},{"contract":"1.5","contrasts":[["AK","AZ"],["AK","N"],["AK","AD","AV","AZ"],["AK","AD"],["AV","AZ"],["AK","AV"],["AD","AZ"],["AK","AS"],["AZ","N"],["AK","J"],["AK","E"]],"criteria":[["整体增益","AK 必须同时在三个种子的 AUC 和 AP 上超过 AZ 与原模型，且不全面落后 J。未获支持就保留原模型。"],["信号来源","用 AK 对 AD、AV 对 AZ 看总量与变化。用 AK 对 AV、AD 对 AZ 查其余统计。每一组比较都须同向，差异才有方向性支持。"],["顺序与范围","AK 对 AS 只检验计数分支内的顺序。参数总数相同，屏蔽输入会减少有效自由度。此项不作迁移结论。"]],"design":[["joint_E","E","原主力单网",138197],["joint_J","J","容量参照",104577],["pwm_volume_full","AK","完整计数支路，与主网同一输入公式",111225],["pwm_mean","N","上轮保留的 N 原配方复训",104697],["pwm_volume_total","AV","四周总量及变化",111225],["pwm_volume_profile","AD","除总量及变化外的统计",111225],["pwm_volume_zero","AZ","输入置零，保留偏置与随机丢弃",111225],["pwm_volume_sorted","AS","每段四周内按取值排序",111225]],"key":"volume","prior":"第十轮分组跨周的 XL 对 N 训练内平均 AUC 低 0.000457、AP 低 0.001474。对相同计算量的 XS 也未能改善。保留 N，检查它和主网在计数读出上的差别。","question":"复用主网的计数分支后，状态模型还落后吗？","release":"8c32f8667e6c20dfd5900e9d97b9ca9df38605f3","steps":31040,"study":"4a6ed9bcd73c07f4eaaa957018df377cf5df442679c66eef664b6abe95a1e169","summary":"仅在锚点读出上对齐任务分支，分别屏蔽每四周的总量与变化、其余统计或全部输入。每段内按值排序单独检查先后次序。","title":"有效次数读出","topic":12},{"contract":"1.5","contrasts":[["FL","N"],["FP","LP"],["FL","N","FP","LP"],["FL","DL"],["FP","DP"],["N","DL"],["LP","DP"],["N","LP"],["FL","FP"],["DL","DP"],["FL","J"],["FL","E"]],"criteria":[["学习权重","FL 对 N 和 FP 对 LP 在三个种子的 AUC、AP 都同向，才支持跨两种卷积设置的结论。"],["可见历史","FL 对 DL、FP 对 DP 分别检验等权消息有无周间信息。DL 对 DP 单列卷积历史本身的作用。"],["是否保留","FL 必须同时稳定超过 N 和 DL，且不全面落后 J。DP 的任务头仍能读取整段历史，不能把它当作只看一周的模型。"]],"design":[["joint_E","E","原主力单网",138197],["joint_J","J","容量参照",104577],["pwm_paths_flat","FL","列卷积保留历史，前缀等权",104697],["pwm_mean","N","上轮保留的 N 原配方复训",104697],["pwm_paths_self","DL","列卷积保留历史，消息仅本周",104697],["pwm_paths_learn_point","LP","列卷积仅本周，按内容选周",104697],["pwm_paths_flat_point","FP","列卷积仅本周，前缀等权",104697],["pwm_paths_self_point","DP","列卷积与消息均仅本周",104697]],"key":"paths","prior":"第十一轮 AK 相对第 19 周 GBDT 的平均 ΔAUC 为 +0.000510，但对 J 六项均低。按原登记保留 N。简化读出 AV 对树三次都为正，均值 +0.000827，另立假设复验。","question":"状态模型需要按内容挑选历史周吗？","release":"dd085e5b1a3f61c8a2ae527f82009dc3ea2d3bd7","steps":31040,"study":"b7fb534a8cc820cbf002aa32a65ef18250b6f5aca80470c26786c0c2c2eb3315","summary":"逐列卷积保留前几周或仅用当前值。每种条件下分别测试按内容选周、可见前缀等权、仅本周。所有模型使用同一读出。","title":"历史通路","topic":13},{"contract":"1.5","contrasts":[["TD","TM"],["UD","UM"],["TD","TM","UD","UM"],["TD","UD"],["TM","UM"],["TD","TI"],["TD","N"],["TM","N"],["TD","J"],["TD","E"]],"criteria":[["符号与内容","TD 对 TM、UD 对 UM 只变符号。TD 对 UD、TM 对 UM 只变权重。另看两种权重下符号效应的差。"],["连续性","TD 对 TI 保持四个被选位置和同样的段内归一化。只有六项同向才支持连续四周优于分散四周。"],["是否保留","TD 的三个种子在 AUC 和 AP 上都要超过 N、TM、UD，且未全面落后 J。否则沿用 N。"]],"design":[["joint_E","E","原主力单网",138197],["joint_J","J","容量参照",104577],["pwm_contrast_learn_delta","TD","分段学习权重，近期减旧期",104697],["pwm_mean","N","上轮保留的 N 原配方复训",104697],["pwm_contrast_learn_mean","TM","分段学习权重，两段相加",104697],["pwm_contrast_fixed_delta","UD","段内等权，近期减旧期",104697],["pwm_contrast_fixed_mean","UM","段内等权，两段相加",104697],["pwm_contrast_spaced","TI","学习权重，四个分散周减其余周",104697]],"key":"contrast","prior":"等权 FL 对同口径 GBDT 的平均 ΔAUC 为 −0.000356，相对原配方 N 为 −0.000021，三个种子方向不一。保留跨周消息的四组平均 AUC 都略高于只看当周的消息，但逐组都有反例。按预登记保留 N。","question":"让一半注意力头专门检测突变，会比只传递水平更好吗？","release":"235b8b4243bd20f676940098afb5b8c42d63b38e","steps":31040,"study":"5d0535a8b1e7ff5f4ee2f9846d0215fae211b69646ed3b615483157f5c5e3c6a","summary":"四头中两头保留整段历史，另两头在最近四周和此前分别取值。对照只改加减号、内容权重或四个位置。前四周沿用原注意力。","title":"跨周差分","topic":14},{"contract":"1.5","contrasts":[["RR","R0"],["RR","N"],["RR","RV","RK","R0"],["RR","RV"],["RK","R0"],["RR","RK"],["RV","R0"],["RR","RG"],["RG","R0"],["R0","N"],["RR","J"],["RR","E"]],"criteria":[["是否保留","RR 的三个种子在 AUC 和 AP 上都要超过 N、R0 和 RG，且未全面落后 J。否则沿用 N。"],["两种信息","RR 对 RV、RK 对 R0 看更新后的查询键，RR 对 RK、RV 对 R0 看更新后的值。另测两项交互。"],["计算与参数","五个新分支的参数量与原模型一致。重复两次使主体乘加翻倍。R0 也保留第一遍的残差和第二次跨周注意力。"]],"design":[["joint_E","E","原主力单网",138197],["joint_J","J","容量参照",104577],["pwm_refine_both","RR","用更新后的各组构造查询键和值",104697],["pwm_mean","N","上轮保留的 N 原配方复训",104697],["pwm_refine_keys","RK","只用更新后的查询键",104697],["pwm_refine_values","RV","只用更新后的值",104697],["pwm_refine_neither","R0","查询键和值都取首次输入",104697],["pwm_refine_global","RG","只传入各组改变量的均值",104697]],"key":"refine","prior":"TD 相对训练内 GBDT 的平均 ΔAUC 为 −0.000501，相对 N 为 −0.000166。只有段内等权时，近期减早期相对相加的 ΔAUC +0.000710、ΔAP +0.001120 在三个种子上都提高。保留 N，不用旁支代替主候选。","question":"看过历史后，再让当周各组交互一次有帮助吗？","release":"2c4838639d12f0d18fe3397099ea57702e1b98bf","steps":31040,"study":"3efaa93422b0b53cc8491ad0bc9397154d99e6c54475c7079d129dd2c9ee8456","summary":"同一 Transformer 块执行两次。只在第二次同期注意力中分别切换查询键和值的来源。与共享改变量和原来单次执行的版本配对。","title":"二次交互","topic":15},{"contract":"1.6","contrasts":[["VD","AV"],["D1","N"],["VD","AV","D1","N"],["VA","AV"],["A1","N"],["VA","AV","A1","N"],["VD","D1"],["VA","A1"],["AV","N"],["VD","VA"],["D1","A1"],["VD","VA","D1","A1"],["VD","J"],["VD","E"]],"criteria":[["是否保留","VD 的三个种子在 AUC 上都要高于同口径训练内 GBDT，同时 AUC 和 AP 都要高于 AV、D1、VA。任一未过则保留 AV。缺证据不选型。"],["有没有互补","比较 VD 对 AV 与 D1 对 N 的增量，再对 VA、A1 重复。两项主效应和对应交互项须在三个种子的 AUC、AP 上都提高，才支持超加性。"],["变化还是水平","VD 对 VA、D1 对 A1 分别比较显式做差与输入两周水平。两者参数量匹配。总量读出额外引入的参数与特征无法分离。"]],"design":[["joint_E","E","原主力单网",138197],["joint_J","J","容量参照",104577],["pwm_volume_delta1","VD","有效总量加单周差分",122297],["pwm_volume_total","AV","仅有效总量",111225],["pwm_mean","N","因果组均值",104697],["pwm_delta1","D1","仅单周差分",115769],["pwm_level1","A1","仅两周水平",115769],["pwm_volume_level1","VA","有效总量加两周水平",122297]],"key":"weekpair","prior":"第十四轮重复共享 Transformer 交互，三个种子的 AUC 和 AP 都低于 N，停止追加。这里复用第十一轮的 AV 和第四轮的 D1。AV 对树的三个 AUC 差值均为正，D1 对 N 的 AP 有反例，两项收益不能直接相加。","question":"知道近四周的有效播放总量后，显式加入每列单周变化还能提高排序吗？","release":"68997c085e359252b6edc2667cd039199fed3d2f","steps":31040,"study":"ee7fa40c5d98a789487e2cb4c4345f56a7744f91c16e3602fda1233787b44d62","summary":"以组均值 N 为骨干。在有效播放总量读出 AV 上加单周变化得到 VD，换成等参数的两周水平得到 VA。旧单网和两条原支线在本轮独立复训。","title":"总量与单周变化","topic":16}].map(readablePlan)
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
