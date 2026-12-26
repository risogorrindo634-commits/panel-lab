// 07§3.5：公开页面的行为测试。先构建站点，再运行
//   SITE=<构建输出目录> node --test tests/research_browser.cjs
// 只绑定回环地址，只读构建产物。页面内部怎么拆分都不影响这里的断言，断言只看人能看到的东西。
'use strict'
const test=require('node:test'),assert=require('node:assert'),http=require('node:http'),fs=require('node:fs'),path=require('node:path')
const {chromium}=require('playwright')

const SITE=process.env.SITE
const TYPES={'.html':'text/html','.js':'text/javascript','.css':'text/css','.json':'application/json','.svg':'image/svg+xml'}
// 固定时钟：「超过 2 小时未更新」这类提示随当前时间变化，不固定就没法复现。
const NOW=new Date('2026-12-22T04:00:00Z')
const NAV=['home','research','algorithm-map','benchmark','system-monitor']
// 有登记的快照只在发布时才有。这里用测试登记补上，格式由 tests/test_register.py 核对。
const REGISTRY=JSON.parse(fs.readFileSync(path.join(__dirname,'fixtures/registry-public.json'),'utf8'))
const withRegistry=(change=r=>r)=>({'**/latest.json':text=>JSON.stringify({...JSON.parse(text),registry:change(structuredClone(REGISTRY))})})
// 已经发出去过的深链接。删掉任何一条都会让别人收藏的地址失效。
// 「早期档案」的各个视图和它们的旧地址都归在同一个一级菜单下。
const JOURNEY=['archive','research-health/history','research-health/memory','research-health/1.5/5','research-health/explore',
  'benchmark/yambda_5b/train_holdout','home/list','models','pwm/agenda','routes/early','routes/next','routes/graph','routes/line/readout','routes/map','process','process/timeline','process/decisions',
  'timeline','decisions','process/lineage','lineage']
const LINKS=['routes','routes/time','routes/early','benchmark/controls','benchmark/vk_lsvd','archive','research-health','research-health/history','benchmark/formal','benchmark/yambda_5b/out_of_time',
  'benchmark/yambda_5b/locked','benchmark/yambda_5b/train_holdout','system-monitor/y9','routes/next','process','timeline','decisions','routes/branches','research-health/1.5/5','research-health/memory',
  'research-health/explore','home/list','method','models','models/failed','round','research-health/1','pwm','pwm/agenda','pwm/yambda',
  'pwm/windows','pwm/window-study/y9','pwm/grouping','pwm/bridge','pwm/baseline-guide','routes/map',
  'routes/predictability','process/timeline','process/lineage','process/decisions',
  'routes/graph','routes/line/pretrain','routes/evolution/weekpair','algorithm-map/d6.dist.next','algorithm-map/H-A1']
const UNAVAILABLE='研究记录暂不可用'
let server,browser,base

test.before(async()=>{
  assert.ok(SITE&&fs.existsSync(path.join(SITE,'index.html')),'请用 SITE 指向 tools.research_pages 的输出目录')
  server=http.createServer((q,r)=>{
    const name=q.url.split('?')[0]
    const file=path.join(SITE,path.basename(name==='/'?'index.html':name))
    if(!fs.existsSync(file)){r.writeHead(404);return r.end()}
    r.writeHead(200,{'content-type':TYPES[path.extname(file)]||'application/octet-stream'})
    fs.createReadStream(file).pipe(r)
  })
  await new Promise(done=>server.listen(0,'127.0.0.1',done))
  base='http://127.0.0.1:'+server.address().port+'/'
  browser=await chromium.launch()
})
test.after(async()=>{await browser?.close();server?.close()})

// 打开站点。patch 用来在传输途中改掉某个文件，模拟坏数据或坏页面。
async function open({hash='home',patch={},viewport={width:1280,height:900}}={}){
  const context=await browser.newContext({viewport}),page=await context.newPage(),errors=[]
  await page.clock.setFixedTime(NOW)
  page.on('pageerror',e=>errors.push(e.message))
  page.on('console',m=>{if(m.type()==='error')errors.push(m.text())})
  for(const [pattern,change] of Object.entries(patch))await page.route(pattern,async route=>{
    const response=await route.fetch()
    await route.fulfill({response,body:change(await response.text())})
  })
  await page.goto(base+'#'+hash)
  await page.waitForFunction(()=>!document.querySelector('#paper .loading')||document.querySelector('#paper').innerText.includes('暂不可用'))
  return {context,page,errors}
}
const settle=page=>page.evaluate(()=>new Promise(d=>requestAnimationFrame(()=>requestAnimationFrame(d))))
async function visit(page,hash){
  await page.evaluate(h=>{location.hash=h},hash)
  await settle(page)
  return page.evaluate(()=>({text:document.querySelector('#paper').innerText,title:document.title,
    current:document.querySelector('nav a[aria-current]')?.getAttribute('data-page')??null}))
}

// 每个导航页和旧链接都能打开。返回发现的问题，供反例测试复用。
async function inspect(options){
  const {context,page,errors}=await open(options),problems=[]
  try{
    const home=await visit(page,'home')
    for(const hash of [...NAV,...LINKS]){
      const got=await visit(page,hash)
      if(got.text.trim().length<40)problems.push(hash+'：内容为空')
      if(got.text.includes(UNAVAILABLE))problems.push(hash+'：数据不可用')
      // 未识别的地址会退回首页。旧链接退回首页就等于失效。
      if(hash!=='home'&&!hash.startsWith('home/')&&got.text===home.text)problems.push(hash+'：退回了首页')
      if(NAV.includes(hash)&&got.current!==hash)problems.push(hash+'：导航没有标出当前页')
    }
    problems.push(...errors.map(e=>'控制台报错：'+e))
  }finally{await context.close()}
  return problems
}

test('每个导航页和旧链接都能打开，控制台无报错',async()=>{
  assert.deepStrictEqual(await inspect(),[])
})

test('反例：页面脚本被弄坏时检查必须失败',async()=>{
  const broken=await inspect({patch:{'**/viewer.js*':text=>text.replace("route==='method'","route==='method-gone'")}})
  assert.ok(broken.some(p=>p.startsWith('method：')),broken.join('\n'))
})

test('摘要不符时给出拒绝原因，不显示任何结论',async()=>{
  const {context,page}=await open({patch:{'**/study-*.json':text=>text+' '}})
  try{
    const text=await page.locator('#paper').innerText()
    assert.match(text,/研究记录暂不可用/)
    assert.doesNotMatch(text,/AUC|通过|支持|排除/)
    assert.match(await page.locator('#message').innerText(),/未能核对公开快照/)
  }finally{await context.close()}
})

test('数据缺失时给出拒绝原因',async()=>{
  const {context,page}=await open({patch:{'**/latest.json':()=>'{}'}})
  try{assert.match(await page.locator('#paper').innerText(),/研究记录暂不可用/)}finally{await context.close()}
})

test('数据更新后当前页重画，滚动位置、展开项和草稿保留',async()=>{
  let later=false
  const patch={'**/latest.json':text=>{
    if(!later)return text
    const data=JSON.parse(text)
    data.formal.date=new Date(Date.parse(data.formal.date)+60000).toISOString().replace('.000Z','+00:00')
    return JSON.stringify(data)
  }}
  const {context,page,errors}=await open({hash:'research-health/history',patch})
  try{
    const draft=page.locator('#rh-brief')
    await draft.waitFor({state:'attached'})
    await draft.evaluate(el=>{let node=el;while((node=node.parentElement))if(node.tagName==='DETAILS')node.open=true})
    await draft.fill('负责人还没整理完的笔记')
    await page.evaluate(()=>scrollTo(0,600))
    // 顶部提示条出现时浏览器会连带调整 scrollY。读者看到的是内容在屏幕上的位置，量它。
    const look=()=>page.evaluate(()=>{
      const all=[...document.querySelectorAll('#paper h1,#paper h2,#paper h3')].filter(e=>e.getClientRects().length)
      const i=all.findIndex(e=>e.getBoundingClientRect().top>=0)
      return {index:i,top:all[i]?.getBoundingClientRect().top,
        open:[...document.querySelectorAll('#paper details')].map(d=>d.open)}
    })
    await page.evaluate(()=>{window.__old=document.querySelector('#paper').firstElementChild})
    const before=await look()
    later=true
    await page.locator('#refresh').evaluate(el=>el.click())
    await page.waitForFunction(()=>document.querySelector('#message').textContent.includes('记录已更新'))
    const after=await look()
    assert.ok(await page.evaluate(()=>document.querySelector('#paper').firstElementChild!==window.__old),'数据变化后没有重画')
    assert.strictEqual(after.index,before.index)
    assert.ok(Math.abs(after.top-before.top)<=4,'内容位置移动了 '+(after.top-before.top)+' 像素')
    assert.deepStrictEqual(after.open,before.open)
    assert.strictEqual(await page.locator('#rh-brief').inputValue(),'负责人还没整理完的笔记')
    assert.deepStrictEqual(errors,[])
  }finally{await context.close()}
})

// 07§3.5：算法地图能展开、筛选、查详情，详情里的实验记录链接都能打开。
test('算法地图的展开、筛选和证据跳转',async()=>{
  const {context,page,errors}=await open({hash:'algorithm-map'})
  try{
    const count=selector=>page.locator(selector).count()
    assert.strictEqual(await count('.am-dim'),8)
    assert.strictEqual(await count('.am-leaf'),0)
    await page.click('[data-am-act="expand"]')
    const total=await count('.am-leaf')
    assert.ok(total>100,'全部展开后只有 '+total+' 个节点')
    await page.selectOption('#am-status','negative')
    assert.ok(await count('.am-leaf')<total)
    assert.strictEqual(await count('.am-leaf:not(.st-negative)'),0)
    await page.click('.am-views [data-am-view=""]')
    // 聚焦单个维度时，路线框仍须能收起。
    await page.selectOption('#am-dim','d6')
    const focused=await count('.am-leaf')
    await page.click('[data-am-toggle="d6.dist"]')
    assert.ok(await count('.am-leaf')<focused,'聚焦维度后路线框收不起来')
    await page.selectOption('#am-dim','')
    await page.click('.am-views [data-am-view=""]')
    await page.fill('#am-search','JEPA')
    assert.ok(await count('.am-leaf')>0&&await count('.am-leaf')<total)
    await page.fill('#am-search','')
    await page.click('[data-am-jump="d6.dist"]')
    await page.click('.am-leaf[data-am-open="d6.dist.next"]')
    assert.match(await page.locator('#am-panel').innerText(),/状态依据[\s\S]*ΔAUC/)
    const links=await page.locator('#am-panel a[href^="#"]').evaluateAll(all=>[...new Set(all.map(a=>a.getAttribute('href').slice(1)))])
    assert.ok(links.length>2)
    await page.keyboard.press('Escape')
    assert.strictEqual(await page.locator('#am-panel').isVisible(),false)
    for(const hash of links.filter(h=>!h.startsWith('algorithm-map'))){
      const got=await visit(page,hash)
      assert.notStrictEqual(got.current,'home',hash+'：退回了首页')
    }
    assert.deepStrictEqual(errors,[])
  }finally{await context.close()}
})

test('NEXT 研究收在早期档案里，现状和算法地图不再放入口',async()=>{
  for(const viewport of [{width:1280,height:800},{width:375,height:740}]){
    const {context,page,errors}=await open({viewport,patch:withRegistry()})
    try{
      for(const hash of ['home','algorithm-map','benchmark','research-health','system-monitor']){
        await visit(page,hash)
        assert.strictEqual(await page.locator('#paper a[href="#routes/next"]').count(),0,hash)
      }
      await visit(page,'archive')
      await page.locator('.rg-shelf a[href="#routes/next"]').click()
      await settle(page)
      assert.strictEqual(await page.locator('h1').innerText(),'NEXT 研究')
      assert.match(await page.locator('.rg-archive').innerText(),/内容截至 第 61 批，不代表现状/)
      assert.strictEqual(await page.locator('.process-tabs [aria-current]').innerText(),'早期路线')
      assert.ok(await page.locator('a[href="#routes/line/pretrain"]').first().isVisible())
      assert.match(await page.locator('#paper').innerText(),/第 61 批[\s\S]*训练内留出/)
      assert.strictEqual(await page.locator('#series-picker').count(),0)
      await page.locator('.process-tabs a[href="#routes/early"]').click()
      await settle(page)
      assert.strictEqual(await page.locator('.ml-views [aria-current]').innerText(),'路线总览')
      await page.locator('#ml-pretrain a[href="#routes/next"]').click()
      await settle(page)
      assert.strictEqual(await page.locator('h1').innerText(),'NEXT 研究')
      assert.ok(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth))
      for(const hash of ['routes','algorithm-map','process','pwm/agenda','home']){
        await visit(page,hash)
        assert.strictEqual(await page.locator('a[href="#pwm/next-full"]').count(),0)
      }
      assert.doesNotMatch((await visit(page,'pwm/next-full')).title,/NEXT 研究|历史分布预训练/)
      assert.deepStrictEqual(errors,[])
    }finally{await context.close()}
  }
})

test('早期档案的各视图互相切换，每页都写明截止时间',async()=>{
  const {context,page,errors}=await open({hash:'routes/early'})
  try{
    assert.deepStrictEqual(await page.locator('nav a').allInnerTexts(),
      ['现状','研究','算法地图','模型评测','运行与效能'])
    for(const hash of JOURNEY){
      const got=await visit(page,hash)
      assert.strictEqual(got.current,'research',hash)
      assert.match(await page.locator('.rg-archive').innerText(),/内容截至 (\d{4}-\d{2}-\d{2}|第 61 批)，不代表现状/,hash)
      assert.strictEqual(await page.locator('.area-pages [aria-current]').innerText(),'早期档案',hash)
    }
    await visit(page,'routes/early')
    const tabs=()=>page.locator('.process-tabs a').allInnerTexts()
    assert.deepStrictEqual(await tabs(),['概览','早期路线','任务计划','实验时间线','决策回放','科研健康度','训练内基准'])
    for(const [name,title] of [['早期路线',/早期路线/],['任务计划',/任务计划/],['实验时间线',/实验时间线/],['决策回放',/决策回放/],['科研健康度',/早期科研健康度/],['训练内基准',/早期训练内基准/],['概览',/早期档案/],['早期路线',/早期路线/]]){
      await page.locator('.process-tabs a',{hasText:name}).click()
      await settle(page)
      assert.match(await page.title(),title)
      assert.strictEqual(await page.locator('.process-tabs a[aria-current]').innerText(),name)
    }
    assert.deepStrictEqual(errors,[])
  }finally{await context.close()}
})

// 07§3.5：演进图上的节点能追到记录、决策和算法节点，反向也能定位回来。
test('演进图节点、记录页与算法地图互相跳转',async()=>{
  const {context,page,errors}=await open({hash:'routes/graph'})
  try{
    const nodes=await page.locator('.evo-node').count()
    assert.ok(nodes>=20,'演进图只有 '+nodes+' 个节点')
    await page.locator('.evo-node[data-evo="weekpair"]').click()
    assert.strictEqual(await page.evaluate(()=>location.hash),'#routes/evolution/weekpair')
    assert.match(await page.locator('#evo-panel').innerText(),/第 15 轮[\s\S]*关联算法节点/)
    const links=await page.locator('#evo-panel a[href^="#"]').evaluateAll(all=>[...new Set(all.map(a=>a.getAttribute('href').slice(1)))])
    for(const part of ['process/timeline/weekpair','process/decisions/weekpair','research-health/','algorithm-map/'])
      assert.ok(links.some(h=>h.startsWith(part)),'缺少到 '+part+' 的链接：'+links.join(' '))
    const home=await visit(page,'home')
    for(const hash of links.filter(h=>!h.startsWith('routes/evolution'))){
      const got=await visit(page,hash)
      assert.notStrictEqual(got.text,home.text,hash+'：退回了首页')
    }
    // 记录页顶部指向算法节点，算法节点详情再定位回演进图。
    await visit(page,'process/decisions/weekpair')
    const chip=page.locator('.trail-strip a.am-chip').first()
    const node=(await chip.getAttribute('href')).split('/')[1]
    await chip.click()
    await settle(page)
    assert.strictEqual(await page.locator('#am-panel').isVisible(),true)
    await page.locator('#am-panel a[href="#routes/node/'+node+'"]').click()
    await settle(page)
    assert.match(await page.locator('.evo-banner').innerText(),/出现在 \d+ 个研究轮次/)
    const lit=await page.locator('.evo-node:not(.evo-off)').evaluateAll(all=>all.map(a=>a.dataset.evo))
    assert.ok(lit.includes('weekpair'),node+' 应点亮第 15 轮：'+lit.join(' '))
    // 深链接直接选中节点；状态筛选只改显隐。
    await visit(page,'routes/evolution/pool')
    assert.match(await page.locator('#evo-panel h3').innerText(),/第 9 轮/)
    await page.click('[data-evo-filter="exclude"]')
    assert.ok(await page.locator('.evo-node:not(.evo-off)').count()>0)
    assert.strictEqual(await page.locator('.evo-node:not(.evo-off):not([data-status="exclude"])').count(),0)
    assert.deepStrictEqual(errors,[])
  }finally{await context.close()}
})

// 07§5.4：早期健康度的指标能追到算法节点和实验记录；没有口径的项写明待评测。
test('早期科研健康度分四节，指标链到算法地图和研究路线',async()=>{
  const {context,page,errors}=await open({hash:'research-health/history'})
  try{
    assert.strictEqual(await page.locator('.rh-brief-card').count(),4)
    for(const title of ['科研健康度','科研探索能力','算法发现能力','科研自我改进能力'])
      assert.strictEqual(await page.locator('.rh-band>header h2',{hasText:title}).count(),1,title)
    assert.match(await page.locator('#rh-sec-improve').innerText(),/待评测/)
    // 04 §4。历史快照写明形成时间，并各自指向当时的提交和原始记录。
    const shots=page.locator('.rh-snapshots')
    assert.match(await shots.innerText(),/能力基准/)
    assert.match(await shots.innerText(),/\d{4}-\d{2}-\d{2} \d{2}:\d{2}/)
    assert.strictEqual(await shots.locator('a[href*="/doc/snapshots/"]').count(),await shots.locator('a[href*="/tree/"]').count())
    assert.match(await page.locator('.rh-tile',{hasText:'迁移成功率'}).innerText(),/待评测/)
    await page.click('.rh-brief-card[data-rh-jump="explore"]')
    assert.ok(Math.abs(await page.locator('#rh-sec-explore').evaluate(el=>el.getBoundingClientRect().top))<40)
    const links=await page.locator('.rh-band a[href^="#"]').evaluateAll(all=>[...new Set(all.map(a=>a.getAttribute('href').slice(1)))])
    for(const part of ['algorithm-map/','routes/evolution/','routes/branches/'])
      assert.ok(links.some(h=>h.startsWith(part)),'缺少到 '+part+' 的链接')
    // 覆盖率与算法地图页同一口径。
    const shown=(await page.locator('.rh-tile',{hasText:'算法地图覆盖率'}).innerText()).match(/(\d+) \/ (\d+) 个机制节点/)
    await visit(page,'algorithm-map')
    assert.ok((await page.locator('.am-stats').innerText()).includes('探索覆盖 '+shown[1]+'/'+shown[2]))
    await visit(page,'research-health/discover')
    assert.ok(Math.abs(await page.locator('#rh-sec-discover').evaluate(el=>el.getBoundingClientRect().top))<40)
    assert.deepStrictEqual(errors,[])
  }finally{await context.close()}
})

test('手机宽度下各导航页没有横向滚动',async()=>{
  const {context,page}=await open({viewport:{width:390,height:844}})
  try{
    for(const hash of NAV){
      await visit(page,hash)
      const extra=await page.evaluate(()=>document.documentElement.scrollWidth-document.documentElement.clientWidth)
      assert.ok(extra<=1,hash+' 多出 '+extra+' 像素')
    }
  }finally{await context.close()}
})

test('键盘可以到达导航并切换页面',async()=>{
  const {context,page}=await open()
  try{
    await page.focus('nav a[data-page="research"]')
    await page.keyboard.press('Enter')
    await settle(page)
    assert.strictEqual(await page.evaluate(()=>location.hash),'#routes')
  }finally{await context.close()}
})

const showResults=page=>page.locator('#home-results>summary').click()
const resultsOpen=page=>page.evaluate(()=>document.querySelector('#home-results').open)

// 07§3.5：首页默认不露出任何实测差值，读者点开后才有，离开再回来保持展开。
test('档案页实测结果默认收起，点开后保持展开',async()=>{
  const {context,page,errors}=await open({hash:'archive'})
  try{
    const measured=/[+−-]0\.\d{3}|\+\d\.\d{2}(?!\d)/
    const visible=()=>page.locator('#paper').innerText()
    const first=await visible()
    assert.doesNotMatch(first,measured)
    assert.match(first,/查看实测结果/)
    assert.match(first,/ΔAUC ≥ 0\.004/)
    assert.match(first,/ΔAUC > 0\.200/)
    assert.strictEqual(await resultsOpen(page),false)
    await page.locator('#home-results>summary').focus()
    await page.keyboard.press('Enter')
    assert.strictEqual(await resultsOpen(page),true)
    assert.match(await visible(),measured)
    await visit(page,'routes/early')
    await visit(page,'archive')
    assert.strictEqual(await resultsOpen(page),true)
    assert.deepStrictEqual(errors,[])
  }finally{await context.close()}
})

test('档案页可用键盘切换轮次，右侧明细随之更新',async()=>{
  const {context,page,errors}=await open({hash:'archive'})
  try{
    await showResults(page)
    const button=page.locator('[data-home-round="3"]')
    await button.focus()
    await page.keyboard.press('Enter')
    assert.match(await page.locator('#home-round h3').innerText(),/第 3 轮/)
    assert.strictEqual(await button.getAttribute('aria-pressed'),'true')
    assert.deepStrictEqual(errors,[])
  }finally{await context.close()}
})

test('档案页展开后的表格在手机和桌面宽度下都不超出所在栏',async()=>{
  for(const viewport of [{width:390,height:844},{width:1280,height:900}]){
    const {context,page}=await open({hash:'archive',viewport})
    try{
      await showResults(page)
      const clipped=await page.evaluate(()=>[...document.querySelectorAll('#home-results table')]
        .filter(t=>t.getBoundingClientRect().right>t.closest('#home-results .hm-two>div, .hm-side').getBoundingClientRect().right+1).length)
      assert.strictEqual(clipped,0,viewport.width+' 宽度下表格超出所在栏')
    }finally{await context.close()}
  }
})

// 07§3.5：formal 单独变化时，首页的跨期判定和最好一期必须跟着变。
test('只有跨期判定数据变化时档案页也重画',async()=>{
  let later=false
  const patch={'**/latest.json':text=>{
    if(!later)return text
    const data=JSON.parse(text)
    data.formal.date=new Date(Date.parse(data.formal.date)+60000).toISOString().replace('.000Z','+00:00')
    for(const row of data.formal.evidence)if(row.factor!=='moe')Object.assign(row,{mean_d_auc:.0123,direction:'领先',verdict:'反例判定'})
    return JSON.stringify(data)
  }}
  const {context,page,errors}=await open({hash:'archive',patch})
  try{
    await showResults(page)
    const stats=page.locator('.hm-stats')
    assert.doesNotMatch(await stats.innerText(),/0\.0123/)
    await page.locator('[data-home-round="3"]').focus()
    later=true
    await page.locator('#refresh').evaluate(el=>el.click())
    await page.waitForFunction(()=>document.querySelector('#message').textContent.includes('记录已更新'))
    assert.match(await stats.innerText(),/\+0\.0123/)
    const text=await page.locator('#paper').innerText()
    assert.match(text,/反例判定/)
    assert.doesNotMatch(text,/两期都与对照持平/)
    assert.strictEqual(await page.evaluate(()=>document.activeElement.dataset.homeRound),'3')
    assert.strictEqual(await resultsOpen(page),true)
    assert.deepStrictEqual(errors,[])
  }finally{await context.close()}
})

// 把最新批次换成指定状态。页面函数是全局的，只替换取数，渲染走原代码。
const stubWindow=(page,state)=>page.evaluate(({run,q,exclusion,date})=>{
  window.__real??=window.sysItem
  window.sysItem=key=>{
    const item=window.__real(key)
    // 页面按对象核对登记，不能复制 spec。字段有无本身会被核对，只在要排除时写入。
    if(!key&&exclusion)item.spec.exclusion='cutoff_and_device'
    return key?item:{...item,capacity:false,
      run:{...item.run,stop:false,verified:false,date,...run},q:{settled:1,failed:0,reserved:0,started:0,queued:0,cost:0,...q}}
  }
},{run:{},q:{},exclusion:false,date:NOW.toISOString(),...state})

test('档案页当前实验的状态与窗口实验页同一口径',async()=>{
  const {context,page,errors}=await open({hash:'archive'})
  try{
    const cases=[
      [{q:{queued:2}},/状态\s*等待领取/],
      [{q:{reserved:1,queued:2}},/状态\s*已预留/],
      [{q:{started:1,reserved:1}},/状态\s*执行中/],
      [{},/状态\s*核验中/],
      [{run:{stop:true}},/状态\s*已停发，原因待核对/],
      [{run:{stop:true},q:{started:1}},/状态\s*已停发 · 快照有在途记录，原因待核对/],
      [{q:{started:1},date:new Date(NOW-3*3600e3).toISOString()},/状态\s*进度已过期/],
      [{run:{verified:true},exclusion:true},/状态\s*不参与选优。时点待核，设备独占异常/],
    ]
    for(const [state,expected] of cases){
      await stubWindow(page,state)
      const got=await page.evaluate(()=>{
        const box=document.createElement('div');box.innerHTML=homeCurrent();document.body.append(box)
        const text=box.innerText,label=windowOutcome(sysItem())[1];box.remove()
        return {text,label}
      })
      assert.match(got.text,expected)
      assert.ok(got.text.includes(got.label),got.label+' 与首页状态不一致：'+got.text)
    }
    assert.deepStrictEqual(errors,[])
  }finally{await context.close()}
})

test('数据不变但快照过期时，档案页当前实验随刷新改口',async()=>{
  const {context,page,errors}=await open({hash:'archive'})
  try{
    await stubWindow(page,{q:{started:1}})
    await page.locator('#refresh').evaluate(el=>el.click())
    await page.waitForFunction(()=>/执行中/.test(document.querySelector('#home-current').innerText))
    await page.clock.setFixedTime(new Date(+NOW+3*3600e3))
    await page.locator('#refresh').evaluate(el=>el.click())
    await page.waitForFunction(()=>/进度已过期/.test(document.querySelector('#home-current').innerText))
    assert.deepStrictEqual(errors,[])
  }finally{await context.close()}
})

test('各轮 E 一致时画一条共用基线，不一致时改为同轮配对',async()=>{
  const {context,page,errors}=await open({hash:'archive'})
  try{
    // 展开状态通过异步 toggle 事件保存。等浏览器派发后再模拟第二次渲染。
    await page.locator('#home-results').evaluate(el=>{
      window.resultsOpened=new Promise(resolve=>el.addEventListener('toggle',()=>resolve(el.open),{once:true}))
    })
    await showResults(page)
    assert.strictEqual(await page.evaluate(()=>window.resultsOpened),true)
    const look=()=>page.evaluate(()=>({
      lines:[...document.querySelectorAll('.hm-plot .hm-eline')].map(p=>p.getAttribute('d')),
      card:document.querySelector('.hm-card').innerText,stats:document.querySelector('.hm-stats').innerText,
      rounds:homeRounds().filter(r=>r.arms).length}))
    const same=await look()
    assert.strictEqual(same.lines.length,1)
    assert.match(same.lines[0],/^M0 .*H100$/)
    // 反例：第二个有证据的轮次换一条低得多的 E。只有它追上了自己的 E，沿用第一轮基线会数错。
    await page.evaluate(()=>{
      const real=homeRounds
      window.homeRounds=()=>{
        const rounds=real(),r=rounds.filter(x=>x.arms)[1]
        const main=r.arms.find(x=>x.arm===r.primary)
        r.arms=r.arms.map(x=>x.arm==='joint_E'?{...x,delta:main.delta.map(v=>v-.001),gain:main.gain-.001}:x)
        return rounds
      }
      render(true)
    })
    const mixed=await look()
    assert.strictEqual(mixed.lines.length,mixed.rounds)
    assert.ok(mixed.lines.every(d=>!d.endsWith('H100')),mixed.lines.join(' '))
    assert.match(mixed.card,/基线不一致/)
    assert.match(mixed.card,/1 轮均值追上同轮的主力神经网络模型 E/)
    assert.match(mixed.stats,/各轮基线不一致/)
    assert.deepStrictEqual(errors,[])
  }finally{await context.close()}
})

// 只改页面里抄录的目标配置。逐批成绩受审计摘要保护，改成绩页面会拒绝加载。
const editMission=change=>({'**/viewer.js*':text=>{
  const [head,rest]=text.split('const missionCatalog=')
  const end=rest.indexOf('\n'),catalog=JSON.parse(rest.slice(0,end))
  change(catalog)
  return head+'const missionCatalog='+JSON.stringify(catalog)+rest.slice(end)
}})
const stageCard=(page,key)=>page.locator('.ms-stage',{has:page.locator('header b',{hasText:key})}).first()

// 04 §4、07§5：当前攻坚、核心问题从目标配置和已核验读数推导，不写死 G0；三层证据分开列。
test('档案页按读数推导当前目标，达成层级分开列',async()=>{
  const {context,page,errors}=await open({hash:'archive'})
  try{
    assert.strictEqual(await page.locator('.ms-current header b').innerText(),'G0')
    assert.match(await page.locator('.ms-hero').innerText(),/阶段二[\s\S]*记录显示[\s\S]*读数还没进公开快照[\s\S]*能否追平同输入强树/)
    for(const part of ['开发','独立验证','正式达成'])
      assert.match(await stageCard(page,'G0').innerText(),new RegExp(part),part)
    // 研究记录写明通过、公开读数还没跟上：两样分开写，记录不冒充已核验读数。
    assert.match(await stageCard(page,'G0').innerText(),/记录已过 · 待核对[\s\S]*第 53、55 批[\s\S]*公开快照内的更早批次[\s\S]*够到门槛 0 组/)
    assert.doesNotMatch(await stageCard(page,'G0').innerText(),/稳定复验/)
    assert.match(await page.locator('.ms-long').innerText(),/长期挑战[\s\S]*0\.200/)
    await page.click('.ms-tile.bad')
    await settle(page)
    assert.strictEqual(await page.locator('.am-views [data-am-view="negative"]').getAttribute('aria-pressed'),'true')
    assert.ok(await page.locator('.am-leaf').count()>0)
    assert.strictEqual(await page.locator('.am-leaf:not(.st-negative)').count(),0)
    assert.deepStrictEqual(errors,[])
  }finally{await context.close()}
  // 同一批读数，门槛放到它们以下，当前攻坚就该移到下一级。
  const eased=await open({hash:'archive',patch:editMission(c=>{c.stages.find(s=>s.key==='G0').threshold=-0.05})})
  try{
    assert.strictEqual(await eased.page.locator('.ms-current header b').innerText(),'G1')
    assert.match(await stageCard(eased.page,'G0').innerText(),/已稳定复验/)
    assert.doesNotMatch(await stageCard(eased.page,'G0').innerText(),/待核对/,'公开读数够到以后不再挂记录')
    assert.doesNotMatch(await eased.page.locator('.ms-hero').innerText(),/尚未稳定优于|记录显示/)
    assert.deepStrictEqual(eased.errors,[])
  }finally{await eased.context.close()}
})

// 反例：没有通过记录时，首页只按公开读数下结论。
test('去掉通过记录后档案页回到公开读数的判断',async()=>{
  const {context,page,errors}=await open({hash:'archive',patch:editMission(c=>{c.reported=[]})})
  try{
    assert.match(await page.locator('.ms-hero').innerText(),/预训练尚未稳定优于匹配条件下的随机初始化/)
    assert.match(await stageCard(page,'G0').innerText(),/未达成|结果不一致/)
    assert.doesNotMatch(await stageCard(page,'G0').innerText(),/待核对/)
    await visit(page,'routes/early')
    assert.strictEqual(await page.locator('.ml-reported').count(),0)
    assert.deepStrictEqual(errors,[])
  }finally{await context.close()}
})

// 反例：没有可比读数时写“暂无”，不写成零、未达成或正常。
test('缺少匹配对照时档案页写明暂无，不当成未达成',async()=>{
  const {context,page,errors}=await open({hash:'archive',patch:editMission(c=>{
    c.pretraining.contrasts=[['pwm_next_absent','pwm_next_random','不存在的对照']]
  })})
  try{
    const card=await stageCard(page,'G0').innerText()
    assert.match(card,/公开快照内的更早批次：暂无可比读数[\s\S]*尚无整批核验的对照/)
    assert.doesNotMatch(card,/未达成|稳定复验|读数够到/)
    assert.match(await page.locator('.ms-hero').innerText(),/读数还没进公开快照/)
    assert.match(await page.locator('.ms-facts').innerText(),/暂无有效对照/)
    assert.deepStrictEqual(errors,[])
  }finally{await context.close()}
})

// 07§5.4：当前运行状态只说最近一次同步，历史范围另起一节，切换范围时统计一起换。
test('早期健康度分开最后状态与历史范围',async()=>{
  const {context,page,errors}=await open({hash:'research-health/history'})
  try{
    await page.locator('summary',{hasText:'早期窗口实验的最后状态'}).click()
    const now=page.locator('.rh-now'),past=page.locator('.rh-history')
    assert.match(await now.innerText(),/最近一次同步[\s\S]*页面没有实时数据源[\s\S]*当前科研目标[\s\S]*下一步研究方向/)
    assert.doesNotMatch(await now.innerText(),/运行中|暂停同类追加|风险/)
    assert.match(await past.innerText(),/历史评测范围[\s\S]*数据集[\s\S]*任务[\s\S]*时间窗口[\s\S]*契约版本[\s\S]*统计截止[\s\S]*有效样本/)
    const facts=()=>page.locator('.rh-scope-facts').innerText()
    const first=await facts(),state=await now.innerText()
    await visit(page,'research-health/1.5/all')
    await page.locator('summary',{hasText:'早期窗口实验的最后状态'}).click()
    assert.notStrictEqual(await facts(),first)
    assert.match(await facts(),/契约版本\s*1\.5/)
    assert.match(await page.locator('.rh-history .linehead').innerText(),/契约 1\.5/)
    assert.strictEqual(await now.innerText(),state,'当前状态不随历史范围切换')
    assert.deepStrictEqual(errors,[])
  }finally{await context.close()}
})

// 07§5：节点能追到实验和轮次；轮次能看到改进与反馈决策；缺失照实写。
test('算法焦点、节点详情和轮次因果链互相追溯',async()=>{
  const {context,page,errors}=await open({hash:'algorithm-map'})
  try{
    assert.match(await page.locator('.am-focus-band').innerText(),/当前攻坚 G0[\s\S]*正在攻坚的算法分支[\s\S]*负向结果[\s\S]*值得优先探索的空白/)
    await page.click('.am-doubts [data-am-view="doubt:control"]')
    assert.ok(await page.locator('.am-leaf').count()>0)
    assert.strictEqual(await page.locator('.am-leaf:not(.st-mixed)').count(),0)
    await visit(page,'algorithm-map/d6.dist.next')
    const panel=await page.locator('#am-panel').innerText()
    const order=['算法原理','要解决的科研问题','对应研究假设','与已有算法的区别','实验与有效对照','最佳有效结果与基线',
      '跨窗口、跨任务稳定性','当前结论与证据等级','失败原因与已有反例','后续建议','关联实验及研究轮次']
    const at=order.map(t=>panel.indexOf(t))
    assert.ok(at.every((x,i)=>x>=0&&(!i||x>at[i-1])),'详情顺序 '+at.join(','))
    assert.match(panel,/尚未登记假设/)
    const round=page.locator('#am-panel .am-rounds a').first()
    const href=await round.getAttribute('href')
    await round.click()
    await settle(page)
    const chain=await page.locator('.evo-chain').innerText()
    const steps=['研究问题','为什么做','提出假设','算法改进','对照实验','实验结果','科研结论','下一轮决策']
    const where=steps.map(t=>chain.indexOf(t))
    assert.ok(where.every((x,i)=>x>=0&&(!i||x>where[i-1])),href+' 因果链顺序 '+where.join(','))
    await visit(page,'routes/evolution/y11lr')
    assert.match(await page.locator('.evo-chain').innerText(),/技术中止，没有可采信的读数[\s\S]*没有登记下一轮行动/)
    assert.strictEqual(await page.locator('.evo-chain .evo-result').count(),0)
    assert.deepStrictEqual(errors,[])
  }finally{await context.close()}
})

test('桌面与手机宽度下新增区块不产生横向滚动',async()=>{
  for(const width of [1920,1440,1280,1024,390]){
    const {context,page}=await open({viewport:{width,height:900}})
    try{
      for(const hash of ['home','archive','research-health','research-health/history','algorithm-map','algorithm-map/d6.dist.next','routes/evolution/yf','routes/path/d4.tsffn.readout']){
        await visit(page,hash)
        const extra=await page.evaluate(()=>document.documentElement.scrollWidth-document.documentElement.clientWidth)
        assert.ok(extra<=1,width+' '+hash+' 多出 '+extra+' 像素')
      }
    }finally{await context.close()}
  }
})

// 07§5：研究路径按真实登记呈现。成果状态与算法地图一致，引用和续跑不进路径。
test('研究路径筛选、成果高亮、路径摘要与地图反向入口',async()=>{
  const {context,page,errors}=await open({hash:'routes/graph'})
  const off=()=>page.locator('.evo-node.evo-off').count()
  const lit=()=>page.locator('.evo-node:not(.evo-off)').evaluateAll(all=>all.map(a=>a.dataset.evo))
  try{
    assert.deepStrictEqual(await page.locator('[data-evo-view]').allInnerTexts(),['全部路径','已产生成果','潜力路径','失败转向','当前研究路径'])
    assert.strictEqual(await off(),0)
    // 登记的每条关系在公开快照里都能核到原句，没有被悄悄丢掉。
    const registered=await page.evaluate(()=>lineageCatalog.edges.length)
    assert.strictEqual(Number(await page.locator('.evo-stats div',{hasText:'演进关系'}).locator('strong').innerText()),registered)
    const cards=await page.locator('.evo-card').evaluateAll(all=>all.map(c=>[c.dataset.evoPath,c.querySelector('.am-status').innerText.trim()]))
    assert.ok(cards.length>1)
    assert.match(cards[0][1],/稳定有效/,'稳定成果排在最前')
    await page.click('[data-evo-view="potential"]')
    const potential=await page.locator('.evo-card').allInnerTexts()
    assert.ok(potential.length&&potential.every(t=>t.includes('值得继续')))
    assert.ok(await off()>0)
    await page.click('[data-evo-view="turns"]')
    assert.ok(await page.locator('.evo-turns li').count()>0)
    assert.strictEqual(await page.locator('.evo-edge:not(.evo-off):not([data-types~="pivot"])').count(),0)
    await page.click('[data-evo-view="current"]')
    assert.match(await page.locator('.evo-now').innerText(),/当前研究路径：.+→/)
    await page.click('[data-evo-view="all"]')
    assert.strictEqual(await off(),0)

    // 点成果节点：传承链、转折和衍生保持明亮，其余淡化；引用和续跑线不点亮。
    await page.click('.evo-node[data-evo="weekpair"]')
    const seen=await lit()
    for(const key of ['weekpair','volume','windows','refine','y9'])assert.ok(seen.includes(key),key)
    assert.ok(await off()>0)
    assert.strictEqual(await page.locator('.evo-edge.evo-g-ref:not(.evo-off)').count(),0)
    assert.match(await page.locator('#evo-panel').innerText(),/所在研究路径[\s\S]*路径成果不代表本实验单独有效/)
    await page.click('[data-evo-clear]')
    assert.strictEqual(await off(),0)

    await visit(page,'routes/path/d7.stable.ema-long')
    const summary=await page.locator('#evo-path').innerText()
    const order=['核心科学问题与最初假设','演进过程与关键转折','继承、改进与组合的机制','最终成果、关键指标与验证范围',
      '后续复验与衍生研究','已排除的分支与失败经验','可复用配方与下一步']
    const at=order.map(t=>summary.indexOf(t))
    assert.ok(at.every((x,i)=>x>=0&&(!i||x>at[i-1])),'摘要顺序 '+at.join(','))
    await page.click('[data-evo-summary]')
    assert.ok(Math.abs(await page.locator('#evo-path').evaluate(el=>el.getBoundingClientRect().top))<40)
    const path=await lit()
    for(const key of ['early:2','early:9','early:17','early:22'])assert.ok(path.includes(key),key)
    assert.ok(!path.includes('pool'),'无关轮次应淡化')
    await page.locator('#evo-path .evo-proof summary').first().click()
    assert.ok((await page.locator('#evo-path blockquote').first().innerText()).length>=6)
    assert.ok(await page.locator('#evo-path .evo-proof cite a').count()>0)
    // 路径里的节点跳到实验本身。
    await page.locator('#evo-path .evo-steps a[data-evo="early:17"]').first().click()
    assert.strictEqual(await page.evaluate(()=>location.hash),'#routes/evolution/early:17')
    assert.match(await page.locator('#evo-panel').innerText(),/早期 B17[\s\S]*批次结论[\s\S]*依据的前序研究/)
    // 从摘要里跳过来，停在这个实验的详情上；详情里的路径链接再跳回摘要。
    assert.ok(Math.abs(await page.locator('#evo-panel').evaluate(el=>el.getBoundingClientRect().top))<40)
    await page.locator('#evo-panel a[data-evo-path="d7.stable.ema-long"]').click()
    assert.ok(Math.abs(await page.locator('#evo-path').evaluate(el=>el.getBoundingClientRect().top))<40)
    assert.strictEqual(await page.evaluate(()=>location.hash),'#routes/path/d7.stable.ema-long')

    // 反向入口：成果节点有路径链接，没有成果的节点没有；两处状态一致。
    await visit(page,'algorithm-map/d7.stable.ema-long')
    assert.match(await page.locator('#am-panel').innerText(),/稳定有效/)
    await page.locator('#am-panel a[href="#routes/path/d7.stable.ema-long"]').click()
    await settle(page)
    assert.match(await page.locator('#evo-path h3').innerText(),/EMA/)
    const bad=await page.evaluate(()=>(amDerive(),algorithmCatalog.nodes.find(n=>amEntry(n.id).status==='negative').id))
    await visit(page,'algorithm-map/'+bad)
    assert.strictEqual(await page.locator('#am-panel a[href^="#routes/path/"]').count(),0)
    assert.deepStrictEqual(errors,[])
  }finally{await context.close()}
})

test('研究摘录里找不到原句时，早期关系不画也不进路径',async()=>{
  const {context,page,errors}=await open({hash:'routes/graph',patch:{'**/viewer.js*':t=>t.replace('L3 的设置早已写进 B17','登记里改过的引句')}})
  try{
    assert.strictEqual(await page.locator('.evo-edge[data-from="early:17"][data-to="early:18"]').count(),0)
    const registered=await page.evaluate(()=>lineageCatalog.edges.length)
    assert.strictEqual(Number(await page.locator('.evo-stats div',{hasText:'演进关系'}).locator('strong').innerText()),registered-1)
    assert.deepStrictEqual(errors,[])
  }finally{await context.close()}
})

// 07§5：默认视图是路线总览。首层只给结论，实验编号和内部代号收在第三层。
test('路线总览首屏直接给出结论、发现和下一步，不露实验编号',async()=>{
  const {context,page,errors}=await open({hash:'routes/early'})
  try{
    const top=await page.locator('.ml-top').innerText()
    assert.match(top,/训练内有效[\s\S]*跨期稳定有效[\s\S]*独立锁定评测通过[\s\S]*重要发现[\s\S]*下一步值得投入/)
    assert.match(top,/持平/)
    // 公开快照之后的通过记录放在首屏最前面，写明数字没包含它。
    assert.match(await page.locator('.ml-reported').innerText(),/公开快照之后[\s\S]*第 53、55 批[\s\S]*还没包含这批结果/)
    assert.strictEqual(await page.locator('.ml-find').count(),3)
    // 下一步按科研优先级排列，P0 是当前要突破的目标层级。
    assert.deepStrictEqual(await page.locator('.ml-todo a').evaluateAll(all=>all.map(e=>e.dataset.p)),['P0','P1','P1','P2'])
    assert.match(await page.locator('.ml-todo li').first().innerText(),/突破 G1/)
    assert.match(await page.locator('.ml-find').nth(2).innerText(),/NEXT 原预训练配方出现负迁移[\s\S]*修复前[\s\S]*不能据此否定预训练方向/)
    // 预训练主线的限制条件不用展开就能看到。
    assert.match(await page.locator('#ml-pretrain h3').innerText(),/Transformer 时序预训练与迁移/)
    assert.ok(await page.locator('#ml-pretrain .ml-say>.ml-caveat').isVisible())
    assert.match(await page.locator('#ml-pretrain .ml-say>.ml-caveat').innerText(),/修复前[\s\S]*不代表预训练方向无效/)
    const lines=await page.evaluate(()=>mainlineCatalog.lines.map(l=>l.id))
    assert.deepStrictEqual(await page.locator('.ml-line').evaluateAll(all=>all.map(e=>e.id.slice(3))),lines)
    // 登记声称的方向在这份快照上全部核得上，没有新批次漏归纳。
    assert.strictEqual(await page.locator('.ml-pending').count(),0)
    assert.strictEqual(await page.locator('.ml-fresh').count(),0)
    const first=await page.locator('.ml').innerText()
    // NEXT 是研究负责人指定写进首屏标题的算法名；实验臂名和批内编号仍不露。
    assert.doesNotMatch(first,/pwm_|joint_|\b[RBV]\d{1,2}\b|\bH\d{2}\b/)
    assert.strictEqual(await page.locator('.ml details[open]').count(),0,'第二层和第三层默认收起')
    assert.strictEqual(await page.locator('.evo-node').count(),0)
    assert.deepStrictEqual(errors,[])
  }finally{await context.close()}
})

test('主线逐层展开：局部演进图、原假设与额外发现、编号与配对',async()=>{
  const {context,page,errors}=await open({hash:'routes/early'})
  try{
    await page.click('#ml-readout .ml-more>summary')
    const nodes=await page.evaluate(()=>mainlineCatalog.lines.find(l=>l.id==='readout').nodes.length)
    assert.strictEqual(await page.locator('#ml-readout .ml-node').count(),nodes)
    assert.match(await page.locator('#ml-readout .ml-why').innerText(),/原假设未成立[\s\S]*过程中的额外发现/)
    assert.strictEqual(await page.locator('#ml-ev-readout').evaluate(d=>d.open),false)
    await page.click('[data-ml-node="readout:total"]')
    assert.strictEqual(await page.locator('#ml-ev-readout').evaluate(d=>d.open),true)
    assert.strictEqual(await page.evaluate(()=>document.activeElement.id),'ml-ev-readout-total')
    const block=page.locator('#ml-ev-readout-total')
    assert.match(await block.innerText(),/R11[\s\S]*种子 17[\s\S]*种子 43[\s\S]*yambda-11\.md/)
    assert.ok(await block.locator('a[href="#routes/evolution/volume"]').count()>0)
    assert.ok(await block.locator('a[href="#process/timeline/volume"]').count()>0)
    assert.ok(await block.locator('a[href="#process/decisions/volume"]').count()>0)
    // 窗口批次用批次标题区分，几个链接不能长得一模一样。
    const names=await page.locator('#ml-ev-readout-windows .ml-rounds li>a').allInnerTexts()
    assert.strictEqual(new Set(names).size,names.length,names.join(' / '))
    // 每个节点都有自己的证据块。
    assert.deepStrictEqual(await page.evaluate(()=>[...document.querySelectorAll('[data-ml-node]')]
      .map(b=>'ml-ev-'+b.dataset.mlNode.replace(':','-')).filter(id=>!document.getElementById(id))),[])
    assert.ok(await page.locator('#ml-ev-readout a[href^="#algorithm-map"]').count()>0)
    assert.deepStrictEqual(errors,[])
  }finally{await context.close()}
})

test('两个视图来回切换，单条主线和演进图深链接直达',async()=>{
  const {context,page,errors}=await open({hash:'routes/line/pretrain'})
  try{
    assert.strictEqual(await page.locator('#ml-pretrain .ml-more').evaluate(d=>d.open),true)
    assert.strictEqual(await page.locator('#ml-readout .ml-more').evaluate(d=>d.open),false)
    assert.ok(Math.abs(await page.locator('#ml-pretrain').evaluate(e=>e.getBoundingClientRect().top))<40)
    await page.locator('.ml-views a',{hasText:'全部实验关系图'}).click()
    await settle(page)
    assert.strictEqual(await page.evaluate(()=>location.hash),'#routes/graph')
    assert.ok(await page.locator('.evo-node').count()>=20)
    assert.match(await page.locator('.ml-read').innerText(),/原假设[\s\S]*可以同时成立/)
    await page.click('[data-evo-view="potential"]')
    assert.strictEqual(await page.evaluate(()=>location.hash),'#routes/graph','在图里筛选后仍留在图里')
    await page.locator('.ml-views a',{hasText:'路线总览'}).click()
    await settle(page)
    assert.strictEqual(await page.locator('.ml-line').count()>0,true)
    await visit(page,'routes/evolution/pool')
    assert.strictEqual(await page.locator('.ml-views a[aria-current]').innerText(),'全部实验关系图')
    assert.deepStrictEqual(errors,[])
  }finally{await context.close()}
})

test('反例：读数和登记声称的方向对不上时不给数字',async()=>{
  const claim='"items":[["volume","pwm_volume_total","pwm_mean"]],"expect":"up"'
  const {context,page,errors}=await open({hash:'routes/early',patch:{'**/viewer.js*':t=>{
    assert.ok(t.includes(claim))
    return t.replace(claim,claim.replace('"up"','"down"'))
  }}})
  try{
    assert.match(await page.locator('#ml-readout .ml-metric').nth(1).innerText(),/读数待核/)
    assert.doesNotMatch(await page.locator('#ml-readout .ml-metric').nth(1).innerText(),/0\.\d{3}/)
    assert.deepStrictEqual(errors,[])
  }finally{await context.close()}
})

test('路线总览在手机和桌面宽度下展开后都没有横向滚动',async()=>{
  for(const width of [1920,1280,1024,390,360]){
    const {context,page}=await open({hash:'routes/early',viewport:{width,height:900}})
    try{
      await page.evaluate(()=>document.querySelectorAll('.ml details').forEach(d=>{d.open=true}))
      await settle(page)
      const extra=await page.evaluate(()=>document.documentElement.scrollWidth-document.documentElement.clientWidth)
      assert.ok(extra<=1,width+' 多出 '+extra+' 像素')
    }finally{await context.close()}
  }
})

// 07§5.4：科研效能只评研究过程。卡时按批次号取自公开回传，对不上的批次列出来，没有回传时写暂不能算。
const withFeed=(over={},change=r=>r)=>({'**/latest.json':text=>{
  const registry=change(structuredClone(REGISTRY)),at=Date.parse('2026-12-22T03:00:00Z')/1000
  const run=(batch,factor,hours)=>({batch,factor,hours,date:'2026-12-20T04:00:00Z',evidence:String(batch).padStart(64,'0')})
  const research=over===null?undefined:{schema:'research-feed-v1',at,waiting:0,excluded:[],
    runs:[run(35,'finetune.lr',6),run(40,'finetune.lr',2),run(53,'finetune.freeze_epochs',8),run(99,'model.unknown_part',4)],...over}
  return JSON.stringify({...JSON.parse(text),registry,research})
}})
test('已签收再补登记的批次只列在途，问题详情和科研效能使用同一登记时点',async()=>{
  const patch=withRegistry(r=>{
    const q={...r.questions[0],id:'Q-0009',origin:'registered',status:'open',executions:[],designs:[],
      decision:null,decisions:[],undecided:0,missing_controls:[],ladder:[],hypothesis:'在途补登样例'}
    r.questions.push(q)
    r.flying[1].question=q.id
    r.registration={[q.id]:'after'}
    return r
  })
  const {context,page,errors}=await open({patch})
  try{
    const now=await page.locator('section[aria-label="正在做和下一步"]').innerText()
    assert.equal(now.split('Q-0009').length-1,1)
    assert.match(now,/第 71 批\s+Q-0009/)
    const row=await page.locator('section[aria-label="研究问题"] tbody tr',{hasText:'Q-0009'}).innerText()
    assert.match(row,/第 71 批已回传，等清账/)
    const detail=(await visit(page,'research/Q-0009')).text
    assert.match(detail,/签收后补登/)
    assert.match(detail,/第 71 批已回传，等清账/)
    assert.doesNotMatch(detail,/还没有执行|尚未关联执行|事先登记/)
    assert.match((await visit(page,'research-health')).text,/事先登记的问题\s+0 \/ 4\s/)
    assert.deepStrictEqual(errors,[])
  }finally{await context.close()}
})

test('科研效能写明分子分母，对不上的批次列出来，不放模型差值',async()=>{
  const {context,page,errors}=await open({hash:'research-health',patch:withFeed()})
  try{
    const text=await page.locator('#paper').innerText()
    assert.match(text,/3 个问题里有 2 个还没有结论/)
    assert.match(text,/有结论的问题\s+1 \/ 3\s/)
    assert.match(text,/最长 2\.0 天/)
    assert.match(text,/事先登记的问题\s+0 \/ 3\s/)
    assert.match(text,/20\.0 卡时/)
    assert.match(text,/回传里的第 99 批没有登记/)
    assert.match(text,/登记里的第 [\d、]+ 批没有回传，卡时没有计入/)
    assert.match(text,/model\.unknown_part/,'没有中文名的因素显示原名，不留空')
    // 模型差值只出现在“投入与成绩”的走势里，其余指标只评研究过程。
    const trend=await page.locator('section[aria-label="投入与成绩"]').innerText()
    assert.doesNotMatch(text.replace(trend,''),/ΔAUC|[+−]0\.\d{3}|最近回传/)
    assert.strictEqual(await page.locator('.rh-feed,.rh-band,.rg-archive').count(),0)
    assert.deepStrictEqual(errors,[])
  }finally{await context.close()}
  const none=await open({hash:'research-health',patch:withFeed(null)})
  try{
    assert.match(await none.page.locator('#paper').innerText(),/没有公开回传，卡时和等待时间暂不能算[\s\S]*暂不能算/)
    assert.doesNotMatch(await none.page.locator('#paper').innerText(),/NaN|undefined|null|0\.0 卡时/)
    assert.deepStrictEqual(none.errors,[])
  }finally{await none.context.close()}
  const empty=await open({hash:'research-health',patch:withFeed({runs:[]},r=>({...r,questions:[],comparisons:[],pending:[]}))})
  try{
    assert.match(await empty.page.locator('#paper').innerText(),/还没有登记研究问题[\s\S]*还没有数据/)
    assert.doesNotMatch(await empty.page.locator('#paper').innerText(),/NaN|Infinity|undefined/)
    assert.deepStrictEqual(empty.errors,[])
  }finally{await empty.context.close()}
})

test('迁移设备读数分批展示，手机可查末次与缺口，历史队列不顶替，过期时清空',async()=>{
  const t=Number(NOW)/1000
  const rows=Array.from({length:50},(_,i)=>[t-(49-i)*300,3,2,2,110,110,2,60,120,0,0,0,0,0])
  const slots=rows.map((_,i)=>i<2?3:2)
  const digest=require('node:crypto').createHash('sha256').update(JSON.stringify([1,t,[[35,0,slots,1,rows]]])).digest('hex')
  const devices={schema:1,at:t,pools:[{batch:35,pool:0,slots,cpu:1,rows}],digest}
  const patch={'**/latest.json':text=>JSON.stringify({...JSON.parse(text),registry:REGISTRY,devices})}
  const {context,page,errors}=await open({hash:'system-monitor',patch,viewport:{width:390,height:844}})
  try{
    const link=page.locator('a[href="#system-monitor/transfer-35"]')
    assert.strictEqual(await link.count(),1)
    await link.click()
    await page.locator('.sys-latest').waitFor()
    assert.match(await page.locator('#paper').innerText(),/第 35 批[\s\S]*55\.00%/)
    assert.strictEqual(await page.locator('.sys-seats i').count(),2)
    assert.strictEqual(await page.locator('.sys-queue').count(),0)
    assert.ok(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth+1))
    await page.locator('details summary',{hasText:'50 个采样点'}).click()
    await page.locator('select[data-samples]').selectOption('48')
    assert.strictEqual(await page.locator('.sys-values tbody tr').count(),2)
    assert.match(await page.locator('.sys-values').innerText(),/2 \/ 2 \/ 3/)
    await visit(page,'system-monitor/transfer-35/30')
    assert.match(await page.locator('#paper').innerText(),/7 个采样点/)
    await page.clock.setFixedTime(new Date(+NOW+7*864e5))
    await page.locator('#refresh').evaluate(el=>el.click())
    await page.waitForFunction(()=>document.querySelector('#paper').innerText.includes('最近 7 天没有本批读数'))
    assert.deepStrictEqual(errors,[])
  }finally{await context.close()}
})

test('设备采样过期就收起并写明时间，被清理后写没有采样',async()=>{
  const {context,page,errors}=await open({hash:'system-monitor',patch:withRegistry()})
  const device=page.locator('details>summary',{hasText:'设备 ·'})
  try{
    assert.strictEqual(await device.count(),0,'两天内的采样直接显示')
    await page.clock.setFixedTime(new Date(+NOW+3*864e5))
    await visit(page,'home');await visit(page,'system-monitor')
    assert.match(await device.innerText(),/最近一次采样 2026-12-\d{2}/)
    assert.strictEqual(await page.locator('.sys').isVisible(),false)
    await page.clock.setFixedTime(new Date(+NOW+20*864e5))
    await page.locator('#refresh').evaluate(el=>el.click())
    await page.waitForFunction(()=>/最近 7 天没有采样/.test(document.querySelector('#paper').innerText))
    assert.deepStrictEqual(errors,[])
  }finally{await context.close()}
})

test('没有登记时各现状页写明没有，不拿早期数据顶替',async()=>{
  const {context,page,errors}=await open()
  try{
    for(const hash of ['home','research','benchmark','research-health']){
      const got=await visit(page,hash)
      assert.match(got.text,/没有研究登记[\s\S]*早期档案/,hash)
      assert.doesNotMatch(got.text,/[+−-]0\.\d{3}|G0|记录显示/,hash)
    }
    assert.deepStrictEqual(errors,[])
  }finally{await context.close()}
})

test('正式判定单独一页，旧训练内基准归入档案',async()=>{
  const {context,page,errors}=await open({hash:'benchmark/formal',patch:withRegistry()})
  try{
    assert.match(await page.locator('#paper').innerText(),/跨期与锁定[\s\S]*2026-12-19[\s\S]*未通过/)
    assert.deepStrictEqual(await page.locator('.bm-tabs').first().locator('a').allInnerTexts(),['跨期验证','独立锁定'])
    assert.strictEqual(await page.locator('.rg-archive').count(),0)
    await page.locator('.bm-tabs a',{hasText:'独立锁定'}).first().click()
    await settle(page)
    assert.match(await page.locator('#paper').innerText(),/尚无独立锁定成绩/)
    assert.strictEqual((await visit(page,'round')).current,'benchmark')
    const now=await visit(page,'benchmark')
    assert.strictEqual(await page.locator('.bm').count(),0,'训练内比较页不再混排旧基准')
    assert.match(now.text,/训练内全部比较/)
    assert.deepStrictEqual(errors,[])
  }finally{await context.close()}
})

test('漏写的中止原因和地图节点进首页待办，写了的显示原因',async()=>{
  const change=r=>{
    const q=r.questions[0],first=q.executions[0]
    q.executions.push({...first,id:'X-0091',batch:91,progress:'stopped',validity:'pending',cause:null},{...first,id:'X-0092',batch:92,progress:'stopped',validity:'pending',cause:'technical'})
    r.pending.push({question:q.id,kind:'no_node',items:[]},{question:q.id,kind:'no_cause',items:['X-0091']})
    return r
  }
  const {context,page,errors}=await open({hash:'home',patch:withFeed({},change)})
  try{
    const text=await page.locator('#paper').innerText()
    assert.match(text,/没有对应算法地图\s*1/)
    assert.match(text,/第 91 批中止，还没写原因/)
    await visit(page,'system-monitor')
    const row=n=>page.locator('section[aria-label="研究执行"] tr',{hasText:`第 ${n} 批`}).last().innerText()
    assert.match(await row(91),/还没写/)
    assert.match(await row(92),/技术故障/)
    assert.doesNotMatch(await page.locator('section[aria-label="研究执行"]').innerText(),/第 92 批[^\n]*重跑/)
    assert.deepStrictEqual(errors,[])
  }finally{await context.close()}
})

test('正反两个问题互相指明，被取代的旧登记不计数，中止不写成等核对',async()=>{
  const change=r=>{
    const q=r.questions.find(x=>x.id==='Q-0008'),first=q.executions[0],old=q.executions.find(x=>x.batch===58)
    old.validity='incomparable'
    q.executions.push({...first,id:'X-0090',batch:58},{...first,id:'X-0091',batch:70,progress:'stopped',validity:'pending'})
    r.questions.push({...structuredClone(q),id:'Q-0010',nodes:[],executions:[],designs:[],decisions:[],decision:null,status:'open',ladder:[],missing_controls:[],
      change:{...q.change,value:q.change.control,control:q.change.value}})
    return r
  }
  const {context,page,errors}=await open({hash:'research/Q-0008',patch:withFeed({},change)})
  try{
    const text=await page.locator('#paper').innerText()
    assert.match(text,/与Q-0010是同一比较的反方向/)
    const runs=page.locator('section[aria-label="执行"]')
    assert.match(await runs.innerText(),/第 53 批\s*2026-12-20 12:00:00 回传/)
    assert.match(await runs.innerText(),/没有回传时间/)
    assert.match(await runs.locator('summary').innerText(),/旧登记 1 次，不计数/)
    assert.match(await runs.locator('tr',{hasText:'第 70 批'}).innerText(),/已中止/)
    assert.doesNotMatch(await runs.locator('tr',{hasText:'第 70 批'}).innerText(),/等核对/)
    const list=await visit(page,'research')
    assert.match(list.text,/8 次\s*第 53、55、57、58、59、61、64、70 批/)
    await visit(page,'algorithm-map')
    assert.match(await page.locator('.rg-loose').innerText(),/Q-0010/)
    assert.doesNotMatch(await page.locator('.rg-loose').innerText(),/Q-0008/)
    assert.match(await page.locator('.am-focus-head').innerText(),/当前攻坚 G1/)
    assert.deepStrictEqual(errors,[])
  }finally{await context.close()}
})

// 07§5.4：有登记后，现状、问题、评测、运行和算法地图都只取登记里的状态。
test('有登记时首页只显示登记的状态，手工记录不再出现',async()=>{
  const {context,page,errors}=await open({patch:withRegistry()})
  try{
    const text=await page.locator('#paper').innerText()
    assert.match(text,/相对同输入强树还没够到 G1/)
    assert.match(text,/最新决定：Q-0008 支持。测试用决定：两个窗口都胜过随机初始化/)
    assert.doesNotMatch(text,/记录已过|记录显示|[+−-]0\.\d{3}/)
    assert.strictEqual(await page.locator('.rg-now header b').innerText(),'G1')
    assert.match(await page.locator('.rg-todo').innerText(),/没能登记的回传[\s\S]*第 66 批[\s\S]*缺对照[\s\S]*缺同输入强树对照/)
    assert.match(text,/下一步：/)
    // 早期窗口实验只在档案页，有登记时那里也不再推导目标。
    assert.strictEqual(await page.locator('#home-current').count(),0)
    await visit(page,'archive')
    assert.strictEqual(await page.locator('#home-current').isVisible(),true)
    assert.strictEqual(await page.locator('.ms-route').count(),0)
    const line=await visit(page,'routes/early')
    assert.doesNotMatch(line.text,/公开快照之后/)
    assert.deepStrictEqual(errors,[])
  }finally{await context.close()}
})

test('研究问题页从假设讲到结论，换任务只换证据',async()=>{
  const {context,page,errors}=await open({hash:'research',patch:withRegistry()})
  try{
    assert.strictEqual(await page.locator('.rg-table tbody tr').count(),3)
    await page.locator('.rg-table a',{hasText:'Q-0008'}).click()
    await settle(page)
    const text=await page.locator('#paper').innerText()
    for(const part of [/负责人/,/追平同输入强树/,/以前的决定/,/什么算反例/,/何时停/,/第 53 批/,/引自文档/,/还缺：同输入强树/])assert.match(text,part)
    const table=page.locator('section[aria-label="证据"] .rg-table').first()
    const before=await table.innerText()
    assert.match(before,/强树来自第 58 批/)
    assert.match(before,/强树来自第 59 批/)
    await page.selectOption('#rg-task','drop_75')
    assert.notStrictEqual(await table.innerText(),before)
    assert.doesNotMatch(await table.innerText(),/强树来自/)
    assert.strictEqual(await page.evaluate(()=>document.activeElement.id),'rg-task')
    assert.match((await visit(page,'research/Q-9999')).text,/没有这个问题/)
    assert.deepStrictEqual(errors,[])
  }finally{await context.close()}
})

test('评测、运行与算法地图都连到登记的问题',async()=>{
  const {context,page,errors}=await open({hash:'benchmark',patch:withRegistry()})
  try{
    const rows=page.locator('section[aria-label="训练内全部比较"] tbody tr')
    const main=await rows.count()
    assert.match(await rows.first().innerText(),/对|AUC/)
    await page.check('#rg-all')
    assert.ok(await rows.count()>main,'勾选后应多出变体')
    const run=await visit(page,'system-monitor')
    assert.match(run.text,/第 39、49 批没有任何记录/)
    assert.match(run.text,/第 60、63 批是同一份设计，读数完全相同/)
    await visit(page,'algorithm-map/d7.lowlr.freeze')
    assert.match(await page.locator('#am-panel').innerText(),/登记的研究问题[\s\S]*Q-0008[\s\S]*支持/)
    assert.match(await page.locator('#am-panel').innerText(),/状态取自研究登记/)
    assert.match(await page.locator('#am-panel .am-status').first().innerText(),/初步有效/)
    assert.deepStrictEqual(errors,[])
  }finally{await context.close()}
})

test('反例：登记停更要写明，格式不认识时按没有登记处理',async()=>{
  const stale=await open({patch:withRegistry(r=>({...r,at:NOW/1000-30*3600}))})
  try{assert.match(await stale.page.locator('.ms-hero').innerText(),/已 30 小时没有更新/)
    for(const hash of ['research-health','system-monitor'])assert.match((await visit(stale.page,hash)).text,/已 30 小时没有更新/,hash)
  }finally{await stale.context.close()}
  const old=await open({patch:withRegistry(r=>({...r,schema:'research-registry-public-v0'}))})
  try{
    assert.strictEqual(await old.page.locator('.rg-ladder').count(),0)
    assert.match((await visit(old.page,'research')).text,/还没有研究登记/)
    assert.deepStrictEqual(old.errors,[])
  }finally{await old.context.close()}
})

test('研究路线：结局、原因和下一步取自登记，技术故障不算失败',async()=>{
  const {context,page,errors}=await open({hash:'routes',patch:withRegistry()})
  try{
    assert.strictEqual(await page.locator('.area-pages [aria-current]').innerText(),'研究路线')
    assert.strictEqual(await page.locator('.rg-archive').count(),0)
    const row=name=>page.locator('section[aria-label="按主题看结论"] tbody tr',{hasText:name})
    assert.match(await row('微调学习率与冻结').innerText(),/训练内走通[\s\S]*VK-LSVD 未验证[\s\S]*测试用路线结论[\s\S]*补强树对照/)
    assert.match(await row('预训练目标').innerText(),/终止[\s\S]*效果被否定[\s\S]*三个任务都没有普遍提高/)
    assert.match(await row('测试用：先胜过').innerText(),/进行中[\s\S]*还没有路线结论[\s\S]*见各分支/)
    const early=page.locator('section[aria-label="早期记录"]')
    assert.strictEqual(await early.locator('tbody tr').count(),5)
    await early.locator('tr',{hasText:'时序预训练与迁移'}).locator('summary').click()
    assert.match(await early.innerText(),/技术故障，不算路线失败/)
    await row('微调学习率与冻结').locator('a').first().click()
    await settle(page)
    const text=await page.locator('#paper').innerText()
    for(const part of [/以前的路线结论/,/Q-0001/,/第 53 批/])assert.match(text,part)
    assert.doesNotMatch(text,/Q-0003/)
    assert.match((await visit(page,'routes/R-0099')).text,/没有这条路线/)
    assert.deepStrictEqual(errors,[])
  }finally{await context.close()}
  const old=await open({hash:'routes',patch:withRegistry(({routes,flying,steps,...r})=>r)})
  try{
    const text=await old.page.locator('#paper').innerText()
    assert.match(text,/这份快照还没有每一步的来历/)
    assert.match(text,/主机还没有登记路线[\s\S]*微调学习率与冻结[\s\S]*进行中/)
    assert.doesNotMatch(await old.page.locator('section[aria-label="按主题看结论"]').innerText(),/走通|终止/)
    assert.match((await visit(old.page,'home')).text,/有 2 批在途。主机还没有公开/)
    assert.deepStrictEqual(old.errors,[])
  }finally{await old.context.close()}
})

test('演进路径：整条路保留，每一步用实际做法命名，与算法地图互相链接',async()=>{
  const live=JSON.parse(fs.readFileSync(path.join(__dirname,'fixtures/registry-path.json'),'utf8'))
  const {context,page,errors}=await open({hash:'routes',patch:withRegistry(()=>structuredClone(live))})
  try{
    const lines=page.locator('.rg-path'),first=lines.first()
    assert.strictEqual(await lines.count(),2)
    assert.deepStrictEqual(await first.locator('h4').allInnerTexts(),['微调 10 轮，只冻首轮','全程冻结骨干','全程冻结骨干，微调 2 轮','下一级 G1'])
    const steps=await first.locator('li').allInnerTexts()
    assert.match(steps[0],/没胜过随机初始化[\s\S]*起点/)
    assert.match(steps[1],/转折点[\s\S]*同批另试“微调 2 轮，只冻首轮”/)
    assert.match(steps[2],/配对各种子都提高[\s\S]*稳定胜过随机初始化[\s\S]*对强树 −0\.015 至 −0\.013/)
    assert.match(await first.innerText(),/训练内领先[\s\S]*还没查清\s*微调学习率 0\.0003：配对方向不一/)
    assert.doesNotMatch(await page.locator('#paper').innerText(),/跨期已|锁定已/)
    await first.locator('summary').click()
    assert.strictEqual(await first.locator('tbody tr').count(),14)
    assert.match(await first.locator('tbody').innerText(),/中止，没有结果/)
    await first.locator('li a[href="#algorithm-map/d7.lowlr.freeze"]').first().click()
    await settle(page)
    assert.match(await page.locator('#am-panel').innerText(),/在实战路线里[\s\S]*在演进路径上/)
    await visit(page,'algorithm-map')
    await page.locator('[data-am-view="walked"]').click()
    assert.ok(await page.locator('.am-leaf.is-walked').count()>=2)
    assert.ok(await page.locator('.am-leaf').count()>await page.locator('.am-leaf.is-walked').count(),'支路上试过的也列出')
    await page.setViewportSize({width:390,height:844})
    await visit(page,'routes')
    assert.strictEqual(await page.evaluate(()=>document.documentElement.scrollWidth-innerWidth),0)
    assert.deepStrictEqual(errors,[])
  }finally{await context.close()}
  // 登记写了名称和理由就用登记的，文字按纯文本显示。
  const told=await open({hash:'routes',patch:withRegistry(()=>{
    const r=structuredClone(live),s=r.steps.find(x=>x.id==='D-0014')
    Object.assign(s,{source:'registered',title:'只练读出层两轮',reason:'缩短后变好 <b>粗</b>',author:'agent',step:'P-0001'})
    return r})})
  try{
    assert.strictEqual(await told.page.locator('.rg-path h3').first().innerText(),'只练读出层两轮')
    assert.match(await told.page.locator('.rg-path .rg-end').first().innerText(),/为什么走这一步：缩短后变好 <b>粗<\/b>/)
    assert.deepStrictEqual(told.errors,[])
  }finally{await told.context.close()}
})

test('在途批次写明在回答哪个问题，按时间看不猜没有回传的日期',async()=>{
  const {context,page,errors}=await open({patch:withFeed({})})
  try{
    const now=page.locator('section[aria-label="正在做和下一步"]')
    assert.match(await now.innerText(),/第 70 批\s*Q-0008[\s\S]*第 71 批\s*微调学习率：0\.0001 改为 0\.0002[\s\S]*VK-LSVD[\s\S]*等清账/)
    assert.match(await now.innerText(),/测试用下一步：补强树对照/)
    assert.doesNotMatch(await now.innerText(),/不再投入/,'已终止的路线不再列下一步')
    await page.locator('.rg-final a').click()
    await settle(page)
    assert.strictEqual(await page.locator('.area-pages [aria-current]').innerText(),'研究路线')
    const text=(await visit(page,'routes/time')).text
    assert.match(text,/2026-12-20[\s\S]*第 53 批[\s\S]*没有回传时间/)
    assert.deepStrictEqual(errors,[])
  }finally{await context.close()}
})

test('数据集分开看：别的数据集够到不算主数据集够到，没写进目录的照样列出',async()=>{
  const change=r=>{
    const q=r.questions.find(x=>x.id==='Q-0008')
    for(const key of ['vk_lsvd','brand_new'])r.questions.push({...structuredClone(q),id:'Q-00'+(key==='vk_lsvd'?20:21),decisions:[],decision:null,status:'open',missing_controls:[],executions:[],
      designs:q.designs.map(d=>({...d,dataset:key})),ladder:q.ladder.map(x=>({...x,dataset:key,goal:'G1',result:'reached',confirmation:'稳定复验'}))})
    return r
  }
  const {context,page,errors}=await open({patch:withRegistry(change)})
  try{
    assert.strictEqual(await page.locator('.rg-now header b').innerText(),'G1','VK 够到 G1 不推进首页目标')
    assert.match(await page.locator('.rg-sets').innerText(),/VK-LSVD[\s\S]*时间边界待核实[\s\S]*够到[\s\S]*brand_new[\s\S]*还没有写进数据集目录/)
    await visit(page,'benchmark')
    assert.match(await page.locator('section[aria-label="训练内全部比较"] h2').innerText(),/Yambda 5B/)
    await page.locator('.rg-sets a',{hasText:'VK-LSVD'}).click()
    await settle(page)
    const block=page.locator('section[aria-label="训练内全部比较"]')
    assert.match(await block.innerText(),/VK-LSVD[\s\S]*时间边界待核实[\s\S]*尚无结果/)
    // 选中的数据集带到“跨期与锁定”。
    await page.locator('.area-pages a',{hasText:'跨期与锁定'}).click()
    await settle(page)
    assert.match(await page.locator('#paper').innerText(),/尚无跨期验证成绩/)
    await page.locator('.area-pages a',{hasText:'对照说明'}).click()
    await settle(page)
    assert.match(await page.locator('#paper').innerText(),/匹配随机初始化[\s\S]*冻结强树[\s\S]*强树从哪来/)
    assert.deepStrictEqual(errors,[])
  }finally{await context.close()}
})

test('手机宽度下登记页面没有横向滚动',async()=>{
  const {context,page}=await open({viewport:{width:390,height:844},patch:withRegistry()})
  try{
    for(const hash of [...NAV,'routes','routes/time','routes/R-0002','benchmark/vk_lsvd','benchmark/controls','research/Q-0008','research-health','archive','benchmark/formal']){
      await visit(page,hash)
      const extra=await page.evaluate(()=>document.documentElement.scrollWidth-document.documentElement.clientWidth)
      assert.ok(extra<=1,hash+' 多出 '+extra+' 像素')
    }
  }finally{await context.close()}
})
