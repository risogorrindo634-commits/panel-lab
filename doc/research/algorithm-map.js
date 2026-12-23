// 07§5、02§8。「算法地图」页面：全景统计、筛选、科技树与节点详情。
// 颜色与计数全部来自 algorithm-map-core.js 对本页已核验快照的推导，本文件只负责呈现，
// 不算 AUC/AP，不作正式判定。页面策略不允许内联样式，尺寸一律在挂载后经 CSSOM 设置。
const algorithmState = {
 expanded: new Set(), q: '', dim: '', status: '', priority: '', goal: '', view: '',
 selected: '', key: undefined, zoom: 1, fitted: false, scroll: [0, 0], wide: false, jump: false
}
let algorithmResult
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
 ['g0', 'G0 破局候选'], ['current', '在研方向']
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
 algorithmResult = algorithmCore.derive(algorithmCatalog, { batches: amBatches(), study, formal: statusInfo })
}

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
 if (s.view === 'g0' && !(node.goals.includes('G0') && !['stable', 'early', 'negative'].includes(entry.status))) return false
 if (s.view === 'current' && !amCurrent(node.id)) return false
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
  gap && '<em class="am-tag gap">空白</em>', n.goals.includes('G0') && '<em class="am-tag">G0</em>'].filter(Boolean).join('')
 return `<li class="am-node"><button type="button" class="am-box am-leaf st-${entry.status}${algorithmState.selected === n.id ? ' is-selected' : ''}${gap ? ' is-gap' : ''}"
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
   ${stat('negative', totals.counts.negative, '负向结果', 'bad')}
   ${stat('gaps', gaps, '高价值空白', 'gap')}
  </div>
  <div class="am-legend" role="group" aria-label="状态图例与筛选">${legend}</div>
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
   `<button type="button" data-am-view="${k}" aria-pressed="${s.view === k && (k !== '' || !amFiltering() && !s.dim)}">${v}</button>`).join('')}</div>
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
 const text = c.pos + c.neg + c.mix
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
 const next = [...(n.next ?? []).map(safe), ...hypotheses.map(h => amOpen(h.id, h.id + ' · ' + h.name, 'am-link'))]
 const files = [...(n.code ?? []), ...(n.docs ?? [])]
 return amPanelHead(`${amOpen(dim.id, dim.short, 'am-link')} › ${amOpen(route.id, route.name, 'am-link')}`, n.name,
  amStatusBadge(entry.status) + (priority ? `<em class="am-tag p">${priority}</em>` : '') + amGoals(n.goals) + (amGap(n.id) ? '<em class="am-tag gap">高价值空白</em>' : '')) +
  `<p class="am-lead">${safe(n.summary)}</p>` +
  amSection('状态依据', amReason(entry)) +
  amSection('实验记录与消融', amEvidence(n, entry)) +
  amSection('待解决问题', amList(n.notes)) +
  amSection('下一步与关联假设', next.length ? `<ul>${next.map(x => `<li>${x}</li>`).join('')}</ul>` : '') +
  amSection('路线原理', amFacts([['核心思想', route.idea], ['优点', route.pros], ['缺点', route.cons], ['创新空间', route.innovation], ['代表工作', route.works]])) +
  amSection('论文与开源项目', amRefs([...(n.refs ?? []), ...route.refs])) +
  amSection('代码与文档', files.length ? `<ul>${files.map(p => `<li>${amFile(p)}</li>`).join('')}</ul>` : '') +
  amSection('同一路线的相关节点', amNodeChips(amNodes(route.id).filter(x => x.id !== n.id).map(x => x.id))) +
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
  ['负向结果', '负向对照占优且没有正向。只否定表中列出的配方，不否定整个方向。'],
  ['结论不确定', '方向混杂，或只有历史文档、多因素、不完整对照。'],
  ['研究中', '有预登记或研究站记录，尚无可读回传。'],
  ['已实现待实验', '仓库里有代码，没有实验记录。'],
  ['未探索', '没有代码与记录。']
 ]
 const loose = algorithmResult.unclassified
 return `<section class="am-next" aria-label="下一步机会">
  <h2>分阶段演进路线图</h2><p class="note">调研报告的研究规划，不代表已获授权或已排期。</p><ol class="am-roadmap">${algorithmCatalog.roadmap.map(([phase, title, focus, outcome, ids]) =>
   `<li><header><em class="am-tag p">${phase}</em><b>${safe(title)}</b></header><p>${safe(focus)}</p><div class="am-chips">${ids.map(id =>
    `<button type="button" class="am-chip st-${amEntry(id).status}" data-am-open="${id}" data-am-tip="${id}"><i aria-hidden="true">${amGlyph[amEntry(id).status]}</i>${safe(id + ' ' + algorithmIndex[id].item.short)}</button>`).join('')}</div><small>阶段产出：${safe(outcome)}</small></li>`).join('')}</ol>
  <h2>原创假设与优先级</h2><div class="am-hypos">${cards}</div>
  <div class="am-two"><div><h2>高价值研究空白</h2><p class="note">尚无实验，且是 P0/P1 假设部件或调研标注高价值。按优先级与是否面向 G0 排序。</p><ol class="am-rank">${rank}</ol></div>
  <div><h2>G0 破局：NEXT 负迁移分层归因</h2><p class="note">预训练稳定优于随机初始化是当前首要关口。各层分别验证，不能互相顶替。</p><ol class="am-layers">${layers}</ol></div></div>
  <h2>突破强树的目标阶梯</h2>${table(['目标', '需要突破什么', '现有输入能否做到'], algorithmCatalog.ladder.map(r => r.map(safe)), 'am-ladder')}
  <p class="note">阶梯与可行性是调研判断，尚未由实验证实。</p>
  ${details('目标层级与判据', table(['层级', '含义', '判据'], algorithmCatalog.goals.map(g => g.map(safe))))}
  ${details('状态规则与数据口径', `${table(['状态', '规则'], rules.map(([k, v]) => [k, safe(v)]))}
   <p class="note">只用本页已核验批次里公开的逐种子读数看配对方向，差值为两臂公开读数直接相减，不另算指标、不作正式判定。停发、未核验和排除计分的批次不进证据。读数完全相同的复用训练只计一次。首四轮与后续轮次的末窗为 Yambda 第 ${algorithmCatalog.anchor} 周。已探索指有实验或在研记录。</p>
   ${loose.length ? `<p class="note">尚未挂到节点的实验臂（提醒维护者补登记）：${loose.map(x => code(x.arm)).join('、')}</p>` : ''}
   <p class="note">${amFile(algorithmCatalog.report, '调研报告')} · ${amFile('doc/research/algorithm-map.json', '节点目录')} · ${amFile('doc/research/algorithm-map.md', '维护方法')}</p>`)}
 </section>`
}

function algorithmPage(key) {
 amDerive()
 const s = algorithmState
 if (key !== s.key) {
  s.key = key
  s.selected = key && Object.hasOwn(algorithmIndex, key) ? key : ''
  s.jump = !!s.selected
  if (s.selected) amReveal(s.selected)
 }
 return `<div class="am-page"><div class="am-title-row"><h1>算法地图</h1>
  <p>用户行为时序 Transformer 的研究全景。节点按${amFile(algorithmCatalog.report, '调研报告')}（${safe(algorithmCatalog.surveyed)} 调研）整理，颜色只由本页已核验的实验记录点亮。</p></div>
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
   s.expanded.add(amDimOf(d.amJump))
   s.expanded.add(d.amJump)
   amRedraw()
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
   if (btn.classList.contains('am-stat')) $('am-workspace').scrollIntoView({ block: 'start' })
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
