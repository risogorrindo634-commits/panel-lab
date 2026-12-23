// 07§5、02§8。算法地图的状态推导，页面与测试共用这一份。
// 只读已核验批次里公开的逐种子读数，看配对方向；不计算 AUC/AP，不作正式判定或晋级。
const algorithmCore = (() => {
 'use strict'
 const seeds = [17, 29, 43]
 const statusOrder = ['stable', 'early', 'negative', 'mixed', 'active', 'coded', 'untried']
 const statusLabels = {
  stable: '稳定有效', early: '初步有效', active: '研究中', negative: '负向结果',
  mixed: '结论不确定', coded: '已实现待实验', untried: '未探索'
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
  for (const node of catalog.nodes) byId[node.id] = evaluate(node, batches, data.study, data.formal)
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
if (typeof module !== 'undefined') module.exports = algorithmCore
