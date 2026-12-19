import React, { useEffect, useMemo, useRef, useState, useCallback } from 'react'
import { NewModel, AddPhysics, PriorForm, UserPriorActions, ManifoldForm, GLabSettings, GLabGraphics, SweepSettings, SweepGraphics, CompileSettings, CompileGraphics } from './Extra.jsx'

export const api = (p, o) => fetch(p, o).then(async r => { const j = await r.json().catch(() => ({})); if (!r.ok) throw new Error(j.detail || r.statusText); return j })
export const post = (p, b) => api(p, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(b || {}) })
export const fmt = (v, d = 2) => (v === null || v === undefined || Number.isNaN(v)) ? '—' : (Math.abs(v) >= 1000 ? Math.round(v).toLocaleString() : Number(v).toFixed(d))

/* ───────────── icons ───────────── */
const P = {
  library: <><rect x="3" y="4" width="7" height="7" rx="1"/><rect x="14" y="4" width="7" height="7" rx="1"/><rect x="3" y="14" width="7" height="7" rx="1"/><rect x="14" y="14" width="7" height="7" rx="1"/></>,
  compare: <><path d="M4 6h16M4 12h16M4 18h16"/><path d="M12 3v18"/></>,
  model: <><path d="M12 2l9 5v10l-9 5-9-5V7z"/><path d="M12 22V12M21 7l-9 5-9-5"/></>,
  globe: <><circle cx="12" cy="12" r="9"/><path d="M3 12h18M12 3c3 3 3 15 0 18M12 3c-3 3-3 15 0 18"/></>,
  param: <><text x="4" y="17" fontSize="15" fontStyle="italic" stroke="none" fill="currentColor">Pᵢ</text></>,
  source: <><rect x="4" y="4" width="16" height="16" rx="2"/><path d="M8 9h8M8 13h8M8 17h5"/></>,
  bolt: <><path d="M13 2L4 14h7l-1 8 9-12h-7z"/></>,
  flame: <><path d="M12 22c-4 0-7-3-7-7 0-5 5-7 5-12 3 2 4 5 4 7 1-1 2-2 2-4 2 2 3 5 3 9 0 4-3 7-7 7z"/></>,
  orbit: <><circle cx="12" cy="12" r="3"/><ellipse cx="12" cy="12" rx="10" ry="4" transform="rotate(-25 12 12)"/></>,
  wave: <><path d="M2 12c2-6 4-6 6 0s4 6 6 0 4-6 6 0"/></>,
  molecule: <><circle cx="6" cy="7" r="2.5"/><circle cx="18" cy="7" r="2.5"/><circle cx="12" cy="17" r="3"/><path d="M8 8l3 7M16 8l-3 7M8.5 7h7"/></>,
  grid: <><path d="M4 4h16v16H4zM4 10h16M4 15h16M10 4v16M15 4v16"/></>,
  sphere: <><circle cx="12" cy="12" r="9"/><ellipse cx="12" cy="12" rx="9" ry="3"/><path d="M12 12l4-6"/></>,
  chain: <><circle cx="5" cy="12" r="2.5"/><circle cx="12" cy="12" r="2.5"/><circle cx="19" cy="12" r="2.5"/><path d="M7.5 12h2M14.5 12h2"/></>,
  fan: <><circle cx="12" cy="12" r="1.5"/><path d="M12 10.5V3M13.3 12.8l6.5 3.7M10.7 12.8l-6.5 3.7"/></>,
  flow: <><path d="M3 8c4-3 6 3 10 0s6-3 8 0M3 13c4-3 6 3 10 0s6-3 8 0M3 18c4-3 6 3 10 0s6-3 8 0"/></>,
  physics: <><circle cx="12" cy="12" r="2"/><ellipse cx="12" cy="12" rx="9" ry="3.5"/><ellipse cx="12" cy="12" rx="9" ry="3.5" transform="rotate(60 12 12)"/><ellipse cx="12" cy="12" rx="9" ry="3.5" transform="rotate(-60 12 12)"/></>,
  prior: <><path d="M4 18c3 0 4-12 8-12s5 12 8 12"/><path d="M3 20h18"/></>,
  coupling: <><circle cx="8" cy="12" r="5"/><circle cx="16" cy="12" r="5"/></>,
  multi: <><circle cx="9" cy="9" r="5"/><circle cx="15" cy="9" r="5"/><circle cx="12" cy="15" r="5"/></>,
  manifold: <><path d="M3 15c3-6 6 2 9-3s6-5 9-1"/><path d="M3 19c3-6 6 2 9-3s6-5 9-1" opacity=".5"/><path d="M3 11c3-6 6 2 9-3s6-5 9-1" opacity=".5"/></>,
  study: <><path d="M5 4h14v16H5z"/><path d="M9 4v16"/><path d="M12 9l4 3-4 3z" fill="currentColor"/></>,
  compute: <><path d="M7 4l13 8-13 8z" fill="currentColor"/></>,
  stop: <><rect x="6" y="6" width="12" height="12" fill="currentColor"/></>,
  results: <><path d="M4 20V4M4 20h16"/><path d="M7 15l4-5 3 3 5-7"/></>,
  plot: <><path d="M4 20V4M4 20h16"/><path d="M7 16c3-8 6-8 12-10"/></>,
  table: <><rect x="3" y="4" width="18" height="16" rx="1"/><path d="M3 9h18M3 14h18M9 4v16"/></>,
  image: <><rect x="3" y="4" width="18" height="16" rx="1"/><circle cx="8.5" cy="9.5" r="1.5"/><path d="M21 16l-5-5-8 8"/></>,
  text: <><path d="M6 3h9l4 4v14H6z"/><path d="M9 11h7M9 15h7"/></>,
  lab: <><path d="M9 3h6M10 3v6l-5 10a1.5 1.5 0 001.4 2h11.2a1.5 1.5 0 001.4-2L14 9V3"/><path d="M7.5 15h9"/></>,
  verify: <><path d="M4 12l5 5L20 6"/></>,
  add: <><path d="M12 5v14M5 12h14"/></>,
  file: <><path d="M6 3h9l4 4v14H6z"/></>,
  pack: <><rect x="3" y="7" width="18" height="12" rx="2"/><path d="M7 7V5h3v2M14 7V5h3v2M8 13h3M15 11v4M13 13h4"/></>,
  sun: <><circle cx="12" cy="12" r="4"/><path d="M12 2v3M12 19v3M2 12h3M19 12h3M5 5l2 2M17 17l2 2M5 19l2-2M17 7l2-2"/></>,
  moon: <><path d="M20 15A8 8 0 019 4a8 8 0 1011 11z"/></>,
}
function Icon({ n, c }) {
  return <svg viewBox="0 0 24 24" fill="none" stroke={c || 'currentColor'} strokeWidth="1.6" strokeLinecap="round" strokeLinejoin="round">{P[n] || P.physics}</svg>
}
const ICOL = { bolt: '#e0a31b', flame: '#d9622b', orbit: '#6b5aa8', wave: '#2a86d1', molecule: '#2e9d6a', grid: '#7a8796', sphere: '#2a86d1', chain: '#6b5aa8', fan: '#2e9d6a', flow: '#2a86d1' }

/* ───────────── thumbnails (library) ───────────── */
function Thumb({ t }) {
  const g = { battery: ['#1f6fb2', '#d9622b'], gravity: ['#1b1440', '#6b5aa8'], molecule: ['#0f5b46', '#5cc996'], qubits: ['#14284b', '#2a86d1'],
    turbine: ['#cfe6f7', '#2e9d6a'], flow: ['#103a5c', '#5aa6e6'], blackhole: ['#0b0b16', '#d9622b'], pack: ['#3b2f6b', '#b48ae6'], radar: ['#0b2a1f', '#1f6b4a'], user: ['#2b3a4a', '#5a7a99'] }[t] || ['#334', '#88a']
  const id = 'g' + t
  return <svg viewBox="0 0 260 120" preserveAspectRatio="xMidYMid slice">
    <defs><linearGradient id={id} x1="0" y1="0" x2="1" y2="1"><stop offset="0" stopColor={g[0]} /><stop offset="1" stopColor={g[1]} /></linearGradient></defs>
    <rect width="260" height="120" fill={`url(#${id})`} />
    {t === 'battery' && <g><rect x="80" y="28" width="100" height="64" rx="8" fill="#fff" opacity=".18" /><rect x="180" y="48" width="8" height="24" rx="2" fill="#fff" opacity=".4" />
      {[0, 1, 2, 3, 4].map(i => <rect key={i} x={88 + i * 18} y="36" width="14" height="48" rx="2" fill={['#2a86d1', '#4aa0d6', '#e0a31b', '#e57a3c', '#d9622b'][i]} opacity=".9" />)}</g>}
    {t === 'gravity' && <g fill="none" stroke="#fff" opacity=".8">{[0, 1, 2, 3, 4, 5, 6].map(i => <path key={i} d={`M0 ${30 + i * 10} Q130 ${30 + i * 10 + 45 - Math.abs(3 - i) * 10} 260 ${30 + i * 10}`} strokeWidth=".8" />)}<circle cx="130" cy="64" r="10" fill="#000" stroke="#d9a5ff" /></g>}
    {t === 'molecule' && <g>{[[90, 50], [130, 35], [170, 55], [150, 85], [105, 82]].map(([x, y], i, a) => <g key={i}><line x1={x} y1={y} x2={130} y2={62} stroke="#fff" opacity=".5" /><circle cx={x} cy={y} r={9} fill={['#e0a31b', '#fff', '#d9622b', '#fff', '#5aa6e6'][i]} opacity=".9" /></g>)}<circle cx="130" cy="62" r="13" fill="#fde68a" /></g>}
    {t === 'qubits' && <g>{[0, 1, 2, 3, 4].map(i => <g key={i}><circle cx={50 + i * 40} cy="60" r="15" fill="none" stroke="#fff" opacity=".7" /><ellipse cx={50 + i * 40} cy="60" rx="15" ry="5" fill="none" stroke="#fff" opacity=".35" /><line x1={50 + i * 40} y1="60" x2={50 + i * 40 + 8 * Math.cos(i)} y2={60 - 12 * Math.sin(i + 1)} stroke="#fde68a" strokeWidth="2" />{i < 4 && <line x1={65 + i * 40} y1="60" x2={75 + i * 40} y2="60" stroke="#fff" strokeWidth="3" opacity=".6" />}</g>)}</g>}
    {t === 'turbine' && <g><line x1="130" y1="60" x2="130" y2="118" stroke="#fff" strokeWidth="4" />{[0, 120, 240].map(a => <path key={a} d="M130 60 L134 18 L128 18 Z" fill="#fff" transform={`rotate(${a + 15} 130 60)`} />)}<circle cx="130" cy="60" r="5" fill="#2e9d6a" /></g>}
    {t === 'flow' && <g fill="none" stroke="#bfe3ff" strokeWidth="1.2" opacity=".85">{[0, 1, 2, 3, 4, 5, 6, 7].map(i => <path key={i} d={`M0 ${20 + i * 11} C70 ${20 + i * 11} 100 ${60 + (i - 4) * 4} 130 ${60 + (i - 4) * 4} S200 ${20 + i * 11} 260 ${20 + i * 11}`} />)}<circle cx="130" cy="60" r="12" fill="#103a5c" stroke="#fff" /></g>}
    {t === 'blackhole' && <g><ellipse cx="130" cy="60" rx="80" ry="16" fill="none" stroke="#f6a04d" strokeWidth="5" opacity=".7" /><circle cx="130" cy="60" r="22" fill="#000" /><ellipse cx="130" cy="60" rx="80" ry="16" fill="none" stroke="#ffd29a" strokeWidth="1" strokeDasharray="60 200" /></g>}
    {t === 'radar' && <g fill="none" stroke="#9ff0c0">{[18, 34, 50].map(r => <circle key={r} cx="130" cy="60" r={r} opacity=".55" />)}<path d="M130 60 L170 30" strokeWidth="2.5" /><path d="M130 60 L170 30 A50 50 0 0 1 180 60 Z" fill="#9ff0c0" opacity=".25" />{[[95, 40], [160, 80], [110, 88], [175, 45]].map(([x, y], i) => <circle key={i} cx={x} cy={y} r="3.5" fill={i === 3 ? '#ff8a65' : '#9ff0c0'} stroke="none" />)}</g>}
    {t === 'user' && <g fill="none" stroke="#fff" opacity=".85"><rect x="85" y="25" width="90" height="70" rx="4" />{[0, 1, 2, 3].map(i => <line key={i} x1="85" x2="175" y1={42 + i * 14} y2={42 + i * 14} opacity=".5" />)}<path d="M95 85 C115 50 135 75 165 35" strokeWidth="2.5" stroke="#fde68a" /></g>}
    {t === 'pack' && <g>{[0, 1, 2, 3].map(r => [0, 1, 2, 3, 4, 5].map(c => <rect key={r + '' + c} x={70 + c * 20} y={22 + r * 20} width="16" height="16" rx="3" fill="#fff" opacity={0.25 + 0.12 * ((r * 3 + c) % 5)} />))}</g>}
  </svg>
}

/* ───────────── line chart ───────────── */
export function LineChart({ title, xs, series, xlabel, ylabel, height = 230 }) {
  const W = 460, H = height, m = { l: 48, r: 12, t: 10, b: 34 }
  const all = series.flatMap(s => s.y).filter(v => v !== null && v !== undefined && isFinite(v))
  if (!all.length) return <div className="muted">no data</div>
  let lo = Math.min(...all), hi = Math.max(...all); const pad = (hi - lo) * 0.08 || 0.5; lo -= pad; hi += pad
  const x0 = Math.min(...xs), x1 = Math.max(...xs)
  const X = v => m.l + (v - x0) / (x1 - x0 || 1) * (W - m.l - m.r), Y = v => H - m.b - (v - lo) / (hi - lo) * (H - m.t - m.b)
  const ticks = 5, yt = [...Array(ticks)].map((_, i) => lo + (hi - lo) * i / (ticks - 1)), xt = [...Array(5)].map((_, i) => x0 + (x1 - x0) * i / 4)
  return <div>
    {title && <div className="gtitle">{title}</div>}
    <svg className="chart" viewBox={`0 0 ${W} ${H}`}>
      {yt.map((v, i) => <g key={i}><line className="grid" x1={m.l} x2={W - m.r} y1={Y(v)} y2={Y(v)} /><text x={m.l - 6} y={Y(v) + 3} textAnchor="end">{v.toFixed(Math.abs(hi - lo) < 2 ? 2 : 1)}</text></g>)}
      {xt.map((v, i) => <text key={i} x={X(v)} y={H - m.b + 14} textAnchor="middle">{v.toFixed(2)}</text>)}
      <line className="ax" x1={m.l} x2={W - m.r} y1={H - m.b} y2={H - m.b} /><line className="ax" x1={m.l} x2={m.l} y1={m.t} y2={H - m.b} />
      <text x={(W + m.l) / 2} y={H - 4} textAnchor="middle">{xlabel}</text>
      <text x={12} y={(H - m.b) / 2} textAnchor="middle" transform={`rotate(-90 12 ${(H - m.b) / 2})`}>{ylabel}</text>
      {series.map((s, i) => <g key={i}>
        <path d={s.y.map((v, k) => `${k ? 'L' : 'M'}${X(xs[k]).toFixed(1)},${Y(v).toFixed(1)}`).join('')} fill="none" stroke={s.color} strokeWidth={s.w || 2} strokeDasharray={s.dash ? '5 4' : undefined} />
        {s.dots && s.y.map((v, k) => <circle key={k} cx={X(xs[k])} cy={Y(v)} r="2.6" fill={s.color} />)}
      </g>)}
    </svg>
  </div>
}
export function Legend({ items }) {
  return <div className="legend">{items.map((it, i) => <span key={i} style={{ color: it.color }}><i className={it.dash ? 'dash' : ''} style={{ background: it.dash ? undefined : it.color }} /><span style={{ color: 'var(--ink2)' }}>{it.label}</span></span>)}</div>
}
export const cssv = n => getComputedStyle(document.documentElement).getPropertyValue(n).trim() || '#1f6fb2'

/* ───────────── tree ───────────── */
function buildTree(m) {
  const kids = []
  kids.push({ id: 'global', label: 'Global Definitions', icon: 'globe', kids: [
    { id: 'params', label: 'Parameters', icon: 'param', type: 'params' },
    { id: 'source', label: 'Trusted data: ' + (m.solver || '').split(/[,(]/)[0], icon: 'source', type: 'source' }] })
  const comp = []
  ;(m.interfaces || []).forEach(f => comp.push({ id: 'if:' + f.key, label: f.label, icon: f.icon, color: ICOL[f.icon], type: 'iface', data: f,
    kids: (f.priors || []).map(p => ({ id: `pr:${f.key}:${p.key}`, label: p.label, icon: 'prior', type: 'prior', data: { ...p, owner: f.label, target: f.key }, off: p.enabled === false })) }))
  if ((m.couplings || []).length || m.user) comp.push({ id: 'multi', label: 'Multiphysics', icon: 'multi', type: 'multi', kids: (m.couplings || []).map(c => ({ id: 'cp:' + c.key, label: c.label, icon: 'coupling', type: 'prior', data: { ...c, owner: 'Multiphysics', target: 'coupling' }, off: c.enabled === false })) })
  if (m.manifold) comp.push({ id: 'manifold', label: 'Manifold (replaces Mesh)', icon: 'manifold', type: 'manifold' })
  if (comp.length || m.user) kids.push({ id: 'comp', label: 'Component 1 (comp1)', icon: 'model', kids: comp })
  ;(m.studies || []).forEach((s, i) => kids.push({ id: 'st:' + s.id, label: `Study ${i + 1}`, icon: 'study', type: 'study', data: s, sub: s.label }))
  const res = []
  if (m.live) res.push({ id: 'lab', label: 'Virtual Lab: read the manifold', icon: 'lab', type: 'lab' })
  if (m.user) res.push({ id: 'glab', label: 'Virtual Lab: read the manifold', icon: 'lab', type: 'glab', off: !m.trained })
  if (m.sweep) res.push({ id: 'sweep', label: 'Parameter Sweep', icon: 'plot', type: 'sweep' })
  if (m.compile) res.push({ id: 'compile', label: 'Compile app (export)', icon: 'file', type: 'compile' })
  ;(m.apps || []).forEach(a => res.push({ id: 'app:' + a.key, label: a.label, icon: 'compute', type: 'app', data: a }))
  if (m.id === 'battery_et') res.push({ id: 'bstudy', label: 'Study comparison (A / B / C)', icon: 'table', type: 'bstudy' })
  if (m.headline) res.push({ id: 'headline', label: 'Derived Values', icon: 'table', type: 'headline' })
  ;(m.results || []).forEach((r, i) => res.push({ id: 'r:' + i, label: r.label, icon: r.type === 'image' || r.type === 'html' ? 'image' : r.type === 'json' ? 'table' : 'text', type: 'result', data: r, off: !r.exists }))
  kids.push({ id: 'results', label: 'Results', icon: 'results', kids: res })
  return { id: 'root', label: m.file || m.id, icon: 'file', type: 'root', kids }
}
function findNode(n, id) { if (n.id === id) return n; for (const k of n.kids || []) { const f = findNode(k, id); if (f) return f } return null }

function Tree({ node, sel, onSel, open, toggle, depth = 0 }) {
  const has = (node.kids || []).length > 0, isOpen = open[node.id] !== false
  return <div>
    <div className={'tnode' + (sel === node.id ? ' sel' : '')} onClick={() => onSel(node.id)} title={node.sub || node.label}>
      <span className="tw" onClick={e => { e.stopPropagation(); has && toggle(node.id) }}>{has ? (isOpen ? '▼' : '▶') : ''}</span>
      <Icon n={node.icon} c={node.color} /><span className={node.off ? 'off' : ''}>{node.label}</span>
    </div>
    {has && isOpen && <div className="tkids">{node.kids.map(k => <Tree key={k.id} node={k} sel={sel} onSel={onSel} open={open} toggle={toggle} depth={depth + 1} />)}</div>}
  </div>
}

/* ───────────── settings + graphics per node ───────────── */
export function Field({ l, v }) { return <div className="field"><label>{l}</label><div className="v">{v}</div></div> }
export function Sec({ title, children, start = true }) {
  const [o, setO] = useState(start)
  return <div className="sec"><div className="sec-h" onClick={() => setO(!o)}>{o ? '▾' : '▸'} {title}</div>{o && children}</div>
}

function BatteryTable({ r }) {
  if (!r) return <div className="note warn">No results yet: run Study 1.</div>
  const rows = [['A', 'MW priors, joint manifold', r.A_mw_priors], ['B', 'Same network, no priors', r.B_no_priors], ['C', 'Shuffled heat block (coupling broken)', r.C_shuffled]]
  return <table className="kv"><thead><tr><th></th><th>Model</th><th>V rmse mV</th><th>T rmse K</th><th>Energy balance W</th><th>Law-breaking random settings</th></tr></thead>
    <tbody>{rows.map(([k, l, x]) => <tr key={k} className={k === 'A' ? 'hl' : ''}><td>{k}</td><td>{l}</td><td className="num">{fmt(x.V_rmse_mV, 1)}</td><td className="num">{fmt(x.T_rmse_K, 2)}</td><td className="num">{fmt(x.bernardi_W_median_on_predictions, 3)}</td><td className="num">{fmt(100 * x.any_violation_random_states, 1)}%</td></tr>)}</tbody></table>
}

function Settings({ m, node, lab, setLab, runStudy, job, stopJob, running, stopId, x }) {
  if (!node) return null
  const t = node.type, d = node.data
  const refresh = x.refresh, say = x.say
  if (t === 'addphys') return <AddPhysics m={m} done={refresh} say={say} />
  if (t === 'sweep') return <SweepSettings m={m} sw={x.sw} setSw={x.setSw} run={x.runSweep} />
  if (t === 'compile') return <CompileSettings m={m} cp={x.cp} setCp={x.setCp} say={say} />
  if (t === 'glab') return <GLabSettings m={m} gl={x.gl} setGl={x.setGl} />
  if (m.user && t === 'iface') return <div><Field l="Physics" v={d.label} /><Field l="Quantities" v={d.features.join(', ')} />
    <Sec title={`Priors (${d.priors.length})`}>{d.priors.length ? d.priors.map(p => <div key={p.key} style={{ margin: '4px 0' }}><span className={'chip ' + (p.kind || 'law')}>{p.kind}</span> <b>{p.label}</b><div className="eq">{p.equation}  <span className="muted" style={{ fontSize: 12 }}>± {fmt(p.tolerance, 4)}</span></div></div>) : <div className="muted">No laws yet: add one below.</div>}</Sec>
    <PriorForm m={m} target={d.key} done={refresh} say={say} />
    <div className="row" style={{ marginTop: 10 }}><button className="btn" onClick={() => post(`/api/user/${m.id}/interface/${d.key}/delete`).then(() => { say(`Deleted physics ${d.label}`); x.setSel('comp'); refresh() })}>Delete this physics</button></div></div>
  if (m.user && t === 'prior') return <div><Field l="Belongs to" v={d.owner} /><Field l="Kind" v={<span className={'chip ' + d.kind}>{d.kind}</span>} />
    <div className="eq">{d.equation}</div><Field l="Tolerance" v={fmt(d.tolerance, 5)} />{d.why && <div className="why">{d.why}</div>}
    <UserPriorActions m={m} d={d} done={refresh} say={say} /><div className="note">Changes take effect at the next build (Study 1).</div></div>
  if (m.user && t === 'multi') return <div><div className="why">A coupling is a law that spans two physics. It becomes one more prior on the same joint manifold: no interface terms, no shared mesh.</div>
    {(m.couplings || []).map(c => <div key={c.key}><b>{c.label}</b><div className="eq">{c.equation}</div></div>)}
    <PriorForm m={m} target="coupling" done={refresh} say={say} /></div>
  if (m.user && t === 'manifold') return <ManifoldForm m={m} done={refresh} say={say} />
  if (m.user && t === 'root') return <div><Field l="Model" v={m.title} /><Field l="Kind" v={<span className="chip user">user model</span>} /><Field l="Data" v={m.summary} />
    <div className="note">Workflow: <b>Add Physics</b> (ribbon) → add laws as equations on each physics → <b>Multiphysics</b> couplings → <b>Study 1</b> builds the manifold → <b>Virtual Lab</b>, <b>Parameter Sweep</b>, <b>Compile</b>.</div>
    <div className="row"><button className="btn" onClick={() => { if (confirm(`Delete model ${m.title}? Its data and trained manifold are removed.`)) post(`/api/user/${m.id}/delete`).then(() => { say(`Deleted ${m.id}`); x.closeModel() }) }}>Delete model</button></div></div>
  if (t === 'root') return <div>
    <Field l="Model" v={m.title} /><Field l="Kind" v={<span className={'chip ' + m.kind}>{m.kind === 'casestudy' ? 'case study' : m.kind === 'cad' ? 'cad + solver' : m.kind === 'production' ? 'in production' : m.kind}</span>} /><Field l="Module" v={m.module} />
    {m.apps && <div className="note">This model's apps run inside this window: open them under <b>Results</b>.</div>}
    <div className="why" style={{ marginTop: 10 }}>{m.summary}</div>
    <div className="note">COMSOL couples PDEs on a shared mesh and solves each case. MW writes each physics and each coupling as Bayesian priors on <b>one joint manifold</b>, learns it once from trusted solver data, then reads answers off it.</div>
  </div>
  if (t === 'params') return <div>
    {m.id === 'battery_et' ? <table className="kv"><thead><tr><th>Name</th><th>Range</th><th>Description</th></tr></thead><tbody>
      <tr><td>C_rate</td><td className="num">0.5 – 2</td><td>Discharge rate, 1/h</td></tr>
      <tr><td>T_amb</td><td className="num">0 – 45 °C</td><td>Ambient = initial temperature</td></tr>
      <tr><td>h</td><td className="num">5 – 50 W/m²K</td><td>Total heat-transfer coefficient (cooling)</td></tr>
      <tr><td>DoD grid</td><td className="num">0 – 0.7, 15 pts</td><td>Depth of discharge where V and T are read</td></tr></tbody></table>
      : <div className="why">Parameters live in the module's own scripts; see the study commands.</div>}
  </div>
  if (t === 'source') return <div><Field l="Solver" v={m.solver} /><div className="note">The vertical solver is kept. It supplies the trusted data that teaches the manifold once (Mode 1). PyBaMM, PySCF, mwqc, Fluent or FEniCS all plug in here.</div></div>
  if (t === 'iface') return <div><Field l="Interface" v={d.label} /><Field l="Trusted data" v={d.source} />
    {d.features && <Field l="Features" v={Array.isArray(d.features) ? `${d.features.length}: ${d.features.slice(0, 4).join(', ')}${d.features.length > 4 ? ', …' : ''}` : d.features} />}
    {d.description && <div className="why">{d.description}</div>}
    <Sec title={`Priors (${d.priors.length})`}>{d.priors.map(p => <div key={p.key} style={{ margin: '6px 0' }}><span className={'chip ' + (p.kind || 'law')}>{p.kind || 'law'}</span> <b>{p.label}</b><div className="eq">{p.equation}</div></div>)}</Sec></div>
  if (t === 'prior') return <div><Field l="Belongs to" v={d.owner} /><Field l="Kind" v={<span className={'chip ' + (d.kind || 'law')}>{d.kind || 'law'}</span>} />
    <Sec title="Equation"><div className="eq">{d.equation}</div></Sec>
    {d.tolerance !== undefined && <Field l="Tolerance" v={`${d.tolerance} ${d.units || ''}`} />}
    {d.why && <Sec title="Why"><div className="why">{d.why}</div></Sec>}
    <div className="note">In the Pyro model this law is one factor: <code>pyro.factor(name, −½ Σ (residual / tolerance)²)</code> on every decoded state.</div></div>
  if (t === 'multi') return <div><div className="why">Couplings are priors that span two interfaces. There are no interface terms, no shared mesh and no time-step reconciliation: coupling becomes density estimation on one manifold.</div>
    {(m.couplings || []).map(c => <div key={c.key}><b>{c.label}</b><div className="eq">{c.equation}</div></div>)}</div>
  if (t === 'manifold') return <div>{Object.entries(m.manifold || {}).map(([k, v]) => <Field key={k} l={k.replace('_', ' ')} v={String(v)} />)}
    <div className="note">Where COMSOL refines elements, MW chooses a latent dimension: the number of independent dials the physics leaves free. Here 3 operating dials + 1 slack.</div></div>
  if (t === 'study') return <div><Field l="Study" v={d.label} /><Field l="Expected time" v={d.eta} /><Field l="Command" v={<code>{d.command}</code>} /><Field l="Folder" v={<code style={{ fontSize: 11 }}>{d.cwd}</code>} />
    {(() => { const rj = running.find(j => j.model === m.id && j.study === d.id)
      const blocked = !!rj || (!d.service && running.some(j => j.model === m.id && !j.service))
      return <div className="row" style={{ marginTop: 10 }}>
        <button className="btn primary" disabled={!d.available || blocked} onClick={() => runStudy(d.id)}>▶ {d.service ? 'Start server' : 'Compute'}</button>
        {rj && <button className="btn" onClick={() => stopId(rj.id)}>■ Stop</button>}
        {rj && d.service && <span className="chip demonstrated">running</span>}
      </div> })()}
{!d.available && <div className="note warn">Folder not found on this machine.</div>}</div>
  if (t === 'lab') return <LabSettings lab={lab} setLab={setLab} />
  if (t === 'app') {
    const st = (m.studies || []).find(x => x.id === d.study)
    const rj = running.find(j => j.model === m.id && j.study === d.study)
    return <div><Field l="App" v={d.label} /><Field l="Served by" v={st?.label} /><Field l="Status" v={rj ? <span className="chip demonstrated">running</span> : <span className="chip planned">stopped</span>} />
      {d.hint && <div className="why">{d.hint}</div>}
      <div className="row" style={{ marginTop: 8 }}>{rj ? <button className="btn" onClick={() => stopId(rj.id)}>■ Stop server</button> : <button className="btn primary" onClick={() => runStudy(d.study)}>▶ Start server</button>}</div>
      <Sec title="Other studies of this model">{(m.studies || []).filter(x => x.id !== d.study).map(x => { const r2 = running.find(j => j.model === m.id && j.study === x.id)
        return <div key={x.id} className="row" style={{ justifyContent: 'space-between', margin: '4px 0' }}><span style={{ fontSize: 12 }}>{x.label}</span>
          {r2 ? <button className="btn" onClick={() => stopId(r2.id)}>■</button> : <button className="btn" disabled={!x.available} onClick={() => runStudy(x.id)}>▶</button>}</div> })}</Sec></div>
  }
  if (t === 'bstudy') return <div><div className="why">Same data, same network, same training. A adds the priors; B removes them; C trains on data where each run's temperature curve is swapped with another run's, so electrochemistry and heat no longer belong together.</div>
    <div className="note">Single seed. Priors tie on voltage and keep the coupling law (energy-balance residual 40% lower, no violations). With plentiful clean data the plain network is slightly better on temperature; with 40 solver runs the priors win (0.69 vs 0.93 K).</div></div>
  if (t === 'headline') return <div className="why">Published numbers for this model (MW book, Edition 2, and the module's own README).</div>
  if (t === 'result') return <div><Field l="Type" v={d.type} /><Field l="File" v={<code style={{ fontSize: 11 }}>{d.path}</code>} /><Field l="Updated" v={d.mtime ? new Date(d.mtime * 1000).toLocaleString() : 'not yet produced'} /></div>
  return <div className="muted">Select a node.</div>
}

function LabSettings({ lab, setLab }) {
  const S = (k, l, lo, hi, st, u) => <div className="slider"><div className="top"><span>{l}</span><b>{lab.d[k]} {u}</b></div>
    <input type="range" min={lo} max={hi} step={st} value={lab.d[k]} onChange={e => setLab(x => ({ ...x, d: { ...x.d, [k]: +e.target.value }, solver: null }))} /></div>
  return <div>
    <div className="why">Turn the dials. Every move reads the trained manifold (no solve). Press <b>Verify with PyBaMM</b> to run the coupled solver for the same dials and overlay it.</div>
    {S('C_rate', 'Discharge rate', 0.5, 2, 0.05, 'C')}{S('T_amb', 'Ambient temperature', 0, 45, 1, '°C')}{S('h', 'Cooling h', 5, 50, 1, 'W/m²K')}
    <div className="row"><button className="btn primary" disabled={lab.verifying} onClick={() => setLab(x => ({ ...x, verifyReq: Date.now() }))}>{lab.verifying ? 'PyBaMM solving…' : 'Verify with PyBaMM'}</button></div>
    {lab.q && <table className="kv" style={{ marginTop: 10 }}><tbody>
      <tr><td>Manifold read (one pass)</td><td className="num">{fmt(lab.q.ms_one_pass, 3)} ms</td></tr>
      <tr><td>With latent refinement</td><td className="num">{fmt(lab.q.ms_total, 1)} ms</td></tr>
      {lab.solver && <tr><td>PyBaMM coupled solve</td><td className="num">{fmt(lab.solver.sec * 1000, 0)} ms</td></tr>}
      <tr><td>MW distance</td><td className="num">{fmt(lab.q.mw_distance, 2)}</td></tr>
      <tr><td>Inside training box</td><td className="num">{lab.q.inside_training_box ? 'yes' : 'NO: extrapolating'}</td></tr>
      {lab.solver && lab.err && <><tr className="hl"><td>Error vs PyBaMM, V</td><td className="num">{fmt(lab.err.V, 1)} mV</td></tr><tr className="hl"><td>Error vs PyBaMM, T</td><td className="num">{fmt(lab.err.T, 2)} K</td></tr></>}
    </tbody></table>}
    {lab.q && <Sec title="Per-law residuals (tolerance units)" start={false}><table className="kv"><tbody>{Object.entries(lab.q.prior_residuals_tol_units).map(([k, v]) => <tr key={k}><td>{k}</td><td className="num" style={{ color: v > 3 ? 'var(--bad)' : undefined }}>{fmt(v, 2)}</td></tr>)}</tbody></table></Sec>}
    {lab.err_msg && <div className="note warn">{lab.err_msg}</div>}
  </div>
}

function AppFrame({ m, a, running, runStudy }) {
  const rj = running.find(j => j.model === m.id && j.study === a.study)
  const missing = (a.needs || []).filter(sid => !running.some(j => j.model === m.id && j.study === sid))
  const [ready, setReady] = useState(false)
  const [nonce, setNonce] = useState(0)
  useEffect(() => {
    setReady(false); if (!rj) return
    let stop = false
    const probe = () => fetch('/api/probe?url=' + encodeURIComponent(a.url)).then(r => r.json()).then(j => { if (stop) return; if (j.up) setReady(true); else setTimeout(probe, 1500) }).catch(() => !stop && setTimeout(probe, 1500))
    probe(); return () => { stop = true }
  }, [rj?.id, a.url])
  if (!rj || missing.length) return <div className="gfx" style={{ alignItems: 'center', justifyContent: 'center', gap: 10 }}>
    <div className="gtitle">{a.label}</div>
    {missing.map(sid => <button key={sid} className="btn primary" onClick={() => runStudy(sid)}>▶ Start {(m.studies.find(s => s.id === sid) || {}).label}</button>)}
    {!rj && <button className="btn primary" onClick={() => runStudy(a.study)}>▶ Start {(m.studies.find(s => s.id === a.study) || {}).label}</button>}
    <div className="muted">The app runs inside this Graphics window once its server is up.</div></div>
  if (!ready) return <div className="gfx" style={{ alignItems: 'center', justifyContent: 'center' }}><div className="bar indet" style={{ width: 260 }}><div /></div><div className="muted">Starting {a.label}: warming up… (log below)</div></div>
  return <div className="appwrap"><div className="appbar"><span className="chip demonstrated">live</span><span>{a.label}</span><span className="muted">{a.url}</span>
    <button className="btn" style={{ marginLeft: 'auto', padding: '1px 8px' }} onClick={() => setNonce(n => n + 1)}>⟳ Reload</button></div>
    <iframe key={nonce} className="appframe" src={a.url} title={a.label} /></div>
}

function Graphics({ m, node, lab, running, runStudy, x }) {
  const t = node?.type, d = node?.data
  if (t === 'app') return <AppFrame m={m} a={d} running={running} runStudy={runStudy} />
  if (t === 'sweep') return <SweepGraphics m={m} sw={x.sw} setSw={x.setSw} />
  if (t === 'compile') return <CompileGraphics m={m} cp={x.cp} />
  if (t === 'glab') return <GLabGraphics m={m} gl={x.gl} />
  if (t === 'addphys') return <div className="gfx"><JointDiagram m={m} /></div>
  const c1 = cssv('--c1'), c2 = cssv('--c2'), c3 = cssv('--c3')
  const bres = (m.results || []).find(r => r.label === 'Study 1 results')?.data
  if (t === 'lab') {
    if (!lab.q) return <div className="muted" style={{ padding: 20 }}>{lab.err_msg || 'Reading the manifold…'}</div>
    const xs = lab.q.dod
    const V = [{ y: lab.q.V, color: c1, w: 2.5 }], T = [{ y: lab.q.T, color: c2, w: 2.5 }]
    if (lab.solver?.ok) { V.push({ y: lab.solver.V, color: c1, dash: true, w: 1.5, dots: true }); T.push({ y: lab.solver.T, color: c2, dash: true, w: 1.5, dots: true }) }
    return <div className="gfx"><div className="gtitle">Constant-current discharge: {lab.d.C_rate} C, {lab.d.T_amb} °C ambient, h = {lab.d.h} W/m²K</div>
      <div className="charts"><LineChart xs={xs} series={V} xlabel="Depth of discharge" ylabel="Voltage (V)" title="Terminal voltage" /><LineChart xs={xs} series={T} xlabel="Depth of discharge" ylabel="Temperature (°C)" title="Cell temperature" /></div>
      <Legend items={[{ label: 'MW manifold (read)', color: c1 }, { label: 'PyBaMM coupled solve', color: c1, dash: true }]} /></div>
  }
  if (t === 'bstudy' || (t === 'root' && m.id === 'battery_et') || (t === 'result' && d?.label === 'Study 1 results')) {
    if (!bres) return <div className="muted" style={{ padding: 20 }}>Run Study 1 to produce results.</div>
    const r = bres, ex = r.examples || []
    return <div className="gfx">
      <div className="stats">
        <div className="stat"><div className="l">Held-out vs PyBaMM (A)</div><div className="n">{fmt(r.A_mw_priors.V_rmse_mV, 1)} mV</div><div className="s">{fmt(r.A_mw_priors.T_rmse_K, 2)} K temperature, {r.n_test} unseen solves</div></div>
        <div className="stat"><div className="l">Speed, one query</div><div className="n">{fmt(r.speed.speedup_single, 0)}×</div><div className="s">{fmt(r.speed.mw_ms_per_query, 3)} ms vs {fmt(r.speed.pybamm_s_per_solve_median, 2)} s PyBaMM</div></div>
        <div className="stat"><div className="l">Coupling broken (C)</div><div className="n">{fmt(r.C_shuffled.T_rmse_K, 1)} K</div><div className="s">temperature error vs {fmt(r.B_no_priors.T_rmse_K, 2)} K joint</div></div>
        <div className="stat"><div className="l">Inverse: hidden cooling h</div><div className="n">{fmt(r.inverse_h.h_mae, 1)}</div><div className="s">W/m²K MAE vs {fmt(r.inverse_h.h_mae_predict_mean, 1)} guessing the average</div></div>
        <div className="stat"><div className="l">Forged logs, coupling prior</div><div className="n">AUC {fmt(r.forged_log.auc_bernardi_prior, 2)}</div><div className="s">single-physics checks {fmt(r.forged_log.auc_echem_priors_only, 2)} / {fmt(r.forged_log.auc_heat_priors_only, 2)}</div></div>
      </div>
      <BatteryTable r={r} />
      {ex.length > 0 && <><div className="charts">
        <LineChart title="Held-out cases: voltage" xs={ex[0].dod} xlabel="Depth of discharge" ylabel="V" series={ex.flatMap((e, i) => [{ y: e.V_mw, color: [c1, c2, c3][i] }, { y: e.V_solver, color: [c1, c2, c3][i], dash: true, w: 1.3 }])} />
        <LineChart title="Held-out cases: temperature" xs={ex[0].dod} xlabel="Depth of discharge" ylabel="°C" series={ex.flatMap((e, i) => [{ y: e.T_mw, color: [c1, c2, c3][i] }, { y: e.T_solver, color: [c1, c2, c3][i], dash: true, w: 1.3 }])} />
      </div><Legend items={ex.map((e, i) => ({ label: `${e.inputs.C_rate}C, ${e.inputs.T_amb}°C, h ${e.inputs.h}`, color: [c1, c2, c3][i] })).concat([{ label: 'dashed = PyBaMM', color: 'var(--ink3)', dash: true }])} /></>}
    </div>
  }
  if (t === 'prior') return <div className="gfx"><div className="gtitle">{d.owner} · {d.label}</div><div className="bigeq">{d.equation}</div>{d.why && <div className="why" style={{ textAlign: 'center' }}>{d.why}</div>}</div>
  if (t === 'iface') return <div className="gfx"><div className="gtitle">{d.label}</div>{d.priors.map(p => <div key={p.key} className="bigeq" style={{ padding: 10, fontSize: 18 }}>{p.equation}</div>)}</div>
  if (t === 'multi') return <div className="gfx"><div className="gtitle">One joint manifold</div><JointDiagram m={m} /></div>
  if (t === 'headline' || (t === 'root' && m.headline)) {
    const img = (m.results || []).find(r => r.type === 'image' && r.exists)
    return <div className="gfx"><div className="stats">{(m.headline || []).map(([l, v], i) => <div className="stat" key={i}><div className="l">{l}</div><div className="n" style={{ fontSize: 15 }}>{v}</div></div>)}</div>
      {img && <img className="gimg" src={'/api/file?path=' + encodeURIComponent(img.path) + '&t=' + (img.mtime || 0)} />}
      {m.kind === 'production' && <div className="note">The live production engine, run in place from its own repository: the same code, models and profile as the deployed site. Start it under <b>Studies</b>, open it under <b>Results</b>, or run the known-truth test on the synthetic packs.</div>}
      {m.kind === 'cad' && <div className="note">Regime 2: an open solver makes the trusted data, the parametric CAD model is the front end, MW* learns the manifold in between. The shape you see is the shape the solver ran on. Open the <b>3-D viewer</b> under <b>Results</b>; Studies rebuild the CAD, drawing, gate and data.</div>}
      {m.kind === 'service' && <div className="note">A commercial service. The production engine is not part of this solver; these are its published results.</div>}</div>
  }
  if (t === 'result') {
    if (!d.exists) return <div className="muted" style={{ padding: 20 }}>Not produced yet: run the study.</div>
    if (d.type === 'image') return <div className="gfx"><img className="gimg" src={'/api/file?path=' + encodeURIComponent(d.path) + '&t=' + d.mtime} /></div>
    if (d.type === 'html') return <div className="appwrap"><div className="appbar"><span className="chip cad">3-D</span><span>{d.label}</span><a className="btn" style={{ marginLeft: 'auto', padding: '1px 8px' }} href={'/api/file?path=' + encodeURIComponent(d.path) + '&t=' + d.mtime} target="_blank" rel="noreferrer">open full page ↗</a></div><iframe className="appframe" style={{ background: '#fff' }} src={'/api/file?path=' + encodeURIComponent(d.path) + '&t=' + d.mtime} title={d.label} /></div>
    if (d.type === 'json') return <div className="gfx"><JsonView v={d.data} /></div>
    return <div className="log">{d.data}</div>
  }
  if (t === 'study' || t === 'manifold' || t === 'params' || t === 'source' || t === 'root') return <div className="gfx"><JointDiagram m={m} /></div>
  return <div className="gfx"><JointDiagram m={m} /></div>
}

function JsonView({ v, depth = 0 }) {
  if (v === null || typeof v !== 'object') return <span className="num">{typeof v === 'number' ? fmt(v, 4) : String(v)}</span>
  const entries = Array.isArray(v) ? v.map((x, i) => [i, x]) : Object.entries(v)
  if (Array.isArray(v) && v.every(x => typeof x === 'number')) return <span className="muted">[{v.slice(0, 6).map(x => fmt(x, 3)).join(', ')}{v.length > 6 ? `, … ${v.length}` : ''}]</span>
  return <table className="kv"><tbody>{entries.slice(0, 60).map(([k, x]) => <tr key={k}><td style={{ width: '32%' }}>{k}</td><td><JsonView v={x} depth={depth + 1} /></td></tr>)}</tbody></table>
}

function JointDiagram({ m }) {
  const ifs = m.interfaces || [], cps = m.couplings || []
  const W = 640, H = 300, n = Math.max(ifs.length, 1)
  const ink = cssv('--ink2'), acc = cssv('--accent'), ok = cssv('--ok')
  return <svg viewBox={`0 0 ${W} ${H}`} style={{ width: '100%', maxHeight: 340 }}>
    <text x={W / 2} y={18} textAnchor="middle" fill={ink} fontSize="12">physics interfaces → priors → ONE joint manifold → read answers (forward, inverse, distance)</text>
    {ifs.map((f, i) => { const x = 10 + i * ((W - 250) / n), w = (W - 250) / n - 8
      const cut = (str, px) => { const n = Math.max(6, Math.floor(w / px)); return str.length > n ? str.slice(0, n - 1) + '…' : str }
      return <g key={f.key}><rect x={x} y={40} width={w} height={72} rx="6" fill="none" stroke={ICOL[f.icon] || acc} strokeWidth="1.6" />
        <text x={x + w / 2} y={60} textAnchor="middle" fill={ICOL[f.icon] || acc} fontSize="12" fontWeight="600">{cut(f.label, 7.2)}</text>
        {(f.priors || []).slice(0, 3).map((p, k) => <text key={k} x={x + w / 2} y={78 + k * 12} textAnchor="middle" fill={ink} fontSize="10">{cut(p.equation, 5.6)}</text>)}
        <path d={`M${x + w / 2} 112 L${W / 2 - 110} 190`} stroke={ink} strokeDasharray="3 3" fill="none" /></g> })}
    {cps.length > 0 && <g><rect x={W - 240} y={40} width={220} height={72} rx="6" fill="none" stroke={ok} strokeWidth="1.6" />
      <text x={W - 130} y={60} textAnchor="middle" fill={ok} fontSize="12.5" fontWeight="600">Multiphysics coupling</text>
      {cps.slice(0, 2).map((c, k) => <text key={k} x={W - 130} y={78 + k * 14} textAnchor="middle" fill={ink} fontSize="10">{c.equation.length > 40 ? c.equation.slice(0, 39) + '…' : c.equation}</text>)}
      <path d={`M${W - 130} 112 L${W / 2 + 60} 190`} stroke={ink} strokeDasharray="3 3" fill="none" /></g>}
    <path d={`M${W / 2 - 180} 230 C ${W / 2 - 90} 170, ${W / 2 - 20} 270, ${W / 2 + 60} 215 S ${W / 2 + 160} 200, ${W / 2 + 190} 225`} fill="none" stroke={acc} strokeWidth="3" />
    <path d={`M${W / 2 - 180} 246 C ${W / 2 - 90} 186, ${W / 2 - 20} 286, ${W / 2 + 60} 231 S ${W / 2 + 160} 216, ${W / 2 + 190} 241`} fill="none" stroke={acc} strokeWidth="1" opacity=".5" />
    <text x={W / 2} y={285} textAnchor="middle" fill={acc} fontSize="13" fontWeight="600">joint manifold p(x₁, x₂, … | z) · no mesh · no coupling operator</text>
  </svg>
}

/* ───────────── library + compare views ───────────── */
function Library({ models, open, newModel }) {
  const order = ['cad', 'production', 'user', 'native', 'casestudy', 'module', 'external', 'service']
  return <div className="lib"><h1>Application Library</h1>
    <div className="sub">Each model writes its physics as Bayesian priors and learns one joint manifold from a trusted vertical solver (PyBaMM, PySCF, mwqc, analytic GR/QM). <span className="chip cad">cad + solver</span> parametric CAD front end + open solver data + MW*, with a 3-D viewer · <span className="chip production">in production</span> the live production engine, run in place · <span className="chip native">native</span> built on the MW joint-manifold core · <span className="chip module">module</span> existing MW work copied in · <span className="chip external">external</span> run in place from its own repo · <span className="chip casestudy">case study</span> a submitted MW system run in place · <span className="chip service">service</span> published numbers only.</div>
    <div className="cards"><div className="card newcard" onClick={newModel}><div className="thumb"><svg viewBox="0 0 260 120"><rect width="260" height="120" fill="var(--panel2)" /><path d="M130 35v50M105 60h50" stroke="var(--accent)" strokeWidth="5" strokeLinecap="round" /></svg></div>
      <div className="cb"><div className="ct">New model from your data</div><div className="cs">Import trusted runs (CSV), add physics, write laws as equations, build the manifold, sweep and compile.</div></div></div>
      {[...models].sort((a, b) => order.indexOf(a.kind) - order.indexOf(b.kind)).map(m => <div className="card" key={m.id} onClick={() => open(m.id)}>
      <div className="thumb"><Thumb t={m.thumb} /></div>
      <div className="cb"><div className="row" style={{ justifyContent: 'space-between' }}><span className="cm">{m.module}</span><span className={'chip ' + m.kind}>{m.kind === 'casestudy' ? 'case study' : m.kind === 'cad' ? 'cad + solver' : m.kind === 'production' ? 'in production' : m.kind === 'user' ? 'your model' : m.kind}</span></div>
        <div className="ct">{m.title}</div><div className="cs">{m.summary}</div>
        {m.headline?.[0] && <div className="hl">{m.headline[0][0]}: {m.headline[0][1]}</div>}</div></div>)}</div></div>
}

function Compare() {
  const [c, setC] = useState(null)
  useEffect(() => { api('/api/compare').then(setC).catch(() => {}) }, [])
  if (!c) return <div className="cmp">Loading…</div>
  return <div className="cmp"><h1>{c.title}</h1>{c.framing && <div className="note" style={{ fontSize: 13 }}>{c.framing}</div>}<div className="why" style={{ marginBottom: 10 }}>{c.note}</div>
    <div className="verdict"><div><h3>Template: {c.verdict.template}</h3>{c.verdict.why}</div><div><h3>Where Ansys fits</h3>{c.verdict.ansys_role}</div></div>
    <table><thead><tr><th>Physics or workflow</th><th>COMSOL fit</th><th>Ansys fit</th><th>MW Multiphysics</th><th>Status</th></tr></thead>
      <tbody>{c.rows.map((r, i) => <tr key={i}><td>{r.area}</td><td>{r.comsol}</td><td>{r.ansys}</td><td className="mw">{r.mw}</td><td><span className={'chip ' + r.status.replace(/[^a-z]/g, '')}>{r.status}</span></td></tr>)}</tbody></table>
    <h3 style={{ color: 'var(--accent)', fontWeight: 400, marginTop: 20 }}>COMSOL concept → MW concept</h3>
    <table><tbody>{c.mapping.map(([a, b], i) => <tr key={i}><td>{a}</td><td>{b}</td></tr>)}</tbody></table></div>
}

/* ───────────── app ───────────── */
export default function App() {
  const [view, setView] = useState('library')     // library | model | compare
  const [models, setModels] = useState([])
  const [mid, setMid] = useState(null)
  const [m, setM] = useState(null)
  const [sel, setSel] = useState('root')
  const [open, setOpen] = useState({})
  const [tab, setTab] = useState('log')
  const [msgs, setMsgs] = useState([])
  const [job, setJob] = useState(null)
  const [log, setLog] = useState([])
  const [lab, setLab] = useState({ d: { C_rate: 1.5, T_amb: 10, h: 10 }, q: null, solver: null })
  const [theme, setTheme] = useState(null)
  const logRef = useRef(null)
  const [runningJobs, setRunningJobs] = useState([])
  const [sw, setSw] = useState({ cfg: { params: [], fixed: {}, refine: true, verify: 0 } })
  const [gl, setGl] = useState({ d: {} })
  const [cp, setCp] = useState({})
  const [wide, setWide] = useState(true)
  useEffect(() => { const f = () => api('/api/jobs').then(js => setRunningJobs(js.filter(j => j.status === 'running'))).catch(() => {}); f(); const iv = setInterval(f, 2000); return () => clearInterval(iv) }, [])
  const stopId = id => post(`/api/jobs/${id}/stop`).then(() => say('Stop requested'))
  const say = useCallback(s => setMsgs(x => [...x.slice(-200), `${new Date().toLocaleTimeString()}  ${s}`]), [])

  const loadModels = useCallback(() => api('/api/models').then(setModels).catch(e => say('Server not reachable: ' + e.message)), [say])
  useEffect(() => { loadModels() }, [loadModels])
  useEffect(() => { if (theme) document.documentElement.setAttribute('data-theme', theme) }, [theme])
  const loadModel = useCallback(id => api('/api/models/' + id).then(x => { setM(x); return x }), [])
  const openModel = id => { setMid(id); setView('model'); setSel('root'); setLog([]); setJob(null); setCp({}); setGl({ d: {} })
    loadModel(id).then(x => {
      say(`Opened ${x.file} (${x.title})`)
      const dials = x.dials || (x.id === 'battery_et' ? ['C_rate', 'T_amb', 'h'] : []), B = x.bounds || { C_rate: [0.5, 2], T_amb: [0, 45], h: [5, 50] }
      setSw({ cfg: { params: dials.length ? [{ name: dials[0], start: B[dials[0]][0], stop: B[dials[0]][1], n: 25 }] : [], fixed: {}, refine: true, verify: 0 } })
    }) }
  const runSweep = () => { setSw(x => ({ ...x, busy: true, err: null })); post(`/api/sweep/${mid}`, sw.cfg).then(r => { setSw(x => ({ ...x, busy: false, result: r, show: null })); say(`Sweep ${r.study_id}: ${r.n_cases} cases in ${fmt(r.seconds, 2)} s`) }).catch(e => setSw(x => ({ ...x, busy: false, err: e.message }))) }
  // generic virtual lab read
  useEffect(() => {
    if (view !== 'model' || !m?.user || !m.trained) return
    const t = setTimeout(() => post(`/api/read/${m.id}`, { dials: gl.d }).then(q => setGl(x => ({ ...x, q, err: null }))).catch(e => setGl(x => ({ ...x, err: e.message }))), 100)
    return () => clearTimeout(t)
  }, [gl.d, view, m?.id, m?.trained])

  // live manifold read
  useEffect(() => {
    if (view !== 'model' || !m?.live) return
    const t = setTimeout(() => post('/api/battery_et/query', lab.d).then(q => setLab(x => ({ ...x, q, err_msg: null }))).catch(e => setLab(x => ({ ...x, err_msg: e.message }))), 120)
    return () => clearTimeout(t)
  }, [lab.d, view, m?.live, m?.results])
  useEffect(() => {
    if (!lab.verifyReq) return
    setLab(x => ({ ...x, verifying: true }))
    post('/api/battery_et/verify', lab.d).then(s => {
      setLab(x => {
        const e = x.q && s.ok ? { V: 1000 * Math.sqrt(x.q.V.reduce((a, v, i) => a + (v - s.V[i]) ** 2, 0) / s.V.length), T: Math.sqrt(x.q.T.reduce((a, v, i) => a + (v - s.T[i]) ** 2, 0) / s.T.length) } : null
        say(`PyBaMM verify ${x.d.C_rate} C, ${x.d.T_amb} °C, h ${x.d.h}: ${fmt(s.sec, 2)} s` + (e ? `; MW error ${fmt(e.V, 1)} mV, ${fmt(e.T, 2)} K` : ''))
        return { ...x, solver: s, err: e, verifying: false }
      })
    }).catch(e => { setLab(x => ({ ...x, verifying: false })); say('verify failed: ' + e.message) })
  }, [lab.verifyReq])

  // job polling
  useEffect(() => {
    if (!job || job.status !== 'running') return
    let n = log.length
    const iv = setInterval(() => api(`/api/jobs/${job.id}?since=${n}`).then(j => {
      if (j.log.length) { n += j.log.length; setLog(x => [...x, ...j.log]) }
      if (j.status !== 'running') { setJob(j); say(`${j.label}: ${j.status}`); loadModel(job.model); loadModels() }
    }).catch(() => {}), 700)
    return () => clearInterval(iv)
  }, [job?.id, job?.status])
  useEffect(() => { if (logRef.current) logRef.current.scrollTop = logRef.current.scrollHeight }, [log, tab])

  const runStudy = sid => post(`/api/models/${mid}/studies/${sid}/run`).then(r => {
    const st = m.studies.find(s => s.id === sid)
    setLog([]); setJob({ id: r.job, model: mid, study: sid, status: 'running', label: st.label, started: Date.now() / 1000 }); setTab('log'); say(`${st.service ? 'Starting server' : 'Computing'}: ${st.label}`)
    setRunningJobs(x => [...x, { id: r.job, model: mid, study: sid, status: 'running', label: st.label, service: !!st.service }])
  }).catch(e => say('Could not start: ' + e.message))
  const stopJob = () => job && post(`/api/jobs/${job.id}/stop`).then(() => say('Stop requested'))

  const tree = useMemo(() => m ? buildTree(m) : null, [m])
  const node = sel === 'addphys' && m?.user ? { id: 'addphys', type: 'addphys', label: 'Add Physics' } : (tree ? findNode(tree, sel) || tree : null)
  const X = { sw, setSw, runSweep, cp, setCp, gl, setGl, say, setSel, refresh: () => loadModel(mid), closeModel: () => { setView('library'); setM(null); loadModels() } }
  const firstStudy = m?.studies?.[0]
  const selStudy = node?.type === 'study' ? node.data : firstStudy
  const running = job?.status === 'running'
  const elapsed = running ? Math.round(Date.now() / 1000 - job.started) : null
  const steps = log.filter(l => /^STEP \d/.test(l)).map(l => l)
  const lastStep = steps[steps.length - 1]
  const stepFrac = lastStep ? (+lastStep.match(/STEP (\d+) \/ (\d+)/)?.[1] || 0) / (+lastStep.match(/STEP (\d+) \/ (\d+)/)?.[2] || 6) : null

  const R = (icon, label, onClick, dis) => <button className="rbtn" onClick={onClick} disabled={dis}><Icon n={icon} c={ICOL[icon]} />{label}</button>
  const go = id => { if (tree && findNode(tree, id)) setSel(id) }
  const firstIf = m?.interfaces?.[0] ? 'if:' + m.interfaces[0].key : null

  return <div className="app">
    <div className="titlebar"><span className="logo">MW Multiphysics</span><span className="file">{view === 'model' && m ? `${m.file} — ${m.title}` : view === 'compare' ? 'MW vs COMSOL vs Ansys' : view === 'new' ? 'Import trusted data' : 'Application Library'}</span>
      <button className="btn" style={{ padding: '2px 6px' }} title="Toggle theme" onClick={() => setTheme(t => (t || (matchMedia('(prefers-color-scheme: dark)').matches ? 'dark' : 'light')) === 'dark' ? 'light' : 'dark')}><span style={{ display: 'inline-block', width: 14, height: 14 }}><Icon n="sun" /></span></button></div>
    <div className="menubar">
      <button className={view === 'library' ? 'on' : ''} onClick={() => setView('library')}>Application Library</button>
      <button className={view === 'model' ? 'on' : ''} disabled={!m} onClick={() => m && setView('model')}>Home</button>
      <button disabled={!m} onClick={() => { setView('model'); go('global') }}>Definitions</button>
      <button disabled={!m} onClick={() => { setView('model'); firstIf && go(firstIf) }}>Physics</button>
      <button disabled={!m} onClick={() => { setView('model'); go('manifold') }}>Manifold</button>
      <button disabled={!m} onClick={() => { setView('model'); firstStudy && go('st:' + firstStudy.id) }}>Study</button>
      <button disabled={!m} onClick={() => { setView('model'); go('results') }}>Results</button>
      <button className={view === 'compare' ? 'on' : ''} onClick={() => setView('compare')}>Compare</button>
    </div>
    <div className="ribbon">
      <div className="rgroup"><div className="btns">{R('library', 'Application Library', () => setView('library'))}{R('compare', 'COMSOL / Ansys', () => setView('compare'))}{R('source', 'Import Data', () => setView('new'))}</div><div className="glabel">Workspace</div></div>
      <div className="rgroup"><div className="btns">{R('model', 'Component 1', () => { setView('model'); go('comp') }, !m)}</div><div className="glabel">Model</div></div>
      <div className="rgroup"><div className="btns">{R('param', 'Parameters', () => { setView('model'); go('params') }, !m)}<div className="rsmall"><button disabled={!m} onClick={() => { setView('model'); go('source') }}><Icon n="source" />Trusted data</button></div></div><div className="glabel">Definitions</div></div>
      <div className="rgroup"><div className="btns"><div className="rsmall">
        {(m?.interfaces || []).slice(0, 3).map(f => <button key={f.key} onClick={() => { setView('model'); go('if:' + f.key) }}><Icon n={f.icon} c={ICOL[f.icon]} />{f.label}</button>)}
        <button disabled={!m?.user} title={m?.user ? 'Add a physics interface' : 'Open a model built from your data to add physics'} onClick={() => { setView('model'); setSel('addphys') }}><Icon n="add" />Add Physics</button></div>
        {R('multi', 'Multiphysics', () => { setView('model'); go('multi') }, !m?.couplings?.length && !m?.user)}</div><div className="glabel">Physics (priors)</div></div>
      <div className="rgroup"><div className="btns">{R('manifold', 'Build Manifold', () => { setView('model'); go('manifold') }, !m?.manifold)}</div><div className="glabel">Manifold</div></div>
      <div className="rgroup"><div className="btns">
        {running ? R('stop', 'Stop', stopJob) : R('compute', 'Compute', () => selStudy && runStudy(selStudy.id), !selStudy || !selStudy.available)}
        {R('plot', 'Parameter Sweep', () => { setView('model'); go('sweep') }, !m?.sweep)}
        <div className="rsmall">{(m?.studies || []).slice(0, 3).map((s, i) => <button key={s.id} onClick={() => { setView('model'); go('st:' + s.id) }}><Icon n="study" />Study {i + 1}</button>)}</div></div><div className="glabel">Study</div></div>
      <div className="rgroup"><div className="btns">{R('lab', 'Virtual Lab', () => { setView('model'); go(m?.user ? 'glab' : 'lab') }, !m?.live && !m?.trained)}{R('verify', 'Verify', () => { setView('model'); go('lab'); setLab(x => ({ ...x, verifyReq: Date.now() })) }, !m?.live)}
        {R('table', 'Derived Values', () => { setView('model'); go(m?.id === 'battery_et' ? 'bstudy' : 'headline') }, !m || m.user)}</div><div className="glabel">Results</div></div>
      <div className="rgroup"><div className="btns">{R('file', 'Compile App', () => { setView('model'); go('compile') }, !m?.compile)}</div><div className="glabel">Deploy</div></div>
    </div>

    {view === 'library' && <Library models={models} open={openModel} newModel={() => setView('new')} />}
    {view === 'new' && <NewModel say={say} onCreated={id => { loadModels(); openModel(id) }} />}
    {view === 'compare' && <Compare />}
    {view === 'model' && m && <div className={'work' + ((node?.type === 'app' || (node?.type === 'result' && node?.data?.type === 'html')) && wide ? ' wide' : '')}>
      <div className="pane left-tall"><div className="pane-h">Model Builder</div><div className="pane-b tree">
        {tree && <Tree node={tree} sel={sel} onSel={setSel} open={open} toggle={id => setOpen(o => ({ ...o, [id]: o[id] === false }))} />}</div></div>
      <div className="pane"><div className="pane-h">Settings <small>{node?.label}</small></div><div className="pane-b">
        <Settings m={m} node={node} lab={lab} setLab={setLab} runStudy={runStudy} job={job} stopJob={stopJob} running={runningJobs} stopId={stopId} x={X} /></div></div>
      <div className="pane"><div className="pane-h">Graphics <small>{node?.type === 'lab' ? 'live manifold read' : ''}{(node?.type === 'app' || (node?.type === 'result' && node?.data?.type === 'html')) && <button className="btn" style={{ padding: '0 8px', marginLeft: 8 }} onClick={() => setWide(w => !w)}>{wide ? '⇤ show Settings' : '⤢ wider'}</button>}</small></div>
        <Graphics m={m} node={node} lab={lab} running={runningJobs} runStudy={runStudy} x={X} /></div>
      <div className="pane span-b">
        <div className="tabs">{['messages', 'progress', 'log'].map(t => <button key={t} className={tab === t ? 'on' : ''} onClick={() => setTab(t)}>{t[0].toUpperCase() + t.slice(1)}</button>)}</div>
        {tab === 'messages' && <div className="log" ref={logRef}>{msgs.join('\n')}</div>}
        {tab === 'progress' && <div className="prog">{job ? <><div><b>{job.label}</b> · {job.status}{elapsed !== null ? ` · ${elapsed} s` : ''}</div>
          <div className={'bar' + (running && stepFrac === null ? ' indet' : '')}><div style={{ width: `${100 * (job.status === 'done' ? 1 : stepFrac || 0)}%` }} /></div>
          {steps.map((s, i) => <div key={i} className="muted">{s}</div>)}</> : <span className="muted">No study running.</span>}
          {runningJobs.length > 0 && <table className="kv" style={{ marginTop: 8 }}><thead><tr><th>Running</th><th>Model</th><th></th></tr></thead><tbody>{runningJobs.map(j => <tr key={j.id}><td>{j.label}</td><td>{j.model}</td><td><button className="btn" onClick={() => stopId(j.id)}>■ Stop</button></td></tr>)}</tbody></table>}</div>}
        {tab === 'log' && <div className="log" ref={logRef}>{log.length ? log.map((l, i) => <div key={i} className={l.startsWith('$') ? 'cmd' : /^STEP \d|^DONE/.test(l) ? 'step' : ''}>{l}</div>) : <span className="muted">Select a study and press Compute. Output streams here.</span>}</div>}
      </div>
    </div>}
  </div>
}
