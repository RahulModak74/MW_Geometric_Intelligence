import React, { useEffect, useMemo, useState } from 'react'
import { api, post, fmt, Field, Sec, LineChart, Legend, cssv } from './App.jsx'

/* ───────────── Import trusted data: new model wizard ───────────── */
function parseCSV(text, maxRows = 6) {
  const lines = text.split(/\r?\n/).filter(l => l.trim())
  const split = l => l.split(',').map(s => s.trim().replace(/^"|"$/g, ''))
  return { header: split(lines[0] || ''), rows: lines.slice(1, 1 + maxRows).map(split), n: Math.max(lines.length - 1, 0) }
}

export function NewModel({ onCreated, say }) {
  const [title, setTitle] = useState('')
  const [csv, setCsv] = useState('')
  const [fname, setFname] = useState('')
  const [roles, setRoles] = useState({})
  const [err, setErr] = useState('')
  const [busy, setBusy] = useState(false)
  const [samples, setSamples] = useState([])
  useEffect(() => { api('/api/samples').then(setSamples).catch(() => {}) }, [])
  const p = useMemo(() => csv ? parseCSV(csv) : null, [csv])
  const load = (text, name) => {
    setCsv(text); setFname(name); setErr('')
    const h = parseCSV(text).header
    setRoles(Object.fromEntries(h.map((c, i) => [c, i < Math.min(2, h.length - 1) ? 'dial' : 'output'])))
    if (!title) setTitle(name.replace(/\.csv$/i, '').replace(/[_-]+/g, ' '))
  }
  const file = e => { const f = e.target.files[0]; if (!f) return; const r = new FileReader(); r.onload = () => load(String(r.result), f.name); r.readAsText(f) }
  const create = () => {
    const dials = Object.keys(roles).filter(c => roles[c] === 'dial'), outputs = Object.keys(roles).filter(c => roles[c] === 'output')
    setBusy(true); setErr('')
    post('/api/user/create', { title: title || 'New model', csv, dials, outputs }).then(s => { say(`Imported ${s.n_rows} rows into ${s.id}`); onCreated(s.id) })
      .catch(e => setErr(e.message)).finally(() => setBusy(false))
  }
  return <div className="lib"><h1>New model: import trusted data</h1>
    <div className="sub">Bring the runs you already trust: solver outputs (COMSOL, Fluent, PyBaMM, FEniCS exports), test-rig data or field logs, as a CSV with one row per case. Mark which columns are the <b>dials</b> you set and which are the <b>outputs</b> the physics produces. Then add physics interfaces and write their laws as equations.</div>
    <div className="wiz">
      <div className="field"><label>Model name</label><input className="inp" value={title} onChange={e => setTitle(e.target.value)} placeholder="e.g. Heat exchanger" /></div>
      <div className="field"><label>Data file (.csv)</label><div className="row"><input type="file" accept=".csv,text/csv" onChange={file} />
        {samples.map(s => <button key={s} className="btn" onClick={() => fetch('/api/samples/' + s).then(r => r.text()).then(t => load(t, s))}>Use sample: {s}</button>)}</div></div>
      {p && <>
        <div className="muted" style={{ margin: '8px 0' }}>{fname}: {p.n} rows, {p.header.length} columns. Set each column's role:</div>
        <div style={{ overflowX: 'auto' }}><table className="kv"><thead><tr>{p.header.map(c => <th key={c}>{c}<div><select className="inp" value={roles[c] || 'ignore'} onChange={e => setRoles(r => ({ ...r, [c]: e.target.value }))}>
          <option value="dial">dial (input)</option><option value="output">output</option><option value="ignore">ignore</option></select></div></th>)}</tr></thead>
          <tbody>{p.rows.map((r, i) => <tr key={i}>{r.map((v, j) => <td key={j} className="num">{v}</td>)}</tr>)}</tbody></table></div>
        <div className="row" style={{ marginTop: 10 }}><button className="btn primary" disabled={busy} onClick={create}>{busy ? 'Importing…' : 'Create model'}</button>
          <span className="muted">Column names become the variables you use in equations.</span></div></>}
      {err && <div className="note warn">{err}</div>}
    </div></div>
}

/* ───────────── Add Physics / priors / manifold (user models) ───────────── */
export function AddPhysics({ m, done, say }) {
  const feats = [...m.dials, ...m.outputs]
  const [label, setLabel] = useState('')
  const [sel, setSel] = useState([])
  const [err, setErr] = useState('')
  const add = () => post(`/api/user/${m.id}/interface`, { label, features: sel }).then(() => { say(`Added physics: ${label}`); setLabel(''); setSel([]); done() }).catch(e => setErr(e.message))
  return <div>
    <div className="why">A physics interface groups the quantities one physics governs. Its laws are added next, as equations, and become Bayesian priors on the joint manifold.</div>
    <div className="field"><label>Name</label><input className="inp" value={label} onChange={e => setLabel(e.target.value)} placeholder="e.g. Heat transfer" /></div>
    <div className="muted" style={{ margin: '6px 0' }}>Quantities it governs:</div>
    {feats.map(f => <label key={f} className="chk"><input type="checkbox" checked={sel.includes(f)} onChange={e => setSel(s => e.target.checked ? [...s, f] : s.filter(x => x !== f))} /> {f} <span className="muted">{m.dials.includes(f) ? 'dial' : 'output'}</span></label>)}
    <div className="row" style={{ marginTop: 8 }}><button className="btn primary" disabled={!label || !sel.length} onClick={add}>Add physics</button></div>
    {err && <div className="note warn">{err}</div>}
  </div>
}

export function PriorForm({ m, target, done, say }) {
  const feats = [...m.dials, ...m.outputs]
  const [f, setF] = useState({ label: '', equation: '', tolerance: '', why: '' })
  const [chk, setChk] = useState(null)
  const [err, setErr] = useState('')
  const check = () => post(`/api/user/${m.id}/check`, { equation: f.equation }).then(c => { setChk(c); setErr('') }).catch(e => { setChk(null); setErr(e.message) })
  const add = () => post(`/api/user/${m.id}/prior`, { target, ...f, tolerance: f.tolerance === '' ? null : +f.tolerance })
    .then(() => { say(`Added ${target === 'coupling' ? 'coupling' : 'prior'}: ${f.equation}`); setF({ label: '', equation: '', tolerance: '', why: '' }); setChk(null); done() }).catch(e => setErr(e.message))
  return <Sec title={target === 'coupling' ? 'Add coupling (a law spanning two physics)' : 'Add prior (a law, as an equation)'}>
    <div className="field"><label>Name</label><input className="inp" value={f.label} onChange={e => setF({ ...f, label: e.target.value })} placeholder="e.g. Energy balance" /></div>
    <div className="field"><label>Equation</label><input className="inp mono" value={f.equation} onChange={e => { setF({ ...f, equation: e.target.value }); setChk(null) }} placeholder="lhs = rhs   ·   lhs <= rhs   ·   lhs >= rhs" /></div>
    <div className="muted" style={{ fontSize: 11 }}>Variables: {feats.join(', ')} · functions: exp log sqrt abs sin cos tanh · constants: pi e</div>
    <div className="field"><label>Tolerance</label><input className="inp" value={f.tolerance} onChange={e => setF({ ...f, tolerance: e.target.value })} placeholder={chk ? `suggested ${fmt(chk.suggested_tolerance, 4)}` : 'blank = suggested from data'} /></div>
    <div className="field"><label>Why (optional)</label><input className="inp" value={f.why} onChange={e => setF({ ...f, why: e.target.value })} /></div>
    <div className="row"><button className="btn" disabled={!f.equation} onClick={check}>Check on data</button><button className="btn primary" disabled={!f.equation} onClick={add}>Add</button></div>
    {chk && <table className="kv"><tbody>
      <tr><td>Kind</td><td>{chk.kind === 'law' ? 'equality (law)' : 'inequality (bound)'}</td></tr>
      <tr><td>Uses</td><td>{chk.uses.join(', ')}</td></tr>
      <tr><td>On your data: median |residual|</td><td className="num">{fmt(chk.median_abs_residual, 4)}</td></tr>
      <tr><td>95th percentile |residual|</td><td className="num">{fmt(chk.p95_abs_residual, 4)}</td></tr>
      <tr><td>Suggested tolerance</td><td className="num">{fmt(chk.suggested_tolerance, 4)}</td></tr>
      <tr className={chk.share_violating_on_data > 0.05 ? 'hl' : ''}><td>Rows breaking it (3 tolerances)</td><td className="num">{fmt(100 * chk.share_violating_on_data, 1)}%</td></tr>
    </tbody></table>}
    {chk && chk.share_violating_on_data > 0.05 && <div className="note warn">Your data breaks this law in {fmt(100 * chk.share_violating_on_data, 0)}% of rows. Check the equation, or the data, before using it as a prior.</div>}
    {err && <div className="note warn">{err}</div>}
  </Sec>
}

export function UserPriorActions({ m, d, done, say }) {
  const edit = body => post(`/api/user/${m.id}/prior/edit`, { target: d.target, key: d.key, ...body }).then(() => done())
  return <div className="row" style={{ marginTop: 8 }}>
    <label className="chk"><input type="checkbox" checked={d.enabled !== false} onChange={e => edit({ enabled: e.target.checked })} /> enabled</label>
    <button className="btn" onClick={() => edit({ delete: true }).then(() => say(`Deleted prior ${d.label}`))}>Delete</button>
  </div>
}

export function ManifoldForm({ m, done, say }) {
  const [f, setF] = useState(m.manifold)
  useEffect(() => setF(m.manifold), [m.id])
  return <div>
    <div className="why">Where COMSOL sizes a mesh, MW chooses a latent dimension: the number of independent dials the physics leaves free (number of dials, plus a little slack). MW never meshes.</div>
    {[['latent_dim', 'Latent dimension'], ['hidden', 'Hidden width'], ['epochs', 'Epochs']].map(([k, l]) => <div className="field" key={k}><label>{l}</label><input className="inp" type="number" value={f[k]} onChange={e => setF({ ...f, [k]: +e.target.value })} /></div>)}
    <div className="row"><button className="btn primary" onClick={() => post(`/api/user/${m.id}/manifold`, f).then(() => { say('Manifold settings saved'); done() })}>Save</button><span className="muted">Then run Study 1 to build.</span></div>
  </div>
}

/* ───────────── generic Virtual Lab (user models) ───────────── */
export function GLabSettings({ m, gl, setGl }) {
  const b = m.bounds || {}
  return <div>
    <div className="why">Move the dials; every move reads the trained manifold (no solve). Outputs, MW distance and each law's residual update live.</div>
    {m.dials.map(d => { const [lo, hi] = b[d] || [0, 1]; const v = gl.d[d] ?? (lo + hi) / 2
      return <div className="slider" key={d}><div className="top"><span>{d}</span><b>{fmt(v, 3)}</b></div>
        <input type="range" min={lo} max={hi} step={(hi - lo) / 200} value={v} onChange={e => setGl(x => ({ ...x, d: { ...x.d, [d]: +e.target.value } }))} /></div> })}
    {gl.err && <div className="note warn">{gl.err}</div>}
  </div>
}
export function GLabGraphics({ m, gl }) {
  const q = gl.q
  if (!q) return <div className="muted" style={{ padding: 20 }}>{gl.err || 'Reading the manifold…'}</div>
  const R = m.ranges || {}
  return <div className="gfx">
    <div className="stats">{Object.entries(q.outputs).map(([k, v]) => { const [lo, hi] = R[k] || [0, 1]
      return <div className="stat" key={k}><div className="l">{k}</div><div className="n">{fmt(v, 4)}</div>
        <div className="bar" style={{ marginTop: 6 }}><div style={{ width: `${Math.max(0, Math.min(100, 100 * (v - lo) / ((hi - lo) || 1)))}%` }} /></div>
        <div className="s">data range {fmt(lo, 3)} – {fmt(hi, 3)}</div></div> })}</div>
    <table className="kv"><tbody>
      <tr><td>Read time</td><td className="num">{fmt(q.ms, 2)} ms</td></tr>
      <tr><td>MW distance (threshold {fmt(q.threshold, 2)})</td><td className="num">{fmt(q.mw_distance, 3)}</td></tr>
      <tr className={q.alert_level !== 'OK' ? 'hl' : ''}><td>Status</td><td className="num">{q.alert_level}{q.failed_prior ? ` · ${q.failed_prior}` : ''}</td></tr>
      {Object.entries(q.residuals).map(([k, v]) => <tr key={k}><td>law residual: {k}</td><td className="num" style={{ color: v > 3 ? 'var(--bad)' : undefined }}>{fmt(v, 2)} tol</td></tr>)}
    </tbody></table></div>
}

/* ───────────── Parameter Sweep ───────────── */
export function SweepSettings({ m, sw, setSw, run }) {
  const dials = m.dials || (m.id === 'battery_et' ? ['C_rate', 'T_amb', 'h'] : [])
  const B = m.bounds || (m.id === 'battery_et' ? { C_rate: [0.5, 2], T_amb: [0, 45], h: [5, 50] } : {})
  const c = sw.cfg
  const setP = (i, k, v) => setSw(x => { const ps = [...x.cfg.params]; ps[i] = { ...ps[i], [k]: v }; if (k === 'name') { const [lo, hi] = B[v]; ps[i].start = lo; ps[i].stop = hi } return { ...x, cfg: { ...x.cfg, params: ps } } })
  const used = c.params.map(p => p.name)
  return <div>
    <div className="why">Sweep one or two dials, as in COMSOL's Parametric Sweep. Each case is a read of the manifold, not a solve.</div>
    {c.params.map((p, i) => <div key={i} className="sec" style={{ paddingTop: 4 }}>
      <div className="row" style={{ justifyContent: 'space-between' }}><b style={{ fontSize: 12 }}>Parameter {i + 1}</b>{i === 1 && <button className="btn" onClick={() => setSw(x => ({ ...x, cfg: { ...x.cfg, params: x.cfg.params.slice(0, 1) } }))}>remove</button>}</div>
      <div className="field"><label>Name</label><select className="inp" value={p.name} onChange={e => setP(i, 'name', e.target.value)}>{dials.filter(d => d === p.name || !used.includes(d)).map(d => <option key={d}>{d}</option>)}</select></div>
      <div className="field"><label>Start / stop</label><div className="row"><input className="inp sm" type="number" value={p.start} onChange={e => setP(i, 'start', +e.target.value)} /><input className="inp sm" type="number" value={p.stop} onChange={e => setP(i, 'stop', +e.target.value)} /></div></div>
      <div className="field"><label>Number of values</label><input className="inp sm" type="number" value={p.n} onChange={e => setP(i, 'n', +e.target.value)} /></div>
    </div>)}
    {c.params.length < 2 && dials.length > 1 && <button className="btn" onClick={() => setSw(x => { const d = dials.find(z => !used.includes(z)); return { ...x, cfg: { ...x.cfg, params: [...x.cfg.params, { name: d, start: B[d][0], stop: B[d][1], n: 10 }] } } })}>+ second parameter</button>}
    {dials.filter(d => !used.includes(d)).length > 0 && <Sec title="Fixed values">{dials.filter(d => !used.includes(d)).map(d => <div className="field" key={d}><label>{d}</label>
      <input className="inp sm" type="number" value={c.fixed[d] ?? +((B[d][0] + B[d][1]) / 2).toFixed(4)} onChange={e => setSw(x => ({ ...x, cfg: { ...x.cfg, fixed: { ...x.cfg.fixed, [d]: +e.target.value } } }))} /></div>)}</Sec>}
    <label className="chk"><input type="checkbox" checked={c.refine} onChange={e => setSw(x => ({ ...x, cfg: { ...x.cfg, refine: e.target.checked } }))} /> refine each read in latent space (more accurate)</label>
    {m.id === 'battery_et' && <div className="field"><label>Verify with PyBaMM</label><input className="inp sm" type="number" min="0" max="10" value={c.verify} onChange={e => setSw(x => ({ ...x, cfg: { ...x.cfg, verify: +e.target.value } }))} /></div>}
    <div className="row" style={{ marginTop: 8 }}><button className="btn primary" disabled={sw.busy} onClick={run}>{sw.busy ? 'Sweeping…' : '▶ Compute sweep'}</button>
      <span className="muted">{c.params.reduce((a, p) => a * p.n, 1)} cases</span></div>
    {sw.err && <div className="note warn">{sw.err}</div>}
  </div>
}

function Heatmap({ xs, ys, Z, xl, yl, title }) {
  const W = 470, H = 300, m = { l: 52, r: 70, t: 10, b: 36 }
  const flat = Z.flat(), lo = Math.min(...flat), hi = Math.max(...flat)
  const a = cssv('--c1'), b = cssv('--c2')
  const hex = h => [1, 3, 5].map(i => parseInt(h.slice(i, i + 2), 16))
  const [ca, cb] = [hex(a.length === 7 ? a : '#1f6fb2'), hex(b.length === 7 ? b : '#d9622b')]
  const col = v => { const t = (v - lo) / ((hi - lo) || 1); return `rgb(${ca.map((c, i) => Math.round(c + (cb[i] - c) * t)).join(',')})` }
  const cw = (W - m.l - m.r) / xs.length, ch = (H - m.t - m.b) / ys.length
  return <div><div className="gtitle">{title}</div><svg className="chart" viewBox={`0 0 ${W} ${H}`}>
    {xs.map((x, i) => ys.map((y, j) => <rect key={i + '-' + j} x={m.l + i * cw} y={H - m.b - (j + 1) * ch} width={cw + 0.5} height={ch + 0.5} fill={col(Z[i][j])}><title>{`${xl}=${fmt(x, 3)}, ${yl}=${fmt(y, 3)}: ${fmt(Z[i][j], 4)}`}</title></rect>))}
    {[0, Math.floor(xs.length / 2), xs.length - 1].map(i => <text key={i} x={m.l + (i + 0.5) * cw} y={H - m.b + 14} textAnchor="middle">{fmt(xs[i], 2)}</text>)}
    {[0, Math.floor(ys.length / 2), ys.length - 1].map(j => <text key={j} x={m.l - 6} y={H - m.b - (j + 0.5) * ch + 3} textAnchor="end">{fmt(ys[j], 2)}</text>)}
    <text x={(W - m.r + m.l) / 2} y={H - 4} textAnchor="middle">{xl}</text>
    <text x={12} y={(H - m.b) / 2} textAnchor="middle" transform={`rotate(-90 12 ${(H - m.b) / 2})`}>{yl}</text>
    {[...Array(20)].map((_, k) => <rect key={k} x={W - m.r + 18} y={m.t + k * (H - m.t - m.b) / 20} width="14" height={(H - m.t - m.b) / 20 + 0.5} fill={col(hi - (hi - lo) * k / 19)} />)}
    <text x={W - m.r + 36} y={m.t + 8}>{fmt(hi, 3)}</text><text x={W - m.r + 36} y={H - m.b}>{fmt(lo, 3)}</text>
  </svg></div>
}

export function SweepGraphics({ m, sw, setSw }) {
  const r = sw.result
  if (!r) return <div className="muted" style={{ padding: 20 }}>Set the sweep in Settings and press Compute sweep.</div>
  const names = r.scalar_names, sel = sw.show || names.slice(0, 2)
  const p = r.params.map(x => x.name)
  const cols = [cssv('--c1'), cssv('--c2'), cssv('--c3'), cssv('--c4')]
  return <div className="gfx">
    <div className="stats">
      <div className="stat"><div className="l">Cases</div><div className="n">{r.n_cases}</div><div className="s">{r.study_id}</div></div>
      <div className="stat"><div className="l">Wall time</div><div className="n">{fmt(r.seconds, 2)} s</div><div className="s">{fmt(r.ms_per_case, 3)} ms per case{r.refine ? ', refined' : ''}</div></div>
      <div className="stat"><div className="l">Status</div><div className="n" style={{ fontSize: 14 }}>{Object.entries(r.alert_counts).map(([k, v]) => `${k} ${v}`).join(' · ')}</div><div className="s">OK · WATCH (off-manifold) · LAW · EXTRAPOLATING</div></div>
    </div>
    <div className="row" style={{ margin: '2px 0 8px' }}><span className="muted">Show:</span>{names.map(n => <label key={n} className="chk"><input type={p.length === 2 ? 'radio' : 'checkbox'} checked={sel.includes(n)} onChange={e => setSw(x => ({ ...x, show: p.length === 2 ? [n] : (e.target.checked ? [...sel, n] : sel.filter(s => s !== n)) }))} /> {n}</label>)}
      <a className="btn" style={{ marginLeft: 'auto' }} href={`/api/models/${m.id}/export.csv`}>⤓ export.csv</a>
      {r.curves_csv && <a className="btn" href={`/api/models/${m.id}/curves.csv`}>⤓ curves.csv</a>}</div>
    {p.length === 1 ? <div className="charts">{sel.map((n, i) => <LineChart key={n} title={n} xs={r.grids[p[0]]} xlabel={p[0]} ylabel={n} series={[{ y: r.values[n], color: cols[i % 4], dots: r.grids[p[0]].length <= 40 }]} />)}</div>
      : <div className="charts">{sel.slice(0, 1).map(n => <Heatmap key={n} title={`${n} over ${p[0]} × ${p[1]}`} xs={r.grids[p[0]]} ys={r.grids[p[1]]} Z={r.values[n]} xl={p[0]} yl={p[1]} />)}
        <LineChart title={`${sel[0]} vs ${p[0]}, one line per ${p[1]} (first, middle, last)`} xs={r.grids[p[0]]} xlabel={p[0]} ylabel={sel[0]}
          series={[0, Math.floor(r.grids[p[1]].length / 2), r.grids[p[1]].length - 1].map((j, k) => ({ y: r.values[sel[0]].map(row => row[j]), color: cols[k] }))} /></div>}
    {p.length === 2 && <Legend items={[0, Math.floor(r.grids[p[1]].length / 2), r.grids[p[1]].length - 1].map((j, k) => ({ label: `${p[1]} = ${fmt(r.grids[p[1]][j], 3)}`, color: cols[k] }))} />}
    {r.verified?.length > 0 && <Sec title={`Checked against PyBaMM (${r.verified.length} cases)`}><table className="kv"><thead><tr><th>case</th><th>V_end MW</th><th>V_end PyBaMM</th><th>T_max MW</th><th>T_max PyBaMM</th><th>solve s</th></tr></thead>
      <tbody>{r.verified.map(v => <tr key={v.case_id}><td>{v.case_id.slice(-5)}</td><td className="num">{fmt(v.V_end_mw, 3)}</td><td className="num">{fmt(v.V_end_solver, 3)}</td><td className="num">{fmt(v.T_max_mw, 2)}</td><td className="num">{fmt(v.T_max_solver, 2)}</td><td className="num">{fmt(v.solver_s, 2)}</td></tr>)}</tbody></table></Sec>}
  </div>
}

/* ───────────── Compile (export app) ───────────── */
export function CompileSettings({ m, cp, setCp, say }) {
  const go = () => { setCp({ busy: true }); post(`/api/compile/${m.id}`).then(r => { setCp({ r }); say(`Compiled ${r.file} (${Math.round(r.bytes / 1024)} kB)`) }).catch(e => setCp({ err: e.message })) }
  return <div>
    <div className="why">The MW counterpart of COMSOL Compiler: the trained manifold becomes a standalone app bundle that runs on any CPU with only torch and numpy (no solver, no server, no MW_Framework).</div>
    <button className="btn primary" disabled={cp.busy} onClick={go}>{cp.busy ? 'Compiling…' : '⚙ Compile app'}</button>
    {cp.err && <div className="note warn">{cp.err}</div>}
    {cp.r && <><table className="kv" style={{ marginTop: 10 }}><tbody>
      <tr><td>Bundle</td><td>{cp.r.file}</td></tr><tr><td>Size</td><td className="num">{Math.round(cp.r.bytes / 1024)} kB</td></tr>
      <tr><td>Dials</td><td>{cp.r.card.dials.join(', ')}</td></tr><tr><td>Laws checked inside the bundle</td><td>{cp.r.card.priors_checked_in_bundle ? 'yes (equations)' : 'listed as text'}</td></tr></tbody></table>
      <a className="btn primary" href={cp.r.download}>⤓ Download</a></>}
  </div>
}
export function CompileGraphics({ m, cp }) {
  const r = cp.r
  if (!r) return <div className="gfx"><div className="gtitle">Compile app</div><div className="note">Bundle = manifold.pt (weights, normaliser, ranges, threshold, priors) + mw_reader.py + equations.py + README.txt. It reproduces the solver's reads to about 1e-6.</div></div>
  const ex = r.card.dials.map(d => `--dial ${d}=${fmt((r.card.bounds[d][0] + r.card.bounds[d][1]) / 2, 3)}`).join(' ')
  return <div className="gfx"><div className="gtitle">{r.file}</div>
    <div className="log" style={{ background: 'var(--panel2)', border: '1px solid var(--line)', borderRadius: 4, flex: 'none' }}>{`unzip ${r.file} -d ${m.id}_app && cd ${m.id}_app
python3 mw_reader.py                 # model card
python3 mw_reader.py ${ex}
python3 mw_reader.py --csv dials.csv # batch -> reads.csv`}</div>
    <Sec title="Model card"><pre className="log" style={{ flex: 'none' }}>{JSON.stringify(r.card, null, 1)}</pre></Sec></div>
}
