"""Build the tools catalogue PDF: python3 docs/tools_catalog/render.py  ->  docs/Open_CAD_and_Solvers_for_MW.pdf
(HTML -> PDF with headless Chrome; set CHROME=/path/to/chrome if it is not /usr/bin/google-chrome)."""
import html, os, subprocess, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from tools import T

ROLE = {"cad": ("CAD front end", "#1f4fd1"), "mesh": ("Mesh / pre-post", "#6b5aa8"), "solver": ("Data-gen solver", "#0f7a4f"),
        "after": ("After MW*", "#b45309"), "agent": ("Agent layer", "#be185d"), "kernel": ("Kernel", "#475569"),
        "check": ("Files & checks", "#0e7490")}
e = html.escape

rows, cat = [], None
for c, name, lic, role, v, mw, what, usp in T:
    if c != cat:
        rows.append(f'<tr class="cat"><td colspan="5">{e(c)}</td></tr>'); cat = c
    lab, col = ROLE[role]
    badge = {"prebuilt": '<span class="b pre">PREBUILT</span>', "used": '<span class="b used">USED</span>',
             "catalog": '<span class="b cat2">IN CATALOG</span>'}.get(mw, "")
    note = "" if v else ' <span class="chk">check repo before wiring</span>'
    rows.append(f'<tr><td><b>{e(name)}</b> {badge}</td><td class="lic">{e(lic)}</td>'
                f'<td><span class="role" style="background:{col}">{lab}</span></td><td>{e(what)}{note}</td><td>{e(usp)}</td></tr>')

n = {r: sum(1 for t in T if t[3] == r) for r in ROLE}
img = lambda f: f   # relative to the html file
doc = f"""<!DOCTYPE html><html><head><meta charset="utf-8"><title>49 open tools + MW*</title><style>
@page {{ size: A4; margin: 14mm 12mm 16mm; }}
body {{ font-family: 'DejaVu Sans', Arial, sans-serif; color:#0f172a; font-size:10.5px; line-height:1.45 }}
h1 {{ font-size:34px; line-height:1.1; margin:0 0 10px }} h2 {{ font-size:19px; margin:18px 0 8px; color:#1f4fd1 }}
.hero {{ background:#1f4fd1; color:#fff; padding:26px 26px 22px; border-radius:10px }} .hero p {{ font-size:13.5px; margin:6px 0 }}
.tiles {{ display:flex; gap:10px; margin:14px 0 }} .tile {{ flex:1; background:#eef3ff; border-radius:8px; padding:10px 12px }}
.tile .n {{ font-size:26px; font-weight:700; color:#1f4fd1 }} .tile .l {{ font-size:10.5px; color:#334155 }}
.flow {{ display:flex; align-items:center; gap:6px; margin:10px 0; flex-wrap:wrap }}
.flow div {{ padding:8px 10px; border-radius:6px; color:#fff; font-weight:700; font-size:11px }} .flow span {{ font-size:16px; color:#64748b }}
.mw {{ background:#111827 !important; outline:3px solid #f59e0b }}
table {{ width:100%; border-collapse:collapse; font-size:9.2px }} td {{ border-bottom:1px solid #e2e8f0; padding:4px 5px; vertical-align:top }}
th {{ text-align:left; background:#0f172a; color:#fff; padding:5px; font-size:9.5px }}
tr.cat td {{ background:#eef3ff; font-weight:700; color:#1f4fd1; font-size:10.5px; padding-top:7px }}
.role {{ color:#fff; border-radius:8px; padding:1px 6px; font-size:8.3px; white-space:nowrap; font-weight:700 }}
.lic {{ white-space:nowrap; color:#475569 }} .chk {{ color:#b45309; font-style:italic; font-size:8.3px }}
.b {{ font-size:7.6px; font-weight:700; padding:0 4px; border-radius:4px; }} .pre {{ background:#f59e0b; color:#111 }}
.used {{ background:#0f7a4f; color:#fff }} .cat2 {{ background:#e2e8f0; color:#0f172a }}
.shot {{ width:100%; border:1px solid #cbd5e1; border-radius:6px; margin:6px 0 }}
.two {{ display:flex; gap:12px }} .two > div {{ flex:1 }}
.card {{ background:#f8fafc; border-left:4px solid #1f4fd1; padding:8px 12px; margin:8px 0; border-radius:4px }}
.dev {{ font-style:italic; color:#334155; background:#f1f5f9; padding:8px 12px; border-radius:6px; margin:6px 0 }}
.pb {{ page-break-before:always }} .foot {{ margin-top:14px; color:#64748b; font-size:9px }}
code {{ font-size:9px; background:#e2e8f0; padding:0 3px; border-radius:3px }}
</style></head><body>

<div class="hero"><h1>49 open tools.<br>One brain in the middle.</h1>
<p><b>COMSOL-scale engineering, fully open:</b> pick an open CAD for the front end, pick an open solver to make the data,
and MW* learns the whole design space from it, then searches thousands of designs in seconds.</p>
<p>Think of the solvers as surveyors who measure a few hundred points of a landscape. MW* draws the map. You navigate on the map, and walk back to the surveyor only to confirm the summit.</p></div>

<div class="tiles"><div class="tile"><div class="n">49</div><div class="l">open CAD, FEA, CAM, factory and PLM tools mapped to MW*</div></div>
<div class="tile"><div class="n">2</div><div class="l">prebuilt end to end: wind rotor (build123d + CCBlade) and EV pack (build123d + PyBaMM-trained cells)</div></div>
<div class="tile"><div class="n">8 s</div><div class="l">400 CCBlade rotor solves; MW* manifold on them in under 2 min, on a laptop CPU</div></div>
<div class="tile"><div class="n">0</div><div class="l">meshes inside MW*: the manifold replaces the mesh, by design</div></div></div>

<h2>Regime 2: MW* stands on the shoulders of the solvers you already trust</h2>
<div class="flow"><div style="background:#1f4fd1">CAD front end ({n['cad']})</div><span>→</span><div style="background:#6b5aa8">Mesh / pre ({n['mesh']})</div><span>→</span>
<div style="background:#0f7a4f">Open solver: trusted data ({n['solver']})</div><span>→</span><div class="mw">MW* manifold + laws + trust gates</div><span>→</span>
<div style="background:#b45309">Drawings · CAM · factory · PLM ({n['after']})</div></div>
<div class="flow"><div style="background:#be185d">Agent layer ({n['agent']}): drives the loop</div><div style="background:#475569">Kernels ({n['kernel']}): under the CAD</div><div style="background:#0e7490">Files & checks ({n['check']}): in and out</div></div>
<div class="card"><b>The rule that makes it work: the shape you draw is the shape you tested.</b> One parametric function feeds the
CAD loft, the solver's input and the drawing. A design the CAD kernel cannot build is never offered. A model that fails its
known-truth gates is never trusted.</div>

<h2>What only MW* adds</h2>
<div class="two"><div>
<div class="card"><b>Thousands of designs in seconds.</b> A solver gives one answer per run. MW* reads the learned manifold in milliseconds, so a design search that would take weeks of solver time runs while you watch.</div>
<div class="card"><b>Hidden truths recovered.</b> Blade erosion, cell ageing, cooling coefficients: what an operator cannot see, MW* fits as law parameters from the data.</div>
</div><div>
<div class="card"><b>Physics as priors, not just data.</b> Betz, energy balance, fade laws: each law is a prior with a tolerance, so answers stay physical outside the data.</div>
<div class="card"><b>Trusted only after gates.</b> Known-truth tests (parameter recovery, coverage, rank) decide. Then the winner goes back to the real solver for proof, then to CAD and the drawing.</div>
</div></div>

<div class="pb"></div>
<h2>Prebuilt today, inside the MW* Multiphysics Solver</h2>
<div class="two"><div><b>EV battery pack:</b> CAD (build123d) + PyBaMM-trained cell model. Explode, lift the lid, trace the current path, colour cells by a year-2 BMS log. Cell n in CAD = series group n = CVn in the log.
<img class="shot" src="{img('ui_pack.png')}"></div>
<div><b>Wind-turbine rotor:</b> CAD (build123d) + NREL CCBlade data + MW*. CCBlade passes NREL's own 5 MW reference test; Cp clean 0.459, eroded (2x drag) 0.424: 7.7 % energy lost.
<img class="shot" src="{img('ui_turb.png')}"></div></div>
<div class="dev"><b>For developers.</b> Open the Application Library and pick a <b>CAD + SOLVER</b> card. Study 1 builds the 3-D viewer, Study 2 the STEP, A3 drawing and CAD gate, and Study 3 runs the solver and hands the data to MW* as a ready model; Build trains it. Command line: <code>python3 -m mwcad.studies turbine-viewer | turbine-cad | turbine-data 400 | pack-cad | pack-viewer</code>.</div>

<h2>How to add a tool</h2>
<div class="card"><b>A CAD front end</b> (SolidCraft, FreeCAD, CadQuery, OpenSCAD, ...): write one function <i>design → shape</i> that uses the same parameters the solver reads, a <i>check(design)</i> that says whether it builds, and run the CAD gate over the design box. The viewer and drawing come free.</div>
<div class="card"><b>A data-gen solver</b> (OpenFOAM, CalculiX, FEniCSx, code_aster, Fieldcraft, MuJoCo, ...): write <i>simulate(design, truth) → outputs</i>, where <i>truth</i> holds the hidden parameter MW* must recover. Add the laws as priors, let the owner approve the distributions, generate, train, gate.</div>
<div class="card"><b>After MW*</b> (Draftwright, step2cam, ocp-freecad-cam, PartCAD, MLightCAD, ...): they take the winner's STEP / DXF. Nothing changes inside MW*.</div>
<div class="dev"><b>For developers.</b><br>
1. CAD: add <code>mwcad/&lt;case&gt;.py</code> with <code>build(design, out)</code>, <code>check(design)</code>, plus a viewer template (copy <code>viewer_template.html</code>).<br>
2. Solver: add <code>cases/&lt;case&gt;/solver.py</code> with <code>simulate()</code> and <code>priors.py</code>; for agents, register it in the mw-solver catalog (<code>choose_solver</code>).<br>
3. UI: add a <code>kind: "cad"</code> entry to <code>mwmp/library.py</code> with its studies and results; an <code>html</code> result opens in the Graphics window.<br>
4. Licences: GPL / AGPL tools (OpenFOAM, CalculiX, Gmsh, code_aster, OpenSCAD, Form Studio, ...) run as a separate process with files in and out, never imported into MW* code.</div>

<div class="pb"></div>
<h2>All 49 tools: what they are and what MW* does with them</h2>
<table><tr><th style="width:15%">Tool</th><th style="width:8%">Licence</th><th style="width:11%">Role for MW*</th><th style="width:33%">What it is</th><th>With MW* (USP)</th></tr>
{''.join(rows)}</table>
<p class="foot">Tool list and licences: public list "49 open-source tools your AI agent can drive" (licences checked 14.12.2026).
<b>PREBUILT</b> = wired end to end in this solver; <b>USED</b> = used in MW* work; <b>IN CATALOG</b> = in the mw-solver catalogue of data-gen solvers.
Rows marked <i>check repo before wiring</i> are described from their category on the list. Every licence stays with its project.<br>
*MW = Modak–Walawalkar (Rahul Modak and Dr Rahul Walawalkar).</p>
</body></html>"""
(HERE / "catalog.html").write_text(doc)
out = HERE.parent / "Open_CAD_and_Solvers_for_MW.pdf"
chrome = os.environ.get("CHROME", "/usr/bin/google-chrome")
subprocess.run([chrome, "--headless", "--disable-gpu", "--no-pdf-header-footer", f"--print-to-pdf={out}",
                (HERE / "catalog.html").as_uri()], check=True, capture_output=True)
print(out)
