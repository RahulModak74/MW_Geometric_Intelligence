"""python3 docs/where_mw/render.py -> docs/WHERE_MW_SOLVER_REPLACED_COMMERCIAL_SOLVERS.pdf (headless Chrome)."""
import json, os, subprocess
from pathlib import Path
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
S = json.loads((ROOT / "runs/cad/wind_turbine/search.json").read_text())
B = json.loads((ROOT / "models/user/u_wind_rotor_ccblade_data/results.json").read_text())
c = S["conditions"]
img = lambda f: f   # relative to the html file

def tbl(head, rows, w=None):
    h = "".join(f"<th{f' style=width:{w[i]}' if w else ''}>{x}</th>" for i, x in enumerate(head))
    return "<table><tr>" + h + "</tr>" + "".join("<tr>" + "".join(f"<td>{x}</td>" for x in r) + "</tr>" for r in rows) + "</table>"

replace = tbl(["Commercial piece", "What MW* does instead", "Measured here"], [
 ["<b>Per-case solve</b> (COMSOL Battery Design, Ansys Fluent battery models)", "One manifold learned once from PyBaMM, then read", "0.087 ms per answer vs 1.69 s per coupled PyBaMM solve: <b>~19,500x</b>; 2.3 mV, 0.57 K vs the solver"],
 ["<b>Optimisation around repeated solves</b> (COMSOL Optimization, Ansys optiSLang)", "Design search on the manifold, solver only for the finalists",
  f"Wind rotor: <b>{S['designs']:,} designs in {S['seconds']:.1f} s</b>, 5 solver calls; top 5 within 0.7 % of CCBlade"],
 ["<b>Surrogates / reduced-order models</b> (COMSOL surrogate training, Ansys Twin Builder)", "A law-constrained manifold: physics as priors, MW distance flags anything outside", "Compiled reader (.mwapp, torch + numpy) matches the solver read to ~1e-6"],
 ["<b>Inverse problems / parameter estimation</b>", "Hidden constants recovered as latent variables", "Hidden cooling coefficient: error 2.5 vs 11.7 W/m²K guessing the average"],
 ["<b>Uncertainty quantification</b> (UQ modules, many solves)", "Bayesian posterior with every answer", "Na-ion sites: 2-sigma band holds 97 % (target 95 %)"],
 ["<b>DFT codes</b> (commercial quantum chemistry suites)", "PySCF makes the labels, MW* screens", "20,000 configurations in 0.13 s vs ~427 CPU-h of DFT; Kohn–Sham surrogate 36.8 meV at 0.2 ms vs ~40 s"],
 ["<b>CAD + meshing</b> (SpaceClaim, DesignModeler, COMSOL Design Module, meshers)", "build123d parametric CAD; no mesh inside MW*", "Rotor gate 24/24, pack gate 20/20; STEP + A3 drawing + 3-D viewer from one function"],
 ["<b>GPU / HPC</b> (GPU solvers, physics-ML frameworks)", "Laptop CPU for training and reading", f"Rotor manifold {B['seconds']:.0f} s, electro-thermal cell ~2 min, Kerr spin family 72 min, all on a laptop CPU"],
 ["<b>COMSOL Compiler / Server</b>", "Compile App: one zip, torch + numpy", "Runs anywhere Python runs"],
 ["<i>No commercial equivalent</i>: physical-consistency and tamper checks", "Coupling priors catch states no single physics can", "Forged electro-thermal logs: AUC 0.84 (single-physics checks 0.50)"],
], ["27%", "33%", "40%"])

data = tbl(["Open solver (data source)", "Case", "Trusted data", "Time to make it"], [
 ["NREL <b>CCBlade</b> (BEM, Apache-2.0)", "Wind rotor", "400 rotors, hidden blade drag x1-x2", "8 s on a laptop (22 ms per solve)"],
 ["<b>PyBaMM</b> SPMe + thermal / DFN + SEI", "Li-ion cell, EV pack", "400 coupled solves; ageing for 1,000 paired packs", "~4 min (1.69 s per solve)"],
 ["<b>PySCF</b> DFT", "Na-ion cathode sites", "DFT labels + 3 live blind jobs", "minutes per label"],
 ["<b>Gmsh + scikit-fem</b>", "PM generator section", "magnetostatics, known truth -0.04 %", "seconds per case"],
 ["<b>mwqc</b>, exact answers", "Sparse Hilbert space", "QFT, Ising, Kohn–Sham", "seconds"],
], ["26%", "18%", "32%", "24%"])

step1 = tbl(["", "COMSOL / Ansys route (rough estimate)", "MW* + open CAD + CCBlade (measured)"], [
 ["Fidelity for the data", "3-D rotating CFD (neither ships blade-element momentum as a core module) or a separate commercial BEM / aeroelastic code", "Blade-element momentum (CCBlade), passes NREL's 5 MW reference test"],
 ["Parametric blade CAD", "3-5 days in SpaceClaim / DesignModeler / Design Module", "Done: build123d loft, same stations as the solver; minutes to change"],
 ["Mesh + case setup + validation", "1-2 weeks (rotating frame, y+, mesh study)", "None: no mesh"],
 ["Design data", "50-100 CFD runs at 4-12 h on 32-64 cores (or GPU): 1-3 weeks, ~10k-50k core-hours", "400 solves in 8 s"],
 ["Design search", "Surrogate + optimiser (optiSLang / Optimization module): 3-5 days", f"MW* trains in {B['seconds']:.0f} s, searches {S['designs']:,} designs in {S['seconds']:.0f} s"],
 ["Winner check + drawing", "1-2 days", "Automatic: 5 solver checks, STEP, A3 drawing in ~20 s"],
 ["<b>Visualization</b>", "Post-processor renders and animations (CFD-Post, COMSOL Results) by hand: 1-2 days; sharing needs a licence or a video", "<b>Interactive 3-D page</b>: the CAD rotor on its tower, spinning at design rpm, wind slider, clean / worn / eroded blade, live power and rpm; opens in the solver's Graphics window or any browser, no licence"],
 ["<b>Total</b>", "<b>~4-8 weeks</b>, 1-2 CAE engineers, HPC or GPU", "<b>~3 min</b> on a laptop CPU (<code>run_wind_turbine.sh</code>); a new case like this: about a day of one engineer with an AI agent"],
 ["Licences", "Tens of thousands of USD per seat per year for CFD + optimisation + CAD (vendor quotes vary)", "<b>0</b>: Apache-2.0 / open licences"],
], ["18%", "41%", "41%"])

pro = tbl(["Extra work for a professional rotor", "Open + MW* path", "Commercial path", "Rough effort (either path)", "Where MW* saves time"], [
 ["Aeroelastic loads, IEC 61400-1 design load cases", "OpenFAST (NREL) makes the load data; MW* learns loads vs design", "Bladed-class aeroelastic codes, Ansys", "6-10 weeks setup", "Each design iteration reads loads in ms instead of re-running thousands of time-domain cases"],
 ["Blade structure: composite layup, buckling, fatigue", "CalculiX / code_aster + layup tools; MW* over layup parameters", "Ansys Composite PrepPost + Mechanical", "6-10 weeks", "Layup search on the manifold; FEA only for finalists"],
 ["3-D CFD spot checks (tip, root, stall)", "OpenFOAM, a handful of runs on the winner", "Fluent / CFX", "2-4 weeks", "MW* picks the few designs worth CFD"],
 ["Controller + generator matching", "ROSCO (open) + the PM generator case (Gmsh + scikit-fem)", "Commercial controller and EM tools", "3-6 weeks", "Joint manifold across aero + generator"],
 ["Noise, soiling / erosion, icing", "Open noise models; hidden drag already a latent", "Add-on modules", "2-6 weeks", "Erosion loss already measured: 7.7 % (reference) at 2x drag"],
 ["<b>Pro-grade visualization</b>: pressure and load colour maps on the blade, wake streamlines, deflection and mode-shape animation, loads dashboards", "Same three.js viewer fed by OpenFAST loads, CalculiX deflections and OpenFOAM fields (PyVista / ParaView export); MW* colours every design instantly", "CFD-Post, Ansys / COMSOL Results, vendor viewers", "2-4 weeks", "Every design on the map can be shown, not only the few that were solved; one shareable web page per design"],
 ["Drawings with GD&T, manufacturing, PLM", "FreeCAD TechDraw / Draftwright, PartCAD", "SolidWorks / NX, Teamcenter", "2-4 weeks", "Same STEP; trust report travels with the part"],
 ["Certification evidence", "Final numbers re-run on the open solvers; MW* gate reports", "Same, on commercial codes", "external timeline", "Fewer certification runs: only the chosen design"],
], ["20%", "23%", "17%", "14%", "26%"])

totals = tbl(["Full professional rotor package", "Commercial (rough estimate)", "Open + MW* (rough estimate)"], [
 ["Team and time", "3-5 engineers, ~6-12 months", "2-3 engineers, ~3-6 months"],
 ["Compute", "HPC cluster and / or GPUs", "CPU workstations or a small CPU cluster for the data runs; laptops for MW*"],
 ["Licences", "Several seats of CFD, structures, optimisation, aeroelastic, CAD, PLM", "None"],
 ["Re-design after a change", "Weeks (re-run the solves)", "Minutes to hours (read the manifold, re-check finalists)"],
], ["30%", "35%", "35%"])

doc = f"""<!DOCTYPE html><html><head><meta charset="utf-8"><title>Where MW* replaced commercial solvers</title><style>
@page {{ size: A4; margin: 14mm 12mm 16mm; }}
body {{ font-family: 'DejaVu Sans', Arial, sans-serif; color:#0f172a; font-size:10.5px; line-height:1.45 }}
h1 {{ font-size:30px; line-height:1.12; margin:0 0 10px }} h2 {{ font-size:18px; margin:18px 0 8px; color:#1f4fd1 }}
.hero {{ background:#1f4fd1; color:#fff; padding:24px 26px 20px; border-radius:10px }} .hero p {{ font-size:13px; margin:6px 0 }}
.tiles {{ display:flex; gap:10px; margin:14px 0 }} .tile {{ flex:1; background:#eef3ff; border-radius:8px; padding:10px 12px }}
.tile .n {{ font-size:24px; font-weight:700; color:#1f4fd1 }} .tile .l {{ font-size:10px; color:#334155 }}
table {{ width:100%; border-collapse:collapse; font-size:9.3px; margin:6px 0 }} td {{ border-bottom:1px solid #e2e8f0; padding:5px; vertical-align:top }}
th {{ text-align:left; background:#0f172a; color:#fff; padding:5px; font-size:9.5px }}
.card {{ background:#f8fafc; border-left:4px solid #1f4fd1; padding:8px 12px; margin:8px 0; border-radius:4px }}
.dev {{ font-style:italic; color:#334155; background:#f1f5f9; padding:8px 12px; border-radius:6px; margin:6px 0 }}
.shot {{ width:100%; border:1px solid #cbd5e1; border-radius:6px; margin:6px 0 }}
.pb {{ page-break-before:always }} .foot {{ margin-top:14px; color:#64748b; font-size:9px }} code {{ font-size:9px; background:#e2e8f0; padding:0 3px }}
.est {{ color:#b45309; font-weight:700 }}
</style></head><body>
<div class="hero"><h1>Where MW* replaced<br>commercial solvers</h1>
<p style="font-size:15px"><b>No GPU. Full solver fidelity. Thousands of designs in seconds, on a laptop CPU.</b></p>
<p><b>Keep the solvers you trust as the source of truth. Replace everything you pay for around them:</b> the repeated solve,
the mesh, the optimiser loop, the GPU and the licence.</p>
<p>Open solvers measure a few hundred points of the landscape. MW* learns the map from them, with the laws of physics as
priors, and answers every other question in milliseconds on a laptop CPU.</p></div>
<div class="tiles"><div class="tile"><div class="n">~19,500x</div><div class="l">faster per answer than a coupled PyBaMM solve (0.087 ms vs 1.69 s)</div></div>
<div class="tile"><div class="n">{S['designs']:,}</div><div class="l">rotor designs searched in {S['seconds']:.1f} s; 5 solver calls; winner within {S['winner_err_pct']:.1f} % of CCBlade</div></div>
<div class="tile"><div class="n">0</div><div class="l">GPUs, meshes and licences needed</div></div>
<div class="tile"><div class="n">~3 min</div><div class="l">whole wind-turbine pipeline, data to 3-D view, on a laptop</div></div></div>

<h2>What MW* replaced, piece by piece</h2>{replace}

<div class="pb"></div>
<h2>How existing open solvers built the data</h2>
<div class="card">MW* never trains on data written from its own priors. An independent open solver makes the trusted data; the
priors are tested against it; the hidden constants the trainer recovers are checked against the solver's truth. The solver is
then called again only to confirm the finalists.</div>{data}

<h2>The wind turbine, end to end (measured, one command)</h2>
<div class="card"><b>CCBlade → MW* → design search → CCBlade check → CAD → drawing → 3-D view.</b>
400 CCBlade rotors with a hidden blade-surface drag (x1 clean to x2 eroded). MW* held-out error: Cp {B['A_mw_priors']['rmse_pct_of_range']['Cp']:.1f} %,
CT {B['A_mw_priors']['rmse_pct_of_range']['CT']:.1f} % of range. Designing for worn blades (x1.5 drag) with thrust capped at CT 0.80,
MW* read {S['designs']:,} designs in {S['seconds']:.1f} s ({S['ms_per_read']:.1f} ms each) and the five best agreed with CCBlade to within 0.7 %.
<b>The winner: Cp {c['Worn (x1.5 drag)']['Cp']:.3f} at x1.5 drag vs 0.442 for the NREL-like reference blade (+5.4 %), at CT {c['Worn (x1.5 drag)']['CT']:.2f} vs 0.68:</b>
more energy, bought with more thrust. Clean / worn / eroded: {c['Clean']['Cp']:.3f} / {c['Worn (x1.5 drag)']['Cp']:.3f} / {c['Eroded (x2 drag)']['Cp']:.3f}.
Rotor sized for 5 MW at 11.4 m/s: diameter {2 * S['winner']['R']:.1f} m.</div>
<img class="shot" src="{img('winner_viewer.png')}">
<div class="dev"><b>For developers.</b> <code>./run_wind_turbine.sh</code> runs: known-truth tests → CCBlade data → MW* train → MW* search + CCBlade check →
winner STEP + A3 drawing + 3-D viewer → reference rotor → opens the viewer and the solver UI. Options: <code>--rows</code>, <code>--designs</code>, <code>--cd</code>, <code>--ct-cap</code>, <code>--no-show</code>.
BEM is already a fast solver (22 ms per rotor), so on this case the gain is the whole workflow, not the per-solve time; the per-answer
gains grow with the cost of the solver (PyBaMM 1.69 s, DFT ~40 s, CFD hours). The next step for the rotor is the full known-truth gate suite (coverage, rank, lever ratio).</div>

<div class="pb"></div>
<h2>Time and resources: Step 1 (what the script does)</h2>
<p><span class="est">Commercial column = rough planning estimates</span> from typical CAE practice, not vendor quotes. MW* column = measured on a laptop CPU, 19 Dec 2026.</p>
{step1}
<h2>Extra effort for full professional-level work</h2>
<p>Both paths need these steps; efforts are <span class="est">rough estimates</span>. MW* does not remove them, it removes the repeated solves inside each.</p>
{pro}
<h2>Rough totals</h2>{totals}
<p class="foot">Measured numbers: this repository (runs/cad/wind_turbine/search.json, models/user/u_wind_rotor_ccblade_data/results.json,
runs/battery_et, modules/na_ion_dft, modules/quantum_sparse). Commercial products are named only to place each MW* piece; their
capabilities are as publicly described by their vendors. The method behind every number: <i>MW*: A New Mathematical Solver</i>
(Edition 3), MW_Solver_Edition3.pdf in MW_Geometric_Intelligence.<br>*MW = Modak–Walawalkar (Rahul Modak and Dr Rahul Walawalkar).</p>
</body></html>"""
(HERE / "where_mw.html").write_text(doc)
out = ROOT / "docs" / "WHERE_MW_SOLVER_REPLACED_COMMERCIAL_SOLVERS.pdf"
subprocess.run([os.environ.get("CHROME", "/usr/bin/google-chrome"), "--headless", "--disable-gpu", "--no-pdf-header-footer",
                f"--print-to-pdf={out}", (HERE / "where_mw.html").as_uri()], check=True, capture_output=True)
print(out)
