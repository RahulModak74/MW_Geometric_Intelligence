# MW* Multiphysics Solver + CAD: an open, COMSOL-scale workbench

> ## 🚀 No GPU. Full solver fidelity. Thousands of designs in seconds.
> MW\* turns the open solvers you already trust into a design engine that runs on a **laptop CPU**: no GPU, no HPC, no mesh,
> no licence. The manifold is learned from full-fidelity solver runs (NREL CCBlade, PyBaMM DFN, PySCF DFT, Gmsh + scikit-fem)
> with the laws of physics as priors, and every finalist goes back to the same solver, so the design you ship carries the
> solver's fidelity, not a surrogate's guess.
>
> - **Search, not solve:** 2,000 rotor designs read in 3 s; the best five agree with CCBlade to within 0.7 %.
> - **Speed per answer:** 0.087 ms vs 1.69 s for a coupled PyBaMM solve (~19,500x); 0.2 ms vs ~40 s for DFT.
> - **Hidden truths recovered:** blade erosion, cooling coefficients, ageing constants, fitted as law parameters.
> - **Trust you can audit:** MW\* distance on every answer, known-truth gates before use, the solver re-check at the end.
> - **Integration on top:** open CAD front end (STEP, A3 drawing, interactive 3-D view) and one command from data to design.
>
> 📘 The method, with the numbers: **[*MW\*: A New Mathematical Solver* (Edition 3)](../MW_Solver_Edition3.pdf)**.


**Pick an open CAD for the front end. Pick an open solver to make the data. MW\* learns the whole design space in between,
then searches thousands of designs in seconds, and is trusted only after known-truth gates.**

This is MW\* in **Regime 2**: it does not replace the solvers you trust, it stands on their shoulders. The solvers measure a
few hundred points of the landscape; MW\* draws the map; you navigate on the map and walk back to the solver only to confirm
the summit. MW\* never meshes: the learned manifold replaces the mesh.

▶️ **One command, data to 3-D view (about 3 minutes on a laptop CPU):** `./run_wind_turbine.sh`. It runs the known-truth tests,
makes 400 CCBlade rotors, trains MW\*, searches 2,000 designs on the manifold (3 s), checks the best five on CCBlade (all within
0.7 %), builds the winner in CAD (STEP + A3 drawing) and opens its spinning 3-D view. Designing for worn blades, the winner
gives **Cp 0.466 vs 0.442 for the NREL-like reference blade (+5.4 %)**, at a higher thrust (CT 0.80 vs 0.68).

📗 **Where MW\* replaced commercial solvers**, how open solvers made the data, and rough time and resources against
COMSOL / Ansys for Step 1 and for full professional work: [`docs/WHERE_MW_SOLVER_REPLACED_COMMERCIAL_SOLVERS.pdf`](docs/WHERE_MW_SOLVER_REPLACED_COMMERCIAL_SOLVERS.pdf)

🧠 Built on the **[MW\* Framework](../MW_FRAMEWORK)**, the core library in this repository; this workbench is one application of it.

📘 **The map of 49 open CAD / FEA / CAM / factory / PLM tools**, what each is, how to plug it in and what MW\* adds:
[`docs/Open_CAD_and_Solvers_for_MW.pdf`](docs/Open_CAD_and_Solvers_for_MW.pdf)

```
 CAD front end ──► mesh / pre ──► open solver (trusted data) ──► MW* manifold + laws + trust gates ──► drawing · CAM · PLM
 (build123d)                      (CCBlade, PyBaMM, Gmsh+scikit-fem, OpenFOAM, CalculiX, FEniCSx, ...)
```

**The rule that makes it work: the shape you draw is the shape you tested.** One parametric function feeds the CAD loft, the
solver input and the drawing. A design the CAD kernel cannot build is never offered.

---

## Prebuilt: one CAD front end, one data-gen solver, two cases

| | Wind-turbine rotor | EV battery pack |
|---|---|---|
| CAD front end | build123d blade loft, NREL 5 MW airfoil family | build123d pack layout; cell n = series group n = CVn in the BMS log |
| Data-gen solver | **NREL CCBlade** (blade-element momentum, Apache-2.0); passes NREL's own 5 MW reference test | **PyBaMM** (DFN + SEI ageing) trains the MW\* cell model; 1,000 paired packs per design |
| You get | spinning 3-D turbine, rotor STEP/STL, A3 blade drawing, CCBlade dataset, MW\* model | 3-D pack (explode, lift lid, current path, year-2 log colours), STEP, A3 drawing |
| Numbers | Cp 0.459 clean, 0.442 at 1.5x drag, 0.424 eroded (2x drag): **7.7 % energy lost to erosion** | E5: 96S1P, 30.72 kWh, 1105 x 622 x 267 mm; SoH at warranty 87.5 % typical, 82.0 % worst 1 in 10; 0 % claims |
| CAD gate | 24 / 24 designs in the box build | 20 / 20 layouts valid (no overlaps, tray fit, lid clearance, series path) |

**CCBlade → MW\* end to end, on a laptop CPU:** 400 rotor solves in 8 s; the MW\* manifold on them in under 2 minutes;
held-out error Cp 2.4 % and CT 0.7 % of range.

Both 3-D viewers open **inside the solver's Graphics window**, next to the Model Builder, like any COMSOL result.
Also included: a PM generator case (build123d section → Gmsh → scikit-fem magnetostatics), code only.

---

## Start

```bash
pip install fastapi uvicorn torch pyro-ppl scikit-learn pybamm pyscf numpy scipy matplotlib pandas build123d ezdxf
# the MW* core library is ../MW_FRAMEWORK (found automatically; MW_FRAMEWORK_ROOT overrides)
cd web && npm install && npx vite build && cd ..        # UI (Node 18+), once
python3 -m uvicorn server.app:app --port 8795           # open http://localhost:8795
```

In the **Application Library**, the **CAD + SOLVER** cards come first. Open one, then **Results → 3-D viewer**.
Studies rebuild everything:

| Wind-turbine rotor | |
|---|---|
| Study 1 | rotating 3-D viewer (CAD meshes embedded, ~10 s) |
| Study 2 | rotor STEP/STL + A3 drawing + CAD gate over the design box |
| Study 3 | 400 CCBlade solves → the ready model *Wind rotor (CCBlade data)* with the Betz law as a prior |
| Study 4 | build its MW\* manifold (with and without priors, held-out test) |
| Study 5 | MW\* search of 2,000 designs → top 5 checked on CCBlade → winner CAD, drawing, 3-D viewer |
| Everything | `run_wind_turbine.sh` (also from the shell: `--rows`, `--designs`, `--cd`, `--ct-cap`, `--no-show`) |
| Tests | known-truth tests (CCBlade vs NREL 5 MW reference, Cp at the NREL design, CAD gate) |

*For developers*
- *Without the UI: `python3 -m mwcad.studies turbine-viewer | turbine-cad | turbine-data 400 | pack-cad | pack-viewer`
  (outputs in `runs/cad/`); tests `python3 tests/test_case_wind_turbine.py`, `python3 tests/test_case_ev_pack.py`.*
- *CCBlade is not on PyPI for Python 3.10: build it from github.com/WISDEM/CCBlade with a `python` alias on PATH, then copy
  `ccblade/_bem*.so` into site-packages (meson install skips it).*
- *UI hot reload: `cd web && npx vite` (port 5175) beside the API server.*

---

## Add your own CAD or solver

- **A CAD front end** (SolidCraft, FreeCAD, CadQuery, OpenSCAD, ...): one function *design → shape* using the same parameters
  the solver reads, a *check(design)*, and the CAD gate over the design box. Viewer and drawing come with the pattern.
- **A data-gen solver** (OpenFOAM, CalculiX, FEniCSx, code_aster, MuJoCo, ...): *simulate(design, truth) → outputs*, where
  *truth* is the hidden parameter MW\* must recover; laws go in as priors.
- **Your own data:** *Import Data* takes any CSV of solver runs (COMSOL, Fluent, PyBaMM, FEniCS exports, rig data); mark dials
  and outputs, write laws as equations (`Cp <= 0.5926`), build, sweep, compile a standalone reader.

*For developers*
- *CAD: `mwcad/<case>.py` with `build()` and `check()`, plus a viewer template (copy `mwcad/viewer_template.html`).*
- *Solver: `cases/<case>/solver.py` with `simulate()`, and `priors.py`.*
- *UI: a `kind: "cad"` entry in `mwmp/library.py`; a result of `type: "html"` opens in the Graphics window.*
- *GPL / AGPL tools (OpenFOAM, CalculiX, Gmsh, code_aster, OpenSCAD, ...) run as a separate process with files in and out,
  never imported into MW\* code.*

---

## Everything else in the workbench

| Model | Trusted data from |
|---|---|
| Electro-thermal Li-ion cell (native: two physics + Bernardi coupling on one manifold) | PyBaMM SPMe + lumped thermal |
| GR + QM on one manifold | analytic GR / QM relations |
| High-entropy Na-ion cathode sites | PySCF DFT |
| Sparse Hilbert space: fibre-bundle chains (1000-qubit QFT in 32 kB) | mwqc, checked against exact answers |
| Wind turbine with the Betz limit (`../WIND_TURBINE_EXAMPLE`) | rotor power model |
| Navier-Stokes validator | [`../MW_FRAMEWORK`](../MW_FRAMEWORK) example 06 |
| Kerr black holes | the quantum-gravity repo, run in place if present |

COMSOL workflow: Import data → Add Physics → laws as equations → Multiphysics couplings → Build Manifold → Virtual Lab →
Parameter Sweep (Power BI-ready `export.csv`) → Compile App (`.mwapp.zip`, needs only torch + numpy).

*For developers: layout*
```
server/app.py      FastAPI: model library, study runner (streamed logs), file serving (listed results only)
web/               React + Vite UI (COMSOL layout: Library, Ribbon, Model Builder, Settings, Graphics, Log)
mwmp/              joint manifold core, equation priors, user models, sweep, compiler, library.py (every model)
mwcad/             parametric CAD (build123d), drawings (ezdxf), 3-D viewers (three.js), studies.py
cases/             solver.py + priors.py per CAD case (wind_turbine: CCBlade; ev_pack; pm_generator)
tests/             known-truth tests for the CAD cases
modules/           quantum_gravity, quantum_sparse (mwqc), na_ion_dft
docs/              tools PDF + source, CAD samples, MW vs COMSOL vs Ansys comparison
runs/              study outputs (CAD, viewers, trained manifolds)
```

Licence: Apache-2.0 (`LICENSE`). Third-party tools keep their own licences; the NREL airfoil tables in
`mwcad/data/airfoils_nrel5mw` come with CCBlade's licence.

*\*MW = Modak–Walawalkar framework (Rahul Modak and Dr Rahul Walawalkar).*
