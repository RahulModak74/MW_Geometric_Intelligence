"""
Application Library: every model the solver can open.

kind
  native    built on mwmp.joint in this repo (physics interfaces -> priors -> one joint manifold)
  module    existing MW work copied into modules/ and run as-is
  external  existing MW work run in place from its own repository (path configurable by env var)
  cad       parametric CAD front end (build123d) + an open solver for data + MW*; 3-D viewer, STEP, drawing (Regime 2)
  service   a commercial MW service, shown with its published numbers only; no code is wired here

Every study is a command run as a subprocess; its log streams to the Messages pane and the files it
writes appear under Results. Nothing here changes the science code it calls.
"""
from __future__ import annotations

import json
import os

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
M = os.path.join(ROOT, "modules")
GEO = os.environ.get("MW_GEOMETRIC_ROOT", os.path.abspath(os.path.join(ROOT, "..")))   # this folder sits inside MW_Geometric_Intelligence
FWK = os.environ.get("MW_FRAMEWORK_ROOT", os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "MW_FRAMEWORK")))
QGR = os.environ.get("MW_QG_ROOT", os.path.expanduser("~/QUANTUM_GRAVITY_WITH_MW"))
PY = os.environ.get("MW_PYTHON", "python3")
CAD = os.path.join(ROOT, "runs", "cad")


def _p(*a):
    return os.path.join(*a)


def _iface(key, label, source, priors, features="", icon="physics"):
    return {"key": key, "label": label, "source": source, "features": features, "icon": icon,
            "priors": [{"key": f"p{i}", "label": p[0], "equation": p[1], "kind": p[2] if len(p) > 2 else "law"}
                       for i, p in enumerate(priors)]}


MODELS = [
    {
        "id": "wind_turbine_cad", "kind": "cad", "module": "CAD + Fluid Flow (rotor aerodynamics)", "thumb": "turbine",
        "title": "Wind-turbine rotor: CAD + CCBlade + MW*",
        "file": "wind_turbine_cad.mwm",
        "summary": "One parametric blade drives everything: the build123d loft (STEP, drawing, rotating 3-D view), the NREL "
                   "CCBlade solver that makes the trusted data, and the MW* manifold that learns from it. The shape drawn is "
                   "the shape the solver ran on. Hidden truth: blade surface condition (drag x1 clean to x2 eroded).",
        "solver": "Data: NREL CCBlade (blade-element momentum, Apache-2.0), passes NREL's 5 MW reference test. CAD: build123d (Apache-2.0)",
        "interfaces": [
            _iface("cad", "Parametric CAD (build123d)", "mwcad.blade stations -> loft",
                   [("Same geometry", "stations, chords, twists, airfoils shared by CAD and solver"),
                    ("CAD validity gate", "every corner of the design box builds a valid solid", "bound")], icon="grid"),
            _iface("aero", "Rotor aerodynamics (CCBlade)", "blade-element momentum",
                   [("Blade element + momentum", "Cp = CT [eta (1 - a) - kappa cd_mult lambda]"),
                    ("Betz limit", "Cp <= 16/27", "bound")], icon="fan"),
        ],
        "couplings": [{"key": "shape", "label": "Shape drawn = shape tested",
                       "equation": "design -> {STEP, drawing, CCBlade stations} from one function", "kind": "coupling"}],
        "manifold": {"latent_dim": 6, "features": "lam_d, c_scale, p_exp, tsr_ratio, cd_mult, Cp, CT", "mesh": "none: the manifold replaces it"},
        "studies": [
            {"id": "viewer", "label": "Study 1: rotating 3-D rotor viewer (CAD meshes embedded)", "eta": "~10 s",
             "cmd": [PY, "-m", "mwcad.studies", "turbine-viewer"], "cwd": ROOT},
            {"id": "cad", "label": "Study 2: CAD (STEP, STL) + A3 drawing + CAD gate over the design box", "eta": "~40 s",
             "cmd": [PY, "-m", "mwcad.studies", "turbine-cad"], "cwd": ROOT},
            {"id": "data", "label": "Study 3: CCBlade data (400 solves) -> solver model 'Wind rotor (CCBlade data)'", "eta": "~15 s",
             "cmd": [PY, "-m", "mwcad.studies", "turbine-data", "400"], "cwd": ROOT},
            {"id": "build", "label": "Study 4: build the MW* manifold on the CCBlade data (with / without priors)", "eta": "~2 min",
             "cmd": [PY, "-m", "mwmp.user_models", "build", "u_wind_rotor_ccblade_data"], "cwd": ROOT, "env": {"MW_DEVICE": "cpu"}},
            {"id": "search", "label": "Study 5: MW* search 2,000 designs -> top 5 on CCBlade -> winner CAD, drawing, 3-D viewer", "eta": "~40 s",
             "cmd": [PY, "-m", "mwcad.wind_pipeline"], "cwd": ROOT, "env": {"MW_DEVICE": "cpu"}},
            {"id": "all", "label": "Everything: run_wind_turbine.sh (tests, data, train, search, CAD, viewers)", "eta": "~4 min",
             "cmd": ["bash", "run_wind_turbine.sh", "--no-show"], "cwd": ROOT},
            {"id": "tests", "label": "Known-truth tests: CCBlade vs NREL 5 MW reference, Cp at NREL design, CAD gate", "eta": "~30 s",
             "cmd": [PY, "tests/test_case_wind_turbine.py"], "cwd": ROOT},
        ],
        "results": [{"type": "html", "label": "3-D viewer: the MW* winner (searched, checked on CCBlade)", "path": _p(CAD, "wind_turbine", "winner_viewer.html")},
                    {"type": "image", "label": "A3 drawing: the MW* winner", "path": _p(CAD, "wind_turbine", "winner_blade_GA.png")},
                    {"type": "json", "label": "MW* search + CCBlade check (top 5)", "path": _p(CAD, "wind_turbine", "search.json")},
                    {"type": "html", "label": "3-D viewer: NREL-like reference rotor", "path": _p(CAD, "wind_turbine", "turbine_viewer.html")},
                    {"type": "image", "label": "A3 drawing (blade GA)", "path": _p(CAD, "wind_turbine", "blade_GA.png")},
                    {"type": "image", "label": "Rotor (CAD render)", "path": _p(CAD, "wind_turbine", "rotor_iso.png")},
                    {"type": "json", "label": "CAD + gate summary", "path": _p(CAD, "wind_turbine", "summary.json")},
                    {"type": "text", "label": "CCBlade data (CSV)", "path": _p(CAD, "wind_turbine", "ccblade_data.csv")},
                    {"type": "json", "label": "MW* build on CCBlade data", "path": _p(ROOT, "models", "user", "u_wind_rotor_ccblade_data", "results.json")}],
        "headline": [["CCBlade vs NREL 5 MW reference", "passes"], ["Cp at NREL-like design (clean / x2 drag)", "0.459 / 0.424"],
                     ["Energy lost to erosion (x2 drag)", "7.7 %"], ["CAD gate", "every design in the box builds"],
                     ["MW* on 400 CCBlade solves, held out", "Cp 2.4 %, CT 0.7 % of range"],
                     ["MW* winner vs CCBlade (top 5)", "within 0.7 % on Cp"],
                     ["Winner vs reference blade, Cp at x1.5 drag", "0.466 vs 0.442 (+5.4 %), CT 0.80 vs 0.68"]],
    },
    {
        "id": "ev_pack_cad", "kind": "cad", "module": "CAD + Battery (pack design)", "thumb": "pack",
        "title": "EV battery pack: CAD + PyBaMM-trained cell model + MW*",
        "file": "ev_pack_cad.mwm",
        "summary": "The pack design MW* ranked #1 (E5: 96S1P, 100 Ah LFP, liquid cooling, DC capped at 25 kW), drawn as one "
                   "parametric layout: STEP, A3 drawing and a 3-D page you can explode, open, trace the current path and colour "
                   "by a year-2 BMS log. Cell n in the CAD = series group n = CVn in the BMS log.",
        "solver": "Data: PyBaMM (DFN + SEI ageing) trains the MW* cell model; 1,000 paired packs per design. CAD: build123d (Apache-2.0)",
        "interfaces": [
            _iface("layout", "Pack layout (build123d)", "mwcad.pack.layout",
                   [("No overlaps, tray fit, lid clearance", "every layout in the box passes check()", "bound"),
                    ("Series path", "cell 1 -> cell S, HV- and HV+ at the front bay")], icon="grid"),
            _iface("life", "Cell ageing (PyBaMM-trained MW* model)", "PyBaMM DFN + SEI",
                   [("Fade law", "SoH falls with throughput, C-rate, DoD and temperature, never rises", "bound")], icon="battery"),
        ],
        "couplings": [{"key": "cells", "label": "Cell n = series group n = CVn",
                       "equation": "a BMS log lands on the right cell of the CAD", "kind": "coupling"}],
        "manifold": {"latent_dim": "cell ageing manifold", "mesh": "none"},
        "studies": [
            {"id": "viewer", "label": "Study 1: 3-D pack viewer (all scored designs embedded)", "eta": "~15 s",
             "cmd": [PY, "-m", "mwcad.studies", "pack-viewer"], "cwd": ROOT},
            {"id": "cad", "label": "Study 2: CAD (STEP) + A3 drawing + CAD gate (20 layouts)", "eta": "~1 min",
             "cmd": [PY, "-m", "mwcad.studies", "pack-cad"], "cwd": ROOT},
            {"id": "tests", "label": "Tests: gate, series order, module joints, HV ends", "eta": "~20 s",
             "cmd": [PY, "tests/test_case_ev_pack.py"], "cwd": ROOT},
        ],
        "results": [{"type": "html", "label": "3-D viewer: EV pack (explode, lid, current path)", "path": _p(CAD, "ev_pack", "ev_pack_viewer.html")},
                    {"type": "image", "label": "A3 drawing (pack GA)", "path": _p(CAD, "ev_pack", "pack_GA.png")},
                    {"type": "image", "label": "Pack, lid off (CAD render)", "path": _p(CAD, "ev_pack", "pack_iso.png")},
                    {"type": "json", "label": "CAD + gate summary", "path": _p(CAD, "ev_pack", "summary.json")}],
        "headline": [["Design E5", "96S1P, 30.72 kWh, 307.2 V, liquid, DC 25 kW"], ["Envelope", "1105 x 622 x 267 mm"],
                     ["SoH at warranty, typical / worst 1 in 10", "87.5 % / 82.0 %"], ["Packs below 70 % (claims)", "0.0 %"],
                     ["CAD gate", "20 / 20 layouts valid"]],
    },
    {
        "id": "battery_et", "kind": "native", "module": "Battery & Heat Transfer", "thumb": "battery",
        "title": "Electro-thermal Li-ion cell",
        "file": "battery_electrothermal.mwm",
        "summary": "Two physics (electrochemistry, heat) and one coupling law (Bernardi energy balance) written as "
                   "priors on ONE joint manifold. Trusted data from PyBaMM's coupled SPMe + lumped thermal solver.",
        "solver": "PyBaMM 25.10 SPMe + lumped thermal, Chen2020 (LG M50 21700, 5 Ah)",
        "interfaces": None,                    # filled live from mwmp.physics.battery_et.interfaces()
        "manifold": {"latent_dim": 4, "hidden": 128, "epochs": 800, "features": 33, "mesh": "none: the manifold replaces it"},
        "studies": [
            {"id": "full", "label": "Study 1: generate + train + evaluate (300 train / 100 held-out)", "eta": "~2 min",
             "cmd": [PY, "-m", "mwmp.physics.battery_et"], "cwd": ROOT, "env": {"MW_DEVICE": "cpu"}},
            {"id": "small40", "label": "Study 2: small data (40 PyBaMM solves)", "eta": "~2 min",
             "cmd": [PY, "-m", "mwmp.physics.battery_et", "--n-train", "40", "--epochs", "2000", "--tag", "_small40"],
             "cwd": ROOT, "env": {"MW_DEVICE": "cpu"}},
            {"id": "regenerate", "label": "Re-run PyBaMM (400 coupled solves) then Study 1", "eta": "~4 min",
             "cmd": [PY, "-m", "mwmp.physics.battery_et", "--regenerate"], "cwd": ROOT, "env": {"MW_DEVICE": "cpu"}},
        ],
        "sweep": True, "compile": True,
        "results": [{"type": "json", "label": "Study 1 results", "path": _p(ROOT, "runs/battery_et/results.json")},
                    {"type": "json", "label": "Study 2 results (40 solves)", "path": _p(ROOT, "runs/battery_et/results_small40.json")},
                    {"type": "text", "label": "Study 1 log", "path": _p(ROOT, "runs/battery_et/study.log")}],
        "live": True,
    },
    {
        "id": "quantum_gravity", "kind": "module", "module": "Gravitation & Quantum", "thumb": "gravity",
        "title": "GR + QM on one manifold",
        "file": "quantum_gravity_v5.mwm",
        "summary": "The purest MW multiphysics: general relativity and quantum mechanics, six regimes, one 20-D manifold, "
                   "each theory's constraints as priors, no coupling of operators. Field equations read back off the manifold.",
        "solver": "Known GR and QM relations in Planck units (Mode 1); copied as-is from QUANTUM_GRAVITY_WITH_MW/Nov-2026_tests",
        "interfaces": [
            _iface("gr", "General relativity", "analytic GR relations",
                   [("Einstein trace", "R = -κ T"), ("Weak energy", "T_ab u^a u^b >= 0", "bound"),
                    ("Signature", "(-,+,+,+)", "bound")], icon="orbit"),
            _iface("qm", "Quantum mechanics", "analytic QM relations",
                   [("Wave-packet norm", "∫|ψ|² = 1"), ("Uncertainty", "Δx Δt >= l_P²", "bound"),
                    ("Discreteness events", "Student-t(ν = 0.8)")], icon="wave"),
        ],
        "couplings": [{"key": "joint", "label": "Joint density, no operator coupling",
                       "equation": "p(x_GR, x_QM) = ∫ p(x_GR, x_QM | z) p(z) dz", "kind": "coupling"},
                      {"key": "fibre", "label": "Quantum phase as a fibre over the gravity manifold",
                       "equation": "A = Im(ψ* dψ)/|ψ|²  (flat, F = 0 to 1e-16)", "kind": "coupling"}],
        "manifold": {"latent_dim": 20, "hidden": "384-256-192", "epochs": 150, "features": 30, "mesh": "none"},
        "studies": [
            {"id": "exact_geometry", "label": "Exact geometry: Einstein-form field equation off the manifold", "eta": "~8 min CPU",
             "cmd": [PY, "mw_exact_geometry.py"], "cwd": _p(M, "quantum_gravity/EXPLORATORY_PHYSICS/code")},
            {"id": "experiments", "label": "Experiments A / B / D (priors, no priors, shuffled)", "eta": "~40 min (GPU helps)",
             "cmd": [PY, "qg_v5_experiments.py"], "cwd": _p(M, "quantum_gravity/code")},
        ],
        "results": [{"type": "json", "label": "Experiments A/B/D", "path": _p(M, "quantum_gravity/results/results.json")},
                    {"type": "image", "label": "Figure v5", "path": _p(M, "quantum_gravity/results/fig_v5.png")},
                    {"type": "text", "label": "README", "path": _p(M, "quantum_gravity/README.md")}],
        "headline": [["Einstein trace residual", "1.3%"], ["Hawking slope (exact -1)", "-0.93"],
                     ["Hawking R², priors vs none", "0.83 vs 0.42"], ["Shuffled joint: Einstein", "59.6%"],
                     ["Gauss check / Bianchi", "1.2e-8 / 7.6e-13"]],
    },
    {
        "id": "na_ion_dft", "kind": "module", "module": "Electronic Structure (DFT)", "thumb": "molecule",
        "title": "High-entropy Na-ion cathode sites",
        "file": "na_he_cathode.mwm",
        "summary": "PySCF DFT is the vertical solver; MW learns Na+ site affinity with calibrated error bars, screens 20,000 "
                   "configurations in 0.13 s and queues the next DFT batch. Open hook: periodic DFT, voltage and MD are next.",
        "solver": "PySCF 2.13 (PBE / def2-SVP) on Na+ / oxo-hydroxo clusters of Ti, Zr, V, Nb, Mo",
        "interfaces": [
            _iface("dft", "Electronic structure", "PySCF Kohn-Sham DFT",
                   [("Closed-form law manifold", "E_bind ≈ f(charge environment, metal)"),
                    ("Redox indicator", "LUMO level law")], icon="molecule"),
            _iface("env", "High-entropy environment", "random point-charge disorder",
                   [("Domain of trust", "flag configs outside training domain", "bound")], icon="grid"),
        ],
        "couplings": [{"key": "al", "label": "Active learning loop", "equation": "most uncertain -> next DFT batch", "kind": "coupling"}],
        "manifold": {"latent_dim": "ensemble", "features": "cluster descriptors", "mesh": "none"},
        "studies": [
            {"id": "cached", "label": "Demo from cached DFT labels (no live DFT, quick)", "eta": "~1 min",
             "cmd": [PY, "run_demo.py", "--live", "0", "--quick"], "cwd": _p(M, "na_ion_dft")},
            {"id": "live", "label": "Full demo with 3 live PySCF DFT jobs (blind test)", "eta": "~5 min",
             "cmd": [PY, "run_demo.py"], "cwd": _p(M, "na_ion_dft")},
        ],
        "results": [{"type": "image", "label": "Demo figure", "path": _p(M, "na_ion_dft/demo_output.png")},
                    {"type": "text", "label": "Recorded run", "path": _p(M, "na_ion_dft/SAMPLE_OUTPUT_run_demo.txt")},
                    {"type": "text", "label": "Scope and gaps", "path": _p(M, "na_ion_dft/README_NA_ION.md")}],
        "headline": [["Na+ affinity error, 37 held-out DFT labels", "0.243 eV (avg baseline 0.854)"],
                     ["Error-bar coverage (target 95%)", "97%"], ["Screen 20,000 configs", "0.13 s vs ~427 CPU-h DFT"],
                     ["Chemical accuracy", "0.043 eV: not there yet (open hook)"]],
    },
    {
        "id": "quantum_sparse", "kind": "module", "module": "Quantum (sparse Hilbert space)", "thumb": "qubits",
        "title": "Sparse Hilbert space: fibre-bundle chains",
        "file": "mwqc.mwm",
        "summary": "One Bloch-sphere terrain per qubit, joined by a fibre bundle (an MPS). Memory follows entanglement, not "
                   "2^n. 1000-qubit QFT in 32 kB, 100-spin ground states, a Kohn-Sham surrogate at 36.8 meV.",
        "solver": "mwqc (copied from Quantum_Compute_MW), checked against exact answers",
        "interfaces": [
            _iface("bloch", "Qubit fibres (Bloch spheres)", "mwqc BlochState", [("Unit norm", "|ψ| = 1")], icon="sphere"),
            _iface("chain", "Base chain (bond dimension χ)", "mwqc MPSState",
                   [("Truncation tracked", "discarded weight -> fidelity estimate", "bound")], icon="chain"),
        ],
        "couplings": [{"key": "fibre", "label": "Fibre-bundle connection", "equation": "qubit k conditioned on qubits < k, link width χ",
                       "kind": "coupling"}],
        "manifold": {"latent_dim": "χ per bond", "mesh": "none"},
        "studies": [
            {"id": "quickstart", "label": "Quickstart: GHZ(300), 64-qubit QFT", "eta": "seconds",
             "cmd": [PY, "examples/quickstart.py"], "cwd": _p(M, "quantum_sparse")},
            {"id": "fibre", "label": "Learned fibre-bundle chain (QFT to 512 qubits)", "eta": "~1 min",
             "cmd": [PY, "examples/fibre_bundle_chain/qft_fibre_chain_On.py", "--epochs", "200"], "cwd": _p(M, "quantum_sparse")},
            {"id": "ks", "label": "Kohn-Sham DFT surrogate (quick)", "eta": "~2 min",
             "cmd": [PY, "usecases/kohn_sham/ks_surrogate.py", "--quick"], "cwd": _p(M, "quantum_sparse")},
            {"id": "quench", "label": "100-spin quench dynamics (quick)", "eta": "~30 s",
             "cmd": [PY, "usecases/many_body/uc1_quench_dynamics.py", "--quick"], "cwd": _p(M, "quantum_sparse")},
        ],
        "results": [{"type": "text", "label": "Use cases", "path": _p(M, "quantum_sparse/USE_CASES.md")}],
        "headline": [["1000-qubit QFT", "2.7e-15 rad in 32 kB"], ["100-spin critical Ising", "error 8.9e-6"],
                     ["Kohn-Sham surrogate", "36.8 meV, 0.2 ms vs ~40 s DFT"]],
    },
    {
        "id": "wind_turbine", "kind": "external", "module": "Fluid Flow (aerodynamics)", "thumb": "turbine",
        "title": "Wind-turbine rotor with the Betz limit",
        "file": "turbine.mwm",
        "summary": "The five-step recipe end to end: solver runs teach the manifold, one law (Betz) becomes one prior.",
        "solver": "Cp(λ, pitch) rotor-power model (swap in BEM or CFD runs)",
        "interfaces": [_iface("aero", "Rotor aerodynamics", "Cp(λ, β) power model",
                              [("Betz limit", "P <= 16/27 · ½ρAv³", "bound")], icon="fan")],
        "studies": [{"id": "run", "label": "Train with and without the Betz prior", "eta": "~35 s",
                     "cmd": [PY, "turbine_mw.py"], "cwd": _p(GEO, "WIND_TURBINE_EXAMPLE")}],
        "results": [{"type": "text", "label": "Recorded output", "path": _p(GEO, "WIND_TURBINE_EXAMPLE/example_output.txt")}],
        "headline": [["Betz violations, random settings", "0.36% -> 0.00%"], ["Power error, unseen", "0.026 MW"],
                     ["Time per answer", "~1 µs"]],
    },
    {
        "id": "ns_validator", "kind": "external", "module": "CFD", "thumb": "flow",
        "title": "Navier-Stokes solver validator",
        "file": "ns_validator.mwm",
        "summary": "MW distance rises with a coarse solver's error and names the cause (numerical viscosity).",
        "solver": "Finite-difference Navier-Stokes runs (MW_Framework example 06)",
        "interfaces": [_iface("ns", "Incompressible flow", "FD solver", [("Incompressibility", "∂u/∂x + ∂v/∂y = 0"),
                                                                        ("Vorticity definition", "ω = ∂v/∂x - ∂u/∂y"),
                                                                        ("Energy ceiling", "u² + v² <= E_max", "bound")], icon="flow")],
        "studies": [{"id": "run", "label": "Validate coarse vs fine solvers", "eta": "~1 min",
                     "cmd": [PY, "examples/06_navier_stokes_validator.py"], "cwd": FWK, "env": {"MW_DEVICE": "cpu"}},
                    {"id": "algebra", "label": "Manifold algebra: product, fibre, glue", "eta": "~1 min",
                     "cmd": [PY, "examples/04_manifold_algebra.py"], "cwd": FWK, "env": {"MW_DEVICE": "cpu"}}],
        "results": [{"type": "image", "label": "Validator", "path": _p(FWK, "examples/outputs/06_ns_validator.png")},
                    {"type": "image", "label": "Manifold algebra", "path": _p(FWK, "examples/outputs/04_algebra_breakdown.png")}],
        "headline": [["Distance vs coarse-solver error", "1.0x -> 5x+"], ["Cause named", "numerical viscosity"]],
    },
    {
        "id": "kerr", "kind": "external", "module": "Gravitation", "thumb": "blackhole",
        "title": "Kerr black holes, spin family",
        "file": "kerr_v3.mwm",
        "summary": "One manifold for spins 0 to 0.95, checked against the exact Kerr metric: ISCO within 0.12%, "
                   "waveform mismatch <= 5e-5.",
        "solver": "Analytic Kerr metric as the prior (Mode 1)",
        "interfaces": [_iface("kerr", "Kerr geometry", "exact Kerr metric", [("Metric", "g_ab(r, θ; a)")], icon="orbit")],
        "studies": [{"id": "eval", "label": "Evaluate committed model over 39 spins", "eta": "~15 s",
                     "cmd": [PY, "kerr_v3_spin.py", "eval"], "cwd": _p(QGR, "KERR_SPACETIME/v3_spin_family")}],
        "results": [{"type": "image", "label": "Spin family", "path": _p(QGR, "KERR_SPACETIME/v3_spin_family/results/fig_spin_family.png")},
                    {"type": "json", "label": "Spin family", "path": _p(QGR, "KERR_SPACETIME/v3_spin_family/results/spin_family.json")}],
        "headline": [["ISCO over 39 spins", "max 0.117%"], ["Training", "72 min laptop CPU"], ["Per template", "0.16 s"]],
    },
]


def _native_interfaces(mid: str):
    if mid == "battery_et":
        from .physics.battery_et import interfaces
        ifs, coup = interfaces()
        return [i.describe() for i in ifs], [c.describe() for c in coup]
    return None, None


def get(mid: str) -> dict | None:
    if mid.startswith("u_"):
        from . import user_models as U
        if mid not in U.list_ids():
            return None
    for m in (MODELS if not mid.startswith("u_") else [user_entry(mid)]):
        if m["id"] == mid:
            out = json.loads(json.dumps(m))
            if m["kind"] == "native":
                out["interfaces"], out["couplings"] = _native_interfaces(mid)
            for r in out.get("results", []):
                r["exists"] = os.path.exists(r["path"])
                r["mtime"] = os.path.getmtime(r["path"]) if r["exists"] else None
            for s in out.get("studies", []):
                s["available"] = os.path.isdir(s["cwd"])
                s["command"] = " ".join(os.path.basename(c) if i == 0 else c for i, c in enumerate(s["cmd"]))
            return out
    return None


def allowed_roots() -> list:
    return [ROOT, GEO, FWK, QGR]


# ── user models (Import trusted data -> Add Physics -> priors -> Build) ──────

def user_entry(mid: str) -> dict:
    from . import user_models as U
    s = U.load(mid)
    res = U.path(mid, "results.json")
    return {
        "id": mid, "kind": "user", "module": "User model (imported data)", "thumb": "user", "title": s["title"],
        "file": f"{mid}.mwm", "user": True,
        "summary": f"{s['n_rows']} imported rows · dials: {', '.join(s['dials'])} · outputs: {', '.join(s['outputs'])}",
        "solver": "Imported trusted data (data.csv)", "dials": s["dials"], "outputs": s["outputs"], "ranges": s["ranges"],
        "bounds": {d: s["ranges"][d] for d in s["dials"]},
        "interfaces": [{**i, "priors": i["priors"]} for i in s["interfaces"]], "couplings": s["couplings"],
        "manifold": s["manifold"],
        "studies": [{"id": "build", "label": "Build the manifold (train with and without priors, held-out test)",
                     "eta": "~1-3 min", "cmd": [PY, "-m", "mwmp.user_models", "build", mid], "cwd": ROOT,
                     "env": {"MW_DEVICE": "cpu"}}],
        "results": [{"type": "json", "label": "Build results", "path": res}],
        "trained": os.path.exists(U.path(mid, "model.pt")), "sweep": True, "compile": True,
    }


def all_models() -> list:
    from . import user_models as U
    return MODELS + [user_entry(m) for m in U.list_ids()]


def _get_static(mid):
    return next((m for m in MODELS if m["id"] == mid), None)
