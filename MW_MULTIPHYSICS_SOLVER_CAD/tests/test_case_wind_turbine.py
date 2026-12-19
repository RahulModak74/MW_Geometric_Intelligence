"""Known-truth checks for the wind-turbine case (run: python3 tests/test_case_wind_turbine.py).
1. CCBlade vs NREL's 5 MW reference (upstream test, FAST outputs).  2. Parametric blade at NREL 5 MW settings gives
the published design Cp ~0.48 at TSR 7.55.  3. Law constant KAPPA matches the airfoil files.  4. CAD gate on the box."""
import json, subprocess, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "cases" / "wind_turbine")]
import numpy as np
from mwcad import blade, gate
import solver, priors

up = subprocess.run([sys.executable, "ccblade_upstream_test.py"], cwd=ROOT / "tests", capture_output=True, text=True)
assert "OK" in up.stderr, up.stderr[-500:]
print("1. CCBlade NREL 5 MW reference test: OK")
d = dict(lam_d=7.55, c_scale=0.62, p_exp=0.85, tsr_ratio=1.0)
r = solver.simulate(d, {"cd_mult": 1.0})
assert 0.44 < r["Cp"] < 0.50, r
print(f"2. NREL-5MW-like blade: Cp {r['Cp']:.4f}, CT {r['CT']:.4f}")
k = blade.drag_weight()
assert abs(k - priors.KAPPA) < 1e-5, (k, priors.KAPPA)
print(f"3. KAPPA from airfoil files {k:.6f} == priors {priors.KAPPA}")
g = gate.run(json.load(open(ROOT / "cases/wind_turbine/cad_box.json")), n_random=8)
assert g["pass"], g["fails"]
print(f"4. CAD gate: {g['n'] - g['failed']}/{g['n']} designs build ({g['seconds']} s)")
