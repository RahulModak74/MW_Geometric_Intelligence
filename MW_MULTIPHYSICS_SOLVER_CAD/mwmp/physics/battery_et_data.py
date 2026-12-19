"""Trusted-data generator for the electro-thermal battery: PyBaMM SPMe + lumped thermal (Chen2020, LG M50 21700, 5 Ah).

Each run: constant-current discharge to 70 % depth of discharge.
Inputs  (the dials):  C-rate in [0.5, 2], ambient T in [0, 45] degC, heat-transfer coefficient h in [5, 50] W/m2K.
Outputs (the field):  terminal voltage V and cell temperature T at 15 equally spaced depths of discharge 0..0.7.
PyBaMM couples the two physics by solving them together (the 'rectangle' route); MW learns the joint surface once.
"""
from __future__ import annotations
import os, time, json
import numpy as np

N_PTS = 15
DOD = np.linspace(0.0, 0.7, N_PTS)
BOUNDS = {"C_rate": (0.5, 2.0), "T_amb": (0.0, 45.0), "h": (5.0, 50.0)}
INPUTS = list(BOUNDS)
V_NAMES = [f"V{k:02d}" for k in range(N_PTS)]
T_NAMES = [f"T{k:02d}" for k in range(N_PTS)]
FEATURES = INPUTS + V_NAMES + T_NAMES
PARAM_SET = "Chen2020"


def _pybamm():
    import pybamm
    pybamm.set_logging_level("ERROR")
    return pybamm


def solve_one(c_rate: float, t_amb: float, h: float) -> dict:
    """One coupled electro-thermal solve. Returns V, T on the DoD grid plus wall time."""
    pybamm = _pybamm()
    t0 = time.perf_counter()
    p = pybamm.ParameterValues(PARAM_SET)
    cap = p["Nominal cell capacity [A.h]"]
    p.update({"Ambient temperature [K]": 273.15 + t_amb, "Initial temperature [K]": 273.15 + t_amb,
              "Total heat transfer coefficient [W.m-2.K-1]": h, "Current function [A]": c_rate * cap})
    model = pybamm.lithium_ion.SPMe(options={"thermal": "lumped"})
    t_end = 0.7 * 3600.0 / c_rate
    sol = pybamm.Simulation(model, parameter_values=p).solve([0, t_end], t_interp=DOD / 0.7 * t_end)
    V = np.asarray(sol["Voltage [V]"].entries, dtype=float)
    T = np.asarray(sol["X-averaged cell temperature [K]"].entries, dtype=float) - 273.15
    ok = len(V) == N_PTS
    return {"C_rate": c_rate, "T_amb": t_amb, "h": h, "ok": bool(ok),
            "V": V.tolist() if ok else None, "T": T.tolist() if ok else None,
            "sec": time.perf_counter() - t0}


def _worker(args):
    try:
        return solve_one(*args)
    except Exception as e:  # solver failure is data, not a crash
        return {"C_rate": args[0], "T_amb": args[1], "h": args[2], "ok": False, "err": str(e)[:200]}


def lhs(n: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    cols = []
    for lo, hi in BOUNDS.values():
        u = (rng.permutation(n) + rng.random(n)) / n
        cols.append(lo + u * (hi - lo))
    return np.stack(cols, 1)


def generate(n: int = 400, seed: int = 0, workers: int = 8, out: str | None = None, log=print) -> np.ndarray:
    import multiprocessing as mp
    X = lhs(n, seed)
    log(f"PyBaMM {PARAM_SET} SPMe + lumped thermal: {n} coupled solves on {workers} processes")
    t0 = time.time()
    rows, secs = [], []
    with mp.get_context("spawn").Pool(workers) as pool:
        for i, r in enumerate(pool.imap(_worker, [tuple(x) for x in X])):
            if r["ok"]:
                rows.append([r["C_rate"], r["T_amb"], r["h"], *r["V"], *r["T"]]); secs.append(r["sec"])
            if (i + 1) % 50 == 0:
                log(f"  {i + 1}/{n} solves  ({time.time() - t0:.0f} s)")
    D = np.asarray(rows, dtype=np.float64)
    log(f"  {len(D)}/{n} converged; median solver time {np.median(secs):.2f} s per run (one process)")
    if out:
        os.makedirs(os.path.dirname(out), exist_ok=True)
        np.savez(out, data=D, features=np.array(FEATURES), dod=DOD, solver_sec=np.array(secs), param_set=PARAM_SET)
    return D


def ocv_curve() -> np.ndarray:
    """Near-equilibrium voltage on the DoD grid (C/20 at 25 degC), used by the electro-thermal coupling law."""
    r = solve_one(0.05, 25.0, 10.0)
    return np.asarray(r["V"])


def thermal_constants() -> dict:
    """Lumped heat capacity [J/K] and cooling area [m2] exactly as PyBaMM's lumped model uses them."""
    pybamm = _pybamm()
    p = pybamm.ParameterValues(PARAM_SET)
    return {"cooling_area_m2": float(p["Cell cooling surface area [m2]"]),
            "cell_volume_m3": float(p["Cell volume [m3]"]),
            "capacity_Ah": float(p["Nominal cell capacity [A.h]"])}


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(); ap.add_argument("--n", type=int, default=400); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=os.path.join(os.path.dirname(__file__), "..", "..", "runs", "battery_et", "data.npz"))
    a = ap.parse_args()
    generate(a.n, a.seed, out=os.path.abspath(a.out))
    print(json.dumps(thermal_constants()))
