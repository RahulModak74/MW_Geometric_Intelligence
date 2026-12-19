"""
Parameter Sweep study, in COMSOL's form: pick one or two dials, give start / stop / number of values, fix the rest,
Compute. Every case is a read of the trained manifold (no solve). Output follows the export.csv contract
(one row per case) and, for curve models, curves.csv in long form.
"""
from __future__ import annotations

import csv
import io
import json
import os
import time

import numpy as np

from .readers import get_reader

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def sweep_dir(mid: str) -> str:
    d = os.path.join(ROOT, "runs", "sweeps", mid)
    os.makedirs(d, exist_ok=True)
    return d


def run(mid: str, params: list, fixed: dict, refine: bool = True, verify: int = 0) -> dict:
    r = get_reader(mid)
    if r is None:
        raise RuntimeError("no trained manifold yet: run the model's build study first")
    if not 1 <= len(params) <= 2:
        raise ValueError("sweep one or two parameters")
    names = [p["name"] for p in params]
    if any(n not in r.dials for n in names):
        raise ValueError(f"sweep parameters must be dials: {r.dials}")
    grids = [np.linspace(float(p["start"]), float(p["stop"]), int(min(max(p["n"], 2), 200))) for p in params]
    mesh = np.meshgrid(*grids, indexing="ij")
    n = mesh[0].size
    if n > 10000:
        raise ValueError("at most 10,000 cases per sweep")
    D = np.zeros((n, len(r.dials)))
    for i, d in enumerate(r.dials):
        if d in names:
            D[:, i] = mesh[names.index(d)].ravel()
        else:
            lo, hi = r.bounds[d]
            D[:, i] = float(fixed.get(d, (lo + hi) / 2))
    t0 = time.perf_counter()
    out = r.read(D, refine=refine)
    wall = time.perf_counter() - t0
    sid = time.strftime("sweep_%Y%m%d_%H%M%S")
    ts = time.strftime("%Y-%m-%dT%H:%M:%S")
    res_cols = [k.replace(".", "_") for k in out["residuals"]]
    rows = []
    for k in range(n):
        row = {"model_id": mid, "model_version": r.version, "study_id": sid, "case_id": f"{sid}_{k:05d}", "split": "sweep",
               "timestamp": ts}
        row.update({d: float(D[k, i]) for i, d in enumerate(r.dials)})
        row.update({s: float(v[k]) for s, v in out["scalars"].items()})
        row["mw_distance"] = float(out["mw_distance"][k]); row["alert_level"] = str(out["alert_level"][k])
        row.update({"res_" + c: float(out["residuals"][key][k]) for c, key in zip(res_cols, out["residuals"])})
        row["failed_prior"] = out["failed_prior"][k]
        row["solver_value"] = ""
        row["open_in_mw"] = f"/?model={mid}&case={row['case_id']}"
        rows.append(row)
    # optional: verify a few cases with the vertical solver (battery_et: PyBaMM)
    verified = []
    if verify and mid == "battery_et":
        from .physics import battery_et as B
        pick = np.linspace(0, n - 1, min(verify, n)).astype(int)
        for k in pick:
            v = B.verify(*D[k])
            if v["ok"]:
                rows[k]["solver_value"] = json.dumps({"V_end_V": v["V"][-1], "T_max_C": max(v["T"])})
                verified.append({"case_id": rows[k]["case_id"], "V_end_mw": rows[k]["V_end_V"], "V_end_solver": v["V"][-1],
                                 "T_max_mw": rows[k]["T_max_C"], "T_max_solver": max(v["T"]), "solver_s": v["sec"]})
    d = sweep_dir(mid)
    cols = list(rows[0])
    with open(os.path.join(d, f"{sid}.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols); w.writeheader(); w.writerows(rows)
    if r.curves:
        with open(os.path.join(d, f"{sid}_curves.csv"), "w", newline="") as f:
            w = csv.writer(f); w.writerow(["case_id", "x", "quantity", "value_mw", "value_solver"])
            for k in range(n):
                for q, cols_q in r.curves["groups"].items():
                    for xv, cn in zip(r.curves["x"], cols_q):
                        w.writerow([rows[k]["case_id"], round(xv, 4), q, round(float(out["P"][k, r.features.index(cn)]), 5), ""])
    summary = {"study_id": sid, "model_id": mid, "params": params, "fixed": {d: float(D[0, i]) for i, d in enumerate(r.dials) if d not in names},
               "n_cases": n, "seconds": wall, "ms_per_case": 1e3 * wall / n, "refine": refine,
               "grids": {nm: g.tolist() for nm, g in zip(names, grids)}, "scalar_names": list(out["scalars"]),
               "values": {s: v.reshape(mesh[0].shape).tolist() for s, v in out["scalars"].items()},
               "alert_counts": {a: int((out["alert_level"] == a).sum()) for a in np.unique(out["alert_level"])},
               "verified": verified, "csv": f"{sid}.csv", "curves_csv": f"{sid}_curves.csv" if r.curves else None}
    json.dump(summary, open(os.path.join(d, f"{sid}.json"), "w"))
    return summary


def latest(mid: str, kind: str = "csv") -> str | None:
    d = sweep_dir(mid)
    fs = sorted(f for f in os.listdir(d) if f.endswith("_curves.csv" if kind == "curves" else ".csv") and
                (kind == "curves" or not f.endswith("_curves.csv")))
    return os.path.join(d, fs[-1]) if fs else None
