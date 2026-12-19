"""
User models: Import trusted data -> Add Physics -> Add priors (equations) -> Build manifold -> read, sweep, compile.

A user model lives in models/user/<id>/:
    spec.json      title, dials (inputs), outputs, physics interfaces with equation priors, couplings, manifold settings
    data.csv       the imported trusted data (solver runs, COMSOL / Fluent exports, field logs), one row per case
    model.pt       trained joint manifold + query head (written by the Build study)
    results.json   held-out test of the build: A with priors vs B without, law violations, timing
"""
from __future__ import annotations

import json
import os
import re
import time
from typing import Dict, List

import numpy as np
import pandas as pd
import torch

from .equations import parse, residual_fn, EquationError
from .joint import Prior, PhysicsInterface

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
UDIR = os.path.join(ROOT, "models", "user")
ICONS = ["bolt", "flame", "flow", "wave", "orbit", "molecule", "grid", "fan", "sphere", "chain"]


def _slug(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", s.lower()).strip("_")[:40] or "model"


def path(mid: str, *f) -> str:
    if not re.fullmatch(r"u_[a-z0-9_]{1,50}", mid or ""):
        raise ValueError("bad model id")
    return os.path.join(UDIR, mid, *f)


def list_ids() -> List[str]:
    if not os.path.isdir(UDIR):
        return []
    return sorted(d for d in os.listdir(UDIR) if os.path.exists(os.path.join(UDIR, d, "spec.json")))


def load(mid: str) -> dict:
    return json.load(open(path(mid, "spec.json")))


def save(spec: dict) -> dict:
    spec["updated"] = time.strftime("%Y-%m-%d %H:%M:%S")
    os.makedirs(path(spec["id"]), exist_ok=True)
    json.dump(spec, open(path(spec["id"], "spec.json"), "w"), indent=1)
    return spec


def data(mid: str) -> pd.DataFrame:
    return pd.read_csv(path(mid, "data.csv"))


# ── create / import ─────────────────────────────────────────────────────────

def create(title: str, csv_text: str, dials: List[str], outputs: List[str]) -> dict:
    from io import StringIO
    df = pd.read_csv(StringIO(csv_text))
    cols = list(df.columns)
    bad = [c for c in dials + outputs if c not in cols]
    if bad:
        raise ValueError(f"columns not in the file: {bad}")
    if not dials or not outputs:
        raise ValueError("choose at least one dial (input) and one output")
    feats = dials + outputs
    if any(not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", c) for c in feats):
        raise ValueError("column names must be identifiers (letters, digits, underscore) so equations can use them")
    df = df[feats].apply(pd.to_numeric, errors="coerce").dropna()
    if len(df) < 30:
        raise ValueError(f"need at least 30 numeric rows, got {len(df)}")
    mid = "u_" + _slug(title)
    k = 2
    while os.path.exists(os.path.join(UDIR, mid)):
        mid = f"u_{_slug(title)}_{k}"; k += 1
    os.makedirs(path(mid), exist_ok=True)
    df.to_csv(path(mid, "data.csv"), index=False)
    spec = {"id": mid, "title": title, "created": time.strftime("%Y-%m-%d %H:%M:%S"), "dials": dials, "outputs": outputs,
            "n_rows": int(len(df)), "ranges": {c: [float(df[c].min()), float(df[c].max())] for c in feats},
            "interfaces": [], "couplings": [], "manifold": {"latent_dim": min(len(dials) + 1, 8), "hidden": 64, "epochs": 150}}
    return save(spec)


def delete(mid: str):
    import shutil
    shutil.rmtree(path(mid))


# ── physics and priors ──────────────────────────────────────────────────────

def add_interface(mid: str, label: str, features: List[str], source: str = "") -> dict:
    s = load(mid)
    feats = s["dials"] + s["outputs"]
    if not label.strip():
        raise ValueError("give the physics a name")
    if not features or any(f not in feats for f in features):
        raise ValueError("pick features from the model")
    key = _slug(label)
    while any(i["key"] == key for i in s["interfaces"]):
        key += "_2"
    s["interfaces"].append({"key": key, "label": label.strip(), "features": features, "source": source or "imported data",
                            "icon": ICONS[len(s["interfaces"]) % len(ICONS)], "priors": []})
    return save(s)


def check_equation(mid: str, equation: str) -> dict:
    """Parse the equation and measure it on the imported data: is it a law this data obeys, and at what tolerance?"""
    s = load(mid)
    feats = s["dials"] + s["outputs"]
    p = parse(equation, feats)
    df = data(mid)
    x = {c: torch.as_tensor(df[c].values, dtype=torch.float32) for c in feats}
    r = residual_fn(equation, feats)(x).abs().squeeze(-1).numpy()
    scale = float(np.median(np.abs(np.concatenate([df[c].values for c in p["names"]])))) if p["names"] else 1.0
    # MW_Framework rule of thumb: tolerance ~ the manifold's reconstruction noise (obs_sigma 0.05 x feature spread),
    # not the sensor noise; tighter makes the decoder trade fit for the law and both get worse
    spread = max([float(df[c].std()) for c in p["names"]] or [1.0])
    if p["op"] == "=":
        sug = float(max(np.percentile(r, 68), 0.05 * spread))
    else:
        sug = float(max(0.05 * spread, np.percentile(r, 95)))
    return {"op": p["op"], "uses": p["names"], "kind": "law" if p["op"] == "=" else "bound",
            "median_abs_residual": float(np.median(r)), "p95_abs_residual": float(np.percentile(r, 95)),
            "share_violating_on_data": float(np.mean(r > 3 * sug)), "suggested_tolerance": sug, "feature_scale": scale}


def add_prior(mid: str, target: str, label: str, equation: str, tolerance: float | None, why: str = "") -> dict:
    s = load(mid)
    chk = check_equation(mid, equation)
    tol = float(tolerance) if tolerance not in (None, "", 0) else chk["suggested_tolerance"]
    if tol <= 0:
        raise ValueError("tolerance must be positive")
    pr = {"key": _slug(label or equation)[:30] or "law", "label": label.strip() or equation, "equation": equation.strip(),
          "tolerance": tol, "why": why, "kind": "coupling" if target == "coupling" else chk["kind"], "enabled": True,
          "uses": chk["uses"]}
    if target == "coupling":
        lst = s["couplings"]
    else:
        it = next((i for i in s["interfaces"] if i["key"] == target), None)
        if it is None:
            raise ValueError("no such physics interface")
        lst = it["priors"]
    while any(p["key"] == pr["key"] for p in lst):
        pr["key"] += "_2"
    lst.append(pr)
    return save(s)


def edit_prior(mid: str, target: str, key: str, enabled: bool | None = None, delete_it: bool = False) -> dict:
    s = load(mid)
    lst = s["couplings"] if target == "coupling" else next(i for i in s["interfaces"] if i["key"] == target)["priors"]
    if delete_it:
        lst[:] = [p for p in lst if p["key"] != key]
    else:
        for p in lst:
            if p["key"] == key and enabled is not None:
                p["enabled"] = bool(enabled)
    return save(s)


def delete_interface(mid: str, key: str) -> dict:
    s = load(mid)
    s["interfaces"] = [i for i in s["interfaces"] if i["key"] != key]
    return save(s)


def set_manifold(mid: str, latent_dim: int, epochs: int, hidden: int) -> dict:
    s = load(mid)
    s["manifold"] = {"latent_dim": int(min(max(latent_dim, 1), 32)), "epochs": int(min(max(epochs, 20), 5000)),
                     "hidden": int(min(max(hidden, 16), 512))}
    return save(s)


def build_priors(s: dict):
    feats = s["dials"] + s["outputs"]
    mk = lambda p: Prior(p["key"], p["label"], p["equation"], residual_fn(p["equation"], feats), p["tolerance"], "",
                         p.get("why", ""), p["kind"], p.get("enabled", True))
    ifs = [PhysicsInterface(i["key"], i["label"], i["features"], [mk(p) for p in i["priors"]], "", i.get("source", ""),
                            i.get("icon", "physics")) for i in s["interfaces"]]
    return ifs, [mk(p) for p in s["couplings"]]


# ── build study (run as a subprocess by the UI) ─────────────────────────────

def build(mid: str, seed: int = 0, log=print) -> dict:
    from .joint import build_and_train, train_query_head, latent_search, decode_physical, prior_violations
    from mw_framework import calibrate
    t0 = time.time()
    s = load(mid)
    feats = s["dials"] + s["outputs"]
    df = data(mid)
    X = df[feats].values.astype(np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(X)); n_te = max(len(X) // 5, 10)
    te, tr = idx[:n_te], idx[n_te:]
    Xtr, Xte = X[tr], X[te]
    ifs, coup = build_priors(s)
    log(f"STEP 1 / 4  Trusted data: {len(X)} rows imported; {len(tr)} train / {len(te)} held out")
    log(f"STEP 2 / 4  Physics: " + "; ".join(f"{i.label} [{', '.join(p.equation for p in i.priors if p.enabled) or 'no priors'}]"
                                         for i in ifs) + (f"; coupling: {', '.join(c.equation for c in coup)}" if coup else ""))
    known = [feats.index(d) for d in s["dials"]]
    m = s["manifold"]
    out = {"model": mid, "n_train": int(len(tr)), "n_test": int(len(te)), "manifold": m}
    log("STEP 3 / 4  Build the joint manifold, with priors (A) and without (B)")
    for tag, use in (("A_mw_priors", True), ("B_no_priors", False)):
        vae, norm, _ = build_and_train(Xtr, feats, ifs, coup, {}, use_priors=use, latent_dim=m["latent_dim"],
                                       hidden_dim=m["hidden"], epochs=m["epochs"], seed=seed, log=log,
                                       batch_size=max(64, len(Xtr) // 10))
        head = train_query_head(vae, norm, Xtr, known, seed=seed)
        cte = torch.as_tensor(norm.transform(Xte, clip=None)[:, known], dtype=torch.float32)
        with torch.no_grad():
            z = head(cte)
        z = latent_search(vae, known, cte, z0=z, steps=150, restarts=1)
        P = decode_physical(vae, norm, z)
        res = {"rmse": {}, "rmse_pct_of_range": {}}
        for o in s["outputs"]:
            j = feats.index(o)
            e = float(np.sqrt(np.mean((P[:, j] - Xte[:, j]) ** 2)))
            rngo = max(float(X[:, j].max() - X[:, j].min()), 1e-12)
            res["rmse"][o] = e; res["rmse_pct_of_range"][o] = 100 * e / rngo
        res["violations_held_out_predictions"] = prior_violations(vae, P)
        # random dial settings inside the data box, read off the manifold
        lo, hi = X[:, known].min(0), X[:, known].max(0)
        D = lo + rng.random((2000, len(known))) * (hi - lo)
        xd = np.zeros((2000, len(feats))); xd[:, known] = D
        cd = torch.as_tensor(norm.transform(xd, clip=None)[:, known], dtype=torch.float32)
        with torch.no_grad():
            zd = head(cd)
        zd = latent_search(vae, known, cd, z0=zd, steps=150, restarts=1)
        res["violations_random_settings"] = prior_violations(vae, decode_physical(vae, norm, zd))
        log(f"  [{tag}] held-out error (% of each output's range): " +
            ", ".join(f"{o} {res['rmse_pct_of_range'][o]:.2f}%" for o in s["outputs"]) +
            "; random settings breaking a law: " + (", ".join(f"{k} {100 * v:.1f}%" for k, v in res["violations_random_settings"].items()) or "no priors"))
        if use:
            cal = calibrate(vae, norm.transform(Xte, clip=None), percentile=99.0, mc_samples=1)
            torch.save({"state": vae.state_dict(), "config": vae.get_config(), "norm": norm.to_dict(), "head": head.state_dict(),
                        "known": known, "features": feats, "dials": s["dials"], "outputs": s["outputs"],
                        "threshold": cal.threshold, "cal_sigma": cal.sigma, "spec": s}, path(mid, "model.pt"))
        out[tag] = res
    log("STEP 4 / 4  Results")
    out["seconds"] = time.time() - t0
    out["created"] = time.strftime("%Y-%m-%d %H:%M")
    json.dump(out, open(path(mid, "results.json"), "w"), indent=1)
    log(f"DONE in {out['seconds']:.0f} s. Manifold saved; open Results -> Virtual Lab or Parameter Sweep.")
    return out


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["build"]); ap.add_argument("mid")
    a = ap.parse_args()
    import mwmp  # noqa: F401  (MW_Framework on sys.path)
    build(a.mid)
