"""
Compiler: export a trained manifold as a standalone app bundle (the MW counterpart of COMSOL Compiler).

    <model>_<version>.mwapp.zip
        manifold.pt     plain tensors: decoder, encoder, query head, normaliser, names, bounds, threshold, priors as text
        mw_reader.py    standalone reader: needs only torch + numpy (no MW_Framework, no Pyro, no server)
        equations.py    the equation parser, so user-model priors are checked in the bundle too
        README.txt      how to run it

Run anywhere:  python3 mw_reader.py --dial C_rate=1.5 --dial T_amb=10 --dial h=10
"""
from __future__ import annotations

import io
import json
import os
import time
import zipfile

import torch

from .readers import get_reader

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
OUT = os.path.join(ROOT, "runs", "compiled")

READER = r'''#!/usr/bin/env python3
"""Standalone MW manifold reader (compiled by MW Multiphysics). Needs only torch and numpy.

    python3 mw_reader.py                          # prints the model card
    python3 mw_reader.py --dial NAME=VALUE ...    # one read; unspecified dials take their mid-range value
    python3 mw_reader.py --csv dials.csv          # batch: one row per case, columns = dial names; writes reads.csv
"""
import argparse, csv, json, os, sys, time
import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
B = torch.load(os.path.join(HERE, "manifold.pt"), weights_only=False)
W = {k: v.float() for k, v in B["weights"].items()}
H = {k: v.float() for k, v in B["head"].items()}
mean, std = np.asarray(B["norm_mean"]), np.asarray(B["norm_std"])
feats, dials, known = B["features"], B["dials"], B["known"]
obs = torch.tensor(B["obs_sigma"]).float()


def lin(x, p, w): return x @ w[p + ".weight"].T + w[p + ".bias"]
def decode(z): return lin(F.selu(lin(F.selu(lin(z, "dec1", W)), "dec2", W)), "dec_out", W)
def encode(x):
    h = F.selu(lin(F.selu(lin(x, "enc1", W)), "enc2", W))
    return lin(h, "enc_mu", W), F.softplus(lin(h, "enc_sig", W)) + 1e-4
def head(c): return lin(F.selu(lin(F.selu(lin(c, "net.0", H)), "net.2", H)), "net.4", H)


def read(D, refine=True):
    D = np.atleast_2d(np.asarray(D, dtype=np.float64))
    x = np.zeros((len(D), len(feats))); x[:, known] = D
    c = torch.tensor(((x - mean) / std)[:, known]).float()
    with torch.no_grad():
        z = head(c)
    if refine:
        z = z.clone().requires_grad_(True); opt = torch.optim.Adam([z], lr=0.05)
        for _ in range(150):
            opt.zero_grad()
            l = (((decode(z)[:, known] - c) / obs[known]) ** 2).mean(-1) + 1e-3 * (z ** 2).sum(-1)
            l.sum().backward(); opt.step()
        z = z.detach()
    with torch.no_grad():
        xn = decode(z)
        mu, sig = encode(xn)
        d = (((xn - decode(mu)) / obs) ** 2).mean(-1) + B["kl_weight"] * 0.5 * (mu ** 2 + sig ** 2 - 2 * torch.log(sig) - 1).sum(-1)
    P = xn.numpy() * std + mean
    out = {"state": P, "mw_distance": d.numpy()}
    if B.get("equations"):
        sys.path.insert(0, HERE)
        from equations import residual_fn
        xs = {n: torch.tensor(P[:, i]).float() for i, n in enumerate(feats)}
        out["residuals"] = {e["name"]: (residual_fn(e["equation"], feats)(xs).squeeze(-1) / e["tolerance"]).abs().numpy()
                            for e in B["equations"] if e.get("enabled", True)}
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--dial", action="append", default=[]); ap.add_argument("--csv")
    ap.add_argument("--no-refine", action="store_true")
    a = ap.parse_args()
    if not a.dial and not a.csv:
        print(json.dumps(B["card"], indent=1)); return
    if a.csv:
        rows = list(csv.DictReader(open(a.csv)))
        D = np.array([[float(r.get(d, np.mean(B["bounds"][d]))) for d in dials] for r in rows])
    else:
        given = dict(s.split("=", 1) for s in a.dial)
        D = np.array([[float(given.get(d, np.mean(B["bounds"][d]))) for d in dials]])
    t0 = time.perf_counter(); o = read(D, refine=not a.no_refine); dt = time.perf_counter() - t0
    if a.csv:
        with open("reads.csv", "w", newline="") as f:
            w = csv.writer(f); w.writerow(feats + ["mw_distance"])
            for i in range(len(D)): w.writerow(list(np.round(o["state"][i], 6)) + [round(float(o["mw_distance"][i]), 4)])
        print(f"{len(D)} cases -> reads.csv in {dt * 1e3:.1f} ms")
    else:
        print(json.dumps({"inputs": dict(zip(dials, D[0].tolist())),
                          "outputs": {f: round(float(v), 6) for f, v in zip(feats, o["state"][0]) if f not in dials},
                          "mw_distance": round(float(o["mw_distance"][0]), 4), "threshold": B.get("threshold"),
                          "law_residuals_tol_units": {k: round(float(v[0]), 3) for k, v in o.get("residuals", {}).items()},
                          "ms": round(dt * 1e3, 2)}, indent=1))


if __name__ == "__main__":
    main()
'''


def compile_model(mid: str) -> dict:
    r = get_reader(mid)
    if r is None:
        raise RuntimeError("no trained manifold yet: build it first")
    vae = r.vae
    weights = {k: v.detach().cpu() for k, v in vae.state_dict().items() if k.split(".")[0] in
               ("enc1", "enc2", "enc_mu", "enc_sig", "dec1", "dec2", "dec_out")}
    equations = []
    for owner, p in vae.all_priors():
        equations.append({"name": f"{owner}.{p.key}", "equation": p.equation, "tolerance": p.tolerance, "enabled": p.enabled})
    eq_ok = mid.startswith("u_")          # user-model priors are equations; native priors are code, shipped as text only
    card = {"model": mid, "version": r.version, "compiled": time.strftime("%Y-%m-%d %H:%M"), "dials": r.dials,
            "bounds": r.bounds, "outputs": [f for f in r.features if f not in r.dials],
            "priors": [f"{e['name']}: {e['equation']} (tol {e['tolerance']})" for e in equations],
            "priors_checked_in_bundle": eq_ok, "producer": "MW Multiphysics Solver (proprietary)"}
    bundle = {"weights": weights, "head": {k: v.detach().cpu() for k, v in r.head.state_dict().items()},
              "norm_mean": r.norm.mean.tolist(), "norm_std": r.norm.std.tolist(), "features": r.features, "dials": r.dials,
              "known": r.known, "bounds": r.bounds, "obs_sigma": vae.obs_sigma.tolist(), "kl_weight": vae.kl_weight,
              "threshold": r.threshold, "equations": equations if eq_ok else [], "card": card}
    os.makedirs(OUT, exist_ok=True)
    name = f"{mid}_{r.version}.mwapp.zip"
    buf = io.BytesIO(); torch.save(bundle, buf)
    eq_src = open(os.path.join(os.path.dirname(__file__), "equations.py")).read()
    readme = (f"MW compiled manifold: {mid} (version {r.version})\n\nNeeds: python3, torch, numpy.\n\n"
              f"  python3 mw_reader.py                     # model card\n"
              f"  python3 mw_reader.py " + " ".join(f"--dial {d}={sum(r.bounds[d]) / 2:.4g}" for d in r.dials) + "\n"
              f"  python3 mw_reader.py --csv dials.csv     # batch -> reads.csv\n\n"
              f"Dials and trained ranges: " + json.dumps(r.bounds) + "\nOutside these ranges the reader extrapolates; "
              f"the MW distance rises.\n\nBuilt with the open MW* Multiphysics Solver + CAD. *MW = Modak-Walawalkar.\n")
    fp = os.path.join(OUT, name)
    with zipfile.ZipFile(fp, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("manifold.pt", buf.getvalue()); z.writestr("mw_reader.py", READER)
        z.writestr("equations.py", eq_src); z.writestr("README.txt", readme)
    return {"file": name, "path": fp, "bytes": os.path.getsize(fp), "card": card}
