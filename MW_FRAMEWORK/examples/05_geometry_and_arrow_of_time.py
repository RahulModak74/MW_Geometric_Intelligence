#!/usr/bin/env python3
"""
05 - Geometry: geodesics, and a Lorentzian arrow of time
=========================================================
Part A  Distance ON the manifold is not distance in sensor space.
Part B  A pitfall: too many latent dimensions let the decoder invent states.
Part C  Snapshots cannot see tampering over time. A light cone can.

Run:  python examples/05_geometry_and_arrow_of_time.py   (about 1 min)
"""

from _common import args, banner, step, table, takeaway, save, HAS_PLT

import numpy as np
import pandas as pd
import pyro
import torch
from mw_framework import (MWVAE, MWNormaliser, MWTrainer, MWDetector, LorentzianCone,
                          geodesic, set_seed)
from mw_framework.geometry import path_support, magnification
from mw_framework.datasets import arc, battery_trajectories

a = args(__doc__)
ep = 60 if a.quick else 300
banner("05  GEOMETRY AND THE ARROW OF TIME", """
WHY geometry? A trained decoder maps a small latent space onto a curved
surface. The pullback metric G = J^T W J measures that surface in noise
units, so 'how different are two states' gets a physical answer: the
length of the shortest path between them ON the manifold - the geodesic.

WHY Lorentzian? A Riemannian manifold says WHERE a system may be. It says
nothing about how FAST or in which DIRECTION it may move. Flip the sign of
the time coordinate and you get a light cone: changes faster than physics
allows are 'spacelike', and irreversible quantities moving backwards break
the arrow of time.
""")

# ── Part A ───────────────────────────────────────────────────────────────────
step("A. A 300-degree arc: its two ends are close in space, far along the curve")
set_seed(0); pyro.clear_param_store()
d = arc(2000, seed=0)
norm = MWNormaliser.fit(d[["x", "y"]].values, ["x", "y"])
Xa = torch.tensor(norm.transform(d[["x", "y"]].values))


def fit(latent):
    pyro.clear_param_store()
    v = MWVAE(2, latent_dim=latent, hidden_dim=64, dropout=0.0, obs_sigma=[0.05, 0.05],
              feature_names=["x", "y"], norm_mean=norm.mean, norm_std=norm.std)
    MWTrainer(v, lr=2e-3, epochs=ep, verbose=False).fit(Xa)
    return v


def ends(v):
    pts = [[np.cos(np.deg2rad(5)), np.sin(np.deg2rad(5))],
           [np.cos(np.deg2rad(295)), np.sin(np.deg2rad(295))]]
    x = torch.tensor(norm.transform(pts))
    with torch.no_grad():
        mu = v.encode(x)[0]
    return x, mu[0], mu[1]


v1 = fit(1)
xe, z0, z1 = ends(v1)
path1, L1, _ = geodesic(v1, z0, z1, n_points=40, steps=200)
dec1 = norm.inverse(v1.decode(path1).detach().numpy())
phys1 = np.linalg.norm(np.diff(dec1, axis=0), axis=1).sum()
euclid = np.linalg.norm(norm.inverse(xe.numpy())[0] - norm.inverse(xe.numpy())[1])
table([["straight line in sensor space", f"{euclid:.2f}"],
       ["geodesic on the learned manifold", f"{phys1:.2f}"],
       ["true arc length (290 degrees)", f"{np.deg2rad(290):.2f}"]],
      ["distance between the two ends", "units of radius"])
print("  The geodesic recovers the true arc length from data alone.")

# ── Part B ───────────────────────────────────────────────────────────────────
step("B. Pitfall: the same data with latent_dim=2 (one more than the arc needs)")
v2 = fit(2)
xe, z0, z1 = ends(v2)
path2, L2, _ = geodesic(v2, z0, z1, n_points=40, steps=200)
dec2 = norm.inverse(v2.decode(path2).detach().numpy())
phys2 = np.linalg.norm(np.diff(dec2, axis=0), axis=1).sum()
sup1 = path_support(v1, path1, Xa).max().item()
sup2 = path_support(v2, path2, Xa).max().item()
table([["latent_dim = 1", f"{phys1:.2f}", f"{sup1:.1f}"],
       ["latent_dim = 2", f"{phys2:.2f}", f"{sup2:.1f}"]],
      ["model", "geodesic length", "worst distance to real data (noise units)"])
print("""  With a spare dimension the decoder fills the 60-degree gap with states it
  never saw, and the 'geodesic' takes the shortcut through them. path_support()
  exposes it: the path runs far from any real reading. Rule: pick latent_dim
  near the system's true number of degrees of freedom, and check paths.""")

# ── Part C ───────────────────────────────────────────────────────────────────
step("C. Battery aging over 36 months: snapshots vs the light cone")
trajs = battery_trajectories(n_cells=80, months=36, seed=0)
normal_tr, held = trajs[:60], trajs[60:]
state = ["soh", "internal_resistance_mohm"]


def tamper(df, kind):
    df = df.copy()
    if kind == "sudden_drop":          # abuse event: lost 5 points of SOH in a month
        df.loc[df.index >= 20, "soh"] -= 0.05
    elif kind == "soh_reset":          # BMS reset / spoofed telemetry: SOH jumps back up
        df.loc[df.index >= 20, "soh"] += 0.03
    df["internal_resistance_mohm"] = 1.0 * (1 + 2.5 * (1 - df["soh"]))
    return df


snap = pd.concat(normal_tr)[["t_days", "temperature_c"] + state]
det = MWDetector(latent_dim=3, epochs=40 if a.quick else 150).fit(snap)

steps_all = np.concatenate([np.diff(t[state].values, axis=0) for t in normal_tr])
cone = LorentzianCone(state, weights=1.0 / steps_all.var(0), arrow={"soh": -1},
                      arrow_tol={"soh": 0.006})
cone.fit([t[state].values for t in normal_tr], [t["t_days"].values for t in normal_tr])
print(f"  learned 'speed of light' c = {cone.c:.3g} (weighted state change per day)")

rows = []
for kind in ["none", "sudden_drop", "soh_reset"]:
    snap_flag, cone_flag, labels = 0, 0, {}
    for t in held:
        tt = t if kind == "none" else tamper(t, kind)
        risk = det.risk_score(tt[["t_days", "temperature_c"] + state].iloc[[20]])[0]
        snap_flag += risk >= 50
        verdicts = cone.scan(tt["t_days"].values, tt[state].values)
        bad = [v.label for v in verdicts if v.label != "TIMELIKE"]
        cone_flag += bool(bad)
        for b in bad:
            labels[b] = labels.get(b, 0) + 1
    rows.append([kind, f"{snap_flag}/{len(held)}", f"{cone_flag}/{len(held)}",
                 ", ".join(f"{k} x{v}" for k, v in labels.items()) or "-"])
table(rows, ["tampering", "snapshot MW flags", "light cone flags", "cone verdicts"])
print("""  A tampered snapshot is almost always an ordinary state for SOME healthy
  cell, so the snapshot manifold passes it. The cone sees the MOVE: a 5-point drop in one
  month is faster than aging allows (SPACELIKE); SOH rising is a time
  reversal (ARROW_VIOLATION).""")

if HAS_PLT:
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(1, 2, figsize=(10, 4))
    ax = axs[0]
    ax.scatter(d.x, d.y, s=2, c="lightgray", label="training data")
    ax.plot(dec1[:, 0], dec1[:, 1], "b-", lw=2, label=f"geodesic, latent=1 ({phys1:.2f})")
    ax.plot(dec2[:, 0], dec2[:, 1], "r--", lw=2, label=f"geodesic, latent=2 ({phys2:.2f})")
    ax.set_aspect("equal"); ax.legend(fontsize=7, loc="lower left"); ax.set_title("Geodesics on a learned arc")
    ax = axs[1]
    t = held[0]
    for kind, sty in [("none", "k-"), ("sudden_drop", "r--"), ("soh_reset", "m:")]:
        tt = t if kind == "none" else tamper(t, kind)
        ax.plot(tt.t_days, tt.soh, sty, label=kind)
    ax.set_xlabel("days"); ax.set_ylabel("SOH"); ax.legend(fontsize=8)
    ax.set_title("Each point looks normal; the moves do not")
    save(fig, "05_geometry_and_time.png")

takeaway("""Geometry turns a black-box VAE into a measuring instrument: geodesic
lengths are physical distances, and path_support keeps you honest about
where the model is guessing. The Lorentzian cone adds what snapshots
cannot: limits on speed and direction of change. That is the minimal
form of 'a geometric world model with an arrow of time'.""")
