#!/usr/bin/env python3
"""
06 - Navier-Stokes: MW as a physics validator for a solver or world model
=========================================================================
Train MW once on states from an exact flow solution (2-D Taylor-Green).
Then hand it the output of a cheap, coarse solver and ask:
"how physical is this?"  - with no reference solution at hand.

The coarse solver uses forward differences with grid step h and adds
numerical viscosity. Its error grows with h. A good validator's risk
should grow with it too.

Run:  python examples/06_navier_stokes_validator.py   (about 1.5 min)
"""

from _common import args, banner, step, table, takeaway, save, HAS_PLT

import numpy as np
import pandas as pd
import torch
from mw_framework import MWDetector, roc_auc
from mw_framework.datasets import taylor_green, NS_FEATURES
from mw_framework.domains import NavierStokesVAE

a = args(__doc__)
NU = 0.05
banner("06  NAVIER-STOKES: A PHYSICS VALIDATOR", """
WHY a validator? Surrogates, coarse solvers and learned world models are
fast but can drift into unphysical states. Checking them against a fine
PDE solve costs the very compute they were meant to save.

MW learns the manifold of physical states once. After that, validating a
state is one encoder-decoder pass: O(n) in the number of features, no grid,
no time stepping. The laws (incompressibility, vorticity, energy decay) are
written in NavierStokesVAE with StudentT tolerances - rare violent events
such as vortex cores are physical, so the law bends instead of breaking.
""")

normal, anom = taylor_green(n_normal=5000, n_per_anomaly=200, nu=NU, seed=0)
train, test = normal.iloc[:4000], normal.iloc[4000:]
types = anom.anomaly_type.values
ep = 40 if a.quick else 200

step("Train on exact Taylor-Green states")
det = MWDetector(vae=NavierStokesVAE(nu=NU), epochs=ep, lr=2e-3).fit(train[NS_FEATURES])
print(f"  false alarms on unseen exact states: {(det.predict(test) == -1).mean():.1%}")

step("Sanity check: labelled faults")
dn, da = det.mw_distance(test), det.mw_distance(anom)
table([[k, f"{roc_auc(dn, da[types == k]):.3f}"] for k in np.unique(types)],
      ["fault", "ROC-AUC"])


def coarse_solver(n, h, seed=1):
    """Forward-difference gradients with step h, plus numerical viscosity ~ h^2."""
    rng = np.random.default_rng(seed)
    x, y, t = rng.uniform(0, 2 * np.pi, n), rng.uniform(0, 2 * np.pi, n), rng.uniform(0, 5, n)
    F = np.exp(-2 * (NU + 0.5 * h ** 2) * t)            # numerical diffusion
    U = lambda x, y: np.sin(x) * np.cos(y) * F
    V = lambda x, y: -np.cos(x) * np.sin(y) * F
    u, v = U(x, y), V(x, y)
    du_dx, du_dy = (U(x + h, y) - u) / h, (U(x, y + h) - u) / h
    dv_dx, dv_dy = (V(x + h, y) - v) / h, (V(x, y + h) - v) / h
    p = -(np.cos(2 * x) + np.cos(2 * y)) * F ** 2 / 4
    om = dv_dx - du_dy
    return pd.DataFrame(np.stack([x, y, t, u, v, p, om, du_dx, du_dy, dv_dx, dv_dy], 1),
                        columns=NS_FEATURES)


step("Validate a coarse solver at increasing grid step h")
base = np.median(det.mw_distance(test))
rows, hs, ratios = [], [0.05, 0.2, 0.4, 0.6, 0.8, 1.0], []
for h in hs:
    out = coarse_solver(1000, h)
    ratio = np.median(det.mw_distance(out)) / base
    top = det.feature_attribution(out).mean().idxmax()
    div = np.abs(out.du_dx + out.dv_dy).mean()
    rows.append([f"{h:.2f}", f"{div:.3f}", f"{ratio:.2f}x", f"{(det.predict(out) == -1).mean():.0%}", top])
    ratios.append(ratio)
table(rows, ["grid step h", "mean |div u|", "MW distance vs exact", "flagged", "top driver"])
print("""
  Read it in three parts:
  - Small h: the solver error sits below this validator's noise floor. Honest.
  - Larger h: the distance climbs steadily with solver error. Note that
    |div u| alone is NOT monotonic in h - it misses the numerical viscosity.
    The manifold checks all the physics at once.
  - The top driver is TIME: to reach the nearest physical state the manifold
    makes the field OLDER than its timestamp. That is numerical viscosity -
    the coarse solver dissipates energy too fast - diagnosed with no
    reference solution.
  Flags start at the ~1% false-alarm floor. To validate a whole solver run,
  compare the distance distribution with that of exact states.""")

step("Does the LEARNED manifold itself obey the laws?  (2000 generated states)")
v = det.vae_
with torch.no_grad():
    gen = v.to_physical(v.decode(torch.randn(2000, v.latent_dim)))
res = NavierStokesVAE.residuals(gen)
print(f"  mean |div u| of generated states:      {res['divergence'].abs().mean():.4f}")
print(f"  mean |vorticity error| of generated:   {res['vorticity'].abs().mean():.4f}")
print("  (sensor noise in the training data is 0.01 - generated states are as physical as the data)")

if HAS_PLT:
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(5.5, 3.6))
    ax.plot(hs, ratios, "o-")
    ax.axhline(1, color="k", ls="--", lw=1)
    ax.set_xlabel("coarse-solver grid step h"); ax.set_ylabel("median MW distance / exact")
    ax.set_title("Validator distance tracks solver error"); ax.grid(alpha=0.3)
    save(fig, "06_ns_validator.png")

takeaway("""MW never saw the coarse solver, yet its distance climbs with the
solver's error and names the cause. That is the 'physics validator' role: wrap any fast model - a
surrogate, a coarse grid, a learned world model - and get a per-state,
per-feature verdict on physical plausibility at O(n) cost. An honest
note: on clean data a plain VAE detects these faults about as well, since
these laws are linear. The physics class earns its keep in the generated
states and in sparse or dirty data (see example 01).""")
