#!/usr/bin/env python3
"""
01 - Why physics priors?
========================
A resistor that heats up:  V = I R,  P = V I,  dT = 0.1 P.

Two detectors, same architecture, same data:
    plain MW  : learns the manifold from data alone
    physics MW: same VAE + three lines of physics (OhmJouleVAE)

We train both on "normal" logs that are clean, then 10% dirty, then 20% dirty.
Dirty = some spoofed and overheating rows slipped into the training data
unlabelled - which is what real "normal" logs look like.

Run:  python examples/01_why_physics_priors.py   (about 2 min)
"""

from _common import args, banner, step, table, takeaway, save, HAS_PLT

import numpy as np
import pandas as pd
from mw_framework import MWDetector, roc_auc
from mw_framework.datasets import ohm_joule, OHM_FEATURES
from mw_framework.domains import OhmJouleVAE

a = args(__doc__)
banner("01  WHY PHYSICS PRIORS?", """
WHY: a plain VAE learns whatever its training data shows. If anomalies
leak into the 'normal' training set, it learns them as normal and stops
flagging them. You rarely know your logs are dirty.

A physics prior is a second opinion that never gets tired: the decoder may
only produce states that satisfy V = I R, P = V I and dT = k P (within
tolerance). Contaminated rows cannot be absorbed into the manifold, because
the manifold is not allowed to bend through them.

Honest note: on CLEAN data both detectors tie. A plain VAE already finds a
simple manifold on its own. Physics earns its place when data is dirty,
sparse, or when you want to learn the physical constants (example 03).
""")

normal, anom = ohm_joule(n_normal=3000, n_anomaly=800, seed=1)
test_normal = normal.iloc[2000:]
anom_pool, anom_test = anom.iloc[::2], anom.iloc[1::2]
epochs = 40 if a.quick else 250

rows, curves = [], {"plain": [], "physics": []}
levels = [0.0, 0.1, 0.2]
for contam in levels:
    k = int(2000 * contam)
    train = normal.iloc[:2000 - k][OHM_FEATURES]
    if k:
        train = pd.concat([train, anom_pool.sample(k, random_state=0)[OHM_FEATURES]])
    step(f"training on {len(train)} rows, {contam:.0%} silently contaminated")
    for name, det in [("plain", MWDetector(latent_dim=4, epochs=epochs)),
                      ("physics", MWDetector(vae=OhmJouleVAE(latent_dim=4), epochs=epochs))]:
        det.fit(train)
        dn, da = det.mw_distance(test_normal), det.mw_distance(anom_test)
        auc = {t: roc_auc(dn, da[anom_test.anomaly_type.values == t])
               for t in ["spoofed_voltage", "hot_spot"]}
        # does the LEARNED manifold itself obey Ohm's law?
        Xn = det.norm_.transform(test_normal[OHM_FEATURES].values)
        import torch
        rec = det.norm_.inverse(det.vae_.reconstruct(torch.tensor(Xn)).numpy())
        ohm_err = np.abs(rec[:, 2] - rec[:, 0] * rec[:, 1]).mean()
        rows.append([f"{contam:.0%}", name, f"{auc['spoofed_voltage']:.3f}",
                     f"{auc['hot_spot']:.3f}", f"{ohm_err:.3f} V"])
        curves[name].append(auc["spoofed_voltage"])

print()
table(rows, ["dirty", "detector", "AUC spoofed V", "AUC hot spot", "|V - IR| on manifold"])

if HAS_PLT:
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(5.5, 3.8))
    for name, m in [("plain", "o--"), ("physics", "s-")]:
        ax.plot([100 * c for c in levels], curves[name], m, label=f"{name} MW")
    ax.set_xlabel("% of training data silently contaminated")
    ax.set_ylabel("ROC-AUC, spoofed voltage")
    ax.set_title("Physics keeps the manifold honest")
    ax.legend(); ax.grid(alpha=0.3)
    save(fig, "01_physics_vs_contamination.png")

takeaway("""Read the spoofed-voltage column down each detector. The plain VAE
degrades as dirt enters its training data; the physics VAE barely moves.
The last column shows why: the physics manifold keeps |V - IR| small even
when trained on dirty logs, so spoofed readings stay OFF it.
(hot spot is a 40% temperature excess: both see it, but neither strongly,
since it hides inside the tolerance of a noisy thermocouple.)""")
