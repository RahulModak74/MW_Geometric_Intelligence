#!/usr/bin/env python3
"""
00 - Hello, manifold
====================
Normal data lives on a circle. Anomalies sit inside it.

Every anomaly has an x and a y that are perfectly normal on their own.
Per-feature alarms (z-scores, thresholds on each sensor) cannot see them.
The MW VAE learns the SHAPE of normal data and sees them at once.

Run:  python examples/00_hello_manifold.py   (about 20 s)
"""

from _common import args, banner, step, table, takeaway, save, HAS_PLT

import numpy as np
from mw_framework import MWDetector, roc_auc
from mw_framework.datasets import circle

a = args(__doc__)
banner("00  HELLO, MANIFOLD", """
WHY: real systems do not wander freely through sensor space. Physics ties
the sensors together, so normal readings crowd onto a thin surface - a
manifold. Here the manifold is a circle: x^2 + y^2 = 1.

Anomalies inside the circle have ordinary x and ordinary y. Only their
COMBINATION is impossible. That is exactly how many real faults and
attacks look: every reading in range, the relationship broken.
""")

normal, anom = circle(n_normal=1500, n_anomaly=300, seed=0)
train, test = normal.iloc[:1000], normal.iloc[1000:]

step("Baseline: per-feature z-score (the classic 'sensor out of range' alarm)")
mu, sd = train.mean(), train.std()
z = lambda d: ((d[["x", "y"]] - mu) / sd).abs().max(axis=1).values
auc_z = roc_auc(z(test), z(anom))

step("MW: learn the manifold from normal data only")
# latent_dim=2 although a circle is 1-D: a closed loop cannot be unrolled onto
# ONE Gaussian coordinate without a seam. Try latent_dim=1 and look for the
# bright seam in the plot - topology matters.
det = MWDetector(latent_dim=2, hidden_dim=32, dropout=0.05,
                 epochs=60 if a.quick else 300, lr=3e-3).fit(train)
d_test, d_anom = det.mw_distance(test), det.mw_distance(anom)
auc_mw = roc_auc(d_test, d_anom)
fpr = (det.predict(test) == -1).mean()

table([["per-feature z-score", f"{auc_z:.3f}"],
       ["MW distance", f"{auc_mw:.3f}"]],
      ["detector", "ROC-AUC (1.0 = perfect, 0.5 = coin toss)"])
print(f"\n  MW false-alarm rate on unseen normal data: {fpr:.1%} "
      f"(calibrated to ~1% by design)")

step("What the model reports for one anomaly")
print("  ", det.explain(anom.iloc[[0]])[0])

if HAS_PLT:
    import matplotlib.pyplot as plt
    g = np.linspace(-1.5, 1.5, 120)
    gx, gy = np.meshgrid(g, g)
    import pandas as pd
    grid = pd.DataFrame({"x": gx.ravel(), "y": gy.ravel()})
    risk = det.risk_score(grid).reshape(gx.shape)
    fig, ax = plt.subplots(figsize=(5.5, 5))
    cs = ax.contourf(gx, gy, risk, levels=20, cmap="magma")
    fig.colorbar(cs, label="MW risk (0-100)")
    ax.scatter(train.x, train.y, s=3, c="white", label="normal (train)")
    ax.scatter(anom.x, anom.y, s=6, c="cyan", label="anomaly")
    ax.set_aspect("equal"); ax.legend(loc="upper right", fontsize=8)
    ax.set_title("Risk is low only ON the learned manifold")
    save(fig, "00_hello_manifold.png")

takeaway(f"""Per-feature alarms score {auc_z:.2f}. That is worse than chance: points
inside the circle are CLOSER to the average than normal points, so the alarm
ranks them as the safest of all. MW scores {auc_mw:.2f}, because it measures
distance from the SHAPE of normal behaviour, not from the average of each
sensor. Everything else in this repository is this idea plus physics.""")
