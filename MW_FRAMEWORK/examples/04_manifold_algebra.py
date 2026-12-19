#!/usr/bin/env python3
"""
04 - Manifold algebra: build the pack from physical pieces
==========================================================
A battery pack has three kinds of physics:
    electrical  current, SOC, resistance, voltage   V = OCV(SOC) - I R
    thermal     ambient, coolant flow, cell temp    depends on electrical (I^2 R)
    aging       cycles, SOH                         independent here

We compose them with the four MW operations:
    PRODUCT       electrical x aging            (independent pieces)
    FIBRE BUNDLE  thermal  ->  electrical       (thermal shape depends on load)
    GLUING MAP    Joule heating links the two   T_cell - T_amb = k I^2 R / flow^0.8
    MARGINALISE   score with only thermal sensors

Run:  python examples/04_manifold_algebra.py   (about 2 min)
"""

from _common import args, banner, step, table, takeaway, save, HAS_PLT

import numpy as np
import pyro
import torch
from mw_framework import (ManifoldAlgebra, MWNormaliser, MWTrainer, MWVAE, calibrate,
                          roc_auc, set_seed)
from mw_framework.datasets import (battery_pack, PACK_FEATURES, PACK_ELECTRICAL,
                                   PACK_THERMAL, PACK_AGING, JOULE_K)

a = args(__doc__)
banner("04  MANIFOLD ALGEBRA", """
WHY not one big VAE? A monolithic VAE mixes every sensor through shared
weights. It cannot say WHICH physics broke, it cannot run when a sensor
group is missing, and it must rediscover couplings you already know.

Algebra gives each physical subsystem its own small manifold and states
how they connect. A FIBRE says 'thermal behaviour depends on electrical
state'. A GLUING MAP writes the law that couples them. MARGINALISATION lets
you score with whatever sensors you have, by integrating out the rest.
Cost stays O(n): each piece is linear in its own feature count.
""")

set_seed(0)
pyro.clear_param_store()
normal, anom = battery_pack(n_normal=5000, n_per_anomaly=150, seed=0)
train, cal, test = normal.iloc[:3500], normal.iloc[3500:4200], normal.iloc[4200:]
types = anom.anomaly_type.values
kinds = ["cooling_failure", "voltage_drift", "aging_spoof"]
norm = MWNormaliser.fit(train[PACK_FEATURES].values, PACK_FEATURES)
X = lambda d: torch.tensor(norm.transform(d[PACK_FEATURES].values))
obs = [0.05] * len(PACK_FEATURES)
ep = 30 if a.quick else 150


def joule(x):
    """Gluing map, in physical units: measured rise minus I^2 R heating."""
    heat = JOULE_K * x["current_a"] ** 2 * x["r_int_mohm"] * 1e-3
    return x["temp_cell_c"] - x["temp_ambient_c"] - heat / torch.clamp(x["coolant_flow_lpm"], min=0.5) ** 0.8


alg = ManifoldAlgebra(PACK_FEATURES, norm, obs_sigma=obs)
alg.product("electrical", PACK_ELECTRICAL, latent_dim=3)
alg.fibre("thermal", PACK_THERMAL, latent_dim=2, over="electrical")
alg.product("aging", PACK_AGING, latent_dim=1)
alg.glue("joule_heating", joule, tolerance=0.5)
step("The algebra")
print(alg.describe())

step("Training the composed manifold")
MWTrainer(alg, lr=2e-3, epochs=ep, log_every=50).fit(X(train))

step("Training a monolithic VAE on the same data, for comparison")
pyro.clear_param_store()
mono = MWVAE(len(PACK_FEATURES), latent_dim=6, obs_sigma=obs, feature_names=PACK_FEATURES,
             norm_mean=norm.mean, norm_std=norm.std)
MWTrainer(mono, lr=2e-3, epochs=ep, verbose=False).fit(X(train))

rows = []
for name, m in [("monolithic VAE", mono), ("manifold algebra", alg)]:
    dn, da = (t.numpy() for t in (m.mw_distance(X(test))[0], m.mw_distance(X(anom))[0]))
    rows.append([name] + [f"{roc_auc(dn, da[types == k]):.3f}" for k in kinds]
                + [str(sum(p.numel() for p in m.parameters()))])
print()
table(rows, ["model"] + kinds + ["parameters"])

step("WHICH physics broke?  (sub-manifold distance, anomaly / normal ratio)")
bn, ba = alg.distance_breakdown(X(test)), alg.distance_breakdown(X(anom))
rows = [[k] + [f"{float(ba[p][types == k].mean() / bn[p].mean()):.1f}x" for p in alg.pieces]
        for k in kinds]
table(rows, ["anomaly"] + list(alg.pieces))
print("  Each fault lights up its own subsystem - the algebra localises the cause.")

step("MARGINALISATION: only thermal sensors are online")
Xa_partial = X(anom).clone()
Xn_partial = X(test).clone()
for col in PACK_ELECTRICAL + PACK_AGING:          # these sensors are missing
    i = PACK_FEATURES.index(col)
    Xa_partial[:, i] = float("nan"); Xn_partial[:, i] = float("nan")
rows = []
for keep in (["thermal"], ["electrical", "thermal"]):
    src_n = Xn_partial if keep == ["thermal"] else X(test)
    src_a = Xa_partial if keep == ["thermal"] else X(anom)
    dn = alg.marginal_distance(src_n, keep=keep).numpy()
    da = alg.marginal_distance(src_a, keep=keep).numpy()
    rows.append([" + ".join(keep), f"{roc_auc(dn, da[types == 'cooling_failure']):.3f}"])
table(rows, ["sensors used", "AUC cooling failure"])

if HAS_PLT:
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6, 3.6))
    w = 0.25
    for j, p in enumerate(alg.pieces):
        vals = [float(ba[p][types == k].mean() / bn[p].mean()) for k in kinds]
        ax.bar(np.arange(3) + (j - 1) * w, vals, w, label=p)
    ax.set_xticks(range(3)); ax.set_xticklabels(kinds); ax.set_yscale("log")
    ax.set_ylabel("distance vs normal (x)"); ax.legend(); ax.set_title("Each fault lands in its own sub-manifold")
    save(fig, "04_algebra_breakdown.png")

takeaway("""The composed manifold beats the monolith on the subtle faults and names
the subsystem at fault. With only thermal sensors, marginalising over the
unknown electrical state still catches most cooling failures - and adding
the electrical base back shows exactly what that context is worth: a
temperature rise is only suspicious once you know how much I^2 R heat
there was to explain it.""")
