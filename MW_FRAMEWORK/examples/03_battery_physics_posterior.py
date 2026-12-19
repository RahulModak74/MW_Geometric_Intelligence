#!/usr/bin/env python3
"""
03 - Battery fleet: learn the physics, not just the pattern
===========================================================
3000 LFP cells, one snapshot each: temperature, C-rate, depth of discharge,
average SOC, cycles, calendar age, internal resistance, state of health.

BatteryVAE (mw_framework/domains/battery.py) knows the FORM of the aging law:
    SOH = 1 - A*sqrt(days)*Arrhenius(T; Ea)*... - B*cycles*Arrhenius(T; Ea)*...
but not the constants Ea, A, B. They are latent variables with priors.
Training gives you their POSTERIOR - read straight off the fleet.

Run:  python examples/03_battery_physics_posterior.py   (about 1.5 min)
"""

from _common import args, banner, step, table, takeaway, save, HAS_PLT

import numpy as np
from mw_framework import MWDetector, roc_auc
from mw_framework.datasets import battery_fleet, BATTERY_FEATURES, BATTERY_TRUTH
from mw_framework.domains import BatteryVAE
from mw_framework.domains.battery import PRIORS

a = args(__doc__)
banner("03  BATTERY FLEET: LEARN THE PHYSICS", """
WHY put physical constants in the model? Because they are the most
valuable thing in the data. The activation energy Ea says how much faster
a cell ages per degree of heat. Lab values vary by vendor and batch. A
fleet holds thousands of cells at different temperatures: enough to
measure Ea in the field.

The prior says 'Ea is around 0.5 eV, give or take'. The data is generated
with Ea = 0.45 eV (hidden from the model). Watch the posterior move.

Anomalies are then judged against the LEARNED physics: a cell that aged
faster than its temperature, cycles and age can explain is off-manifold.
""")

normal, anom = battery_fleet(n_normal=4000, n_per_anomaly=150, seed=0)
train, test = normal.iloc[:3000], normal.iloc[3000:]
types = anom.anomaly_type.values
ep = 30 if a.quick else 200

step("Training BatteryVAE (physics + global constants)")
det = MWDetector(vae=BatteryVAE(), epochs=ep, lr=3e-3, verbose=True).fit(train[BATTERY_FEATURES])

step("Posterior over the physical constants")
post = det.vae_.posterior()
import math
rows = []
for k, truth in [("activation_energy_ev", BATTERY_TRUTH["activation_energy_ev"]),
                 ("cal_coeff", BATTERY_TRUTH["cal_coeff"]),
                 ("cyc_coeff", BATTERY_TRUTH["cyc_coeff"])]:
    m, s = PRIORS[k]
    rows.append([k, f"{math.exp(m):.3g}", f"{post[k]['mean']:.3g} +- {post[k]['sd']:.1g}",
                 f"{truth:.3g}", f"{100 * (post[k]['mean'] - truth) / truth:+.1f}%"])
table(rows, ["constant", "prior centre", "posterior", "truth", "error"])
print("""
  Note: the posterior sd is the model's own estimate and is optimistic: it
  ignores error from the decoder's approximation. Treat it as a lower bound
  and check the estimate against a lab test before relying on it.""")

step("Anomaly detection against the learned physics")
plain = MWDetector(latent_dim=6, hidden_dim=96, dropout=0.05, epochs=ep, lr=3e-3).fit(train[BATTERY_FEATURES])
kinds = ["accelerated_fade", "soh_spoof", "resistance_rise"]
rows = []
for name, d in [("MW, no physics", plain), ("MW + battery physics", det)]:
    dn, da = d.mw_distance(test), d.mw_distance(anom)
    rows.append([name] + [f"{roc_auc(dn, da[types == k]):.3f}" for k in kinds]
                + [f"{(d.predict(test) == -1).mean():.1%}"])
table(rows, ["detector"] + kinds + ["false alarms"])

step("Explaining one accelerated-fade cell")
cell = anom[types == "accelerated_fade"].iloc[[0]]
print("  ", {k: round(float(cell[k].iloc[0]), 3) for k in ["temperature_c", "cycle_count", "calendar_days", "soh"]})
print("  ", det.explain(cell, top_k=3)[0])
print("""
  How to read the drivers: they show where the manifold had to bend to reach
  the nearest PHYSICAL state. If temperature leads, the nearest physical
  explanation for this much fade is a HOTTER cell than reported. So: check
  the thermocouple and the cooling first, then suspect cell degradation.""")

if HAS_PLT:
    import matplotlib.pyplot as plt
    from mw_framework.datasets import battery_fade
    fig, ax = plt.subplots(figsize=(6, 4))
    pred = 1 - battery_fade(test.temperature_c, test.c_rate, test.dod, test.soc_avg,
                            test.cycle_count, test.calendar_days,
                            post["activation_energy_ev"]["mean"], post["cal_coeff"]["mean"],
                            post["cyc_coeff"]["mean"])
    ax.scatter(pred, test.soh, s=4, alpha=0.5, label="normal cells")
    sel = anom[types == "accelerated_fade"]
    pa = 1 - battery_fade(sel.temperature_c, sel.c_rate, sel.dod, sel.soc_avg, sel.cycle_count,
                          sel.calendar_days, post["activation_energy_ev"]["mean"],
                          post["cal_coeff"]["mean"], post["cyc_coeff"]["mean"])
    ax.scatter(pa, sel.soh, s=8, c="crimson", label="accelerated fade")
    lo = min(pred.min(), sel.soh.min())
    ax.plot([lo, 1], [lo, 1], "k--", lw=1)
    ax.set_xlabel("SOH predicted by LEARNED physics"); ax.set_ylabel("SOH reported")
    ax.legend(); ax.set_title("Cells off the physics line are flagged")
    save(fig, "03_battery_physics.png")

takeaway("""Two results from one training run. First, the fleet told us its
activation energy - a number engineers normally pay a lab for. Second,
detection uses that physics: accelerated fade is caught better than by a
VAE that only memorises patterns, because 'too old for its age' is a
statement about Arrhenius, not about averages.""")
