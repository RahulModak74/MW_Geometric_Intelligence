#!/usr/bin/env python3
"""
02 - RF spectrum monitoring from a JSON config
==============================================
25 radio bands: GNSS, aviation, cellular, Wi-Fi, ISM, broadcast.
The domain is described ENTIRELY in configs/rf_spectrum.json - no Python
physics class. Open that file next to this one.

Four attacks, from loud to sly:
    GNSS_JAM      all GNSS bands +15..30 dB
    GNSS_SPOOF    L1 only +3..5 dB            (breaks the L1-L2 physical link)
    DRONE_LINK    2.4 / 5.8 GHz control link
    COORDINATED   Wi-Fi up AND cellular down, each by 1.5 sigma.
                  Every band is individually normal.

Run:  python examples/02_rf_spectrum_config.py   (about 1 min)
"""

from _common import args, banner, step, table, takeaway, save, HAS_PLT, OUT

import os
import json
import numpy as np
from sklearn.ensemble import IsolationForest
from mw_framework import MWDetector, roc_auc
from mw_framework.datasets import rf_spectrum, RF_FEATURES

a = args(__doc__)
CONFIG = os.path.join(os.path.dirname(OUT), "..", "configs", "rf_spectrum.json")
banner("02  RF SPECTRUM FROM A JSON CONFIG", """
WHY a config? The people who know the physics (RF engineers) are rarely
the people who write PyTorch. The config holds features with a physical
baseline and natural spread, plus constraints written in dBm:
'GNSS sits below the noise floor', 'L1 is ~3 dB above L2', 'the noise
floor rises with receiver temperature'.

WHY the manifold still matters: nobody wrote down 'Wi-Fi and cellular rise
and fall together with human traffic'. The VAE learns that unwritten law
from normal data. Physics supplies what you KNOW; the manifold learns what
you DON'T.
""")

normal, anom = rf_spectrum(n_normal=4000, n_per_attack=150, seed=0)
train, test = normal.iloc[:3000], normal.iloc[3000:]
types = anom.anomaly_type.values
cfg = json.load(open(CONFIG))
print(f"  config: {len(cfg['features'])} features, {len(cfg['constraints'])} physics constraints")
for c in cfg["constraints"][:4]:
    print(f"    - {c['name']}: {c['why']}")

scores = {}
step("Baseline 1: per-band z-score")
mu, sd = train.mean(), train.std()
z = lambda d: ((d[RF_FEATURES] - mu) / sd).abs().max(axis=1).values
scores["per-band z-score"] = (z(test), z(anom))

step("Baseline 2: Isolation Forest")
iso = IsolationForest(random_state=0).fit(train)
scores["Isolation Forest"] = (-iso.score_samples(test), -iso.score_samples(anom[RF_FEATURES]))

ep = 30 if a.quick else None
step("MW without physics (data-fitted scales, no constraints)")
plain = MWDetector(latent_dim=4, epochs=ep or 150).fit(train)
scores["MW, no physics"] = (plain.mw_distance(test), plain.mw_distance(anom))

step("MW with the JSON config")
det = MWDetector(config=CONFIG, epochs=ep).fit(train)
scores["MW + config"] = (det.mw_distance(test), det.mw_distance(anom))

attacks = ["GNSS_JAM", "GNSS_SPOOF", "DRONE_LINK", "COORDINATED"]
rows = [[name] + [f"{roc_auc(n, a_[types == t]):.3f}" for t in attacks]
        for name, (n, a_) in scores.items()]
print()
table(rows, ["detector"] + attacks)
print(f"\n  false-alarm rate, MW + config, unseen normal: {(det.predict(test) == -1).mean():.1%}")

step("Explain one alert of each kind (drivers = share of the off-manifold error)")
for t in attacks:
    e = det.explain(anom[types == t].iloc[[0]], top_k=3)[0]
    print(f"  {t:<12} risk={e['risk']:5.1f} {e['status']:<8} drivers={e['drivers']}")

step("Save, reload, score - what a deployment does")
path = os.path.join(OUT, "rf_detector.pth")
det.save(path)
again = MWDetector.load(path)
same = np.allclose(again.mw_distance(test.iloc[:50]), det.mw_distance(test.iloc[:50]), rtol=0.3)
print(f"  saved -> examples/outputs/rf_detector.pth ; reload consistent: {same}")
print("  CLI equivalent:  python -m mw_framework.cli score --model examples/outputs/rf_detector.pth --data <csv>")

if HAS_PLT:
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    r = det.risk_score(test)
    ax.hist(r, bins=40, alpha=0.6, label="normal", density=True)
    for t in attacks:
        ax.hist(det.risk_score(anom[types == t]), bins=40, alpha=0.5, label=t, density=True)
    ax.axvline(50, color="k", ls="--", lw=1)
    ax.set_xlabel("MW risk (50 = calibrated threshold)"); ax.set_yticks([])
    ax.legend(fontsize=7); ax.set_title("Risk distribution by attack")
    save(fig, "02_rf_risk.png")

takeaway("""The loud attacks are easy for everyone. Two columns tell the story.
COORDINATED: per-band alarms are weak because no band is out of range; the
learned manifold catches the broken traffic relationship. GNSS_SPOOF: the
L1-L2 link written in the config lifts MW to near-perfect. Physics you know,
plus geometry you learn.""")
