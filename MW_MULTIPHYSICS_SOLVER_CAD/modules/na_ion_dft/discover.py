#!/usr/bin/env python3
"""Discovery step of the SANDIA recipe applied to Na-ion: where does the surrogate fail?
5-fold out-of-fold predictions over all real labels, error tabulated by factor and by metal, plus whether the
surrogate's own uncertainty (ood_score) flags the failures.  Output: discovery.json + printed tables."""
import json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import demo, law_manifold as L
from demo import make_config, features, load_labels, NAMES
from scipy.stats import spearmanr

rows = {r["i"]: r for r in load_labels()}
ids = np.array(sorted(i for i in rows if i < 150))
Y = np.array([[rows[i]["e_bind_eV"], rows[i]["lumo_eV"]] for i in ids])
cfg = [make_config(int(i)) for i in ids]
X = np.array([features(c) for c in cfg]); G = [L.geom(c) for c in cfg]
metal = np.array([c["metal"] for c in cfg])
fac = {"Na-metal distance (A)": np.array([g["dm"] for g in G]),
       "nearest Na-O (A)": np.array([g["d"].min() for g in G]),
       "embedding potential at Na": np.array([g["phi_na"] for g in G]),
       "env. entropy": np.array([demo.features_entropy(c) for c in cfg]),
       "E_bind label (eV)": Y[:, 0]}
oof = np.zeros_like(Y); unc = np.zeros(len(ids))
folds = np.random.default_rng(1).permutation(len(ids)) % 5
for f in range(5):
    te, tr = folds == f, folds != f
    s = demo.make_sur(f, 300, 5).fit(X[tr], Y[tr])
    oof[te] = s.predict(X[te])[0]; unc[te] = s.ood_score(X[te])
err = np.abs(oof - Y)
print(f"[oof] MAE over {len(ids)} labels: E_bind {err[:, 0].mean():.3f} eV, LUMO {err[:, 1].mean():.3f} eV")
out = {"mae": err.mean(0).tolist(), "by_metal": {}, "by_factor": {}}
print("\nBy central metal (MAE eV: E_bind, LUMO; mean |E_bind|):")
for m in NAMES:
    k = metal == m; out["by_metal"][m] = err[k].mean(0).tolist()
    print(f"  {m:2s} n={k.sum():3d}  {err[k, 0].mean():.3f}  {err[k, 1].mean():.3f}   mean E_bind {Y[k, 0].mean():+.2f}")
print("\nBy factor tercile (MAE E_bind / LUMO eV, and share of the 20% worst E_bind errors):")
worst = err[:, 0] >= np.percentile(err[:, 0], 80)
for name, v in fac.items():
    q = np.quantile(v, [1 / 3, 2 / 3]); b = np.digitize(v, q)
    cells = []
    for j in range(3):
        k = b == j
        cells.append((float(v[k].min()), float(v[k].max()), int(k.sum()), err[k, 0].mean(), err[k, 1].mean(), worst[k].mean()))
    out["by_factor"][name] = cells
    print(f"  {name}")
    for j, c in enumerate(cells):
        print(f"     {['low','mid','high'][j]:4s} [{c[0]:7.2f},{c[1]:7.2f}] n={c[2]:3d}  {c[3]:.3f} / {c[4]:.3f}   worst-share {c[5]:.0%}")
r = spearmanr(unc, err[:, 0])
print(f"\nDoes the surrogate's own uncertainty flag the failures? Spearman(ood_score, E_bind error) = {r.correlation:.2f} (p={r.pvalue:.3f})")
hi = unc >= np.percentile(unc, 80)
print(f"  top-20% most uncertain: MAE {err[hi, 0].mean():.3f} vs rest {err[~hi, 0].mean():.3f}")
out["spearman_unc_err"] = float(r.correlation)
json.dump(out, open(os.path.join(HERE, "discovery.json"), "w"), indent=1)
