#!/usr/bin/env python3
"""Iteration retest (SANDIA pattern: test -> defect -> fix data -> RETEST -> stock-take -> fix prior -> RETEST).
Same held-out v1 labels as law_manifold.py / bayes_residual.py (identical split), plus a v2 stress set.
  A  train on v1 only            B  train on v1 + v2 (data fix)
Reports MAE on: all held-out v1, its failure-map subsets (close Na contact, high embedding potential, repulsive tail),
and the v2 stress set; 3 seeds (mean +/- sd) so a difference can be judged against noise.  Output: iterate_<tag>.json
Run:  python3 iterate.py --tag data_fix"""
import argparse, json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import demo, law_manifold as L
ap = argparse.ArgumentParser(); ap.add_argument("--tag", default="data_fix"); ap.add_argument("--seeds", type=int, default=3)
a = ap.parse_args()

rows = {r["i"]: r for r in demo.load_labels()}
v1 = np.array(sorted(i for i in rows if i < 150))
perm = np.random.default_rng(0).permutation(len(v1)); nte = max(10, len(v1) // 4)
test, train = v1[perm[:nte]], v1[perm[nte:]]; nv = max(5, len(train) // 6); val, fit1 = train[:nv], train[nv:]
v2 = np.array(sorted(i for i in rows if i >= demo.V2_BASE)); v2_test, v2_fit = v2[-20:], v2[:-20]
Y = lambda S: np.array([[rows[i]["e_bind_eV"], rows[i]["lumo_eV"]] for i in S])
X = lambda S: np.array([demo.features(demo.make_config(int(i))) for i in S])
Gm = lambda S: [L.geom(demo.make_config(int(i))) for i in S]
print(f"[data] v1 fit {len(fit1)}, val {len(val)}, v1 HELD-OUT {len(test)}; v2 fit {len(v2_fit)}, v2 stress test {len(v2_test)}")
gt = Gm(test)
dm = np.array([g["dm"] for g in gt]); phi = np.array([g["phi_na"] for g in gt]); yt = Y(test)
subsets = {"all v1 held-out": np.ones(len(test), bool), "close Na (dm<3.3)": dm < 3.3,
           "high potential (>0.76)": phi > 0.76, "repulsive tail (E_bind>-0.12)": yt[:, 0] > -0.12}
Xt, Xv, Yv, X2, Y2 = X(test), X(val), Y(val), X(v2_test), Y(v2_test)
res = {}
for name, S in (("A v1 only", fit1), ("B v1 + v2 (data fix)", np.r_[fit1, v2_fit])):
    Xs, Ys = X(S), Y(S); acc = {k: [] for k in list(subsets) + ["v2 stress"]}; cov = []
    for seed in range(a.seeds):
        m = demo.make_sur(seed, 300, 5).fit(Xs, Ys); m.calibrate(Xv, Yv)
        p = m.predict(Xt)[0]
        for k, msk in subsets.items():
            acc[k].append(np.abs(p[msk] - yt[msk]).mean(0))
        acc["v2 stress"].append(np.abs(m.predict(X2)[0] - Y2).mean(0)); cov.append(np.asarray(m.coverage(Xt, yt)))
    res[name] = {k: [np.mean(v, 0).tolist(), np.std(v, 0).tolist()] for k, v in acc.items()}
    res[name]["cov_cal"] = np.mean(cov, 0).tolist(); res[name]["n_train"] = int(len(S))
print("\nMAE eV [E_bind, LUMO], mean +/- sd over seeds")
print(f"{'subset':32s} {'n':>3s} | {'A: v1 only':^26s} | {'B: + v2 data':^26s}")
for k in list(subsets) + ["v2 stress"]:
    n = int(subsets[k].sum()) if k in subsets else len(v2_test)
    f = lambda r: f"{r[0][0]:.3f}+/-{r[1][0]:.3f}, {r[0][1]:.3f}+/-{r[1][1]:.3f}"
    print(f"{k:32s} {n:3d} | {f(res['A v1 only'][k]):26s} | {f(res['B v1 + v2 (data fix)'][k]):26s}")
print("calibrated +/-2sigma coverage on v1 held-out: A", np.round(res["A v1 only"]["cov_cal"], 2), "B", np.round(res["B v1 + v2 (data fix)"]["cov_cal"], 2))

# prior check (needed for the prior-fix iteration): did the fitted law move away from its starting values?
th = L.fit_ebind(Gm(fit1), Y(fit1)[:, 0])
th0 = np.r_[np.zeros(5), np.full(5, 0.3), np.full(5, 0.2), np.full(5, 0.5), 50.0, 0.4, 0.5]
names = [f"e0_{m}" for m in demo.NAMES] + [f"qO_{m}" for m in demo.NAMES] + [f"qOH_{m}" for m in demo.NAMES] + [f"qM_{m}" for m in demo.NAMES] + ["A", "rho", "c_emb"]
moved = [(n, float(t0), float(t)) for n, t0, t in zip(names, th0, th) if abs(t - t0) > 1e-3 * max(1, abs(t0))]
print(f"\n[prior check] law parameters moved from start: {len(moved)}/{len(th)}; unmoved (inert): {[n for n in names if n not in [m[0] for m in moved]]}")
res["prior_params"] = dict(zip(names, th.tolist()))
# QC summary
qc = [r for r in rows.values() if "qc_ok" in r]
print(f"[label QC] repulsive-tail labels re-solved with a second guess: {len(qc)}; inconsistent: {[ (r['i'], round(r['qc_dE_mHa'],2)) for r in qc if not r['qc_ok']]}")
json.dump(res, open(os.path.join(HERE, f"iterate_{a.tag}.json"), "w"), indent=1)
