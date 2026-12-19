#!/usr/bin/env python3
"""Iteration 2 (prior fix): with the contact region now sampled (v2), refit the physics prior on v1+v2 and test
  B  MW on v1+v2 (iteration-1 result)      C  law alone (refit on v1+v2)
  D  law + MW residual (OOF law as prior)  on the SAME held-out v1 labels and failure-map subsets, + v2 stress set."""
import json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import demo, law_manifold as L, bayes_residual as BR
rows = {r["i"]: r for r in demo.load_labels()}
v1 = np.array(sorted(i for i in rows if i < 150))
perm = np.random.default_rng(0).permutation(len(v1)); nte = max(10, len(v1) // 4)
test, train = v1[perm[:nte]], v1[perm[nte:]]; nv = max(5, len(train) // 6); val, fit1 = train[:nv], train[nv:]
v2 = np.array(sorted(i for i in rows if i >= demo.V2_BASE)); v2_test, v2_fit = v2[-20:], v2[:-20]
S = np.r_[fit1, v2_fit]
Y = lambda I: np.array([[rows[i]["e_bind_eV"], rows[i]["lumo_eV"]] for i in I])
X = lambda I: np.array([demo.features(demo.make_config(int(i))) for i in I])
Gm = lambda I: [L.geom(demo.make_config(int(i))) for i in I]
Gt, GS, G2, Gv = Gm(test), Gm(S), Gm(v2_test), Gm(val)
Xt, XS, X2, Xv = X(test), X(S), X(v2_test), X(val); yt, YS, y2, Yv = Y(test), Y(S), Y(v2_test), Y(val)
dm = np.array([g["dm"] for g in Gt]); phi = np.array([g["phi_na"] for g in Gt])
sub = {"all v1 held-out": np.ones(len(test), bool), "close Na (dm<3.3)": dm < 3.3, "high potential (>0.76)": phi > 0.76,
       "repulsive tail (E_bind>-0.12)": yt[:, 0] > -0.12}
out = {}
for lawname, cls in (("23-param law", BR.Law), ("11-param law", BR.LawSmall)):
    law = cls().fit(GS, YS)
    pt, pv, p2 = law(Gt), law(Gv), law(G2)
    po = BR.oof_law(GS, YS, seed=0, cls=cls)
    acc = {k: [] for k in list(sub) + ["v2 stress"]}
    for seed in range(3):
        aug = lambda Xm, P: np.c_[Xm, P]
        m = demo.make_sur(seed, 300, 5).fit(aug(XS, po), YS - po); m.calibrate(aug(Xv, pv), Yv - pv)
        mu = pt + m.predict(aug(Xt, pt))[0]
        for k, msk in sub.items():
            acc[k].append(np.abs(mu[msk] - yt[msk]).mean(0))
        acc["v2 stress"].append(np.abs(p2 + m.predict(aug(X2, p2))[0] - y2).mean(0))
    out[lawname] = {"law_alone": {**{k: np.abs(pt[msk] - yt[msk]).mean(0).tolist() for k, msk in sub.items()},
                                  "v2 stress": np.abs(p2 - y2).mean(0).tolist()},
                    "law+MW": {k: [np.mean(v, 0).tolist(), np.std(v, 0).tolist()] for k, v in acc.items()}}
prev = json.load(open(os.path.join(HERE, "iterate_data_fix.json")))["B v1 + v2 (data fix)"]
print("\nMAE eV [E_bind, LUMO] on the same held-out labels (iteration-1 model B for reference)")
print(f"{'subset':30s} | {'B: MW v1+v2':^15s} | {'C: 23p law alone':^15s} | {'D: 23p law+MW':^17s} | {'11p law alone':^15s} | {'11p law+MW':^17s}")
f2 = lambda v: f"{v[0]:.3f}, {v[1]:.3f}"
for k in list(sub) + ["v2 stress"]:
    a, b, c, d = out["23-param law"]["law_alone"][k], out["23-param law"]["law+MW"][k][0], out["11-param law"]["law_alone"][k], out["11-param law"]["law+MW"][k][0]
    print(f"{k:30s} | {f2(prev[k][0]):15s} | {f2(a):15s} | {f2(b):17s} | {f2(c):15s} | {f2(d):17s}")
json.dump(out, open(os.path.join(HERE, "iterate_prior_fix.json"), "w"), indent=1)
