#!/usr/bin/env python3
"""Iteration 3: extreme-contact data (v3) + physics-featurised inputs.  Same v1 held-out labels as before, plus
v3 TEST = last 40 v3 labels (never trained on; ~60% in the repulsive tail) so the tail has real statistics.
Models: B  v1+v2 base features (iteration 1)   E  v1+v2+v3train base features   F  v1+v2+v3train physics features
Metrics: MAE and median AE (E_bind, LUMO), 3 seeds."""
import json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import demo, law_manifold as L
rows = {r["i"]: r for r in demo.load_labels()}
v1 = np.array(sorted(i for i in rows if i < 150))
perm = np.random.default_rng(0).permutation(len(v1)); nte = max(10, len(v1) // 4)
test, train = v1[perm[:nte]], v1[perm[nte:]]; nv = max(5, len(train) // 6); val, fit1 = train[:nv], train[nv:]
v2 = np.array(sorted(i for i in rows if demo.V2_BASE <= i < demo.V3_BASE)); v2_test, v2_fit = v2[-20:], v2[:-20]
v3 = np.array(sorted(i for i in rows if i >= demo.V3_BASE)); v3_test, v3_fit = v3[-40:], v3[:-40]
Y = lambda I: np.array([[rows[i]["e_bind_eV"], rows[i]["lumo_eV"]] for i in I])
def XF(I, phys): return np.array([demo.features(demo.make_config(int(i)), phys=phys) for i in I])
print(f"[data] v1 fit {len(fit1)}, val {len(val)}, v1 HELD-OUT {len(test)}; v2 fit {len(v2_fit)}, v2 test {len(v2_test)}; v3 fit {len(v3_fit)}, v3 TEST {len(v3_test)}")
sets = {"v1 held-out (37)": test, "v2 stress (20)": v2_test, "v3 tail test (40)": v3_test}
dmin3 = np.array([L.geom(demo.make_config(int(i)))["d"].min() for i in v3_test]); tail = dmin3 <= 2.2
out = {}
for name, S, phys in (("B v1+v2 base", np.r_[fit1, v2_fit], False), ("E +v3 base", np.r_[fit1, v2_fit, v3_fit], False),
                      ("F +v3 physics feats", np.r_[fit1, v2_fit, v3_fit], True)):
    Xs, Ys = XF(S, phys), Y(S); Xv, Yv = XF(val, phys), Y(val)
    r = {k: [] for k in list(sets) + ["v3 tail-only (Na-O<=2.2)"]}
    for seed in range(3):
        m = demo.make_sur(seed, 300, 5).fit(Xs, Ys); m.calibrate(Xv, Yv)
        for k, I in sets.items():
            e = np.abs(m.predict(XF(I, phys))[0] - Y(I)); r[k].append(np.r_[e.mean(0), np.median(e, 0)])
        e = np.abs(m.predict(XF(v3_test, phys))[0] - Y(v3_test))[tail]; r["v3 tail-only (Na-O<=2.2)"].append(np.r_[e.mean(0), np.median(e, 0)])
    out[name] = {k: np.mean(v, 0).tolist() for k, v in r.items()}
    out[name]["sd_first"] = {k: float(np.std([x[0] for x in v])) for k, v in r.items()}
print(f"\ntail share in v3 TEST: {int(tail.sum())}/{len(tail)}.  Cells: MAE E_bind, MAE LUMO | median E_bind, median LUMO (eV)")
for k in list(sets) + ["v3 tail-only (Na-O<=2.2)"]:
    print(f"{k}")
    for name in out:
        v = out[name][k]; print(f"   {name:22s} {v[0]:.3f} {v[1]:.3f} | {v[2]:.3f} {v[3]:.3f}   (sd of E_bind MAE over seeds {out[name]['sd_first'][k]:.3f})")
json.dump(out, open(os.path.join(HERE, "iterate3.json"), "w"), indent=1)
