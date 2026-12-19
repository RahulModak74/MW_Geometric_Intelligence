#!/usr/bin/env python3
"""
SANDIA-style pipeline for Na-ion HE sites (see PLAN.md section 0):

  1  "PyBaMM-like" physics law fitted to REAL PySCF labels (train part only)   -> cheap, closed-form generator
  2  generate a large coverage set from the law (+ residual noise)             -> synthetic training data
  3  train the MW manifold (ensemble surrogate) on the generated data
  4  test on HELD-OUT real PySCF labels (never used for the law fit, training or calibration)

Compared on the same held-out labels: law alone, MW on real labels only, MW on generated data only,
MW on generated + real, and the mean baseline.  Output: law_manifold_results.json
Run:  python3 law_manifold.py [--n-gen 30000] [--quick]
"""
import json, os, sys, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import demo                                                        # noqa: E402
from demo import make_config, features, METALS, NAMES, load_labels   # noqa: E402

KC = 14.3996       # e^2/(4 pi eps0) in eV A


# ───────────────────────── physics law (the generator) ─────────────────────────────────
def geom(c):
    """Geometry quantities the law needs, per config."""
    xyz, na = c["xyz"], c["na"]
    o = [k for k, s in enumerate(c["sym"]) if s == "O"]
    d = np.array([np.linalg.norm(xyz[k] - na) for k in o])
    oxo = np.array([bool(c["is_oxo"][k]) for k in o])
    dm = float(np.linalg.norm(na))
    phi_na = float(np.sum(c["q"] / np.linalg.norm(c["pos"] - na, axis=1)))
    phi_m = float(np.sum(c["q"] / np.linalg.norm(c["pos"], axis=1)))
    return dict(m=NAMES.index(c["metal"]), d=d, oxo=oxo, dm=dm, phi_na=phi_na, phi_m=phi_m)


def ebind_law(theta, g):
    e0, qo, qh, qm = theta[0:5], theta[5:10], theta[10:15], theta[15:20]
    A, rho, cemb = theta[20], theta[21], theta[22]
    m = g["m"]
    q = np.where(g["oxo"], qo[m], qh[m])
    return float(e0[m] - KC * np.sum(q / g["d"]) + A * np.sum(np.exp(-g["d"] / rho)) + KC * qm[m] / g["dm"] + cemb * g["phi_na"])


def fit_ebind(G, y):
    from scipy.optimize import least_squares
    th0 = np.r_[np.zeros(5), np.full(5, 0.3), np.full(5, 0.2), np.full(5, 0.5), 50.0, 0.4, 0.5]
    lo = np.r_[np.full(5, -30), np.zeros(5), np.zeros(5), np.zeros(5), 0.0, 0.2, -5]
    hi = np.r_[np.full(5, 30), np.full(5, 3), np.full(5, 3), np.full(5, 3), 5000.0, 1.0, 5]
    prior = 0.02                                                     # weak ridge toward th0 keeps it physical
    f = lambda th: np.r_[[ebind_law(th, g) - t for g, t in zip(G, y)], prior * (th - th0)]
    return least_squares(f, th0, bounds=(lo, hi), max_nfev=400).x


def lumo_feats(g):
    oh = np.zeros(5); oh[g["m"]] = 1
    return np.r_[oh, g["phi_na"], g["phi_m"], 1.0 / g["dm"], g["d"].min()]


def mae(a, b):
    return np.abs(np.asarray(a) - np.asarray(b)).mean(axis=0)


def main():
    import argparse
    ap = argparse.ArgumentParser(); ap.add_argument("--n-gen", type=int, default=30000); ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    from sklearn.linear_model import RidgeCV

    rows = {r["i"]: r for r in load_labels()}
    ids = np.array(sorted(i for i in rows if i < 150))
    perm = np.random.default_rng(0).permutation(len(ids))
    nte = max(10, len(ids) // 4)
    test, train = ids[perm[:nte]], ids[perm[nte:]]
    nv = max(5, len(train) // 6)
    val, fit = train[:nv], train[nv:]                              # val: only used to calibrate the manifold's sigma
    Y = lambda S: np.array([[rows[i]["e_bind_eV"], rows[i]["lumo_eV"]] for i in S])
    Cfg = {i: make_config(int(i)) for i in ids}
    Gm = {i: geom(Cfg[i]) for i in ids}
    print(f"[data] real PySCF labels: {len(ids)} (law fit {len(fit)} + val {len(val)} + HELD-OUT test {len(test)})")

    # 1 ── fit the law on real labels (fit part only)
    t = time.time()
    th = fit_ebind([Gm[i] for i in fit], Y(fit)[:, 0])
    lin = RidgeCV(alphas=np.logspace(-3, 2, 12)).fit(np.array([lumo_feats(Gm[i]) for i in fit]), Y(fit)[:, 1])
    law = lambda g: np.array([ebind_law(th, g), float(lin.predict(lumo_feats(g)[None])[0])])
    p_fit = np.array([law(Gm[i]) for i in fit]); p_val = np.array([law(Gm[i]) for i in val]); p_te = np.array([law(Gm[i]) for i in test])
    base = mae(Y(test), Y(fit).mean(axis=0))
    r_fit, r_val, r_te = mae(p_fit, Y(fit)), mae(p_val, Y(val)), mae(p_te, Y(test))
    print(f"[1] law fitted in {time.time() - t:.1f} s. MAE eV [E_bind, LUMO]: fit {np.round(r_fit, 3)}, val {np.round(r_val, 3)}, "
          f"HELD-OUT {np.round(r_te, 3)}  (mean baseline {np.round(base, 3)})")
    resid = np.r_[p_fit[:, 0] - Y(fit)[:, 0]], p_fit[:, 1] - Y(fit)[:, 1]
    sig = np.sqrt(np.array([np.mean((p_val - Y(val))[:, 0] ** 2), np.mean((p_val - Y(val))[:, 1] ** 2)]))   # honest noise from val
    print(f"    generator noise sigma (from val residual): E_bind {sig[0]:.3f} eV, LUMO {sig[1]:.3f} eV")

    # 2 ── generate a coverage set from the law
    N = 6000 if a.quick else a.n_gen
    t = time.time()
    gcfg = [make_config(300000 + j) for j in range(N)]
    Xg = np.array([features(c) for c in gcfg])
    rng = np.random.default_rng(5)
    Yg = np.array([law(geom(c)) for c in gcfg]) + rng.normal(size=(N, 2)) * sig
    dt = time.time() - t
    print(f"[2] generated {N:,} labelled configs from the law in {dt:.1f} s ({dt / N * 1e3:.2f} ms each; real DFT ~60-120 s each on 1 core)")

    Xf, Xv, Xt = (np.array([features(Cfg[i]) for i in S]) for S in (fit, val, test))
    Yf, Yv, Yt = Y(fit), Y(val), Y(test)
    ep, mem = (30, 3) if a.quick else (80, 5)
    mk = lambda seed, bs: demo.make_sur(seed, ep, mem, batch_size=bs)
    res = {"n_real": {"fit": int(len(fit)), "val": int(len(val)), "test": int(len(test))}, "n_generated": N,
           "gen_ms_each": dt / N * 1e3, "mean_baseline": base.tolist(), "law": r_te.tolist()}

    def evaluate(name, model, calib=True):
        raw = np.asarray(model.coverage(Xt, Yt))
        if calib:
            model.calibrate(Xv, Yv)
        cal = np.asarray(model.coverage(Xt, Yt))
        m = mae(model.predict(Xt)[0], Yt)
        res[name] = {"mae": m.tolist(), "cov_raw": raw.tolist(), "cov_cal": cal.tolist()}
        print(f"    {name:34s} MAE E_bind {m[0]:.3f} eV, LUMO {m[1]:.3f} eV | +/-2sigma cov raw {np.round(raw, 2)} -> cal {np.round(cal, 2)}", flush=True)

    # 3/4 ── train the manifold variants, test on held-out real labels
    print("[3] MW manifold variants, HELD-OUT real DFT MAE:")
    print(f"    {'mean baseline':34s} MAE E_bind {base[0]:.3f} eV, LUMO {base[1]:.3f} eV")
    print(f"    {'physics law alone':34s} MAE E_bind {r_te[0]:.3f} eV, LUMO {r_te[1]:.3f} eV")
    evaluate("MW real only", mk(1, 16).fit(Xf, Yf))
    evaluate("MW generated only", mk(2, 256).fit(Xg, Yg))
    rep = 10
    evaluate("MW generated + real(x10)", mk(3, 256).fit(np.r_[Xg, np.repeat(Xf, rep, 0)], np.r_[Yg, np.repeat(Yf, rep, 0)]))

    gm = mk(4, 256).fit(Xg, Yg); gm.calibrate(Xv, Yv)
    Xs = np.array([features(make_config(900000 + j)) for j in range(20000)])
    t = time.perf_counter(); gm.predict(Xs); ds = time.perf_counter() - t
    res["screen_20000_s"] = ds
    print(f"[4] manifold screens 20,000 new configs in {ds:.2f} s ({ds / 20000 * 1e6:.0f} us each)")
    json.dump(res, open(os.path.join(HERE, "law_manifold_results.json"), "w"), indent=1)
    print("saved law_manifold_results.json")


if __name__ == "__main__":
    main()
