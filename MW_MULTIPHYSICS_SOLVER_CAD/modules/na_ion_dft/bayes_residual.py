#!/usr/bin/env python3
"""
Bayesian-style use of the physics law (no 30,000-point synthetic route):

    y(x) = law(x) + residual(x),   law = prior mean (fitted on the SAME k labels only),
                                   residual = MW ensemble trained on real labels, sigma from the ensemble (+ calibration)

Fair small-data protocol: for each label budget k the law AND the residual model see only those k labels.
The residual model is trained on OUT-OF-FOLD law predictions (otherwise the in-sample law residual is too small).
Compared at each k on the same HELD-OUT real labels: law alone, MW real-only, law + MW residual (Bayes).
Run:  python3 bayes_residual.py [--quick]      -> bayes_residual_results.json
"""
import json, os, sys, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import demo                                                        # noqa: E402
import law_manifold as L                                           # noqa: E402
from demo import make_config, features, load_labels                # noqa: E402


def fit_ebind_small(G, y):
    """Parsimonious law (11 params): per-metal offset + SHARED O charges, Na-M charge, repulsion, embedding coupling."""
    from scipy.optimize import least_squares
    expand = lambda p: np.r_[p[0:5], np.full(5, p[5]), np.full(5, p[6]), np.full(5, p[7]), p[8], p[9], p[10]]
    p0 = np.r_[np.zeros(5), 0.3, 0.2, 0.5, 50.0, 0.4, 0.5]
    lo = np.r_[np.full(5, -30), 0, 0, 0, 0, 0.2, -5]; hi = np.r_[np.full(5, 30), 3, 3, 3, 5000, 1.0, 5]
    f = lambda p: np.r_[[L.ebind_law(expand(p), g) - t for g, t in zip(G, y)], 0.05 * (p - p0)]
    return expand(least_squares(f, p0, bounds=(lo, hi), max_nfev=300).x)


class Law:
    """Physics prior fitted on a small label set. small=True -> parsimonious 11-parameter form."""
    small = False

    def fit(self, G, Y):
        from sklearn.linear_model import RidgeCV
        self.th = fit_ebind_small(G, Y[:, 0]) if self.small else L.fit_ebind(G, Y[:, 0])
        self.lin = RidgeCV(alphas=np.logspace(-3, 2, 12)).fit(np.array([L.lumo_feats(g) for g in G]), Y[:, 1])
        return self

    def __call__(self, G):
        e = [L.ebind_law(self.th, g) for g in G]
        l = self.lin.predict(np.array([L.lumo_feats(g) for g in G]))
        return np.c_[e, l]


class LawSmall(Law):
    small = True


def oof_law(G, Y, folds=5, seed=0, cls=None):
    k = len(G); out = np.zeros((k, 2))
    idx = np.random.default_rng(seed).permutation(k)
    for f in range(min(folds, k)):
        te = idx[f::min(folds, k)]; tr = np.setdiff1d(idx, te)
        out[te] = (cls or Law)().fit([G[i] for i in tr], Y[tr])([G[i] for i in te])
    return out


def main():
    import argparse
    ap = argparse.ArgumentParser(); ap.add_argument("--quick", action="store_true")
    ap.add_argument("--small", action="store_true", help="use the 11-parameter law"); a = ap.parse_args()
    LawC = LawSmall if a.small else Law
    print("law variant:", "parsimonious (11 params)" if a.small else "original (23 params)")
    rows = {r["i"]: r for r in load_labels()}
    ids = np.array(sorted(i for i in rows if i < 150))
    perm = np.random.default_rng(0).permutation(len(ids))           # identical split to law_manifold.py
    nte = max(10, len(ids) // 4)
    test, train = ids[perm[:nte]], ids[perm[nte:]]
    nv = max(5, len(train) // 6)
    val, fit = train[:nv], train[nv:]
    Y = lambda S: np.array([[rows[i]["e_bind_eV"], rows[i]["lumo_eV"]] for i in S])
    cfg = {i: make_config(int(i)) for i in ids}
    G = {i: L.geom(cfg[i]) for i in ids}
    F = {i: features(cfg[i]) for i in ids}
    Gt, Gv = [G[i] for i in test], [G[i] for i in val]
    Xt, Xv = np.array([F[i] for i in test]), np.array([F[i] for i in val])
    Yt, Yv = Y(test), Y(val)
    ep, mem, reps = (60, 3, 2) if a.quick else (300, 5, 3)
    sizes = [k for k in (10, 20, 40, len(fit)) if k <= len(fit)]
    print(f"[data] fit pool {len(fit)}, val(calibration only) {len(val)}, HELD-OUT test {len(test)}; budgets {sizes}, {reps} repeats")
    print("    MAE eV [E_bind, LUMO]  (mean over repeats)\n    k  |  law alone     | MW real-only   | law + MW residual (Bayes)  | Bayes +/-2sigma cov raw->cal")
    res = {"sizes": sizes, "law": [], "mw": [], "bayes": [], "cov_raw": [], "cov_cal": [], "test_n": int(len(test))}
    for k in sizes:
        acc = {"law": [], "mw": [], "bayes": [], "raw": [], "cal": []}
        for rep in range(reps if k < len(fit) else 1):
            S = np.random.default_rng(100 * k + rep).choice(fit, k, replace=False)
            GS, YS, XS = [G[i] for i in S], Y(S), np.array([F[i] for i in S])
            law = LawC().fit(GS, YS)
            pt, pv = law(Gt), law(Gv)
            acc["law"].append(np.abs(pt - Yt).mean(0))
            m = demo.make_sur(rep, ep, mem).fit(XS, YS); m.calibrate(Xv, Yv)
            acc["mw"].append(np.abs(m.predict(Xt)[0] - Yt).mean(0))
            po = oof_law(GS, YS, seed=rep, cls=LawC)                              # out-of-fold prior for training residuals
            aug = lambda X, P: np.c_[X, P]
            b = demo.make_sur(rep + 50, ep, mem).fit(aug(XS, po), YS - po)
            b.calibrate(aug(Xv, pv), Yv - pv)
            raw = np.asarray(demo.make_sur(rep + 50, ep, mem).fit(aug(XS, po), YS - po).coverage(aug(Xt, pt), Yt - pt))
            mu_r, _ = b.predict(aug(Xt, pt))
            acc["bayes"].append(np.abs(pt + mu_r - Yt).mean(0))
            acc["raw"].append(raw); acc["cal"].append(np.asarray(b.coverage(aug(Xt, pt), Yt - pt)))
        mean = {n: np.mean(v, axis=0) for n, v in acc.items()}
        for n in ("law", "mw", "bayes"):
            res[n].append(mean[n].tolist())
        res["cov_raw"].append(mean["raw"].tolist()); res["cov_cal"].append(mean["cal"].tolist())
        f = lambda v: f"{v[0]:.3f}, {v[1]:.3f}"
        print(f"  {k:3d} | {f(mean['law'])} | {f(mean['mw'])} | {f(mean['bayes'])}"
              f"            | {np.round(mean['raw'], 2)} -> {np.round(mean['cal'], 2)}", flush=True)
    json.dump(res, open(os.path.join(HERE, "bayes_residual_small_results.json" if a.small else "bayes_residual_results.json"), "w"), indent=1)
    print("saved results json")


if __name__ == "__main__":
    main()
