#!/usr/bin/env python3
"""
MW demo for "Smart Data-Driven Device Engineering for High-Entropy Sodium-Ion Electrodes"
(ML-assisted DFT screening of Na-ion cathode sites).  One command, a few minutes on a laptop CPU:

    python3 run_demo.py            # live DFT on 3 new configs + trained surrogate + 20,000-config screen + figure
    python3 run_demo.py --live 0   # skip the live DFT (cached labels only)
    python3 run_demo.py --quick    # smaller ensemble, faster

What you see
  1. REAL DFT (PySCF, PBE/def2-SVP) runs live on configs the surrogate has never seen, in the background.
  2. Meanwhile the MW surrogate (trained on 270 cached real DFT labels) predicts those same configs with an error bar.
  3. The live DFT answers arrive and are compared with the predictions (blind test).
  4. Accuracy on held-out real labels vs simple baselines; are the error bars honest (coverage)?
  5. 20,000 new configurations screened in about a second; the uncertain ones are queued for the next DFT batch.
  6. A scope table: what this covers from the project description and what it does not.
Honest scope: Na+ site affinity and a redox-level indicator on small oxo-hydroxo clusters of Ti, Zr, V, Nb, Mo with a
point-charge environment that mimics high-entropy disorder. Not periodic DFT, not a voltage, no MD. See README_NA_ION.md.
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")          # one thread per DFT worker (set before pyscf loads)
import argparse, json, sys, time
import multiprocessing as mp
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import demo, law_manifold as L                                              # noqa: E402

LIVE_BASE = 600000                                                          # unseen ids (never in the label file)


def hr(t):
    print("\n" + "=" * 100 + f"\n{t}\n" + "=" * 100, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--live", type=int, default=3, help="number of fresh live DFT jobs (0 to skip)")
    ap.add_argument("--quick", action="store_true"); ap.add_argument("--screen", type=int, default=20000)
    a = ap.parse_args()
    epochs, members = (120, 3) if a.quick else (300, 5)

    # ── 1. start live DFT first (workers fork before torch is touched) ───────────────────────────────
    live_ids = [LIVE_BASE + k for k in range(a.live)]
    pool, jobs = None, []
    if live_ids:
        hr(f"1. LIVE DFT: {len(live_ids)} new configurations, real PySCF (PBE/def2-SVP), running in the background")
        pool = mp.get_context("fork").Pool(len(live_ids))
        jobs = [pool.apply_async(demo.label_worker, ((i, "def2-svp"),)) for i in live_ids]
        for i in live_ids:
            c = demo.make_config(i)
            print(f"   cfg {i}: {c['metal']} cluster + Na+, {len(c['pos'])} environment charges  -> DFT started", flush=True)

    # ── 2. load cached labels, split exactly as in the study, train the surrogate ────────────────────
    rows = {r["i"]: r for r in demo.load_labels()}
    v1 = np.array(sorted(i for i in rows if i < 150))
    perm = np.random.default_rng(0).permutation(len(v1)); nte = max(10, len(v1) // 4)
    test, train = v1[perm[:nte]], v1[perm[nte:]]; nv = max(5, len(train) // 6); val, fit1 = train[:nv], train[nv:]
    v2 = np.array(sorted(i for i in rows if demo.V2_BASE <= i < demo.V3_BASE)); v2_fit = v2[:-20]
    v3 = np.array(sorted(i for i in rows if demo.V3_BASE <= i < LIVE_BASE)); v3_fit = v3[:-40]
    fit = np.r_[fit1, v2_fit, v3_fit]
    Y = lambda I: np.array([[rows[i]["e_bind_eV"], rows[i]["lumo_eV"]] for i in I])
    cf = {int(i): demo.make_config(int(i)) for i in np.r_[fit, val, test]}
    XP = lambda I: np.array([demo.features(cf[int(i)] if int(i) in cf else demo.make_config(int(i)), phys=True) for i in I])
    hr(f"2. TRAIN the MW surrogate on {len(fit)} real DFT labels  (held out: {len(test)} labels it never sees; {len(val)} for calibration)")
    t0 = time.time()
    sur = demo.make_sur(0, epochs, members).fit(XP(fit), Y(fit)); sur.calibrate(XP(val), Y(val))
    print(f"   trained ensemble of {members} in {time.time() - t0:.0f} s on CPU; error bars calibrated on {len(val)} separate labels", flush=True)
    # redox-level indicator (LUMO): closed-form electrostatic law, which beat the network in our tests
    from sklearn.linear_model import RidgeCV
    lg = lambda I: [L.geom(cf[int(i)] if int(i) in cf else demo.make_config(int(i))) for i in I]
    lumo_law = RidgeCV(alphas=np.logspace(-3, 2, 12)).fit(np.array([L.lumo_feats(g) for g in lg(fit)]), Y(fit)[:, 1])
    lumo_sd = float(np.std(lumo_law.predict(np.array([L.lumo_feats(g) for g in lg(val)])) - Y(val)[:, 1]))

    # ── 3. predict the live configs BEFORE the DFT answers are shown ────────────────────────────────
    if live_ids:
        hr("3. BLIND TEST: surrogate predicts the live configs, then real DFT answers arrive")
        Xl = XP(live_ids); mu, sd = sur.predict(Xl)
        lumo_pred = lumo_law.predict(np.array([L.lumo_feats(g) for g in lg(live_ids)]))
        print("   predictions made (before DFT finished):")
        for k, i in enumerate(live_ids):
            print(f"     cfg {i} {demo.make_config(i)['metal']:2s}  E_bind {mu[k, 0]:+.2f} +/- {2 * sd[k, 0]:.2f} eV (2 sigma)   LUMO {lumo_pred[k]:.1f} +/- {2 * lumo_sd:.1f} eV", flush=True)
        t0 = time.time(); res = [j.get() for j in jobs]; pool.close()
        print(f"   DFT answers (waited {time.time() - t0:.0f} s more):")
        for k, r in enumerate(res):
            if not r.get("ok"):
                print(f"     cfg {r['i']}: DFT did not converge ({r.get('err', 'SCF')}); excluded"); continue
            inside = abs(r["e_bind_eV"] - mu[k, 0]) <= 2 * sd[k, 0]
            print(f"     cfg {r['i']}  DFT E_bind {r['e_bind_eV']:+.2f} eV  vs predicted {mu[k, 0]:+.2f}  |err| {abs(r['e_bind_eV'] - mu[k, 0]):.2f} eV  "
                  f"{'inside' if inside else 'OUTSIDE'} the 2-sigma bar;  DFT took {r['sec']:.0f} s;  LUMO DFT {r['lumo_eV']:.1f} vs {lumo_pred[k]:.1f}")
        json.dump(res, open(os.path.join(HERE, "live_results.json"), "w"), indent=1)

    # ── 4. accuracy on held-out real labels ──────────────────────────────────────────────────────
    hr("4. ACCURACY on held-out real DFT labels the surrogate never saw")
    Xt, yt = XP(test), Y(test)
    pm, ps = sur.predict(Xt)
    base_mean = np.abs(yt[:, 0] - Y(fit)[:, 0].mean())
    from sklearn.linear_model import RidgeCV as R2
    Xb = lambda I: np.array([demo.features(cf[int(i)]) for i in I]); cols = list(range(5)) + [-2, -1]
    ridge = R2(alphas=np.logspace(-3, 2, 12)).fit(Xb(fit)[:, cols], Y(fit)[:, 0])
    base_ridge = np.abs(yt[:, 0] - ridge.predict(Xb(test)[:, cols]))
    err = np.abs(yt[:, 0] - pm[:, 0])
    print(f"   Na+ affinity (E_bind), {len(test)} held-out labels, MAE in eV:")
    print(f"      predict-the-average              {base_mean.mean():.3f}")
    print(f"      closed-form baseline (ridge)     {base_ridge.mean():.3f}")
    print(f"      MW surrogate                     {err.mean():.3f}   (median {np.median(err):.3f})   chemical accuracy is 0.043 eV: we are not there")
    cov = float(np.mean(np.abs(yt[:, 0] - pm[:, 0]) <= 2 * ps[:, 0]))
    print(f"   honest error bars: the +/-2 sigma interval contains the DFT answer {cov:.0%} of the time (target 95%)")
    lm = np.abs(lumo_law.predict(np.array([L.lumo_feats(g) for g in lg(test)])) - yt[:, 1])
    print(f"   redox-level indicator (LUMO): closed-form law MAE {lm.mean():.3f} eV vs predict-the-average {np.abs(yt[:, 1] - Y(fit)[:, 1].mean()).mean():.3f} eV")

    # ── 5. screening ─────────────────────────────────────────────────────────────────────────────
    hr(f"5. SCREEN {a.screen:,} new virtual configurations (no DFT)")
    # unseen virtual candidates: half drawn like the original family, half like the wider-coverage family
    cid = [250000 + j if j % 2 == 0 else 450000 + j for j in range(a.screen)]
    cand = [demo.make_config(i) for i in cid]
    Xs = np.array([demo.features(c, phys=True) for c in cand])
    t0 = time.perf_counter(); mu, sd = sur.predict(Xs); dt = time.perf_counter() - t0
    mean_dft = float(np.mean([r["sec"] for r in rows.values() if r.get("ok")]))
    print(f"   surrogate: {dt:.2f} s for {a.screen:,} configs ({dt / a.screen * 1e6:.0f} microseconds each)")
    print(f"   DFT for the same job at the measured {mean_dft:.0f} s per config on one core: about {a.screen * mean_dft / 3600:,.0f} CPU-hours")
    ood = sur.ood_score(Xs); ood_ref = sur.ood_score(np.r_[XP(val), XP(test)]); inside = ood <= np.percentile(ood_ref, 95)   # reference = labels the model did NOT train on
    print(f"   {inside.mean():.0%} of the screened configs lie inside the surrogate's training domain; the rest are flagged, not trusted")
    order = [j for j in np.argsort(mu[:, 0]) if inside[j]][:5]
    print("   strongest predicted Na+ affinity among in-domain configs (E_bind, 2-sigma):")
    for j in order:
        print(f"      cfg {cid[j]}  {cand[j]['metal']:2s}  {mu[j, 0]:+.2f} +/- {2 * sd[j, 0]:.2f} eV")
    queue = np.argsort(-ood)[:10]
    print(f"   next DFT batch (active-learning queue, most uncertain): {[cid[int(j)] for j in queue]}")

    # ── 6. figure ────────────────────────────────────────────────────────────────────────────────
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.4))
    ax[0].errorbar(yt[:, 0], pm[:, 0], yerr=2 * ps[:, 0], fmt="o", ms=4, alpha=.7, capsize=2)
    lo, hi = min(yt[:, 0].min(), pm[:, 0].min()) - .3, max(yt[:, 0].max(), pm[:, 0].max()) + .3
    ax[0].plot([lo, hi], [lo, hi], "k--", lw=1); ax[0].set(xlabel="DFT E_bind (eV), held-out", ylabel="MW prediction (eV)",
                                                            title=f"Held-out: MAE {err.mean():.2f} eV, 2-sigma coverage {cov:.0%}")
    ax[1].hist(mu[inside, 0], bins=60, alpha=.8, label="in-domain"); ax[1].hist(mu[~inside, 0], bins=60, alpha=.6, label="flagged (outside training domain)")
    ax[1].set(xlabel="predicted E_bind (eV)", ylabel="configs", title=f"{a.screen:,} configs screened in {dt:.1f} s"); ax[1].legend()
    fig.tight_layout(); fig.savefig(os.path.join(HERE, "demo_output.png"), dpi=130)
    print(f"\n   figure saved: {os.path.join(HERE, 'demo_output.png')}")

    hr("6. WHAT THIS COVERS FROM THE PROJECT DESCRIPTION, AND WHAT IT DOES NOT")
    for item, status in [
        ("ML-assisted computational screening of cathode candidates", "DONE here: screen in seconds, flags what it cannot trust"),
        ("Atomistic modelling + DFT calculations", "PARTIAL: real DFT (PySCF) on Na+ / oxo-hydroxo clusters; periodic VASP/QE needs your structures"),
        ("Local distortion / high-entropy disorder", "PARTIAL: random distortion and mixed-metal environment (point charges); a true multi-metal lattice needs periodic data"),
        ("Electrochemical properties (voltage)", "MISSING: only Na+ affinity and a redox-level indicator; voltage needs the reduced state and a periodic host"),
        ("Molecular dynamics / ML potentials", "MISSING: not built; would sit on your MD/potential data"),
        ("Calibrated uncertainty and what to run next", "DONE here: honest error bars + a ranked next-DFT queue"),
        ("COMSOL / device-level multiphysics", "MISSING"),
        ("Comparison with experiment", "MISSING: needs experimental Na-ion data from you")]:
        print(f"   {item:60s} {status}")


if __name__ == "__main__":
    main()
