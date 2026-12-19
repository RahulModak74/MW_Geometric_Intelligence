#!/usr/bin/env python3
"""
MW demo: smart data-driven screening for high-entropy Na-ion electrode sites (PySCF labels).
See PLAN.md for scope, caveats and hand-off.  Subcommands:

  label   generate real PySCF DFT labels (resumable, multiprocess)       -> data/labels.jsonl
  study   surrogate learning curve, calibration, leave-one-metal-out,
          20,000-config screening                                         -> results.json, screen_result.npz
  all     label then study
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")      # one thread per PySCF worker (set before pyscf loads)
import argparse, json, sys, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data", "labels.jsonl")
MWQC_ROOT = os.environ.get("MWQC_ROOT", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "quantum_sparse"))   # mwqc toolkit (vendored in MW_Multiphysics_Solver/modules/quantum_sparse)
sys.path.insert(0, MWQC_ROOT)
HA_EV = 27.211386

# metal: (n_oxo, M-OH A, M=O A, formal valence, Pauling chi, ionic radius A)
METALS = {"Ti": (0, 1.85, 0.00, 4, 1.54, 0.42), "Zr": (0, 2.00, 0.00, 4, 1.33, 0.59),
          "V": (1, 1.80, 1.58, 5, 1.63, 0.355), "Nb": (1, 1.95, 1.72, 5, 1.60, 0.48),
          "Mo": (2, 1.92, 1.70, 6, 2.16, 0.41)}
NAMES = list(METALS)
TET = np.array([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]], float) / np.sqrt(3)


# ───────────────────────── configuration generator (cheap, deterministic in i) ──────────────
V2_BASE = 400000                       # ids >= this use generator v2 (coverage-driven); ids below are v1, unchanged
V2_METALS = ["Zr", "Mo", "Ti", "V", "Nb", "Zr", "Mo"]            # N4: oversample the hardest metals
V2_NA_STRATA = [(2.6, 3.2), (3.2, 3.7), (3.7, 4.3)]               # N1: Na-M radial strata, close contact weighted 50%


V3_BASE = 500000                       # ids >= this: generator v3 = v2 + deliberate extreme close contacts (Na-O 1.9-2.2 A)


def make_config(i, sigma=0.05):
    if i >= V2_BASE:
        return make_config_v2(i, sigma)
    return _make_config_v1(i, sigma)


def make_config_v2(i, sigma=0.05):
    """Generator v2: addresses N1 (close Na contacts, repulsive tail), N2 (wider embedding potential), N4 (Zr/Mo).
    Same cluster family as v1; differs only in how Na, the embedding and the metal are drawn."""
    rng = np.random.default_rng(7000 + i)
    extreme = i >= V3_BASE and rng.random() < 0.6            # v3: 60% of configs aim at the repulsive tail
    metal = V2_METALS[i % len(V2_METALS)]
    n_oxo, r_oh, r_o, val, chi, rad = METALS[metal]
    sym, xyz, is_oxo = [metal], [np.zeros(3)], [False]
    for k in range(4):
        d = TET[k]
        if k < n_oxo:
            sym.append("O"); xyz.append(r_o * d); is_oxo.append(True)
        else:
            sym.append("O"); xyz.append(r_oh * d); is_oxo.append(False)
            u = rng.normal(size=3); u -= u.dot(d) * d; u /= np.linalg.norm(u)
            sym.append("H"); xyz.append(r_oh * d + 0.97 * (0.5 * d + 0.866 * u)); is_oxo.append(False)
    xyz = np.array(xyz) + rng.normal(scale=sigma, size=(len(xyz), 3))
    ox = [k for k, s_ in enumerate(sym) if s_ == "O"]
    for _ in range(200):                                              # Na over an O-O edge, stratified radius, no overlaps
        pair = rng.choice(4, 2, replace=False)
        mid = TET[pair[0]] + TET[pair[1]]; mid /= np.linalg.norm(mid)
        lo, hi = V2_NA_STRATA[rng.choice(3, p=[0.5, 0.25, 0.25])]
        na = mid * (rng.uniform(2.2, 3.0) if extreme else rng.uniform(lo, hi)) + rng.normal(scale=0.15, size=3)
        dmin = min(np.linalg.norm(xyz[k] - na) for k in ox)
        if dmin >= 1.9 and np.linalg.norm(na) >= 2.5 and (not extreme or dmin <= 2.2):
            break
    comp = rng.dirichlet(np.ones(len(NAMES)) * rng.choice([0.3, 1.0, 5.0]))
    nn = int(rng.integers(6, 11))                                     # N2: 6-10 neighbours, wider charge scale
    nb = rng.choice(len(NAMES), nn, p=comp)
    scale = rng.uniform(0.10, 0.25)
    q = np.array([scale * METALS[NAMES[j]][3] for j in nb])
    pos = []
    while len(pos) < nn:
        v = rng.normal(size=3); v = v / np.linalg.norm(v) * rng.uniform(3.6, 5.5)
        if min(np.linalg.norm(xyz - v, axis=1).min(), np.linalg.norm(na - v)) > 3.5:
            pos.append(v)
    return dict(i=i, metal=metal, sym=sym, xyz=xyz, na=na, is_oxo=np.array(is_oxo), nb=nb, q=q, pos=np.array(pos))


def _make_config_v1(i, sigma=0.05):
    rng = np.random.default_rng(1000 + i)
    metal = NAMES[i % len(NAMES)]
    n_oxo, r_oh, r_o, val, chi, rad = METALS[metal]
    sym, xyz, is_oxo = [metal], [np.zeros(3)], [False]
    for k in range(4):
        d = TET[k]
        if k < n_oxo:
            sym.append("O"); xyz.append(r_o * d); is_oxo.append(True)
        else:
            sym.append("O"); xyz.append(r_oh * d); is_oxo.append(False)
            u = rng.normal(size=3); u -= u.dot(d) * d; u /= np.linalg.norm(u)
            sym.append("H"); xyz.append(r_oh * d + 0.97 * (0.5 * d + 0.866 * u)); is_oxo.append(False)
    xyz = np.array(xyz) + rng.normal(scale=sigma, size=(len(xyz), 3))      # local lattice distortion
    pair = rng.choice(4, 2, replace=False)                                   # Na sits over an O-O edge
    mid = TET[pair[0]] + TET[pair[1]]; mid /= np.linalg.norm(mid)
    na = mid * rng.uniform(3.1, 3.7) + rng.normal(scale=0.25, size=3)
    # high-entropy environment: random composition over the 5 metals, 6 point-charge neighbours
    comp = rng.dirichlet(np.ones(len(NAMES)) * rng.choice([0.3, 1.0, 5.0]))
    nb = rng.choice(len(NAMES), 6, p=comp)
    q = np.array([0.15 * METALS[NAMES[j]][3] for j in nb])
    pos = []
    while len(pos) < 6:
        v = rng.normal(size=3); v = v / np.linalg.norm(v) * rng.uniform(4.2, 5.5)
        if min(np.linalg.norm(xyz - v, axis=1).min(), np.linalg.norm(na - v)) > 3.5:
            pos.append(v)
    return dict(i=i, metal=metal, sym=sym, xyz=xyz, na=na, is_oxo=np.array(is_oxo), nb=nb, q=q, pos=np.array(pos))


def features(c, phys=False):
    """Fixed-length descriptor: metal identity/descriptors, Na-site geometry, HE environment."""
    m = METALS[c["metal"]]
    xyz, na = c["xyz"], c["na"]
    ox = [k for k, s in enumerate(c["sym"]) if s == "O"]
    d_na_o = np.array([np.linalg.norm(xyz[k] - na) for k in ox])
    order = np.argsort(d_na_o)
    d_m_o = np.sort([np.linalg.norm(xyz[k]) for k in ox])
    hs = [k for k, s in enumerate(c["sym"]) if s == "H"]
    d_na_h = min(np.linalg.norm(xyz[k] - na) for k in hs) if hs else 6.0
    n_oxo_near = float(sum(c["is_oxo"][ox[j]] for j in order[:2]))
    cnt = np.bincount(c["nb"], minlength=len(NAMES)) / len(c["nb"])
    ent = -float(np.sum(cnt[cnt > 0] * np.log(cnt[cnt > 0])))
    vals = np.array([METALS[NAMES[j]][3] for j in c["nb"]])
    chis = np.array([METALS[NAMES[j]][4] for j in c["nb"]])
    rads = np.array([METALS[NAMES[j]][5] for j in c["nb"]])
    phi_na = float(np.sum(c["q"] / np.linalg.norm(c["pos"] - na, axis=1)))
    phi_m = float(np.sum(c["q"] / np.linalg.norm(c["pos"], axis=1)))
    onehot = [float(c["metal"] == n) for n in NAMES]
    extra = []
    if phys:                                                   # physics-shaped inputs: short-range repulsion and Coulomb sums
        extra = [float(np.exp(-d_na_o / 0.35).sum()), float((1.0 / d_na_o).sum()), float(np.exp(-np.linalg.norm(na) / 0.5)),
                 1.0 / float(np.linalg.norm(na)), float(np.exp(-d_na_h / 0.35))]
    return np.array(extra + onehot + [m[3], m[4], m[5], m[0], *d_na_o[order], np.linalg.norm(na), *d_m_o, d_na_h,
                              n_oxo_near, ent, vals.mean(), vals.std(), chis.mean(), rads.mean(),
                              phi_na, phi_m], float)


# ───────────────────────── DFT label worker ──────────────────────────────────────────────────
def _solve(mol, mm_xyz, mm_q, guess=None):
    from pyscf import dft, qmmm
    mf = dft.RKS(mol).density_fit(); mf.xc = "pbe"; mf.grids.level = 1
    if guess: mf.init_guess = guess
    mf.conv_tol = 1e-7; mf.max_cycle = 120; mf.level_shift = 0.2
    mf = qmmm.mm_charge(mf, mm_xyz, mm_q, unit="Angstrom")
    e = mf.kernel()
    if not mf.converged:                                   # second chance: second-order solver
        mf2 = mf.newton(); mf2.max_cycle = 60
        e = mf2.kernel(); mf = mf2
    return e, mf


def label_worker(args):
    i, basis = args
    t0 = time.time()
    try:
        from pyscf import gto
        c = make_config(i)
        atoms = [(s, tuple(x)) for s, x in zip(c["sym"], c["xyz"])]
        kw = dict(basis=basis, ecp=({k: "def2-svp" for k in ("Zr", "Nb", "Mo")} if "def2" in basis else None), verbose=0)
        mA = gto.M(atom=atoms + [("Na", tuple(c["na"]))], charge=1, **kw)
        mB = gto.M(atom=atoms, charge=0, **kw)
        mC = gto.M(atom=[("Na", tuple(c["na"]))], charge=1, **kw)
        eA, fA = _solve(mA, c["pos"], c["q"])
        eB, fB = _solve(mB, c["pos"], c["q"])
        eC, fC = _solve(mC, c["pos"], c["q"])
        ok = bool(fA.converged and fB.converged and fC.converged)
        qc = {}
        if (eA - eB - eC) * HA_EV > 1.0 and ok:                      # N3: label QC on the repulsive tail, second initial guess
            e2, f2 = _solve(mA, c["pos"], c["q"], guess="huckel")
            qc = dict(qc_dE_mHa=float((e2 - eA) * 1e3), qc_ok=bool(f2.converged and abs(e2 - eA) < 1e-3))
        nocc = mA.nelectron // 2
        eps = np.asarray(fA.mo_energy)
        return dict(i=i, ok=ok, e_bind_eV=(eA - eB - eC) * HA_EV, lumo_eV=float(eps[nocc] * HA_EV),
                    gap_eV=float((eps[nocc] - eps[nocc - 1]) * HA_EV), basis=basis, sec=time.time() - t0, **qc)
    except Exception as ex:                                # never kill the pool
        return dict(i=i, ok=False, err=repr(ex)[:200], basis=basis, sec=time.time() - t0)


def label_ids(ids, basis, workers):
    """Run real DFT on config ids not yet on disk; append to DATA. Returns number of finished jobs."""
    import multiprocessing as mp
    os.makedirs(os.path.dirname(DATA), exist_ok=True)
    done = set()
    if os.path.exists(DATA):
        done = {json.loads(l)["i"] for l in open(DATA) if l.strip()}
    todo = [(int(i), basis) for i in ids if int(i) not in done]
    print(f"[label] {len(done)} already on disk, {len(todo)} to run, {workers} workers, {basis}", flush=True)
    t0 = time.time()
    with mp.get_context("fork").Pool(workers) as pool, open(DATA, "a") as f:
        for k, r in enumerate(pool.imap_unordered(label_worker, todo), 1):
            f.write(json.dumps(r) + "\n"); f.flush()
            tag = f"Eb={r['e_bind_eV']:.2f} eV LUMO={r['lumo_eV']:.2f}" if r.get("ok") else f"FAILED {r.get('err', 'no convergence')}"
            print(f"  [{k}/{len(todo)}] cfg {r['i']} ({make_config(r['i'])['metal']}) {r['sec']:.0f}s {tag}", flush=True)
    print(f"[label] done in {(time.time() - t0) / 60:.1f} min -> {DATA}", flush=True)
    return len(todo)


def cmd_label(a):
    label_ids(range(a.start, a.start + a.n), a.basis, a.workers)


def load_labels():
    rows = [json.loads(l) for l in open(DATA) if l.strip()]
    return [r for r in rows if r.get("ok") and np.isfinite(r["e_bind_eV"])]


# ───────────────────────── closed loop (the "PyBaMM-like" slot: DFT is the generator) ───────────
def kcenter(Z, score, k, top_frac=0.3):
    """Diversity-weighted pick: among the top `top_frac` most uncertain candidates, greedy farthest-point."""
    cand = np.argsort(-score)[:max(k, int(len(score) * top_frac))]
    pick = [cand[0]]
    d = np.linalg.norm(Z[cand] - Z[cand[0]], axis=1)
    while len(pick) < k:
        j = int(np.argmax(d)); pick.append(cand[j])
        d = np.minimum(d, np.linalg.norm(Z[cand] - Z[cand[j]], axis=1))
    return np.array(pick)


def cmd_loop(a):
    """Rounds of: train manifold surrogate -> screen big virtual pool in seconds -> pick diverse uncertain batch
    -> real DFT on that batch -> retrain. Fixed held-out set (from the first 150 ids) is never acquired."""
    rows = load_labels()
    base_ids = np.array([r["i"] for r in rows if r["i"] < 150])
    rng = np.random.default_rng(0)
    perm = rng.permutation(len(base_ids))
    nte = max(10, len(base_ids) // 4)
    test_ids = base_ids[perm[:nte]]
    epochs, members = (150, 3) if a.quick else (400, 5)
    pool_ids = np.arange(200000, 200000 + a.pool)
    Xpool = np.array([features(make_config(i)) for i in pool_ids])
    hist = []
    for rnd in range(a.rounds + 1):
        lab = {r["i"]: r for r in load_labels()}
        tr_ids = np.array([i for i in lab if i not in set(test_ids.tolist())])
        Ytr = np.array([[lab[i]["e_bind_eV"], lab[i]["lumo_eV"]] for i in tr_ids])
        Yte = np.array([[lab[i]["e_bind_eV"], lab[i]["lumo_eV"]] for i in test_ids])
        Xtr = np.array([features(make_config(i)) for i in tr_ids]); Xte = np.array([features(make_config(i)) for i in test_ids])
        nv = max(5, len(tr_ids) // 6)
        s = make_sur(rnd, epochs, members).fit(Xtr[nv:], Ytr[nv:])
        s.calibrate(Xtr[:nv], Ytr[:nv])
        mu, _ = s.predict(Xte)
        m = np.abs(mu - Yte).mean(axis=0)
        cov = np.asarray(s.coverage(Xte, Yte))
        t = time.perf_counter(); s.predict(Xpool); dt = time.perf_counter() - t
        hist.append(dict(round=rnd, n_train=int(len(tr_ids)), mae_eV=m.tolist(), coverage=cov.tolist(), pool_screen_s=dt))
        print(f"[loop {rnd}] {len(tr_ids)} labels -> held-out MAE E_bind {m[0]:.3f} eV, LUMO {m[1]:.3f} eV; "
              f"+/-2sigma cov {np.round(cov, 2)}; screened {a.pool:,} pool configs in {dt:.2f} s", flush=True)
        if rnd == a.rounds:
            break
        mu_s = (Xpool - Xtr.mean(0)) / (Xtr.std(0) + 1e-9)
        pick = kcenter(mu_s, s.ood_score(Xpool), a.batch)
        label_ids(pool_ids[pick], a.basis, a.workers)
    json.dump(hist, open(os.path.join(HERE, "loop_results.json"), "w"), indent=1)
    print("saved loop_results.json (held-out MAE per round; this is the measured effect of closing the loop)")


# ───────────────────────── surrogate study ──────────────────────────────────────────────────
class Sur:
    """MWSurrogate wrapper that drops columns with zero variance in the training set.
    (MWSurrogate divides by std+1e-8, so a metal one-hot that is absent from a small training set explodes on test rows.)"""
    def __init__(self, **kw):
        from mwqc.surrogate import MWSurrogate, mlp_factory
        self.m = MWSurrogate(mlp_factory(hidden=64, depth=2), **kw)

    def _k(self, X):
        return np.asarray(X)[:, self.keep]

    def fit(self, X, y):
        self.keep = np.asarray(X).std(axis=0) > 1e-6
        self.m.fit(self._k(X), y); return self

    def predict(self, X, **k): return self.m.predict(self._k(X), **k)
    def calibrate(self, X, y): return self.m.calibrate(self._k(X), y)
    def coverage(self, X, y): return self.m.coverage(self._k(X), y)
    def ood_score(self, X): return self.m.ood_score(self._k(X))


MAX_THREADS = int(os.environ.get("MW_TORCH_THREADS", "6"))     # box has 12 cores; leave >=2 free for the owner


def make_sur(seed, epochs, members, batch_size=16):
    import torch
    torch.set_num_threads(MAX_THREADS)
    return Sur(n_members=members, epochs=epochs, lr=3e-3, batch_size=batch_size, weight_decay=1e-4,
               seed=seed, device="cpu", likelihood="mse")


def cmd_study(a):
    rows = [json.loads(l) for l in open(DATA) if l.strip()]
    nfail = sum(1 for r in rows if not r.get("ok"))
    rows = [r for r in rows if r.get("ok") and np.isfinite(r["e_bind_eV"])]
    idx = np.array([r["i"] for r in rows])
    Y = np.array([[r["e_bind_eV"], r["lumo_eV"]] for r in rows])
    X = np.array([features(make_config(i)) for i in idx])
    metal = np.array([NAMES[i % 5] for i in idx])
    epochs, members = (150, 3) if a.quick else (400, 5)
    out = {"n_labels": len(rows), "n_failed": nfail, "per_metal": {m: int((metal == m).sum()) for m in NAMES},
           "basis": rows[0]["basis"], "label_stats": {"e_bind_eV": [float(Y[:, 0].mean()), float(Y[:, 0].std())],
                                                      "lumo_eV": [float(Y[:, 1].mean()), float(Y[:, 1].std())]}}
    print(f"[data] {len(rows)} converged DFT labels ({nfail} failed/dropped); per metal {out['per_metal']}")
    print(f"       E_bind {Y[:, 0].mean():.2f} +/- {Y[:, 0].std():.2f} eV ; LUMO {Y[:, 1].mean():.2f} +/- {Y[:, 1].std():.2f} eV")

    mae = lambda p, y: np.abs(p - y).mean(axis=0)
    rng = np.random.default_rng(0)
    perm = rng.permutation(len(rows))
    nte = max(10, len(rows) // 4)
    test, pool = perm[:nte], perm[nte:]
    base = np.abs(Y[test] - Y[pool].mean(axis=0)).mean(axis=0)
    from sklearn.linear_model import RidgeCV
    cols = list(range(5)) + [X.shape[1] - 2, X.shape[1] - 1]          # metal one-hot + electrostatic potentials
    lin = RidgeCV(alphas=np.logspace(-3, 2, 12)).fit(X[pool][:, cols], Y[pool])
    lin_mae = np.abs(lin.predict(X[test][:, cols]) - Y[test]).mean(axis=0)
    out["formula_baseline_mae_eV"] = lin_mae.tolist()
    print(f"[0b] formula baseline (ridge on metal id + electrostatic potentials, the 'closed-form physics' analogue) "
          f"MAE: E_bind {lin_mae[0]:.3f} eV, LUMO {lin_mae[1]:.3f} eV")
    print(f"[0] baseline (predict train mean) MAE: E_bind {base[0]:.3f} eV, LUMO {base[1]:.3f} eV")

    print("\n[1] learning curve, MAE on held-out (eV): [E_bind, LUMO]   (3 repeats)")
    print("    DFT labels | random picks | max-sigma picks")
    sizes = [s for s in (15, 30, 50, 75, 100, 150) if s <= len(pool)]
    curve = {"sizes": sizes, "random": [], "active": []}
    for k in sizes:
        r_, a_ = [], []
        for rep in range(3):
            rr = np.random.default_rng(10 + rep)
            seed_set = rr.choice(pool, min(10, k), replace=False)
            rnd = rr.choice(pool, k, replace=False)
            act = list(seed_set)
            s = make_sur(rep, epochs, members)
            while len(act) < k:
                s.fit(X[act], Y[act])
                rest = np.setdiff1d(pool, act)
                step = min(10, k - len(act))
                act += list(rest[np.argsort(-s.ood_score(X[rest]))[:step]])
            for L, store in ((rnd, r_), (np.array(act), a_)):
                m = make_sur(100 + rep, epochs, members).fit(X[L], Y[L])
                store.append(mae(m.predict(X[test])[0], Y[test]))
        curve["random"].append(np.mean(r_, axis=0).tolist()); curve["active"].append(np.mean(a_, axis=0).tolist())
        print(f"    {k:10d} | {curve['random'][-1][0]:.3f}, {curve['random'][-1][1]:.3f} | "
              f"{curve['active'][-1][0]:.3f}, {curve['active'][-1][1]:.3f}", flush=True)
    out["learning_curve"] = curve

    nv = max(5, len(pool) // 6)
    fit, val = pool[nv:], pool[:nv]
    s = make_sur(99, epochs, members).fit(X[fit], Y[fit])
    raw = s.coverage(X[test], Y[test]); s.calibrate(X[val], Y[val]); cal = s.coverage(X[test], Y[test])
    mu, sd = s.predict(X[test])
    mm = mae(mu, Y[test])
    out["final"] = {"n_fit": int(len(fit)), "mae_eV": mm.tolist(), "baseline_mae_eV": base.tolist(),
                    "coverage_raw": np.asarray(raw).tolist(), "coverage_cal": np.asarray(cal).tolist()}
    print(f"\n[2] final model on {len(fit)} labels: MAE E_bind {mm[0]:.3f} eV, LUMO {mm[1]:.3f} eV; "
          f"+/-2sigma coverage raw {np.round(raw, 2)} -> calibrated {np.round(cal, 2)} (target 0.95)")

    print("\n[3] leave-one-metal-out (train on 4 metals, test on the 5th; MAE eV [E_bind, LUMO] vs mean-baseline)")
    lomo = {}
    for m in NAMES:
        te, tr = np.where(metal == m)[0], np.where(metal != m)[0]
        if len(te) < 3:
            continue
        mod = make_sur(7, epochs, members).fit(X[tr], Y[tr])
        e = mae(mod.predict(X[te])[0], Y[te]); b = np.abs(Y[te] - Y[tr].mean(axis=0)).mean(axis=0)
        lomo[m] = {"mae": e.tolist(), "baseline": b.tolist()}
        print(f"    {m:2s}: model {e[0]:.3f}, {e[1]:.3f}   baseline {b[0]:.3f}, {b[1]:.3f}")
    out["lomo"] = lomo

    N = 5000 if a.quick else 20000
    cfgs = [make_config(100000 + j) for j in range(N)]
    Xc = np.array([features(c) for c in cfgs])
    t = time.perf_counter(); mu, sd = s.predict(Xc); dt = time.perf_counter() - t
    unc = s.ood_score(Xc)
    ent = np.array([features_entropy(c) for c in cfgs])
    print(f"\n[4] screened {N:,} virtual configs in {dt:.2f} s ({dt / N * 1e6:.0f} us each); "
          f"DFT at the measured mean {np.mean([r['sec'] for r in rows]):.0f} s/label x3 solves-per-label basis => "
          f"~{N * np.mean([r['sec'] for r in rows]) / 3600:,.0f} CPU-h")
    sel = np.argsort(mu[:, 0])[:5]
    print("    strongest predicted Na+ affinity (most negative E_bind), +/-2sigma:")
    for j in sel:
        print(f"      cfg {j:6d} {cfgs[j]['metal']:2s} entropy {ent[j]:.2f}  E_bind {mu[j, 0]:.2f} +/- {2 * sd[j, 0]:.2f} eV  "
              f"LUMO {mu[j, 1]:.2f} eV")
    by = {m: float(np.mean([mu[j, 0] for j in range(N) if cfgs[j]['metal'] == m])) for m in NAMES}
    print("    mean predicted E_bind by central metal (eV):", {k: round(v, 2) for k, v in by.items()})
    lo = ent < np.percentile(ent, 33); hi = ent > np.percentile(ent, 67)
    print(f"    E_bind spread (std, eV) low-entropy env {mu[lo, 0].std():.3f} vs high-entropy env {mu[hi, 0].std():.3f}")
    queue = np.argsort(-unc)[:10]
    print("    10 most uncertain configs -> next DFT batch (cfg ids):", (100000 + queue).tolist())
    out["screen"] = {"N": N, "sec": dt, "mean_Ebind_by_metal": by,
                     "queue_cfg_ids": (100000 + queue).tolist()}
    json.dump(out, open(os.path.join(HERE, "results.json"), "w"), indent=1)
    np.savez(os.path.join(HERE, "screen_result.npz"), mu=mu, sd=sd, ood=unc, entropy=ent,
             metal=np.array([c["metal"] for c in cfgs]))
    print("\nSaved results.json, screen_result.npz. Scope: cluster + point-charge embedding (see PLAN.md).")


def features_entropy(c):
    cnt = np.bincount(c["nb"], minlength=len(NAMES)) / len(c["nb"])
    return -float(np.sum(cnt[cnt > 0] * np.log(cnt[cnt > 0])))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["label", "study", "loop", "all"])
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--batch", type=int, default=22)
    ap.add_argument("--pool", type=int, default=5000)
    ap.add_argument("--n", type=int, default=150, help="number of configs to label")
    ap.add_argument("--start", type=int, default=0, help="first config id (v2 generator starts at 400000)")
    ap.add_argument("--workers", type=int, default=8, help="DFT processes; box has 12 cores, keep >=2 free")
    ap.add_argument("--basis", default="def2-svp")
    ap.add_argument("--quick", action="store_true", help="smaller ensembles / screen set")
    a = ap.parse_args()
    if a.cmd in ("label", "all"):
        cmd_label(a)
    if a.cmd == "loop":
        cmd_loop(a)
    if a.cmd in ("study", "all"):
        cmd_study(a)


if __name__ == "__main__":
    main()
