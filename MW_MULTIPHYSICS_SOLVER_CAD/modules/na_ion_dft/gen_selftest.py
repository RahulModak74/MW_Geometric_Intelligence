#!/usr/bin/env python3
"""Self-test for generator v2 (SANDIA recipe: prove coverage BEFORE spending DFT time)."""
import os, sys, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import demo, law_manifold as L
N = 2000
ids = np.arange(demo.V2_BASE, demo.V2_BASE + N)
cfg = [demo.make_config(int(i)) for i in ids]
G = [L.geom(c) for c in cfg]
v1 = [L.geom(demo.make_config(i)) for i in range(150)]
ok = []
def check(name, cond, detail=""):
    ok.append(bool(cond)); print(f"  [{'PASS' if cond else 'FAIL'}] {name} {detail}")
metal = np.array([c["metal"] for c in cfg]); dm = np.array([g["dm"] for g in G]); phi = np.array([g["phi_na"] for g in G])
dno = np.array([g["d"].min() for g in G])
print(f"generator v2 self-test, {N} configs")
share = {m: float((metal == m).mean()) for m in demo.NAMES}
check("C1 Zr and Mo oversampled (each >= 25%)", share["Zr"] >= .25 and share["Mo"] >= .25, str({k: round(v, 2) for k, v in share.items()}))
close = float((dm < 3.3).mean()); v1close = float(np.mean([g["dm"] < 3.3 for g in v1]))
check("C2 close Na contact share (Na-M < 3.3) >= 1.2x v1", close >= 1.2 * v1close, f"v2 {close:.2f} vs v1 {v1close:.2f}")
v1hi = float(np.mean([g["phi_na"] > 0.76 for g in v1]))
check("C3 high embedding potential (>0.76) share >= 1.5x v1", (phi > .76).mean() >= 1.5 * v1hi, f"v2 {(phi > .76).mean():.2f} vs v1 {v1hi:.2f}")
check("C3b potential range exceeds v1 max", phi.max() > max(g["phi_na"] for g in v1), f"{phi.max():.2f} vs {max(g['phi_na'] for g in v1):.2f}")
check("C4 no atomic overlaps: min Na-O >= 1.9 A", dno.min() >= 1.9 - 1e-9, f"min {dno.min():.2f}")
mind = min(min(np.linalg.norm(c["xyz"] - p, axis=1).min() for p in c["pos"]) for c in cfg[:500])
check("C4b point charges >= 3.5 A from every atom", mind >= 3.5 - 1e-9, f"min {mind:.2f}")
check("C5 deterministic per id", all(np.allclose(demo.make_config(int(i))["na"], cfg[k]["na"]) for k, i in enumerate(ids[:50])))
check("C6 ids disjoint from v1 labels / held-out", ids.min() >= 150 and ids.min() >= demo.V2_BASE)
F = np.array([demo.features(c) for c in cfg]); check("C7 features finite", np.isfinite(F).all(), f"dim {F.shape[1]}")
cells = {(m, s_): int(((metal == m) & (np.digitize(dm, [3.3, 3.7]) == s_)).sum()) for m in demo.NAMES for s_ in range(3)}
check("C8 every (metal x Na-distance stratum) cell has >= 20 configs", min(cells.values()) >= 20, f"min cell {min(cells.values())}")
print("SELFTEST", "PASS" if all(ok) else "FAIL"); sys.exit(0 if all(ok) else 1)
