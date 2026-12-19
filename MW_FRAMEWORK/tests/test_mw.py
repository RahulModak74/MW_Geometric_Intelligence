"""
Fast tests (about 1 min on a laptop CPU).   Run:  pytest -q
They check that the machinery works, not benchmark numbers.
"""

import os
import sys

import numpy as np
import pandas as pd
import pyro
import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from mw_framework import (MWDetector, MWNormaliser, MWTrainer, MWVAE, ManifoldAlgebra,
                          LorentzianCone, calibrate, load_config, risk_score, roc_auc,
                          set_seed, geodesic, pullback_metric)
from mw_framework.datasets import (circle, rf_spectrum, RF_FEATURES, battery_pack,
                                   PACK_FEATURES, PACK_ELECTRICAL, PACK_THERMAL, PACK_AGING)
from mw_framework.domains import BatteryVAE, NavierStokesVAE, OhmJouleVAE

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RF_CONFIG = os.path.join(ROOT, "configs", "rf_spectrum.json")


def test_normaliser_roundtrip():
    X = np.random.default_rng(0).normal(5, 2, (100, 3))
    n = MWNormaliser.fit(X, ["a", "b", "c"])
    assert np.allclose(n.inverse(n.transform(X, clip=None)), X, atol=1e-4)
    assert MWNormaliser.from_dict(n.to_dict()).feature_names == ["a", "b", "c"]


def test_detector_learns_circle():
    normal, anom = circle(800, 200, seed=0)
    det = MWDetector(latent_dim=2, hidden_dim=32, epochs=300, lr=3e-3).fit(normal.iloc[:600])
    auc = roc_auc(det.mw_distance(normal.iloc[600:]), det.mw_distance(anom))
    assert auc > 0.8
    assert set(np.unique(det.predict(anom))) <= {-1, 1}
    r = det.risk_score(anom)
    assert r.min() >= 0 and r.max() <= 100


def test_sklearn_sign_convention():
    normal, anom = circle(600, 100, seed=1)
    det = MWDetector(latent_dim=2, hidden_dim=32, epochs=60, lr=3e-3).fit(normal.iloc[:500])
    # sklearn: score_samples higher = more normal
    assert det.score_samples(normal.iloc[500:]).mean() > det.score_samples(anom).mean()


def test_config_validation():
    cfg = load_config(RF_CONFIG)
    assert len(cfg["features"]) == 25
    bad = {"features": [{"name": "a", "sigma": 1}],
           "constraints": [{"type": "linear", "terms": {"zzz": 1.0}}]}
    with pytest.raises(ValueError):
        load_config(bad)


def test_config_detector_save_load(tmp_path):
    normal, anom = rf_spectrum(n_normal=800, n_per_attack=40, seed=0)
    det = MWDetector(config=RF_CONFIG, epochs=15).fit(normal)
    path = str(tmp_path / "rf.pth")
    det.save(path)
    again = MWDetector.load(path)
    assert again.feature_names_ == RF_FEATURES
    jam = anom[anom.anomaly_type == "GNSS_JAM"]
    assert again.risk_score(jam).mean() > again.risk_score(normal.iloc[:100]).mean()
    e = again.explain(jam.iloc[[0]], top_k=2)[0]
    assert {"risk", "status", "drivers", "uncertainty"} <= set(e)


@pytest.mark.parametrize("cls", [BatteryVAE, NavierStokesVAE, OhmJouleVAE])
def test_domain_models_run_one_epoch(cls):
    set_seed(0)
    pyro.clear_param_store()
    vae = cls()
    X = torch.randn(64, vae.n_features) * 0.5
    MWTrainer(vae, epochs=1, verbose=False).fit(X)
    m, s = vae.mw_distance(X, mc_samples=3)
    assert m.shape == (64,) and torch.isfinite(m).all()


def test_battery_posterior_available():
    set_seed(0)
    pyro.clear_param_store()
    vae = BatteryVAE()
    MWTrainer(vae, epochs=1, verbose=False).fit(torch.randn(64, vae.n_features) * 0.5)
    post = vae.posterior()
    assert 0.1 < post["activation_energy_ev"]["mean"] < 2.0


def test_algebra_breakdown_and_marginal():
    set_seed(0)
    pyro.clear_param_store()
    normal, anom = battery_pack(n_normal=800, n_per_anomaly=30, seed=0)
    norm = MWNormaliser.fit(normal[PACK_FEATURES].values, PACK_FEATURES)
    alg = ManifoldAlgebra(PACK_FEATURES, norm)
    alg.product("electrical", PACK_ELECTRICAL, 3)
    alg.fibre("thermal", PACK_THERMAL, 2, over="electrical")
    alg.product("aging", PACK_AGING, 1)
    alg.glue("joule", lambda x: x["temp_cell_c"] - x["temp_ambient_c"], tolerance=20.0)
    X = torch.tensor(norm.transform(normal[PACK_FEATURES].values))
    MWTrainer(alg, epochs=3, verbose=False).fit(X)
    b = alg.distance_breakdown(X[:50], mc_samples=2)
    assert set(b) == {"electrical", "thermal", "aging"}
    Xp = X[:50].clone()
    Xp[:, :4] = float("nan")                       # electrical sensors missing
    m = alg.marginal_distance(Xp, keep=["thermal"], n_base_samples=8)
    assert torch.isfinite(m).all()
    cal = calibrate(alg, X[:100], mc_samples=2)
    assert cal.threshold > 0
    with pytest.raises(ValueError):
        alg.fibre("bad", ["soh"], 1, over="nope")


def test_geometry():
    set_seed(0)
    pyro.clear_param_store()
    vae = MWVAE(2, latent_dim=2, dropout=0.0)
    z = torch.randn(4, 2)
    G = pullback_metric(vae, z)
    assert G.shape == (4, 2, 2)
    assert torch.all(torch.linalg.eigvalsh(G) >= -1e-5)      # positive semi-definite
    path, L, Ls = geodesic(vae, z[0], z[1], n_points=8, steps=20)
    assert path.shape == (8, 2) and L <= Ls * 1.05


def test_lorentzian_cone():
    t = np.arange(10.0)
    soh = 1 - 0.01 * t
    cone = LorentzianCone(["soh"], c=0.02, arrow={"soh": -1}, arrow_tol={"soh": 0.001})
    assert all(v.label == "TIMELIKE" for v in cone.scan(t, soh[:, None]))
    assert cone.classify(0, [1.0], 1, [0.9]).label == "SPACELIKE"
    assert cone.classify(0, [0.9], 1, [0.95]).label == "ARROW_VIOLATION"
    assert cone.classify(1, [0.9], 1, [0.9]).label == "NO_TIME_STEP"
