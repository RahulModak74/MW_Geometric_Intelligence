# WHY — every design decision, one question at a time

Short answers. Each points to the code that implements it.

---

### Why a manifold?

Physics ties sensors together. Voltage depends on current and resistance. GNSS power on L1 tracks L2. So normal readings do not fill the sensor space. They crowd onto a thin surface of far fewer dimensions.

A fault or an attack usually breaks a *relationship*, not a single reading. Per-sensor thresholds cannot see that. Distance from the surface can.
→ `examples/00_hello_manifold.py`

### Why a VAE to learn it?

The encoder maps a reading to coordinates *on* the surface. The decoder maps coordinates back to sensor space. A reading the decoder cannot reproduce is off the surface. The gap is the anomaly signal.

A VAE (not a plain autoencoder) also gives a prior over the coordinates, N(0, I). That prior lets us ask "is this a *typical* place on the surface?" and lets the KL term switch off unused latent dimensions on its own.
→ `core.MWVAE`

### Why Bayesian, and why Pyro?

Laws become probability statements: "this residual is about zero, give or take a tolerance". Unknown constants become latent variables with priors. Pyro turns all of it — data fit, laws, constants — into one objective, the ELBO, and optimises it by stochastic variational inference.

You get posteriors, not just point estimates. Example 03 reads the battery's activation energy straight off fleet data.
→ `core.constraint`, `core.bound`, `domains/battery.py`

### Why write laws as *soft* constraints?

Sensors are noisy and laws are approximations. A hard constraint would reject real data. A tolerance says how much violation is physically plausible.

Pick the tolerance near the **reconstruction** noise of the features involved, not the raw sensor noise. Too tight, and the decoder sacrifices fit to obey the law: normal data reconstructs badly and detection gets *worse*. We hit exactly this while building example 01.
→ comment block in `domains/electrical.py`

### Why Normal, Laplace and StudentT tolerances?

- **Normal** — ordinary laws.
- **Laplace** — sparse, sharp departures are allowed (switching events).
- **StudentT** — rare violent events are *physical* (vortex cores, plasma disruptions). Heavy tails let the law bend instead of breaking the model.
→ `core.constraint(kind=...)`, `domains/navier_stokes.py`

### Why do physics priors help, if a VAE learns the manifold anyway?

On clean, plentiful data they often tie. Example 01 shows this honestly.

They win when:
1. **Training data is dirty.** Real "normal" logs contain unlabelled faults. A plain VAE learns them as normal. A physics VAE cannot bend its surface through law-breaking points. (Example 01: 0.72 vs 0.87 AUC at 20% contamination.)
2. **You need the constants.** The posterior over Ea is a measurement (example 03).
3. **The law is known but rare in data.** GNSS spoofing that only touches L1 (example 02).
4. **You generate states.** Samples from a physics manifold obey the laws (example 06).

### Why normalise with physics baselines?

`x_norm = (x − baseline) / natural_sigma`. When an engineer knows the nominal value and natural spread, the scale means something and stays stable across fleets and sites. When they do not, `MWNormaliser.fit` uses the data.
→ `core.MWNormaliser`, `"baseline"` and `"sigma"` in configs

### Why observation tiers?

`obs_sigma` says how tightly the surface must pass through each feature. A trusted, directly measured sensor (tier 1) gets a small sigma. An inferred quantity (tier 3) gets a large one. This weights the MW distance by trust.
→ `core.TIER_SIGMA`, `"tier"` in configs

### What exactly is the MW distance?

```
MW(x) = mean_i ((x_i − x̂_i) / obs_sigma_i)²   +   kl_weight · KL(q(z|x) ‖ N(0, I))
         └── how far OFF the manifold ──┘          └── how far ALONG it, from typical ──┘
```

Computed several times with dropout on. The mean is the score. The spread is the model's own uncertainty about the score.
→ `MWVAE.mw_distance`

### Why train on normal data only?

Anomalies are rare, diverse and often new. You cannot collect them all. Normal physics you have in abundance. Learn that, flag departures.

### Why calibrate on *held-out* normal data?

The model reconstructs its own training data better than new data. A threshold set on training data is too low and floods you with false alarms. `MWDetector` holds out 20% of normal data, sets the threshold at its 99th percentile, and reports risk on a 0–100 scale where 50 is that threshold.
→ `core.calibrate`, `core.risk_score`

### Why per-feature attribution?

An alert without a reason is ignored. `explain()` shows each feature's share of the off-manifold error. Read it as "where the surface had to bend to reach the nearest physical state". In example 03 the top driver for a fast-fading cell is temperature: the nearest physical explanation is a *hotter* cell than reported. That is a diagnosis, not just a score.
→ `MWDetector.explain`

### Why manifold algebra?

One monolithic VAE cannot say which physics broke, cannot run with a sensor group missing, and must rediscover couplings you already know. Small pieces can:

| Operation | Meaning | Code |
|-----------|---------|------|
| Product | independent subsystems | `alg.product(...)` |
| Fibre bundle | one subsystem's shape depends on another's state | `alg.fibre(..., over=...)` |
| Gluing map | a law that couples two pieces | `alg.glue(...)` |
| Marginalise | score with a subset; integrate missing bases over their prior | `alg.marginal_distance(...)` |

→ `algebra.py`, `examples/04_manifold_algebra.py`

### Why geometry (pullback metric, geodesics)?

Latent coordinates are arbitrary. The pullback metric `G = Jᵀ W J` converts them to physical, noise-scaled units. Then "how different are two operating states" has a real answer: the length of the shortest path between them *on* the manifold. In example 05 the two ends of an arc are 1.15 apart in space and 5.02 apart on the manifold — the true arc length.
→ `geometry.pullback_metric`, `geometry.geodesic`

### Why a Lorentzian arrow of time?

A Riemannian manifold says *where* a system may be. Not how *fast* it may move, nor in which *direction*. Flip the sign of the time coordinate:

```
ds² = −(c·dt)² + |dx|²_W
```

`ds² < 0` (timelike) — the change is physically possible.
`ds² > 0` (spacelike) — faster than the physics allows.
An irreversible quantity moving backwards (battery health rising) breaks the arrow.

Snapshots of a tampered history each look normal. The cone sees the move. (Example 05: 20/20 caught vs 2/20.)
→ `geometry.LorentzianCone`

### Why O(n)?

Scoring one state is one encoder pass and one decoder pass. Each layer is linear in its width, and widths scale with the number of features n. No grid, no time stepping, no matrix solve. In manifold algebra, each piece costs O(nᵢ), so the total is O(Σ nᵢ) = O(n).

This is a statement about *inference per state*. Training still costs data and epochs. See `LIMITATIONS.md`.

### Why synthetic data in the examples?

You can only judge a detector against ground truth you control. Every generator in `datasets.py` knows its true law, so you can see what MW learns, what it catches and where it fails. Then swap in real data.

### Why the scikit-learn interface?

So MW drops into existing pipelines, grid searches and comparisons. Sign conventions follow scikit-learn: `score_samples` and `decision_function` are *higher for more normal*. `mw_distance` and `risk_score` are *higher for more anomalous*.
