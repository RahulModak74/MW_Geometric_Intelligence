# Theory → code

How each concept in the [MW theory](https://github.com/RahulModak74/MW_Geometric_Intelligence) appears in this repository.

| Theory concept | Meaning | Where in code |
|---|---|---|
| State space ℝⁿ | all possible sensor readings | a row of features; `MWNormaliser` puts it on physical scales |
| Physical manifold M ⊂ ℝⁿ | the thin set of physically possible states | the decoder's image, `MWVAE.decode(z)` |
| Chart / coordinates z | position on the manifold, dim d ≪ n | encoder mean, `MWVAE.encode(x)[0]` |
| Physics as priors | laws as probability statements | `constraint()`, `bound()`, override `MWVAE.physics()` |
| Unknown physical constants | global latent variables with priors | `physics_globals()` / `physics_globals_guide()`; example: `domains/battery.py` |
| Bayesian inference | posterior over z and constants | Pyro SVI on the ELBO, `MWTrainer` |
| Observation model | measurement noise per feature | `obs_sigma`, `TIER_SIGMA` |
| MW distance | off-manifold residual + along-manifold KL | `MWVAE.mw_distance` |
| Uncertainty (Van Vleck in the research code) | spread of the MW distance | MC dropout std, `MWDetector.uncertainty` |
| Riemannian metric | pullback `G(z) = Jᵀ W J` | `geometry.pullback_metric` |
| Volume element √det G | local stretch of the manifold | `geometry.magnification` |
| Geodesic | shortest path on M | `geometry.geodesic` (energy minimisation) |
| Lorentzian signature | one time-like coordinate with flipped sign | `geometry.LorentzianCone` |
| Light cone / causal speed c | maximum physical rate of change | `LorentzianCone.fit` learns c from normal trajectories |
| Arrow of time | irreversible quantities move one way | `LorentzianCone(arrow={"soh": -1})` |
| Product manifold A × B | independent subsystems | `ManifoldAlgebra.product` |
| Fibre bundle F → B | fibre geometry depends on base point | `ManifoldAlgebra.fibre(over=...)`: encoder and decoder of F see z_B |
| Gluing map | law across sub-manifolds | `ManifoldAlgebra.glue` |
| Marginalisation | integrate out unobserved pieces | `ManifoldAlgebra.marginal_distance`: −log E_{z_B∼N(0,I)} e^{−d} |
| O(n) inference | one pass, linear in features | encoder + decoder forward pass; algebra: Σ O(nᵢ) |

## The generative model, written out

```
z ~ N(0, I_d)                                  position on the manifold
x̂ = f_θ(z)                                     the manifold (decoder)
x ~ N(x̂, diag(obs_sigma²))                     what sensors report
r_k(x̂, φ) ~ D_k(0, tol_k)    for each law k     physics, as likelihood terms
φ ~ p(φ)                                       unknown constants (optional)

q(z | x) = N(μ_ψ(x), diag σ_ψ(x)²)             the encoder (variational posterior)
q(φ)     = LogNormal(loc, scale)               posterior over constants
```

`MWVAE.model` is the first block. `MWVAE.guide` is the second. `poutine.scale(N/B)` makes mini-batch gradients unbiased for the full dataset, so posteriors over φ have the right width (`core.data_scale`).

## Fibre bundle, written out

For base B and fibre F:

```
z_B ~ N(0, I)        x_B ~ N(f_B(z_B), σ_B)
z_F ~ N(0, I)        x_F ~ N(f_F(z_F, z_B), σ_F)        ← the fibre's decoder sees z_B
q(z_B | x_B)         q(z_F | x_F, z_B)                  ← and so does its encoder
```

So "what is a normal cell temperature" is answered *given* the electrical state — exactly the conditional structure of the physics.

## Differences from the research code

This is a clean re-implementation of the classical parts, written for reading:

- Laws are applied to decoded features in **physical units** (the VAE carries its normaliser), so they read like a textbook.
- One `MWDetector` replaces several earlier wrappers, and follows scikit-learn sign conventions.
- Calibration uses held-out normal data; risk 50 = the calibrated threshold.
- Constants can be latent variables with learned posteriors.
- Geometry (pullback metric, geodesics) and the Lorentzian cone are included as small, readable reference implementations.
