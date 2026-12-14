# AGENT.md — MW_Geometric_Intelligence

*For AI coding agents. Humans: see [README.md](README.md).*

> **Point your AI coding agent at this repository, describe your problem, and let it run the workflow below.** An agent can run this workflow end to end and reach an **acceptable solution** on its own. A human who tweaks the priors, thresholds and checks makes it **much sharper**: the agent gets you to a good answer fast, your judgment turns it into a great one.

**What this repository does:** the theory of the MW\* framework (laws of physics as Bayesian priors, a learned manifold of valid states) with small runnable examples: a wind-turbine rotor and a battery, plus guides for Kohn–Sham and for rediscovering GR.

**Example prompt to give your agent**

```text
Read README.md and WIND_TURBINE_EXAMPLE/turbine_mw.py in MW_Geometric_Intelligence. Apply the same recipe to
<my device and its governing laws>: write the laws as priors, generate data from an open-source solver,
train with and without priors, and report accuracy and how often each model breaks the laws.
```

**Read first:** [Developing_Intuition_MW_Book.pdf](Developing_Intuition_MW_Book.pdf). It has the thin-manifold test (will MW\* win here?), the prior decision tree (law / shape / knob, weights, naming) and the tuning ladder (independent solver data, priors on vs off, shuffle and wrong-law controls, known-truth gates). Fill its decision card before training.

**What to give the agent:** the device, its inputs and outputs with units, the laws that govern it, and an open-source solver that can generate data.

**The workflow the agent follows**

1. Run the wind-turbine example to see the recipe working (prior weight 0 vs 200).
2. Write your laws as priors (penalties on decoded states), like the Betz bound in `turbine_mw.py`.
3. Generate data from an open-source solver, never from the priors themselves.
4. Train with and without priors; measure held-out error and the share of samples that break a law.
5. Trust the model only after known-truth checks pass; then query it.

**Entry points**

```bash
python3 WIND_TURBINE_EXAMPLE/turbine_mw.py              # prints RMSE and law-violation % with and without priors
python3 BATTERY_EXAMPLE_RIEMANNIAN_LORENTZIAN.py         # battery geometry example
```

**What the agent should hand back:** held-out accuracy, law-violation rate with and without priors, and the checks that passed or failed.

**Where human tweaking makes it much sharper**

- Writing the laws as priors and choosing their weights.
- Choosing the solver and the ranges of the training data.
- Deciding which known-truth checks the model must pass before anyone trusts it.

**Rules for agents**
- Run the checks first and stop if they fail; never trust a model whose known-truth checks fail.
- Report only numbers the scripts print or write to `results/`; never edit result files by hand.
- Say clearly which numbers are measured and which are extrapolated; list what failed, not only what passed.
- *MW\** means the Modak–Walawalkar framework; keep the asterisk in anything you write.
