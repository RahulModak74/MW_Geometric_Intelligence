# Na-ion HE cathode demo: STATUS (2026-11-21)

Read PLAN.md first (scope, MW approach, milestones M0-M4, upgrade ideas).

## Done
- M0: feasibility. Neutral d0 oxo-hydroxo clusters (Ti, Zr, V, Nb, Mo) + Na+ converge in PySCF (PBE/def2-SVP, DF,
  grid level 1, level_shift 0.2, newton fallback). Dianionic MO3 clusters did NOT converge (200 cycles): avoided.
- Script `demo.py` (label / study / all) written; smoke test 5/5 configs converged, 37-69 s each on 1 thread.
  First 5 labels: E_bind -1.10..+0.37 eV, LUMO -16.5..-21.5 eV (embedding shifts absolute levels; relative only).
- M1 launched: `python3 demo.py label --n 150 --workers 11` (log: label.log, data: data/labels.jsonl).

- `loop` subcommand + formula baseline added (untested until labelling finishes). See PLAN.md section 0 (VASP-as-PyBaMM framing).

## Results 2026-11-21 (150 real PySCF labels, all measured; details in study.log, law_manifold.log, *.json)
- study (60 held-out): MW 0.299 eV E_bind / 0.406 LUMO vs mean-baseline 0.626 / 1.267 vs ridge-on-electrostatics 0.574 / 0.538. Calibrated +/-2sigma cov 97%.
  Active (max-sigma) ~= random at 100 labels (0.255 vs 0.269). Leave-one-metal-out: E_bind beats baseline on all 5 metals; LUMO fails on V.
- law_manifold (37 held-out): fitted physics law 0.649 / 0.369; MW real-only (95 labels, not 77) 0.382 / 0.448; MW on 30k generated 0.638 / 0.382 (= law, so it distils the law, cannot beat it); generated+real(x10) 0.640 / 0.380 (real swamped).
  => SANDIA recipe works mechanically (1.25 ms/gen, 4 us/screen) but the E_bind law is the bottleneck. NOT confirmed yet for E_bind; LUMO law is already good.
- Screen top hits (Ti, -2.5 eV) are extrapolations beyond label range: send to DFT, do not report as findings.

- bayes_residual (law prior fitted on the same k labels + MW residual, 37 held-out, 3 repeats), E_bind / LUMO MAE eV:
  k=10 law 1.167/0.604, MW 0.658/0.812, Bayes 1.364/1.020 | k=20 0.764/0.524, 0.515/0.620, 0.730/0.688 |
  k=40 0.732/0.386, 0.482/0.498, 0.503/0.540 | k=95 0.649/0.369, 0.422/0.512, 0.401/0.493. Calibrated cov 93-97%.
  => Bayes did NOT help at few labels: the 23-parameter law overfits (worse than the mean at k=10), so it is a bad prior.
     At 95 labels Bayes ~= MW real-only (0.401 vs 0.422; seed noise ~0.04). LUMO: law alone is best at k>=40.
  Fix to try: parsimonious law (shared charges, ~8 params), prior strength chosen by CV, or parameters fixed from physics
  rather than fitted on the k labels.

- bayes_residual with the parsimonious 11-param law (same split; E_bind / LUMO MAE eV, k=10,20,40,95):
  law alone 0.917/0.604, 0.635/0.524, 0.608/0.386, 0.565/0.369 (better than the 23-param law at every k, still worse than the mean at k=10);
  law+MW residual 1.354/1.011, 0.683/0.632, 0.515/0.546, 0.398/0.514; MW real-only 0.658/0.812, 0.515/0.620, 0.482/0.498, 0.422/0.512.
  => E_bind: law prior does not help at <=40 labels; at 95 Bayes 0.398 ~ MW real-only 0.422 (seed noise ~0.04). LUMO: law alone is best from k>=40.
  Decision: use MW real-label surrogate (calibrated sigma) for E_bind; use the law for LUMO. A cluster law is a weak prior for E_bind.

## Discovery step (SANDIA recipe: failure map -> data requirements), 5-fold out-of-fold on all 150 labels (discover.py, discovery.json)
OOF MAE E_bind 0.332 eV, LUMO 0.492 eV. Errors concentrate in:
- close Na contact (Na-M 2.5-3.3 A: 0.474 eV vs 0.236 mid; nearest Na-O 1.9-2.6 A: 0.482 vs 0.229): steep repulsive region, only a third of samples;
- high embedding potential at Na (>0.76: 0.490 vs 0.236-0.270);
- the repulsive tail (E_bind > -0.12 eV: 0.491; labels reach +5.96 eV, check these for SCF/state artefacts);
- metals: Mo (E_bind 0.448) and Zr (LUMO 0.899) worst, Ti best.
Environment entropy is NOT a driver (0.320/0.334/0.340): the HE composition effect is weak in this cluster model.
Uncertainty works as a flag: top-20% ood_score MAE 0.717 vs 0.236 rest, Spearman 0.31.
Data requirements N1-N5 (to implement in a coverage-driven sampler v2 with selftest, then label with DFT):
N1 oversample close contacts and the repulsive tail; N2 widen embedding charge draws (more/closer charges) for high potential;
N3 label QC (re-solve or flag E_bind outliers and any state change); N4 more Zr and Mo; N5 give composition a real physical role
(two-metal cluster) otherwise the HE claim is not demonstrated.

## Iteration log (pattern: test -> find defect -> fix data -> retest -> stock-take -> fix prior -> retest -> repeat)
Same held-out 37 v1 labels throughout (+ v2 stress set of 20). Files: iterate.py, iterate_prior.py, iterate_*.json, gen_selftest.py, label_v2.log.
- Iter 1, DATA FIX (generator v2, 80 labels, selftest PASS, QC of 11 tail labels: 0 inconsistent, so +5.96 eV is a converged value):
  v1 held-out E_bind 0.406 -> 0.392; close-contact 0.837 -> 0.847; high-potential 0.525 -> 0.542; tail 0.745 -> 0.678; v2 stress 1.10 -> 0.29 (in-distribution, expected).
  => data alone did not repair the v1 defects. Prior check: 21/23 law params moved (qO_Ti, qO_Zr unconstrained: no oxo O) so the prior is not inert.
- Iter 2, PRIOR FIX (law refit on v1+v2; law alone and law+MW residual, 23- and 11-param laws):
  E_bind all 0.392 (MW) vs 0.658/0.619 (law alone) vs 0.393/0.390 (law+MW): no gain. LUMO: law alone best everywhere (0.429 vs MW 0.515; close contact 0.419 vs 0.715; high potential 0.384 vs 0.584).
  => decision unchanged: MW for E_bind, law for LUMO.
- Finding: the v1 close-contact "failure" (n=8) is dominated by ONE label, config 64, E_bind +5.96 eV (others in that subset -1.67..+0.70; v2's 43 close-contact labels max +1.78).
  Remaining E_bind error is mostly a tail-extreme problem, not a systematic close-contact one. Use median AE and a bigger close-contact test set in the next iteration.
- Iter 3 candidates: (a) sample Na-O 1.9-2.1 A deliberately (extremes), add ~40 close-contact held-out labels so the subset has real statistics;
  (b) physics-featurised inputs (exp(-d/rho) and 1/d sums) for the MW net; (c) richer law (polarisation / charge transfer) only if (a) shows a systematic gap.

- Iter 3, DATA (v3: 80 labels, 65% with nearest Na-O 1.9-2.2 A; 40 train, 40 held-out TEST) + PHYSICS-FEATURISED INPUTS (sums of exp(-d/0.35), 1/d, Na-M terms). 3 seeds. MAE E_bind / LUMO (eV), median E_bind in brackets:
  v1 held-out (37): B v1+v2 0.392/0.515 (0.225) | E +v3 data 0.355/0.506 (0.184) | F +v3 + physics feats 0.245/0.577 (0.201). sd ~0.004-0.008.
  v2 stress (20): B 0.287/0.735 | E 0.364/0.982 | F 0.399/0.873.   v3 tail TEST (40): B 0.600/1.021 (0.315) | E 0.662/0.946 (0.384) | F 0.602/1.012 (0.356).
  v3 tail-only (Na-O<=2.2): B 0.483 | E 0.544 | F 0.450.
  => REAL GAIN: physics-featurised inputs cut v1 held-out E_bind 0.392 -> 0.245 (-38%), well outside seed noise. v3 data alone helped v1 only a little (0.392 -> 0.355) and did NOT help
     its own tail test or the v2 stress set (0.287 -> 0.364). LUMO unchanged: law alone stays best (0.43), physics feats hurt LUMO (0.515 -> 0.577).
  Caveat: v3 TEST contains cfg 500057 (Zr, E_bind -7.72 eV, gap 0.5 eV, 401 s). qc_one.py: identical under minao/huckel/atom guesses for the complex, so it is a converged state; the neutral
  reference was solved once only (not re-checked). One 7 eV error adds ~0.18 eV to a 40-point MAE, so use medians for the tail sets (no improvement there).
  Label QC now covers E_bind>1 only; extend to |E_bind|>1.5 and re-solve all three species.
- Iter 4 candidates: (a) feature ablation to see which physics terms carry the v1 gain (exp repulsion vs Coulomb); (b) tail-aware target/loss (asinh or Huber) given heavy tails;
  (c) QC both signs and re-solve the neutral reference for 500057; (d) more labels in the tail (40 is too few to learn it); (e) keep law for LUMO.

## Next (in order)
0. Improve the E_bind law (add terms; or use law output as a feature / learn residual) and rerun law_manifold.py; weight real labels properly.
1. Check `label.log` / count lines in data/labels.jsonl; if the run died, just rerun the same command (resumable).
2. `python3 demo.py study` ; paste the printed numbers here and into results.json (auto). Only verified numbers
   go in any write-up. Report active-vs-random and leave-one-metal-out honestly, whatever they show.
3. `python3 demo.py loop --rounds 3 --batch 22` (about 15-20 min, real DFT); compare round-0 vs final held-out MAE.
4. Pick an M3 upgrade from PLAN.md (recommended: reduced open-shell state for a redox/voltage proxy).

## Gotchas
- Set OMP_NUM_THREADS=1 per worker (done at top of demo.py); do not run the study while labelling (CPU contention).
- Labels are regenerated geometry-by-index (make_config(i)); do not change make_config or METALS without
  deleting data/labels.jsonl, or labels and features will mismatch.
- Not claimed: voltage, lattice thermodynamics, MD layer.
