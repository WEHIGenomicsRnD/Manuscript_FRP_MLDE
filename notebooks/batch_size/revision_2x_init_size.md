# Task: downstream analysis for the revised batch-size experiment

Work in the analysis repo (Manuscript_FRP_MLDE). Do not edit, run or
re-run the BO pipeline in mlde_prot — your input is the consolidated
results parquet it produces. Do not commit, push or stage anything.

## Background

A reviewer of our ACS Synthetic Biology manuscript called our batch-size
result nearly tautological. The old experiment used a fixed budget of 384
evaluations with a PCA-GP surrogate and UCB acquisition, with batch sizes
b spanning 8..384 — but the random initial design size was set EQUAL to b.
So a large batch spent a large share of its budget on a random draw, and
cumulative-mean fitness, which includes that draw, penalised large b for
reasons that have nothing to do with batch size. The old headline was mean
within-assay Spearman rho = -0.927 (cumulative mean) and about -0.5
(final best).

The old experiment is being REPLACED, not compared against. There is no
old-vs-new contrast to compute. Analyse the new data on its own terms.

## The new design (what produced your input data)

- Initial design held CONSTANT within a slice, identical across batch
  sizes for a given (assay, seed), so arms are paired.
- Two slices: n_init = 24 and n_init = 96.
- Guided budget fixed at 384 evaluations in BOTH slices. Totals are
  therefore 408 and 480.
- Batch sizes b in {8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 384}; all
  divide 384, so guided rounds = 384/b.
- Two pure-random controls, budget-matched to the two slices: 408 and 480
  uniformly drawn variants, no surrogate, no acquisition, no rounds.
- Surrogate/acquisition unchanged from the old sweep: PCA-GP, UCB
  (mean + 2*std), greedy top-b selection.
- 20 seeds per assay; 191 assays (the in_sweep && in_prior set used by the
  other manuscript figures).
- Each assay has 384 variants removed as a seed-dependent holdout before
  BO, so the candidate pool is n_variants - 384. The holdout is shared
  across all arms within a seed.

## Before you analyse anything, verify against the data

Do not assume column names, arm labels or conventions. Confirm from the
parquet and from the existing batch-size analysis code in this repo
(probably bo_batchsize_pg.ipynb and/or src/stack_finebatch_191.py under
batch_size/ — locate it):

1. The schema of the consolidated results: how an arm is identified. Match
   arms on (n_init, batch_size), NEVER on the label string, which differs
   between the old and new runs.
2. Which column marks the initial-design rows (the pipeline marks them
   with iteration == 0; confirm).
3. The existing min-max normalisation convention, and whether it uses the
   full-landscape oracle min/max or the per-(assay, seed) pool min/max.
4. The existing definition of "top-1% hits".
5. That all 191 assays x 24 arms (2 slices x 11 b, plus 2 controls) x 20
   seeds are present, and report any missing cells rather than silently
   dropping them.

## Endpoints

Treat the ASSAY as the unit of replication. Average over seeds to one
value per (assay, arm) before computing any correlation. Min-max normalise
per assay.

1. Final-best fitness.
2. Cumulative-mean fitness.
3. Top-1% hits — define it as precision at the guided budget: of the 384
   guided evaluations, the fraction that fall in the top 1% of the FULL
   landscape (a fixed set per assay, not per seed). Do not report it as a
   raw count or as recall: a count is not comparable across assays of
   different size, and recall saturates at 1 for small assays. If the
   existing code defines it differently, report both and say which is
   which.

Note on endpoint 2: within a slice, the initial-design mean M is identical
across all batch sizes for a given (assay, seed). Therefore

    cum_mean_incl = (n_init*M + 384*G_b) / (n_init + 384)
                  = a + c*G_b,  with a, c constant across arms

which is an order-preserving affine map of the excluded-init version. The
Spearman rho is ALGEBRAICALLY IDENTICAL whether or not the initial draw is
included. Verify this numerically once as a sanity check on the data, then
report it as ONE endpoint, with the identity stated in the methods as the
reason the reviewer's objection cannot arise by construction. Do not
present it as two endpoints or two tests.

## Statistics

Primary, per endpoint, within each slice:

- Per-assay Spearman rho between batch size and the endpoint across the 11
  batch sizes. State the tie-correction used; ties are severe in small
  assays. Aggregate across assays by the median, or by Fisher-z mean — the
  plain mean of rho is biased toward zero. Report the aggregate with a
  bootstrap CI.
- Friedman test blocked by assay over the arms, then Holm-corrected
  post-hoc Wilcoxon of each BO arm against the budget-matched RANDOM
  CONTROL. This matches the convention already used for the prior-mean
  figure in this repo — verify and follow it. Arm-vs-random is the central
  comparison, not arm-vs-arm.
- Specify zero_method for Wilcoxon and whether tests are one- or two-sided
  (default two-sided). Declare the multiple-comparison family and
  correction before computing anything.

Do NOT rest the conclusion on "rho differs from zero". Nobody disputes
that some monotone trend exists. Always report rho ALONGSIDE the effect in
normalised landscape units: best arm minus worst arm, b=8 vs b=384, and
the gap between each arm and the random control. On the old data those
spreads were about 0.06 (final best) and 0.03 (cumulative mean) — small.
State magnitudes honestly whatever rho says.

Cross-slice: compare the n_init = 24 and n_init = 96 slices to show
whether the batch-size trend holds at both, and to separate the effect of
initial-design size from the effect of batch size. The slices are paired
by assay. This is the defence against "you have merely moved the handicap
from a big random draw onto a worse-trained surrogate".

## Required caveats and checks

- Pool exhaustion. For the smallest assays the pool is about 418 variants,
  so a 408- or 480-evaluation campaign consumes nearly all of it and the
  endpoint saturates: on the old data some assays returned final-best =
  1.000 for every arm and every seed, giving an undefined rho. Compute
  pool-fraction-consumed per assay; report how many assays give NaN rho
  and how you handled them (do not let a silent skipna change n); and
  either exclude assays consuming more than ~20-25% of the pool from the
  primary endpoint with full-set results as a sensitivity analysis, or
  report stratified by pool fraction. State the choice before looking at
  the result.
- Normalisation ceiling. 384 variants are held out per seed, so the global
  optimum may not be reachable — for the smallest assay there is roughly a
  48% chance it sits in the holdout. Prefer normalising to the
  per-(assay, seed) pool min/max (the achievable range) and report the
  full-landscape version as a sensitivity. This is an affine map per
  assay, so it does not change rho, but it changes every effect size you
  quote. Use the same convention everywhere.
- Confound to name explicitly, not to fix: at fixed guided budget, b and
  the number of rounds are perfectly inversely coupled (rounds = 384/b).
  The experiment cannot attribute anything to batch size alone. The honest
  claim is "at a fixed budget, more adaptive rounds beats bigger batches".
  Write it that way.
- Second confound to name: acquisition is greedy top-b UCB with no
  diversity penalty, so a large batch is b near-duplicate points by
  construction. Part of the trend may be a property of greedy batch UCB
  rather than of batch size as such. State this as a limitation.
- The random control shares its first n_init variants with the BO arms at
  the same seed (the draw is a permutation prefix of one seeded RNG). It
  is still a uniform random draw, and the pairing reduces variance, but
  the arms are not independent. State it in the methods.
- The b=384 arm fits its single surrogate on only n_init points. Expect it
  to look weak; say why, and do not describe it as a random arm.

## Deliverables

Figures and tables written to the analysis output directory, plus a short
written summary covering:

- The headline numbers per endpoint and slice, with effect sizes next to
  every rho.
- Whether each BO arm beats its budget-matched random control, and in
  particular whether b=384 does. That single contrast — does one UCB batch
  from a surrogate trained on n_init random points beat an equal number of
  random picks? — is the most direct answer to the "tautological" charge.
  Lead with it.
- Whether the batch-size trend holds in both init slices.
- Anything surprising, and any deviation from this brief.

Use static matplotlib/seaborn only, 300 DPI PNG, following this repo's
existing plot-style conventions.