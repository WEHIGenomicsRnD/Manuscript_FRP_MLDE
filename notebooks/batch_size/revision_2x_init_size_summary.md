# Batch size at a fixed initial design: result summary

Written analysis for `bo_batchsize_pg.ipynb` (executed 2026-12-21 on the 190-landscape
fixed-initial-design sweep, `data/batch_size/finebatch_191/`). Tables in
`output/finebatch_191/`, figures in `artifacts/finebatch_191/`. The superseded
`n_init == batch_size` sweep is not a comparator and no old-vs-new contrast was computed.

Unless stated otherwise every number is on the **primary stratum**: the 108 of 190 assays where
the larger budget consumes at most 25% of the candidate pool (`480 / (n_variants - 384) <= 0.25`).
That threshold was fixed before any result was inspected. The full 190-assay set is the §6
sensitivity. Effect sizes are in full-landscape min-max normalised units; `median_diff` is the
**median paired per-assay difference**, which is the quantity the Wilcoxon tests.

## 1. The headline: b = 384 against the budget-matched random control

The most direct answer to the "tautological" charge is whether a *single* UCB batch, from a
surrogate trained on nothing but the `n_init` random initial points, beats an equal number of
random picks. It does, on all three endpoints and in both slices:

| Endpoint | n_init | b=384 | random control | median paired gain [95% CI] | assays better | Holm *p* |
|---|---|---|---|---|---|---|
| Final best | 24 | 0.8997 | 0.9004 | **+0.0041** [-0.0001, 0.0140] | 64/108 | 5.6e-3 |
| Final best | 96 | 0.9215 | 0.9049 | **+0.0148** [0.0106, 0.0219] | 83/108 | 6.2e-10 |
| Cumulative mean | 24 | 0.5316 | 0.4476 | **+0.0330** [0.0277, 0.0464] | 99/108 | 8.4e-18 |
| Cumulative mean | 96 | 0.5689 | 0.4477 | **+0.0678** [0.0537, 0.0846] | 103/108 | 2.2e-18 |
| Top-1% precision | 24 | 0.0141 | 0.0102 | **+0.0041** [0.0030, 0.0062] | 91/108 | 3.9e-14 |
| Top-1% precision | 96 | 0.0190 | 0.0100 | **+0.0090** [0.0068, 0.0106] | 99/108 | 6.0e-18 |

The one marginal cell is **final best at `n_init = 24`**: the paired median gain is +0.0041 with a
bootstrap CI that touches zero, only 64 of 108 assays improve, and the *difference of medians* is
in fact -0.0007 — the sign of the contrast depends on which summary is taken. That is exactly the
arm and slice where the surrogate is weakest (one GP fit on 24 points) and the endpoint is most
saturated. Quadrupling the initial design to 96 resolves it: +0.0148, 83/108 assays, *p* = 6e-10.

**Every one of the 11 BO arms beats its budget-matched random control on every endpoint in both
slices** (Holm *p* < 0.05 with a positive median gain, 11/11 in all six cells; the same is true on
the full 190-assay set). The batch-size effect is therefore a gradient *within* a region that is
uniformly better than random, not a contrast between a working arm and a degenerate one.

## 2. Trend with batch size, with the effect size beside every rho

Per-assay Spearman rho between `b` and the endpoint over the 11 batch sizes (average-rank tie
correction), aggregated by median [bootstrap 95% CI] and Fisher-z mean.

| Endpoint | n_init | rho median [CI] | Fisher-z mean | frac. negative | best − worst arm | b=8 − b=384 |
|---|---|---|---|---|---|---|
| Final best | 24 | -0.709 [-0.773, -0.436] | -0.589 | 0.78 | 0.0434 (b=12 vs b=384) | 0.0405 |
| Final best | 96 | -0.527 [-0.627, -0.427] | -0.467 | 0.72 | 0.0252 (b=12 vs b=384) | 0.0217 |
| Cumulative mean | 24 | -0.982 [-0.991, -0.973] | -0.992 | 1.00 | 0.0568 (b=12 vs b=384) | 0.0558 |
| Cumulative mean | 96 | -0.982 [-0.991, -0.973] | -0.992 | 1.00 | 0.0223 (b=8 vs b=384) | 0.0223 |
| Top-1% precision | 24 | -0.900 [-0.920, -0.849] | -0.876 | 0.91 | 0.0141 (b=8 vs b=384) | 0.0141 |
| Top-1% precision | 96 | -0.869 [-0.900, -0.818] | -0.847 | 0.88 | 0.0115 (b=8 vs b=384) | 0.0115 |

**The ordering is near-perfect and the magnitude is small.** Cumulative mean has rho = -0.98 and is
negative on 100% of landscapes, but the whole spread from the best to the worst batch size is 0.057
of the landscape range at `n_init = 24` and **0.022** at `n_init = 96` — against a gap of 0.14 from
the best arm to the random control in both slices. The batch-size choice is worth roughly a sixth
of what running BO at all is worth, and a quarter of that at the larger initial design. Final best
is small in absolute terms throughout (0.025-0.043), consistent with its saturation. On top-1%
precision the spread is 0.014 of a precision that runs 0.014-0.031, i.e. the best batch size finds
about twice as many top-1% variants as the worst, out of 384 guided picks.

The optimum is not at the smallest batch: on final best `b = 12` beats `b = 8` in both slices
(0.9431 vs 0.9402 and 0.9467 vs 0.9432). Anything in `b <= 48` is operationally equivalent.

**Cumulative mean is reported as one endpoint.** The affine identity was verified numerically:
the initial-design mean is bit-identical across batch sizes within a (assay, seed, slice)
(`max_abs_reconstruction_error = 2.2e-16`) and the per-campaign rho including and excluding the
initial draw differ by exactly 0 for all 3,800 campaign sets in each slice
(`output/finebatch_191/cumulative_mean_identity_check.csv`). The reviewer's objection cannot arise
here by construction.

## 3. Does the trend hold in both initial-design slices?

Yes, and this is the defence against "the handicap has merely moved onto a worse-trained
surrogate".

- Per-assay rho is statistically indistinguishable between slices on cumulative mean (median
  difference 0.000, *p* = 0.48) and top-1% precision (+0.013, *p* = 0.26), and only marginally
  weaker at `n_init = 96` on final best (-0.709 → -0.527, median difference +0.058, *p* = 0.053).
- A larger initial design helps *every* arm, and it helps the large batches most: the paired
  `n_init 96 − 24` level gain on cumulative mean rises monotonically from +0.0074 at `b = 8` to
  +0.0262 at `b = 384` (all Holm *p* < 1e-16), and on final best from +0.0021 to +0.0130.
- So the two factors are separable and act in the expected directions: a bigger initial design
  partially rescues a large batch, but it does not remove the batch-size ordering.

## 4. Caveats, and how they were handled

- **Pool exhaustion.** Pool fraction consumed by the 480-evaluation budget: median 0.198, max
  0.932. 82 of 190 assays exceed the 25% threshold and are excluded from the primary analysis.
  `rho_vs_pool_fraction_{final_best,cum_mean_guided,top1_precision}.png` show the mechanism: rho
  collapses toward zero as the pool fraction
  rises. On the full set the conclusions are unchanged in direction but attenuated (final best
  rho -0.500 at `n_init = 24` against -0.709; best−worst 0.024 against 0.043).
- **NaN rho.** On the primary stratum 1 assay gave an undefined rho, in exactly one cell: final
  best at `n_init = 96` (the endpoint identical across all 11 batch sizes). All other primary cells
  are complete at 108. On the full 190-assay set the undefined counts are 12 and 27 for final best
  (`n_init` 24 and 96), 0 and 0 for cumulative mean, 1 and 7 for top-1% precision. These assays are
  dropped from the rho aggregate only; `n_assays` and `n_rho_defined` are both reported in
  `batch_size_trend.csv` so the denominator never changes silently, and the assays stay in the
  Friedman and Wilcoxon tests, which rank with ties.
- **Normalisation (deviation from the brief, see §5).** Full-landscape min-max, with a q1-q99
  sensitivity. Under q1-q99 every effect size grows by roughly 1.8-2.3x (cumulative mean
  best−worst 0.105 at `n_init` 24, 0.051 at 96) and no rho or sign changes — as it must, the map
  being affine per assay.
- **Rounds/batch confound.** At a fixed guided budget `rounds = 384/b` exactly, so nothing here can
  be attributed to batch size alone. The claim this experiment supports is *at a fixed budget, more
  adaptive rounds beats bigger batches*.
- **Greedy batch UCB.** No diversity penalty, so a large batch is `b` near-duplicate points by
  construction; part of the trend may be a property of greedy batch UCB rather than of batch size.
- **Control pairing.** The random control's draw is the permutation prefix of the same seeded RNG
  that supplies the BO arms' initial design, so it shares its first `n_init` variants at the same
  seed. The pairing reduces variance; the arms are not independent.
- **`b = 384` is not a random arm.** It fits one surrogate on `n_init` points and spends the whole
  guided budget on a single UCB batch — expected to be the weakest BO arm, and it is.

## 5. Deviations from the brief

1. **Per-(assay, seed) pool min/max normalisation was not used, because it is not computable.** The
   pipeline records only the evaluated variants, not the identity of the 384-variant holdout, so
   the pool's extremes are unknown for every seed; normalising to the best value any arm happened
   to find would make the denominator depend on the arms being compared. Primary normalisation is
   therefore the full-landscape min-max — the convention of the other two simulation figures — with
   q1-q99 as the sensitivity. Rho is unaffected either way. The ceiling this leaves is quantified
   instead (§6b of the notebook): on the primary stratum some arm reaches the landscape optimum in
   a median of 50% of seeds per assay.
2. **Top-1% precision for the random controls** is taken over their whole 408/480-variant draw
   rather than a 384-subset. The draw is uniform, so the expectation is identical and the control's
   estimate is slightly more precise.
3. The brief's old-data reference spreads (~0.06 final best, ~0.03 cumulative mean) are quoted here
   only as context in the brief itself; nothing was computed from the old experiment.

## 6. Anything surprising

- **The reviewer's objection does not survive removal of the confound, but neither does the old
  headline magnitude.** The cumulative-mean trend is as monotone as before (rho -0.98, negative on
  100% of landscapes) *with the initial draw provably irrelevant to it*, yet at `n_init = 96` the
  whole best-to-worst spread is only 0.022 of the landscape range.
- **Initial-design size and batch size interact.** The penalty for a large batch shrinks
  substantially when the surrogate is trained on 96 rather than 24 points, which is the mechanistic
  reading of why the trend exists at all: a large batch is penalised for acting on a model that has
  seen less data, not for the batching per se.
- **`b = 12`, not `b = 8`, is the best final-best arm in both slices.** The very smallest batch is
  not optimal, though the difference (0.003) is not actionable.
