"""Unit tests for the zero-shot prior-mean regret-reduction analysis.

Covers the informativeness axis, the headroom-normalised regret-reduction metric,
and the per-cell summary / trend statistics added for the benefit-vs-informativeness
main-figure panel (`src/frp_mlde/priors_mean/`).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from frp_mlde.priors_mean.data import informativeness_by_dataset, regret_reduction
from frp_mlde.priors_mean.stats import (
    informativeness_benefit_trend,
    regret_reduction_summary,
)


def _run_metrics(n_seeds: int = 10) -> pd.DataFrame:
    """Synthetic run-metrics with a helpful prior, a null prior, and a saturated dataset."""
    rng = np.random.default_rng(0)
    rows: list[dict] = []
    for seed in range(n_seeds):
        # 'easy' dataset: no_prior mid-landscape (headroom present).
        rows.append(dict(condition="no_prior", dataset="easy", seed=seed,
                         aucc_norm=0.50 + rng.normal(0, 0.01), final_best_norm=0.60))
        # esmif clearly beats no_prior; scrambled ~ matches it.
        rows.append(dict(condition="esmif", dataset="easy", seed=seed,
                         aucc_norm=0.70 + rng.normal(0, 0.01), final_best_norm=0.80))
        rows.append(dict(condition="scrambled_esmif", dataset="easy", seed=seed,
                         aucc_norm=0.50 + rng.normal(0, 0.01), final_best_norm=0.60))
        # 'sat' dataset: no_prior already near optimum (no headroom for final_best).
        rows.append(dict(condition="no_prior", dataset="sat", seed=seed,
                         aucc_norm=0.90, final_best_norm=0.99))
        rows.append(dict(condition="esmif", dataset="sat", seed=seed,
                         aucc_norm=0.90, final_best_norm=0.99))
    return pd.DataFrame(rows)


def _scores(n: int = 500) -> pd.DataFrame:
    """Synthetic scores where esmif correlates with DMS and its scramble does not."""
    rng = np.random.default_rng(1)
    frames = []
    for ds in ("easy", "sat"):
        dms = rng.normal(size=n)
        frames.append(pd.DataFrame({
            "dataset": ds,
            "DMS_score": dms,
            "esmif_llr": dms + rng.normal(0, 0.3, n),          # strong rank correlation
            "esmif_llr_scrambled": rng.normal(size=n),          # ~ zero correlation
        }))
    return pd.concat(frames, ignore_index=True)


class TestInformativeness:
    def test_oracle_is_one_and_scramble_near_zero(self):
        info = informativeness_by_dataset(_scores())
        oracle = info[info["condition"] == "oracle_dms"]["spearman"]
        assert (oracle == 1.0).all()
        scr = info[info["condition"] == "scrambled_esmif"]["spearman"].abs()
        assert (scr < 0.2).all()
        esmif = info[info["condition"] == "esmif"]["spearman"]
        assert (esmif > 0.7).all()

    def test_include_oracle_flag(self):
        info = informativeness_by_dataset(_scores(), include_oracle=False)
        assert "oracle_dms" not in set(info["condition"])


class TestRegretReduction:
    def test_benefit_is_linear_rescaling_of_paired_diff(self):
        rr = regret_reduction(_run_metrics(), metric="aucc_norm")
        easy = rr[(rr["dataset"] == "easy") & (rr["condition"] == "esmif")]
        # benefit = paired_diff / headroom, with a constant per-dataset headroom.
        assert easy["headroom"].nunique() == 1
        headroom = easy["headroom"].iloc[0]
        np.testing.assert_allclose(
            easy["benefit"], easy["paired_diff"] / headroom, rtol=1e-9
        )
        # Helpful prior => positive mean benefit.
        assert easy["benefit"].mean() > 0

    def test_saturated_cell_yields_nan_benefit(self):
        rr = regret_reduction(_run_metrics(), metric="final_best_norm")
        sat = rr[rr["dataset"] == "sat"]
        assert sat["headroom"].iloc[0] < 0.02
        assert sat["benefit"].isna().all()

    def test_no_prior_absent_returns_empty(self):
        df = _run_metrics()
        df = df[df["condition"] != "no_prior"]
        assert regret_reduction(df).empty


def _cell_summary_multi_dataset(n_datasets: int = 4) -> pd.DataFrame:
    """Synthetic per-cell table where benefit rises with informativeness in every dataset.

    ``informativeness_benefit_trend`` blocks by dataset (one within-dataset Spearman rho
    per dataset, tested with a one-sample Wilcoxon across datasets), so a fixture needs
    >=3 conditions per dataset across several datasets -- unlike the 2-condition,
    2-dataset ``_run_metrics``/``_scores`` fixtures used for the per-cell tests above.
    """
    informativeness_by_condition = {
        "corrected_pmms": 0.3, "uncorrected_pmms": 0.5, "esmif": 0.8,
        "scrambled_pmms": 0.0, "scrambled_esmif": 0.0, "oracle_dms": 1.0,
    }
    rng = np.random.default_rng(2)
    rows: list[dict] = []
    for i in range(n_datasets):
        ds = f"ds{i}"
        jitter = rng.normal(0, 0.01, size=len(informativeness_by_condition))
        for (cond, info), j in zip(informativeness_by_condition.items(), jitter):
            rows.append(dict(
                dataset=ds, condition=cond,
                spearman=info + j,
                benefit_mean=info + j,  # benefit == informativeness by construction
            ))
    return pd.DataFrame(rows)


class TestSummaryAndTrend:
    def test_summary_flags_significant_helpful_prior(self):
        summ = regret_reduction_summary(_run_metrics(), _scores(), metric="aucc_norm")
        easy_esmif = summ[(summ["dataset"] == "easy") & (summ["condition"] == "esmif")].iloc[0]
        assert easy_esmif["benefit_mean"] > 0
        assert easy_esmif["q < 0.05"] == "✓"
        # Scrambled control should not be flagged as helpful.
        scr = summ[(summ["dataset"] == "easy") & (summ["condition"] == "scrambled_esmif")].iloc[0]
        assert scr["q < 0.05"] == ""

    def test_summary_carries_nan_for_saturated_cell(self):
        summ = regret_reduction_summary(_run_metrics(), _scores(), metric="final_best_norm")
        sat = summ[summ["dataset"] == "sat"]
        assert sat["benefit_mean"].isna().all()

    def test_trend_blocks_by_dataset(self):
        # Two conditions per dataset (the _run_metrics/_scores fixtures) can't support a
        # within-dataset Spearman rho (needs >=3 points), so this uses the richer fixture.
        summ = _cell_summary_multi_dataset(n_datasets=4)
        trend = informativeness_benefit_trend(summ)
        full = trend[trend["group"] == "+ oracle (full range)"].iloc[0]
        # Effective n is datasets, not cells: 4 datasets x 6 conditions = 24 cells.
        assert full["n_datasets"] == 4
        assert full["n_cells"] == 24
        assert full["n_positive"] == 4
        assert full["rho_mean"] > 0.9
        assert not np.isnan(full["wilcoxon_p"])

    def test_trend_requires_min_conditions_per_dataset(self):
        # _run_metrics/_scores only ever have 2 conditions per dataset in a group, so no
        # per-dataset rho can be computed and the group is dropped rather than pooled.
        summ = regret_reduction_summary(_run_metrics(), _scores(), metric="aucc_norm")
        trend = informativeness_benefit_trend(summ)
        assert trend.empty


def test_empty_inputs_return_empty():
    assert informativeness_by_dataset(pd.DataFrame()).empty
    assert regret_reduction(pd.DataFrame()).empty
    assert regret_reduction_summary(pd.DataFrame(), pd.DataFrame()).empty
    assert informativeness_benefit_trend(pd.DataFrame()).empty
