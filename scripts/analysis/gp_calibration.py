#!/usr/bin/env python3
"""Evaluate GP predictive calibration on tested single mutants.

The analysis uses repeated out-of-fold predictions. It compares shuffled
variant folds with folds grouped by residue position. Scaling and PCA follow
the campaign notebooks. Predictive intervals include the GP likelihood noise.
"""

from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path
from statistics import NormalDist

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from botorch.fit import fit_gpytorch_mll
from botorch.models import SingleTaskGP
from gpytorch.kernels import RBFKernel
from gpytorch.means import ConstantMean
from gpytorch.mlls import ExactMarginalLogLikelihood
from scipy import stats
from sklearn.decomposition import PCA
from sklearn.metrics import r2_score
from sklearn.model_selection import GroupKFold, KFold
from sklearn.preprocessing import StandardScaler


LEVELS = np.array([0.50, 0.80, 0.90, 0.95])
MUTATION_PATTERN = re.compile(r"^[A-Z](\d+)[A-Z]$")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=20)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--pcs", type=int, default=3)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--maxiter", type=int, default=150)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("reports/gp_calibration"),
    )
    return parser.parse_args()


def load_data(
    repo_root: Path,
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray, np.ndarray]:
    outcomes = pd.read_csv(repo_root / "data/mlde/summary_weighted_activity.csv")
    embeddings = pd.read_csv(
        repo_root / "data/plm/miRFPnano3_mutants_embeddings.csv.gz"
    )

    singles = outcomes[
        outcomes["Sample_ID"].str.fullmatch(r"[A-Z]\d+[A-Z]", na=False)
    ].copy()
    value_columns = ["FI_brightness", "FI_expression", "Weighted_Activity"]
    singles = singles.groupby("Sample_ID", as_index=False)[value_columns].mean()
    singles["Position"] = singles["Sample_ID"].map(
        lambda value: int(MUTATION_PATTERN.match(value).group(1))
    )

    embedding_columns = [c for c in embeddings.columns if c.startswith("embedding_")]
    merged = singles.merge(
        embeddings[["header", *embedding_columns]],
        left_on="Sample_ID",
        right_on="header",
        how="inner",
        validate="one_to_one",
    )
    if len(merged) != len(singles):
        missing = sorted(set(singles["Sample_ID"]) - set(merged["Sample_ID"]))
        raise ValueError(f"Missing embeddings for {missing}")

    X = merged[embedding_columns].to_numpy(dtype=np.float64)
    X_catalogue = embeddings[embedding_columns].to_numpy(dtype=np.float64)
    y = merged["Weighted_Activity"].to_numpy(dtype=np.float64)
    return merged[["Sample_ID", "Position", *value_columns]], X, y, X_catalogue


def campaign_features(
    X: np.ndarray,
    X_catalogue: np.ndarray,
    pcs: int,
    seed: int,
) -> np.ndarray:
    """Apply the unsupervised feature pipeline used for rounds two and three."""
    scaler = StandardScaler()
    catalogue_scaled = scaler.fit_transform(X_catalogue)
    pca = PCA(n_components=pcs, random_state=seed)
    pca.fit(catalogue_scaled)
    return pca.transform(scaler.transform(X))


def fit_gp(
    X_train: np.ndarray,
    y_train: np.ndarray,
    maxiter: int,
    seed: int,
) -> SingleTaskGP:
    torch.manual_seed(seed)
    train_x = torch.as_tensor(X_train, dtype=torch.double)
    train_y = torch.as_tensor(y_train, dtype=torch.double).unsqueeze(-1)

    mean_module = ConstantMean()
    mean_module.initialize(constant=1.0)
    model = SingleTaskGP(
        train_X=train_x,
        train_Y=train_y,
        covar_module=RBFKernel(),
        mean_module=mean_module,
    )
    mll = ExactMarginalLogLikelihood(model.likelihood, model)
    fit_gpytorch_mll(
        mll,
        optimizer_kwargs={"options": {"maxiter": maxiter}},
    )
    model.eval()
    model.likelihood.eval()
    return model


def predict(
    model: SingleTaskGP,
    X_test: np.ndarray,
    observation_noise: bool,
) -> tuple[np.ndarray, np.ndarray]:
    test_x = torch.as_tensor(X_test, dtype=torch.double)
    with torch.no_grad():
        posterior = model.posterior(test_x, observation_noise=observation_noise)
    mean = posterior.mean.squeeze(-1).detach().cpu().numpy()
    std = (
        posterior.variance.clamp_min(1e-12).sqrt().squeeze(-1).detach().cpu().numpy()
    )
    return mean, std


def make_splitter(
    split_method: str,
    folds: int,
    seed: int,
):
    if split_method == "variant":
        return KFold(n_splits=folds, shuffle=True, random_state=seed)
    if split_method == "position":
        return GroupKFold(n_splits=folds, shuffle=True, random_state=seed)
    raise ValueError(f"Unknown split method {split_method}")


def run_oof(
    metadata: pd.DataFrame,
    X: np.ndarray,
    y: np.ndarray,
    split_method: str,
    repeats: int,
    folds: int,
    seed: int,
    maxiter: int,
) -> pd.DataFrame:
    rows: list[dict] = []
    groups = metadata["Position"].to_numpy()

    for repeat in range(repeats):
        repeat_seed = seed + repeat
        splitter = make_splitter(split_method, folds, repeat_seed)
        split_iterator = splitter.split(X, y, groups if split_method == "position" else None)

        for fold, (train_idx, test_idx) in enumerate(split_iterator):
            model = fit_gp(
                X[train_idx],
                y[train_idx],
                maxiter=maxiter,
                seed=repeat_seed * 100 + fold,
            )
            latent_mean, latent_std = predict(model, X[test_idx], False)
            observed_mean, observed_std = predict(model, X[test_idx], True)
            baseline_mean = float(np.mean(y[train_idx]))
            baseline_std = float(
                np.std(y[train_idx], ddof=1) * math.sqrt(1.0 + 1.0 / len(train_idx))
            )

            for local_index, sample_index in enumerate(test_idx):
                rows.append(
                    {
                        "split_method": split_method,
                        "repeat": repeat,
                        "fold": fold,
                        "sample_index": int(sample_index),
                        "Sample_ID": metadata.iloc[sample_index]["Sample_ID"],
                        "Position": int(metadata.iloc[sample_index]["Position"]),
                        "observed": float(y[sample_index]),
                        "predicted_mean": float(observed_mean[local_index]),
                        "latent_std": float(latent_std[local_index]),
                        "predictive_std": float(observed_std[local_index]),
                        "baseline_mean": baseline_mean,
                        "baseline_std": baseline_std,
                    }
                )

        print(f"{split_method} repeat {repeat + 1}/{repeats}", flush=True)

    return pd.DataFrame(rows)


def interval_z(level: float) -> float:
    return NormalDist().inv_cdf((1.0 + level) / 2.0)


def nlpd(y: np.ndarray, mean: np.ndarray, std: np.ndarray) -> float:
    variance = np.maximum(std**2, 1e-12)
    values = 0.5 * np.log(2.0 * math.pi * variance) + 0.5 * (y - mean) ** 2 / variance
    return float(np.mean(values))


def summarise_predictions(predictions: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    coverage_rows: list[dict] = []
    metric_rows: list[dict] = []

    for (split_method, repeat), group in predictions.groupby(["split_method", "repeat"]):
        y = group["observed"].to_numpy()
        mean = group["predicted_mean"].to_numpy()

        for uncertainty, column in [
            ("latent", "latent_std"),
            ("observed", "predictive_std"),
        ]:
            std = group[column].to_numpy()
            residual = y - mean
            standardised = residual / std
            abs_error = np.abs(residual)
            rho, rho_p = stats.spearmanr(std, abs_error)

            metric_rows.append(
                {
                    "split_method": split_method,
                    "repeat": int(repeat),
                    "uncertainty": uncertainty,
                    "r2": float(r2_score(y, mean)),
                    "spearman_prediction": float(stats.spearmanr(y, mean).statistic),
                    "nlpd": nlpd(y, mean, std),
                    "baseline_nlpd": nlpd(
                        y,
                        group["baseline_mean"].to_numpy(),
                        group["baseline_std"].to_numpy(),
                    ),
                    "z_mean": float(np.mean(standardised)),
                    "z_std": float(np.std(standardised, ddof=1)),
                    "median_predictive_std": float(np.median(std)),
                    "uncertainty_error_rho": float(rho),
                    "uncertainty_error_p": float(rho_p),
                }
            )

            for level in LEVELS:
                z_value = interval_z(float(level))
                covered = np.abs(residual) <= z_value * std
                coverage_rows.append(
                    {
                        "split_method": split_method,
                        "repeat": int(repeat),
                        "uncertainty": uncertainty,
                        "nominal_coverage": float(level),
                        "observed_coverage": float(np.mean(covered)),
                        "median_interval_width": float(np.median(2.0 * z_value * std)),
                    }
                )

    return pd.DataFrame(coverage_rows), pd.DataFrame(metric_rows)


def plot_reliability(coverage: pd.DataFrame, output_dir: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5), sharex=True, sharey=True)
    panels = [
        (axes[0], "observed", "Predictive intervals for measured outcomes"),
        (axes[1], "latent", "Latent-function intervals"),
    ]
    colours = {"variant": "#1b9e77", "position": "#7570b3"}
    labels = {"variant": "Shuffled variant folds", "position": "Position-grouped folds"}

    for axis, uncertainty, title in panels:
        subset = coverage[coverage["uncertainty"] == uncertainty]
        for split_method in ["variant", "position"]:
            group = subset[subset["split_method"] == split_method]
            summary = group.groupby("nominal_coverage")["observed_coverage"].agg(
                mean="mean",
                lower=lambda values: np.quantile(values, 0.025),
                upper=lambda values: np.quantile(values, 0.975),
            )
            x = summary.index.to_numpy()
            axis.plot(
                x,
                summary["mean"],
                marker="o",
                color=colours[split_method],
                label=labels[split_method],
            )
            axis.fill_between(
                x,
                summary["lower"],
                summary["upper"],
                color=colours[split_method],
                alpha=0.16,
            )

        axis.plot([0.45, 1.0], [0.45, 1.0], color="black", linestyle="--", linewidth=1)
        axis.set_title(title)
        axis.set_xlabel("Nominal coverage")
        axis.grid(alpha=0.25)

    axes[0].set_ylabel("Observed out-of-fold coverage")
    axes[0].legend(frameon=False)
    fig.tight_layout()
    for suffix in ["png", "pdf"]:
        fig.savefig(output_dir / f"reliability_diagram.{suffix}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_standardised_residuals(predictions: pd.DataFrame, metrics: pd.DataFrame, output_dir: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))
    colours = {"variant": "#1b9e77", "position": "#7570b3"}
    labels = {"variant": "Shuffled variant folds", "position": "Position-grouped folds"}

    for split_method in ["variant", "position"]:
        subset = predictions[predictions["split_method"] == split_method]
        z_values = (subset["observed"] - subset["predicted_mean"]) / subset["predictive_std"]
        axes[0].hist(
            z_values,
            bins=np.linspace(-5, 5, 31),
            density=True,
            alpha=0.35,
            color=colours[split_method],
            label=labels[split_method],
        )

        ordered = np.sort(z_values.to_numpy())
        probabilities = (np.arange(len(ordered)) + 0.5) / len(ordered)
        theoretical = stats.norm.ppf(probabilities)
        axes[1].plot(
            theoretical,
            ordered,
            color=colours[split_method],
            linewidth=1.5,
            label=labels[split_method],
        )

    x_grid = np.linspace(-5, 5, 400)
    axes[0].plot(x_grid, stats.norm.pdf(x_grid), color="black", linestyle="--", label="Standard normal")
    axes[0].set_xlabel("Standardised residual")
    axes[0].set_ylabel("Density")
    axes[0].set_title("Predictive residual distribution")
    axes[0].legend(frameon=False, fontsize=9)
    axes[0].grid(alpha=0.2)

    axes[1].plot([-4, 4], [-4, 4], color="black", linestyle="--", linewidth=1)
    axes[1].set_xlabel("Standard normal quantile")
    axes[1].set_ylabel("Observed residual quantile")
    axes[1].set_title("Normal quantile plot")
    axes[1].grid(alpha=0.2)

    position_metrics = metrics[
        (metrics["split_method"] == "position") & (metrics["uncertainty"] == "observed")
    ]
    fig.suptitle(
        "Position-grouped median residual SD "
        f"{position_metrics['z_std'].median():.2f} across repeats",
        y=1.02,
    )
    fig.tight_layout()
    for suffix in ["png", "pdf"]:
        fig.savefig(output_dir / f"standardised_residuals.{suffix}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_canonical_intervals(predictions: pd.DataFrame, output_dir: Path) -> None:
    subset = predictions[
        (predictions["split_method"] == "position") & (predictions["repeat"] == 0)
    ].copy()
    subset = subset.sort_values("observed").reset_index(drop=True)
    z_value = interval_z(0.90)
    subset["lower"] = subset["predicted_mean"] - z_value * subset["predictive_std"]
    subset["upper"] = subset["predicted_mean"] + z_value * subset["predictive_std"]
    subset["covered"] = subset["observed"].between(subset["lower"], subset["upper"])

    x = np.arange(len(subset))
    fig, axis = plt.subplots(figsize=(11, 5))
    axis.fill_between(x, subset["lower"], subset["upper"], color="#7570b3", alpha=0.22)
    axis.plot(x, subset["predicted_mean"], color="#7570b3", linewidth=1.5, label="GP mean")
    axis.scatter(
        x[subset["covered"]],
        subset.loc[subset["covered"], "observed"],
        color="black",
        s=24,
        label="Covered observation",
        zorder=3,
    )
    axis.scatter(
        x[~subset["covered"]],
        subset.loc[~subset["covered"], "observed"],
        color="#d95f02",
        marker="x",
        s=45,
        label="Missed observation",
        zorder=4,
    )
    axis.set_xlabel("Single mutants sorted by observed weighted activity")
    axis.set_ylabel("Weighted activity")
    axis.set_title(
        "Position-grouped out-of-fold predictions with 90% predictive intervals\n"
        f"Observed coverage {subset['covered'].mean():.1%} in repeat 1"
    )
    axis.grid(alpha=0.2)
    axis.legend(frameon=False, ncol=3)
    fig.tight_layout()
    for suffix in ["png", "pdf"]:
        fig.savefig(output_dir / f"position_grouped_intervals.{suffix}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_uncertainty_vs_error(predictions: pd.DataFrame, output_dir: Path) -> None:
    subset = predictions[
        (predictions["split_method"] == "position") & (predictions["repeat"] == 0)
    ].copy()
    subset["absolute_error"] = np.abs(subset["observed"] - subset["predicted_mean"])
    rho, p_value = stats.spearmanr(subset["predictive_std"], subset["absolute_error"])

    fig, axis = plt.subplots(figsize=(6, 4.5))
    axis.scatter(
        subset["predictive_std"],
        subset["absolute_error"],
        color="#7570b3",
        alpha=0.8,
        s=32,
    )
    axis.set_xlabel("GP predictive standard deviation")
    axis.set_ylabel("Absolute out-of-fold error")
    axis.set_title(
        "Does GP uncertainty identify larger errors?\n"
        f"Position-grouped repeat 1, Spearman rho {rho:.2f}, p {p_value:.3f}"
    )
    axis.grid(alpha=0.2)
    fig.tight_layout()
    for suffix in ["png", "pdf"]:
        fig.savefig(output_dir / f"uncertainty_vs_error.{suffix}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def write_summary(
    metadata: pd.DataFrame,
    coverage: pd.DataFrame,
    metrics: pd.DataFrame,
    args: argparse.Namespace,
    output_dir: Path,
) -> None:
    summary_rows: list[dict] = []
    for keys, group in coverage.groupby(["split_method", "uncertainty", "nominal_coverage"]):
        split_method, uncertainty, nominal = keys
        summary_rows.append(
            {
                "split_method": split_method,
                "uncertainty": uncertainty,
                "nominal_coverage": nominal,
                "coverage_median": group["observed_coverage"].median(),
                "coverage_q025": group["observed_coverage"].quantile(0.025),
                "coverage_q975": group["observed_coverage"].quantile(0.975),
                "median_interval_width": group["median_interval_width"].median(),
            }
        )
    summary = pd.DataFrame(summary_rows)
    summary.to_csv(output_dir / "coverage_summary.csv", index=False)
    metrics.to_csv(output_dir / "metrics_by_repeat.csv", index=False)

    position_observed = metrics[
        (metrics["split_method"] == "position") & (metrics["uncertainty"] == "observed")
    ]
    position_nlpd_gain = (
        position_observed["baseline_nlpd"] - position_observed["nlpd"]
    )
    position_coverage = summary[
        (summary["split_method"] == "position") & (summary["uncertainty"] == "observed")
    ]
    configuration = {
        "n_unique_single_mutants": int(len(metadata)),
        "n_positions": int(metadata["Position"].nunique()),
        "target": "Weighted_Activity",
        "repeats": args.repeats,
        "folds": args.folds,
        "pca_components": args.pcs,
        "feature_preprocessing": (
            "StandardScaler and PCA fit on the full unlabelled candidate catalogue"
        ),
        "outcome_transform": "none",
        "seed": args.seed,
        "gp_kernel": "RBF",
        "gp_noise": "learned homoskedastic Gaussian likelihood",
    }
    (output_dir / "configuration.json").write_text(json.dumps(configuration, indent=2) + "\n")

    lines = [
        "# Retrospective GP calibration analysis",
        "",
        f"The analysis used {len(metadata)} unique single mutants across "
        f"{metadata['Position'].nunique()} residue positions.",
        "The analysis averaged the two K51G measurements across rounds.",
        "Scaling and PCA were fit on the full unlabelled candidate catalogue.",
        "This matches the feature pipeline used in the campaign notebooks.",
        "Predictive intervals include the GP likelihood noise.",
        "",
        "## Position-grouped results",
        "",
        "| Nominal coverage | Median observed coverage | 95% repeat range | Median interval width |",
        "|---:|---:|---:|---:|",
    ]
    for row in position_coverage.itertuples(index=False):
        lines.append(
            f"| {row.nominal_coverage:.0%} | {row.coverage_median:.1%} | "
            f"{row.coverage_q025:.1%} to {row.coverage_q975:.1%} | "
            f"{row.median_interval_width:.3f} |"
        )
    lines.extend(
        [
            "",
            f"Median standardised residual SD was {position_observed['z_std'].median():.3f}.",
            f"Median NLPD was {position_observed['nlpd'].median():.3f}.",
            f"Median baseline NLPD was {position_observed['baseline_nlpd'].median():.3f}.",
            f"Median GP NLPD improvement over baseline was {position_nlpd_gain.median():.3f}.",
            f"Median prediction Spearman rho was "
            f"{position_observed['spearman_prediction'].median():.3f}.",
            f"Median correlation between predictive SD and absolute error was "
            f"{position_observed['uncertainty_error_rho'].median():.3f}.",
            "",
            "Coverage values come from retrospective out-of-fold predictions.",
            "They do not reproduce the historical round-by-round acquisition models.",
            "Raw replicate measurements were unavailable for variant-specific noise estimates.",
        ]
    )
    (output_dir / "README.md").write_text("\n".join(lines) + "\n")


def main() -> None:
    args = parse_args()
    repo_root = Path(__file__).resolve().parents[2]
    output_dir = repo_root / args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    torch.set_default_dtype(torch.double)
    metadata, X_raw, y, X_catalogue = load_data(repo_root)
    X = campaign_features(X_raw, X_catalogue, args.pcs, args.seed)
    print(
        f"Loaded {len(metadata)} unique single mutants across "
        f"{metadata['Position'].nunique()} positions",
        flush=True,
    )

    predictions = []
    for split_method in ["variant", "position"]:
        predictions.append(
            run_oof(
                metadata,
                X,
                y,
                split_method=split_method,
                repeats=args.repeats,
                folds=args.folds,
                seed=args.seed,
                maxiter=args.maxiter,
            )
        )
    prediction_frame = pd.concat(predictions, ignore_index=True)
    coverage, metrics = summarise_predictions(prediction_frame)

    prediction_frame.to_csv(output_dir / "oof_predictions.csv", index=False)
    coverage.to_csv(output_dir / "coverage_by_repeat.csv", index=False)
    plot_reliability(coverage, output_dir)
    plot_standardised_residuals(prediction_frame, metrics, output_dir)
    plot_canonical_intervals(prediction_frame, output_dir)
    plot_uncertainty_vs_error(prediction_frame, output_dir)
    write_summary(metadata, coverage, metrics, args, output_dir)
    print(f"Wrote calibration report to {output_dir}", flush=True)


if __name__ == "__main__":
    main()
