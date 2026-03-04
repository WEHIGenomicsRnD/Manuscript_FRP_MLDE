"""Regression tests for PCA component bounds in CV utilities."""

import numpy as np
import pytest

from scripts.utils.interpret_model_utils import (
    fit_pca,
    kfold_cv_with_pca,
    loocv_with_pca,
    plot_learning_curves,
)


def test_kfold_cv_with_pca_clips_oversized_components() -> None:
    """k-fold CV should clip oversized PCA dimensions instead of crashing."""
    rng = np.random.default_rng(42)
    X_embeddings = rng.normal(size=(48, 60))
    y = rng.normal(size=48)

    with pytest.warns(RuntimeWarning, match="kfold_cv_with_pca"):
        result = kfold_cv_with_pca(
            X_embeddings=X_embeddings,
            y=y,
            k=5,
            n_components=50,
            model_type="dummy_mean",
            random_state=42,
        )

    assert result["y_true"].shape == (48,)
    assert result["y_pred"].shape == (48,)
    assert len(np.unique(result["fold_indices"])) == 5


def test_loocv_with_pca_clips_oversized_components() -> None:
    """LOOCV should clip oversized PCA dimensions for n-1 train size."""
    rng = np.random.default_rng(0)
    X_embeddings = rng.normal(size=(20, 30))
    y = rng.normal(size=20)

    with pytest.warns(RuntimeWarning, match="loocv_with_pca"):
        result = loocv_with_pca(
            X_embeddings=X_embeddings,
            y=y,
            n_components=40,
            model_type="dummy_median",
        )

    assert result["y_true"].shape == (20,)
    assert result["y_pred"].shape == (20,)


def test_fit_pca_clips_oversized_components() -> None:
    """fit_pca should clip n_components above min(n_samples, n_features)."""
    rng = np.random.default_rng(7)
    embeddings = rng.normal(size=(10, 8))

    with pytest.warns(RuntimeWarning, match="fit_pca"):
        pca, scaler, transformed = fit_pca(embeddings, n_components=20)

    assert transformed.shape == (10, 8)
    assert pca.n_components_ == 8
    assert scaler.mean_.shape == (8,)


def test_plot_learning_curves_clips_per_subset_components() -> None:
    """Learning curves should clip PCA dimensions for small train subsets."""
    rng = np.random.default_rng(123)
    X_embeddings = rng.normal(size=(20, 40))
    y = rng.normal(size=20)

    with pytest.warns(RuntimeWarning, match="plot_learning_curves"):
        train_sizes_abs, train_mean, train_std, val_mean, val_std = (
            plot_learning_curves(
                X_embeddings=X_embeddings,
                y=y,
                n_components=50,
                model_type="ridge",
                train_sizes=np.array([0.3]),
                cv=5,
                random_state=42,
            )
        )

    assert train_sizes_abs.shape == (1,)
    assert int(train_sizes_abs[0]) == 6
    assert train_mean.shape == (1,)
    assert train_std.shape == (1,)
    assert val_mean.shape == (1,)
    assert val_std.shape == (1,)


def test_kfold_cv_with_pca_rejects_nonpositive_components() -> None:
    """Non-positive PCA dimensions should raise clear validation errors."""
    rng = np.random.default_rng(9)
    X_embeddings = rng.normal(size=(20, 10))
    y = rng.normal(size=20)

    with pytest.raises(ValueError, match="must be positive"):
        kfold_cv_with_pca(
            X_embeddings=X_embeddings,
            y=y,
            k=5,
            n_components=0,
            model_type="dummy_mean",
            random_state=42,
        )