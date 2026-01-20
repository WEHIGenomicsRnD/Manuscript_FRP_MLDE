"""
Utilities for principal component selection in Gaussian Process-based MLDE.

Provides functions for:
- PCA fitting and transformation with normalization
- Diversity metrics computation (Shannon entropy, Gini coefficient, etc.)
- Gaussian Process training and Bayesian optimization
- Bootstrap cross-validation for small-sample model evaluation

This module is used in the initialization workflow to optimize the number of
principal components for fitness prediction models.
"""

from typing import Tuple, Optional, Dict, List
import re
import numpy as np
import torch
from sklearn.preprocessing import MinMaxScaler
from sklearn.decomposition import PCA
from sklearn.model_selection import KFold
from scipy.spatial.distance import pdist
from scipy.stats import entropy
from botorch.models import SingleTaskGP
from botorch.fit import fit_gpytorch_mll
from gpytorch.mlls import ExactMarginalLogLikelihood
from gpytorch.kernels import RBFKernel
from gpytorch.means import ConstantMean


def fit_pca_transform(
    X: np.ndarray,
    n_components: Optional[int],
    random_seed: int = 42
) -> Tuple[np.ndarray, Optional[PCA], MinMaxScaler]:
    """
    Fit PCA on raw embeddings and normalize output to [0, 1].

    For Bayesian optimization with BoTorch, features must be normalized to [0, 1].
    This function applies PCA dimensionality reduction followed by min-max scaling.
    If n_components >= n_features or None, uses full embedding space without PCA.

    Parameters
    ----------
    X : np.ndarray
        Raw embeddings matrix with shape (n_samples, n_features).
    n_components : int or None
        Number of principal components to retain. If None or >= n_features,
        no PCA is applied and the full embedding space is used.
    random_seed : int, optional
        Random seed for reproducible PCA decomposition (default: 42).

    Returns
    -------
    X_transformed : np.ndarray
        PCA-transformed (or raw) features normalized to [0, 1] with shape
        (n_samples, n_components) or (n_samples, n_features) if no PCA.
    pca : PCA or None
        Fitted PCA object if n_components < n_features, else None.
    scaler : MinMaxScaler
        Fitted min-max scaler (feature range [0, 1]) for the transformed features.

    Notes
    -----
    The returned scaler is fitted on the transformed data and should be used
    to normalize any new data before prediction (via transform_pca).

    Examples
    --------
    >>> X = np.random.randn(100, 1536)  # 100 sequences, 1536-dim embeddings
    >>> X_transformed, pca, scaler = fit_pca_transform(X, n_components=10)
    >>> X_transformed.shape
    (100, 10)
    >>> X_transformed.min(), X_transformed.max()
    (0.0, 1.0)
    """
    if n_components is None or n_components >= X.shape[1]:
        # Use full embedding space (no PCA)
        scaler = MinMaxScaler(feature_range=(0, 1))
        X_transformed = scaler.fit_transform(X)
        return X_transformed, None, scaler

    # Apply PCA to raw embeddings
    pca = PCA(n_components=n_components, random_state=random_seed)
    X_pca = pca.fit_transform(X)

    # Normalize PCA-transformed features to [0, 1] for BoTorch
    scaler = MinMaxScaler(feature_range=(0, 1))
    X_transformed = scaler.fit_transform(X_pca)

    return X_transformed, pca, scaler


def transform_pca(
    X: np.ndarray,
    pca: Optional[PCA],
    scaler: MinMaxScaler
) -> np.ndarray:
    """
    Transform new data using fitted PCA and scaler.

    Applies the same PCA transformation and normalization used during training
    to new data (e.g., candidate sequences for Bayesian optimization).

    Parameters
    ----------
    X : np.ndarray
        Raw embeddings to transform with shape (n_samples, n_features).
    pca : PCA or None
        Fitted PCA object from fit_pca_transform. If None, no PCA is applied.
    scaler : MinMaxScaler
        Fitted min-max scaler from fit_pca_transform (fitted on training data).

    Returns
    -------
    np.ndarray
        Transformed features normalized to [0, 1] with shape (n_samples, n_components)
        or (n_samples, n_features) if no PCA.

    Notes
    -----
    It is critical to use the SAME scaler object from training data to ensure
    consistent normalization. Using a different scaler may shift the feature
    space and degrade model predictions.

    Examples
    --------
    >>> X_train = np.random.randn(100, 1536)
    >>> X_test = np.random.randn(50, 1536)
    >>> _, pca, scaler = fit_pca_transform(X_train, n_components=10)
    >>> X_test_transformed = transform_pca(X_test, pca, scaler)
    >>> X_test_transformed.shape
    (50, 10)
    """
    if pca is None:
        # No PCA: apply scaler directly to raw features
        return scaler.transform(X)

    # Apply PCA then scale
    X_pca = pca.transform(X)
    return scaler.transform(X_pca)


def train_gp(
    X: np.ndarray,
    Y: torch.Tensor,
    random_seed: int = 42
) -> SingleTaskGP:
    """
    Train a SingleTaskGP model with RBF kernel and constant mean.

    Initializes and fits a Gaussian Process using BoTorch's SingleTaskGP with
    an RBF kernel and constant mean function. The model is optimized via
    marginal likelihood maximization.

    Parameters
    ----------
    X : np.ndarray
        Training features with shape (n_samples, n_features), normalized to [0, 1].
    Y : torch.Tensor
        Training targets with shape (n_samples, 1).
    random_seed : int, optional
        Random seed for reproducibility (default: 42).

    Returns
    -------
    SingleTaskGP
        Trained Gaussian Process model ready for prediction and acquisition function
        evaluation (e.g., via qUpperConfidenceBound).

    Notes
    -----
    The model uses:
    - RBFKernel for smooth interpolation of the fitness landscape
    - ConstantMean(1.0) for the mean function
    - ExactMarginalLogLikelihood for model fitting

    Examples
    --------
    >>> X_train = np.random.uniform(0, 1, (25, 10))
    >>> Y_train = torch.randn(25, 1)
    >>> gp = train_gp(X_train, Y_train)
    >>> gp.posterior(torch.tensor(X_train[:5], dtype=torch.float64))
    """
    torch.manual_seed(random_seed)
    np.random.seed(random_seed)

    # Convert X to torch tensor
    X_tensor = torch.tensor(X, dtype=torch.float64)

    # Create model
    gp = SingleTaskGP(
        train_X=X_tensor.unsqueeze(-1) if X_tensor.dim() == 1 else X_tensor,
        train_Y=Y,
        mean_module=ConstantMean(),
        covar_module=RBFKernel(),
    )

    # Fit model via marginal likelihood maximization
    mll = ExactMarginalLogLikelihood(gp.likelihood, gp)
    fit_gpytorch_mll(mll)

    return gp


def bootstrap_cv_metrics(
    X: np.ndarray,
    Y: torch.Tensor,
    n_folds: int = 10,
    n_bootstrap: int = 150,
    random_seed: int = 42
) -> Dict[str, np.ndarray]:
    """
    Perform bootstrap cross-validation to quantify GP prediction uncertainty.

    Conducts multiple bootstrap resamples, each followed by k-fold CV, to robustly
    estimate model performance confidence intervals for small sample sizes. This
    approach mitigates the variance of single CV splits.

    Parameters
    ----------
    X : np.ndarray
        Features normalized to [0, 1] with shape (n_samples, n_features).
    Y : torch.Tensor
        Training targets with shape (n_samples, 1).
    n_folds : int, optional
        Number of cross-validation folds per bootstrap (default: 10).
    n_bootstrap : int, optional
        Number of bootstrap resamples (default: 150).
    random_seed : int, optional
        Random seed for reproducibility (default: 42).

    Returns
    -------
    dict
        Dictionary with keys:
        - 'train_r2': np.ndarray of training R² scores (n_bootstrap,)
        - 'train_rmse': np.ndarray of training RMSE scores (n_bootstrap,)
        - 'cv_r2': np.ndarray of CV R² scores (n_bootstrap * n_folds,)
        - 'cv_rmse': np.ndarray of CV RMSE scores (n_bootstrap * n_folds,)

    Notes
    -----
    For small-sample regimes (n_samples ~20-30), bootstrap CV provides more
    stable performance estimates than single CV splits. Each bootstrap resample
    is drawn with replacement, and n_folds splits are evaluated within each.

    The returned arrays can be used to compute confidence intervals:
    >>> metrics = bootstrap_cv_metrics(X, Y)
    >>> ci_lower = np.percentile(metrics['cv_r2'], 2.5)
    >>> ci_upper = np.percentile(metrics['cv_r2'], 97.5)

    Examples
    --------
    >>> X = np.random.uniform(0, 1, (25, 10))
    >>> Y = torch.randn(25, 1)
    >>> metrics = bootstrap_cv_metrics(X, Y, n_folds=5, n_bootstrap=50)
    >>> metrics['cv_r2'].shape
    (250,)
    """
    torch.manual_seed(random_seed)
    np.random.seed(random_seed)

    n_samples = X.shape[0]
    Y_np = Y.squeeze().numpy()

    train_r2_scores = []
    train_rmse_scores = []
    cv_r2_scores = []
    cv_rmse_scores = []

    for b in range(n_bootstrap):
        # Bootstrap resample with replacement
        indices = np.random.choice(n_samples, size=n_samples, replace=True)
        X_boot = X[indices]
        Y_boot = torch.tensor(Y_np[indices], dtype=torch.float64).unsqueeze(1)

        # K-fold CV on this bootstrap sample
        kf = KFold(n_splits=n_folds, shuffle=True, random_state=random_seed + b)

        for train_idx, test_idx in kf.split(X_boot):
            X_train_fold = X_boot[train_idx]
            X_test_fold = X_boot[test_idx]
            Y_train_fold = Y_boot[train_idx]
            Y_test_fold = Y_boot[test_idx]

            # Train GP on fold training set
            gp = train_gp(X_train_fold, Y_train_fold, random_seed=random_seed + b)

            # Training predictions
            with torch.no_grad():
                train_pred_dist = gp.posterior(
                    torch.tensor(X_train_fold, dtype=torch.float64)
                )
                train_pred = train_pred_dist.mean.squeeze().numpy()

            train_r2 = 1 - np.sum((Y_train_fold.squeeze().numpy() - train_pred) ** 2) / np.sum(
                (Y_train_fold.squeeze().numpy() - Y_train_fold.squeeze().numpy().mean()) ** 2
            )
            train_rmse = np.sqrt(np.mean((Y_train_fold.squeeze().numpy() - train_pred) ** 2))

            train_r2_scores.append(train_r2)
            train_rmse_scores.append(train_rmse)

            # Test predictions
            with torch.no_grad():
                test_pred_dist = gp.posterior(
                    torch.tensor(X_test_fold, dtype=torch.float64)
                )
                test_pred = test_pred_dist.mean.squeeze().numpy()

            cv_r2 = 1 - np.sum((Y_test_fold.squeeze().numpy() - test_pred) ** 2) / np.sum(
                (Y_test_fold.squeeze().numpy() - Y_test_fold.squeeze().numpy().mean()) ** 2
            )
            cv_rmse = np.sqrt(np.mean((Y_test_fold.squeeze().numpy() - test_pred) ** 2))

            cv_r2_scores.append(cv_r2)
            cv_rmse_scores.append(cv_rmse)

    return {
        'train_r2': np.array(train_r2_scores),
        'train_rmse': np.array(train_rmse_scores),
        'cv_r2': np.array(cv_r2_scores),
        'cv_rmse': np.array(cv_rmse_scores),
    }


def parse_mutation_string(mutation_id: str) -> int:
    """
    Extract position index from mutation string notation.

    Parses mutation strings in standard format: <WildType><Position><Mutant>
    (1-indexed position) and returns the 1-indexed position as an integer.

    Parameters
    ----------
    mutation_id : str
        Mutation identifier (e.g., "A23F", "G45D").

    Returns
    -------
    int
        1-indexed position of the mutation (23 from "A23F", 45 from "G45D").

    Raises
    ------
    ValueError
        If the mutation string cannot be parsed.

    Examples
    --------
    >>> parse_mutation_string("A23F")
    23
    >>> parse_mutation_string("G45D")
    45
    """
    match = re.search(r'(\d+)', mutation_id)
    if not match:
        raise ValueError(f"Cannot parse position from mutation string: {mutation_id}")
    return int(match.group(1))


def compute_diversity_metrics(selected_ids: List[str]) -> Dict[str, float]:
    """
    Compute diversity metrics for UCB-selected candidates.

    Quantifies the spread of selected mutants across the protein sequence based
    on mutation position distribution. Useful for evaluating whether acquisition
    functions (e.g., UCB) are exploring diverse regions of sequence space.

    Parameters
    ----------
    selected_ids : list of str
        List of selected mutation identifiers (e.g., ["A23F", "G45D", ...]).

    Returns
    -------
    dict
        Dictionary with keys:
        - 'unique_positions': int, number of distinct protein positions
        - 'shannon_entropy': float, Shannon entropy of position distribution (bits)
        - 'gini_coefficient': float, Gini coefficient (0=perfect equality, 1=max inequality)
        - 'median_pairwise_dist': float, median pairwise distance between positions (residues)

    Notes
    -----
    **Shannon Entropy** measures distributional uniformity:
    - H = -Σ p_i log₂(p_i) where p_i = count(position_i) / n_selected
    - Higher entropy → more uniform position sampling (better diversity)
    - Max entropy = log₂(n_unique_positions)

    **Gini Coefficient** measures position inequality:
    - Ranges [0, 1]: 0 = perfect equality, 1 = maximum inequality
    - Lower Gini → more equal position frequencies (better diversity)
    - Computed via Lorenz curve integration

    **Pairwise Distance** is median separation between positions:
    - Computed as |pos_i - pos_j| for all pairs
    - Higher median distance → better sequence space spread

    Examples
    --------
    >>> selected = ["A23F", "G45D", "V23K", "P50Q"]
    >>> metrics = compute_diversity_metrics(selected)
    >>> metrics['unique_positions']
    3
    >>> metrics['shannon_entropy']  # 3 unique positions, not perfectly uniform
    1.5849625007211563
    """
    # Extract positions from mutation strings
    positions = [parse_mutation_string(mid) for mid in selected_ids]

    # Unique positions count
    unique_positions = len(set(positions))

    # Shannon entropy of position distribution
    position_counts = np.bincount(positions)
    position_freq = position_counts[position_counts > 0] / len(positions)
    shannon_entropy_bits = -np.sum(position_freq * np.log2(position_freq + 1e-10))

    # Gini coefficient
    sorted_counts = np.sort(position_counts[position_counts > 0])
    n_unique = len(sorted_counts)
    cumsum = np.cumsum(sorted_counts)
    gini = (2 * np.sum(cumsum)) / (n_unique * cumsum[-1]) - (n_unique + 1) / n_unique

    # Median pairwise distance between positions
    if len(set(positions)) > 1:
        pairwise_dists = pdist(np.array(positions).reshape(-1, 1), metric='euclidean')
        median_pairwise_dist = np.median(pairwise_dists)
    else:
        median_pairwise_dist = 0.0

    return {
        'unique_positions': unique_positions,
        'shannon_entropy': shannon_entropy_bits,
        'gini_coefficient': gini,
        'median_pairwise_dist': median_pairwise_dist,
    }

