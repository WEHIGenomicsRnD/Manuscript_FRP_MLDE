"""
Utilities for miRFPnano3 directed evolution model interpretation and analysis.

Provides functions for:
- Mutation parsing and validation
- Embedding and data loading (relative paths from data/ subfolder)
- Replication aggregation
- PCA fitting/transformation
- Model training (GP, Ridge/Lasso, RandomForest, XGBoost)
- Cross-validation (k-fold for singles, LOOCV for multis)
- Metrics evaluation and additivity testing

Environment variable:
    DATA_ROOT: Path to data/ subfolder. If not set, inferred from script location.
"""

import os
import re
import warnings
from pathlib import Path
from typing import Tuple, List, Dict, Optional, Union

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.model_selection import KFold, LeaveOneOut
from sklearn.linear_model import Ridge, Lasso, ElasticNet
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_squared_error
from scipy.stats import pearsonr, spearmanr, kendalltau
import torch
from botorch.models import SingleTaskGP
from botorch.fit import fit_gpytorch_mll
from gpytorch.mlls import ExactMarginalLogLikelihood

try:
    import xgboost as xgb
    HAS_XGBOOST = True
except ImportError:
    HAS_XGBOOST = False
    warnings.warn("XGBoost not installed; XGBoost baseline will be skipped.")


# ============================================================================
# Path Utilities
# ============================================================================

def get_data_root() -> Path:
    """
    Get the data/ subfolder root path.

    Priority:
    1. DATA_ROOT environment variable
    2. Inferred from script location (assumes scripts/utils/interpret_model_utils.py)

    Returns
    -------
    Path
        Absolute path to data/ subfolder.

    Raises
    ------
    FileNotFoundError
        If data/ subfolder cannot be located.
    """
    if "DATA_ROOT" in os.environ:
        data_root = Path(os.environ["DATA_ROOT"]).resolve()
    else:
        # Infer from script location: scripts/utils/ → project_root/data/
        script_dir = Path(__file__).parent.parent.parent
        data_root = script_dir / "data"

    if not data_root.exists():
        raise FileNotFoundError(
            f"Data root not found at {data_root}. "
            "Set DATA_ROOT environment variable or ensure data/ subfolder exists."
        )
    return data_root


# ============================================================================
# Mutation Utilities
# ============================================================================

def validate_sequence(seq: str, allow_x: bool = False) -> bool:
    """
    Check if sequence contains only standard amino acids.

    Parameters
    ----------
    seq : str
        Protein sequence.
    allow_x : bool, optional
        If True, allow 'X' (unknown) residue. Default: False.

    Returns
    -------
    bool
        True if valid, False otherwise.
    """
    standard_aa = set("ACDEFGHIKLMNPQRSTVWY")
    if allow_x:
        standard_aa.add("X")
    return set(seq.upper()).issubset(standard_aa)


def parse_mutation(mut_str: str) -> Optional[Tuple[str, int, str]]:
    """
    Parse mutation notation: WT_AA<position>MUT_AA (e.g., 'A23F').

    Parameters
    ----------
    mut_str : str
        Mutation string.

    Returns
    -------
    Optional[Tuple[str, int, str]]
        (wt_aa, position_1indexed, mut_aa) if valid, else None.
    """
    match = re.match(r"^([A-Z])(\d+)([A-Z\*])$", mut_str.strip().upper())
    if match:
        wt_aa, pos_str, mut_aa = match.groups()
        return (wt_aa, int(pos_str), mut_aa)
    return None


def classify_mutant_type(sample_id: str) -> str:
    """
    Classify sample as WT, Single mutant, or Multi mutant.

    Parameters
    ----------
    sample_id : str
        Sample identifier (e.g., 'WT', 'A23F', 'A23F_G45D').

    Returns
    -------
    str
        One of: 'WT', 'Single', 'Multi', 'Other'.

    Raises
    ------
    ValueError
        If sample_id contains lowercase letters.
    """
    sample_id_stripped = str(sample_id).strip()
    
    # Check for lowercase letters
    if any(c.islower() for c in sample_id_stripped):
        raise ValueError(
            f"Sample ID '{sample_id_stripped}' contains lowercase letters. "
            "All Sample IDs must be uppercase (e.g., 'A23F', not 'a23f')."
        )
    
    sample_id = sample_id_stripped.upper()
    if sample_id == "WT":
        return "WT"
    elif "_" in sample_id:
        return "Multi"
    elif parse_mutation(sample_id) is not None:
        return "Single"
    else:
        return "Other"


def parse_multimutant(multi_id: str) -> Optional[List[str]]:
    """
    Parse multi-mutant notation (e.g., 'A23F_G45D') into component mutations.

    Parameters
    ----------
    multi_id : str
        Multi-mutant identifier.

    Returns
    -------
    Optional[List[str]]
        List of single-mutation strings if valid, else None.
    """
    if "_" not in str(multi_id):
        return None
    muts = str(multi_id).strip().upper().split("_")
    if all(parse_mutation(m) is not None for m in muts):
        return muts
    return None


# ============================================================================
# Data Loading & Aggregation
# ============================================================================

def load_wet_lab_data(
    filename: str = "mlde/summary_weighted_activity.csv",
    data_root: Optional[Path] = None,
) -> pd.DataFrame:
    """
    Load wet-lab experimental data from relative path in data/ subfolder.

    Parameters
    ----------
    filename : str, optional
        Relative path from data_root. Default: "mlde/summary_weighted_activity.csv".
    data_root : Optional[Path], optional
        Path to data/ subfolder. If None, inferred via get_data_root(). Default: None.

    Returns
    -------
    pd.DataFrame
        Loaded data with columns: Sample_ID, FI_brightness, FI_expression, etc.
    """
    if data_root is None:
        data_root = get_data_root()
    filepath = data_root / filename
    if not filepath.exists():
        raise FileNotFoundError(f"Wet-lab data not found at {filepath}")
    return pd.read_csv(filepath)


def load_embeddings(
    filename: str = "mlde/summary_weighted_activity.csv",
    data_root: Optional[Path] = None,
) -> pd.DataFrame:
    """
    Load embedding data from relative path in data/ subfolder.

    Parameters
    ----------
    filename : str, optional
        Relative path from data_root. Default: "mlde/summary_weighted_activity.csv".
    data_root : Optional[Path], optional
        Path to data/ subfolder. If None, inferred via get_data_root(). Default: None.

    Returns
    -------
    pd.DataFrame
        DataFrame with columns: Sample_ID, embedding_0, embedding_1, ..., embedding_N.
    """
    if data_root is None:
        data_root = get_data_root()
    filepath = data_root / filename

    # Handle gzip-compressed files
    if str(filepath).endswith(".gz"):
        return pd.read_csv(filepath, compression="gzip")
    else:
        return pd.read_csv(filepath)


def merge_data_and_embeddings(
    wet_lab_df: pd.DataFrame,
    embeddings_df: pd.DataFrame,
    id_col: str = "Sample_ID",
) -> pd.DataFrame:
    """
    Merge wet-lab data with embeddings by sample ID.

    Parameters
    ----------
    wet_lab_df : pd.DataFrame
        Wet-lab data with columns: Sample_ID, FI_brightness, FI_expression, etc.
    embeddings_df : pd.DataFrame
        Embeddings with columns: Sample_ID, embedding_0, ..., embedding_N.
    id_col : str, optional
        Column name for sample ID. Default: "Sample_ID".

    Returns
    -------
    pd.DataFrame
        Merged data with all columns from both inputs.
    """
    merged = wet_lab_df.merge(embeddings_df, on=id_col, how="inner", suffixes=("", "_embed"))
    if len(merged) < len(wet_lab_df):
        warnings.warn(
            f"Merge lost {len(wet_lab_df) - len(merged)} rows; "
            "check Sample_ID alignment between wet-lab and embedding data."
        )
    return merged


def aggregate_replicates(
    df: pd.DataFrame,
    id_col: str = "Sample_ID",
    activity_cols: Optional[List[str]] = None,
) -> pd.DataFrame:
    """
    Aggregate replicate measurements by sample ID (mean).

    Parameters
    ----------
    df : pd.DataFrame
        Data with potential replicates.
    id_col : str, optional
        Column name for grouping. Default: "Sample_ID".
    activity_cols : Optional[List[str]], optional
        Columns to aggregate (e.g., ['FI_brightness', 'FI_expression']).
        If None, inferred as numeric columns. Default: None.

    Returns
    -------
    pd.DataFrame
        Aggregated data with one row per unique id_col value.
    """
    if activity_cols is None:
        activity_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        if id_col in activity_cols:
            activity_cols.remove(id_col)

    embedding_cols = [c for c in df.columns if c.startswith("embedding_")]
    if not embedding_cols:
        embedding_cols = [c for c in df.columns if isinstance(df[c].iloc[0], (int, float))
                          and c not in activity_cols and c != id_col]

    group_cols = [id_col] + activity_cols + embedding_cols
    group_cols = [c for c in group_cols if c in df.columns]
    
    # Only aggregate numeric columns to avoid TypeError on string columns like 'header', 'sequence'
    numeric_cols = [c for c in group_cols if c != id_col and df[c].dtype in ['int64', 'float64', 'int32', 'float32']]
    numeric_cols = [id_col] + numeric_cols

    return df.groupby(id_col)[numeric_cols].mean().reset_index()


# ============================================================================
# Dimensionality Reduction
# ============================================================================


def _resolve_pca_n_components(
    requested_n_components: int,
    max_allowed_components: int,
    context: str,
) -> int:
    """Validate and clip PCA component count to a safe maximum."""
    if requested_n_components <= 0:
        raise ValueError(
            f"{context}: n_components must be positive; "
            f"got {requested_n_components}."
        )
    if max_allowed_components < 1:
        raise ValueError(
            f"{context}: no valid PCA components available; "
            f"max_allowed_components={max_allowed_components}."
        )
    if requested_n_components > max_allowed_components:
        warnings.warn(
            f"{context}: requested n_components={requested_n_components} "
            f"exceeds fold-safe maximum={max_allowed_components}; "
            f"using n_components={max_allowed_components}.",
            RuntimeWarning,
        )
        return max_allowed_components
    return requested_n_components

def fit_pca(
    embeddings: np.ndarray,
    n_components: int = 3,
    scaler: Optional[StandardScaler] = None,
) -> Tuple[PCA, StandardScaler, np.ndarray]:
    """
    Fit PCA on embeddings with optional standardization.

    Parameters
    ----------
    embeddings : np.ndarray
        Shape (n_samples, n_features).
    n_components : int, optional
        Number of PCA components. Default: 3.
    scaler : Optional[StandardScaler], optional
        Pre-fitted scaler. If None, a new one is created. Default: None.

    Returns
    -------
    Tuple[PCA, StandardScaler, np.ndarray]
        (fitted_pca, fitted_scaler, pca_transformed).
    """
    if scaler is None:
        scaler = StandardScaler()

    n_samples, n_features = embeddings.shape
    max_allowed_components = min(n_samples, n_features)
    safe_n_components = _resolve_pca_n_components(
        requested_n_components=n_components,
        max_allowed_components=max_allowed_components,
        context="fit_pca",
    )

    embeddings_scaled = scaler.fit_transform(embeddings)
    pca = PCA(n_components=safe_n_components, random_state=42)
    pca_transformed = pca.fit_transform(embeddings_scaled)
    return pca, scaler, pca_transformed


def transform_pca(
    embeddings: np.ndarray,
    pca: PCA,
    scaler: StandardScaler,
) -> np.ndarray:
    """
    Apply fitted PCA and scaler to new embeddings.

    Parameters
    ----------
    embeddings : np.ndarray
        Shape (n_samples, n_features).
    pca : PCA
        Fitted PCA object.
    scaler : StandardScaler
        Fitted scaler object.

    Returns
    -------
    np.ndarray
        PCA-transformed embeddings, shape (n_samples, n_components).
    """
    embeddings_scaled = scaler.transform(embeddings)
    return pca.transform(embeddings_scaled)


# ============================================================================
# Model Training & Evaluation
# ============================================================================

def train_gp(
    X: np.ndarray,
    y: np.ndarray,
    model_name: str = "GP",
) -> torch.nn.Module:
    """
    Train a SingleTaskGP with ConstantMean and RBF kernel.

    **Improvements** (added 2026-02-06):
    - Input normalization: Normalize(d) transforms inputs to [0, 1] hypercube
    - Output standardization: Standardize(m) transforms outputs to mean=0, std=1
    - Benefits: Better kernel lengthscale conditioning, numerical stability

    Parameters
    ----------
    X : np.ndarray
        Training features, shape (n_samples, n_features).
    y : np.ndarray
        Training targets, shape (n_samples,).
    model_name : str, optional
        For logging. Default: "GP".

    Returns
    -------
    torch.nn.Module
        Fitted SingleTaskGP model with input/output transforms.
    """
    from botorch.models.transforms import Normalize, Standardize

    X_tensor = torch.from_numpy(X).float()
    y_tensor = torch.from_numpy(y).float().unsqueeze(-1)

    # Add transforms for better conditioning
    gp = SingleTaskGP(
        X_tensor,
        y_tensor,
        input_transform=Normalize(d=X_tensor.shape[-1]),  # Normalize inputs to [0,1]
        outcome_transform=Standardize(m=1),  # Standardize outputs to mean 0, std 1
    )
    mll = ExactMarginalLogLikelihood(gp.likelihood, gp)
    fit_gpytorch_mll(mll)

    return gp


def predict_gp(gp: torch.nn.Module, X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    Make predictions with fitted GP.

    Parameters
    ----------
    gp : torch.nn.Module
        Fitted GP model.
    X : np.ndarray
        Features, shape (n_samples, n_features).

    Returns
    -------
    Tuple[np.ndarray, np.ndarray]
        (mean predictions, std predictions), both shape (n_samples,).
    """
    X_tensor = torch.from_numpy(X).float()
    with torch.no_grad():
        posterior = gp.posterior(X_tensor)
        mean = posterior.mean.squeeze(-1).numpy().flatten()
        std = posterior.distribution.variance.sqrt().squeeze(-1).numpy().flatten()
    return mean, std


def train_ridge(X: np.ndarray, y: np.ndarray, alpha: float = 1.0) -> Ridge:
    """Train Ridge regression model."""
    model = Ridge(alpha=alpha)
    model.fit(X, y)
    return model


def train_lasso(X: np.ndarray, y: np.ndarray, alpha: float = 0.01) -> Lasso:
    """Train Lasso regression model."""
    model = Lasso(alpha=alpha, max_iter=5000)
    model.fit(X, y)
    return model


def train_elasticnet(
    X: np.ndarray,
    y: np.ndarray,
    alpha: float = 0.1,
    l1_ratio: float = 0.5,
) -> ElasticNet:
    """Train ElasticNet regression model (L1+L2 mix)."""
    model = ElasticNet(alpha=alpha, l1_ratio=l1_ratio, max_iter=10000)
    model.fit(X, y)
    return model


def train_random_forest(
    X: np.ndarray,
    y: np.ndarray,
    n_estimators: int = 100,
    random_state: int = 42,
) -> RandomForestRegressor:
    """Train Random Forest regression model."""
    model = RandomForestRegressor(n_estimators=n_estimators, random_state=random_state, n_jobs=-1)
    model.fit(X, y)
    return model


def train_xgboost(
    X: np.ndarray,
    y: np.ndarray,
    X_val: Optional[np.ndarray] = None,
    y_val: Optional[np.ndarray] = None,
    n_estimators: int = 100,
    learning_rate: float = 0.1,
    early_stopping_rounds: Optional[int] = 10,
    random_state: int = 42,
) -> "xgb.XGBRegressor":
    """
    Train XGBoost with Tweedie objective and optional early stopping.

    Parameters
    ----------
    X : np.ndarray
        Training features, shape (n_samples, n_features).
    y : np.ndarray
        Training targets, shape (n_samples,).
    X_val : Optional[np.ndarray], optional
        Validation features for early stopping. Default: None.
    y_val : Optional[np.ndarray], optional
        Validation targets for early stopping. Default: None.
    n_estimators : int, optional
        Maximum number of boosting rounds. Default: 100.
    learning_rate : float, optional
        Learning rate. Default: 0.1.
    early_stopping_rounds : Optional[int], optional
        Stop if validation metric doesn't improve for this many rounds.
        Only active when X_val is provided. Default: 10.
    random_state : int, optional
        Random seed. Default: 42.

    Returns
    -------
    xgb.XGBRegressor
        Fitted XGBoost model.
    """
    if not HAS_XGBOOST:
        raise ImportError("XGBoost not installed.")
    model = xgb.XGBRegressor(
        objective="reg:tweedie",
        n_estimators=n_estimators,
        learning_rate=learning_rate,
        early_stopping_rounds=early_stopping_rounds if X_val is not None else None,
        random_state=random_state,
    )
    fit_kwargs = {}
    if X_val is not None and y_val is not None:
        fit_kwargs["eval_set"] = [(X_val, y_val)]
        fit_kwargs["verbose"] = False
    model.fit(X, y, **fit_kwargs)
    return model


def predict_rf(model: RandomForestRegressor, X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    Make predictions with fitted Random Forest model.

    Random Forest doesn't provide uncertainty estimates like GP,
    so returns zeros for standard deviation.

    Parameters
    ----------
    model : RandomForestRegressor
        Fitted Random Forest model.
    X : np.ndarray
        Features, shape (n_samples, n_features).

    Returns
    -------
    Tuple[np.ndarray, np.ndarray]
        (mean predictions, std predictions), both shape (n_samples,).
        std is always zeros for compatibility with GP interface.
    """
    mean = model.predict(X)
    std = np.zeros_like(mean)
    return mean, std


# ============================================================================
# Cross-Validation
# ============================================================================

def kfold_cv(
    X: np.ndarray,
    y: np.ndarray,
    k: int = 5,
    model_type: str = "gp",
    random_state: int = 42,
) -> Dict[str, np.ndarray]:
    """
    Perform k-fold cross-validation.

    Parameters
    ----------
    X : np.ndarray
        Features, shape (n_samples, n_features).
    y : np.ndarray
        Targets, shape (n_samples,).
    k : int, optional
        Number of folds. Default: 5.
    model_type : str, optional
        One of: "gp", "ridge", "lasso", "rf", "xgboost", "dummy_mean", "dummy_median". Default: "gp".
    random_state : int, optional
        Random seed. Default: 42.

    Returns
    -------
    Dict[str, np.ndarray]
        Keys: "y_true", "y_pred", "y_std" (GP only), "fold_indices".
        Each value is a 1D array.
    """
    kf = KFold(n_splits=k, shuffle=True, random_state=random_state)
    y_true_all = []
    y_pred_all = []
    y_std_all = []
    fold_indices = []

    for fold_idx, (train_idx, test_idx) in enumerate(kf.split(X)):
        X_train, X_test = X[train_idx], X[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]

        # Scale features for fair comparison with PCA pipeline
        # Tree models (RF, XGBoost) are scale-invariant, but GP/Ridge/Lasso require scaling
        scaler = StandardScaler()
        X_train = scaler.fit_transform(X_train)
        X_test = scaler.transform(X_test)

        if model_type == "gp":
            model = train_gp(X_train, y_train)
            y_pred, y_std = predict_gp(model, X_test)
            y_std_all.extend(y_std.flatten())
        elif model_type == "ridge":
            model = train_ridge(X_train, y_train)
            y_pred = model.predict(X_test)
        elif model_type == "lasso":
            model = train_lasso(X_train, y_train)
            y_pred = model.predict(X_test)
        elif model_type == "elasticnet":
            model = train_elasticnet(X_train, y_train)
            y_pred = model.predict(X_test)
        elif model_type == "rf":
            model = train_random_forest(X_train, y_train)
            y_pred = model.predict(X_test)
        elif model_type == "xgboost":
            if not HAS_XGBOOST:
                raise ImportError("XGBoost not installed.")
            # Hold out 20% of training fold for early stopping
            from sklearn.model_selection import train_test_split
            X_tr, X_es, y_tr, y_es = train_test_split(
                X_train, y_train, test_size=0.2, random_state=random_state
            )
            model = train_xgboost(X_tr, y_tr, X_val=X_es, y_val=y_es)
            y_pred = model.predict(X_test)
        elif model_type == "dummy_mean":
            y_pred = np.full(len(y_test), fill_value=np.mean(y_train))
        elif model_type == "dummy_median":
            y_pred = np.full(len(y_test), fill_value=np.median(y_train))
        else:
            raise ValueError(f"Unknown model_type: {model_type}")

        y_true_all.extend(y_test)
        y_pred_all.extend(y_pred.flatten())
        fold_indices.extend([fold_idx] * len(y_test))

    result = {
        "y_true": np.array(y_true_all),
        "y_pred": np.array(y_pred_all),
        "fold_indices": np.array(fold_indices),
    }
    if y_std_all:
        result["y_std"] = np.array(y_std_all)
    return result


def loocv(
    X: np.ndarray,
    y: np.ndarray,
    model_type: str = "gp",
) -> Dict[str, np.ndarray]:
    """
    Perform Leave-One-Out cross-validation.

    Parameters
    ----------
    X : np.ndarray
        Features, shape (n_samples, n_features).
    y : np.ndarray
        Targets, shape (n_samples,).
    model_type : str, optional
        One of: "gp", "ridge", "lasso", "rf", "xgboost", "dummy_mean", "dummy_median". Default: "gp".

    Returns
    -------
    Dict[str, np.ndarray]
        Keys: "y_true", "y_pred", "y_std" (GP only).
    """
    loo = LeaveOneOut()
    y_true_all = []
    y_pred_all = []
    y_std_all = []

    for train_idx, test_idx in loo.split(X):
        X_train, X_test = X[train_idx], X[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]

        # Scale features for fair comparison with PCA pipeline
        scaler = StandardScaler()
        X_train = scaler.fit_transform(X_train)
        X_test = scaler.transform(X_test)

        if model_type == "gp":
            model = train_gp(X_train, y_train)
            y_pred, y_std = predict_gp(model, X_test)
            # Handle scalar or array predictions
            y_std_val = float(y_std[0]) if hasattr(y_std, '__len__') else float(y_std)
            y_std_all.append(y_std_val)
        elif model_type == "ridge":
            model = train_ridge(X_train, y_train)
            y_pred = model.predict(X_test)
        elif model_type == "lasso":
            model = train_lasso(X_train, y_train)
            y_pred = model.predict(X_test)
        elif model_type == "elasticnet":
            model = train_elasticnet(X_train, y_train)
            y_pred = model.predict(X_test)
        elif model_type == "rf":
            model = train_random_forest(X_train, y_train)
            y_pred = model.predict(X_test)
        elif model_type == "xgboost":
            if not HAS_XGBOOST:
                raise ImportError("XGBoost not installed.")
            # Hold out 20% of training fold for early stopping
            from sklearn.model_selection import train_test_split
            X_tr, X_es, y_tr, y_es = train_test_split(
                X_train, y_train, test_size=0.2, random_state=42
            )
            model = train_xgboost(X_tr, y_tr, X_val=X_es, y_val=y_es)
            y_pred = model.predict(X_test)
        elif model_type == "dummy_mean":
            y_pred = np.array([np.mean(y_train)])
        elif model_type == "dummy_median":
            y_pred = np.array([np.median(y_train)])
        else:
            raise ValueError(f"Unknown model_type: {model_type}")

        y_true_all.append(y_test[0])
        # Handle scalar or array predictions
        y_pred_val = float(y_pred[0]) if hasattr(y_pred, '__len__') else float(y_pred)
        y_pred_all.append(y_pred_val)

    result = {
        "y_true": np.array(y_true_all),
        "y_pred": np.array(y_pred_all),
    }
    if y_std_all:
        result["y_std"] = np.array(y_std_all)
    return result


def kfold_cv_with_pca(
    X_embeddings: np.ndarray,
    y: np.ndarray,
    k: int = 5,
    n_components: int = 3,
    model_type: str = 'gp',
    random_state: int = 42
) -> Dict[str, np.ndarray]:
    """
    K-fold cross-validation with PCA fitted inside each fold.

    Prevents data leakage by ensuring test set doesn't influence PCA transformation.

    Parameters
    ----------
    X_embeddings : np.ndarray
        Raw embedding features (n_samples, n_features).
    y : np.ndarray
        Target values (n_samples,).
    k : int, optional
        Number of folds. Default: 5.
    n_components : int, optional
        Number of PCA components to retain. Default: 3.
    model_type : str, optional
        Model type ('gp', 'ridge', 'lasso', 'rf', 'xgboost', 'dummy_mean', 'dummy_median').
        Default: 'gp'.
    random_state : int, optional
        Random seed. Default: 42.

    Returns
    -------
    Dict[str, np.ndarray]
        Dictionary with 'y_true', 'y_pred', 'fold_indices'.
    """
    n_samples, n_features = X_embeddings.shape
    min_train_size = n_samples - int(np.ceil(n_samples / k))
    max_allowed_components = min(min_train_size, n_features)
    safe_n_components = _resolve_pca_n_components(
        requested_n_components=n_components,
        max_allowed_components=max_allowed_components,
        context=f"kfold_cv_with_pca(k={k}, n_samples={n_samples})",
    )

    kf = KFold(n_splits=k, shuffle=True, random_state=random_state)
    y_pred_all = np.zeros_like(y, dtype=float)
    y_true_all = np.zeros_like(y, dtype=float)
    y_std_all = np.zeros_like(y, dtype=float)
    fold_indices = np.zeros_like(y, dtype=int)
    collect_std = (model_type == 'gp')

    for fold_idx, (train_idx, test_idx) in enumerate(kf.split(X_embeddings)):
        X_train_emb = X_embeddings[train_idx]
        X_test_emb = X_embeddings[test_idx]
        y_train = y[train_idx]
        y_test = y[test_idx]

        # Fit PCA on training data only
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train_emb)
        X_test_scaled = scaler.transform(X_test_emb)

        pca = PCA(n_components=safe_n_components, random_state=random_state)
        X_train_pca = pca.fit_transform(X_train_scaled)
        X_test_pca = pca.transform(X_test_scaled)

        # Train model on PCA-transformed training data
        if model_type == 'gp':
            model = train_gp(X_train_pca, y_train)
            y_pred_fold, y_std_fold = predict_gp(model, X_test_pca)
            y_std_all[test_idx] = y_std_fold
        elif model_type == 'ridge':
            model = train_ridge(X_train_pca, y_train)
            y_pred_fold = model.predict(X_test_pca)
        elif model_type == 'lasso':
            model = train_lasso(X_train_pca, y_train)
            y_pred_fold = model.predict(X_test_pca)
        elif model_type == 'elasticnet':
            model = train_elasticnet(X_train_pca, y_train)
            y_pred_fold = model.predict(X_test_pca)
        elif model_type == 'rf':
            model = train_random_forest(X_train_pca, y_train)
            y_pred_fold = model.predict(X_test_pca)
        elif model_type == 'xgboost':
            # Hold out 20% of training fold for early stopping
            from sklearn.model_selection import train_test_split
            X_tr, X_es, y_tr, y_es = train_test_split(
                X_train_pca, y_train, test_size=0.2, random_state=random_state
            )
            model = train_xgboost(X_tr, y_tr, X_val=X_es, y_val=y_es)
            y_pred_fold = model.predict(X_test_pca)
        elif model_type == 'dummy_mean':
            y_pred_fold = np.full_like(y_test, fill_value=np.mean(y_train))
        elif model_type == 'dummy_median':
            y_pred_fold = np.full_like(y_test, fill_value=np.median(y_train))
        else:
            raise ValueError(f"Unknown model type: {model_type}")

        # Store predictions
        y_pred_all[test_idx] = y_pred_fold
        y_true_all[test_idx] = y_test
        fold_indices[test_idx] = fold_idx

    result = {
        'y_true': y_true_all,
        'y_pred': y_pred_all,
        'fold_indices': fold_indices,
    }
    if collect_std:
        result['y_std'] = y_std_all
    return result


def loocv_with_pca(
    X_embeddings: np.ndarray,
    y: np.ndarray,
    n_components: int = 3,
    model_type: str = 'gp'
) -> Dict[str, np.ndarray]:
    """
    Leave-One-Out CV with PCA fitted inside each fold.

    Parameters
    ----------
    X_embeddings : np.ndarray
        Raw embedding features (n_samples, n_features).
    y : np.ndarray
        Target values (n_samples,).
    n_components : int, optional
        Number of PCA components. Default: 3.
    model_type : str, optional
        Model type. Default: 'gp'.

    Returns
    -------
    Dict[str, np.ndarray]
        Dictionary with 'y_true', 'y_pred'.
    """
    n_samples, n_features = X_embeddings.shape
    max_allowed_components = min(n_samples - 1, n_features)
    safe_n_components = _resolve_pca_n_components(
        requested_n_components=n_components,
        max_allowed_components=max_allowed_components,
        context=f"loocv_with_pca(n_samples={n_samples})",
    )

    loo = LeaveOneOut()
    y_pred_all = np.zeros_like(y, dtype=float)

    for train_idx, test_idx in loo.split(X_embeddings):
        X_train_emb = X_embeddings[train_idx]
        X_test_emb = X_embeddings[test_idx]
        y_train = y[train_idx]
        y_test = y[test_idx]

        # Fit PCA on training data only
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train_emb)
        X_test_scaled = scaler.transform(X_test_emb)

        pca = PCA(n_components=safe_n_components)
        X_train_pca = pca.fit_transform(X_train_scaled)
        X_test_pca = pca.transform(X_test_scaled)

        # Train and predict
        if model_type == 'gp':
            model = train_gp(X_train_pca, y_train)
            y_pred_fold, _ = predict_gp(model, X_test_pca)
        elif model_type == 'ridge':
            model = train_ridge(X_train_pca, y_train)
            y_pred_fold = model.predict(X_test_pca)
        elif model_type == 'lasso':
            model = train_lasso(X_train_pca, y_train)
            y_pred_fold = model.predict(X_test_pca)
        elif model_type == 'elasticnet':
            model = train_elasticnet(X_train_pca, y_train)
            y_pred_fold = model.predict(X_test_pca)
        elif model_type == 'rf':
            model = train_random_forest(X_train_pca, y_train)
            y_pred_fold = model.predict(X_test_pca)
        elif model_type == 'xgboost':
            # Hold out 20% of training fold for early stopping
            from sklearn.model_selection import train_test_split
            X_tr, X_es, y_tr, y_es = train_test_split(
                X_train_pca, y_train, test_size=0.2, random_state=42
            )
            model = train_xgboost(X_tr, y_tr, X_val=X_es, y_val=y_es)
            y_pred_fold = model.predict(X_test_pca)
        elif model_type == 'dummy_mean':
            y_pred_fold = np.full_like(y_test, fill_value=np.mean(y_train))
        elif model_type == 'dummy_median':
            y_pred_fold = np.full_like(y_test, fill_value=np.median(y_train))
        else:
            raise ValueError(f"Unknown model type: {model_type}")

        y_pred_all[test_idx] = y_pred_fold

    return {
        'y_true': y,
        'y_pred': y_pred_all
    }


# ============================================================================
# New Functions: Reviewer Additions
# ============================================================================

def kfold_cv_with_pca_fold_scores(
    X_embeddings: np.ndarray,
    y: np.ndarray,
    k: int = 10,
    n_components: int = 3,
    model_type: str = 'gp',
    random_state: int = 42,
) -> Dict[str, np.ndarray]:
    """
    K-fold CV with PCA, returning per-fold R² for paired statistical tests.

    Identical to kfold_cv_with_pca() but also returns an array of R² scores,
    one per fold, enabling paired Wilcoxon signed-rank tests across models.

    Parameters
    ----------
    X_embeddings : np.ndarray
        Raw embedding features (n_samples, n_features).
    y : np.ndarray
        Target values (n_samples,).
    k : int, optional
        Number of folds. Default: 10.
    n_components : int, optional
        Number of PCA components. Default: 3.
    model_type : str, optional
        Model type. Default: 'gp'.
    random_state : int, optional
        Random seed. Default: 42.

    Returns
    -------
    Dict[str, np.ndarray]
        Keys: 'y_true', 'y_pred', 'fold_indices', 'fold_r2' (shape k,),
        'y_std' (GP only).
    """
    result = kfold_cv_with_pca(
        X_embeddings, y,
        k=k, n_components=n_components,
        model_type=model_type, random_state=random_state,
    )
    fold_indices = result['fold_indices']
    y_true = result['y_true']
    y_pred = result['y_pred']

    fold_r2 = np.array([
        r2_score(y_true[fold_indices == f], y_pred[fold_indices == f])
        for f in range(k)
    ])
    result['fold_r2'] = fold_r2
    return result


def compare_models_paired(
    fold_scores_a: np.ndarray,
    fold_scores_b: np.ndarray,
    alpha: float = 0.05,
) -> Dict[str, float]:
    """
    Paired Wilcoxon signed-rank test + Cohen's d between two models.

    Parameters
    ----------
    fold_scores_a : np.ndarray
        Per-fold R² values for model A (reference / better model), shape (k,).
    fold_scores_b : np.ndarray
        Per-fold R² values for model B (comparison), shape (k,).
    alpha : float, optional
        Significance threshold (apply Bonferroni externally). Default: 0.05.

    Returns
    -------
    Dict[str, float]
        Keys: 'statistic', 'p_value', 'cohen_d', 'significant' (bool),
        'mean_diff' (mean(A) - mean(B)).

    Notes
    -----
    Low power with k=10 folds; non-significance ≠ no difference.
    """
    from scipy.stats import wilcoxon

    diff = fold_scores_a - fold_scores_b
    if np.all(diff == 0):
        statistic, p_value = 0.0, 1.0
    else:
        statistic, p_value = wilcoxon(fold_scores_a, fold_scores_b,
                                       alternative='two-sided',
                                       zero_method='wilcox')

    d = cohen_d(fold_scores_a, fold_scores_b)
    return {
        'statistic': float(statistic),
        'p_value': float(p_value),
        'cohen_d': float(d),
        'significant': bool(p_value < alpha),
        'mean_diff': float(np.mean(fold_scores_a) - np.mean(fold_scores_b)),
    }


def bootstrap_ci_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    n_resamples: int = 1000,
    ci: float = 0.95,
    random_state: int = 42,
) -> Dict[str, Dict[str, float]]:
    """
    Bootstrap confidence intervals for R², RMSE, and Spearman ρ.

    Parameters
    ----------
    y_true : np.ndarray
        True target values.
    y_pred : np.ndarray
        Predicted values.
    n_resamples : int, optional
        Number of bootstrap resamples. Default: 1000.
    ci : float, optional
        Confidence level (e.g., 0.95 for 95% CI). Default: 0.95.
    random_state : int, optional
        Random seed. Default: 42.

    Returns
    -------
    Dict[str, Dict[str, float]]
        Nested dict: metric → {'point', 'lower', 'upper', 'contains_zero'}.
        Metrics: 'r2', 'rmse', 'spearman'.
    """
    rng = np.random.default_rng(random_state)
    n = len(y_true)
    alpha = 1.0 - ci

    r2_boot, rmse_boot, spearman_boot = [], [], []
    for _ in range(n_resamples):
        idx = rng.integers(0, n, size=n)
        yt, yp = y_true[idx], y_pred[idx]
        r2_boot.append(r2_score(yt, yp))
        rmse_boot.append(np.sqrt(mean_squared_error(yt, yp)))
        spearman_boot.append(spearmanr(yt, yp).statistic)

    def _ci(arr: List[float], point: float) -> Dict[str, float]:
        lo = float(np.percentile(arr, 100 * alpha / 2))
        hi = float(np.percentile(arr, 100 * (1 - alpha / 2)))
        return {
            'point': float(point),
            'lower': lo,
            'upper': hi,
            'contains_zero': bool(lo <= 0 <= hi),
        }

    return {
        'r2': _ci(r2_boot, r2_score(y_true, y_pred)),
        'rmse': _ci(rmse_boot, float(np.sqrt(mean_squared_error(y_true, y_pred)))),
        'spearman': _ci(spearman_boot, spearmanr(y_true, y_pred).statistic),
    }


def plot_learning_curves(
    X_embeddings: np.ndarray,
    y: np.ndarray,
    n_components: int = 3,
    model_type: str = 'gp',
    train_sizes: Optional[np.ndarray] = None,
    cv: int = 5,
    random_state: int = 42
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Generate learning curves with nested PCA to diagnose overfitting.

    Parameters
    ----------
    X_embeddings : np.ndarray
        Raw embedding features.
    y : np.ndarray
        Target values.
    n_components : int, optional
        Number of PCA components. Default: 3.
    model_type : str, optional
        Model type. Default: 'gp'.
    train_sizes : Optional[np.ndarray], optional
        Fraction or absolute numbers of training samples. Default: None.
    cv : int, optional
        Number of CV folds. Default: 5.
    random_state : int, optional
        Random seed. Default: 42.

    Returns
    -------
    Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]
        (train_sizes_abs, train_scores_mean, train_scores_std, val_scores_mean, val_scores_std)
    """
    if train_sizes is None:
        train_sizes = np.linspace(0.3, 1.0, 8)

    n_samples = len(y)
    n_features = X_embeddings.shape[1]
    min_fold_train_size = n_samples - int(np.ceil(n_samples / cv))
    kf = KFold(n_splits=cv, shuffle=True, random_state=random_state)

    train_sizes_abs = []
    train_scores_mean = []
    train_scores_std = []
    val_scores_mean = []
    val_scores_std = []

    for train_size in train_sizes:
        n_train_requested = (
            int(n_samples * train_size) if train_size <= 1 else int(train_size)
        )
        n_train = min(n_train_requested, min_fold_train_size)
        safe_n_components = _resolve_pca_n_components(
            requested_n_components=n_components,
            max_allowed_components=min(n_train, n_features),
            context=(
                f"plot_learning_curves(cv={cv}, train_size={train_size}, "
                f"n_samples={n_samples})"
            ),
        )

        train_scores_fold = []
        val_scores_fold = []

        for train_idx, test_idx in kf.split(X_embeddings):
            # Subset training data to desired size
            train_idx_subset = train_idx[:n_train]

            X_train_emb = X_embeddings[train_idx_subset]
            X_test_emb = X_embeddings[test_idx]
            y_train = y[train_idx_subset]
            y_test = y[test_idx]

            # Fit PCA on training subset
            scaler = StandardScaler()
            X_train_scaled = scaler.fit_transform(X_train_emb)
            X_test_scaled = scaler.transform(X_test_emb)

            pca = PCA(n_components=safe_n_components, random_state=random_state)
            X_train_pca = pca.fit_transform(X_train_scaled)
            X_test_pca = pca.transform(X_test_scaled)

            # Train model
            if model_type == 'gp':
                model = train_gp(X_train_pca, y_train)
                y_train_pred, _ = predict_gp(model, X_train_pca)
                y_test_pred, _ = predict_gp(model, X_test_pca)
            elif model_type == 'ridge':
                model = train_ridge(X_train_pca, y_train)
                y_train_pred = model.predict(X_train_pca)
                y_test_pred = model.predict(X_test_pca)
            elif model_type == 'rf':
                model = train_random_forest(X_train_pca, y_train)
                y_train_pred = model.predict(X_train_pca)
                y_test_pred = model.predict(X_test_pca)
            else:
                raise ValueError(f"Model type {model_type} not supported for learning curves")

            # Compute R² scores
            train_r2 = r2_score(y_train, y_train_pred)
            val_r2 = r2_score(y_test, y_test_pred)

            train_scores_fold.append(train_r2)
            val_scores_fold.append(val_r2)

        train_sizes_abs.append(n_train)
        train_scores_mean.append(np.mean(train_scores_fold))
        train_scores_std.append(np.std(train_scores_fold))
        val_scores_mean.append(np.mean(val_scores_fold))
        val_scores_std.append(np.std(val_scores_fold))

    return (
        np.array(train_sizes_abs),
        np.array(train_scores_mean),
        np.array(train_scores_std),
        np.array(val_scores_mean),
        np.array(val_scores_std)
    )


# ============================================================================
# Metrics & Evaluation
# ============================================================================

def evaluate_predictions(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> Dict[str, float]:
    """
    Compute regression metrics.

    Parameters
    ----------
    y_true : np.ndarray
        Ground truth, shape (n_samples,).
    y_pred : np.ndarray
        Predictions, shape (n_samples,).

    Returns
    -------
    Dict[str, float]
        Keys: "r2", "rmse", "mae", "pearson_r", "pearson_p", "spearman_r", "spearman_p".
    """
    r2 = r2_score(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mae = np.mean(np.abs(y_true - y_pred))
    pearson_r, pearson_p = pearsonr(y_true, y_pred)
    spearman_r, spearman_p = spearmanr(y_true, y_pred)

    return {
        "r2": r2,
        "rmse": rmse,
        "mae": mae,
        "pearson_r": pearson_r,
        "pearson_p": pearson_p,
        "spearman_r": spearman_r,
        "spearman_p": spearman_p,
    }


# ============================================================================
# Ranking-Based Evaluation
# ============================================================================


def top_k_enrichment(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    k_fraction: float = 0.25,
) -> Dict[str, float]:
    """
    Compute top-k enrichment: fraction of true top-k variants in predicted top-k.

    Measures whether a model correctly identifies the best variants,
    even if absolute predictions are poorly calibrated. This is the
    key metric for Bayesian optimisation candidate selection.

    Parameters
    ----------
    y_true : np.ndarray
        Ground truth values, shape (n_samples,).
    y_pred : np.ndarray
        Predicted values, shape (n_samples,).
    k_fraction : float, optional
        Fraction of samples to consider as "top". Default: 0.25 (top quartile).

    Returns
    -------
    Dict[str, float]
        Keys: "recall", "enrichment_factor", "k", "random_baseline".

    Notes
    -----
    - ``enrichment_factor = recall / k_fraction``
    - enrichment_factor = 1.0 means no better than random selection
    - enrichment_factor > 1.0 means model enriches for top variants
    - enrichment_factor = 1/k_fraction is the maximum (perfect ranking of top-k)

    Examples
    --------
    >>> y_true = np.array([0.1, 0.5, 0.9, 1.2, 1.5])
    >>> y_pred = np.array([0.2, 0.4, 1.0, 0.8, 1.3])
    >>> result = top_k_enrichment(y_true, y_pred, k_fraction=0.4)
    >>> result['recall']  # 2 of 2 true top-40% found in predicted top-40%
    1.0
    """
    n = len(y_true)
    k = max(1, int(n * k_fraction))

    true_top_k = set(np.argsort(y_true)[-k:])
    pred_top_k = set(np.argsort(y_pred)[-k:])

    overlap = len(true_top_k & pred_top_k)
    recall = overlap / k
    enrichment_factor = recall / k_fraction

    return {
        "recall": recall,
        "enrichment_factor": enrichment_factor,
        "k": k,
        "random_baseline": k_fraction,
    }


def ndcg_score(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> float:
    """
    Compute Normalized Discounted Cumulative Gain (NDCG).

    Measures ranking quality with emphasis on top positions.
    Higher-ranked items receive more weight via logarithmic discounting.

    Parameters
    ----------
    y_true : np.ndarray
        Ground truth values (used as relevance scores).
    y_pred : np.ndarray
        Predicted values (used for ranking).

    Returns
    -------
    float
        NDCG score in [0, 1]. 1.0 = perfect ranking.

    Notes
    -----
    True values are shifted to be non-negative before computing NDCG.
    Uses the formula: DCG = sum(relevance_i / log2(i + 2)) for i in 0..n-1.
    """
    pred_order = np.argsort(y_pred)[::-1]

    # Shift to non-negative relevance
    relevance = y_true - y_true.min()

    positions = np.log2(np.arange(2, len(y_true) + 2))
    dcg = np.sum(relevance[pred_order] / positions)

    ideal_order = np.argsort(relevance)[::-1]
    idcg = np.sum(relevance[ideal_order] / positions)

    if idcg == 0:
        return 0.0

    return float(dcg / idcg)


def evaluate_ranking(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    k_fractions: Optional[List[float]] = None,
) -> Dict:
    """
    Comprehensive ranking evaluation for model selection tasks.

    Computes rank correlations, top-k enrichment at multiple thresholds,
    and NDCG. Designed for evaluating models used in Bayesian optimisation
    where ranking quality matters more than prediction accuracy.

    Parameters
    ----------
    y_true : np.ndarray
        Ground truth values, shape (n_samples,).
    y_pred : np.ndarray
        Predicted values, shape (n_samples,).
    k_fractions : Optional[List[float]], optional
        Fractions for top-k enrichment. Default: [0.10, 0.25, 0.33].

    Returns
    -------
    Dict
        Keys:
        - "spearman_r", "spearman_p": Spearman rank correlation
        - "kendall_tau", "kendall_p": Kendall's tau rank correlation
        - "ndcg": Normalized Discounted Cumulative Gain
        - "enrichment": dict mapping k_fraction to enrichment results

    Examples
    --------
    >>> y_true = np.arange(20, dtype=float)
    >>> y_pred = y_true + np.random.randn(20) * 0.5  # noisy but correlated
    >>> result = evaluate_ranking(y_true, y_pred)
    >>> result['spearman_r'] > 0.8  # strong rank correlation expected
    True
    """
    if k_fractions is None:
        k_fractions = [0.10, 0.25, 0.33]

    spearman_r, spearman_p = spearmanr(y_true, y_pred)
    kendall_result = kendalltau(y_true, y_pred)

    enrichment = {}
    for frac in k_fractions:
        enrichment[frac] = top_k_enrichment(y_true, y_pred, k_fraction=frac)

    ndcg = ndcg_score(y_true, y_pred)

    return {
        "spearman_r": spearman_r,
        "spearman_p": spearman_p,
        "kendall_tau": kendall_result.statistic,
        "kendall_p": kendall_result.pvalue,
        "ndcg": ndcg,
        "enrichment": enrichment,
    }


def cohen_d(
    group1: np.ndarray,
    group2: np.ndarray
) -> float:
    """
    Calculate Cohen's d effect size for two independent groups.

    Cohen's d measures the standardized difference between two means.

    Parameters
    ----------
    group1 : np.ndarray
        First group values.
    group2 : np.ndarray
        Second group values.

    Returns
    -------
    float
        Cohen's d effect size.

    Interpretation
    --------------
    - |d| < 0.2: Negligible effect
    - 0.2 ≤ |d| < 0.5: Small effect
    - 0.5 ≤ |d| < 0.8: Medium effect
    - |d| ≥ 0.8: Large effect

    Examples
    --------
    >>> g1 = np.array([1.0, 1.5, 2.0, 2.5])
    >>> g2 = np.array([2.0, 2.5, 3.0, 3.5])
    >>> cohen_d(g1, g2)
    -1.414  # Large negative effect (g2 > g1)
    """
    n1, n2 = len(group1), len(group2)
    mean1, mean2 = np.mean(group1), np.mean(group2)
    var1, var2 = np.var(group1, ddof=1), np.var(group2, ddof=1)

    # Pooled standard deviation
    pooled_std = np.sqrt(((n1 - 1) * var1 + (n2 - 1) * var2) / (n1 + n2 - 2))

    # Handle edge case: zero variance in both groups
    if pooled_std == 0:
        return 0.0 if mean1 == mean2 else np.inf

    return (mean1 - mean2) / pooled_std


# ============================================================================
# Additivity Testing
# ============================================================================

def test_additivity(
    multi_df: pd.DataFrame,
    single_df: pd.DataFrame,
    gp_single: torch.nn.Module,
    X_single_pca: np.ndarray,
    pca: PCA,
    scaler: StandardScaler,
    embedding_cols: Optional[List[str]] = None,
) -> pd.DataFrame:
    """
    Test additivity: compare actual multi-mutant effects with sum of singles.

    Parameters
    ----------
    multi_df : pd.DataFrame
        Multi-mutant data with columns: Sample_ID, FI_brightness, embedding_0, ...
    single_df : pd.DataFrame
        Single-mutant data, same structure.
    gp_single : torch.nn.Module
        Fitted GP trained on single mutants.
    X_single_pca : np.ndarray
        PCA-transformed single-mutant features (for reference).
    pca : PCA
        Fitted PCA object.
    scaler : StandardScaler
        Fitted scaler object.
    embedding_cols : Optional[List[str]], optional
        Embedding column names. If None, auto-detected. Default: None.

    Returns
    -------
    pd.DataFrame
        Additivity results with columns:
        - Sample_ID
        - Actual (multi-mutant brightness)
        - Predicted_Sum (sum of single predictions)
        - Epistasis (Actual - Predicted_Sum)
        - Components (space-separated component mutations)
    """
    if embedding_cols is None:
        embedding_cols = [c for c in multi_df.columns if c.startswith("embedding_")]

    results = []
    single_samples = set(single_df["Sample_ID"])

    for idx, row in multi_df.iterrows():
        sample_id = row["Sample_ID"]
        actual = row["FI_brightness"]

        # Parse components
        components = parse_multimutant(sample_id)
        if components is None:
            warnings.warn(f"Could not parse {sample_id}; skipping.")
            continue

        # Get single predictions
        single_preds = []
        missing_components = []
        for component in components:
            if component in single_samples:
                single_row = single_df[single_df["Sample_ID"] == component].iloc[0]
                emb = single_row[embedding_cols].values.astype(float)
                emb_pca = transform_pca(emb.reshape(1, -1), pca, scaler)
                pred, _ = predict_gp(gp_single, emb_pca)
                single_preds.append(pred[0])
            else:
                missing_components.append(component)

        if missing_components:
            warnings.warn(
                f"Sample {sample_id}: missing components {missing_components}; "
                f"additivity test requires all components."
            )
            continue

        predicted_sum = sum(single_preds)
        epistasis = actual - predicted_sum

        results.append({
            "Sample_ID": sample_id,
            "Actual": actual,
            "Predicted_Sum": predicted_sum,
            "Epistasis": epistasis,
            "Components": " ".join(components),
            "N_Components": len(components),
        })

    return pd.DataFrame(results)


def compute_additive_baseline(
    multi_df: pd.DataFrame,
    single_df: pd.DataFrame,
    id_col: str = "Sample_ID",
    activity_col: str = "FI_brightness",
) -> Tuple[np.ndarray, List[str]]:
    """
    Compute additive baseline predictions for multi-mutants.

    The additive baseline assumes no epistasis: multi-mutant effect
    is the sum of individual single-mutant effects relative to wild-type.

    Parameters
    ----------
    multi_df : pd.DataFrame
        Multi-mutant data with Sample_ID column.
    single_df : pd.DataFrame
        Single-mutant data with Sample_ID and activity columns.
    id_col : str, optional
        Column name for sample IDs. Default: "Sample_ID".
    activity_col : str, optional
        Column name for activity values. Default: "FI_brightness".

    Returns
    -------
    Tuple[np.ndarray, List[str]]
        - Array of additive predictions, shape (n_multi_samples,)
        - List of Sample_IDs in same order as predictions

    Notes
    -----
    Multi-mutants without all component singles are skipped.
    For WT-normalized data (WT=1.0):
        Additive prediction = 1.0 + sum of (single_activity - 1.0)
    This represents the sum of deviations from wild-type.

    Example: If A23F has FI=1.2 and G45D has FI=1.3:
        Additive = 1.0 + (1.2-1.0) + (1.3-1.0) = 1.0 + 0.2 + 0.3 = 1.5
        NOT 1.2 + 1.3 = 2.5 (incorrect)
    """
    additive_preds = []
    valid_sample_ids = []

    # Create lookup for single mutant activities
    single_dict = dict(zip(single_df[id_col], single_df[activity_col]))

    for idx, row in multi_df.iterrows():
        sample_id = row[id_col]
        components = parse_multimutant(sample_id)

        if components is None:
            warnings.warn(f"Could not parse {sample_id}; skipping additive baseline.")
            continue

        # Check if all components exist
        missing = [c for c in components if c not in single_dict]
        if missing:
            warnings.warn(
                f"Sample {sample_id}: missing component singles {missing}; "
                "skipping additive baseline."
            )
            continue

        # CORRECTED: For WT=1 normalized data, sum deviations from WT
        # Additive prediction = 1.0 + Σ(single - 1.0)
        additive_pred = 1.0 + sum(single_dict[c] - 1.0 for c in components)
        additive_preds.append(additive_pred)
        valid_sample_ids.append(sample_id)
    
    return np.array(additive_preds), valid_sample_ids


# ============================================================================
# Structural Distance Utilities
# ============================================================================

def get_ca_coordinates(
    structure, residue_num: int, chain_id: str = "A"
) -> Optional[np.ndarray]:
    """
    Get C-alpha coordinates for a specified residue.

    Parameters
    ----------
    structure : Bio.PDB.Structure.Structure
        BioPython structure object from PDBParser.
    residue_num : int
        Residue number (1-indexed, as in PDB).
    chain_id : str, optional
        Chain identifier (default "A").

    Returns
    -------
    Optional[np.ndarray]
        xyz coordinates [x, y, z] as numpy array, or None if CA atom not found.
    """
    try:
        model = structure[0]  # First model
        chain = model[chain_id]
        residue = chain[residue_num]
        ca_atom = residue["CA"]
        return ca_atom.get_coord()
    except (KeyError, Exception):
        return None


def get_ca_distance(
    structure, res1: int, res2: int, chain_id: str = "A"
) -> Optional[float]:
    """
    Compute Euclidean distance between C-alpha atoms of two residues.

    Parameters
    ----------
    structure : Bio.PDB.Structure.Structure
        BioPython structure object.
    res1 : int
        First residue number (1-indexed).
    res2 : int
        Second residue number (1-indexed).
    chain_id : str, optional
        Chain identifier (default "A").

    Returns
    -------
    Optional[float]
        Distance in Angstroms, or None if either CA atom not found.
    """
    coord1 = get_ca_coordinates(structure, res1, chain_id)
    coord2 = get_ca_coordinates(structure, res2, chain_id)

    if coord1 is None or coord2 is None:
        return None

    return float(np.linalg.norm(coord1 - coord2))


def compute_triple_distances(
    structure, positions: List[int], chain_id: str = "A"
) -> dict:
    """
    Compute all pairwise C-alpha distances for a triple mutant.

    For 3 mutated positions, computes all 3 pairwise distances plus
    summary statistics (mean, min, max) and triangle area.

    Parameters
    ----------
    structure : Bio.PDB.Structure.Structure
        BioPython structure object.
    positions : List[int]
        List of 3 residue positions (1-indexed).
    chain_id : str, optional
        Chain identifier (default "A").

    Returns
    -------
    dict
        Dictionary with keys:
        - 'pairs': dict mapping (pos1, pos2) tuples to distances
        - 'mean': mean of 3 pairwise distances
        - 'min': minimum pairwise distance
        - 'max': maximum pairwise distance
        - 'area': triangle area (Heron's formula), 0 if any distance missing

    Raises
    ------
    ValueError
        If positions list does not contain exactly 3 elements.
    """
    if len(positions) != 3:
        raise ValueError(f"Expected 3 positions, got {len(positions)}")

    # Sort positions for consistent ordering
    pos = sorted(positions)

    # Compute all 3 pairwise distances
    d12 = get_ca_distance(structure, pos[0], pos[1], chain_id)
    d13 = get_ca_distance(structure, pos[0], pos[2], chain_id)
    d23 = get_ca_distance(structure, pos[1], pos[2], chain_id)

    pairs = {
        (pos[0], pos[1]): d12,
        (pos[0], pos[2]): d13,
        (pos[1], pos[2]): d23,
    }

    # Summary statistics
    distances = [d for d in [d12, d13, d23] if d is not None]

    if len(distances) == 3:
        mean_dist = float(np.mean(distances))
        min_dist = float(np.min(distances))
        max_dist = float(np.max(distances))

        # Triangle area using Heron's formula: A = sqrt(s(s-a)(s-b)(s-c))
        # where s = (a+b+c)/2 is the semi-perimeter
        s = sum(distances) / 2
        area = np.sqrt(s * (s - d12) * (s - d13) * (s - d23))
    else:
        mean_dist = None
        min_dist = None
        max_dist = None
        area = 0.0

    return {
        "pairs": pairs,
        "mean": mean_dist,
        "min": min_dist,
        "max": max_dist,
        "area": float(area),
    }


def parse_positions_from_sample_id(sample_id: str) -> List[int]:
    """
    Extract residue positions from a multi-mutant sample ID.

    Uses existing parse_multimutant() and parse_mutation() utilities.

    Parameters
    ----------
    sample_id : str
        Multi-mutant sample ID, e.g., "A2L_K6G_H39Q".

    Returns
    -------
    List[int]
        List of residue positions (1-indexed), e.g., [2, 6, 39].

    Examples
    --------
    >>> parse_positions_from_sample_id("A2L_K6G_H39Q")
    [2, 6, 39]
    """
    mutations = parse_multimutant(sample_id)
    positions = []
    for mut in mutations:
        _, pos, _ = parse_mutation(mut)
        positions.append(pos)
    return positions


# ============================================================================
# Visualization Utilities
# ============================================================================

def plot_actual_vs_predicted(
    ax,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    model_name: str,
    color: str = "steelblue",
    show_metrics: bool = True,
    marker_size: int = 80,
    marker_alpha: float = 0.6,
    invert_axes: bool = False,
    highlight_sample: Optional[Dict] = None,
    **kwargs
) -> None:
    """
    Plot actual vs predicted with standardized formatting.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        Axes to plot on.
    y_true : np.ndarray
        Actual values.
    y_pred : np.ndarray
        Predicted values.
    model_name : str
        Model name for title.
    color : str, optional
        Marker color. Default: "steelblue".
    show_metrics : bool, optional
        If True, show R² and RMSE in title. Default: True.
    marker_size : int, optional
        Scatter marker size. Default: 80.
    marker_alpha : float, optional
        Marker transparency. Default: 0.6.
    invert_axes : bool, optional
        If True, plot predicted on x-axis and actual on y-axis. Default: False.
    highlight_sample : Optional[Dict], optional
        Dict with keys 'name', 'actual', 'predicted' to highlight a specific sample
        with red color and text label. Default: None.
    **kwargs
        Additional arguments passed to ax.scatter().

    Notes
    -----
    Assumes global plot style (set_global_plot_style) is already applied.
    Does not set font sizes explicitly - relies on global theme.
    """
    from sklearn.metrics import r2_score, mean_squared_error
    
    # Determine plotting axes. If invert_axes is True, plot predicted on x and actual on y.
    if invert_axes:
        x_vals = y_pred
        y_vals = y_true
        xlabel = 'Predicted FI brightness'
        ylabel = 'Actual FI brightness'
    else:
        x_vals = y_true
        y_vals = y_pred
        xlabel = 'Actual FI brightness'
        ylabel = 'Predicted FI brightness'

    # Scatter plot (don't pass highlight_sample to scatter)
    ax.scatter(
        x_vals,
        y_vals,
        alpha=marker_alpha,
        s=marker_size,
        c=color,
        edgecolors='k',
        linewidth=0.5,
        **kwargs,
    )

    # Perfect prediction line (diagonal in plotted coordinates)
    all_values = np.concatenate([x_vals, y_vals])
    val_min, val_max = all_values.min(), all_values.max()
    padding = (val_max - val_min) * 0.1 if val_max > val_min else 0.1
    plot_lim = [val_min - padding, val_max + padding]

    ax.plot(
        plot_lim,
        plot_lim,
        'k--',
        lw=2,
        alpha=0.5,
        label='Perfect prediction',
    )

    # Labels and title
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    
    if show_metrics:
        # Metrics always computed using true vs predicted ordering
        r2 = r2_score(y_true, y_pred)
        rmse = np.sqrt(mean_squared_error(y_true, y_pred))
        ax.set_title(f'{model_name}\nR²={r2:.4f}, RMSE={rmse:.4f}')
    else:
        ax.set_title(model_name)
    
    # Set limits and grid
    ax.set_xlim(plot_lim)
    ax.set_ylim(plot_lim)
    ax.grid(True, alpha=0.3)
    ax.legend()
    
    # Highlight a specific sample if provided
    if highlight_sample is not None:
        highlight_name = highlight_sample.get('name', '')
        highlight_actual = highlight_sample.get('actual')
        highlight_pred = highlight_sample.get('predicted')
        
        if highlight_actual is not None and highlight_pred is not None:
            # Determine coordinates based on axis inversion
            if invert_axes:
                highlight_x = highlight_pred
                highlight_y = highlight_actual
            else:
                highlight_x = highlight_actual
                highlight_y = highlight_pred
            
            # Plot highlighted point in red with larger marker
            ax.scatter(
                [highlight_x],
                [highlight_y],
                s=marker_size * 1.5,
                c='red',
                edgecolors='darkred',
                linewidth=1.5,
                zorder=5,
                marker='o'
            )
            
            # Add text label next to the point
            if highlight_name:
                offset_x = (plot_lim[1] - plot_lim[0]) * 0.02
                offset_y = (plot_lim[1] - plot_lim[0]) * 0.02
                ax.text(
                    highlight_x + offset_x,
                    highlight_y + offset_y,
                    highlight_name,
                    fontsize=10,
                    fontweight='bold',
                    color='darkred',
                    bbox=dict(boxstyle='round,pad=0.3', facecolor='yellow', alpha=0.3, edgecolor='darkred', linewidth=0.5)
                )


def plot_error_distribution(
    ax,
    residuals: np.ndarray,
    model_name: str,
    color: str = "steelblue",
    bins: int = 15,
    **kwargs
) -> None:
    """
    Plot residual/error distribution with standardized formatting.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        Axes to plot on.
    residuals : np.ndarray
        Residual values (y_true - y_pred).
    model_name : str
        Model name for title.
    color : str, optional
        Histogram color. Default: "steelblue".
    bins : int, optional
        Number of histogram bins. Default: 15.
    **kwargs
        Additional arguments passed to ax.hist().

    Notes
    -----
    Assumes global plot style is already applied.
    Adds mean line and zero reference line.
    """
    # Histogram
    ax.hist(
        residuals, 
        bins=bins, 
        alpha=0.7, 
        color=color,
        edgecolor='black',
        **kwargs
    )
    
    # Mean line
    mean_resid = residuals.mean()
    ax.axvline(
        mean_resid, 
        color='red', 
        linestyle='--', 
        linewidth=2,
        label=f'Mean: {mean_resid:.4f}'
    )
    
    # Zero reference
    ax.axvline(0, color='black', linestyle='-', linewidth=1, alpha=0.3)
    
    # Labels
    ax.set_xlabel('Residuals (Actual - Predicted)')
    ax.set_ylabel('Count')
    ax.set_title(f'{model_name} Residuals')
    ax.legend()
    ax.grid(True, alpha=0.3, axis='y')
