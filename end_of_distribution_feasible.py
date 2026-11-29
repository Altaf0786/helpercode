"""
end_of_distribution_feasible.py
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
End-of-distribution (tail) imputation strategies.

The idea: replace missing values with a value at the extreme tail of the
distribution — either mean ± 3 std (Gaussian assumption) or Q1/Q3 ± 1.5 IQR
(robust / skewed assumption).  Two extra columns are added per feature:
  <col>_lower_imputed  — missing values replaced by the lower tail boundary
  <col>_upper_imputed  — missing values replaced by the upper tail boundary

Fit/transform are separated so training statistics are never re-computed on
test data (no data leakage).
"""

import logging
from abc import ABC, abstractmethod
from typing import Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.stats import skew
from sklearn.model_selection import train_test_split

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)


# ---------------------------------------------------------------------------
# Abstract Strategy
# ---------------------------------------------------------------------------

class ImputationStrategy(ABC):
    """
    Interface for end-of-distribution imputation strategies.

    Each strategy exposes:
    - fit(column)   : compute lower/upper tail boundaries from training data
    - transform(column, lower, upper) : apply boundaries to any split

    Parameters are stored after fit() so the same values can be reused on
    validation / test data without re-fitting.
    """

    @abstractmethod
    def fit(self, column: pd.Series) -> Tuple[float, float]:
        """
        Compute the lower and upper tail imputation boundaries.

        Parameters
        ----------
        column : Training data for one numeric feature (NaN values ignored).

        Returns
        -------
        (lower_boundary, upper_boundary)
        """
        pass

    @staticmethod
    def transform(
        column: pd.Series, lower: float, upper: float
    ) -> Tuple[pd.Series, pd.Series]:
        """
        Apply pre-computed boundaries to produce two imputed Series.

        Parameters
        ----------
        column : Feature column (may contain NaN).
        lower  : Lower tail boundary (from fit).
        upper  : Upper tail boundary (from fit).

        Returns
        -------
        (lower_imputed_series, upper_imputed_series)
        """
        return column.fillna(lower), column.fillna(upper)


# ---------------------------------------------------------------------------
# Concrete Strategy 1 — Gaussian (mean ± 3 std)
# ---------------------------------------------------------------------------

class GaussianTailImputation(ImputationStrategy):
    """
    Tail boundaries based on a Gaussian assumption.

    Boundaries: mean ± 3 * std

    Best for: roughly symmetric, low-skew distributions (|skew| < 0.5).
    """

    def fit(self, column: pd.Series) -> Tuple[float, float]:
        clean  = column.dropna()
        mean   = clean.mean()
        std    = clean.std()
        lower  = mean - 3 * std
        upper  = mean + 3 * std
        logging.info(
            f"GaussianTailImputation fit — mean={mean:.4f}, std={std:.4f}, "
            f"lower={lower:.4f}, upper={upper:.4f}"
        )
        return lower, upper


# ---------------------------------------------------------------------------
# Concrete Strategy 2 — IQR / Robust (Q1/Q3 ± 1.5 IQR)
# ---------------------------------------------------------------------------

class IQRTailImputation(ImputationStrategy):
    """
    Tail boundaries based on the interquartile range (IQR).

    Boundaries: Q1 − 1.5*IQR  and  Q3 + 1.5*IQR

    Best for: skewed distributions or data with heavy tails.
    """

    def fit(self, column: pd.Series) -> Tuple[float, float]:
        clean = column.dropna()
        q1    = clean.quantile(0.25)
        q3    = clean.quantile(0.75)
        iqr   = q3 - q1
        if iqr == 0:
            # Constant or near-constant column — fall back to Gaussian boundaries
            logging.warning(
                f"IQRTailImputation: IQR=0 for '{column.name}'. "
                "Falling back to Gaussian boundaries (mean ± 3·std)."
            )
            return GaussianTailImputation().fit(column)
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr
        logging.info(
            f"IQRTailImputation fit — Q1={q1:.4f}, Q3={q3:.4f}, IQR={iqr:.4f}, "
            f"lower={lower:.4f}, upper={upper:.4f}"
        )
        return lower, upper


# ---------------------------------------------------------------------------
# Concrete Strategy 3 — Auto (selects Gaussian or IQR based on skewness)
# ---------------------------------------------------------------------------

class AutoTailImputation(ImputationStrategy):
    """
    Automatically selects Gaussian or IQR strategy based on column skewness.

    If |skew| < skew_threshold  → GaussianTailImputation
    Otherwise                   → IQRTailImputation

    Parameters
    ----------
    skew_threshold : Absolute skewness below which Gaussian is used (default 0.5).
    """

    def __init__(self, skew_threshold: float = 0.5):
        self.skew_threshold = skew_threshold
        self._used_strategy: Optional[str] = None

    def fit(self, column: pd.Series) -> Tuple[float, float]:
        col_skew = skew(column.dropna())
        if abs(col_skew) < self.skew_threshold:
            self._used_strategy = "Gaussian"
            logging.info(
                f"AutoTailImputation: skew={col_skew:.4f} → using GaussianTailImputation."
            )
            return GaussianTailImputation().fit(column)
        else:
            self._used_strategy = "IQR"
            logging.info(
                f"AutoTailImputation: skew={col_skew:.4f} → using IQRTailImputation."
            )
            return IQRTailImputation().fit(column)

    @property
    def used_strategy(self) -> Optional[str]:
        """Which sub-strategy was selected after the last fit() call."""
        return self._used_strategy


# ---------------------------------------------------------------------------
# Context — fit/transform with leakage prevention
# ---------------------------------------------------------------------------

class EndOfDistributionImputer:
    """
    Fits end-of-distribution imputation boundaries on training data and
    applies them to any split (train / validation / test) without re-fitting.

    Usage
    -----
    imputer = EndOfDistributionImputer(strategy=AutoTailImputation())
    X_train_out = imputer.fit_transform(X_train)   # fits + transforms
    X_test_out  = imputer.transform(X_test)         # uses training boundaries

    The transformed DataFrame contains two extra columns per numeric feature:
      <col>_lower_imputed
      <col>_upper_imputed

    Parameters
    ----------
    strategy  : An ImputationStrategy instance.
    columns   : Explicit list of numeric columns to impute.
                If None, all numeric columns are used automatically.
    """

    def __init__(
        self,
        strategy: ImputationStrategy,
        columns: Optional[List[str]] = None,
    ):
        self.strategy  = strategy
        self.columns   = columns
        # {col: (lower, upper)} — populated by fit_transform()
        self._boundaries: Dict[str, Tuple[float, float]] = {}

    # ------------------------------------------------------------------
    def fit_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Fit boundaries on df and return the transformed DataFrame.

        Parameters
        ----------
        df : Training DataFrame.

        Returns
        -------
        DataFrame with original columns plus <col>_lower_imputed and
        <col>_upper_imputed for every processed column.
        """
        self._boundaries = {}
        numeric_cols = self._resolve_columns(df)
        result = df.copy()

        for col in numeric_cols:
            lower, upper = self.strategy.fit(df[col])
            self._boundaries[col] = (lower, upper)
            lower_s, upper_s = ImputationStrategy.transform(df[col], lower, upper)
            result[f"{col}_lower_imputed"] = lower_s
            result[f"{col}_upper_imputed"] = upper_s
            logging.info(
                f"fit_transform: '{col}' — lower={lower:.4f}, upper={upper:.4f}"
            )

        return result

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Apply pre-fitted boundaries to df — no re-fitting.

        Parameters
        ----------
        df : Validation or test DataFrame.

        Raises
        ------
        RuntimeError : If called before fit_transform().
        """
        if not self._boundaries:
            raise RuntimeError(
                "EndOfDistributionImputer.transform() called before fit_transform(). "
                "Call fit_transform() on training data first."
            )
        result = df.copy()
        for col, (lower, upper) in self._boundaries.items():
            if col not in df.columns:
                logging.warning(f"transform: column '{col}' not in DataFrame — skipping.")
                continue
            lower_s, upper_s = ImputationStrategy.transform(df[col], lower, upper)
            result[f"{col}_lower_imputed"] = lower_s
            result[f"{col}_upper_imputed"] = upper_s
            logging.info(
                f"transform: '{col}' — lower={lower:.4f}, upper={upper:.4f}"
            )
        return result

    def set_strategy(self, strategy: ImputationStrategy) -> None:
        """Hot-swap the active strategy. Boundaries will be re-fitted on next fit_transform()."""
        logging.info(f"Strategy switched to {type(strategy).__name__}.")
        self.strategy    = strategy
        self._boundaries = {}

    @property
    def boundaries(self) -> Dict[str, Tuple[float, float]]:
        """Return the fitted {col: (lower, upper)} mapping (read-only copy)."""
        return dict(self._boundaries)

    def _resolve_columns(self, df: pd.DataFrame) -> List[str]:
        if self.columns is not None:
            missing = [c for c in self.columns if c not in df.columns]
            if missing:
                raise ValueError(f"Columns not found in DataFrame: {missing}")
            return [c for c in self.columns if pd.api.types.is_numeric_dtype(df[c])]
        return df.select_dtypes(include="number").columns.tolist()


# ---------------------------------------------------------------------------
# Analysis helpers
# ---------------------------------------------------------------------------

def variance_analysis(
    df_original: pd.DataFrame,
    df_imputed: pd.DataFrame,
    columns: List[str],
) -> pd.DataFrame:
    """
    Compare variance of original vs imputed columns.

    Returns a summary DataFrame instead of only printing,
    so results can be used programmatically.

    Parameters
    ----------
    df_original : Original training DataFrame (before imputation).
    df_imputed  : Transformed DataFrame (output of fit_transform).
    columns     : Numeric columns that were imputed.

    Returns
    -------
    pd.DataFrame with columns:
        feature | original_var | lower_imputed_var | upper_imputed_var
    """
    records = []
    for col in columns:
        records.append({
            "feature":           col,
            "original_var":      df_original[col].var(),
            "lower_imputed_var": df_imputed[f"{col}_lower_imputed"].var(),
            "upper_imputed_var": df_imputed[f"{col}_upper_imputed"].var(),
        })
    summary = pd.DataFrame(records).set_index("feature").round(4)
    print("\nVariance Analysis:")
    print(summary.to_string())
    return summary


def plot_distributions(
    df_original: pd.DataFrame,
    df_imputed: pd.DataFrame,
    columns: List[str],
) -> None:
    """
    For each column, plot:
    1. KDE overlay — original vs lower-imputed vs upper-imputed
    2. Boxplot — same three distributions side-by-side

    Parameters
    ----------
    df_original : Original training DataFrame.
    df_imputed  : Transformed DataFrame (output of fit_transform).
    columns     : Numeric columns to visualise.
    """
    for col in columns:
        plot_df = pd.DataFrame({
            "Original":      df_original[col],
            "Lower Imputed": df_imputed[f"{col}_lower_imputed"],
            "Upper Imputed": df_imputed[f"{col}_upper_imputed"],
        }).melt(var_name="Type", value_name=col)

        # KDE
        fig, ax = plt.subplots(figsize=(10, 4))
        sns.kdeplot(
            data=plot_df, x=col, hue="Type",
            common_norm=False, palette="tab10", fill=True, alpha=0.3, ax=ax,
        )
        ax.set_title(f"KDE: {col} — Original vs Imputed")
        ax.set_xlabel(col)
        ax.set_ylabel("Density")
        plt.tight_layout()
        plt.show()

        # Boxplot
        fig, ax = plt.subplots(figsize=(8, 4))
        sns.boxplot(data=plot_df, x="Type", y=col, palette="tab10", ax=ax)
        ax.set_title(f"Boxplot: {col} — Original vs Imputed")
        ax.set_xlabel("Type")
        ax.set_ylabel(col)
        plt.tight_layout()
        plt.show()


# ---------------------------------------------------------------------------
# High-level pipeline helper
# ---------------------------------------------------------------------------

def fit_and_analyse(
    df: pd.DataFrame,
    target_col: str,
    strategy: Optional[ImputationStrategy] = None,
    columns: Optional[List[str]] = None,
    test_size: float = 0.2,
    random_state: int = 42,
    show_plots: bool = True,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, EndOfDistributionImputer]:
    """
    End-to-end helper:
    1. Train/test split
    2. Fit imputer on X_train, transform X_train
    3. Transform X_test using training boundaries (no leakage)
    4. Print variance analysis and optionally plot distributions

    Parameters
    ----------
    df           : Full input DataFrame.
    target_col   : Name of the target column (excluded from imputation).
    strategy     : ImputationStrategy instance. Defaults to AutoTailImputation().
    columns      : Numeric columns to impute. None = all numeric columns in X.
    test_size    : Fraction of data for test split (default 0.2).
    random_state : Random seed (default 42).
    show_plots   : Whether to plot distributions (default True).

    Returns
    -------
    X_train_imputed, X_test_imputed, y_train, y_test, fitted_imputer
    """
    if strategy is None:
        strategy = AutoTailImputation()

    X = df.drop(columns=[target_col])
    y = df[target_col]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state,
        stratify=y if pd.api.types.is_integer_dtype(y) or pd.api.types.is_categorical_dtype(y) else None,
    )

    imputer = EndOfDistributionImputer(strategy=strategy, columns=columns)

    # Fit on train only
    X_train_imputed = imputer.fit_transform(X_train)

    # Apply training boundaries to test — no re-fitting
    X_test_imputed = imputer.transform(X_test)

    # Analysis
    imputed_cols = list(imputer.boundaries.keys())
    variance_analysis(X_train, X_train_imputed, imputed_cols)

    if show_plots:
        plot_distributions(X_train, X_train_imputed, imputed_cols)

    logging.info(
        f"fit_and_analyse complete — "
        f"train: {X_train_imputed.shape}, test: {X_test_imputed.shape}"
    )

    return X_train_imputed, X_test_imputed, y_train, y_test, imputer


# ---------------------------------------------------------------------------
# Example usage
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    """
    import pandas as pd

    df = pd.read_csv("your_dataset.csv")

    # Auto strategy (selects Gaussian or IQR per column based on skewness)
    X_train_imp, X_test_imp, y_train, y_test, imputer = fit_and_analyse(
        df, target_col="target", strategy=AutoTailImputation(), show_plots=True
    )

    # Use a specific strategy
    X_train_imp, X_test_imp, y_train, y_test, imputer = fit_and_analyse(
        df, target_col="target",
        strategy=IQRTailImputation(),
        columns=["age", "fare"],
    )

    # Manual fit/transform (for pipeline use)
    imputer = EndOfDistributionImputer(strategy=GaussianTailImputation(), columns=["age"])
    X_train_out = imputer.fit_transform(X_train)
    X_test_out  = imputer.transform(X_test)

    # Inspect fitted boundaries
    print(imputer.boundaries)
    """
    pass
