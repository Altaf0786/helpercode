import logging
from abc import ABC, abstractmethod
from typing import List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def filter_columns_by_missing_values(
    df: pd.DataFrame, threshold: float = 6.0
) -> pd.Index:
    """
    Return columns whose missing-value percentage is in the range (0, threshold).

    Parameters
    ----------
    df        : Input DataFrame.
    threshold : Upper bound (exclusive) for missing percentage. Default 6 %.

    Returns
    -------
    pd.Index of qualifying column names.
    """
    missing_pct = df.isnull().mean() * 100
    return missing_pct[(missing_pct > 0) & (missing_pct < threshold)].index


# ---------------------------------------------------------------------------
# Abstract Base Class
# ---------------------------------------------------------------------------

class DistributionComparisonStrategy(ABC):
    """
    Interface for distribution comparison strategies.

    Every concrete strategy must implement compare(), which analyses one column
    before and after Complete Case Analysis (CCA).
    """

    @abstractmethod
    def compare(
        self,
        df: pd.DataFrame,
        df_cca: pd.DataFrame,
        column_name: str,
        **kwargs,
    ) -> None:
        """Compare the distribution of column_name before and after CCA."""
        pass


# ---------------------------------------------------------------------------
# Numerical Strategy — KS test + histogram + KDE
# ---------------------------------------------------------------------------

class KSComparisonStrategy(DistributionComparisonStrategy):
    """
    Compare numerical distributions using the Kolmogorov-Smirnov test.

    Plots both a histogram and a KDE overlay so the shift (if any) is visible.

    Parameters
    ----------
    significance_level : Alpha for the KS test (default 0.05).
    """

    def __init__(self, significance_level: float = 0.05):
        self.significance_level = significance_level

    def compare(
        self,
        df: pd.DataFrame,
        df_cca: pd.DataFrame,
        column_name: str,
        **kwargs,
    ) -> None:
        original = df[column_name].dropna()
        after_cca = df_cca[column_name].dropna()

        # --- summary stats ---------------------------------------------------
        logging.info(f"KSComparisonStrategy: comparing '{column_name}'.")
        mean_before = original.mean()
        mean_after  = after_cca.mean()
        print(f"  Mean  — Before CCA: {mean_before:.4f}  |  After CCA: {mean_after:.4f}")

        # --- KS test ---------------------------------------------------------
        statistic, p_value = ks_2samp(original, after_cca)
        print(f"  KS Statistic: {statistic:.4f}  |  P-Value: {p_value:.4f}")

        if p_value > self.significance_level:
            print(
                f"  [OK] Distributions are similar (p > {self.significance_level}). "
                "CCA is appropriate for this column."
            )
        else:
            print(
                f"  [WARN] Distributions differ significantly "
                f"(p <= {self.significance_level}). "
                "Consider imputation instead of CCA for this column."
            )
            print("  Suggested alternatives: Mean/Median imputation, KNN imputation, MICE.")

        # --- plots -----------------------------------------------------------
        self._plot_histogram(original, after_cca, column_name)
        self._plot_kde(original, after_cca, column_name)

    # ------------------------------------------------------------------
    def _plot_histogram(
        self,
        original: pd.Series,
        after_cca: pd.Series,
        column_name: str,
    ) -> None:
        """Overlay histogram of original vs post-CCA data."""
        fig, ax = plt.subplots(figsize=(10, 5))
        original.hist(
            bins=50, ax=ax, density=True,
            color="tomato", alpha=0.6, label="Before CCA",
        )
        after_cca.hist(
            bins=50, ax=ax, density=True,
            color="seagreen", alpha=0.6, label="After CCA",
        )
        ax.set_title(f"Histogram Comparison: {column_name}")
        ax.set_xlabel(column_name)
        ax.set_ylabel("Density")
        ax.legend()
        ax.grid(True, linestyle="--", alpha=0.5)
        plt.tight_layout()
        plt.show()

    def _plot_kde(
        self,
        original: pd.Series,
        after_cca: pd.Series,
        column_name: str,
    ) -> None:
        """Overlay KDE of original vs post-CCA data."""
        fig, ax = plt.subplots(figsize=(10, 5))
        original.plot.density(ax=ax, color="tomato", label="Before CCA")
        after_cca.plot.density(ax=ax, color="seagreen", label="After CCA")
        ax.set_title(f"KDE Comparison: {column_name}")
        ax.set_xlabel(column_name)
        ax.set_ylabel("Density")
        ax.legend()
        ax.grid(True, linestyle="--", alpha=0.5)
        plt.tight_layout()
        plt.show()


# ---------------------------------------------------------------------------
# Categorical Strategy — percentage distribution table
# ---------------------------------------------------------------------------

class PercentageComparisonStrategy(DistributionComparisonStrategy):
    """
    Compare categorical distributions by showing percentage breakdown
    before and after CCA side-by-side.
    """

    def compare(
        self,
        df: pd.DataFrame,
        df_cca: pd.DataFrame,
        column_name: str,
        **kwargs,
    ) -> None:
        logging.info(f"PercentageComparisonStrategy: comparing '{column_name}'.")

        before = df[column_name].value_counts(normalize=True)
        after  = df_cca[column_name].value_counts(normalize=True)

        # Rename immediately so concat uses explicit keys, not series names,
        # which avoids the positional {0: ..., 1: ...} key assumption.
        table = (
            pd.concat(
                [before.rename("Before CCA (%)"), after.rename("After CCA (%)")],
                axis=1,
            )
            .fillna(0)
            .mul(100)
            .round(2)
        )
        table["Diff (pp)"] = (table["After CCA (%)"] - table["Before CCA (%)"]).round(2)

        print(f"\n  Percentage distribution for '{column_name}':")
        print(table.to_string())


# ---------------------------------------------------------------------------
# Core comparison orchestration
# ---------------------------------------------------------------------------

def compare_distributions(
    df: pd.DataFrame,
    df_cca: pd.DataFrame,
    numerical_cols: List[str],
    categorical_cols: List[str],
    significance_level: float = 0.05,
) -> None:
    """
    Run KS comparisons for numerical columns and percentage comparisons
    for categorical columns.

    Parameters
    ----------
    df                : Original DataFrame (with missing values).
    df_cca            : DataFrame after Complete Case Analysis.
    numerical_cols    : Numerical column names to compare.
    categorical_cols  : Categorical column names to compare.
    significance_level: Alpha for the KS test.
    """
    ks_strategy  = KSComparisonStrategy(significance_level=significance_level)
    pct_strategy = PercentageComparisonStrategy()

    if numerical_cols:
        print("\n" + "=" * 50)
        print("  NUMERICAL COLUMNS COMPARISON")
        print("=" * 50)
        for col in numerical_cols:
            print(f"\n--- {col} ---")
            ks_strategy.compare(df, df_cca, col)

    if categorical_cols:
        print("\n" + "=" * 50)
        print("  CATEGORICAL COLUMNS COMPARISON")
        print("=" * 50)
        for col in categorical_cols:
            print(f"\n--- {col} ---")
            pct_strategy.compare(df, df_cca, col)


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def main(
    df: pd.DataFrame,
    threshold: float = 6.0,
    significance_level: float = 0.05,
) -> Optional[pd.DataFrame]:
    """
    Run Complete Case Analysis feasibility check on df.

    1. Identifies columns with 0 < missing% < threshold.
    2. Applies CCA (drops rows that are missing in ANY of those columns).
    3. Compares distributions before/after using KS test (numerical) and
       percentage tables (categorical).
    4. Reports shape change.

    Parameters
    ----------
    df                : Input DataFrame.
    threshold         : Max missing% to consider a column (default 6 %).
    significance_level: Alpha for the KS test (default 0.05).

    Returns
    -------
    df_cca (pd.DataFrame) — the CCA-filtered full DataFrame, or None if
    no qualifying columns were found.
    """
    logging.info("CCA feasibility check started.")

    # Step 1 — find qualifying columns
    filtered_cols = filter_columns_by_missing_values(df, threshold=threshold)

    if filtered_cols.empty:
        print(f"No columns with missing values in range (0%, {threshold}%) found.")
        logging.warning("CCA: no qualifying columns found.")
        return None

    logging.info(f"Qualifying columns: {filtered_cols.tolist()}")

    # Step 2 — CCA on the FULL DataFrame (drop rows missing in filtered cols)
    # NOTE: df_cca retains ALL columns, not just the filtered subset.
    df_cca = df.dropna(subset=filtered_cols)

    # Step 3 — split into numerical / categorical among filtered cols
    numerical_cols   = df[filtered_cols].select_dtypes(include="number").columns.tolist()
    categorical_cols = df[filtered_cols].select_dtypes(include=["object", "category"]).columns.tolist()

    if not numerical_cols and not categorical_cols:
        print("No numerical or categorical columns to compare after filtering.")
        return df_cca

    # Step 4 — compare distributions
    compare_distributions(
        df, df_cca,
        numerical_cols, categorical_cols,
        significance_level=significance_level,
    )

    # Step 5 — shape report
    rows_removed = df.shape[0] - df_cca.shape[0]
    pct_removed  = rows_removed / df.shape[0] * 100
    print(f"\nShape — Before CCA: {df.shape}  |  After CCA: {df_cca.shape}")
    print(f"Rows removed: {rows_removed} ({pct_removed:.2f}%)")
    logging.info(f"CCA complete. Rows removed: {rows_removed} ({pct_removed:.2f}%).")

    return df_cca


# ---------------------------------------------------------------------------
# Example usage
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    """
    import pandas as pd
    df = pd.read_csv("your_dataset.csv")
    df_cca = main(df, threshold=6.0, significance_level=0.05)
    """
    pass
