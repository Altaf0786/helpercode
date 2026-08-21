import logging
from abc import ABC, abstractmethod
from typing import List, Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.stats import ks_2samp
from sklearn.model_selection import train_test_split

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)


# ---------------------------------------------------------------------------
# Abstract Base Class
# ---------------------------------------------------------------------------

class ImputationFeasibilityStrategy(ABC):
    """
    Interface for checking whether a simple imputation method
    (mean or median) is feasible for a numeric column.

    Feasibility is assessed by:
    1. Computing the imputed series.
    2. Comparing its distribution to the original via a KS test.
    3. Checking the relative variance change.
    4. Plotting the comparison.
    """

    @property
    @abstractmethod
    def name(self) -> str:
        """Short human-readable name (e.g. 'Mean', 'Median')."""
        pass

    @abstractmethod
    def _impute_value(self, series: pd.Series) -> float:
        """Compute the scalar fill value from the non-missing series."""
        pass

    def impute(self, series: pd.Series) -> pd.Series:
        """Return an imputed copy of series (NaN → fill value)."""
        return series.fillna(self._impute_value(series.dropna()))

    def check_feasibility(
        self,
        series: pd.Series,
        significance_level: float = 0.05,
    ) -> dict:
        """
        Assess whether this imputation strategy is feasible for series.

        Parameters
        ----------
        series            : Numeric column (may contain NaN).
        significance_level: Alpha for the KS test (default 0.05).

        Returns
        -------
        dict with keys:
            column, strategy, impute_value, missing_count, missing_pct,
            variance_original, variance_imputed, variance_change_pct,
            ks_statistic, p_value, feasible, reason.
        """
        original    = series.dropna()
        fill_val    = self._impute_value(original)
        imputed     = series.fillna(fill_val)

        ks_stat, p_value = ks_2samp(original, imputed)
        feasible = p_value > significance_level

        var_orig   = original.var()
        var_imp    = imputed.var()
        var_change = (
            (var_imp - var_orig) / var_orig * 100
            if var_orig != 0 else 0.0
        )

        reason = (
            f"p={p_value:.4f} > α={significance_level} — distribution unchanged "
            f"after {self.name} imputation. FEASIBLE."
            if feasible else
            f"p={p_value:.4f} ≤ α={significance_level} — distribution shifted "
            f"after {self.name} imputation. NOT RECOMMENDED. "
            "Consider KNN or MICE imputation instead."
        )

        return {
            "column":              series.name,
            "strategy":            self.name,
            "impute_value":        round(fill_val, 4),
            "missing_count":       int(series.isnull().sum()),
            "missing_pct":         round(series.isnull().mean() * 100, 2),
            "variance_original":   round(var_orig, 4),
            "variance_imputed":    round(var_imp, 4),
            "variance_change_pct": round(var_change, 2),
            "ks_statistic":        round(ks_stat, 4),
            "p_value":             round(p_value, 4),
            "feasible":            feasible,
            "reason":              reason,
        }


# ---------------------------------------------------------------------------
# Strategy 1 — Mean Imputation
# ---------------------------------------------------------------------------

class MeanImputationFeasibility(ImputationFeasibilityStrategy):
    """
    Checks feasibility of mean imputation.

    Best for: normally distributed features with few missing values.
    Drawback: inflates density at the mean, reduces variance.
    """

    @property
    def name(self) -> str:
        return "Mean"

    def _impute_value(self, series: pd.Series) -> float:
        return float(series.mean())


# ---------------------------------------------------------------------------
# Strategy 2 — Median Imputation
# ---------------------------------------------------------------------------

class MedianImputationFeasibility(ImputationFeasibilityStrategy):
    """
    Checks feasibility of median imputation.

    Best for: skewed distributions or data with outliers.
    More robust than mean because it is not pulled by extreme values.
    """

    @property
    def name(self) -> str:
        return "Median"

    def _impute_value(self, series: pd.Series) -> float:
        return float(series.median())


# ---------------------------------------------------------------------------
# Context / Checker
# ---------------------------------------------------------------------------

class MeanMedianFeasibilityChecker:
    """
    Checks mean and median imputation feasibility for all numeric columns
    in a DataFrame that have missing values.

    Steps
    -----
    1. Train/test split — analysis runs on X_train only (no leakage).
    2. For each qualifying numeric column, both Mean and Median strategies run.
    3. Results are printed, plotted, and returned as a DataFrame.

    Parameters
    ----------
    test_size         : Fraction for test set (default 0.2).
    random_state      : Seed (default 42).
    significance_level: Alpha for KS test (default 0.05).
    """

    def __init__(
        self,
        test_size: float = 0.2,
        random_state: int = 42,
        significance_level: float = 0.05,
    ):
        self.test_size          = test_size
        self.random_state       = random_state
        self.significance_level = significance_level
        self._strategies: List[ImputationFeasibilityStrategy] = [
            MeanImputationFeasibility(),
            MedianImputationFeasibility(),
        ]

    def __repr__(self) -> str:
        return (
            f"MeanMedianFeasibilityChecker("
            f"test_size={self.test_size}, "
            f"significance_level={self.significance_level})"
        )

    def check(
        self,
        df: pd.DataFrame,
        target_col: str,
        numeric_cols: Optional[List[str]] = None,
    ) -> pd.DataFrame:
        """
        Run full feasibility analysis.

        Parameters
        ----------
        df           : Input DataFrame.
        target_col   : Target column name (excluded from features).
        numeric_cols : Columns to analyse. None = all numeric columns
                       with at least one NaN in X_train.

        Returns
        -------
        pd.DataFrame with one row per (column × strategy), columns:
            column, strategy, impute_value, missing_count, missing_pct,
            variance_original, variance_imputed, variance_change_pct,
            ks_statistic, p_value, feasible, reason.
        """
        if target_col not in df.columns:
            raise ValueError(f"Target column '{target_col}' not found in DataFrame.")

        X = df.drop(columns=[target_col])
        y = df[target_col]

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=self.test_size, random_state=self.random_state
        )
        logging.info(
            f"Train/test split — X_train: {X_train.shape}, X_test: {X_test.shape}"
        )

        # Identify candidate columns
        candidate_cols = self._resolve_columns(X_train, numeric_cols)

        if not candidate_cols:
            logging.warning("No numeric columns with missing values found.")
            print("\nNo numeric columns with missing values to analyse.")
            return pd.DataFrame()

        logging.info(
            f"Analysing {len(candidate_cols)} column(s): {candidate_cols}"
        )

        all_results: List[dict] = []
        for col in candidate_cols:
            self._analyse_column(X_train, col, all_results)

        results_df = pd.DataFrame(all_results)
        self._print_summary(results_df)
        return results_df

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _resolve_columns(
        self,
        X_train: pd.DataFrame,
        numeric_cols: Optional[List[str]],
    ) -> List[str]:
        """Return the list of numeric columns with at least one NaN."""
        if numeric_cols is not None:
            return [
                c for c in numeric_cols
                if c in X_train.columns
                and pd.api.types.is_numeric_dtype(X_train[c])
                and X_train[c].isnull().any()
            ]
        num_df = X_train.select_dtypes(include=[np.number])
        return num_df.columns[num_df.isnull().any()].tolist()

    def _analyse_column(
        self,
        X_train: pd.DataFrame,
        col: str,
        results: List[dict],
    ) -> None:
        """Run both strategies on one column, print results, and plot."""
        series = X_train[col]
        logging.info(
            f"Analysing '{col}' — missing: {series.isnull().sum()} "
            f"({series.isnull().mean() * 100:.2f}%)."
        )

        print("\n" + "=" * 60)
        print(
            f"  Column: '{col}'  |  Missing: {series.isnull().sum()} "
            f"({series.isnull().mean() * 100:.2f}%)"
        )
        print("=" * 60)

        col_results = []
        for strategy in self._strategies:
            result = strategy.check_feasibility(series, self.significance_level)
            col_results.append(result)
            results.append(result)

            verdict = "✔ FEASIBLE" if result["feasible"] else "✘ NOT RECOMMENDED"
            print(f"\n  [{strategy.name} Imputation]  {verdict}")
            print(f"    Fill value          : {result['impute_value']}")
            print(f"    KS statistic        : {result['ks_statistic']}")
            print(f"    P-value             : {result['p_value']}")
            print(f"    Variance (original) : {result['variance_original']}")
            print(f"    Variance (imputed)  : {result['variance_imputed']}")
            print(f"    Variance change     : {result['variance_change_pct']}%")
            print(f"    Reason              : {result['reason']}")

        self._plot_column(series, col_results, col)

    def _plot_column(
        self,
        series: pd.Series,
        col_results: List[dict],
        col: str,
    ) -> None:
        """
        3-panel figure per column:
        - Panel 1: KDE — original vs mean-imputed vs median-imputed
        - Panel 2: Boxplot — same three distributions
        - Panel 3: Bar chart — variance comparison
        """
        mean_strategy   = self._strategies[0]   # MeanImputationFeasibility
        median_strategy = self._strategies[1]   # MedianImputationFeasibility

        # Use full series (with NaN) for all — seaborn/matplotlib skip NaN in plots
        mean_imputed   = mean_strategy.impute(series)
        median_imputed = median_strategy.impute(series)
        original_clean = series.dropna()

        fig, axes = plt.subplots(1, 3, figsize=(18, 5))
        fig.suptitle(
            f"Mean vs Median Imputation Feasibility — '{col}'\n"
            f"Missing: {series.isnull().sum()} "
            f"({series.isnull().mean() * 100:.1f}%)",
            fontsize=13,
        )

        # ── Panel 1: KDE ────────────────────────────────────────────────
        ax = axes[0]
        sns.kdeplot(
            original_clean, ax=ax,
            color="steelblue", fill=True, alpha=0.4, label="Original",
        )
        sns.kdeplot(
            mean_imputed.dropna(), ax=ax,
            color="salmon", fill=True, alpha=0.3,
            linestyle="--", label=f"Mean ({col_results[0]['impute_value']})",
        )
        sns.kdeplot(
            median_imputed.dropna(), ax=ax,
            color="seagreen", fill=True, alpha=0.3,
            linestyle=":", label=f"Median ({col_results[1]['impute_value']})",
        )
        ax.axvline(
            series.mean(), color="salmon", linewidth=1.5, linestyle="--",
        )
        ax.axvline(
            series.median(), color="seagreen", linewidth=1.5, linestyle=":",
        )
        ax.set_title("KDE Comparison")
        ax.set_xlabel(col)
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)

        # ── Panel 2: Boxplot ─────────────────────────────────────────────
        ax = axes[1]
        # Build melt-ready DataFrame — all three series have the same length
        box_melt = pd.DataFrame({
            "Original":       series.values,       # full length, NaN included
            "Mean Imputed":   mean_imputed.values,
            "Median Imputed": median_imputed.values,
        }).melt(var_name="Type", value_name=col)

        sns.boxplot(
            data=box_melt, x="Type", y=col,
            palette={"Original": "steelblue",
                     "Mean Imputed": "salmon",
                     "Median Imputed": "seagreen"},
            ax=ax,
        )
        ax.set_title("Boxplot Comparison")
        ax.set_xlabel("")
        ax.grid(True, alpha=0.3)

        # ── Panel 3: Variance bar chart ──────────────────────────────────
        ax = axes[2]
        labels    = ["Original", "Mean\nImputed", "Median\nImputed"]
        variances = [
            series.var(),
            mean_imputed.var(),
            median_imputed.var(),
        ]
        colors = ["steelblue", "salmon", "seagreen"]
        bars   = ax.bar(labels, variances, color=colors, alpha=0.8, edgecolor="white")

        max_var = max(variances) if max(variances) > 0 else 1
        for bar, val in zip(bars, variances):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + max_var * 0.01,
                f"{val:.2f}", ha="center", fontsize=9,
            )
        ax.set_title("Variance Comparison")
        ax.set_ylabel("Variance")
        ax.grid(axis="y", alpha=0.3)

        plt.tight_layout()
        plt.show()

    def _print_summary(self, results_df: pd.DataFrame) -> None:
        """Print a concise verdict table across all columns and strategies."""
        print("\n" + "=" * 60)
        print("  FEASIBILITY VERDICT SUMMARY")
        print("=" * 60)

        display_cols = [
            "column", "strategy", "impute_value",
            "variance_change_pct", "ks_statistic", "p_value", "feasible",
        ]
        print(results_df[display_cols].to_string(index=False))

        n_feasible = int(results_df["feasible"].sum())
        n_total    = len(results_df)
        print(f"\n  Feasible: {n_feasible} / {n_total} (column × strategy)")

        not_feasible = results_df[~results_df["feasible"]][["column", "strategy"]]
        if not not_feasible.empty:
            print("\n  Not feasible:")
            for _, row in not_feasible.iterrows():
                print(f"    - '{row['column']}' with {row['strategy']} imputation")
            print("  → Consider KNN or MICE imputation for these columns.")
        else:
            print("\n  All strategies passed. Mean/Median imputation is appropriate.")


# ---------------------------------------------------------------------------
# Example usage
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    """
    import numpy as np
    import pandas as pd

    np.random.seed(42)
    n = 500
    df = pd.DataFrame({
        "age":    np.where(np.random.rand(n) < 0.15, np.nan,
                           np.random.normal(35, 10, n)),
        "salary": np.where(np.random.rand(n) < 0.10, np.nan,
                           np.random.exponential(50000, n)),  # skewed
        "score":  np.random.normal(70, 20, n),                # no missing
        "target": np.random.randint(0, 2, n),
    })

    checker = MeanMedianFeasibilityChecker(
        test_size=0.2, random_state=42, significance_level=0.05
    )
    results = checker.check(df, target_col="target")
    print(results)

    # Analyse specific columns only
    results2 = checker.check(df, target_col="target", numeric_cols=["age"])
    """
    pass
