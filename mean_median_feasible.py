import logging
from abc import ABC, abstractmethod

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.stats import ks_2samp
from sklearn.model_selection import train_test_split

# Setup logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")


# ---------------------------------------------------------------------------
# Abstract Base Class
# ---------------------------------------------------------------------------

class ImputationFeasibilityStrategy(ABC):
    """
    Interface for checking whether a simple imputation method
    (mean or median) is feasible for a numeric column.

    Feasibility is assessed by:
    1. Computing the imputed series.
    2. Comparing its distribution to the original with a KS test.
    3. Checking variance change.
    4. Plotting the comparison.
    """

    @abstractmethod
    def impute(self, series: pd.Series) -> pd.Series:
        """
        Return an imputed copy of `series` (missing values filled).

        Parameters:
        series (pd.Series): Numeric column with possible NaN values.

        Returns:
        pd.Series: Same length, NaN replaced by imputed value.
        """
        pass

    @property
    @abstractmethod
    def name(self) -> str:
        """Short human-readable name (e.g. 'Mean', 'Median')."""
        pass

    def check_feasibility(
        self,
        series: pd.Series,
        significance_level: float = 0.05,
    ) -> dict:
        """
        Assess whether this imputation strategy is feasible for `series`.

        Parameters:
        series (pd.Series): Numeric column (may contain NaN).
        significance_level (float): Alpha for the KS test (default 0.05).

        Returns:
        dict: column, strategy, impute_value, variance_original,
              variance_imputed, variance_change_pct,
              ks_statistic, p_value, feasible, reason.
        """
        original    = series.dropna()
        imputed_val = self._impute_value(original)
        imputed_series = series.fillna(imputed_val)

        ks_stat, p_value = ks_2samp(original, imputed_series)
        feasible = p_value > significance_level

        var_orig    = original.var()
        var_imp     = imputed_series.var()
        var_change  = ((var_imp - var_orig) / var_orig * 100) if var_orig != 0 else 0.0

        if feasible:
            reason = (
                f"p={p_value:.4f} > α={significance_level} → distribution "
                f"unchanged after {self.name} imputation. FEASIBLE."
            )
        else:
            reason = (
                f"p={p_value:.4f} ≤ α={significance_level} → distribution "
                f"shifted after {self.name} imputation. NOT RECOMMENDED. "
                "Consider KNN or MICE imputation instead."
            )

        return {
            "column":            series.name,
            "strategy":          self.name,
            "impute_value":      round(imputed_val, 4),
            "missing_count":     int(series.isnull().sum()),
            "missing_pct":       round(series.isnull().mean() * 100, 2),
            "variance_original": round(var_orig, 4),
            "variance_imputed":  round(var_imp, 4),
            "variance_change_%": round(var_change, 2),
            "ks_statistic":      round(ks_stat, 4),
            "p_value":           round(p_value, 4),
            "feasible":          feasible,
            "reason":            reason,
        }

    @abstractmethod
    def _impute_value(self, series: pd.Series) -> float:
        """Compute the scalar fill value from the non-missing series."""
        pass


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
        return series.mean()

    def impute(self, series: pd.Series) -> pd.Series:
        return series.fillna(series.mean())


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
        return series.median()

    def impute(self, series: pd.Series) -> pd.Series:
        return series.fillna(series.median())


# ---------------------------------------------------------------------------
# Context / Checker
# ---------------------------------------------------------------------------

class MeanMedianFeasibilityChecker:
    """
    Checks mean and median imputation feasibility for all numeric columns
    in a DataFrame that have missing values.

    Steps:
    1. Splits into train/test (analysis is done only on train to avoid leakage).
    2. For each missing numeric column, runs both Mean and Median strategies.
    3. Prints and plots a comparison for each column.
    4. Returns a results DataFrame with one row per (column × strategy).

    Parameters:
    test_size (float): Fraction for test set (default 0.2).
    random_state (int): Seed (default 42).
    significance_level (float): Alpha for KS test (default 0.05).
    """

    def __init__(
        self,
        test_size: float = 0.2,
        random_state: int = 42,
        significance_level: float = 0.05,
    ):
        self.test_size         = test_size
        self.random_state      = random_state
        self.significance_level = significance_level
        self._strategies = [
            MeanImputationFeasibility(),
            MedianImputationFeasibility(),
        ]

    def check(
        self,
        df: pd.DataFrame,
        target_col: str,
        numeric_cols: list = None,
    ) -> pd.DataFrame:
        """
        Run full feasibility analysis.

        Parameters:
        df (pd.DataFrame): Input DataFrame.
        target_col (str): Target column (excluded from features).
        numeric_cols (list | None): Columns to analyse. None = all numeric
                                    columns with at least one NaN.

        Returns:
        pd.DataFrame: Results with columns:
            column, strategy, impute_value, missing_count, missing_pct,
            variance_original, variance_imputed, variance_change_%,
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

        # Determine columns to analyse
        if numeric_cols is None:
            candidate_cols = (
                X_train.select_dtypes(include=[np.number])
                .columns[X_train.select_dtypes(include=[np.number]).isnull().any()]
                .tolist()
            )
        else:
            candidate_cols = [
                c for c in numeric_cols
                if c in X_train.columns and X_train[c].isnull().any()
            ]

        if not candidate_cols:
            logging.warning("No numeric columns with missing values found.")
            print("\nNo numeric columns with missing values to analyse.")
            return pd.DataFrame()

        logging.info(f"Analysing {len(candidate_cols)} column(s): {candidate_cols}")

        all_results = []
        for col in candidate_cols:
            self._analyse_column(X_train, col, all_results)

        results_df = pd.DataFrame(all_results)
        self._print_summary(results_df)
        return results_df

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _analyse_column(
        self,
        X_train: pd.DataFrame,
        col: str,
        results: list,
    ) -> None:
        """Run both strategies on one column, print results, and plot."""
        series = X_train[col]
        logging.info(f"Analysing column '{col}' — missing: {series.isnull().sum()}.")

        print("\n" + "=" * 60)
        print(f"  Column: '{col}'  |  Missing: {series.isnull().sum()} "
              f"({series.isnull().mean() * 100:.2f}%)")
        print("=" * 60)

        col_results = []
        for strategy in self._strategies:
            result = strategy.check_feasibility(series, self.significance_level)
            col_results.append(result)
            results.append(result)

            print(f"\n  [{strategy.name} Imputation]")
            print(f"    Fill value         : {result['impute_value']}")
            print(f"    KS statistic       : {result['ks_statistic']}")
            print(f"    P-value            : {result['p_value']}")
            print(f"    Variance (original): {result['variance_original']}")
            print(f"    Variance (imputed) : {result['variance_imputed']}")
            print(f"    Variance change    : {result['variance_change_%']}%")
            print(f"    Verdict            : {result['reason']}")

        self._plot_column(series, col_results, col)

    def _plot_column(
        self,
        series: pd.Series,
        col_results: list,
        col: str,
    ) -> None:
        """
        3-panel plot per column:
        - KDE: original vs mean-imputed vs median-imputed
        - Boxplot: same three distributions
        - Bar chart: variance comparison
        """
        mean_strategy   = self._strategies[0]
        median_strategy = self._strategies[1]

        original_clean  = series.dropna()
        mean_imputed    = mean_strategy.impute(series)
        median_imputed  = median_strategy.impute(series)

        fig, axes = plt.subplots(1, 3, figsize=(18, 5))
        fig.suptitle(
            f"Mean vs Median Imputation Feasibility — '{col}'\n"
            f"Missing: {series.isnull().sum()} ({series.isnull().mean() * 100:.1f}%)",
            fontsize=13,
        )

        # --- Panel 1: KDE ---
        ax = axes[0]
        sns.kdeplot(original_clean, ax=ax, color="steelblue",
                    fill=True, alpha=0.4, label="Original")
        sns.kdeplot(mean_imputed,   ax=ax, color="salmon",
                    fill=True, alpha=0.3, label="Mean Imputed", linestyle="--")
        sns.kdeplot(median_imputed, ax=ax, color="green",
                    fill=True, alpha=0.3, label="Median Imputed", linestyle=":")
        ax.axvline(series.mean(),   color="salmon", linewidth=1.5,
                   linestyle="--", label=f"Mean={series.mean():.2f}")
        ax.axvline(series.median(), color="green",  linewidth=1.5,
                   linestyle=":",  label=f"Median={series.median():.2f}")
        ax.set_title("KDE Comparison")
        ax.set_xlabel(col)
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)

        # --- Panel 2: Boxplot ---
        ax = axes[1]
        box_df = pd.DataFrame({
            "Original":       original_clean.values,
        }).assign(**{
            "Mean Imputed":   mean_imputed.values,
            "Median Imputed": median_imputed.values,
        })
        # Melt for seaborn
        box_melt = pd.melt(
            pd.DataFrame({
                "Original":       series.values,
                "Mean Imputed":   mean_imputed.values,
                "Median Imputed": median_imputed.values,
            }),
            var_name="Type", value_name=col,
        )
        sns.boxplot(data=box_melt, x="Type", y=col,
                    palette=["steelblue", "salmon", "green"], ax=ax)
        ax.set_title("Boxplot Comparison")
        ax.set_xlabel("")
        ax.grid(True, alpha=0.3)

        # --- Panel 3: Variance bar chart ---
        ax = axes[2]
        labels   = ["Original", "Mean\nImputed", "Median\nImputed"]
        variances = [
            series.var(),
            mean_imputed.var(),
            median_imputed.var(),
        ]
        colors = ["steelblue", "salmon", "green"]
        bars = ax.bar(labels, variances, color=colors, alpha=0.8, edgecolor="white")
        for bar, val in zip(bars, variances):
            ax.text(bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + max(variances) * 0.01,
                    f"{val:.2f}", ha="center", fontsize=9)
        ax.set_title("Variance Comparison")
        ax.set_ylabel("Variance")
        ax.grid(axis="y", alpha=0.3)

        plt.tight_layout()
        plt.show()
        plt.close()

    def _print_summary(self, results_df: pd.DataFrame) -> None:
        """Print a concise verdict table across all columns and strategies."""
        print("\n" + "=" * 60)
        print("  FEASIBILITY VERDICT SUMMARY")
        print("=" * 60)
        display_cols = [
            "column", "strategy", "impute_value",
            "variance_change_%", "ks_statistic", "p_value", "feasible",
        ]
        print(results_df[display_cols].to_string(index=False))

        n_feasible = int(results_df["feasible"].sum())
        n_total    = len(results_df)
        print(f"\n  Feasible: {n_feasible} / {n_total} (column × strategy combinations)")

        not_feasible = results_df[~results_df["feasible"]][["column", "strategy"]]
        if not not_feasible.empty:
            print("\n  Not feasible:")
            for _, row in not_feasible.iterrows():
                print(f"    - '{row['column']}' with {row['strategy']} imputation")
            print("  → Consider KNN or MICE imputation for these columns.")


# ---------------------------------------------------------------------------
# Example usage
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    """
    import pandas as pd
    import numpy as np

    np.random.seed(42)
    n = 500
    df = pd.DataFrame({
        'age':    np.where(np.random.rand(n) < 0.15, np.nan,
                           np.random.normal(35, 10, n)),
        'salary': np.where(np.random.rand(n) < 0.10, np.nan,
                           np.random.normal(50000, 15000, n)),
        'score':  np.random.normal(70, 20, n),   # no missing
        'target': np.random.randint(0, 2, n),
    })

    checker = MeanMedianFeasibilityChecker(
        test_size=0.2, random_state=42, significance_level=0.05
    )
    results = checker.check(df, target_col='target')
    print(results)
    """
    pass
