import logging
from abc import ABC, abstractmethod
from typing import List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.stats import ks_2samp, skew
from sklearn.model_selection import train_test_split

# ---------------------------------------------------------------------------
# Logging Configuration
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Abstract Base Strategy
# ---------------------------------------------------------------------------

class ImputationFeasibilityStrategy(ABC):
    """
    Evaluates whether simple imputation (mean/median) is statistically safe.
    
    Multi-criteria check:
    1. Skewness compatibility
    2. Variance loss threshold (<= max_var_loss_pct)
    3. Missing data proportion (<= max_missing_pct)
    4. Distribution shift via KS-statistic (D-stat <= max_ks_stat)
    """

    def __init__(
        self,
        max_var_loss_pct: float = 15.0,
        max_missing_pct: float = 20.0,
        max_ks_stat: float = 0.10,
    ):
        self.max_var_loss_pct = max_var_loss_pct
        self.max_missing_pct  = max_missing_pct
        self.max_ks_stat      = max_ks_stat

    @property
    @abstractmethod
    def name(self) -> str:
        pass

    @abstractmethod
    def _impute_value(self, clean_series: pd.Series) -> float:
        pass

    @abstractmethod
    def _is_skew_compatible(self, skewness: float) -> Tuple[bool, str]:
        pass

    def check_feasibility(self, series: pd.Series) -> dict:
        clean = series.dropna()
        n_missing = int(series.isnull().sum())
        missing_pct = (n_missing / len(series)) * 100

        fill_val = self._impute_value(clean)
        imputed  = series.fillna(fill_val)

        # 1. Skewness
        s_val = float(skew(clean))
        skew_ok, skew_msg = self._is_skew_compatible(s_val)

        # 2. Variance Change
        var_orig = float(clean.var())
        var_imp  = float(imputed.var())
        var_change_pct = (
            ((var_imp - var_orig) / var_orig * 100) if var_orig > 0 else 0.0
        )
        var_ok = abs(var_change_pct) <= self.max_var_loss_pct

        # 3. Missing Percentage Check
        missing_ok = missing_pct <= self.max_missing_pct

        # 4. KS Statistic (D-distance)
        ks_stat, p_val = ks_2samp(clean, imputed)
        ks_ok = ks_stat <= self.max_ks_stat

        # Comprehensive Verdict
        reasons = []
        if not skew_ok:
            reasons.append(skew_msg)
        if not var_ok:
            reasons.append(f"High variance reduction ({var_change_pct:.1f}% vs threshold -{self.max_var_loss_pct}%)")
        if not missing_ok:
            reasons.append(f"High missing rate ({missing_pct:.1f}% > {self.max_missing_pct}%)")
        if not ks_ok:
            reasons.append(f"Distribution shift detected (KS D-stat {ks_stat:.4f} > {self.max_ks_stat})")

        feasible = skew_ok and var_ok and missing_ok and ks_ok
        reason_str = " | ".join(reasons) if reasons else "Passed all statistical & distribution criteria."

        return {
            "column":              series.name,
            "strategy":            self.name,
            "impute_value":        round(fill_val, 4),
            "missing_pct":         round(missing_pct, 2),
            "skewness":            round(s_val, 4),
            "variance_change_pct": round(var_change_pct, 2),
            "ks_statistic":        round(ks_stat, 4),
            "p_value":             round(p_val, 4),
            "feasible":            feasible,
            "reason":              reason_str,
        }


# ---------------------------------------------------------------------------
# Concrete Strategies
# ---------------------------------------------------------------------------

class MeanImputationFeasibility(ImputationFeasibilityStrategy):
    @property
    def name(self) -> str:
        return "Mean"

    def _impute_value(self, clean_series: pd.Series) -> float:
        return float(clean_series.mean())

    def _is_skew_compatible(self, skewness: float) -> Tuple[bool, str]:
        # Mean imputation is invalid on moderately to highly skewed distributions
        if abs(skewness) >= 0.75:
            return False, f"Distribution skewed (|skew|={abs(skewness):.2f} >= 0.75); mean pulled by outliers"
        return True, "Symmetric distribution"


class MedianImputationFeasibility(ImputationFeasibilityStrategy):
    @property
    def name(self) -> str:
        return "Median"

    def _impute_value(self, clean_series: pd.Series) -> float:
        return float(clean_series.median())

    def _is_skew_compatible(self, skewness: float) -> Tuple[bool, str]:
        # Median is robust to skewness
        return True, "Robust to skewness"


# ---------------------------------------------------------------------------
# Context Engine / Checker
# ---------------------------------------------------------------------------

class MeanMedianFeasibilityChecker:
    """
    Scans numerical columns for missing values and performs multi-metric
    imputation feasibility testing without data leakage.
    """

    def __init__(
        self,
        test_size: float = 0.2,
        random_state: int = 42,
        max_var_loss_pct: float = 15.0,
        max_missing_pct: float = 20.0,
        max_ks_stat: float = 0.10,
    ):
        self.test_size = test_size
        self.random_state = random_state
        self._strategies: List[ImputationFeasibilityStrategy] = [
            MeanImputationFeasibility(max_var_loss_pct, max_missing_pct, max_ks_stat),
            MedianImputationFeasibility(max_var_loss_pct, max_missing_pct, max_ks_stat),
        ]

    def check(
        self,
        df: pd.DataFrame,
        target_col: str,
        numeric_cols: Optional[List[str]] = None,
    ) -> pd.DataFrame:
        if target_col not in df.columns:
            raise ValueError(f"Target column '{target_col}' not found in DataFrame.")

        X = df.drop(columns=[target_col])
        y = df[target_col]

        X_train, _, _, _ = train_test_split(
            X, y, test_size=self.test_size, random_state=self.random_state,
            stratify=y,          # preserves class proportions for any n_classes
        )

        candidate_cols = self._resolve_columns(X_train, numeric_cols)
        if not candidate_cols:
            print("\nNo numeric columns with missing values found to analyze.")
            return pd.DataFrame()

        all_results: List[dict] = []
        for col in candidate_cols:
            self._analyse_column(X_train, col, all_results)

        results_df = pd.DataFrame(all_results)
        self._print_summary(results_df)
        return results_df

    def _resolve_columns(self, X_train: pd.DataFrame, numeric_cols: Optional[List[str]]) -> List[str]:
        cols = numeric_cols if numeric_cols else X_train.select_dtypes(include=[np.number]).columns
        return [
            c for c in cols
            if c in X_train.columns
            and pd.api.types.is_numeric_dtype(X_train[c])
            and 0 < X_train[c].isnull().sum() < len(X_train)
        ]

    def _analyse_column(self, X_train: pd.DataFrame, col: str, results: List[dict]) -> None:
        series = X_train[col]
        print("\n" + "=" * 70)
        print(f"  Column: '{col}'  |  Missing: {series.isnull().sum()} ({series.isnull().mean() * 100:.2f}%)")
        print("=" * 70)

        col_results = []
        for strategy in self._strategies:
            res = strategy.check_feasibility(series)
            col_results.append(res)
            results.append(res)

            verdict = "✔ FEASIBLE" if res["feasible"] else "✘ NOT RECOMMENDED"
            print(f"\n  [{strategy.name} Imputation]  {verdict}")
            print(f"    Fill Value          : {res['impute_value']}")
            print(f"    Skewness            : {res['skewness']}")
            print(f"    Variance Change     : {res['variance_change_pct']}%")
            print(f"    KS Distance (D)     : {res['ks_statistic']}")
            print(f"    Assessment Details  : {res['reason']}")

        self._plot_column(series, col_results, col)

    def _plot_column(self, series: pd.Series, col_results: List[dict], col: str) -> None:
        mean_fill = col_results[0]["impute_value"]
        median_fill = col_results[1]["impute_value"]

        original_clean = series.dropna()
        mean_imputed = series.fillna(mean_fill)
        median_imputed = series.fillna(median_fill)

        fig, axes = plt.subplots(1, 3, figsize=(18, 5))
        fig.suptitle(
            f"Imputation Feasibility Analysis — '{col}' (Missing: {series.isnull().mean() * 100:.1f}%)",
            fontsize=13,
            fontweight="bold",
        )

        # 1. KDE Distribution
        ax = axes[0]
        sns.kdeplot(original_clean, ax=ax, color="steelblue", fill=True, alpha=0.35, label="Original")
        sns.kdeplot(mean_imputed, ax=ax, color="salmon", fill=True, alpha=0.25, linestyle="--", label=f"Mean ({mean_fill})")
        sns.kdeplot(median_imputed, ax=ax, color="seagreen", fill=True, alpha=0.25, linestyle=":", label=f"Median ({median_fill})")
        ax.set_title("KDE Distribution Shift")
        ax.set_xlabel(col)
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)

        # 2. Boxplot (Seaborn >= 0.14 compatible)
        ax = axes[1]
        box_df = pd.DataFrame({
            "Original": original_clean,
            "Mean Imputed": mean_imputed,
            "Median Imputed": median_imputed,
        }).melt(var_name="Type", value_name=col)

        sns.boxplot(
            data=box_df, x="Type", y=col, hue="Type", legend=False,
            palette={"Original": "steelblue", "Mean Imputed": "salmon", "Median Imputed": "seagreen"},
            ax=ax,
        )
        ax.set_title("Boxplot / Outlier Impact")
        ax.set_xlabel("")
        ax.grid(True, alpha=0.3)

        # 3. Variance Retention
        ax = axes[2]
        labels = ["Original", "Mean\nImputed", "Median\nImputed"]
        variances = [original_clean.var(), mean_imputed.var(), median_imputed.var()]
        colors = ["steelblue", "salmon", "seagreen"]

        bars = ax.bar(labels, variances, color=colors, alpha=0.85, edgecolor="black")
        max_v = max(variances) if max(variances) > 0 else 1
        for bar, val in zip(bars, variances):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + max_v * 0.01, f"{val:.1f}", ha="center", fontsize=9)

        ax.set_title("Variance Comparison")
        ax.set_ylabel("Variance")
        ax.grid(axis="y", alpha=0.3)

        plt.tight_layout()
        plt.show()

    def _print_summary(self, results_df: pd.DataFrame) -> None:
        print("\n" + "=" * 70)
        print("  FEASIBILITY SUMMARY REPORT")
        print("=" * 70)

        cols_to_display = ["column", "strategy", "impute_value", "skewness", "variance_change_pct", "ks_statistic", "feasible"]
        print(results_df[cols_to_display].to_string(index=False))

        rejected = results_df[~results_df["feasible"]]
        if not rejected.empty:
            print("\n  Recommended Next Steps:")
            for _, r in rejected.iterrows():
                print(f"    • Column '{r['column']}' ({r['strategy']}): {r['reason']}")
            print("    -> Recommendation: Use KNNImputer or IterativeImputer (MICE) for rejected columns.")
        else:
            print("\n  All columns passed standard heuristics.")


# ---------------------------------------------------------------------------
# Test Verification
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    np.random.seed(42)
    n = 500
    df = pd.DataFrame({
        "age": np.where(np.random.rand(n) < 0.15, np.nan, np.random.normal(35, 10, n)),
        "salary": np.where(np.random.rand(n) < 0.10, np.nan, np.random.exponential(50000, n)),  # Skewed
        "score": np.random.normal(70, 20, n),
        "target": np.random.randint(0, 2, n),
    })

    checker = MeanMedianFeasibilityChecker(test_size=0.2, random_state=42)
    results = checker.check(df, target_col="target")