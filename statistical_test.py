"""
Statistical Test Module

Strategy pattern implementation for statistical tests.

Supported tests:
- ChiSquareTest          : Association between two categorical variables
- MannWhitneyUTest       : Non-parametric two independent samples
- KruskalTest            : Non-parametric multiple groups
- CorrelationTest        : Pearson or Spearman correlation
- TTest                  : Independent two-sample t-test
- PairedTTest            : Paired (dependent) samples t-test
- ANOVATest              : One-way ANOVA for multiple groups
- FTest                  : Equality of variances (two samples, two-tailed)
- LeveneTest             : Equality of variances (robust, multiple groups)
- AndersonDarlingTest    : Normality test
- GoodnessOfFitTest      : Chi-square goodness of fit

Each test returns a dict with:
    test, statistic, p_value, reject_h0, interpretation, alpha

Usage:
    context = StatisticalTestContext(ChiSquareTest())
    result  = context.execute_test(df, "col1", "col2", alpha=0.05)
    print(result["interpretation"])
"""

import logging
from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
import scipy.stats as stats

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Abstract Base Class
# ---------------------------------------------------------------------------

class StatisticalTest(ABC):
    """
    Interface for all statistical tests.

    Every concrete test must implement run_test() which returns a
    structured result dict — not just a bare tuple.
    """

    @abstractmethod
    def run_test(
        self,
        data: pd.DataFrame,
        *cols: str,
        alpha: float = 0.05,
        **kwargs,
    ) -> Dict[str, Any]:
        """
        Run the statistical test.

        Parameters
        ----------
        data   : Input DataFrame.
        *cols  : Column names used by the test.
        alpha  : Significance level (default 0.05).
        **kwargs : Test-specific extra parameters.

        Returns
        -------
        dict with keys:
            test, statistic, p_value, reject_h0, interpretation, alpha
        """
        pass

    # ------------------------------------------------------------------
    # Shared helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _check_cols(data: pd.DataFrame, *cols: str) -> None:
        missing = [c for c in cols if c not in data.columns]
        if missing:
            raise ValueError(f"Columns not found in DataFrame: {missing}.")

    @staticmethod
    def _result(
        test_name: str,
        statistic: float,
        p_value: float,
        alpha: float,
        h0_description: str,
        reject_msg: str,
        fail_msg: str,
        **extra,
    ) -> Dict[str, Any]:
        """Build a structured result dict."""
        reject = p_value < alpha
        return {
            "test":            test_name,
            "statistic":       round(float(statistic), 6),
            "p_value":         round(float(p_value), 6),
            "alpha":           alpha,
            "reject_h0":       reject,
            "interpretation":  reject_msg if reject else fail_msg,
            "h0":              h0_description,
            **extra,
        }

    @staticmethod
    def _align_dropna(
        data: pd.DataFrame, col1: str, col2: str
    ) -> Tuple[pd.Series, pd.Series]:
        """
        Drop rows where EITHER column is NaN so both series stay aligned.
        Critical for correlation and paired tests.
        """
        subset = data[[col1, col2]].dropna()
        return subset[col1], subset[col2]


# ---------------------------------------------------------------------------
# 1. Chi-Square Test
# ---------------------------------------------------------------------------

class ChiSquareTest(StatisticalTest):
    """Tests association between two categorical variables."""

    def run_test(
        self,
        data: pd.DataFrame,
        col1: str,
        col2: str,
        alpha: float = 0.05,
        **kwargs,
    ) -> Dict[str, Any]:
        self._check_cols(data, col1, col2)
        ct = pd.crosstab(data[col1], data[col2])
        chi2, p, dof, expected = stats.chi2_contingency(ct)
        logger.info(
            f"ChiSquare [{col1} vs {col2}]: χ²={chi2:.4f}, p={p:.6f}, dof={dof}"
        )
        return self._result(
            "Chi-Square Test", chi2, p, alpha,
            f"No association between {col1} and {col2}",
            f"Significant association between '{col1}' and '{col2}' (χ²={chi2:.4f}, p={p:.4f}).",
            f"No significant association between '{col1}' and '{col2}' (p={p:.4f}).",
            dof=dof, cramers_v=self._cramers_v(chi2, ct),
        )

    @staticmethod
    def _cramers_v(chi2: float, ct: pd.DataFrame) -> float:
        """Cramér's V effect size."""
        n    = ct.values.sum()
        k    = min(ct.shape) - 1
        return float(np.sqrt(chi2 / (n * k))) if k > 0 and n > 0 else float("nan")


# ---------------------------------------------------------------------------
# 2. Mann-Whitney U Test
# ---------------------------------------------------------------------------

class MannWhitneyUTest(StatisticalTest):
    """Non-parametric test for two independent samples."""

    def run_test(
        self,
        data: pd.DataFrame,
        col1: str,
        col2: str,
        alpha: float = 0.05,
        alternative: str = "two-sided",
        **kwargs,
    ) -> Dict[str, Any]:
        self._check_cols(data, col1, col2)
        g1 = data[col1].dropna()
        g2 = data[col2].dropna()
        u, p = stats.mannwhitneyu(g1, g2, alternative=alternative)
        logger.info(
            f"MannWhitneyU [{col1} vs {col2}]: U={u:.4f}, p={p:.6f}"
        )
        return self._result(
            "Mann-Whitney U Test", u, p, alpha,
            f"Same distribution: {col1} and {col2}",
            f"Distributions of '{col1}' and '{col2}' differ significantly (U={u:.4f}, p={p:.4f}).",
            f"No significant difference between '{col1}' and '{col2}' (p={p:.4f}).",
            alternative=alternative,
        )


# ---------------------------------------------------------------------------
# 3. Kruskal-Wallis Test
# ---------------------------------------------------------------------------

class KruskalTest(StatisticalTest):
    """Non-parametric test for multiple independent groups."""

    def run_test(
        self,
        data: pd.DataFrame,
        *cols: str,
        alpha: float = 0.05,
        **kwargs,
    ) -> Dict[str, Any]:
        self._check_cols(data, *cols)
        if len(cols) < 2:
            raise ValueError("Kruskal-Wallis requires at least 2 groups.")
        groups = [data[c].dropna() for c in cols]
        h, p   = stats.kruskal(*groups)
        logger.info(f"Kruskal [{', '.join(cols)}]: H={h:.4f}, p={p:.6f}")
        return self._result(
            "Kruskal-Wallis Test", h, p, alpha,
            "All group distributions are equal",
            f"At least one group differs significantly (H={h:.4f}, p={p:.4f}).",
            f"No significant difference across groups (p={p:.4f}).",
            groups=list(cols),
        )


# ---------------------------------------------------------------------------
# 4. Correlation Test (Pearson / Spearman)
# ---------------------------------------------------------------------------

class CorrelationTest(StatisticalTest):
    """Tests correlation between two numeric variables."""

    def run_test(
        self,
        data: pd.DataFrame,
        col1: str,
        col2: str,
        alpha: float = 0.05,
        method: str = "pearson",
        **kwargs,
    ) -> Dict[str, Any]:
        self._check_cols(data, col1, col2)
        if method not in ("pearson", "spearman"):
            raise ValueError("method must be 'pearson' or 'spearman'.")

        # Align on joint non-NaN rows to prevent length mismatch
        s1, s2 = self._align_dropna(data, col1, col2)

        if method == "pearson":
            r, p        = stats.pearsonr(s1, s2)
            method_name = "Pearson"
        else:
            r, p        = stats.spearmanr(s1, s2)
            method_name = "Spearman"

        logger.info(
            f"{method_name} Correlation [{col1} vs {col2}]: r={r:.4f}, p={p:.6f}"
        )
        return self._result(
            f"{method_name} Correlation Test", r, p, alpha,
            f"No significant correlation between {col1} and {col2}",
            f"Significant {method_name} correlation: r={r:.4f} (p={p:.4f}).",
            f"No significant {method_name} correlation (p={p:.4f}).",
            correlation=round(float(r), 4),
            method=method,
        )


# ---------------------------------------------------------------------------
# 5. Independent t-Test
# ---------------------------------------------------------------------------

class TTest(StatisticalTest):
    """Independent two-sample t-test (two-tailed by default)."""

    def run_test(
        self,
        data: pd.DataFrame,
        col1: str,
        col2: str,
        alpha: float = 0.05,
        equal_var: bool = True,
        **kwargs,
    ) -> Dict[str, Any]:
        self._check_cols(data, col1, col2)
        g1 = data[col1].dropna()
        g2 = data[col2].dropna()
        if len(g1) < 2 or len(g2) < 2:
            raise ValueError("Each group must have at least 2 observations.")
        t, p = stats.ttest_ind(g1, g2, equal_var=equal_var)
        label = "Independent t-Test" + (" (Welch)" if not equal_var else "")
        logger.info(f"{label} [{col1} vs {col2}]: t={t:.4f}, p={p:.6f}")
        return self._result(
            label, t, p, alpha,
            f"Means of {col1} and {col2} are equal",
            f"Means differ significantly: t={t:.4f}, p={p:.4f}.",
            f"No significant difference in means (p={p:.4f}).",
            equal_var=equal_var,
        )


# ---------------------------------------------------------------------------
# 6. Paired t-Test
# ---------------------------------------------------------------------------

class PairedTTest(StatisticalTest):
    """Paired (dependent) samples t-test."""

    def run_test(
        self,
        data: pd.DataFrame,
        col1: str,
        col2: str,
        alpha: float = 0.05,
        **kwargs,
    ) -> Dict[str, Any]:
        self._check_cols(data, col1, col2)
        # Align on jointly non-NaN rows — prevents silent length mismatch
        g1, g2 = self._align_dropna(data, col1, col2)
        if len(g1) < 2:
            raise ValueError("Paired t-test requires at least 2 paired observations.")
        t, p = stats.ttest_rel(g1, g2)
        logger.info(f"Paired t-Test [{col1} vs {col2}]: t={t:.4f}, p={p:.6f}")
        return self._result(
            "Paired t-Test", t, p, alpha,
            f"No difference between paired {col1} and {col2}",
            f"Paired means differ significantly: t={t:.4f}, p={p:.4f}.",
            f"No significant difference in paired means (p={p:.4f}).",
            n_pairs=int(len(g1)),
        )


# ---------------------------------------------------------------------------
# 7. One-Way ANOVA
# ---------------------------------------------------------------------------

class ANOVATest(StatisticalTest):
    """One-way ANOVA for multiple independent groups."""

    def run_test(
        self,
        data: pd.DataFrame,
        *cols: str,
        alpha: float = 0.05,
        **kwargs,
    ) -> Dict[str, Any]:
        self._check_cols(data, *cols)
        if len(cols) < 2:
            raise ValueError("ANOVA requires at least 2 groups.")
        groups = [data[c].dropna() for c in cols]
        if any(len(g) < 2 for g in groups):
            raise ValueError("Each group must have at least 2 observations.")
        f, p = stats.f_oneway(*groups)
        logger.info(f"ANOVA [{', '.join(cols)}]: F={f:.4f}, p={p:.6f}")
        return self._result(
            "One-Way ANOVA", f, p, alpha,
            "All group means are equal",
            f"At least one group mean differs significantly (F={f:.4f}, p={p:.4f}).",
            f"No significant difference across group means (p={p:.4f}).",
            groups=list(cols),
        )


# ---------------------------------------------------------------------------
# 8. F-Test (equality of variances, two-tailed)
# ---------------------------------------------------------------------------

class FTest(StatisticalTest):
    """
    F-test for equality of variances between two samples.
    Two-tailed: tests whether var1 ≠ var2.
    """

    def run_test(
        self,
        data: pd.DataFrame,
        col1: str,
        col2: str,
        alpha: float = 0.05,
        **kwargs,
    ) -> Dict[str, Any]:
        self._check_cols(data, col1, col2)
        d1 = data[col1].dropna()
        d2 = data[col2].dropna()
        if len(d1) < 2 or len(d2) < 2:
            raise ValueError("Each group must have at least 2 observations.")

        var1  = float(np.var(d1, ddof=1))
        var2  = float(np.var(d2, ddof=1))
        f     = var1 / var2
        dfn   = len(d1) - 1
        dfd   = len(d2) - 1

        # Two-tailed p-value: 2 * min(lower, upper) tail
        p_upper = 1 - stats.f.cdf(f, dfn, dfd)
        p_lower = stats.f.cdf(f, dfn, dfd)
        p       = float(2 * min(p_upper, p_lower))

        logger.info(
            f"F-Test [{col1} vs {col2}]: F={f:.4f}, p={p:.6f} (two-tailed)"
        )
        return self._result(
            "F-Test (Equality of Variances)", f, p, alpha,
            f"Variances of {col1} and {col2} are equal",
            f"Variances differ significantly: F={f:.4f}, p={p:.4f}.",
            f"No significant difference in variances (p={p:.4f}).",
            var1=round(var1, 4), var2=round(var2, 4),
        )


# ---------------------------------------------------------------------------
# 9. Levene's Test
# ---------------------------------------------------------------------------

class LeveneTest(StatisticalTest):
    """Levene's test for equality of variances (robust to non-normality)."""

    def run_test(
        self,
        data: pd.DataFrame,
        *cols: str,
        alpha: float = 0.05,
        center: str = "median",
        **kwargs,
    ) -> Dict[str, Any]:
        self._check_cols(data, *cols)
        if len(cols) < 2:
            raise ValueError("Levene's test requires at least 2 groups.")
        groups = [data[c].dropna() for c in cols]
        if any(len(g) < 2 for g in groups):
            raise ValueError("Each group must have at least 2 observations.")
        stat, p = stats.levene(*groups, center=center)
        logger.info(
            f"Levene [{', '.join(cols)}]: W={stat:.4f}, p={p:.6f}"
        )
        return self._result(
            "Levene's Test", stat, p, alpha,
            "All group variances are equal",
            f"Group variances differ significantly (W={stat:.4f}, p={p:.4f}).",
            f"No significant difference in group variances (p={p:.4f}).",
            groups=list(cols), center=center,
        )


# ---------------------------------------------------------------------------
# 10. Anderson-Darling Test
# ---------------------------------------------------------------------------

class AndersonDarlingTest(StatisticalTest):
    """Tests whether data follows a normal distribution."""

    _ALPHA_MAP = {0.15: 0, 0.10: 1, 0.05: 2, 0.025: 3, 0.01: 4}

    def run_test(
        self,
        data: pd.DataFrame,
        col: str,
        alpha: float = 0.05,
        **kwargs,
    ) -> Dict[str, Any]:
        self._check_cols(data, col)
        d = data[col].dropna()
        if len(d) < 3:
            raise ValueError("Anderson-Darling requires at least 3 observations.")

        result = stats.anderson(d)
        idx    = self._ALPHA_MAP.get(alpha, 2)
        cv     = float(result.critical_values[idx])
        reject = bool(result.statistic > cv)

        logger.info(
            f"Anderson-Darling [{col}]: A²={result.statistic:.4f}, "
            f"CV@{alpha}={cv:.4f}"
        )
        return {
            "test":            "Anderson-Darling Test",
            "statistic":       round(float(result.statistic), 6),
            "critical_value":  round(cv, 6),
            "critical_values": result.critical_values.tolist(),
            "significance_levels": result.significance_level.tolist(),
            "alpha":           alpha,
            "reject_h0":       reject,
            "interpretation": (
                f"'{col}' is NOT normally distributed "
                f"(A²={result.statistic:.4f} > CV={cv:.4f} at α={alpha})."
                if reject else
                f"'{col}' appears normally distributed "
                f"(A²={result.statistic:.4f} ≤ CV={cv:.4f} at α={alpha})."
            ),
            "h0": f"{col} follows a normal distribution",
        }


# ---------------------------------------------------------------------------
# 11. Chi-Square Goodness of Fit
# ---------------------------------------------------------------------------

class GoodnessOfFitTest(StatisticalTest):
    """
    Chi-square goodness of fit test.
    Tests whether observed category counts match expected probabilities.
    """

    def run_test(
        self,
        data: pd.DataFrame,
        col: str,
        expected_probs: Optional[List[float]] = None,
        alpha: float = 0.05,
        **kwargs,
    ) -> Dict[str, Any]:
        self._check_cols(data, col)
        value_counts = data[col].value_counts().sort_index()
        categories   = value_counts.index.tolist()
        observed     = value_counts.values.astype(float)

        if expected_probs is None:
            # Default: uniform distribution
            expected_probs = [1.0 / len(categories)] * len(categories)

        if len(expected_probs) != len(categories):
            raise ValueError(
                f"expected_probs length ({len(expected_probs)}) must match "
                f"number of categories ({len(categories)}): {categories}."
            )

        expected = np.array(expected_probs, dtype=float) * observed.sum()

        # Remove bins where expected = 0 to avoid division-by-zero
        valid    = expected > 0
        observed = observed[valid]
        expected = expected[valid]

        chi2, p = stats.chisquare(f_obs=observed, f_exp=expected)
        logger.info(
            f"GoodnessOfFit [{col}]: χ²={chi2:.4f}, p={p:.6f}"
        )
        return self._result(
            "Chi-Square Goodness of Fit", chi2, p, alpha,
            f"'{col}' follows the expected distribution",
            f"'{col}' does NOT follow the expected distribution (χ²={chi2:.4f}, p={p:.4f}).",
            f"'{col}' is consistent with the expected distribution (p={p:.4f}).",
            categories=categories,
        )


# ---------------------------------------------------------------------------
# Context Class
# ---------------------------------------------------------------------------

class StatisticalTestContext:
    """
    Context class for statistical tests using the Strategy pattern.

    Usage
    -----
    ctx    = StatisticalTestContext(ChiSquareTest())
    result = ctx.execute_test(df, "col1", "col2", alpha=0.05)
    print(result["interpretation"])

    ctx.set_strategy(ANOVATest())
    result = ctx.execute_test(df, "g1", "g2", "g3")
    """

    def __init__(self, strategy: StatisticalTest):
        if not isinstance(strategy, StatisticalTest):
            raise TypeError(
                "strategy must be a StatisticalTest instance."
            )
        self._strategy = strategy
        logger.info(
            f"StatisticalTestContext initialised with {type(strategy).__name__}."
        )

    def set_strategy(self, strategy: StatisticalTest) -> None:
        """Swap the active test strategy."""
        if not isinstance(strategy, StatisticalTest):
            raise TypeError(
                "strategy must be a StatisticalTest instance."
            )
        logger.info(f"Strategy switched to {type(strategy).__name__}.")
        self._strategy = strategy

    def execute_test(
        self,
        data: pd.DataFrame,
        *args,
        alpha: float = 0.05,
        **kwargs,
    ) -> Dict[str, Any]:
        """
        Execute the active strategy's test.

        Parameters
        ----------
        data     : Input DataFrame.
        *args    : Column names (and other positional args) forwarded to the strategy.
        alpha    : Significance level (default 0.05).
        **kwargs : Extra keyword args forwarded to the strategy.

        Returns
        -------
        dict : See StatisticalTest.run_test() return specification.
        """
        if not isinstance(data, pd.DataFrame):
            raise TypeError("data must be a pandas DataFrame.")
        return self._strategy.run_test(data, *args, alpha=alpha, **kwargs)


# ---------------------------------------------------------------------------
# Example usage
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    """
    from sklearn.datasets import load_iris
    import pandas as pd

    iris = load_iris()
    df   = pd.DataFrame(iris.data, columns=iris.feature_names)
    df["species"] = pd.Categorical.from_codes(iris.target, iris.target_names)
    df["sepal_cat"] = pd.cut(
        df["sepal length (cm)"], bins=3, labels=["small", "medium", "large"]
    )

    ctx = StatisticalTestContext(ChiSquareTest())

    # Chi-Square
    r = ctx.execute_test(df, "sepal_cat", "species")
    print(r["interpretation"], "Cramér's V:", r.get("cramers_v"))

    # t-Test
    versicolor = df[df["species"]=="versicolor"]["sepal length (cm)"].reset_index(drop=True)
    virginica  = df[df["species"]=="virginica"]["sepal length (cm)"].reset_index(drop=True)
    df2 = pd.DataFrame({"versicolor": versicolor, "virginica": virginica})
    ctx.set_strategy(TTest())
    r = ctx.execute_test(df2, "versicolor", "virginica")
    print(r["interpretation"])

    # ANOVA
    ctx.set_strategy(ANOVATest())
    df3 = pd.DataFrame({s: df[df["species"]==s]["sepal length (cm)"].reset_index(drop=True)
                        for s in iris.target_names})
    r = ctx.execute_test(df3, *iris.target_names)
    print(r["interpretation"])

    # Correlation
    ctx.set_strategy(CorrelationTest())
    r = ctx.execute_test(df, "sepal length (cm)", "petal length (cm)", method="pearson")
    print(r["interpretation"])

    # Anderson-Darling
    ctx.set_strategy(AndersonDarlingTest())
    r = ctx.execute_test(df, "sepal length (cm)")
    print(r["interpretation"])

    # F-Test (two-tailed)
    ctx.set_strategy(FTest())
    r = ctx.execute_test(df2, "versicolor", "virginica")
    print(r["interpretation"])
    """
    pass
