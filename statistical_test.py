"""
Statistical Test Module

This module provides a comprehensive collection of statistical tests
using the Strategy pattern for flexible test selection and execution.

Supported Tests:
- Chi-Square Test (categorical association)
- Mann-Whitney U Test (non-parametric, two independent samples)
- Kruskal-Wallis Test (non-parametric, multiple groups)
- Correlation Tests (Pearson & Spearman)
- t-Test (independent, paired, two-tailed)
- ANOVA Test (one-way analysis of variance)
- F-Test (equality of variances)
- Levene's Test (equality of variances)
- Anderson-Darling Test (normality)
- Goodness of Fit Test (chi-square)

Usage:
    from statistical_test import StatisticalTestContext, ChiSquareTest
    context = StatisticalTestContext(ChiSquareTest())
    chi2, p_value = context.execute_test(df, 'col1', 'col2', alpha=0.05)
"""

import logging
from abc import ABC, abstractmethod
from typing import Tuple, Any, Union, List
import scipy.stats as stats
import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


class StatisticalTest(ABC):
    """Abstract base class for statistical tests."""
    
    @abstractmethod
    def run_test(self, data: pd.DataFrame, *cols, alpha: float = 0.05) -> Tuple[float, float]:
        """
        Run the statistical test.
        
        Args:
            data: Input DataFrame
            *cols: Column names to perform test on
            alpha: Significance level (default: 0.05)
            
        Returns:
            Tuple of (test_statistic, p_value)
        """
        pass

# Chi-Square Test Implementation
class ChiSquareTest(StatisticalTest):
    """Tests association between two categorical variables."""
    
    def run_test(self, data: pd.DataFrame, col1: str, col2: str, alpha: float = 0.05) -> Tuple[float, float]:
        """
        Perform chi-square test of independence.
        
        Args:
            data: Input DataFrame
            col1: First categorical column
            col2: Second categorical column
            alpha: Significance level (default: 0.05)
            
        Returns:
            Tuple of (chi2_statistic, p_value)
        """
        try:
            if not all(col in data.columns for col in [col1, col2]):
                raise ValueError(f"Columns {col1} or {col2} not found in DataFrame")
            
            contingency_table = pd.crosstab(data[col1], data[col2])
            chi2, p, dof, expected = stats.chi2_contingency(contingency_table)
            
            logger.info(f"Chi-Square Test: {col1} vs {col2}")
            logger.info(f"Test Statistic: {chi2:.4f}, p-value: {p:.6f}, DOF: {dof}")
            
            if p < alpha:
                logger.info(f"Reject null hypothesis (p < {alpha}): Distributions are significantly different")
            else:
                logger.info(f"Fail to reject null hypothesis (p >= {alpha}): Distributions are not significantly different")
            
            return chi2, p
        except Exception as e:
            logger.error(f"Error in Chi-Square Test: {str(e)}")
            raise

# Mann-Whitney U Test Implementation
class MannWhitneyUTest(StatisticalTest):
    """Non-parametric test for two independent samples (ranks)."""
    
    def run_test(self, data: pd.DataFrame, col1: str, col2: str, alpha: float = 0.05) -> Tuple[float, float]:
        """
        Perform Mann-Whitney U test (non-parametric alternative to t-test).
        
        Args:
            data: Input DataFrame
            col1: First column
            col2: Second column
            alpha: Significance level (default: 0.05)
            
        Returns:
            Tuple of (u_statistic, p_value)
        """
        try:
            if not all(col in data.columns for col in [col1, col2]):
                raise ValueError(f"Columns {col1} or {col2} not found in DataFrame")
            
            u_stat, p_val = stats.mannwhitneyu(data[col1].dropna(), data[col2].dropna())
            
            logger.info(f"Mann-Whitney U Test: {col1} vs {col2}")
            logger.info(f"Test Statistic: {u_stat:.4f}, p-value: {p_val:.6f}")
            
            if p_val < alpha:
                logger.info(f"Reject null hypothesis (p < {alpha}): Distributions are significantly different")
            else:
                logger.info(f"Fail to reject null hypothesis (p >= {alpha}): Distributions are not significantly different")
            
            return u_stat, p_val
        except Exception as e:
            logger.error(f"Error in Mann-Whitney U Test: {str(e)}")
            raise

# Kruskal-Wallis Test Implementation
class KruskalTest(StatisticalTest):
    """Non-parametric test for multiple independent groups (ranks)."""
    
    def run_test(self, data: pd.DataFrame, *cols, alpha: float = 0.05) -> Tuple[float, float]:
        """
        Perform Kruskal-Wallis H-test for multiple independent samples.
        
        Args:
            data: Input DataFrame
            *cols: Column names for groups
            alpha: Significance level (default: 0.05)
            
        Returns:
            Tuple of (h_statistic, p_value)
        """
        try:
            if not all(col in data.columns for col in cols):
                raise ValueError(f"One or more columns not found in DataFrame")
            
            groups = [data[col].dropna() for col in cols]
            h_stat, p_val = stats.kruskal(*groups)
            
            logger.info(f"Kruskal-Wallis Test: {', '.join(cols)}")
            logger.info(f"Test Statistic: {h_stat:.4f}, p-value: {p_val:.6f}")
            
            if p_val < alpha:
                logger.info(f"Reject null hypothesis (p < {alpha}): Distributions are significantly different")
            else:
                logger.info(f"Fail to reject null hypothesis (p >= {alpha}): Distributions are not significantly different")
            
            return h_stat, p_val
        except Exception as e:
            logger.error(f"Error in Kruskal-Wallis Test: {str(e)}")
            raise

# Correlation Test Implementation (Pearson, Spearman)
class CorrelationTest(StatisticalTest):
    """Tests correlation between two variables."""
    
    def run_test(self, data: pd.DataFrame, col1: str, col2: str, method: str = 'pearson', 
                 alpha: float = 0.05) -> Tuple[float, float]:
        """
        Perform correlation test between two variables.
        
        Args:
            data: Input DataFrame
            col1: First column
            col2: Second column
            method: 'pearson' (parametric) or 'spearman' (non-parametric)
            alpha: Significance level (default: 0.05)
            
        Returns:
            Tuple of (correlation_coefficient, p_value)
        """
        try:
            if not all(col in data.columns for col in [col1, col2]):
                raise ValueError(f"Columns {col1} or {col2} not found in DataFrame")
            
            if method not in ['pearson', 'spearman']:
                raise ValueError("Method must be 'pearson' or 'spearman'")
            
            if method == 'pearson':
                corr_stat, p_val = stats.pearsonr(data[col1].dropna(), data[col2].dropna())
                method_name = "Pearson"
            else:
                corr_stat, p_val = stats.spearmanr(data[col1].dropna(), data[col2].dropna())
                method_name = "Spearman"
            
            logger.info(f"{method_name} Correlation Test: {col1} vs {col2}")
            logger.info(f"Correlation Coefficient: {corr_stat:.4f}, p-value: {p_val:.6f}")
            
            if p_val < alpha:
                logger.info(f"Reject null hypothesis (p < {alpha}): Significant correlation exists")
            else:
                logger.info(f"Fail to reject null hypothesis (p >= {alpha}): No significant correlation")
            
            return corr_stat, p_val
        except Exception as e:
            logger.error(f"Error in Correlation Test: {str(e)}")
            raise
# t-test Implementation
class TTest(StatisticalTest):
    """Parametric test for two independent samples (means)."""
    
    def run_test(self, data: pd.DataFrame, col1: str, col2: str, alpha: float = 0.05) -> Tuple[float, float]:
        """
        Perform independent two-sample t-test.
        
        Args:
            data: Input DataFrame
            col1: First column
            col2: Second column
            alpha: Significance level (default: 0.05)
            
        Returns:
            Tuple of (t_statistic, p_value)
        """
        try:
            if not all(col in data.columns for col in [col1, col2]):
                raise ValueError(f"Columns {col1} or {col2} not found in DataFrame")
            
            group1 = data[col1].dropna()
            group2 = data[col2].dropna()
            
            if len(group1) < 2 or len(group2) < 2:
                raise ValueError("Each group must have at least 2 observations")
            
            t_stat, p_val = stats.ttest_ind(group1, group2)
            
            logger.info(f"t-Test: {col1} vs {col2}")
            logger.info(f"Test Statistic: {t_stat:.4f}, p-value: {p_val:.6f}")
            
            if p_val < alpha:
                logger.info(f"Reject null hypothesis (p < {alpha}): Means are significantly different")
            else:
                logger.info(f"Fail to reject null hypothesis (p >= {alpha}): Means are not significantly different")
            
            return t_stat, p_val
        except Exception as e:
            logger.error(f"Error in t-Test: {str(e)}")
            raise

# Two-Tailed T-Test Implementation
class TwoTailedTTest(StatisticalTest):
    """Two-tailed independent t-test for testing differences in means."""
    
    def run_test(self, data: pd.DataFrame, col1: str, col2: str, alpha: float = 0.05) -> Tuple[float, float]:
        """
        Perform two-tailed independent t-test.
        
        Args:
            data: Input DataFrame
            col1: First column
            col2: Second column
            alpha: Significance level (default: 0.05)
            
        Returns:
            Tuple of (t_statistic, p_value)
        """
        try:
            if not all(col in data.columns for col in [col1, col2]):
                raise ValueError(f"Columns {col1} or {col2} not found in DataFrame")
            
            group1 = data[col1].dropna()
            group2 = data[col2].dropna()
            
            if len(group1) < 2 or len(group2) < 2:
                raise ValueError("Each group must have at least 2 observations")
            
            t_stat, p_val = stats.ttest_ind(group1, group2)
            
            logger.info(f"Two-Tailed t-Test: {col1} vs {col2}")
            logger.info(f"Test Statistic: {t_stat:.4f}, p-value: {p_val:.6f}")
            
            if p_val < alpha:
                logger.info(f"Reject null hypothesis (p < {alpha}): Means are significantly different")
            else:
                logger.info(f"Fail to reject null hypothesis (p >= {alpha}): Means are not significantly different")
            
            return t_stat, p_val
        except Exception as e:
            logger.error(f"Error in Two-Tailed t-Test: {str(e)}")
            raise

# Paired T-Test Implementation
class PairedTTest(StatisticalTest):
    """Parametric test for two dependent/paired samples (means)."""
    
    def run_test(self, data: pd.DataFrame, col1: str, col2: str, alpha: float = 0.05) -> Tuple[float, float]:
        """
        Perform paired t-test for dependent samples.
        
        Args:
            data: Input DataFrame
            col1: First column (before/first measurement)
            col2: Second column (after/second measurement)
            alpha: Significance level (default: 0.05)
            
        Returns:
            Tuple of (t_statistic, p_value)
        """
        try:
            if not all(col in data.columns for col in [col1, col2]):
                raise ValueError(f"Columns {col1} or {col2} not found in DataFrame")
            
            group1 = data[col1].dropna()
            group2 = data[col2].dropna()
            
            if len(group1) < 2 or len(group2) < 2:
                raise ValueError("Each group must have at least 2 observations")
            
            if len(group1) != len(group2):
                raise ValueError("Paired t-test requires equal sample sizes")
            
            t_stat, p_val = stats.ttest_rel(group1, group2)
            
            logger.info(f"Paired t-Test: {col1} vs {col2}")
            logger.info(f"Test Statistic: {t_stat:.4f}, p-value: {p_val:.6f}")
            
            if p_val < alpha:
                logger.info(f"Reject null hypothesis (p < {alpha}): Paired means are significantly different")
            else:
                logger.info(f"Fail to reject null hypothesis (p >= {alpha}): Paired means are not significantly different")
            
            return t_stat, p_val
        except Exception as e:
            logger.error(f"Error in Paired t-Test: {str(e)}")
            raise

# One-Way ANOVA Test Implementation
class ANOVATest(StatisticalTest):
    """Parametric test for multiple independent groups (means)."""
    
    def run_test(self, data: pd.DataFrame, *cols, alpha: float = 0.05) -> Tuple[float, float]:
        """
        Perform one-way ANOVA test for multiple groups.
        
        Args:
            data: Input DataFrame
            *cols: Column names for multiple groups
            alpha: Significance level (default: 0.05)
            
        Returns:
            Tuple of (f_statistic, p_value)
        """
        try:
            if not all(col in data.columns for col in cols):
                raise ValueError(f"One or more columns not found in DataFrame")
            
            if len(cols) < 2:
                raise ValueError("ANOVA requires at least 2 groups")
            
            groups = [data[col].dropna() for col in cols]
            
            if any(len(g) < 2 for g in groups):
                raise ValueError("Each group must have at least 2 observations")
            
            f_stat, p_val = stats.f_oneway(*groups)
            
            logger.info(f"One-Way ANOVA Test: {', '.join(cols)}")
            logger.info(f"Test Statistic: {f_stat:.4f}, p-value: {p_val:.6f}")
            
            if p_val < alpha:
                logger.info(f"Reject null hypothesis (p < {alpha}): Group means are significantly different")
            else:
                logger.info(f"Fail to reject null hypothesis (p >= {alpha}): Group means are not significantly different")
            
            return f_stat, p_val
        except Exception as e:
            logger.error(f"Error in ANOVA Test: {str(e)}")
            raise

# F-Test for equality of variances
class FTest(StatisticalTest):
    """Tests equality of variances between two samples."""
    
    def run_test(self, data: pd.DataFrame, col1: str, col2: str, alpha: float = 0.05) -> Tuple[float, float]:
        """
        Perform F-test for equality of variances.
        
        Args:
            data: Input DataFrame
            col1: First column
            col2: Second column
            alpha: Significance level (default: 0.05)
            
        Returns:
            Tuple of (f_statistic, p_value)
        """
        try:
            if not all(col in data.columns for col in [col1, col2]):
                raise ValueError(f"Columns {col1} or {col2} not found in DataFrame")
            
            col1_data = data[col1].dropna()
            col2_data = data[col2].dropna()
            
            if len(col1_data) < 2 or len(col2_data) < 2:
                raise ValueError("Each group must have at least 2 observations")
            
            var1 = np.var(col1_data, ddof=1)
            var2 = np.var(col2_data, ddof=1)
            f_stat = var1 / var2
            dfn = len(col1_data) - 1
            dfd = len(col2_data) - 1
            p_val = 1 - stats.f.cdf(f_stat, dfn, dfd)
            
            logger.info(f"F-Test: {col1} vs {col2}")
            logger.info(f"Test Statistic: {f_stat:.4f}, p-value: {p_val:.6f}")
            
            if p_val < alpha:
                logger.info(f"Reject null hypothesis (p < {alpha}): Variances are significantly different")
            else:
                logger.info(f"Fail to reject null hypothesis (p >= {alpha}): Variances are not significantly different")
            
            return f_stat, p_val
        except Exception as e:
            logger.error(f"Error in F-Test: {str(e)}")
            raise

# Levene's Test for equality of variances
class LeveneTest(StatisticalTest):
    """Tests equality of variances across multiple groups (robust alternative to F-test)."""
    
    def run_test(self, data: pd.DataFrame, *cols, alpha: float = 0.05) -> Tuple[float, float]:
        """
        Perform Levene's test for equality of variances (robust to non-normality).
        
        Args:
            data: Input DataFrame
            *cols: Column names for multiple groups
            alpha: Significance level (default: 0.05)
            
        Returns:
            Tuple of (test_statistic, p_value)
        """
        try:
            if not all(col in data.columns for col in cols):
                raise ValueError(f"One or more columns not found in DataFrame")
            
            if len(cols) < 2:
                raise ValueError("Levene's test requires at least 2 groups")
            
            groups = [data[col].dropna() for col in cols]
            
            if any(len(g) < 2 for g in groups):
                raise ValueError("Each group must have at least 2 observations")
            
            stat, p_val = stats.levene(*groups)
            
            logger.info(f"Levene's Test: {', '.join(cols)}")
            logger.info(f"Test Statistic: {stat:.4f}, p-value: {p_val:.6f}")
            
            if p_val < alpha:
                logger.info(f"Reject null hypothesis (p < {alpha}): Variances are significantly different")
            else:
                logger.info(f"Fail to reject null hypothesis (p >= {alpha}): Variances are not significantly different")
            
            return stat, p_val
        except Exception as e:
            logger.error(f"Error in Levene's Test: {str(e)}")
            raise

# Anderson-Darling Test for normality
class AndersonDarlingTest(StatisticalTest):
    """Tests whether data follows a normal distribution."""
    
    def run_test(self, data: pd.DataFrame, col: str, alpha: float = 0.05) -> Tuple[float, np.ndarray]:
        """
        Perform Anderson-Darling test for normality.
        
        Args:
            data: Input DataFrame
            col: Column to test for normality
            alpha: Significance level (default: 0.05)
            
        Returns:
            Tuple of (test_statistic, critical_values)
        """
        try:
            if col not in data.columns:
                raise ValueError(f"Column {col} not found in DataFrame")
            
            col_data = data[col].dropna()
            
            if len(col_data) < 3:
                raise ValueError("Column must have at least 3 observations")
            
            result = stats.anderson(col_data)
            
            # Map alpha to significance level index (2 corresponds to 5%)
            alpha_map = {0.15: 0, 0.10: 1, 0.05: 2, 0.025: 3, 0.01: 4}
            sig_level_idx = alpha_map.get(alpha, 2)
            
            logger.info(f"Anderson-Darling Test: {col}")
            logger.info(f"Test Statistic: {result.statistic:.4f}")
            logger.info(f"Critical Values: {result.critical_values}")
            
            significant = result.statistic > result.critical_values[sig_level_idx]
            
            if significant:
                logger.info(f"Reject null hypothesis: Data is NOT normally distributed")
            else:
                logger.info(f"Fail to reject null hypothesis: Data appears normally distributed")
            
            return result.statistic, result.critical_values
        except Exception as e:
            logger.error(f"Error in Anderson-Darling Test: {str(e)}")
            raise

# Chi-Square Goodness of Fit Test
class GoodnessOfFitTest(StatisticalTest):
    """Tests whether observed data follows expected distribution."""
    
    def run_test(self, data: pd.DataFrame, col: str, expected_probs: List[float], 
                 alpha: float = 0.05) -> Tuple[float, float]:
        """
        Perform Chi-Square Goodness of Fit test.
        
        Args:
            data: Input DataFrame
            col: Column to test
            expected_probs: Expected probabilities or frequencies for each category
            alpha: Significance level (default: 0.05)
            
        Returns:
            Tuple of (chi2_statistic, p_value)
        """
        try:
            if col not in data.columns:
                raise ValueError(f"Column {col} not found in DataFrame")
            
            if not isinstance(expected_probs, (list, np.ndarray)):
                raise TypeError("expected_probs must be a list or numpy array")
            
            if len(expected_probs) == 0:
                raise ValueError("expected_probs cannot be empty")
            
            observed_counts = data[col].value_counts()
            observed_freq = np.array([observed_counts.get(i, 0) for i in range(len(expected_probs))])
            expected_freq = np.array(expected_probs) * np.sum(observed_freq)
            
            # Remove zero expected frequencies to avoid division by zero
            valid_idx = expected_freq > 0
            observed_freq = observed_freq[valid_idx]
            expected_freq = expected_freq[valid_idx]
            
            chi2, p = stats.chisquare(f_obs=observed_freq, f_exp=expected_freq)
            
            logger.info(f"Chi-Square Goodness of Fit Test: {col}")
            logger.info(f"Test Statistic: {chi2:.4f}, p-value: {p:.6f}")
            
            if p < alpha:
                logger.info(f"Reject null hypothesis (p < {alpha}): Observed differs significantly from expected")
            else:
                logger.info(f"Fail to reject null hypothesis (p >= {alpha}): Observed matches expected distribution")
            
            return chi2, p
        except Exception as e:
            logger.error(f"Error in Goodness of Fit Test: {str(e)}")
            raise

# Strategy Context for running tests
class StatisticalTestContext:
    """Context class that encapsulates statistical test strategy execution."""
    
    def __init__(self, strategy: StatisticalTest):
        """
        Initialize context with a statistical test strategy.
        
        Args:
            strategy: Instance of StatisticalTest strategy
            
        Raises:
            TypeError: If strategy is not an instance of StatisticalTest
        """
        if not isinstance(strategy, StatisticalTest):
            raise TypeError("Strategy must be an instance of StatisticalTest")
        
        self._strategy = strategy
        logger.debug(f"Context initialized with strategy: {strategy.__class__.__name__}")

    def set_strategy(self, strategy: StatisticalTest) -> None:
        """
        Switch to a different statistical test strategy.
        
        Args:
            strategy: Instance of StatisticalTest strategy
            
        Raises:
            TypeError: If strategy is not an instance of StatisticalTest
        """
        if not isinstance(strategy, StatisticalTest):
            raise TypeError("Strategy must be an instance of StatisticalTest")
        
        self._strategy = strategy
        logger.debug(f"Strategy switched to: {strategy.__class__.__name__}")

    def execute_test(self, data: pd.DataFrame, *args, alpha: float = 0.05) -> Tuple[float, float]:
        """
        Execute the current strategy's test.
        
        Args:
            data: Input DataFrame
            *args: Arguments to pass to the strategy's run_test method
            alpha: Significance level (default: 0.05)
            
        Returns:
            Tuple of (test_statistic, p_value)
        """
        try:
            if not isinstance(data, pd.DataFrame):
                raise TypeError("Data must be a pandas DataFrame")
            
            return self._strategy.run_test(data, *args, alpha=alpha)
        except Exception as e:
            logger.error(f"Error executing test: {str(e)}")
            raise


if __name__ == "__main__":
    # Configure logging for demo
    logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')
    
    # Example: Using iris dataset for demonstrations
    from sklearn.datasets import load_iris
    
    iris = load_iris()
    df = pd.DataFrame(iris.data, columns=iris.feature_names)
    df['species'] = pd.Categorical.from_codes(iris.target, iris.target_names)
    
    # Example 1: Chi-Square Test (Categorical Association)
    print("\n" + "="*60)
    print("Example 1: Chi-Square Test - Checking Association")
    print("="*60)
    # Create categorical version of sepal length for demonstration
    df['sepal_length_cat'] = pd.cut(df['sepal length (cm)'], bins=3, labels=['small', 'medium', 'large'])
    context = StatisticalTestContext(ChiSquareTest())
    chi2, p_val = context.execute_test(df, 'sepal_length_cat', 'species')
    print(f"Results: χ² = {chi2:.4f}, p-value = {p_val:.6f}\n")
    
    # Example 2: t-Test (Compare means between two groups)
    print("="*60)
    print("Example 2: t-Test - Comparing Sepal Lengths")
    print("="*60)
    versicolor = df[df['species'] == 'versicolor']['sepal length (cm)']
    virginica = df[df['species'] == 'virginica']['sepal length (cm)']
    df_temp = pd.DataFrame({
        'versicolor': versicolor.reset_index(drop=True),
        'virginica': virginica.reset_index(drop=True)
    })
    context.set_strategy(TTest())
    t_stat, p_val = context.execute_test(df_temp, 'versicolor', 'virginica')
    print(f"Results: t = {t_stat:.4f}, p-value = {p_val:.6f}\n")
    
    # Example 3: ANOVA Test (Compare means across multiple groups)
    print("="*60)
    print("Example 3: ANOVA Test - Sepal Length Across Species")
    print("="*60)
    setosa = df[df['species'] == 'setosa']['sepal length (cm)'].reset_index(drop=True)
    versicolor = df[df['species'] == 'versicolor']['sepal length (cm)'].reset_index(drop=True)
    virginica = df[df['species'] == 'virginica']['sepal length (cm)'].reset_index(drop=True)
    df_anova = pd.DataFrame({
        'setosa': setosa,
        'versicolor': versicolor,
        'virginica': virginica
    })
    context.set_strategy(ANOVATest())
    f_stat, p_val = context.execute_test(df_anova, 'setosa', 'versicolor', 'virginica')
    print(f"Results: F = {f_stat:.4f}, p-value = {p_val:.6f}\n")
    
    # Example 4: Correlation Test (Pearson)
    print("="*60)
    print("Example 4: Pearson Correlation - Sepal vs Petal Length")
    print("="*60)
    context.set_strategy(CorrelationTest())
    corr, p_val = context.execute_test(df, 'sepal length (cm)', 'petal length (cm)', method='pearson')
    print(f"Results: r = {corr:.4f}, p-value = {p_val:.6f}\n")
    
    # Example 5: Anderson-Darling Normality Test
    print("="*60)
    print("Example 5: Anderson-Darling Test - Normality of Sepal Length")
    print("="*60)
    context.set_strategy(AndersonDarlingTest())
    stat, critical = context.execute_test(df, 'sepal length (cm)')
    print(f"Results: Statistic = {stat:.4f}, Critical Values = {critical}\n")
