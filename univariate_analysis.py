import logging
from abc import ABC, abstractmethod
from typing import Dict, List, Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import statsmodels.api as sm
from scipy import stats

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)

# ---------------------------------------------------------------------------
# Colour palette
# ---------------------------------------------------------------------------
_PALETTE = [
    "#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd",
    "#8c564b", "#e377c2", "#7f7f7f", "#bcbd22", "#17becf",
]

def _cycle_palette(n: int) -> List[str]:
    """Return n colours, cycling through _PALETTE if needed."""
    return [_PALETTE[i % len(_PALETTE)] for i in range(n)]


# ---------------------------------------------------------------------------
# Abstract Base Class
# ---------------------------------------------------------------------------

class UnivariateAnalysisStrategy(ABC):
    """
    Interface for univariate analysis strategies.
    Both numerical and categorical strategies must implement analyze().
    """

    @abstractmethod
    def analyze(
        self,
        df: pd.DataFrame,
        feature: str,
        plots: Optional[List[str]] = None,
        **kwargs,
    ) -> None:
        """
        Run univariate analysis on df[feature].

        Parameters
        ----------
        df      : Input DataFrame.
        feature : Column to analyse.
        plots   : List of plot keys to generate. None = all available.
        **kwargs: Extra keyword args forwarded to individual plot methods.
        """
        pass


# ---------------------------------------------------------------------------
# Numerical Univariate Analysis
# ---------------------------------------------------------------------------

class NumericalUnivariateAnalysis(UnivariateAnalysisStrategy):
    """
    Univariate analysis for numerical features.

    Available plots
    ---------------
    histogram_kde, boxplot, kde, violin, frequency_polygon,
    ecdf, qq, rug, strip, statistics_and_describe
    """

    def analyze(
        self,
        df: pd.DataFrame,
        feature: str,
        plots: Optional[List[str]] = None,
        **kwargs,
    ) -> None:
        if feature not in df.columns:
            raise ValueError(f"Feature '{feature}' not found in DataFrame.")
        if not pd.api.types.is_numeric_dtype(df[feature]):
            raise ValueError(f"Feature '{feature}' is not numeric.")

        available: Dict = {
            "histogram_kde":         self._plot_histogram_kde,
            "boxplot":               self._plot_boxplot,
            "kde":                   self._plot_kde,
            "violin":                self._plot_violin,
            "frequency_polygon":     self._plot_frequency_polygon,
            "ecdf":                  self._plot_ecdf,
            "qq":                    self._plot_qq,
            "rug":                   self._plot_rug,
            "strip":                 self._plot_strip,
            "statistics_and_describe": self._print_statistics,
        }

        selected = plots if plots is not None else list(available.keys())

        for plot in selected:
            if plot not in available:
                logging.warning(
                    f"Unknown plot '{plot}' for NumericalUnivariateAnalysis. "
                    f"Available: {list(available.keys())}. Skipping."
                )
                continue
            logging.info(f"NumericalUnivariateAnalysis: '{plot}' for '{feature}'.")
            available[plot](df, feature, **kwargs)

    # ------------------------------------------------------------------
    # Statistics
    # ------------------------------------------------------------------

    def _print_statistics(
        self, df: pd.DataFrame, feature: str, **kwargs
    ) -> None:
        s = df[feature].dropna()
        print(f"\n{'='*50}")
        print(f"  Statistical Summary — '{feature}'")
        print(f"{'='*50}")
        print(s.describe().to_string())
        print(f"\n  Skewness         : {s.skew():.4f}")
        print(f"  Kurtosis         : {s.kurtosis():.4f}")
        print(f"  Trimmed Mean 10% : {stats.trim_mean(s, 0.1):.4f}")
        print(f"  Median Abs Dev   : {stats.median_abs_deviation(s):.4f}")
        print(f"  Missing          : {df[feature].isnull().sum()} "
              f"({df[feature].isnull().mean()*100:.2f}%)")

    # ------------------------------------------------------------------
    # Plot methods
    # ------------------------------------------------------------------

    def _plot_histogram_kde(
        self, df: pd.DataFrame, feature: str, bins: int = 30, **kwargs
    ) -> None:
        fig, ax = plt.subplots(figsize=(10, 5))
        sns.histplot(df[feature].dropna(), kde=True, bins=bins,
                     color=_PALETTE[0], ax=ax)
        ax.axvline(df[feature].mean(),   color="red",    linestyle="--",
                   linewidth=1.2, label=f"Mean={df[feature].mean():.2f}")
        ax.axvline(df[feature].median(), color="orange", linestyle=":",
                   linewidth=1.2, label=f"Median={df[feature].median():.2f}")
        ax.set_title(f"Histogram + KDE — '{feature}'", fontsize=14)
        ax.set_xlabel(feature)
        ax.set_ylabel("Density")
        ax.legend()
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.show()

    def _plot_boxplot(
        self, df: pd.DataFrame, feature: str, **kwargs
    ) -> None:
        fig, ax = plt.subplots(figsize=(8, 5))
        sns.boxplot(data=df, y=feature, color=_PALETTE[1], ax=ax)
        ax.set_title(f"Box Plot — '{feature}'", fontsize=14)
        ax.set_ylabel(feature)
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.show()

    def _plot_kde(
        self, df: pd.DataFrame, feature: str, **kwargs
    ) -> None:
        fig, ax = plt.subplots(figsize=(10, 5))
        sns.kdeplot(df[feature].dropna(), fill=True,
                    color=_PALETTE[2], alpha=0.6, ax=ax)
        ax.set_title(f"KDE — '{feature}'", fontsize=14)
        ax.set_xlabel(feature)
        ax.set_ylabel("Density")
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.show()

    def _plot_violin(
        self, df: pd.DataFrame, feature: str, **kwargs
    ) -> None:
        fig, ax = plt.subplots(figsize=(8, 5))
        sns.violinplot(data=df, y=feature, color=_PALETTE[3], ax=ax)
        ax.set_title(f"Violin Plot — '{feature}'", fontsize=14)
        ax.set_ylabel(feature)
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.show()

    def _plot_frequency_polygon(
        self, df: pd.DataFrame, feature: str, bins: int = 30, **kwargs
    ) -> None:
        counts, edges = np.histogram(df[feature].dropna(), bins=bins)
        centres       = 0.5 * (edges[:-1] + edges[1:])
        fig, ax = plt.subplots(figsize=(10, 5))
        ax.plot(centres, counts, marker="o", color=_PALETTE[4],
                linewidth=2, markersize=5)
        ax.fill_between(centres, counts, alpha=0.2, color=_PALETTE[4])
        ax.set_title(f"Frequency Polygon — '{feature}'", fontsize=14)
        ax.set_xlabel(feature)
        ax.set_ylabel("Frequency")
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.show()

    def _plot_ecdf(
        self, df: pd.DataFrame, feature: str, **kwargs
    ) -> None:
        """ECDF using seaborn (no Plotly dependency)."""
        fig, ax = plt.subplots(figsize=(10, 5))
        sns.ecdfplot(df[feature].dropna(), color=_PALETTE[0], ax=ax)
        ax.set_title(f"ECDF — '{feature}'", fontsize=14)
        ax.set_xlabel(feature)
        ax.set_ylabel("Cumulative Probability")
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.show()

    def _plot_qq(
        self, df: pd.DataFrame, feature: str, **kwargs
    ) -> None:
        fig, ax = plt.subplots(figsize=(8, 6))
        sm.qqplot(df[feature].dropna(), line="45", ax=ax, alpha=0.5,
                  markerfacecolor=_PALETTE[0], markersize=4)
        ax.set_title(f"Q-Q Plot — '{feature}'", fontsize=14)
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.show()

    def _plot_rug(
        self, df: pd.DataFrame, feature: str, **kwargs
    ) -> None:
        fig, ax = plt.subplots(figsize=(10, 3))
        sns.rugplot(df[feature].dropna(), color=_PALETTE[1],
                    height=0.5, ax=ax)
        ax.set_title(f"Rug Plot — '{feature}'", fontsize=14)
        ax.set_xlabel(feature)
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.show()

    def _plot_strip(
        self, df: pd.DataFrame, feature: str, **kwargs
    ) -> None:
        fig, ax = plt.subplots(figsize=(8, 5))
        sns.stripplot(data=df, y=feature, color=_PALETTE[2],
                      alpha=0.5, jitter=True, ax=ax)
        ax.set_title(f"Strip Plot — '{feature}'", fontsize=14)
        ax.set_ylabel(feature)
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.show()


# ---------------------------------------------------------------------------
# Categorical Univariate Analysis
# ---------------------------------------------------------------------------

class CategoricalUnivariateAnalysis(UnivariateAnalysisStrategy):
    """
    Univariate analysis for categorical features.

    Available plots
    ---------------
    barplot, pie_chart, exploded_pie_chart, donut_chart, countplot,
    strip_counts, frequency_table
    """

    def analyze(
        self,
        df: pd.DataFrame,
        feature: str,
        plots: Optional[List[str]] = None,
        **kwargs,
    ) -> None:
        if feature not in df.columns:
            raise ValueError(f"Feature '{feature}' not found in DataFrame.")

        available: Dict = {
            "barplot":              self._plot_barplot,
            "pie_chart":            self._plot_pie_chart,
            "exploded_pie_chart":   self._plot_exploded_pie_chart,
            "donut_chart":          self._plot_donut_chart,
            "countplot":            self._plot_countplot,
            "strip_counts":         self._plot_strip_counts,
            "frequency_table":      self._print_frequency_table,
        }

        selected = plots if plots is not None else list(available.keys())

        for plot in selected:
            if plot not in available:
                logging.warning(
                    f"Unknown plot '{plot}' for CategoricalUnivariateAnalysis. "
                    f"Available: {list(available.keys())}. Skipping."
                )
                continue
            logging.info(
                f"CategoricalUnivariateAnalysis: '{plot}' for '{feature}'."
            )
            available[plot](df, feature, **kwargs)

    # ------------------------------------------------------------------
    # Statistics
    # ------------------------------------------------------------------

    def _print_frequency_table(
        self, df: pd.DataFrame, feature: str, **kwargs
    ) -> None:
        freq = df[feature].value_counts()
        pct  = df[feature].value_counts(normalize=True).mul(100).round(2)
        table = pd.DataFrame({"Count": freq, "Percent (%)": pct})
        print(f"\n{'='*45}")
        print(f"  Frequency Table — '{feature}'")
        print(f"{'='*45}")
        print(table.to_string())
        print(f"\n  Total non-null: {df[feature].count()}")
        print(f"  Missing       : {df[feature].isnull().sum()}")

    # ------------------------------------------------------------------
    # Plot methods
    # ------------------------------------------------------------------

    def _plot_barplot(
        self, df: pd.DataFrame, feature: str, **kwargs
    ) -> None:
        vc     = df[feature].value_counts()
        colors = _cycle_palette(len(vc))
        fig, ax = plt.subplots(figsize=(max(8, len(vc) * 0.8), 5))
        ax.bar(vc.index.astype(str), vc.values,
               color=colors, edgecolor="white")
        ax.set_title(f"Bar Plot — '{feature}'", fontsize=14)
        ax.set_xlabel(feature)
        ax.set_ylabel("Count")
        ax.tick_params(axis="x", rotation=30)
        ax.grid(axis="y", alpha=0.3)
        for i, v in enumerate(vc.values):
            ax.text(i, v + vc.max() * 0.01, str(v),
                    ha="center", fontsize=9)
        plt.tight_layout()
        plt.show()

    def _plot_pie_chart(
        self, df: pd.DataFrame, feature: str, **kwargs
    ) -> None:
        vc = df[feature].value_counts()
        fig, ax = plt.subplots(figsize=(8, 7))
        ax.pie(vc.values, labels=vc.index.astype(str),
               autopct="%1.1f%%", colors=_cycle_palette(len(vc)),
               startangle=90)
        ax.set_title(f"Pie Chart — '{feature}'", fontsize=14)
        plt.tight_layout()
        plt.show()

    def _plot_exploded_pie_chart(
        self, df: pd.DataFrame, feature: str, **kwargs
    ) -> None:
        vc     = df[feature].value_counts()
        explode = [0.1] + [0.0] * (len(vc) - 1)
        fig, ax = plt.subplots(figsize=(8, 7))
        ax.pie(vc.values, labels=vc.index.astype(str),
               autopct="%1.1f%%", explode=explode,
               colors=_cycle_palette(len(vc)), startangle=90)
        ax.set_title(f"Exploded Pie Chart — '{feature}'", fontsize=14)
        plt.tight_layout()
        plt.show()

    def _plot_donut_chart(
        self, df: pd.DataFrame, feature: str, **kwargs
    ) -> None:
        vc = df[feature].value_counts()
        fig, ax = plt.subplots(figsize=(8, 7))
        wedges, _, autotexts = ax.pie(
            vc.values, labels=vc.index.astype(str),
            autopct="%1.1f%%", colors=_cycle_palette(len(vc)),
            startangle=90, wedgeprops={"width": 0.4},
        )
        ax.set_title(f"Donut Chart — '{feature}'", fontsize=14)
        plt.tight_layout()
        plt.show()

    def _plot_countplot(
        self, df: pd.DataFrame, feature: str, **kwargs
    ) -> None:
        fig, ax = plt.subplots(figsize=(max(8, df[feature].nunique() * 0.8), 5))
        order = df[feature].value_counts().index
        sns.countplot(data=df, x=feature, order=order,
                      palette=_cycle_palette(len(order)), ax=ax)
        ax.set_title(f"Count Plot — '{feature}'", fontsize=14)
        ax.set_xlabel(feature)
        ax.set_ylabel("Count")
        ax.tick_params(axis="x", rotation=30)
        ax.grid(axis="y", alpha=0.3)
        plt.tight_layout()
        plt.show()

    def _plot_strip_counts(
        self, df: pd.DataFrame, feature: str, **kwargs
    ) -> None:
        """Strip plot where y = category count (shows relative category sizes)."""
        vc = df[feature].value_counts().reset_index()
        # pandas ≥2: columns are [feature, "count"]
        # pandas <2: columns are ["index", feature] — normalise both cases
        if "count" not in vc.columns:
            vc.columns = [feature, "count"]
        elif vc.columns[0] != feature:
            vc = vc.rename(columns={"index": feature})

        fig, ax = plt.subplots(figsize=(max(8, len(vc) * 0.8), 5))
        sns.stripplot(
            data=vc, x=feature, y="count",
            size=12, jitter=True, palette=_cycle_palette(len(vc)), ax=ax,
        )
        ax.set_title(f"Strip Plot (Counts) — '{feature}'", fontsize=14)
        ax.set_xlabel(feature)
        ax.set_ylabel("Count")
        ax.tick_params(axis="x", rotation=30)
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.show()


# ---------------------------------------------------------------------------
# Context Class
# ---------------------------------------------------------------------------

class UnivariateAnalyzer:
    """
    Context class for univariate analysis using the Strategy pattern.

    Usage
    -----
    analyzer = UnivariateAnalyzer(NumericalUnivariateAnalysis())
    analyzer.execute_analysis(df, "age", plots=["histogram_kde", "boxplot"])

    analyzer.set_strategy(CategoricalUnivariateAnalysis())
    analyzer.execute_analysis(df, "department")
    """

    def __init__(self, strategy: UnivariateAnalysisStrategy):
        if not isinstance(strategy, UnivariateAnalysisStrategy):
            raise TypeError(
                "strategy must be a UnivariateAnalysisStrategy instance."
            )
        self._strategy = strategy
        logging.info(
            f"UnivariateAnalyzer initialised with {type(strategy).__name__}."
        )

    def set_strategy(self, strategy: UnivariateAnalysisStrategy) -> None:
        """Swap the active analysis strategy."""
        if not isinstance(strategy, UnivariateAnalysisStrategy):
            raise TypeError(
                "strategy must be a UnivariateAnalysisStrategy instance."
            )
        logging.info(f"Strategy switched to {type(strategy).__name__}.")
        self._strategy = strategy

    def execute_analysis(
        self,
        df: pd.DataFrame,
        feature: str,
        plots: Optional[List[str]] = None,
        **kwargs,
    ) -> None:
        """
        Run univariate analysis on df[feature] using the active strategy.

        Parameters
        ----------
        df      : Input DataFrame.
        feature : Column to analyse.
        plots   : Specific plot keys. None = all available.
        **kwargs: Extra args forwarded to individual plot methods.
        """
        logging.info(
            f"UnivariateAnalyzer.execute_analysis: feature='{feature}', "
            f"strategy={type(self._strategy).__name__}, plots={plots}."
        )
        self._strategy.analyze(df, feature, plots=plots, **kwargs)


# ---------------------------------------------------------------------------
# Example usage
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    """
    import numpy as np
    import pandas as pd

    np.random.seed(42)
    df = pd.DataFrame({
        "age":    np.random.normal(35, 10, 500),
        "salary": np.random.exponential(50000, 500),
        "dept":   np.random.choice(["HR", "Eng", "Sales", "Finance"], 500),
        "grade":  np.random.choice(["A", "B", "C", "D"], 500,
                                   p=[0.1, 0.3, 0.4, 0.2]),
    })

    # Numerical — all plots
    analyzer = UnivariateAnalyzer(NumericalUnivariateAnalysis())
    analyzer.execute_analysis(df, "age")

    # Numerical — selected plots only
    analyzer.execute_analysis(df, "salary",
                              plots=["histogram_kde", "boxplot", "qq",
                                     "statistics_and_describe"])

    # Categorical — all plots
    analyzer.set_strategy(CategoricalUnivariateAnalysis())
    analyzer.execute_analysis(df, "dept")

    # Categorical — selected plots only
    analyzer.execute_analysis(df, "grade",
                              plots=["barplot", "pie_chart", "frequency_table"])
    """
    pass
