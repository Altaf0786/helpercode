import logging
from abc import ABC, abstractmethod
from typing import List, Optional

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from statsmodels.graphics.mosaicplot import mosaic

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _validate_columns(df: pd.DataFrame, *cols: str) -> None:
    """Raise ValueError if any column is missing from df."""
    missing = [c for c in cols if c is not None and c not in df.columns]
    if missing:
        raise ValueError(f"Column(s) not found in DataFrame: {missing}")


# ---------------------------------------------------------------------------
# Abstract Base Class
# ---------------------------------------------------------------------------

class BivariateAnalysisTemplate(ABC):
    """
    Template for bivariate analysis strategies.

    Subclasses implement:
    - plot()          — render a single plot type
    - default_plots() — list of plot types used when none are specified

    Usage:
        analyzer = NumericalVsNumericalAnalysis()
        analyzer.analyze(df, "col_a", "col_b", plots=["scatter", "kde"], hue="group")
    """

    def analyze(
        self,
        df: pd.DataFrame,
        feature1: str,
        feature2: str,
        plots: Optional[List[str]] = None,
        hue: Optional[str] = None,
        **kwargs,
    ) -> None:
        """
        Run bivariate analysis between feature1 and feature2.

        Parameters
        ----------
        df       : Input DataFrame.
        feature1 : First feature name.
        feature2 : Second feature name.
        plots    : List of plot types to generate. Uses default_plots() if None.
        hue      : Optional grouping column for color differentiation.
        **kwargs : Extra keyword arguments forwarded to the underlying plot call.
        """
        _validate_columns(df, feature1, feature2, hue)

        if plots is None:
            plots = self.default_plots()

        logging.info(
            f"{self.__class__.__name__}: analyzing '{feature1}' vs '{feature2}' "
            f"| plots={plots} | hue={hue}"
        )

        for plot_type in plots:
            try:
                self.plot(df, feature1, feature2, plot_type, hue, **kwargs)
            except Exception as e:
                logging.error(f"Plot '{plot_type}' failed: {e}")
                raise

    @abstractmethod
    def plot(
        self,
        df: pd.DataFrame,
        feature1: str,
        feature2: str,
        plot_type: str,
        hue: Optional[str],
        **kwargs,
    ) -> None:
        """Render a single plot of the given type."""
        pass

    @abstractmethod
    def default_plots(self) -> List[str]:
        """Return the default list of plot types for this analysis class."""
        pass


# ---------------------------------------------------------------------------
# Numerical vs Numerical Analysis
# ---------------------------------------------------------------------------

class NumericalVsNumericalAnalysis(BivariateAnalysisTemplate):
    """
    Bivariate analysis for two numerical features.

    Supported plot types
    --------------------
    scatter       : sns.scatterplot — basic scatter
    regression    : sns.lmplot — scatter with regression line (hue supported)
    hexbin        : sns.jointplot kind='hex' — density via hex bins (hue unsupported, ignored)
    line          : sns.lineplot — trend line
    kde           : sns.kdeplot — 2-D kernel density estimate
    joint_scatter : sns.jointplot kind='scatter' — scatter + marginal histograms
    joint_kde     : sns.jointplot kind='kde' — 2-D KDE + marginal KDEs
    correlation   : crosstab-style heatmap of Pearson correlation between the two features
    ecdf          : sns.ecdfplot — empirical cumulative distribution for each feature overlaid
    """

    def plot(
        self,
        df: pd.DataFrame,
        feature1: str,
        feature2: str,
        plot_type: str,
        hue: Optional[str],
        **kwargs,
    ) -> None:
        logging.info(f"NumericalVsNumericalAnalysis: rendering '{plot_type}'.")
        title_suffix = f" (hue={hue})" if hue else ""

        # ---- scatter --------------------------------------------------------
        if plot_type == "scatter":
            fig, ax = plt.subplots()
            sns.scatterplot(data=df, x=feature1, y=feature2, hue=hue, ax=ax, **kwargs)
            ax.set_title(f"Scatter Plot: {feature1} vs {feature2}{title_suffix}")
            plt.tight_layout()
            plt.show()

        # ---- regression -----------------------------------------------------
        elif plot_type == "regression":
            g = sns.lmplot(data=df, x=feature1, y=feature2, hue=hue, **kwargs)
            g.figure.suptitle(
                f"Regression Plot: {feature1} vs {feature2}{title_suffix}", y=1.02
            )
            plt.tight_layout()
            plt.show()

        # ---- hexbin ---------------------------------------------------------
        elif plot_type == "hexbin":
            if hue is not None:
                logging.warning(
                    "Hexbin plot does not support 'hue'. The hue argument will be ignored."
                )
            hexbin_kwargs = {k: v for k, v in kwargs.items() if k not in ("palette",)}
            g = sns.jointplot(data=df, x=feature1, y=feature2, kind="hex", **hexbin_kwargs)
            g.figure.suptitle(f"Hexbin Plot: {feature1} vs {feature2}", y=1.02)
            plt.tight_layout()
            plt.show()

        # ---- line -----------------------------------------------------------
        elif plot_type == "line":
            fig, ax = plt.subplots()
            sns.lineplot(data=df, x=feature1, y=feature2, hue=hue, ax=ax, **kwargs)
            ax.set_title(f"Line Plot: {feature1} vs {feature2}{title_suffix}")
            plt.tight_layout()
            plt.show()

        # ---- kde (2-D) ------------------------------------------------------
        elif plot_type == "kde":
            fig, ax = plt.subplots()
            if hue is not None:
                kde_kwargs = {k: v for k, v in kwargs.items() if k != "cmap"}
                sns.kdeplot(data=df, x=feature1, y=feature2, hue=hue, ax=ax, **kde_kwargs)
            else:
                sns.kdeplot(
                    data=df, x=feature1, y=feature2, cmap="coolwarm", fill=True, ax=ax, **kwargs
                )
            ax.set_title(f"KDE Plot: {feature1} vs {feature2}{title_suffix}")
            plt.tight_layout()
            plt.show()

        # ---- joint scatter (scatter + marginal histograms) ------------------
        elif plot_type == "joint_scatter":
            if hue is not None:
                logging.warning(
                    "joint_scatter uses sns.jointplot which does not support 'hue'. "
                    "The hue argument will be ignored."
                )
            joint_kwargs = {k: v for k, v in kwargs.items() if k not in ("palette",)}
            g = sns.jointplot(
                data=df, x=feature1, y=feature2, kind="scatter", **joint_kwargs
            )
            g.figure.suptitle(
                f"Joint Scatter Plot: {feature1} vs {feature2}", y=1.02
            )
            plt.tight_layout()
            plt.show()

        # ---- joint kde (2-D KDE + marginal KDEs) ----------------------------
        elif plot_type == "joint_kde":
            if hue is not None:
                logging.warning(
                    "joint_kde uses sns.jointplot which does not support 'hue'. "
                    "The hue argument will be ignored."
                )
            joint_kwargs = {k: v for k, v in kwargs.items() if k not in ("palette",)}
            g = sns.jointplot(
                data=df, x=feature1, y=feature2, kind="kde", **joint_kwargs
            )
            g.figure.suptitle(
                f"Joint KDE Plot: {feature1} vs {feature2}", y=1.02
            )
            plt.tight_layout()
            plt.show()

        # ---- correlation heatmap --------------------------------------------
        elif plot_type == "correlation":
            corr = df[[feature1, feature2]].corr()
            fig, ax = plt.subplots(figsize=(4, 3))
            sns.heatmap(
                corr,
                annot=True,
                fmt=".2f",
                cmap="coolwarm",
                vmin=-1,
                vmax=1,
                square=True,
                linewidths=0.5,
                ax=ax,
            )
            ax.set_title(f"Correlation: {feature1} vs {feature2}")
            plt.tight_layout()
            plt.show()

        # ---- ecdf -----------------------------------------------------------
        elif plot_type == "ecdf":
            # hue and label are mutually exclusive in sns.ecdfplot —
            # when hue is set, seaborn manages the legend internally.
            fig, ax = plt.subplots()
            if hue:
                sns.ecdfplot(data=df, x=feature1, hue=hue, ax=ax)
                sns.ecdfplot(data=df, x=feature2, hue=hue, ax=ax)
            else:
                # No hue — use label so the legend shows feature names
                sns.ecdfplot(data=df, x=feature1, ax=ax, label=feature1)
                sns.ecdfplot(data=df, x=feature2, ax=ax, label=feature2)
                ax.legend()
            ax.set_title(
                f"ECDF: {feature1} & {feature2}{title_suffix}"
            )
            plt.tight_layout()
            plt.show()

        else:
            raise ValueError(
                f"Unsupported plot type: '{plot_type}'. "
                f"Choose from: {self.default_plots()}"
            )

    def default_plots(self) -> List[str]:
        return [
            "scatter", "regression", "hexbin", "line", "kde",
            "joint_scatter", "joint_kde", "correlation", "ecdf",
        ]


# ---------------------------------------------------------------------------
# Numerical vs Categorical Analysis
# ---------------------------------------------------------------------------

class NumericalVsCategoricalAnalysis(BivariateAnalysisTemplate):
    """
    Bivariate analysis for a numerical feature against a categorical feature.

    Convention: feature1 = numerical, feature2 = categorical.

    Supported plot types
    --------------------
    box       : sns.boxplot — quartiles + outliers
    strip     : sns.stripplot — individual data points per category
    point     : sns.pointplot — mean + CI per category
    violin    : sns.violinplot — distribution shape per category
    swarm     : sns.swarmplot — non-overlapping dot plot
    bar       : sns.barplot — mean + CI bar chart
    boxen     : sns.boxenplot — letter-value plot, better for large datasets
    kde       : sns.kdeplot with hue=categorical — distribution curve per category
    histogram : sns.histplot with hue=categorical — frequency histogram per category
    """

    def plot(
        self,
        df: pd.DataFrame,
        feature1: str,
        feature2: str,
        plot_type: str,
        hue: Optional[str],
        **kwargs,
    ) -> None:
        logging.info(f"NumericalVsCategoricalAnalysis: rendering '{plot_type}'.")
        title_suffix = f" (hue={hue})" if hue else ""

        # kde and histogram manage their own layout
        if plot_type == "kde":
            fig, ax = plt.subplots()
            sns.kdeplot(data=df, x=feature1, hue=feature2, fill=True, ax=ax, **kwargs)
            ax.set_title(f"KDE by Category: {feature1} by {feature2}{title_suffix}")
            plt.tight_layout()
            plt.show()
            return

        if plot_type == "histogram":
            fig, ax = plt.subplots()
            sns.histplot(
                data=df, x=feature1, hue=feature2, kde=True,
                element="step", stat="density", common_norm=False, ax=ax, **kwargs
            )
            ax.set_title(f"Histogram by Category: {feature1} by {feature2}{title_suffix}")
            plt.tight_layout()
            plt.show()
            return

        # All other plots share the same axes scaffold
        fig, ax = plt.subplots()

        if plot_type == "box":
            sns.boxplot(data=df, x=feature2, y=feature1, hue=hue, ax=ax, **kwargs)
            ax.set_title(f"Box Plot: {feature1} by {feature2}{title_suffix}")

        elif plot_type == "strip":
            sns.stripplot(data=df, x=feature2, y=feature1, hue=hue, ax=ax, **kwargs)
            ax.set_title(f"Strip Plot: {feature1} by {feature2}{title_suffix}")

        elif plot_type == "point":
            sns.pointplot(data=df, x=feature2, y=feature1, hue=hue, ax=ax, **kwargs)
            ax.set_title(f"Point Plot: {feature1} by {feature2}{title_suffix}")

        elif plot_type == "violin":
            # 'split' was removed in seaborn ≥0.12 — filter it out to prevent crash
            violin_kwargs = {k: v for k, v in kwargs.items() if k != "split"}
            sns.violinplot(data=df, x=feature2, y=feature1, hue=hue, ax=ax, **violin_kwargs)
            ax.set_title(f"Violin Plot: {feature1} by {feature2}{title_suffix}")

        elif plot_type == "swarm":
            sns.swarmplot(data=df, x=feature2, y=feature1, hue=hue, ax=ax, **kwargs)
            ax.set_title(f"Swarm Plot: {feature1} by {feature2}{title_suffix}")

        elif plot_type == "bar":
            sns.barplot(data=df, x=feature2, y=feature1, hue=hue, ax=ax, **kwargs)
            ax.set_title(f"Bar Plot: {feature1} by {feature2}{title_suffix}")

        elif plot_type == "boxen":
            sns.boxenplot(data=df, x=feature2, y=feature1, hue=hue, ax=ax, **kwargs)
            ax.set_title(f"Boxen Plot: {feature1} by {feature2}{title_suffix}")

        else:
            plt.close(fig)
            raise ValueError(
                f"Unsupported plot type: '{plot_type}'. "
                f"Choose from: {self.default_plots()}"
            )

        plt.tight_layout()
        plt.show()

    def default_plots(self) -> List[str]:
        return ["box", "strip", "point", "violin", "swarm", "bar", "boxen", "kde", "histogram"]


# ---------------------------------------------------------------------------
# Categorical vs Categorical Analysis
# ---------------------------------------------------------------------------

class CategoricalVsCategoricalAnalysis(BivariateAnalysisTemplate):
    """
    Bivariate analysis for two categorical features.

    Supported plot types
    --------------------
    count       : sns.countplot — frequency of feature1 grouped by feature2
    heatmap     : crosstab frequency heatmap
    mosaic      : statsmodels proportional mosaic plot
    stacked_bar : stacked bar chart showing proportions of feature2 within feature1
    grouped_bar : grouped (side-by-side) bar chart of counts
    """

    def plot(
        self,
        df: pd.DataFrame,
        feature1: str,
        feature2: str,
        plot_type: str,
        hue: Optional[str],
        **kwargs,
    ) -> None:
        logging.info(f"CategoricalVsCategoricalAnalysis: rendering '{plot_type}'.")

        # ---- count ----------------------------------------------------------
        if plot_type == "count":
            effective_hue = hue if hue is not None else feature2
            fig, ax = plt.subplots()
            sns.countplot(data=df, x=feature1, hue=effective_hue, ax=ax, **kwargs)
            ax.set_title(f"Count Plot: {feature1} by {effective_hue}")
            plt.tight_layout()
            plt.show()

        # ---- heatmap --------------------------------------------------------
        elif plot_type == "heatmap":
            cross_tab = pd.crosstab(df[feature1], df[feature2])
            fig, ax = plt.subplots()
            sns.heatmap(
                cross_tab, annot=True, fmt="d", cmap="coolwarm", ax=ax, **kwargs
            )
            ax.set_title(f"Heatmap: {feature1} vs {feature2}")
            plt.tight_layout()
            plt.show()

        # ---- mosaic ---------------------------------------------------------
        elif plot_type == "mosaic":
            mosaic(df, [feature1, feature2], **kwargs)
            plt.title(f"Mosaic Plot: {feature1} vs {feature2}")
            plt.tight_layout()
            plt.show()

        # ---- stacked bar ----------------------------------------------------
        elif plot_type == "stacked_bar":
            # Normalised to proportions so categories with different total counts
            # are still visually comparable
            cross_tab = pd.crosstab(df[feature1], df[feature2], normalize="index")
            fig, ax = plt.subplots()
            cross_tab.plot(kind="bar", stacked=True, ax=ax, colormap="tab10", **kwargs)
            ax.set_title(f"Stacked Bar: {feature2} proportion within {feature1}")
            ax.set_xlabel(feature1)
            ax.set_ylabel("Proportion")
            ax.legend(title=feature2, bbox_to_anchor=(1.05, 1), loc="upper left")
            plt.tight_layout()
            plt.show()

        # ---- grouped bar ----------------------------------------------------
        elif plot_type == "grouped_bar":
            cross_tab = pd.crosstab(df[feature1], df[feature2])
            fig, ax = plt.subplots()
            cross_tab.plot(kind="bar", stacked=False, ax=ax, colormap="tab10", **kwargs)
            ax.set_title(f"Grouped Bar: {feature1} vs {feature2}")
            ax.set_xlabel(feature1)
            ax.set_ylabel("Count")
            ax.legend(title=feature2, bbox_to_anchor=(1.05, 1), loc="upper left")
            plt.tight_layout()
            plt.show()

        else:
            raise ValueError(
                f"Unsupported plot type: '{plot_type}'. "
                f"Choose from: {self.default_plots()}"
            )

    def default_plots(self) -> List[str]:
        return ["count", "heatmap", "mosaic", "stacked_bar", "grouped_bar"]


# ---------------------------------------------------------------------------
# Example Usage
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    """
    df = sns.load_dataset("tips")

    # --- Numerical vs Numerical ---
    num_vs_num = NumericalVsNumericalAnalysis()

    # single plots
    num_vs_num.analyze(df, "total_bill", "tip", plots=["scatter"], hue="sex")
    num_vs_num.analyze(df, "total_bill", "tip", plots=["regression"], hue="sex")
    num_vs_num.analyze(df, "total_bill", "tip", plots=["hexbin"])         # hue unsupported, ignored
    num_vs_num.analyze(df, "total_bill", "tip", plots=["line"], hue="sex")
    num_vs_num.analyze(df, "total_bill", "tip", plots=["kde"])
    num_vs_num.analyze(df, "total_bill", "tip", plots=["joint_scatter"])  # hue unsupported, ignored
    num_vs_num.analyze(df, "total_bill", "tip", plots=["joint_kde"])      # hue unsupported, ignored
    num_vs_num.analyze(df, "total_bill", "tip", plots=["correlation"])
    num_vs_num.analyze(df, "total_bill", "tip", plots=["ecdf"])

    # --- Numerical vs Categorical ---
    num_vs_cat = NumericalVsCategoricalAnalysis()
    num_vs_cat.analyze(df, "total_bill", "day", plots=["box"], hue="sex")
    num_vs_cat.analyze(df, "total_bill", "day", plots=["strip"], hue="sex")
    num_vs_cat.analyze(df, "total_bill", "day", plots=["point"], hue="sex")
    num_vs_cat.analyze(df, "total_bill", "day", plots=["violin"], hue="sex")
    num_vs_cat.analyze(df, "total_bill", "day", plots=["swarm"], hue="sex")
    num_vs_cat.analyze(df, "total_bill", "day", plots=["bar"], hue="sex")
    num_vs_cat.analyze(df, "total_bill", "day", plots=["boxen"], hue="sex")
    num_vs_cat.analyze(df, "total_bill", "day", plots=["kde"])
    num_vs_cat.analyze(df, "total_bill", "day", plots=["histogram"])

    # --- Categorical vs Categorical ---
    cat_vs_cat = CategoricalVsCategoricalAnalysis()
    cat_vs_cat.analyze(df, "sex", "smoker", plots=["count"])
    cat_vs_cat.analyze(df, "sex", "smoker", plots=["heatmap"])
    cat_vs_cat.analyze(df, "sex", "smoker", plots=["mosaic"])
    cat_vs_cat.analyze(df, "day",  "smoker", plots=["stacked_bar"])
    cat_vs_cat.analyze(df, "day",  "smoker", plots=["grouped_bar"])
    """
    pass
