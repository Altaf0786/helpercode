import logging
from abc import ABC, abstractmethod

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)


# ---------------------------------------------------------------------------
# Abstract Base Class
# ---------------------------------------------------------------------------

class MissingValuesAnalysisTemplate(ABC):
    """
    Template for missing value analysis.

    analyze() runs both steps in sequence and returns the summary table.
    Each step can also be called independently.

    Subclasses implement visualize_missing_values() only.
    identify_missing_values() is shared — no duplication.
    """

    def analyze(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Run identification then visualisation in one call.

        Parameters
        ----------
        df : Input DataFrame.

        Returns
        -------
        pd.DataFrame : Summary table — columns with missing values only,
                       sorted descending by Missing %.
        """
        summary = self.identify_missing_values(df)
        self.visualize_missing_values(df)
        return summary

    def identify_missing_values(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Compute and print missing-values summary.

        Shared across all concrete classes — no duplication.

        Returns
        -------
        pd.DataFrame with columns: Missing Count, Missing %, Dtype.
        Only rows with > 0 missing, sorted descending by Missing %.
        """
        summary = self._build_summary(df)

        if summary.empty:
            logging.info("No missing values found.")
            print("\nNo missing values found in any column.")
            return summary

        logging.info(f"Found missing values in {len(summary)} column(s).")
        total_missing = int(df.isnull().sum().sum())
        total_cells   = int(df.size)

        print("\n" + "=" * 50)
        print("  MISSING VALUES SUMMARY")
        print("=" * 50)
        print(summary.to_string())
        print(f"\nDataFrame shape  : {df.shape}")
        print(f"Total cells      : {total_cells:,}")
        print(
            f"Missing cells    : {total_missing:,} "
            f"({total_missing / total_cells * 100:.2f}%)"
        )
        print(f"Columns affected : {len(summary)} / {df.shape[1]}")
        return summary

    @abstractmethod
    def visualize_missing_values(self, df: pd.DataFrame) -> None:
        """Produce visualisations of the missing value pattern."""
        pass

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}()"

    # ------------------------------------------------------------------
    # Shared helper
    # ------------------------------------------------------------------

    @staticmethod
    def _build_summary(df: pd.DataFrame) -> pd.DataFrame:
        """Build missing-value summary sorted descending by percentage."""
        missing_count = df.isnull().sum()
        missing_pct   = (missing_count / len(df) * 100).round(2)
        summary = pd.DataFrame({
            "Missing Count": missing_count,
            "Missing %":     missing_pct,
            "Dtype":         df.dtypes,
        })
        return summary[summary["Missing Count"] > 0].sort_values(
            "Missing %", ascending=False
        )


# ---------------------------------------------------------------------------
# Concrete Class 1 — Lightweight (seaborn / matplotlib only)
# ---------------------------------------------------------------------------

class BasicMissingValuesAnalysis(MissingValuesAnalysisTemplate):
    """
    Missing value analysis using only seaborn and matplotlib.
    No optional dependencies required.

    Plots
    -----
    1. Horizontal bar chart — Missing % per column (red dashed line at 20%)
    2. Heatmap — missing value positions across all rows
    """

    def visualize_missing_values(self, df: pd.DataFrame) -> None:
        summary = self._build_summary(df)

        if summary.empty:
            logging.info("No missing values to visualise.")
            return

        logging.info("BasicMissingValuesAnalysis: generating plots.")

        # ── Plot 1: Horizontal bar chart ──────────────────────────────
        n_cols = len(summary)
        fig, ax = plt.subplots(figsize=(10, max(4, n_cols * 0.45)))

        colors = [
            "salmon" if p > 20 else "steelblue"
            for p in summary["Missing %"]
        ]
        bars = ax.barh(
            summary.index, summary["Missing %"],
            color=colors, edgecolor="white", height=0.6,
        )
        ax.axvline(x=20, color="red", linestyle="--", linewidth=1.2,
                   alpha=0.7, label="20% threshold")
        ax.set_xlabel("Missing %", fontsize=12)
        ax.set_title("Missing Values — % per Column", fontsize=14)
        ax.legend(fontsize=10)
        ax.grid(axis="x", alpha=0.3)
        ax.set_xlim(0, min(100, summary["Missing %"].max() * 1.15))

        # Label each bar — offset adapts to bar length
        for bar, pct in zip(bars, summary["Missing %"]):
            ax.text(
                bar.get_width() + 0.3,
                bar.get_y() + bar.get_height() / 2,
                f"{pct}%", va="center", fontsize=9,
            )

        plt.tight_layout()
        plt.show()

        # ── Plot 2: Heatmap of missing positions ──────────────────────
        # Scale height with number of rows (capped for readability)
        row_height = max(4, min(12, len(df) / 100))
        fig, ax = plt.subplots(figsize=(max(8, n_cols * 0.8), row_height))
        sns.heatmap(
            df[summary.index.tolist()].isnull(),
            cbar=False, cmap="Blues",
            yticklabels=False, ax=ax,
        )
        ax.set_title("Missing Value Positions (blue = missing)", fontsize=14)
        ax.set_xlabel("Columns")
        plt.tight_layout()
        plt.show()


# ---------------------------------------------------------------------------
# Concrete Class 2 — Full missingno analysis
# ---------------------------------------------------------------------------

class FullMissingnoAnalysis(MissingValuesAnalysisTemplate):
    """
    Missing value analysis using the missingno library.
    Produces 4 diagnostic plots: matrix, bar, heatmap, dendrogram.

    Falls back to BasicMissingValuesAnalysis if missingno is not installed.

    Requires: pip install missingno
    """

    def visualize_missing_values(self, df: pd.DataFrame) -> None:
        try:
            import missingno as msno
        except ImportError:
            logging.warning(
                "missingno not installed — falling back to BasicMissingValuesAnalysis. "
                "Install with: pip install missingno"
            )
            BasicMissingValuesAnalysis().visualize_missing_values(df)
            return

        summary = self._build_summary(df)

        if summary.empty:
            logging.info("No missing values to visualise.")
            return

        logging.info("FullMissingnoAnalysis: generating missingno plots.")

        # Only pass columns that actually have missing values to missingno
        df_missing = df[summary.index.tolist()]

        plots = [
            ("Missing Values — Matrix",               msno.matrix),
            ("Missing Values — Bar",                  msno.bar),
            ("Missing Values — Correlation Heatmap",  msno.heatmap),
            ("Missing Values — Dendrogram",           msno.dendrogram),
        ]

        for title, plot_fn in plots:
            plot_fn(df_missing)
            fig = plt.gcf()
            fig.suptitle(title, fontsize=13, y=1.01)
            plt.tight_layout()
            plt.show()


# ---------------------------------------------------------------------------
# Example usage
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    # import pandas as pd
    # import numpy as np
    #
    # np.random.seed(42)
    # n = 500
    # df = pd.DataFrame({
    #     'age':    np.where(np.random.rand(n) < 0.10, np.nan,
    #                        np.random.randint(18, 70, n).astype(float)),
    #     'salary': np.where(np.random.rand(n) < 0.25, np.nan,
    #                        np.random.normal(50000, 15000, n)),
    #     'dept':   np.where(np.random.rand(n) < 0.05, np.nan,
    #                        np.random.choice(['HR', 'Eng', 'Sales'], n)),
    #     'score':  np.random.normal(70, 10, n),   # no missing — should not appear
    # })
    #
    # # Lightweight — no extra dependencies
    # analyser = BasicMissingValuesAnalysis()
    # summary  = analyser.analyze(df)
    # print(summary)
    #
    # # Step by step
    # analyser.identify_missing_values(df)
    # analyser.visualize_missing_values(df)
    #
    # # Full missingno analysis (pip install missingno)
    # analyser2 = FullMissingnoAnalysis()
    # summary2  = analyser2.analyze(df)
    pass
