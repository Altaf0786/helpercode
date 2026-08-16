import logging
from abc import ABC, abstractmethod

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

# Setup logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")


# ---------------------------------------------------------------------------
# Abstract Base Class
# ---------------------------------------------------------------------------

class MissingValuesAnalysisTemplate(ABC):
    """
    Template for missing value analysis.
    analyze() runs both steps in sequence and returns the summary table.
    Each step can also be called independently.
    """

    def analyze(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Run identification then visualisation in one call.

        Parameters:
        df (pd.DataFrame): Input DataFrame.

        Returns:
        pd.DataFrame: Summary table of columns with missing values.
        """
        summary = self.identify_missing_values(df)
        self.visualize_missing_values(df)
        return summary

    @abstractmethod
    def identify_missing_values(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Compute and print missing-values summary.

        Returns:
        pd.DataFrame: Columns ['Missing Count', 'Missing %', 'Dtype'],
                      sorted descending, only rows with > 0 missing.
        """
        pass

    @abstractmethod
    def visualize_missing_values(self, df: pd.DataFrame) -> None:
        """Produce visualisations of the missing value pattern."""
        pass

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

    Plots:
    - Horizontal bar chart of missing % per column (red line at 20%)
    - Heatmap of missing-value positions
    """

    def identify_missing_values(self, df: pd.DataFrame) -> pd.DataFrame:
        summary = self._build_summary(df)
        if summary.empty:
            logging.info("No missing values found.")
            print("\nNo missing values found.")
            return summary

        logging.info(f"Found missing values in {len(summary)} column(s).")
        print("\n===== Missing Values Summary =====")
        print(summary.to_string())
        print(f"\nTotal cells  : {df.size}")
        print(
            f"Missing cells: {df.isnull().sum().sum()} "
            f"({df.isnull().sum().sum() / df.size * 100:.2f}%)"
        )
        return summary

    def visualize_missing_values(self, df: pd.DataFrame) -> None:
        summary = self._build_summary(df)
        if summary.empty:
            logging.info("No missing values to visualise.")
            return

        # --- Plot 1: Horizontal bar chart ---
        fig, ax = plt.subplots(figsize=(10, max(4, len(summary) * 0.4)))
        colors = ["salmon" if p > 20 else "steelblue" for p in summary["Missing %"]]
        ax.barh(summary.index, summary["Missing %"], color=colors, edgecolor="white")
        ax.set_xlabel("Missing %", fontsize=12)
        ax.set_title("Missing Values — % per Column", fontsize=14)
        ax.axvline(x=20, color="red", linestyle="--", linewidth=1,
                   alpha=0.6, label="20% threshold")
        ax.legend()
        ax.grid(axis="x", alpha=0.3)
        for i, (col, row) in enumerate(summary.iterrows()):
            ax.text(row["Missing %"] + 0.3, i, f"{row['Missing %']}%",
                    va="center", fontsize=9)
        plt.tight_layout()
        plt.show()
        plt.close()

        # --- Plot 2: Heatmap of missing positions ---
        fig, ax = plt.subplots(figsize=(12, 5))
        sns.heatmap(
            df[summary.index.tolist()].isnull(),
            cbar=False, cmap="Blues", yticklabels=False, ax=ax,
        )
        ax.set_title("Missing Value Positions (blue = missing)", fontsize=14)
        ax.set_xlabel("Columns")
        plt.tight_layout()
        plt.show()
        plt.close()


# ---------------------------------------------------------------------------
# Concrete Class 2 — Full missingno Analysis
# ---------------------------------------------------------------------------

class FullMissingnoAnalysis(MissingValuesAnalysisTemplate):
    """
    Missing value analysis using the missingno library.
    Produces 4 diagnostic plots: matrix, bar, heatmap, dendrogram.

    Falls back to BasicMissingValuesAnalysis if missingno is not installed.

    Requires: pip install missingno
    """

    def identify_missing_values(self, df: pd.DataFrame) -> pd.DataFrame:
        summary = self._build_summary(df)
        if summary.empty:
            logging.info("No missing values found.")
            print("\nNo missing values found.")
            return summary

        logging.info(f"Found missing values in {len(summary)} column(s).")
        print("\n===== Missing Values Summary =====")
        print(summary.to_string())
        print(f"\nTotal cells  : {df.size}")
        print(
            f"Missing cells: {df.isnull().sum().sum()} "
            f"({df.isnull().sum().sum() / df.size * 100:.2f}%)"
        )
        return summary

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

        logging.info("Generating missingno visualisations.")

        plots = [
            ("Missing Values Matrix",          msno.matrix),
            ("Missing Values Bar Plot",         msno.bar),
            ("Missing Values Correlation Heatmap", msno.heatmap),
            ("Missing Values Dendrogram",       msno.dendrogram),
        ]

        for title, plot_fn in plots:
            # missingno creates its own figure — grab it after the call
            plot_fn(df)
            fig = plt.gcf()
            fig.suptitle(title, fontsize=13, y=1.01)
            plt.tight_layout()
            plt.show()
            plt.close()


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
        'age':    np.where(np.random.rand(n) < 0.10, np.nan,
                           np.random.randint(18, 70, n).astype(float)),
        'salary': np.where(np.random.rand(n) < 0.25, np.nan,
                           np.random.normal(50000, 15000, n)),
        'dept':   np.where(np.random.rand(n) < 0.05, np.nan,
                           np.random.choice(['HR', 'Eng', 'Sales'], n)),
        'score':  np.random.normal(70, 10, n),   # no missing
    })

    # Lightweight (no extra deps)
    analyser = BasicMissingValuesAnalysis()
    summary  = analyser.analyze(df)
    print(summary)

    # Full missingno analysis
    analyser2 = FullMissingnoAnalysis()
    summary2  = analyser2.analyze(df)
    """
    pass
