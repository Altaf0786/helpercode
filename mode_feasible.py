"""
mode_feasible.py
~~~~~~~~~~~~~~~~
Feasibility check and fit/transform implementation for mode (most-frequent)
imputation of categorical columns.

Checks whether replacing missing values with the mode distorts the
category distribution, then applies the imputation cleanly with
fit/transform separation to prevent data leakage.
"""

import logging
from typing import Dict, List, Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.model_selection import train_test_split

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)


# ---------------------------------------------------------------------------
# ModeFeasibilityChecker
# ---------------------------------------------------------------------------

class ModeFeasibilityChecker:
    """
    Checks whether mode imputation is appropriate for each categorical column,
    then applies it with fit/transform separation.

    Feasibility is assessed by comparing the category distribution
    before and after imputation. A large shift in the dominant category's
    proportion indicates mode imputation may be distorting the data.

    Parameters
    ----------
    shift_threshold : Max allowed percentage-point increase in the mode
                      category's proportion (default 5 pp). Above this
                      → mode imputation flagged as risky.
    test_size       : Fraction for test split (default 0.2).
    random_state    : Seed (default 42).

    Attributes (after fit)
    ----------------------
    modes_          : {col: mode_value} fitted on training data.
    feasibility_    : {col: {"feasible": bool, ...}} results per column.
    """

    def __init__(
        self,
        shift_threshold: float = 5.0,
        test_size: float = 0.2,
        random_state: int = 42,
    ):
        self.shift_threshold = shift_threshold
        self.test_size       = test_size
        self.random_state    = random_state
        self.modes_:       Dict[str, object]  = {}
        self.feasibility_: Dict[str, dict]    = {}

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def fit_transform(
        self,
        df: pd.DataFrame,
        cat_columns: Optional[List[str]] = None,
        num_columns: Optional[List[str]] = None,
        show_plots: bool = True,
    ) -> pd.DataFrame:
        """
        Fit mode values on df and return the imputed DataFrame.

        Parameters
        ----------
        df          : Training DataFrame. Never mutated.
        cat_columns : Categorical columns to impute.
                      None = all object/category columns with missing values.
        num_columns : Numerical columns used for KDE distribution plots.
                      None = all numeric columns.
        show_plots  : Whether to show distribution plots (default True).

        Returns
        -------
        pd.DataFrame : Imputed copy of df.
        """
        self.modes_       = {}
        self.feasibility_ = {}

        cat_cols = self._resolve_cat_columns(df, cat_columns)
        num_cols = self._resolve_num_columns(df, num_columns)

        if not cat_cols:
            logging.warning("No categorical columns with missing values found.")
            print("No categorical columns with missing values to impute.")
            return df.copy()

        df_out = df.copy()

        for col in cat_cols:
            mode_val = self._fit_column(df_out, col)
            self.modes_[col] = mode_val
            result = self._check_feasibility(df_out, col, mode_val)
            self.feasibility_[col] = result
            self._print_column_report(col, result, df_out)
            if show_plots:
                self._plot_column(df_out, col, num_cols, mode_val)
            # Apply imputation
            df_out[col] = df_out[col].fillna(mode_val)
            logging.info(f"Imputed '{col}' with mode='{mode_val}'.")

        self._print_summary()
        return df_out

    def transform(
        self,
        df: pd.DataFrame,
        columns: Optional[List[str]] = None,
    ) -> pd.DataFrame:
        """
        Apply fitted modes to new data — no re-fitting.

        Parameters
        ----------
        df      : Validation / test DataFrame. Never mutated.
        columns : Subset of fitted columns to apply. None = all fitted columns.

        Returns
        -------
        pd.DataFrame : Imputed copy of df.

        Raises
        ------
        RuntimeError : If called before fit_transform().
        """
        if not self.modes_:
            raise RuntimeError(
                "ModeFeasibilityChecker.transform() called before fit_transform()."
            )
        cols   = columns if columns is not None else list(self.modes_.keys())
        df_out = df.copy()

        for col in cols:
            if col not in self.modes_:
                logging.warning(
                    f"Column '{col}' was not fitted — skipping."
                )
                continue
            if col not in df_out.columns:
                logging.warning(
                    f"Column '{col}' not in DataFrame — skipping."
                )
                continue
            missing = df_out[col].isnull().sum()
            if missing > 0:
                df_out[col] = df_out[col].fillna(self.modes_[col])
                logging.info(
                    f"transform: '{col}' — filled {missing} "
                    f"missing with mode='{self.modes_[col]}'."
                )
        return df_out

    @property
    def feasibility_summary(self) -> pd.DataFrame:
        """Return feasibility results as a DataFrame."""
        if not self.feasibility_:
            return pd.DataFrame()
        return pd.DataFrame(self.feasibility_).T

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _resolve_cat_columns(
        self,
        df: pd.DataFrame,
        cat_columns: Optional[List[str]],
    ) -> List[str]:
        """Return categorical columns that have at least one missing value."""
        if cat_columns is not None:
            missing = [c for c in cat_columns if c not in df.columns]
            if missing:
                raise ValueError(f"Columns not found in DataFrame: {missing}")
            return [c for c in cat_columns if df[c].isnull().any()]
        return (
            df.select_dtypes(include=["object", "category"])
            .columns[df.select_dtypes(include=["object", "category"]).isnull().any()]
            .tolist()
        )

    def _resolve_num_columns(
        self,
        df: pd.DataFrame,
        num_columns: Optional[List[str]],
    ) -> List[str]:
        if num_columns is not None:
            return [c for c in num_columns if c in df.columns]
        return df.select_dtypes(include=[np.number]).columns.tolist()

    def _fit_column(self, df: pd.DataFrame, col: str) -> object:
        """Compute mode from non-missing values."""
        mode_series = df[col].dropna().mode()
        if mode_series.empty:
            raise ValueError(
                f"Cannot compute mode for '{col}' — all values are missing."
            )
        return mode_series.iloc[0]

    def _check_feasibility(
        self,
        df: pd.DataFrame,
        col: str,
        mode_val: object,
    ) -> dict:
        """
        Compare mode category proportion before and after imputation.
        Flag as risky if the proportion shift exceeds shift_threshold.
        """
        original = df[col]
        imputed  = original.fillna(mode_val)

        n_missing = int(original.isnull().sum())
        n_total   = len(original)
        missing_pct = round(n_missing / n_total * 100, 2)

        # Proportion of mode category before/after
        pct_before = round(
            original.value_counts(normalize=True).get(mode_val, 0) * 100, 2
        )
        pct_after = round(
            imputed.value_counts(normalize=True).get(mode_val, 0) * 100, 2
        )
        shift     = round(pct_after - pct_before, 2)
        feasible  = abs(shift) <= self.shift_threshold

        reason = (
            f"Mode proportion shift = {shift:+.2f} pp "
            f"({'≤' if feasible else '>'} threshold {self.shift_threshold} pp). "
            + ("FEASIBLE." if feasible else
               "RISKY — consider KNN or MICE imputation instead.")
        )

        return {
            "column":       col,
            "mode_value":   str(mode_val),
            "missing_count": n_missing,
            "missing_pct":  missing_pct,
            "pct_before":   pct_before,
            "pct_after":    pct_after,
            "shift_pp":     shift,
            "feasible":     feasible,
            "reason":       reason,
        }

    def _print_column_report(
        self,
        col: str,
        result: dict,
        df: pd.DataFrame,
    ) -> None:
        verdict = "✔ FEASIBLE" if result["feasible"] else "✘ RISKY"
        print("\n" + "=" * 55)
        print(f"  Column: '{col}'  {verdict}")
        print("=" * 55)
        print(f"  Missing        : {result['missing_count']} ({result['missing_pct']}%)")
        print(f"  Mode value     : '{result['mode_value']}'")
        print(f"  Mode % before  : {result['pct_before']}%")
        print(f"  Mode % after   : {result['pct_after']}%")
        print(f"  Shift          : {result['shift_pp']:+.2f} pp")
        print(f"  Verdict        : {result['reason']}")
        print(f"\n  Value counts (before imputation):")
        print(
            df[col].value_counts().to_string(
                header=False,
            )
        )

    def _plot_column(
        self,
        df: pd.DataFrame,
        col: str,
        num_cols: List[str],
        mode_val: object,
    ) -> None:
        """
        2-panel plot per categorical column:
        Panel 1 — Bar chart: category counts before imputation
        Panel 2 — Bar chart: category counts after imputation

        Plus, for each numeric column: KDE of mode-category rows vs
        missing-category rows (shows whether missingness is MCAR/MAR).
        """
        imputed_series = df[col].fillna(mode_val)

        # ── Panel: before / after bar charts side by side ────────────
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        fig.suptitle(
            f"Mode Imputation — '{col}'\n"
            f"Missing: {df[col].isnull().sum()} ({df[col].isnull().mean()*100:.1f}%)",
            fontsize=13,
        )

        # Before
        counts_before = df[col].value_counts()
        axes[0].bar(
            counts_before.index.astype(str),
            counts_before.values,
            color="steelblue", edgecolor="white",
        )
        axes[0].set_title("Before Imputation")
        axes[0].set_xlabel(col)
        axes[0].set_ylabel("Count")
        axes[0].tick_params(axis="x", rotation=30)
        axes[0].grid(axis="y", alpha=0.3)

        # After
        counts_after = imputed_series.value_counts()
        axes[1].bar(
            counts_after.index.astype(str),
            counts_after.values,
            color="seagreen", edgecolor="white",
        )
        axes[1].set_title("After Imputation")
        axes[1].set_xlabel(col)
        axes[1].set_ylabel("Count")
        axes[1].tick_params(axis="x", rotation=30)
        axes[1].grid(axis="y", alpha=0.3)

        plt.tight_layout()
        plt.show()

        # ── KDE per numeric column: mode rows vs missing rows ────────
        has_missing = df[col].isnull().any()
        for num_col in num_cols:
            if num_col not in df.columns:
                continue
            mode_rows    = df[df[col] == mode_val][num_col].dropna()
            missing_rows = df[df[col].isnull()][num_col].dropna() if has_missing else pd.Series(dtype=float)

            if len(mode_rows) < 2:
                continue

            fig, ax = plt.subplots(figsize=(10, 4))
            sns.kdeplot(
                mode_rows, ax=ax, fill=True, alpha=0.4,
                color="steelblue", label=f"{num_col} | {col}='{mode_val}'",
            )
            if len(missing_rows) >= 2:
                sns.kdeplot(
                    missing_rows, ax=ax, fill=True, alpha=0.3,
                    color="salmon", linestyle="--",
                    label=f"{num_col} | {col}=NaN",
                )
            ax.set_title(
                f"Distribution of '{num_col}' by '{col}' missingness"
            )
            ax.set_xlabel(num_col)
            ax.set_ylabel("Density")
            ax.legend()
            ax.grid(True, alpha=0.3)
            plt.tight_layout()
            plt.show()

    def _print_summary(self) -> None:
        """Print a one-line verdict per column."""
        if not self.feasibility_:
            return
        print("\n" + "=" * 55)
        print("  MODE IMPUTATION FEASIBILITY SUMMARY")
        print("=" * 55)
        for col, result in self.feasibility_.items():
            verdict = "✔" if result["feasible"] else "✘"
            print(
                f"  {verdict} {col:<20} "
                f"mode='{result['mode_value']}'  "
                f"shift={result['shift_pp']:+.2f} pp  "
                f"missing={result['missing_pct']}%"
            )
        n_risky = sum(1 for r in self.feasibility_.values() if not r["feasible"])
        if n_risky:
            print(
                f"\n  {n_risky} column(s) flagged as risky. "
                "Consider KNN or MICE imputation."
            )
        else:
            print("\n  All columns passed. Mode imputation is appropriate.")


# ---------------------------------------------------------------------------
# Example usage
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    """
    import pandas as pd
    import numpy as np
    from sklearn.model_selection import train_test_split

    np.random.seed(42)
    n = 500
    df = pd.DataFrame({
        'grade':   np.where(np.random.rand(n) < 0.10, np.nan,
                            np.random.choice(['A', 'B', 'C', 'D'], n,
                                             p=[0.5, 0.3, 0.15, 0.05])),
        'dept':    np.where(np.random.rand(n) < 0.05, np.nan,
                            np.random.choice(['HR', 'Eng', 'Sales'], n)),
        'salary':  np.random.normal(50000, 15000, n),
        'age':     np.random.randint(22, 60, n).astype(float),
        'target':  np.random.randint(0, 2, n),
    })

    X = df.drop(columns='target')
    y = df['target']
    X_train, X_test = X[:400], X[400:]

    checker = ModeFeasibilityChecker(shift_threshold=5.0)

    # Fit on train — learns modes, checks feasibility, applies imputation
    X_train_clean = checker.fit_transform(
        X_train,
        cat_columns=['grade', 'dept'],
        num_columns=['salary', 'age'],
        show_plots=True,
    )

    # Transform test — uses training modes, no re-fitting
    X_test_clean = checker.transform(X_test)

    # Inspect results
    print(checker.feasibility_summary)
    print(checker.modes_)
    """
    pass
