"""
Multivariate Outlier Detection Module

Strategy pattern implementation for multivariate outlier detection.

Supported algorithms:
- OneClassSVM      : SVM-based novelty/outlier detection
- KNN              : K-Nearest Neighbours distance-based detection
- IsolationForest  : Isolation-based ensemble method
- LOF              : Local Outlier Factor (density-based)
- DBSCAN           : Density-based clustering with outlier identification
"""

import logging
from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.manifold import TSNE
from sklearn.neighbors import LocalOutlierFactor, NearestNeighbors
from sklearn.svm import OneClassSVM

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

class OutlierDetectionStrategy(ABC):
    """
    Interface for all outlier detection strategies.

    Subclasses implement detect() — all input validation is handled here
    in the base class to avoid copy-paste across every strategy.
    """

    @abstractmethod
    def detect(
        self,
        df: pd.DataFrame,
        numerical_columns: List[str],
        **kwargs,
    ) -> pd.DataFrame:
        """
        Detect outliers and return a copy of df with an outlier flag column.

        Parameters
        ----------
        df                : Input DataFrame. Never mutated.
        numerical_columns : Numeric columns to use for detection.
        **kwargs          : Algorithm-specific parameters.

        Returns
        -------
        pd.DataFrame : Copy of df with `get_outlier_column_name()` column added
                       (1 = outlier, 0 = normal).
        """
        pass

    @abstractmethod
    def get_outlier_column_name(self) -> str:
        """Name of the binary outlier flag column added by this strategy."""
        pass

    # ------------------------------------------------------------------
    # Shared validation — called by every concrete detect() method
    # ------------------------------------------------------------------

    def _validate(
        self,
        df: pd.DataFrame,
        numerical_columns: List[str],
    ) -> None:
        """Raise informative errors for common input problems."""
        if not isinstance(df, pd.DataFrame):
            raise TypeError(f"Expected DataFrame, got {type(df).__name__}.")
        if not numerical_columns or not isinstance(numerical_columns, list):
            raise ValueError("numerical_columns must be a non-empty list.")
        missing = set(numerical_columns) - set(df.columns)
        if missing:
            raise ValueError(f"Columns not found in DataFrame: {missing}.")
        if len(df) < 2:
            raise ValueError(
                f"DataFrame must have at least 2 rows, got {len(df)}."
            )

    def _log_result(self, name: str, n_outliers: int, n_total: int) -> None:
        pct = n_outliers / n_total * 100
        logger.info(
            f"{name}: detected {n_outliers} outliers "
            f"({pct:.2f}%) out of {n_total} samples."
        )


# ---------------------------------------------------------------------------
# Strategy 1 — One-Class SVM
# ---------------------------------------------------------------------------

class OneClassSVMStrategy(OutlierDetectionStrategy):
    """
    One-Class SVM outlier detection.

    Parameters passed via **kwargs:
    - nu (float)     : Upper bound on fraction of outliers (default 0.1).
    - kernel (str)   : Kernel type ('rbf', 'linear', etc.).
    - gamma (str|float): Kernel coefficient.
    """

    OUTLIER_COLUMN = "Outlier_SVM"

    def detect(
        self,
        df: pd.DataFrame,
        numerical_columns: List[str],
        **kwargs,
    ) -> pd.DataFrame:
        self._validate(df, numerical_columns)
        result_df = df.copy()
        logger.info(
            f"OneClassSVM: running on {len(df)} samples, "
            f"{len(numerical_columns)} features."
        )
        svm = OneClassSVM(**kwargs)
        predictions = svm.fit_predict(result_df[numerical_columns])
        result_df[self.OUTLIER_COLUMN] = (predictions == -1).astype(int)
        self._log_result("OneClassSVM", int(result_df[self.OUTLIER_COLUMN].sum()), len(df))
        return result_df

    def get_outlier_column_name(self) -> str:
        return self.OUTLIER_COLUMN


# ---------------------------------------------------------------------------
# Strategy 2 — KNN
# ---------------------------------------------------------------------------

class KNNStrategy(OutlierDetectionStrategy):
    """
    K-Nearest Neighbours distance-based outlier detection.

    Computes the average distance to the k nearest neighbours.
    Points above the `percentile` threshold are flagged as outliers.

    Parameters passed via **kwargs:
    - n_neighbors (int): Number of neighbours (default 5).
    - percentile (int) : Distance percentile threshold (default 95).
                         Extracted from kwargs before passing to NearestNeighbors.
    """

    OUTLIER_COLUMN = "Outlier_KNN"

    def detect(
        self,
        df: pd.DataFrame,
        numerical_columns: List[str],
        **kwargs,
    ) -> pd.DataFrame:
        self._validate(df, numerical_columns)
        result_df  = df.copy()
        percentile = kwargs.pop("percentile", 95)

        logger.info(
            f"KNN: running on {len(df)} samples, "
            f"{len(numerical_columns)} features, "
            f"percentile threshold={percentile}."
        )
        knn = NearestNeighbors(**kwargs)
        knn.fit(result_df[numerical_columns])
        distances, _ = knn.kneighbors(result_df[numerical_columns])
        avg_distances = distances.mean(axis=1)
        threshold = np.percentile(avg_distances, percentile)
        result_df[self.OUTLIER_COLUMN] = (avg_distances > threshold).astype(int)
        self._log_result("KNN", int(result_df[self.OUTLIER_COLUMN].sum()), len(df))
        return result_df

    def get_outlier_column_name(self) -> str:
        return self.OUTLIER_COLUMN


# ---------------------------------------------------------------------------
# Strategy 3 — Isolation Forest
# ---------------------------------------------------------------------------

class IsolationForestStrategy(OutlierDetectionStrategy):
    """
    Isolation Forest outlier detection.

    Parameters passed via **kwargs:
    - contamination (float|str): Expected fraction of outliers (default 'auto').
    - n_estimators (int)       : Number of trees (default 100).
    - random_state (int)       : Seed for reproducibility.
    """

    OUTLIER_COLUMN = "Outlier_IF"

    def detect(
        self,
        df: pd.DataFrame,
        numerical_columns: List[str],
        **kwargs,
    ) -> pd.DataFrame:
        self._validate(df, numerical_columns)
        result_df = df.copy()
        logger.info(
            f"IsolationForest: running on {len(df)} samples, "
            f"{len(numerical_columns)} features."
        )
        iso = IsolationForest(**kwargs)
        predictions = iso.fit_predict(result_df[numerical_columns])
        result_df[self.OUTLIER_COLUMN] = (predictions == -1).astype(int)
        self._log_result("IsolationForest", int(result_df[self.OUTLIER_COLUMN].sum()), len(df))
        return result_df

    def get_outlier_column_name(self) -> str:
        return self.OUTLIER_COLUMN


# ---------------------------------------------------------------------------
# Strategy 4 — LOF
# ---------------------------------------------------------------------------

class LOFStrategy(OutlierDetectionStrategy):
    """
    Local Outlier Factor (density-based) outlier detection.

    Parameters passed via **kwargs:
    - n_neighbors (int): Number of neighbours (default 20).
    - metric (str)     : Distance metric.
    """

    OUTLIER_COLUMN = "Outlier_LOF"

    def detect(
        self,
        df: pd.DataFrame,
        numerical_columns: List[str],
        **kwargs,
    ) -> pd.DataFrame:
        self._validate(df, numerical_columns)
        result_df = df.copy()
        logger.info(
            f"LOF: running on {len(df)} samples, "
            f"{len(numerical_columns)} features."
        )
        lof = LocalOutlierFactor(**kwargs)
        predictions = lof.fit_predict(result_df[numerical_columns])
        result_df[self.OUTLIER_COLUMN] = (predictions == -1).astype(int)
        self._log_result("LOF", int(result_df[self.OUTLIER_COLUMN].sum()), len(df))
        return result_df

    def get_outlier_column_name(self) -> str:
        return self.OUTLIER_COLUMN


# ---------------------------------------------------------------------------
# Strategy 5 — DBSCAN
# ---------------------------------------------------------------------------

class DBSCANStrategy(OutlierDetectionStrategy):
    """
    DBSCAN density-based outlier detection.
    Points not assigned to any cluster (label = -1) are outliers.

    Note: Standardize data before using DBSCAN for best results.

    Parameters passed via **kwargs:
    - eps (float)        : Maximum distance between neighbours (default 0.5).
    - min_samples (int)  : Min points to form a core point (default 5).
    """

    OUTLIER_COLUMN = "Outlier_DBSCAN"

    def detect(
        self,
        df: pd.DataFrame,
        numerical_columns: List[str],
        **kwargs,
    ) -> pd.DataFrame:
        self._validate(df, numerical_columns)
        result_df = df.copy()
        logger.info(
            f"DBSCAN: running on {len(df)} samples, "
            f"{len(numerical_columns)} features."
        )
        dbscan = DBSCAN(**kwargs)
        predictions = dbscan.fit_predict(result_df[numerical_columns])
        result_df[self.OUTLIER_COLUMN] = (predictions == -1).astype(int)
        self._log_result("DBSCAN", int(result_df[self.OUTLIER_COLUMN].sum()), len(df))
        return result_df

    def get_outlier_column_name(self) -> str:
        return self.OUTLIER_COLUMN


# ---------------------------------------------------------------------------
# Context Class
# ---------------------------------------------------------------------------

class OutlierDetection:
    """
    Context class for multivariate outlier detection.

    The DataFrame is passed directly to detect_outliers() and handle_outliers()
    so the caller can apply transformations between calls without recreating
    the context object.

    Parameters
    ----------
    strategy          : OutlierDetectionStrategy instance.
    numerical_columns : Numeric columns to use for all detection calls.

    Usage
    -----
    detector = OutlierDetection(IsolationForestStrategy(), num_cols)
    df_out   = detector.detect_outliers(df, contamination=0.05)
    df_clean = detector.handle_outliers(df_out, method='remove')

    detector.set_strategy(LOFStrategy())
    df_lof = detector.detect_outliers(df, n_neighbors=20)
    """

    def __init__(
        self,
        strategy: OutlierDetectionStrategy,
        numerical_columns: List[str],
    ):
        if not isinstance(strategy, OutlierDetectionStrategy):
            raise TypeError(
                "strategy must be an OutlierDetectionStrategy instance."
            )
        if not numerical_columns or not isinstance(numerical_columns, list):
            raise ValueError("numerical_columns must be a non-empty list.")

        self.strategy          = strategy
        self.numerical_columns = numerical_columns
        logger.info(
            f"OutlierDetection initialised with {type(strategy).__name__}."
        )

    def set_strategy(self, strategy: OutlierDetectionStrategy) -> None:
        """Swap the active detection strategy."""
        if not isinstance(strategy, OutlierDetectionStrategy):
            raise TypeError(
                "strategy must be an OutlierDetectionStrategy instance."
            )
        logger.info(f"Strategy switched to {type(strategy).__name__}.")
        self.strategy = strategy

    def detect_outliers(
        self,
        df: pd.DataFrame,
        **kwargs,
    ) -> pd.DataFrame:
        """
        Detect outliers in df using the active strategy.

        Parameters
        ----------
        df      : Input DataFrame. Never mutated.
        **kwargs: Algorithm-specific parameters forwarded to the strategy.

        Returns
        -------
        pd.DataFrame : Copy of df with outlier flag column added.
        """
        logger.info(
            f"detect_outliers: strategy={type(self.strategy).__name__}, "
            f"shape={df.shape}."
        )
        return self.strategy.detect(df, self.numerical_columns, **kwargs)

    def handle_outliers(
        self,
        df: pd.DataFrame,
        method: str = "remove",
        outlier_column: Optional[str] = None,
    ) -> pd.DataFrame:
        """
        Handle detected outliers.

        Parameters
        ----------
        df             : DataFrame with an outlier flag column (1=outlier, 0=normal).
        method         : 'remove' — drop outlier rows (returns fewer rows).
                         'impute' — replace outlier values with column median.
                         'flag'   — add 'Outlier_Flag' column, keep all rows.
        outlier_column : Name of the binary outlier column. If None, uses the
                         active strategy's column name.

        Returns
        -------
        pd.DataFrame : Processed DataFrame.
        """
        if outlier_column is None:
            outlier_column = self.strategy.get_outlier_column_name()

        if outlier_column not in df.columns:
            raise ValueError(
                f"Outlier column '{outlier_column}' not found in DataFrame. "
                "Run detect_outliers() first."
            )

        n_outliers = int(df[outlier_column].sum())
        logger.info(
            f"handle_outliers: method='{method}', "
            f"outliers={n_outliers}, column='{outlier_column}'."
        )

        if method == "remove":
            result = df[df[outlier_column] == 0].copy()
            logger.info(
                f"Removed {n_outliers} rows. "
                f"Remaining: {len(result)} rows."
            )
            return result

        elif method == "impute":
            result = df.copy()
            # Replace each column's outlier values with that column's median
            # computed on non-outlier rows (avoids including outliers in median)
            non_outlier_mask = result[outlier_column] == 0
            for col in self.numerical_columns:
                col_median = result.loc[non_outlier_mask, col].median()
                result.loc[result[outlier_column] == 1, col] = col_median
            logger.info(
                f"Imputed {n_outliers} outlier rows with "
                "per-column non-outlier medians."
            )
            return result

        elif method == "flag":
            result = df.copy()
            result["Outlier_Flag"] = result[outlier_column]
            logger.info(
                f"Flagged {n_outliers} outliers. "
                "All rows retained with 'Outlier_Flag' column."
            )
            return result

        else:
            raise ValueError(
                f"Unknown method '{method}'. "
                "Choose from: 'remove', 'impute', 'flag'."
            )

    # ------------------------------------------------------------------
    # Visualisations
    # ------------------------------------------------------------------

    def visualize_outlier_distributions(
        self,
        df: pd.DataFrame,
        outlier_column: Optional[str] = None,
    ) -> None:
        """
        Bar chart showing normal vs outlier counts for a given outlier column.
        """
        if outlier_column is None:
            outlier_column = self.strategy.get_outlier_column_name()

        if outlier_column not in df.columns:
            raise ValueError(f"Column '{outlier_column}' not found in DataFrame.")

        n_outliers = int(df[outlier_column].sum())
        n_normal   = len(df) - n_outliers
        pct        = n_outliers / len(df) * 100

        fig, ax = plt.subplots(figsize=(7, 5))
        ax.bar(
            ["Normal", "Outlier"],
            [n_normal, n_outliers],
            color=["steelblue", "salmon"],
            edgecolor="white",
        )
        ax.set_xlabel("Class")
        ax.set_ylabel("Count")
        ax.set_title(
            f"{outlier_column} Distribution\n"
            f"Outliers: {n_outliers} ({pct:.2f}%) | Normal: {n_normal}"
        )
        ax.grid(axis="y", alpha=0.3)
        for bar, val in zip(ax.patches, [n_normal, n_outliers]):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + max(n_normal, n_outliers) * 0.01,
                str(val), ha="center", fontsize=10,
            )
        plt.tight_layout()
        plt.show()

        print(f"\n{outlier_column} Statistics:")
        print(f"  Outliers : {n_outliers} ({pct:.2f}%)")
        print(f"  Normal   : {n_normal} ({100 - pct:.2f}%)")

    def visualize_pca_with_colors(
        self,
        df: pd.DataFrame,
        outlier_column: str,
        title: str = "PCA — Outlier Detection",
    ) -> None:
        """
        2-D PCA scatter plot with outliers highlighted in red.
        """
        if outlier_column not in df.columns:
            raise ValueError(f"Column '{outlier_column}' not found.")

        pca        = PCA(n_components=2)
        pca_result = pca.fit_transform(df[self.numerical_columns])

        mask_normal  = df[outlier_column] == 0
        mask_outlier = df[outlier_column] == 1

        fig, ax = plt.subplots(figsize=(8, 7))
        ax.scatter(
            pca_result[mask_normal, 0], pca_result[mask_normal, 1],
            c="steelblue", s=30, alpha=0.6, label="Normal",
            edgecolors="white", linewidths=0.4,
        )
        ax.scatter(
            pca_result[mask_outlier, 0], pca_result[mask_outlier, 1],
            c="salmon", s=50, alpha=0.8, label="Outlier",
            edgecolors="white", linewidths=0.4,
        )
        ax.set_title(title)
        ax.set_xlabel(
            f"PC1 ({pca.explained_variance_ratio_[0]:.1%} variance)"
        )
        ax.set_ylabel(
            f"PC2 ({pca.explained_variance_ratio_[1]:.1%} variance)"
        )
        ax.legend()
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.show()

    def visualize_tsne_with_colors(
        self,
        df: pd.DataFrame,
        outlier_column: str,
        title: str = "t-SNE — Outlier Detection",
        random_state: int = 42,
    ) -> None:
        """
        2-D t-SNE scatter plot with outliers highlighted in red.
        Note: t-SNE is slow on large datasets (> 5 000 rows).
        """
        if outlier_column not in df.columns:
            raise ValueError(f"Column '{outlier_column}' not found.")

        n_samples = len(df)
        if n_samples < 2:
            raise ValueError(
                f"t-SNE requires at least 2 samples, got {n_samples}."
            )
        if n_samples > 5000:
            logger.warning(
                f"t-SNE on {n_samples} samples will be very slow. "
                "Consider subsampling to <= 5000 rows."
            )
        if n_samples > 10000:
            raise ValueError(
                f"t-SNE on {n_samples} samples is prohibitively slow. "
                "Subsample to <= 10000 rows first."
            )

        # perplexity must be < n_samples
        perplexity = min(30, max(1, n_samples - 1))

        logger.info(
            f"t-SNE: fitting on {n_samples} samples "
            f"(perplexity={perplexity}) — this may take a moment."
        )
        tsne = TSNE(
            n_components=2,
            random_state=random_state,
            perplexity=perplexity,
            verbose=0,
        )
        tsne_result = tsne.fit_transform(df[self.numerical_columns])

        mask_normal  = df[outlier_column] == 0
        mask_outlier = df[outlier_column] == 1

        fig, ax = plt.subplots(figsize=(8, 7))
        ax.scatter(
            tsne_result[mask_normal, 0], tsne_result[mask_normal, 1],
            c="steelblue", s=30, alpha=0.6, label="Normal",
            edgecolors="white", linewidths=0.4,
        )
        ax.scatter(
            tsne_result[mask_outlier, 0], tsne_result[mask_outlier, 1],
            c="salmon", s=50, alpha=0.8, label="Outlier",
            edgecolors="white", linewidths=0.4,
        )
        ax.set_title(title)
        ax.set_xlabel("t-SNE Dimension 1")
        ax.set_ylabel("t-SNE Dimension 2")
        ax.legend()
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.show()


# ---------------------------------------------------------------------------
# Example usage
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    """
    from sklearn.datasets import load_iris
    from sklearn.preprocessing import StandardScaler
    import pandas as pd

    iris = load_iris()
    df   = pd.DataFrame(iris.data, columns=iris.feature_names)
    num_cols = iris.feature_names

    detector = OutlierDetection(IsolationForestStrategy(), num_cols)

    # Detect
    df_out = detector.detect_outliers(df, contamination=0.05, random_state=42)
    detector.visualize_outlier_distributions(df_out)
    detector.visualize_pca_with_colors(df_out, "Outlier_IF", "PCA — Isolation Forest")

    # Handle
    df_clean = detector.handle_outliers(df_out, method='remove')
    print(f"Rows after removal: {len(df_clean)}")

    # Swap strategy
    detector.set_strategy(LOFStrategy())
    df_lof = detector.detect_outliers(df, n_neighbors=20)
    detector.visualize_tsne_with_colors(df_lof, "Outlier_LOF", "t-SNE — LOF")
    """
    pass
