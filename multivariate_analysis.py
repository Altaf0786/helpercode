import logging
from abc import ABC, abstractmethod
from typing import List, Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.feature_selection import mutual_info_classif, mutual_info_regression
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import LabelEncoder, StandardScaler

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)


# ---------------------------------------------------------------------------
# Abstract Base Class
# ---------------------------------------------------------------------------

class MultivariateAnalysisTemplate(ABC):
    """
    Template for multivariate analysis.

    analyze() runs all (or selected) methods in sequence.
    Each method can also be called independently.

    Available methods
    -----------------
    correlation_heatmap, pairplot, pca, multivariate_regression,
    clustering, feature_importances
    """

    _METHODS = [
        "correlation_heatmap",
        "pairplot",
        "pca",
        "multivariate_regression",
        "clustering",
        "feature_importances",
    ]

    def analyze(
        self,
        df: pd.DataFrame,
        target_column: str,
        methods: Optional[List[str]] = None,
        **kwargs,
    ) -> None:
        """
        Run multivariate analysis methods.

        Parameters
        ----------
        df            : Input DataFrame.
        target_column : Name of the target column.
        methods       : List of method names to run. None = all methods.
        **kwargs      : Extra keyword args forwarded to each method.
        """
        if target_column not in df.columns:
            raise ValueError(
                f"Target column '{target_column}' not found in DataFrame."
            )

        method_map = {
            "correlation_heatmap":      self.generate_correlation_heatmap,
            "pairplot":                 self.generate_pairplot,
            "pca":                      self.perform_pca,
            "multivariate_regression":  self.perform_multivariate_regression,
            "clustering":               self.perform_clustering,
            "feature_importances":      self.plot_feature_importances,
        }

        selected = methods if methods is not None else list(method_map.keys())

        for method in selected:
            if method not in method_map:
                logging.warning(
                    f"Unknown method '{method}'. "
                    f"Available: {list(method_map.keys())}. Skipping."
                )
                continue
            logging.info(f"Running method: '{method}'.")
            method_map[method](df, target_column, **kwargs)

    @abstractmethod
    def generate_correlation_heatmap(
        self, df: pd.DataFrame, target_column: str, **kwargs
    ) -> None:
        pass

    @abstractmethod
    def generate_pairplot(
        self, df: pd.DataFrame, target_column: str, **kwargs
    ) -> None:
        pass

    @abstractmethod
    def perform_pca(
        self, df: pd.DataFrame, target_column: str, **kwargs
    ) -> None:
        pass

    @abstractmethod
    def perform_multivariate_regression(
        self, df: pd.DataFrame, target_column: str, **kwargs
    ) -> None:
        pass

    @abstractmethod
    def perform_clustering(
        self, df: pd.DataFrame, target_column: str, **kwargs
    ) -> None:
        pass

    @abstractmethod
    def plot_feature_importances(
        self, df: pd.DataFrame, target_column: str, **kwargs
    ) -> None:
        pass


# ---------------------------------------------------------------------------
# Concrete Implementation
# ---------------------------------------------------------------------------

class GeneralizedMultivariateAnalysis(MultivariateAnalysisTemplate):
    """
    Full multivariate analysis: correlation, pairplot, PCA, regression,
    clustering, and mutual-information feature importances.
    """

    # ------------------------------------------------------------------
    # 1. Correlation Heatmap
    # ------------------------------------------------------------------

    def generate_correlation_heatmap(
        self,
        df: pd.DataFrame,
        target_column: str,
        **kwargs,
    ) -> None:
        """
        Heatmap of Pearson correlations for all numeric columns.
        numeric_only=True prevents FutureWarning / TypeError in pandas ≥2.
        """
        logging.info("GeneralizedMultivariateAnalysis: correlation heatmap.")
        num_df = df.select_dtypes(include=[np.number])

        if num_df.empty:
            logging.warning("No numeric columns found — skipping correlation heatmap.")
            return

        corr = num_df.corr(numeric_only=True)
        n    = len(corr)
        fig, ax = plt.subplots(figsize=(max(8, n * 0.8), max(6, n * 0.7)))
        sns.heatmap(
            corr, annot=True, fmt=".2f", cmap="coolwarm",
            linewidths=0.5, ax=ax,
        )
        ax.set_title("Correlation Heatmap")
        plt.tight_layout()
        plt.show()

    # ------------------------------------------------------------------
    # 2. Pairplot
    # ------------------------------------------------------------------

    def generate_pairplot(
        self,
        df: pd.DataFrame,
        target_column: str,
        max_cols: int = 6,
        **kwargs,
    ) -> None:
        """
        Pairplot of numeric columns.
        Limits to `max_cols` columns to avoid unusable plots on wide DataFrames.

        Parameters
        ----------
        max_cols : Max number of columns to include (default 6).
        """
        logging.info("GeneralizedMultivariateAnalysis: pairplot.")
        num_cols = df.select_dtypes(include=[np.number]).columns.tolist()

        if not num_cols:
            logging.warning("No numeric columns — skipping pairplot.")
            return

        # Ensure target is included
        plot_cols = list(
            dict.fromkeys(
                [target_column] + [c for c in num_cols if c != target_column]
            )
        )[:max_cols]

        hue = target_column if df[target_column].nunique() <= 10 else None
        g   = sns.pairplot(df[plot_cols], hue=hue, diag_kind="kde", plot_kws={"alpha": 0.5})
        g.figure.suptitle(
            f"Pairplot — {len(plot_cols)} features"
            + (f" (hue={hue})" if hue else ""),
            y=1.02,
        )
        plt.show()

    # ------------------------------------------------------------------
    # 3. PCA
    # ------------------------------------------------------------------

    def perform_pca(
        self,
        df: pd.DataFrame,
        target_column: str,
        n_components: int = 2,
        **kwargs,
    ) -> None:
        """
        Standardise numeric features, run PCA, and produce:
        - 2-D scatter plot of PC1 vs PC2
        - Explained variance bar chart

        Parameters
        ----------
        n_components : Number of PCA components (default 2).
        """
        logging.info(
            f"GeneralizedMultivariateAnalysis: PCA "
            f"(n_components={n_components})."
        )
        num_features = (
            df.drop(columns=[target_column])
            .select_dtypes(include=[np.number])
        )

        if num_features.shape[1] < 2:
            logging.warning("Need at least 2 numeric features for PCA — skipping.")
            return

        n_components = min(n_components, num_features.shape[1])

        scaler     = StandardScaler()
        scaled     = scaler.fit_transform(num_features)
        pca        = PCA(n_components=n_components)
        pca_result = pca.fit_transform(scaled)

        # ── 2-D scatter ──────────────────────────────────────────────
        target_vals = df[target_column]
        n_unique    = target_vals.nunique()

        fig, ax = plt.subplots(figsize=(9, 6))
        if pd.api.types.is_numeric_dtype(target_vals) and n_unique > 10:
            sc = ax.scatter(
                pca_result[:, 0], pca_result[:, 1],
                c=target_vals, cmap="viridis",
                alpha=0.6, edgecolors="white", linewidths=0.4, s=40,
            )
            plt.colorbar(sc, ax=ax, label=target_column)
        else:
            # Categorical / low-cardinality target — colour by class
            for label in target_vals.unique():
                mask = target_vals == label
                ax.scatter(
                    pca_result[mask, 0], pca_result[mask, 1],
                    alpha=0.6, edgecolors="white", linewidths=0.4,
                    s=40, label=str(label),
                )
            ax.legend(title=target_column, fontsize=9)
        ax.set_xlabel(
            f"PC1 ({pca.explained_variance_ratio_[0]:.1%} variance)"
        )
        ax.set_ylabel(
            f"PC2 ({pca.explained_variance_ratio_[1]:.1%} variance)"
        )
        ax.set_title("PCA — First Two Principal Components")
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.show()

        # ── Explained variance bar chart ─────────────────────────────
        fig, ax = plt.subplots(figsize=(max(6, n_components * 0.8), 4))
        labels = [f"PC{i+1}" for i in range(n_components)]
        ax.bar(
            labels, pca.explained_variance_ratio_ * 100,
            color="steelblue", edgecolor="white",
        )
        ax.plot(
            labels,
            np.cumsum(pca.explained_variance_ratio_) * 100,
            marker="o", color="salmon", linewidth=2, label="Cumulative",
        )
        ax.set_xlabel("Principal Component")
        ax.set_ylabel("Explained Variance (%)")
        ax.set_title("PCA — Explained Variance per Component")
        ax.legend()
        ax.grid(axis="y", alpha=0.3)
        plt.tight_layout()
        plt.show()

        total = pca.explained_variance_ratio_.sum() * 100
        logging.info(
            f"PCA: {n_components} components explain {total:.1f}% of variance."
        )

    # ------------------------------------------------------------------
    # 4. Multivariate Regression
    # ------------------------------------------------------------------

    def perform_multivariate_regression(
        self,
        df: pd.DataFrame,
        target_column: str,
        **kwargs,
    ) -> None:
        """
        Fit a LinearRegression and plot coefficient magnitudes.
        Only numeric feature columns are used.
        """
        logging.info(
            "GeneralizedMultivariateAnalysis: multivariate regression."
        )
        num_features = (
            df.drop(columns=[target_column])
            .select_dtypes(include=[np.number])
        )
        target = df[target_column]

        if not pd.api.types.is_numeric_dtype(target):
            logging.warning(
                f"Target '{target_column}' is not numeric — skipping regression."
            )
            return

        if num_features.empty:
            logging.warning("No numeric features — skipping regression.")
            return

        model = LinearRegression()
        model.fit(num_features, target)

        coef_df = (
            pd.DataFrame({
                "Feature":     num_features.columns,
                "Coefficient": model.coef_,
            })
            .sort_values("Coefficient", key=abs, ascending=True)
        )

        fig, ax = plt.subplots(
            figsize=(9, max(4, len(coef_df) * 0.45))
        )
        colors = ["salmon" if c < 0 else "steelblue" for c in coef_df["Coefficient"]]
        ax.barh(
            coef_df["Feature"], coef_df["Coefficient"],
            color=colors, edgecolor="white",
        )
        ax.axvline(0, color="black", linewidth=0.8, linestyle="--")
        ax.set_xlabel("Coefficient Value")
        ax.set_title(
            f"Multivariate Regression Coefficients\n"
            f"(target: {target_column}, R²={model.score(num_features, target):.3f})"
        )
        ax.grid(axis="x", alpha=0.3)
        plt.tight_layout()
        plt.show()

    # ------------------------------------------------------------------
    # 5. Clustering
    # ------------------------------------------------------------------

    def perform_clustering(
        self,
        df: pd.DataFrame,
        target_column: str,
        n_clusters: int = 3,
        **kwargs,
    ) -> None:
        """
        K-Means clustering on numeric features.
        Cluster labels are shown as hue on a scatter plot of the
        first numeric feature vs the target.

        Input DataFrame is NEVER mutated — cluster labels go into a copy.

        Parameters
        ----------
        n_clusters : Number of K-Means clusters (default 3).
        """
        logging.info(
            f"GeneralizedMultivariateAnalysis: K-Means clustering "
            f"(n_clusters={n_clusters})."
        )
        num_features = (
            df.drop(columns=[target_column])
            .select_dtypes(include=[np.number])
        )

        if num_features.empty:
            logging.warning("No numeric features — skipping clustering.")
            return

        # n_init='auto' suppresses sklearn FutureWarning (≥1.2)
        kmeans    = KMeans(n_clusters=n_clusters, n_init="auto", random_state=42)
        df_plot   = df.copy()                        # never mutate the input
        df_plot["Cluster"] = kmeans.fit_predict(num_features).astype(str)

        x_col = num_features.columns[0]

        fig, ax = plt.subplots(figsize=(9, 6))
        sns.scatterplot(
            data=df_plot, x=x_col, y=target_column,
            hue="Cluster", palette="Set2", s=60, alpha=0.8, ax=ax,
        )
        ax.set_title(
            f"K-Means Clustering (k={n_clusters})\n"
            f"x={x_col}, y={target_column}"
        )
        ax.set_xlabel(x_col)
        ax.set_ylabel(target_column)
        ax.legend(title="Cluster")
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.show()

    # ------------------------------------------------------------------
    # 6. Feature Importances (Mutual Information)
    # ------------------------------------------------------------------

    def plot_feature_importances(
        self,
        df: pd.DataFrame,
        target_column: str,
        top_n: int = 20,
        **kwargs,
    ) -> None:
        """
        Mutual information between each numeric feature and the target.

        Uses mutual_info_regression for numeric targets,
        mutual_info_classif for categorical/binary targets.

        Parameters
        ----------
        top_n : Show only the top N features (default 20).
        """
        logging.info(
            "GeneralizedMultivariateAnalysis: feature importances (mutual info)."
        )
        num_features = (
            df.drop(columns=[target_column])
            .select_dtypes(include=[np.number])
        )

        if num_features.empty:
            logging.warning("No numeric features — skipping feature importances.")
            return

        target = df[target_column]

        # Choose MI function based on target dtype
        if pd.api.types.is_numeric_dtype(target) and target.nunique() > 10:
            mi_func = mutual_info_regression
            mi_label = "Mutual Information (regression)"
        else:
            # Encode categorical target if needed
            if not pd.api.types.is_numeric_dtype(target):
                le     = LabelEncoder()
                target = pd.Series(
                    le.fit_transform(target), index=target.index
                )
            mi_func  = mutual_info_classif
            mi_label = "Mutual Information (classification)"

        importances = mi_func(num_features, target, random_state=42)
        imp_df = (
            pd.DataFrame({
                "Feature":    num_features.columns,
                "Importance": importances,
            })
            .sort_values("Importance", ascending=False)
            .head(top_n)
            .sort_values("Importance", ascending=True)  # ascending for barh
        )

        fig, ax = plt.subplots(
            figsize=(9, max(4, len(imp_df) * 0.45))
        )
        ax.barh(
            imp_df["Feature"], imp_df["Importance"],
            color="steelblue", edgecolor="white",
        )
        ax.set_xlabel(mi_label)
        ax.set_title(
            f"Feature Importances — top {min(top_n, len(imp_df))} features\n"
            f"(target: {target_column})"
        )
        ax.grid(axis="x", alpha=0.3)
        plt.tight_layout()
        plt.show()


# ---------------------------------------------------------------------------
# Example usage
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    """
    import pandas as pd
    import seaborn as sns

    df = sns.load_dataset("tips")

    analyser = GeneralizedMultivariateAnalysis()

    # Run all methods
    analyser.analyze(df, target_column="tip")

    # Run selected methods only
    analyser.analyze(
        df, target_column="tip",
        methods=["correlation_heatmap", "pca", "feature_importances"],
    )

    # Individual method calls
    analyser.perform_clustering(df, target_column="tip", n_clusters=4)
    analyser.perform_pca(df, target_column="tip", n_components=4)
    """
    pass
