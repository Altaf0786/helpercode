import logging
import logging
from abc import ABC, abstractmethod
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

# Setup logging configuration
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")

# Abstract Base Class for Outlier Detection Strategy
class UnivariateOutlierDetectionStrategy(ABC):
    @abstractmethod
    def detect_outliers(self, series: pd.Series) -> pd.Series:
        pass

# Concrete Strategy for Z-Score Based Outlier Detection (Univariate)
class ZScoreOutlierDetection(UnivariateOutlierDetectionStrategy):
    def __init__(self, threshold: float = 3.0):
        self.threshold = threshold

    def detect_outliers(self, series: pd.Series) -> pd.Series:
        name = series.name or "Unknown_Series"
        logging.info(f"Detecting outliers using the Z-score method (threshold={self.threshold}) for {name}.")
        
        std = series.std()
        if std == 0 or pd.isna(std):
            logging.warning(f"Standard deviation is 0 or NaN for {name}. Returning no outliers.")
            return pd.Series([False] * len(series), index=series.index)
            
        z_scores = np.abs((series - series.mean()) / std)
        outliers = z_scores > self.threshold
        return outliers

# Concrete Strategy for IQR Based Outlier Detection (Univariate)
class IQROutlierDetection(UnivariateOutlierDetectionStrategy):
    def __init__(self, multiplier: float = 1.5):
        self.multiplier = multiplier

    def detect_outliers(self, series: pd.Series) -> pd.Series:
        name = series.name or "Unknown_Series"
        logging.info(f"Detecting outliers using the IQR method (multiplier={self.multiplier}) for {name}.")
        
        Q1, Q3 = series.quantile([0.25, 0.75])
        IQR = Q3 - Q1
        if IQR == 0 or pd.isna(IQR):
            logging.warning(f"IQR is 0 or NaN for '{name}'. Returning no outliers.")
            return pd.Series([False] * len(series), index=series.index)
        outliers = (series < (Q1 - self.multiplier * IQR)) | (series > (Q3 + self.multiplier * IQR))
        return outliers

# Context Class for Univariate Outlier Detection and Handling
class UnivariateOutlierDetector:
    def __init__(self, strategy: UnivariateOutlierDetectionStrategy):
        self._strategy = strategy
        self.outlier_handling_methods = {
            "remove": self._remove_outliers,
            "cap": self._winsorize_outliers,
            "winsorize": self._winsorize_outliers,
            "zscore": self._zscore_clip,
            "iqr": self._iqr_clip
        }

    def set_strategy(self, strategy: UnivariateOutlierDetectionStrategy):
        if not isinstance(strategy, UnivariateOutlierDetectionStrategy):
            raise TypeError(
                f"strategy must be a UnivariateOutlierDetectionStrategy, "
                f"got {type(strategy).__name__}."
            )
        logging.info(f"Switching outlier detection strategy to {strategy.__class__.__name__}.")
        self._strategy = strategy

    def detect_outliers(self, series: pd.Series) -> pd.Series:
        return self._strategy.detect_outliers(series)

    def handle_outliers(self, series: pd.Series, method: str = "remove") -> pd.Series:
        name = series.name or "Unknown_Series"
        outliers = self.detect_outliers(series)
        
        count_outliers_before = outliers.sum()
        logging.info(f"Total outliers detected in '{name}' before handling: {count_outliers_before}")

        if count_outliers_before == 0:
            return series.copy()

        if method in self.outlier_handling_methods:
            return self.outlier_handling_methods[method](series, outliers)
        
        raise ValueError(
            f"Unknown method '{method}'. "
            f"Choose from: {list(self.outlier_handling_methods.keys())}."
        )

    def _remove_outliers(self, series: pd.Series, outliers: pd.Series) -> pd.Series:
        return series[~outliers]

    def _winsorize_outliers(self, series: pd.Series, outliers: pd.Series) -> pd.Series:
        return series.clip(lower=series.quantile(0.01), upper=series.quantile(0.99))

    def _zscore_clip(self, series: pd.Series, outliers: pd.Series) -> pd.Series:
        mean, std = series.mean(), series.std()
        return series.clip(lower=mean - 3 * std, upper=mean + 3 * std)

    def _iqr_clip(self, series: pd.Series, outliers: pd.Series) -> pd.Series:
        Q1, Q3 = series.quantile([0.25, 0.75])
        IQR = Q3 - Q1
        return series.clip(lower=Q1 - 1.5 * IQR, upper=Q3 + 1.5 * IQR)

    # --- UPDATED VISUALIZATION METHODS BELOW ---

    def _clean_feature_name(self, name: str) -> str:
        """Helper to format raw column names into readable titles (e.g., 'raw_data' -> 'Raw Data')"""
        return str(name).replace('_', ' ').title()

    def visualize_outliers(self, series: pd.Series):
        raw_name = series.name or "Unknown_Series"
        clean_name = self._clean_feature_name(raw_name)
        logging.info(f"Visualizing outliers for feature: {raw_name}")
        
        fig, ax = plt.subplots(figsize=(8, 4))
        sns.boxplot(x=series, ax=ax)
        
        # Professional naming convention applied here
        ax.set_title(f"Outlier Analysis: {clean_name}", fontsize=14, pad=12)
        ax.set_xlabel(f"{clean_name} Values", fontsize=11)
        
        plt.tight_layout()
        plt.show()
        plt.close(fig)

    def visualize_before_after(self, series_before: pd.Series, series_after: pd.Series):
        raw_name = series_before.name or "Unknown_Series"
        clean_name = self._clean_feature_name(raw_name)
        logging.info(f"Visualizing before and after outlier handling for '{raw_name}'.")
        
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))

        # Before Plot
        sns.boxplot(x=series_before, ax=axes[0], color='lightcoral')
        axes[0].set_title("Before Treatment", fontsize=12, pad=10)
        axes[0].set_xlabel(f"{clean_name} (Original)", fontsize=11)

        # After Plot
        sns.boxplot(x=series_after, ax=axes[1], color='lightgreen')
        axes[1].set_title("After Treatment", fontsize=12, pad=10)
        axes[1].set_xlabel(f"{clean_name} (Cleaned)", fontsize=11)

        # Main Super Title
        plt.suptitle(f"Outlier Treatment Comparison: {clean_name}", fontsize=15, y=1.05)
        
        plt.tight_layout()
        plt.show()
        plt.close(fig)

# Example usage
if __name__ == "__main__":
    # np.random.seed(42)
    # df = pd.DataFrame({
    #     "customer_age_data": np.random.normal(35, 10, 1000),
    #     "transaction_amount_usd": np.random.exponential(100, 1000)
    # })
    #
    # # Inject severe outliers
    # df.loc[0:10, "customer_age_data"] = [120, 130, 140, -10, -20, 150, 160, -30, 170, 180, -40]
    # df.loc[0:10, "transaction_amount_usd"] = [2500, 3000, 3500, 4000, 4500, 5000, 5500, 6000, 6500, 7000, 7500]
    #
    # df_numeric = df.select_dtypes(include=[np.number]).dropna()
    # outlier_detector = UnivariateOutlierDetector(IQROutlierDetection(multiplier=1.5))
    # df_cleaned = df_numeric.copy()
    #
    # for column in df_numeric.columns:
    #     outlier_detector.visualize_outliers(df_numeric[column])
    #     df_cleaned[column] = outlier_detector.handle_outliers(df_numeric[column], method="iqr")
    #     outlier_detector.visualize_before_after(df_numeric[column], df_cleaned[column])
    pass