"""
Multivariate Outlier Detection Module

This module provides a comprehensive collection of outlier detection algorithms
using the Strategy pattern for flexible method selection and execution.

Supported Algorithms:
- One-Class SVM: Support Vector Machine-based detection
- KNN: K-Nearest Neighbors distance-based detection
- Isolation Forest: Isolation-based ensemble method
- LOF: Local Outlier Factor (density-based)
- DBSCAN: Density-based clustering with outlier identification

Usage:
    from multi_outlier import OutlierDetection, KNNStrategy
    detector = OutlierDetection(KNNStrategy(), df, numerical_columns)
    result_df = detector.detect_outliers(n_neighbors=5)
    cleaned_df = detector.handle_outliers(method='remove', outlier_column='Outlier_KNN')
"""

import logging
from abc import ABC, abstractmethod
from typing import List, Dict, Any, Tuple
import pandas as pd
import numpy as np
from sklearn.svm import OneClassSVM
from sklearn.neighbors import NearestNeighbors
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.cluster import DBSCAN
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE

logger = logging.getLogger(__name__)


# Outlier Detection Strategy Interface
class OutlierDetectionStrategy(ABC):
    """Abstract base class for outlier detection strategies."""
    
    @abstractmethod
    def detect(self, df: pd.DataFrame, numerical_columns: List[str], **kwargs) -> pd.DataFrame:
        """
        Detect outliers in the DataFrame.
        
        Args:
            df: Input DataFrame
            numerical_columns: List of numeric column names
            **kwargs: Strategy-specific parameters
            
        Returns:
            DataFrame with outlier detection column added
        """
        pass
    
    @abstractmethod
    def get_outlier_column_name(self) -> str:
        """Get the name of the outlier column added by this strategy."""
        pass

# One-Class SVM Strategy
class OneClassSVMStrategy(OutlierDetectionStrategy):
    """One-Class SVM strategy for outlier detection."""
    
    OUTLIER_COLUMN = 'Outlier_SVM'
    
    def detect(self, df: pd.DataFrame, numerical_columns: List[str], **kwargs) -> pd.DataFrame:
        """
        Detect outliers using One-Class SVM algorithm.
        
        Args:
            df: Input DataFrame
            numerical_columns: List of numeric column names
            **kwargs: OneClassSVM parameters (nu, kernel, gamma, etc.)
            
        Returns:
            DataFrame with 'Outlier_SVM' binary column added
            
        Raises:
            TypeError: If df is not a DataFrame
            ValueError: If numerical_columns invalid or empty
        """
        try:
            if not isinstance(df, pd.DataFrame):
                raise TypeError(f"Expected DataFrame, got {type(df)}")
            
            if not numerical_columns or not isinstance(numerical_columns, list):
                raise ValueError("numerical_columns must be non-empty list")
            
            if not all(col in df.columns for col in numerical_columns):
                missing = set(numerical_columns) - set(df.columns)
                raise ValueError(f"Columns not found: {missing}")
            
            if len(df) < 2:
                raise ValueError(f"DataFrame must have at least 2 rows, got {len(df)}")
            
            result_df = df.copy()
            logger.debug(f"Starting OneClassSVM on {len(df)} samples, {len(numerical_columns)} features")
            
            svm = OneClassSVM(**kwargs)
            predictions = svm.fit_predict(result_df[numerical_columns])
            result_df[self.OUTLIER_COLUMN] = (predictions == -1).astype(int)
            
            outlier_count = result_df[self.OUTLIER_COLUMN].sum()
            outlier_pct = (outlier_count / len(df)) * 100
            logger.info(f"OneClassSVM: Detected {outlier_count} outliers ({outlier_pct:.2f}%)")
            
            return result_df
        except Exception as e:
            logger.error(f"OneClassSVM detection failed: {str(e)}")
            raise
    
    def get_outlier_column_name(self) -> str:
        """Get the outlier column name."""
        return self.OUTLIER_COLUMN

# KNN Strategy
class KNNStrategy(OutlierDetectionStrategy):
    """K-Nearest Neighbors strategy for outlier detection."""
    
    OUTLIER_COLUMN = 'Outlier_KNN'
    
    def detect(self, df: pd.DataFrame, numerical_columns: List[str], **kwargs) -> pd.DataFrame:
        """
        Detect outliers using K-Nearest Neighbors distance-based method.
        
        Args:
            df: Input DataFrame
            numerical_columns: List of numeric column names
            **kwargs: NearestNeighbors parameters (n_neighbors, metric, etc.)
                     Can also include 'percentile' (default: 95) for threshold
            
        Returns:
            DataFrame with 'Outlier_KNN' binary column added
            
        Raises:
            TypeError: If df is not a DataFrame
            ValueError: If numerical_columns invalid or empty
        """
        try:
            if not isinstance(df, pd.DataFrame):
                raise TypeError(f"Expected DataFrame, got {type(df)}")
            
            if not numerical_columns or not isinstance(numerical_columns, list):
                raise ValueError("numerical_columns must be non-empty list")
            
            if not all(col in df.columns for col in numerical_columns):
                missing = set(numerical_columns) - set(df.columns)
                raise ValueError(f"Columns not found: {missing}")
            
            if len(df) < 2:
                raise ValueError(f"DataFrame must have at least 2 rows, got {len(df)}")
            
            result_df = df.copy()
            percentile = kwargs.pop('percentile', 95)
            
            logger.debug(f"Starting KNN on {len(df)} samples, {len(numerical_columns)} features")
            
            knn = NearestNeighbors(**kwargs)
            knn.fit(result_df[numerical_columns])
            distances, indices = knn.kneighbors(result_df[numerical_columns])
            avg_distances = distances.mean(axis=1)
            threshold = np.percentile(avg_distances, percentile)
            result_df[self.OUTLIER_COLUMN] = (avg_distances > threshold).astype(int)
            
            outlier_count = result_df[self.OUTLIER_COLUMN].sum()
            outlier_pct = (outlier_count / len(df)) * 100
            logger.info(f"KNN: Detected {outlier_count} outliers ({outlier_pct:.2f}%) at {percentile}th percentile")
            
            return result_df
        except Exception as e:
            logger.error(f"KNN detection failed: {str(e)}")
            raise
    
    def get_outlier_column_name(self) -> str:
        """Get the outlier column name."""
        return self.OUTLIER_COLUMN

# Isolation Forest Strategy
class IsolationForestStrategy(OutlierDetectionStrategy):
    """Isolation Forest strategy for outlier detection."""
    
    OUTLIER_COLUMN = 'Outlier_IF'
    
    def detect(self, df: pd.DataFrame, numerical_columns: List[str], **kwargs) -> pd.DataFrame:
        """
        Detect outliers using Isolation Forest algorithm.
        
        Args:
            df: Input DataFrame
            numerical_columns: List of numeric column names
            **kwargs: IsolationForest parameters (contamination, n_estimators, etc.)
            
        Returns:
            DataFrame with 'Outlier_IF' binary column added
            
        Raises:
            TypeError: If df is not a DataFrame
            ValueError: If numerical_columns invalid or empty
        """
        try:
            if not isinstance(df, pd.DataFrame):
                raise TypeError(f"Expected DataFrame, got {type(df)}")
            
            if not numerical_columns or not isinstance(numerical_columns, list):
                raise ValueError("numerical_columns must be non-empty list")
            
            if not all(col in df.columns for col in numerical_columns):
                missing = set(numerical_columns) - set(df.columns)
                raise ValueError(f"Columns not found: {missing}")
            
            if len(df) < 2:
                raise ValueError(f"DataFrame must have at least 2 rows, got {len(df)}")
            
            result_df = df.copy()
            logger.debug(f"Starting IsolationForest on {len(df)} samples, {len(numerical_columns)} features")
            
            iso_forest = IsolationForest(**kwargs)
            predictions = iso_forest.fit_predict(result_df[numerical_columns])
            result_df[self.OUTLIER_COLUMN] = (predictions == -1).astype(int)
            
            outlier_count = result_df[self.OUTLIER_COLUMN].sum()
            outlier_pct = (outlier_count / len(df)) * 100
            logger.info(f"IsolationForest: Detected {outlier_count} outliers ({outlier_pct:.2f}%)")
            
            return result_df
        except Exception as e:
            logger.error(f"IsolationForest detection failed: {str(e)}")
            raise
    
    def get_outlier_column_name(self) -> str:
        """Get the outlier column name."""
        return self.OUTLIER_COLUMN

# LOF Strategy
class LOFStrategy(OutlierDetectionStrategy):
    """Local Outlier Factor strategy for density-based outlier detection."""
    
    OUTLIER_COLUMN = 'Outlier_LOF'
    
    def detect(self, df: pd.DataFrame, numerical_columns: List[str], **kwargs) -> pd.DataFrame:
        """
        Detect outliers using Local Outlier Factor (density-based).
        
        Args:
            df: Input DataFrame
            numerical_columns: List of numeric column names
            **kwargs: LocalOutlierFactor parameters (n_neighbors, metric, etc.)
            
        Returns:
            DataFrame with 'Outlier_LOF' binary column added
            
        Raises:
            TypeError: If df is not a DataFrame
            ValueError: If numerical_columns invalid or empty
        """
        try:
            if not isinstance(df, pd.DataFrame):
                raise TypeError(f"Expected DataFrame, got {type(df)}")
            
            if not numerical_columns or not isinstance(numerical_columns, list):
                raise ValueError("numerical_columns must be non-empty list")
            
            if not all(col in df.columns for col in numerical_columns):
                missing = set(numerical_columns) - set(df.columns)
                raise ValueError(f"Columns not found: {missing}")
            
            if len(df) < 2:
                raise ValueError(f"DataFrame must have at least 2 rows, got {len(df)}")
            
            result_df = df.copy()
            logger.debug(f"Starting LOF on {len(df)} samples, {len(numerical_columns)} features")
            
            lof = LocalOutlierFactor(**kwargs)
            predictions = lof.fit_predict(result_df[numerical_columns])
            result_df[self.OUTLIER_COLUMN] = (predictions == -1).astype(int)
            
            outlier_count = result_df[self.OUTLIER_COLUMN].sum()
            outlier_pct = (outlier_count / len(df)) * 100
            logger.info(f"LOF: Detected {outlier_count} outliers ({outlier_pct:.2f}%)")
            
            return result_df
        except Exception as e:
            logger.error(f"LOF detection failed: {str(e)}")
            raise
    
    def get_outlier_column_name(self) -> str:
        """Get the outlier column name."""
        return self.OUTLIER_COLUMN

# DBSCAN Strategy
class DBSCANStrategy(OutlierDetectionStrategy):
    """DBSCAN clustering strategy for density-based outlier detection."""
    
    OUTLIER_COLUMN = 'Outlier_DBSCAN'
    
    def detect(self, df: pd.DataFrame, numerical_columns: List[str], **kwargs) -> pd.DataFrame:
        """
        Detect outliers using DBSCAN (Density-Based Spatial Clustering).
        
        Note: Consider standardizing data before using DBSCAN via StandardScaler.
        
        Args:
            df: Input DataFrame (should be standardized for best results)
            numerical_columns: List of numeric column names
            **kwargs: DBSCAN parameters (eps, min_samples, metric, etc.)
            
        Returns:
            DataFrame with 'Outlier_DBSCAN' binary column added
            
        Raises:
            TypeError: If df is not a DataFrame
            ValueError: If numerical_columns invalid or empty
        """
        try:
            if not isinstance(df, pd.DataFrame):
                raise TypeError(f"Expected DataFrame, got {type(df)}")
            
            if not numerical_columns or not isinstance(numerical_columns, list):
                raise ValueError("numerical_columns must be non-empty list")
            
            if not all(col in df.columns for col in numerical_columns):
                missing = set(numerical_columns) - set(df.columns)
                raise ValueError(f"Columns not found: {missing}")
            
            if len(df) < 2:
                raise ValueError(f"DataFrame must have at least 2 rows, got {len(df)}")
            
            result_df = df.copy()
            logger.debug(f"Starting DBSCAN on {len(df)} samples, {len(numerical_columns)} features")
            
            dbscan = DBSCAN(**kwargs)
            predictions = dbscan.fit_predict(result_df[numerical_columns])
            result_df[self.OUTLIER_COLUMN] = (predictions == -1).astype(int)
            
            outlier_count = result_df[self.OUTLIER_COLUMN].sum()
            outlier_pct = (outlier_count / len(df)) * 100
            logger.info(f"DBSCAN: Detected {outlier_count} outliers ({outlier_pct:.2f}%)")
            
            return result_df
        except Exception as e:
            logger.error(f"DBSCAN detection failed: {str(e)}")
            raise
    
    def get_outlier_column_name(self) -> str:
        """Get the outlier column name."""
        return self.OUTLIER_COLUMN


# Outlier Detection Context Class
class OutlierDetection:
    """Context class for managing outlier detection strategies."""
    
    def __init__(self, strategy: OutlierDetectionStrategy, df: pd.DataFrame, 
                 numerical_columns: List[str]):
        """
        Initialize outlier detector with strategy.
        
        Args:
            strategy: OutlierDetectionStrategy instance
            df: Input DataFrame
            numerical_columns: List of numeric column names
            
        Raises:
            TypeError: If strategy is not OutlierDetectionStrategy or df is not DataFrame
            ValueError: If numerical_columns invalid
        """
        try:
            if not isinstance(strategy, OutlierDetectionStrategy):
                raise TypeError("Strategy must be an instance of OutlierDetectionStrategy")
            
            if not isinstance(df, pd.DataFrame):
                raise TypeError("df must be a pandas DataFrame")
            
            if not numerical_columns or not isinstance(numerical_columns, list):
                raise ValueError("numerical_columns must be non-empty list")
            
            if not all(col in df.columns for col in numerical_columns):
                missing = set(numerical_columns) - set(df.columns)
                raise ValueError(f"Columns not found: {missing}")
            
            self.strategy = strategy
            self.df = df.copy()
            self.numerical_columns = numerical_columns
            logger.debug(f"OutlierDetection initialized with {strategy.__class__.__name__}")
        except Exception as e:
            logger.error(f"Initialization failed: {str(e)}")
            raise

    def set_strategy(self, strategy: OutlierDetectionStrategy) -> None:
        """
        Switch to a different detection strategy.
        
        Args:
            strategy: OutlierDetectionStrategy instance
            
        Raises:
            TypeError: If strategy is not OutlierDetectionStrategy
        """
        try:
            if not isinstance(strategy, OutlierDetectionStrategy):
                raise TypeError("Strategy must be an instance of OutlierDetectionStrategy")
            
            self.strategy = strategy
            logger.debug(f"Strategy switched to: {strategy.__class__.__name__}")
        except Exception as e:
            logger.error(f"Strategy switch failed: {str(e)}")
            raise

    def detect_outliers(self, **kwargs) -> pd.DataFrame:
        """
        Detect outliers using the current strategy.
        
        Args:
            **kwargs: Strategy-specific parameters
            
        Returns:
            DataFrame with outlier detection column added
        """
        try:
            return self.strategy.detect(self.df, self.numerical_columns, **kwargs)
        except Exception as e:
            logger.error(f"Outlier detection failed: {str(e)}")
            raise

    def handle_outliers(self, df: pd.DataFrame, method: str = 'remove', 
                        outlier_column: str = None) -> pd.DataFrame:
        """
        Handle detected outliers using specified method.
        
        Args:
            df: DataFrame with outlier column
            method: 'remove' (delete outlier rows), 'impute' (replace with median),
                   or 'flag' (mark but keep all rows)
            outlier_column: Name of outlier column (binary 0/1)
            
        Returns:
            Processed DataFrame
            
        Raises:
            ValueError: If method invalid or outlier_column not found
        """
        try:
            if outlier_column not in df.columns:
                raise ValueError(f"Outlier column '{outlier_column}' not found in DataFrame")
            
            if method == 'remove':
                logger.info(f"Removing {df[outlier_column].sum()} outlier rows")
                result = df[df[outlier_column] == 0].copy()
                logger.info(f"Result: {len(result)} rows after removal")
                return result
            
            elif method == 'impute':
                logger.info(f"Imputing {df[outlier_column].sum()} outlier values")
                result = df.copy()
                median_values = result[self.numerical_columns].median()
                result.loc[result[outlier_column] == 1, self.numerical_columns] = median_values
                logger.info(f"Outlier values replaced with median")
                return result
            
            elif method == 'flag':
                logger.info(f"Flagging {df[outlier_column].sum()} outliers (keeping all rows)")
                result = df.copy()
                result['Outlier_Flag'] = result[outlier_column]
                return result
            
            else:
                raise ValueError(f"Unknown method: {method}. Use 'remove', 'impute', or 'flag'")
        except Exception as e:
            logger.error(f"Handle outliers failed: {str(e)}")
            raise

    def visualize_outlier_distributions(self, df: pd.DataFrame, 
                                       outlier_column: str = None) -> None:
        """
        Visualize outlier distribution as bar chart.
        
        Args:
            df: DataFrame with outlier column
            outlier_column: Name of outlier column (if None, uses strategy's column)
        """
        try:
            if outlier_column is None:
                outlier_column = self.strategy.get_outlier_column_name()
            
            if outlier_column not in df.columns:
                raise ValueError(f"Outlier column '{outlier_column}' not found")
            
            logger.debug(f"Visualizing distribution for {outlier_column}")
            
            plt.figure(figsize=(10, 6))
            value_counts = df[outlier_column].value_counts().sort_index()
            value_counts.plot(kind='bar', color=['lightblue', 'salmon'], edgecolor='black')
            plt.xlabel('Outlier Class')
            plt.ylabel('Count')
            plt.title(f'{outlier_column} Distribution')
            plt.xticks([0, 1], ['Normal', 'Outlier'], rotation=0)
            plt.tight_layout()
            plt.show()
            
            # Print statistics
            outlier_count = df[outlier_column].sum()
            normal_count = len(df) - outlier_count
            outlier_pct = (outlier_count / len(df)) * 100
            
            print(f"\n{outlier_column} Statistics:")
            print(f"  Outliers: {outlier_count} ({outlier_pct:.2f}%)")
            print(f"  Normal:   {normal_count} ({100-outlier_pct:.2f}%)")
            
        except Exception as e:
            logger.error(f"Visualization failed: {str(e)}")
            raise

    def visualize_pca_with_colors(self, df: pd.DataFrame, outlier_column: str, 
                                  title: str) -> None:
        """
        Visualize data in 2D using PCA with outliers highlighted.
        
        Args:
            df: DataFrame with outlier column
            outlier_column: Name of outlier column
            title: Plot title
        """
        try:
            if outlier_column not in df.columns:
                raise ValueError(f"Outlier column '{outlier_column}' not found")
            
            logger.debug(f"Creating PCA visualization: {title}")
            
            pca = PCA(n_components=2)
            pca_result = pca.fit_transform(df[self.numerical_columns])
            
            colors = df[outlier_column].apply(lambda x: 'red' if x == 1 else 'blue')
            
            plt.figure(figsize=(8, 8))
            plt.scatter(pca_result[:, 0], pca_result[:, 1], c=colors, s=30, alpha=0.6, edgecolors='black', linewidth=0.5)
            plt.title(title)
            plt.xlabel(f'PCA 1 ({pca.explained_variance_ratio_[0]:.1%})')
            plt.ylabel(f'PCA 2 ({pca.explained_variance_ratio_[1]:.1%})')
            plt.legend(handles=[
                plt.Line2D([0], [0], marker='o', color='w', markerfacecolor='blue', 
                          markersize=10, label='Normal'),
                plt.Line2D([0], [0], marker='o', color='w', markerfacecolor='red', 
                          markersize=10, label='Outlier')
            ])
            plt.tight_layout()
            plt.show()
            
        except Exception as e:
            logger.error(f"PCA visualization failed: {str(e)}")
            raise

    def visualize_tsne_with_colors(self, df: pd.DataFrame, outlier_column: str, 
                                   title: str, random_state: int = 42) -> None:
        """
        Visualize data in 2D using t-SNE with outliers highlighted.
        
        Args:
            df: DataFrame with outlier column
            outlier_column: Name of outlier column
            title: Plot title
            random_state: Random state for t-SNE reproducibility
        """
        try:
            if outlier_column not in df.columns:
                raise ValueError(f"Outlier column '{outlier_column}' not found")
            
            logger.debug(f"Creating t-SNE visualization: {title}")
            
            tsne = TSNE(n_components=2, random_state=random_state, verbose=0)
            tsne_result = tsne.fit_transform(df[self.numerical_columns])
            
            plt.figure(figsize=(8, 8))
            
            # Plot normal points
            mask_normal = df[outlier_column] == 0
            plt.scatter(tsne_result[mask_normal, 0], tsne_result[mask_normal, 1],
                       c='blue', label='Normal', s=30, alpha=0.6, edgecolors='black', linewidth=0.5)
            
            # Plot outlier points
            mask_outlier = df[outlier_column] == 1
            plt.scatter(tsne_result[mask_outlier, 0], tsne_result[mask_outlier, 1],
                       c='red', label='Outlier', s=30, alpha=0.6, edgecolors='black', linewidth=0.5)
            
            plt.title(title)
            plt.xlabel('t-SNE Dimension 1')
            plt.ylabel('t-SNE Dimension 2')
            plt.legend(loc='upper right')
            plt.grid(True, alpha=0.3)
            plt.tight_layout()
            plt.show()
            
        except Exception as e:
            logger.error(f"t-SNE visualization failed: {str(e)}")
            raise




if __name__ == "__main__":
    # Configure logging for demo
    logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')
    
    # Example: Using iris dataset for demonstrations
    from sklearn.datasets import load_iris
    from sklearn.preprocessing import StandardScaler
    
    iris = load_iris()
    df = pd.DataFrame(iris.data, columns=iris.feature_names)
    df['species'] = pd.Categorical.from_codes(iris.target, iris.target_names)
    
    # Select numeric columns
    numerical_columns = iris.feature_names.tolist()
    
    print("\n" + "="*60)
    print("OUTLIER DETECTION DEMONSTRATIONS")
    print("="*60)
    
    # Example 1: One-Class SVM Detection
    print("\nExample 1: One-Class SVM Detection")
    print("-" * 60)
    svm_strategy = OneClassSVMStrategy()
    detector_svm = OutlierDetection(svm_strategy, df, numerical_columns)
    df_svm = detector_svm.detect_outliers(nu=0.05, kernel='rbf')
    print(f"Result: {df_svm['Outlier_SVM'].sum()} outliers detected")
    detector_svm.visualize_outlier_distributions(df_svm)
    
    # Example 2: KNN Detection
    print("\nExample 2: K-Nearest Neighbors Detection")
    print("-" * 60)
    knn_strategy = KNNStrategy()
    detector_knn = OutlierDetection(knn_strategy, df, numerical_columns)
    df_knn = detector_knn.detect_outliers(n_neighbors=5, percentile=95)
    print(f"Result: {df_knn['Outlier_KNN'].sum()} outliers detected")
    detector_knn.visualize_outlier_distributions(df_knn)
    detector_knn.visualize_pca_with_colors(df_knn, 'Outlier_KNN', 'PCA - KNN Outlier Detection')
    
    # Example 3: Isolation Forest Detection
    print("\nExample 3: Isolation Forest Detection")
    print("-" * 60)
    iso_strategy = IsolationForestStrategy()
    detector_iso = OutlierDetection(iso_strategy, df, numerical_columns)
    df_iso = detector_iso.detect_outliers(contamination=0.05, n_estimators=100)
    print(f"Result: {df_iso['Outlier_IF'].sum()} outliers detected")
    detector_iso.visualize_outlier_distributions(df_iso)
    detector_iso.visualize_pca_with_colors(df_iso, 'Outlier_IF', 'PCA - Isolation Forest Detection')
    
    # Example 4: LOF Detection
    print("\nExample 4: Local Outlier Factor Detection")
    print("-" * 60)
    lof_strategy = LOFStrategy()
    detector_lof = OutlierDetection(lof_strategy, df, numerical_columns)
    df_lof = detector_lof.detect_outliers(n_neighbors=20)
    print(f"Result: {df_lof['Outlier_LOF'].sum()} outliers detected")
    detector_lof.visualize_outlier_distributions(df_lof)
    detector_lof.visualize_tsne_with_colors(df_lof, 'Outlier_LOF', 't-SNE - LOF Detection')
    
    # Example 5: DBSCAN Detection (with standardized data)
    print("\nExample 5: DBSCAN Detection (Standardized Data)")
    print("-" * 60)
    scaler = StandardScaler()
    df_scaled = df.copy()
    df_scaled[numerical_columns] = scaler.fit_transform(df[numerical_columns])
    
    dbscan_strategy = DBSCANStrategy()
    detector_dbscan = OutlierDetection(dbscan_strategy, df_scaled, numerical_columns)
    df_dbscan = detector_dbscan.detect_outliers(eps=0.5, min_samples=5)
    print(f"Result: {df_dbscan['Outlier_DBSCAN'].sum()} outliers detected")
    detector_dbscan.visualize_outlier_distributions(df_dbscan)
    
    # Example 6: Handling Outliers
    print("\nExample 6: Outlier Handling Methods")
    print("-" * 60)
    print(f"Original dataset: {len(df_svm)} rows")
    
    # Remove method
    df_removed = detector_svm.handle_outliers(df_svm, method='remove', outlier_column='Outlier_SVM')
    print(f"After removal: {len(df_removed)} rows")
    
    # Impute method
    df_imputed = detector_svm.handle_outliers(df_svm, method='impute', outlier_column='Outlier_SVM')
    print(f"After imputation: {len(df_imputed)} rows (same structure)")
    
    # Flag method
    df_flagged = detector_svm.handle_outliers(df_svm, method='flag', outlier_column='Outlier_SVM')
    print(f"After flagging: {len(df_flagged)} rows with Outlier_Flag column")
    
    print("\n" + "="*60)
    print("DEMONSTRATIONS COMPLETE")
    print("="*60)               