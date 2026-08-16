"""
Model Building Regressor Module

This module provides a Strategy pattern implementation for various regression models.
Each regressor strategy encapsulates model initialization, training, and error handling.

Models supported:
- Linear models: LinearRegression, Ridge, Lasso, ElasticNet
- Tree-based: DecisionTree, RandomForest, ExtraTree, GradientBoosting, XGBoost, LightGBM, CatBoost, AdaBoost
- Distance-based: KNearestNeighbors, SupportVectorRegressor
- Neural networks: MLPRegressor
- Ensemble: Voting, Stacking, Bagging
"""

import logging
from abc import ABC, abstractmethod
from typing import Any, Dict

import pandas as pd
from sklearn.base import RegressorMixin
from sklearn.linear_model import LinearRegression, Ridge, Lasso, ElasticNet
from sklearn.svm import SVR
from sklearn.tree import DecisionTreeRegressor
from sklearn.neighbors import KNeighborsRegressor
from sklearn.ensemble import (
    RandomForestRegressor,
    GradientBoostingRegressor,
    VotingRegressor,
    StackingRegressor,
    AdaBoostRegressor,
    BaggingRegressor,
    ExtraTreesRegressor,
)
from sklearn.neural_network import MLPRegressor
from xgboost import XGBRegressor
from lightgbm import LGBMRegressor
from catboost import CatBoostRegressor

# Setup logging configuration
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


# Abstract Base Class for Regressor Strategy
class ModelBuildingRegressorStrategy(ABC):
    """
    Abstract base class defining the interface for all regression model strategies.
    
    Every concrete strategy must implement build_and_train_model() method.
    """

    @abstractmethod
    def build_and_train_model(
        self, X_train: pd.DataFrame, y_train: pd.Series, **kwargs: Any
    ) -> RegressorMixin:
        """
        Build and train a regression model.

        Parameters:
        -----------
        X_train : pd.DataFrame
            Training feature matrix.
        y_train : pd.Series
            Training target values.
        **kwargs : Any
            Additional parameters to pass to the model.

        Returns:
        --------
        RegressorMixin
            Trained regression model instance.

        Raises:
        -------
        Exception
            If model training fails.
        """
        pass


# Linear Regression Strategy
class LinearRegressionStrategy(ModelBuildingRegressorStrategy):
    """Linear Regression model strategy."""

    def build_and_train_model(
        self, X_train: pd.DataFrame, y_train: pd.Series, **kwargs: Any
    ) -> LinearRegression:
        """Train a linear regression model."""
        try:
            logger.info("Initializing Linear Regression model.")
            model = LinearRegression(**kwargs)
            model.fit(X_train, y_train)
            logger.info("Model training completed.")
            return model
        except Exception as e:
            logger.error(f"Error in training Linear Regression model: {e}")
            raise


# Ridge Regression Strategy
class RidgeRegressionStrategy(ModelBuildingRegressorStrategy):
    """Ridge Regression (L2 regularization) model strategy."""

    def build_and_train_model(
        self, X_train: pd.DataFrame, y_train: pd.Series, **kwargs: Any
    ) -> Ridge:
        """Train a Ridge regression model."""
        try:
            logger.info("Initializing Ridge Regression model.")
            model = Ridge(**kwargs)
            model.fit(X_train, y_train)
            logger.info("Model training completed.")
            return model
        except Exception as e:
            logger.error(f"Error in training Ridge Regression model: {e}")
            raise


# Lasso Regression Strategy
class LassoRegressionStrategy(ModelBuildingRegressorStrategy):
    """Lasso Regression (L1 regularization) model strategy."""

    def build_and_train_model(
        self, X_train: pd.DataFrame, y_train: pd.Series, **kwargs: Any
    ) -> Lasso:
        """Train a Lasso regression model."""
        try:
            logger.info("Initializing Lasso Regression model.")
            model = Lasso(**kwargs)
            model.fit(X_train, y_train)
            logger.info("Model training completed.")
            return model
        except Exception as e:
            logger.error(f"Error in training Lasso Regression model: {e}")
            raise


# ElasticNet Regression Strategy
class ElasticNetRegressionStrategy(ModelBuildingRegressorStrategy):
    """ElasticNet Regression (L1 + L2 regularization) model strategy."""

    def build_and_train_model(
        self, X_train: pd.DataFrame, y_train: pd.Series, **kwargs: Any
    ) -> ElasticNet:
        """Train an ElasticNet regression model."""
        try:
            logger.info("Initializing ElasticNet Regression model.")
            model = ElasticNet(**kwargs)
            model.fit(X_train, y_train)
            logger.info("Model training completed.")
            return model
        except Exception as e:
            logger.error(f"Error in training ElasticNet Regression model: {e}")
            raise


# MLP Regressor Strategy (Neural Networks)
class MLPRegressorStrategy(ModelBuildingRegressorStrategy):
    """Multi-layer Perceptron (Neural Network) regression model strategy."""

    def build_and_train_model(
        self, X_train: pd.DataFrame, y_train: pd.Series, **kwargs: Any
    ) -> MLPRegressor:
        """Train an MLP regression model."""
        try:
            logger.info("Initializing MLP Regressor model.")
            model = MLPRegressor(**kwargs)
            model.fit(X_train, y_train)
            logger.info("Model training completed.")
            return model
        except Exception as e:
            logger.error(f"Error in training MLP Regressor model: {e}")
            raise


# Decision Tree Regressor Strategy
class DecisionTreeRegressorStrategy(ModelBuildingRegressorStrategy):
    """Decision Tree regression model strategy."""

    def build_and_train_model(
        self, X_train: pd.DataFrame, y_train: pd.Series, **kwargs: Any
    ) -> DecisionTreeRegressor:
        """Train a Decision Tree regression model."""
        try:
            logger.info("Initializing Decision Tree Regressor model.")
            model = DecisionTreeRegressor(**kwargs)
            model.fit(X_train, y_train)
            logger.info("Model training completed.")
            return model
        except Exception as e:
            logger.error(f"Error in training Decision Tree Regressor model: {e}")
            raise


# KNN Regressor Strategy (K-Nearest Neighbors)
class KNeighborsRegressorStrategy(ModelBuildingRegressorStrategy):
    """K-Nearest Neighbors regression model strategy."""

    def build_and_train_model(
        self, X_train: pd.DataFrame, y_train: pd.Series, **kwargs: Any
    ) -> KNeighborsRegressor:
        """Train a KNN regression model."""
        try:
            logger.info("Initializing KNN Regressor model.")
            model = KNeighborsRegressor(**kwargs)
            model.fit(X_train, y_train)
            logger.info("Model training completed.")
            return model
        except Exception as e:
            logger.error(f"Error in training KNN Regressor model: {e}")
            raise


# Support Vector Regressor Strategy (SVM)
class SVRStrategy(ModelBuildingRegressorStrategy):
    """Support Vector Regression model strategy."""

    def build_and_train_model(
        self, X_train: pd.DataFrame, y_train: pd.Series, **kwargs: Any
    ) -> SVR:
        """Train a Support Vector Regression model."""
        try:
            logger.info("Initializing Support Vector Regressor (SVM) model.")
            model = SVR(**kwargs)
            model.fit(X_train, y_train)
            logger.info("Model training completed.")
            return model
        except Exception as e:
            logger.error(f"Error in training Support Vector Regressor model: {e}")
            raise


# RandomForest Regressor Strategy (Bagging)
class RandomForestRegressorStrategy(ModelBuildingRegressorStrategy):
    """Random Forest regression model strategy."""

    def build_and_train_model(
        self, X_train: pd.DataFrame, y_train: pd.Series, **kwargs: Any
    ) -> RandomForestRegressor:
        """Train a Random Forest regression model."""
        try:
            logger.info("Initializing Random Forest Regressor model.")
            model = RandomForestRegressor(**kwargs)
            model.fit(X_train, y_train)
            logger.info("Model training completed.")
            return model
        except Exception as e:
            logger.error(f"Error in training Random Forest Regressor model: {e}")
            raise


# Gradient Boosting Regressor Strategy (Boosting)
class GradientBoostingRegressorStrategy(ModelBuildingRegressorStrategy):
    """Gradient Boosting regression model strategy."""

    def build_and_train_model(
        self, X_train: pd.DataFrame, y_train: pd.Series, **kwargs: Any
    ) -> GradientBoostingRegressor:
        """Train a Gradient Boosting regression model."""
        try:
            logger.info("Initializing Gradient Boosting Regressor model.")
            model = GradientBoostingRegressor(**kwargs)
            model.fit(X_train, y_train)
            logger.info("Model training completed.")
            return model
        except Exception as e:
            logger.error(f"Error in training Gradient Boosting Regressor model: {e}")
            raise


# Extra Trees Regressor Strategy
class ExtraTreesRegressorStrategy(ModelBuildingRegressorStrategy):
    """Extra Trees (Extremely Randomized Trees) regression model strategy."""

    def build_and_train_model(
        self, X_train: pd.DataFrame, y_train: pd.Series, **kwargs: Any
    ) -> ExtraTreesRegressor:
        """Train an Extra Trees regression model."""
        try:
            logger.info("Initializing Extra Trees Regressor model.")
            model = ExtraTreesRegressor(**kwargs)
            model.fit(X_train, y_train)
            logger.info("Model training completed.")
            return model
        except Exception as e:
            logger.error(f"Error in training Extra Trees Regressor model: {e}")
            raise


# AdaBoost Regressor Strategy (Boosting)
class AdaBoostRegressorStrategy(ModelBuildingRegressorStrategy):
    """AdaBoost regression model strategy."""

    def build_and_train_model(
        self, X_train: pd.DataFrame, y_train: pd.Series, **kwargs: Any
    ) -> AdaBoostRegressor:
        """Train an AdaBoost regression model."""
        try:
            logger.info("Initializing AdaBoost Regressor model.")
            model = AdaBoostRegressor(**kwargs)
            model.fit(X_train, y_train)
            logger.info("Model training completed.")
            return model
        except Exception as e:
            logger.error(f"Error in training AdaBoost Regressor model: {e}")
            raise


# XGBoost Regressor Strategy (Boosting)
class XGBRegressorStrategy(ModelBuildingRegressorStrategy):
    """XGBoost regression model strategy."""

    def build_and_train_model(
        self, X_train: pd.DataFrame, y_train: pd.Series, **kwargs: Any
    ) -> XGBRegressor:
        """Train an XGBoost regression model."""
        try:
            logger.info("Initializing XGBoost Regressor model.")
            model = XGBRegressor(**kwargs)
            model.fit(X_train, y_train)
            logger.info("Model training completed.")
            return model
        except Exception as e:
            logger.error(f"Error in training XGBoost Regressor model: {e}")
            raise


# LightGBM Regressor Strategy (Boosting)
class LGBMRegressorStrategy(ModelBuildingRegressorStrategy):
    """LightGBM regression model strategy."""

    def build_and_train_model(
        self, X_train: pd.DataFrame, y_train: pd.Series, **kwargs: Any
    ) -> LGBMRegressor:
        """Train a LightGBM regression model."""
        try:
            logger.info("Initializing LightGBM Regressor model.")
            model = LGBMRegressor(**kwargs)
            model.fit(X_train, y_train)
            logger.info("Model training completed.")
            return model
        except Exception as e:
            logger.error(f"Error in training LightGBM Regressor model: {e}")
            raise


# CatBoost Regressor Strategy (Boosting)
class CatBoostRegressorStrategy(ModelBuildingRegressorStrategy):
    """CatBoost regression model strategy."""

    def build_and_train_model(
        self, X_train: pd.DataFrame, y_train: pd.Series, **kwargs: Any
    ) -> CatBoostRegressor:
        """Train a CatBoost regression model."""
        try:
            logger.info("Initializing CatBoost Regressor model.")
            model = CatBoostRegressor(**kwargs)
            model.fit(X_train, y_train)
            logger.info("Model training completed.")
            return model
        except Exception as e:
            logger.error(f"Error in training CatBoost Regressor model: {e}")
            raise


# Stacking Regressor Strategy
class StackingRegressorStrategy(ModelBuildingRegressorStrategy):
    """Stacking ensemble regression model strategy."""

    def __init__(
        self,
        regressors: Dict[str, ModelBuildingRegressorStrategy],
        final_estimator: ModelBuildingRegressorStrategy,
    ):
        """
        Initialize Stacking Regressor Strategy.

        Parameters:
        -----------
        regressors : Dict[str, ModelBuildingRegressorStrategy]
            Dictionary of base regressor strategies.
        final_estimator : ModelBuildingRegressorStrategy
            Strategy for the final meta-learner.
        """
        self.regressors = regressors
        self.final_estimator = final_estimator

    def build_and_train_model(
        self, X_train: pd.DataFrame, y_train: pd.Series, **kwargs: Any
    ) -> StackingRegressor:
        """Train a Stacking regression model."""
        try:
            logger.info("Initializing Stacking Regressor model.")
            base_models = {
                name: strategy.build_and_train_model(X_train, y_train, **kwargs)
                for name, strategy in self.regressors.items()
            }
            final_model = self.final_estimator.build_and_train_model(
                X_train, y_train, **kwargs
            )
            model = StackingRegressor(
                estimators=list(base_models.items()), final_estimator=final_model
            )
            model.fit(X_train, y_train)
            logger.info("Model training completed.")
            return model
        except Exception as e:
            logger.error(f"Error in training Stacking Regressor model: {e}")
            raise


# Bagging Regressor Strategy
class BaggingRegressorStrategy(ModelBuildingRegressorStrategy):
    """Bagging ensemble regression model strategy."""

    def build_and_train_model(
        self, X_train: pd.DataFrame, y_train: pd.Series, **kwargs: Any
    ) -> BaggingRegressor:
        """Train a Bagging regression model."""
        try:
            logger.info("Initializing Bagging Regressor model.")
            model = BaggingRegressor(**kwargs)
            model.fit(X_train, y_train)
            logger.info("Model training completed.")
            return model
        except Exception as e:
            logger.error(f"Error in training Bagging Regressor model: {e}")
            raise


# Voting Regressor Strategy
class VotingRegressorStrategy(ModelBuildingRegressorStrategy):
    """Voting ensemble regression model strategy."""

    def __init__(self, regressors: Dict[str, ModelBuildingRegressorStrategy]):
        """
        Initialize Voting Regressor Strategy.

        Parameters:
        -----------
        regressors : Dict[str, ModelBuildingRegressorStrategy]
            Dictionary of regressor strategies to vote on.
        """
        self.regressors = regressors

    def build_and_train_model(
        self, X_train: pd.DataFrame, y_train: pd.Series, **kwargs: Any
    ) -> VotingRegressor:
        """Train a Voting regression model."""
        try:
            logger.info("Initializing Voting Regressor model.")
            base_models = {
                name: strategy.build_and_train_model(X_train, y_train, **kwargs)
                for name, strategy in self.regressors.items()
            }
            model = VotingRegressor(estimators=list(base_models.items()))
            model.fit(X_train, y_train)
            logger.info("Model training completed.")
            return model
        except Exception as e:
            logger.error(f"Error in training Voting Regressor model: {e}")
            raise


class ModelBuilder:
    """
    Model builder class that uses a strategy pattern to build and train regression models.
    """

    def __init__(self, strategy: ModelBuildingRegressorStrategy):
        """
        Initialize ModelBuilder with a strategy.

        Parameters:
        -----------
        strategy : ModelBuildingRegressorStrategy
            The regression model strategy to use.
        """
        self._strategy = strategy

    def build_and_train(
        self, X_train: pd.DataFrame, y_train: pd.Series, **kwargs: Any
    ) -> RegressorMixin:
        """
        Build and train a regression model using the configured strategy.

        Parameters:
        -----------
        X_train : pd.DataFrame
            Training feature matrix.
        y_train : pd.Series
            Training target values.
        **kwargs : Any
            Additional parameters to pass to the model.

        Returns:
        --------
        RegressorMixin
            Trained regression model.

        Raises:
        -------
        Exception
            If model building or training fails.
        """
        try:
            return self._strategy.build_and_train_model(X_train, y_train, **kwargs)
        except Exception as e:
            logger.error(f"Error in building and training model: {e}")
            raise



# Example Usage
if __name__ == "__main__":
    """
    Example demonstrating various regression model strategies.
    """
    from sklearn.datasets import fetch_california_housing
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import r2_score, mean_squared_error

    try:
        # Load sample dataset
        data = fetch_california_housing()
        X = pd.DataFrame(data.data, columns=data.feature_names)
        y = pd.Series(data.target, name="Price")

        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )

        # Example 1: Linear Regression
        print("\n=== Linear Regression ===")
        lr_builder = ModelBuilder(LinearRegressionStrategy())
        lr_model = lr_builder.build_and_train(X_train, y_train)
        lr_pred = lr_model.predict(X_test)
        print(f"R2: {r2_score(y_test, lr_pred):.4f}")
        print(f"MSE: {mean_squared_error(y_test, lr_pred):.4f}")

        # Example 2: Random Forest
        print("\n=== Random Forest ===")
        rf_builder = ModelBuilder(RandomForestRegressorStrategy())
        rf_model = rf_builder.build_and_train(
            X_train, y_train, n_estimators=100, random_state=42
        )
        rf_pred = rf_model.predict(X_test)
        print(f"R2: {r2_score(y_test, rf_pred):.4f}")
        print(f"MSE: {mean_squared_error(y_test, rf_pred):.4f}")

        # Example 3: Ridge Regression with parameters
        print("\n=== Ridge Regression ===")
        ridge_builder = ModelBuilder(RidgeRegressionStrategy())
        ridge_model = ridge_builder.build_and_train(X_train, y_train, alpha=1.0)
        ridge_pred = ridge_model.predict(X_test)
        print(f"R2: {r2_score(y_test, ridge_pred):.4f}")
        print(f"MSE: {mean_squared_error(y_test, ridge_pred):.4f}")

    except Exception as e:
        logger.error(f"Example failed: {e}")
