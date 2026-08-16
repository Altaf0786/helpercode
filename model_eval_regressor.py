"""
Model Evaluation Regressor Module

This module provides a Strategy pattern implementation for evaluating regression models.
It calculates comprehensive metrics including MSE, MAE, R², RMSE, Median AE, and Adjusted R².

Metrics provided:
- Mean Squared Error (MSE): Average of squared prediction errors
- Mean Absolute Error (MAE): Average absolute prediction errors
- Root Mean Squared Error (RMSE): Square root of MSE
- R-Squared (R²): Coefficient of determination (0 to 1)
- Adjusted R-Squared: R² adjusted for number of features
- Median Absolute Error: Median of absolute prediction errors
"""

import logging
from abc import ABC, abstractmethod
from typing import Any, Dict

import numpy as np
import pandas as pd
from sklearn.base import RegressorMixin
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    median_absolute_error,
)

# Setup logging configuration
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


# Abstract Base Class for Model Evaluation Strategy
class ModelEvaluationStrategy(ABC):
    """
    Abstract base class defining the interface for all model evaluation strategies.
    
    Every concrete strategy must implement evaluate_model() method.
    """

    @abstractmethod
    def evaluate_model(
        self, model: RegressorMixin, X_test: pd.DataFrame, y_test: pd.Series
    ) -> Dict[str, Any]:
        """
        Evaluate a trained regression model.

        Parameters:
        -----------
        model : RegressorMixin
            The trained regression model to evaluate.
        X_test : pd.DataFrame
            The test feature matrix.
        y_test : pd.Series
            The test target values.

        Returns:
        --------
        Dict[str, Any]
            Dictionary containing evaluation metrics.

        Raises:
        -------
        Exception
            If model evaluation fails.
        """
        pass


# Concrete Strategy for Comprehensive Regression Model Evaluation
class ComprehensiveRegressionModelEvaluationStrategy(ModelEvaluationStrategy):
    """
    Comprehensive regression model evaluation strategy.
    
    Calculates: MSE, MAE, R², Adjusted R², RMSE, and Median AE.
    """

    def evaluate_model(
        self, model: RegressorMixin, X_test: pd.DataFrame, y_test: pd.Series
    ) -> Dict[str, Any]:
        """
        Evaluate a regression model using comprehensive metrics.

        Parameters:
        -----------
        model : RegressorMixin
            The trained regression model to evaluate.
        X_test : pd.DataFrame
            The test feature matrix.
        y_test : pd.Series
            The test target values.

        Returns:
        --------
        Dict[str, Any]
            Dictionary containing all evaluation metrics.

        Raises:
        -------
        ValueError
            If input data is invalid or model prediction fails.
        """
        try:
            logger.info("Predicting using the trained model.")
            y_pred = model.predict(X_test)

            # Validate predictions
            if len(y_pred) != len(y_test):
                raise ValueError(
                    f"Prediction length {len(y_pred)} does not match test length {len(y_test)}"
                )

            logger.info("Calculating evaluation metrics.")
            
            # Calculate basic metrics
            mse = mean_squared_error(y_test, y_pred)
            mae = mean_absolute_error(y_test, y_pred)
            r2 = r2_score(y_test, y_pred)
            rmse = np.sqrt(mse)
            median_ae = median_absolute_error(y_test, y_pred)

            # Calculate Adjusted R-squared
            n = len(y_test)  # Number of observations
            p = X_test.shape[1]  # Number of predictors
            if n > p + 1:
                adjusted_r2 = 1 - (1 - r2) * (n - 1) / (n - p - 1)
            else:
                adjusted_r2 = float('nan')
                logger.warning(
                    f"Insufficient samples (n={n}) for adjusted R² calculation. "
                    f"Need n > p+1 where p={p}. Returning NaN."
                )

            metrics = {
                "Mean Squared Error": float(mse),
                "Mean Absolute Error": float(mae),
                "R-Squared": float(r2),
                "Adjusted R-Squared": float(adjusted_r2),
                "Root Mean Squared Error": float(rmse),
                "Median Absolute Error": float(median_ae),
            }

            logger.info(f"Model Evaluation Metrics: {metrics}")
            return metrics

        except Exception as e:
            logger.error(f"Error during model evaluation: {e}")
            raise


# Context Class for Model Evaluation
class ModelEvaluator:
    """
    Model evaluator context class using the Strategy pattern.
    
    Allows switching between different evaluation strategies.
    """

    def __init__(self, strategy: ModelEvaluationStrategy):
        """
        Initialize ModelEvaluator with a specific strategy.

        Parameters:
        -----------
        strategy : ModelEvaluationStrategy
            The evaluation strategy to use.
        """
        if not isinstance(strategy, ModelEvaluationStrategy):
            raise TypeError(
                f"Strategy must be an instance of ModelEvaluationStrategy, "
                f"got {type(strategy).__name__}"
            )
        self._strategy = strategy
        logger.info(f"ModelEvaluator initialized with {strategy.__class__.__name__}")

    def set_strategy(self, strategy: ModelEvaluationStrategy) -> None:
        """
        Switch to a different evaluation strategy.

        Parameters:
        -----------
        strategy : ModelEvaluationStrategy
            The new strategy to use for evaluation.

        Raises:
        -------
        TypeError
            If strategy is not a ModelEvaluationStrategy instance.
        """
        if not isinstance(strategy, ModelEvaluationStrategy):
            raise TypeError(
                f"Strategy must be an instance of ModelEvaluationStrategy, "
                f"got {type(strategy).__name__}"
            )
        logger.info(f"Switching evaluation strategy to {strategy.__class__.__name__}")
        self._strategy = strategy

    def evaluate(
        self, model: RegressorMixin, X_test: pd.DataFrame, y_test: pd.Series
    ) -> Dict[str, Any]:
        """
        Evaluate a trained model using the current strategy.

        Parameters:
        -----------
        model : RegressorMixin
            The trained regression model to evaluate.
        X_test : pd.DataFrame
            The test feature matrix.
        y_test : pd.Series
            The test target values.

        Returns:
        --------
        Dict[str, Any]
            Dictionary containing evaluation metrics.

        Raises:
        -------
        ValueError
            If input data is invalid.
        Exception
            If model evaluation fails.
        """
        if not isinstance(model, RegressorMixin):
            raise ValueError("Model must be a scikit-learn RegressorMixin instance")
        
        if X_test.empty or y_test.empty:
            raise ValueError("Test data cannot be empty")
        
        logger.info("Evaluating the model using the selected strategy.")
        return self._strategy.evaluate_model(model, X_test, y_test)



# Example Usage
if __name__ == "__main__":
    """
    Example demonstrating model evaluation with comprehensive metrics.
    """
    from sklearn.datasets import fetch_california_housing
    from sklearn.model_selection import train_test_split
    from sklearn.linear_model import LinearRegression

    try:
        # Load sample dataset
        data = fetch_california_housing()
        X = pd.DataFrame(data.data, columns=data.feature_names)
        y = pd.Series(data.target, name="Price")

        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )

        # Train a simple model
        print("\n=== Training Model ===")
        model = LinearRegression()
        model.fit(X_train, y_train)
        print("Model trained successfully")

        # Evaluate using the comprehensive strategy
        print("\n=== Model Evaluation ===")
        evaluator = ModelEvaluator(ComprehensiveRegressionModelEvaluationStrategy())
        metrics = evaluator.evaluate(model, X_test, y_test)

        # Display results
        print("\nEvaluation Results:")
        for metric_name, metric_value in metrics.items():
            if isinstance(metric_value, float):
                print(f"  {metric_name:.<30} {metric_value:>12.4f}")
            else:
                print(f"  {metric_name:.<30} {metric_value:>12}")

    except Exception as e:
        logger.error(f"Example execution failed: {e}", exc_info=True)
