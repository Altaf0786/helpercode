"""
Model Evaluation Regressor Module

Strategy pattern implementation for evaluating regression models.

Evaluation strategies:
- ComprehensiveRegressionEvaluationStrategy : All numeric metrics
- ResidualPlotEvaluationStrategy            : Residuals vs predicted values
- ActualVsPredictedEvaluationStrategy       : Actual vs predicted scatter
- ErrorDistributionEvaluationStrategy       : Histogram + KDE of residuals
"""

import logging
from abc import ABC, abstractmethod
from typing import Any, Dict, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.base import RegressorMixin
from sklearn.metrics import (
    mean_absolute_error,
    mean_absolute_percentage_error,
    mean_squared_error,
    median_absolute_error,
    r2_score,
)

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

class ModelEvaluationStrategy(ABC):
    """
    Interface for all regression model evaluation strategies.
    Every concrete strategy must implement evaluate_model().
    """

    @abstractmethod
    def evaluate_model(
        self,
        model: RegressorMixin,
        X_test: pd.DataFrame,
        y_test: pd.Series,
    ) -> Dict[str, Any]:
        """
        Evaluate a trained regression model.

        Parameters
        ----------
        model  : Trained regression model.
        X_test : Test feature matrix.
        y_test : Test target values.

        Returns
        -------
        Dict[str, Any] : Evaluation metrics and/or figures.
        """
        pass

    # ------------------------------------------------------------------
    # Shared helper
    # ------------------------------------------------------------------

    @staticmethod
    def _get_predictions(
        model: RegressorMixin,
        X_test: pd.DataFrame,
        y_test: pd.Series,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Predict and validate lengths match."""
        y_pred = model.predict(X_test)
        if len(y_pred) != len(y_test):
            raise ValueError(
                f"Prediction length {len(y_pred)} != test length {len(y_test)}."
            )
        return np.asarray(y_pred), np.asarray(y_test)


# ---------------------------------------------------------------------------
# Strategy 1 — Comprehensive Metrics
# ---------------------------------------------------------------------------

class ComprehensiveRegressionEvaluationStrategy(ModelEvaluationStrategy):
    """
    Comprehensive regression evaluation.

    Metrics
    -------
    MSE, MAE, RMSE, MAPE, Median AE, R², Adjusted R²
    """

    def evaluate_model(
        self,
        model: RegressorMixin,
        X_test: pd.DataFrame,
        y_test: pd.Series,
    ) -> Dict[str, Any]:
        try:
            logger.info("ComprehensiveRegressionEvaluationStrategy: predicting.")
            y_pred, y_true = self._get_predictions(model, X_test, y_test)

            mse       = float(mean_squared_error(y_true, y_pred))
            rmse      = float(np.sqrt(mse))
            mae       = float(mean_absolute_error(y_true, y_pred))
            r2        = float(r2_score(y_true, y_pred))
            median_ae = float(median_absolute_error(y_true, y_pred))

            # MAPE — guard against zero targets
            try:
                mape = float(mean_absolute_percentage_error(y_true, y_pred))
            except Exception:
                mape = float("nan")
                logger.warning("MAPE could not be calculated (likely zero targets).")

            # Adjusted R²
            n = len(y_true)
            p = X_test.shape[1]
            if n > p + 1:
                adj_r2 = float(1 - (1 - r2) * (n - 1) / (n - p - 1))
            else:
                adj_r2 = float("nan")
                logger.warning(
                    f"n={n} ≤ p+1={p+1}: Adjusted R² set to NaN."
                )

            metrics = {
                "MSE":                float(mse),
                "RMSE":               float(rmse),
                "MAE":                float(mae),
                "MAPE":               float(mape),
                "Median AE":          float(median_ae),
                "R2":                 float(r2),
                "Adjusted R2":        float(adj_r2),
            }

            logger.info(f"Metrics: {metrics}")
            return metrics

        except Exception as e:
            logger.error(f"ComprehensiveRegressionEvaluationStrategy failed: {e}")
            raise


# ---------------------------------------------------------------------------
# Strategy 2 — Residual Plot
# ---------------------------------------------------------------------------

class ResidualPlotEvaluationStrategy(ModelEvaluationStrategy):
    """
    Residual plot evaluation.

    Plots residuals (y_true − y_pred) against predicted values.
    A good model shows residuals randomly scattered around 0 with no pattern.
    Patterns indicate heteroscedasticity or a missed non-linear relationship.

    Parameters
    ----------
    figsize : Figure size (default (10, 5)).
    """

    def __init__(self, figsize: Tuple[int, int] = (10, 5)):
        self.figsize = figsize

    def evaluate_model(
        self,
        model: RegressorMixin,
        X_test: pd.DataFrame,
        y_test: pd.Series,
    ) -> Dict[str, Any]:
        try:
            logger.info("ResidualPlotEvaluationStrategy: predicting.")
            y_pred, y_true = self._get_predictions(model, X_test, y_test)
            residuals      = y_true - y_pred

            fig, ax = plt.subplots(figsize=self.figsize)
            ax.scatter(y_pred, residuals, alpha=0.5, color="steelblue",
                       edgecolors="white", linewidths=0.4, s=30)
            ax.axhline(0, color="red", linestyle="--", linewidth=1.5,
                       label="Zero residual line")
            ax.set_xlabel("Predicted Values")
            ax.set_ylabel("Residuals (Actual − Predicted)")
            ax.set_title("Residual Plot\n(Randomly scattered around 0 = good fit)")
            ax.legend()
            ax.grid(True, alpha=0.3)
            plt.tight_layout()
            plt.show()

            rmse = float(np.sqrt(np.mean(residuals ** 2)))
            logger.info(f"Residual plot created. RMSE={rmse:.4f}.")

            return {
                "Residuals": residuals,
                "RMSE":      rmse,
                "Figure":    fig,
            }

        except Exception as e:
            logger.error(f"ResidualPlotEvaluationStrategy failed: {e}")
            raise


# ---------------------------------------------------------------------------
# Strategy 3 — Actual vs Predicted
# ---------------------------------------------------------------------------

class ActualVsPredictedEvaluationStrategy(ModelEvaluationStrategy):
    """
    Actual vs Predicted scatter plot.

    Points close to the diagonal (y = x) indicate accurate predictions.
    Deviations show systematic over- or under-prediction.

    Parameters
    ----------
    figsize : Figure size (default (8, 6)).
    """

    def __init__(self, figsize: Tuple[int, int] = (8, 6)):
        self.figsize = figsize

    def evaluate_model(
        self,
        model: RegressorMixin,
        X_test: pd.DataFrame,
        y_test: pd.Series,
    ) -> Dict[str, Any]:
        try:
            logger.info("ActualVsPredictedEvaluationStrategy: predicting.")
            y_pred, y_true = self._get_predictions(model, X_test, y_test)
            r2             = float(r2_score(y_true, y_pred))

            # Perfect prediction line range
            lo = min(y_true.min(), y_pred.min())
            hi = max(y_true.max(), y_pred.max())

            fig, ax = plt.subplots(figsize=self.figsize)
            ax.scatter(y_true, y_pred, alpha=0.5, color="steelblue",
                       edgecolors="white", linewidths=0.4, s=30,
                       label="Predictions")
            ax.plot([lo, hi], [lo, hi], "r--", linewidth=1.5,
                    label="Perfect prediction (y = x)")
            ax.set_xlabel("Actual Values")
            ax.set_ylabel("Predicted Values")
            ax.set_title(
                f"Actual vs Predicted\nR² = {r2:.4f}"
            )
            ax.legend()
            ax.grid(True, alpha=0.3)
            plt.tight_layout()
            plt.show()

            logger.info(f"Actual vs Predicted plot created. R²={r2:.4f}.")

            return {
                "R2":     r2,
                "Figure": fig,
            }

        except Exception as e:
            logger.error(f"ActualVsPredictedEvaluationStrategy failed: {e}")
            raise


# ---------------------------------------------------------------------------
# Strategy 4 — Error Distribution
# ---------------------------------------------------------------------------

class ErrorDistributionEvaluationStrategy(ModelEvaluationStrategy):
    """
    Error (residual) distribution plot.

    Histogram + KDE of residuals.
    A roughly normal distribution centred at 0 indicates unbiased predictions.
    Skewed or heavy-tailed distributions suggest systematic errors.

    Parameters
    ----------
    bins    : Number of histogram bins (default 40).
    figsize : Figure size (default (10, 5)).
    """

    def __init__(self, bins: int = 40, figsize: Tuple[int, int] = (10, 5)):
        self.bins    = bins
        self.figsize = figsize

    def evaluate_model(
        self,
        model: RegressorMixin,
        X_test: pd.DataFrame,
        y_test: pd.Series,
    ) -> Dict[str, Any]:
        try:
            logger.info("ErrorDistributionEvaluationStrategy: predicting.")
            y_pred, y_true = self._get_predictions(model, X_test, y_test)
            residuals      = y_true - y_pred

            mean_res   = float(np.mean(residuals))
            std_res    = float(np.std(residuals))
            skewness   = float(pd.Series(residuals).skew())

            fig, ax = plt.subplots(figsize=self.figsize)
            sns.histplot(
                residuals, bins=self.bins, kde=True,
                color="steelblue", ax=ax, stat="density", alpha=0.6,
            )
            ax.axvline(0, color="red", linestyle="--",
                       linewidth=1.5, label="Zero error")
            ax.axvline(mean_res, color="orange", linestyle="--",
                       linewidth=1.5, label=f"Mean = {mean_res:.2f}")
            ax.set_xlabel("Residuals (Actual − Predicted)")
            ax.set_ylabel("Density")
            ax.set_title(
                f"Error Distribution  |  mean={mean_res:.2f}, "
                f"std={std_res:.2f}, skew={skewness:.2f}"
            )
            ax.legend()
            ax.grid(True, alpha=0.3)
            plt.tight_layout()
            plt.show()

            logger.info(
                f"Error distribution plot created. "
                f"mean={mean_res:.4f}, std={std_res:.4f}, skew={skewness:.4f}."
            )

            return {
                "Mean Residual": mean_res,
                "Std Residual":  std_res,
                "Skewness":      skewness,
                "Residuals":     residuals,
                "Figure":        fig,
            }

        except Exception as e:
            logger.error(f"ErrorDistributionEvaluationStrategy failed: {e}")
            raise


# ---------------------------------------------------------------------------
# Context Class
# ---------------------------------------------------------------------------

class ModelEvaluator:
    """
    Context class using the Strategy pattern for regression evaluation.

    Usage
    -----
    evaluator = ModelEvaluator(ComprehensiveRegressionEvaluationStrategy())
    metrics   = evaluator.evaluate(model, X_test, y_test)

    evaluator.set_strategy(ResidualPlotEvaluationStrategy())
    result    = evaluator.evaluate(model, X_test, y_test)
    """

    def __init__(self, strategy: ModelEvaluationStrategy):
        if not isinstance(strategy, ModelEvaluationStrategy):
            raise TypeError(
                f"strategy must be a ModelEvaluationStrategy, "
                f"got {type(strategy).__name__}."
            )
        self._strategy = strategy
        logger.info(
            f"ModelEvaluator initialised with {type(strategy).__name__}."
        )

    def set_strategy(self, strategy: ModelEvaluationStrategy) -> None:
        """Hot-swap the active evaluation strategy."""
        if not isinstance(strategy, ModelEvaluationStrategy):
            raise TypeError(
                f"strategy must be a ModelEvaluationStrategy, "
                f"got {type(strategy).__name__}."
            )
        logger.info(f"Strategy switched to {type(strategy).__name__}.")
        self._strategy = strategy

    def evaluate(
        self,
        model: RegressorMixin,
        X_test: pd.DataFrame,
        y_test: pd.Series,
    ) -> Dict[str, Any]:
        """
        Evaluate a trained regression model using the active strategy.

        Parameters
        ----------
        model  : Trained regression model.
        X_test : Test feature matrix.
        y_test : Test target values.

        Returns
        -------
        Dict[str, Any] : Evaluation results.
        """
        if isinstance(X_test, pd.DataFrame) and X_test.empty:
            raise ValueError("X_test cannot be empty.")
        if len(y_test) == 0:
            raise ValueError("y_test cannot be empty.")
        logger.info(
            f"ModelEvaluator.evaluate — strategy: {type(self._strategy).__name__}."
        )
        return self._strategy.evaluate_model(model, X_test, y_test)


# ---------------------------------------------------------------------------
# Example usage
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    """
    from sklearn.datasets import fetch_california_housing
    from sklearn.model_selection import train_test_split
    from sklearn.ensemble import RandomForestRegressor
    import pandas as pd

    data = fetch_california_housing()
    X = pd.DataFrame(data.data, columns=data.feature_names)
    y = pd.Series(data.target, name="Price")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model = RandomForestRegressor(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)

    evaluator = ModelEvaluator(ComprehensiveRegressionEvaluationStrategy())
    metrics = evaluator.evaluate(model, X_test, y_test)
    for k, v in metrics.items():
        print(f"  {k:<20}: {v:.4f}")

    evaluator.set_strategy(ResidualPlotEvaluationStrategy())
    evaluator.evaluate(model, X_test, y_test)

    evaluator.set_strategy(ActualVsPredictedEvaluationStrategy())
    evaluator.evaluate(model, X_test, y_test)

    evaluator.set_strategy(ErrorDistributionEvaluationStrategy())
    evaluator.evaluate(model, X_test, y_test)
    """
    pass
