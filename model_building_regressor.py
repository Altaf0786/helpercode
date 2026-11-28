"""
Model Building Regressor Module

Strategy pattern implementation for regression models.

Models supported:
- Linear models : LinearRegression, Ridge, Lasso, ElasticNet
- Tree-based    : DecisionTreeRegressor, RandomForestRegressor,
                  ExtraTreesRegressor, GradientBoostingRegressor,
                  XGBRegressor, LGBMRegressor, CatBoostRegressor,
                  AdaBoostRegressor
- Distance      : KNeighborsRegressor, SVR
- Neural net    : MLPRegressor
- Ensemble      : VotingRegressor, StackingRegressor, BaggingRegressor
"""

import logging
from abc import ABC, abstractmethod
from typing import Any, Dict, List, Tuple

import pandas as pd
from sklearn.base import RegressorMixin, clone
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

class ModelBuildingRegressorStrategy(ABC):
    """
    Abstract base class for all regression model strategies.
    Every concrete strategy must implement build_and_train_model().
    """

    @abstractmethod
    def build_and_train_model(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        **kwargs: Any,
    ) -> RegressorMixin:
        """
        Build and train a regression model.

        Parameters
        ----------
        X_train : Training feature matrix.
        y_train : Training target values.
        **kwargs: Additional parameters forwarded to the model constructor.

        Returns
        -------
        RegressorMixin : Trained regression model instance.
        """
        pass


# ---------------------------------------------------------------------------
# Helper — unfitted estimator list for Stacking / Voting
# ---------------------------------------------------------------------------

def _strategies_to_unfitted_estimators(
    strategies: Dict[str, "ModelBuildingRegressorStrategy"],
) -> List[Tuple[str, RegressorMixin]]:
    """
    Convert a {name: strategy} dict to [(name, unfitted_estimator)] tuples.

    StackingRegressor and VotingRegressor expect UNFITTED estimators —
    they handle their own internal fitting.
    Passing pre-trained models bypasses cross-validation and gives wrong results.
    """
    result = []
    dummy_X = pd.DataFrame({"f": [0.0, 1.0, 0.0, 1.0]})
    dummy_y = pd.Series([0.0, 1.0, 0.0, 1.0])
    for name, strategy in strategies.items():
        fitted   = strategy.build_and_train_model(dummy_X, dummy_y)
        result.append((name, clone(fitted)))   # clone → fresh unfitted copy
    return result


# ---------------------------------------------------------------------------
# LINEAR MODELS
# ---------------------------------------------------------------------------

class LinearRegressionStrategy(ModelBuildingRegressorStrategy):
    """Linear Regression strategy."""

    def build_and_train_model(
        self, X_train: pd.DataFrame, y_train: pd.Series, **kwargs: Any
    ) -> LinearRegression:
        try:
            logger.info("Initializing Linear Regression model.")
            model = LinearRegression(**kwargs)
            model.fit(X_train, y_train)
            logger.info("Model training completed.")
            return model
        except Exception as e:
            logger.error(f"LinearRegression training failed: {e}")
            raise


class RidgeRegressionStrategy(ModelBuildingRegressorStrategy):
    """Ridge Regression (L2 regularization) strategy."""

    def build_and_train_model(
        self, X_train: pd.DataFrame, y_train: pd.Series, **kwargs: Any
    ) -> Ridge:
        try:
            logger.info("Initializing Ridge Regression model.")
            model = Ridge(**kwargs)
            model.fit(X_train, y_train)
            logger.info("Model training completed.")
            return model
        except Exception as e:
            logger.error(f"Ridge training failed: {e}")
            raise


class LassoRegressionStrategy(ModelBuildingRegressorStrategy):
    """Lasso Regression (L1 regularization) strategy."""

    def build_and_train_model(
        self, X_train: pd.DataFrame, y_train: pd.Series, **kwargs: Any
    ) -> Lasso:
        try:
            logger.info("Initializing Lasso Regression model.")
            model = Lasso(**kwargs)
            model.fit(X_train, y_train)
            logger.info("Model training completed.")
            return model
        except Exception as e:
            logger.error(f"Lasso training failed: {e}")
            raise


class ElasticNetRegressionStrategy(ModelBuildingRegressorStrategy):
    """ElasticNet Regression (L1 + L2) strategy."""

    def build_and_train_model(
        self, X_train: pd.DataFrame, y_train: pd.Series, **kwargs: Any
    ) -> ElasticNet:
        try:
            logger.info("Initializing ElasticNet Regression model.")
            model = ElasticNet(**kwargs)
            model.fit(X_train, y_train)
            logger.info("Model training completed.")
            return model
        except Exception as e:
            logger.error(f"ElasticNet training failed: {e}")
            raise


# ---------------------------------------------------------------------------
# NEURAL NETWORK
# ---------------------------------------------------------------------------

class MLPRegressorStrategy(ModelBuildingRegressorStrategy):
    """Multi-layer Perceptron Regressor strategy."""

    def build_and_train_model(
        self, X_train: pd.DataFrame, y_train: pd.Series, **kwargs: Any
    ) -> MLPRegressor:
        try:
            logger.info("Initializing MLP Regressor model.")
            model = MLPRegressor(**kwargs)
            model.fit(X_train, y_train)
            logger.info("Model training completed.")
            return model
        except Exception as e:
            logger.error(f"MLPRegressor training failed: {e}")
            raise


# ---------------------------------------------------------------------------
# TREE-BASED
# ---------------------------------------------------------------------------

class DecisionTreeRegressorStrategy(ModelBuildingRegressorStrategy):
    """Decision Tree Regressor strategy."""

    def build_and_train_model(
        self, X_train: pd.DataFrame, y_train: pd.Series, **kwargs: Any
    ) -> DecisionTreeRegressor:
        try:
            logger.info("Initializing Decision Tree Regressor model.")
            model = DecisionTreeRegressor(**kwargs)
            model.fit(X_train, y_train)
            logger.info("Model training completed.")
            return model
        except Exception as e:
            logger.error(f"DecisionTreeRegressor training failed: {e}")
            raise


class KNeighborsRegressorStrategy(ModelBuildingRegressorStrategy):
    """K-Nearest Neighbors Regressor strategy."""

    def build_and_train_model(
        self, X_train: pd.DataFrame, y_train: pd.Series, **kwargs: Any
    ) -> KNeighborsRegressor:
        try:
            logger.info("Initializing KNN Regressor model.")
            model = KNeighborsRegressor(**kwargs)
            model.fit(X_train, y_train)
            logger.info("Model training completed.")
            return model
        except Exception as e:
            logger.error(f"KNeighborsRegressor training failed: {e}")
            raise


class SVRStrategy(ModelBuildingRegressorStrategy):
    """Support Vector Regressor strategy."""

    def build_and_train_model(
        self, X_train: pd.DataFrame, y_train: pd.Series, **kwargs: Any
    ) -> SVR:
        try:
            logger.info("Initializing SVR model.")
            model = SVR(**kwargs)
            model.fit(X_train, y_train)
            logger.info("Model training completed.")
            return model
        except Exception as e:
            logger.error(f"SVR training failed: {e}")
            raise


class RandomForestRegressorStrategy(ModelBuildingRegressorStrategy):
    """Random Forest Regressor strategy."""

    def build_and_train_model(
        self, X_train: pd.DataFrame, y_train: pd.Series, **kwargs: Any
    ) -> RandomForestRegressor:
        try:
            logger.info("Initializing Random Forest Regressor model.")
            model = RandomForestRegressor(**kwargs)
            model.fit(X_train, y_train)
            logger.info("Model training completed.")
            return model
        except Exception as e:
            logger.error(f"RandomForestRegressor training failed: {e}")
            raise


class GradientBoostingRegressorStrategy(ModelBuildingRegressorStrategy):
    """Gradient Boosting Regressor strategy."""

    def build_and_train_model(
        self, X_train: pd.DataFrame, y_train: pd.Series, **kwargs: Any
    ) -> GradientBoostingRegressor:
        try:
            logger.info("Initializing Gradient Boosting Regressor model.")
            model = GradientBoostingRegressor(**kwargs)
            model.fit(X_train, y_train)
            logger.info("Model training completed.")
            return model
        except Exception as e:
            logger.error(f"GradientBoostingRegressor training failed: {e}")
            raise


class ExtraTreesRegressorStrategy(ModelBuildingRegressorStrategy):
    """Extra Trees Regressor strategy."""

    def build_and_train_model(
        self, X_train: pd.DataFrame, y_train: pd.Series, **kwargs: Any
    ) -> ExtraTreesRegressor:
        try:
            logger.info("Initializing Extra Trees Regressor model.")
            model = ExtraTreesRegressor(**kwargs)
            model.fit(X_train, y_train)
            logger.info("Model training completed.")
            return model
        except Exception as e:
            logger.error(f"ExtraTreesRegressor training failed: {e}")
            raise


class AdaBoostRegressorStrategy(ModelBuildingRegressorStrategy):
    """AdaBoost Regressor strategy."""

    def build_and_train_model(
        self, X_train: pd.DataFrame, y_train: pd.Series, **kwargs: Any
    ) -> AdaBoostRegressor:
        try:
            logger.info("Initializing AdaBoost Regressor model.")
            model = AdaBoostRegressor(**kwargs)
            model.fit(X_train, y_train)
            logger.info("Model training completed.")
            return model
        except Exception as e:
            logger.error(f"AdaBoostRegressor training failed: {e}")
            raise


class XGBRegressorStrategy(ModelBuildingRegressorStrategy):
    """XGBoost Regressor strategy."""

    def build_and_train_model(
        self, X_train: pd.DataFrame, y_train: pd.Series, **kwargs: Any
    ) -> XGBRegressor:
        try:
            logger.info("Initializing XGBoost Regressor model.")
            model = XGBRegressor(**kwargs)
            model.fit(X_train, y_train)
            logger.info("Model training completed.")
            return model
        except Exception as e:
            logger.error(f"XGBRegressor training failed: {e}")
            raise


class LGBMRegressorStrategy(ModelBuildingRegressorStrategy):
    """LightGBM Regressor strategy."""

    def build_and_train_model(
        self, X_train: pd.DataFrame, y_train: pd.Series, **kwargs: Any
    ) -> LGBMRegressor:
        try:
            logger.info("Initializing LightGBM Regressor model.")
            model = LGBMRegressor(**kwargs)
            model.fit(X_train, y_train)
            logger.info("Model training completed.")
            return model
        except Exception as e:
            logger.error(f"LGBMRegressor training failed: {e}")
            raise


class CatBoostRegressorStrategy(ModelBuildingRegressorStrategy):
    """CatBoost Regressor strategy."""

    def build_and_train_model(
        self, X_train: pd.DataFrame, y_train: pd.Series, **kwargs: Any
    ) -> CatBoostRegressor:
        try:
            logger.info("Initializing CatBoost Regressor model.")
            model = CatBoostRegressor(**kwargs)
            model.fit(X_train, y_train)
            logger.info("Model training completed.")
            return model
        except Exception as e:
            logger.error(f"CatBoostRegressor training failed: {e}")
            raise


# ---------------------------------------------------------------------------
# ENSEMBLE — META (Stacking, Voting, Bagging)
# ---------------------------------------------------------------------------

class StackingRegressorStrategy(ModelBuildingRegressorStrategy):
    """
    Stacking Regressor strategy.

    StackingRegressor expects UNFITTED base estimators — it handles
    cross-validation internally to avoid data leakage.
    This strategy uses clone() to pass fresh unfitted models.

    Parameters
    ----------
    regressors      : {name: strategy} dict of base regressor strategies.
    final_estimator : Strategy for the meta-learner.
    cv              : Cross-validation folds (default 5).
    """

    def __init__(
        self,
        regressors: Dict[str, ModelBuildingRegressorStrategy],
        final_estimator: ModelBuildingRegressorStrategy,
        cv: int = 5,
    ):
        self.regressors      = regressors
        self.final_estimator = final_estimator
        self.cv              = cv

    def build_and_train_model(
        self, X_train: pd.DataFrame, y_train: pd.Series, **kwargs: Any
    ) -> StackingRegressor:
        try:
            logger.info("Initializing Stacking Regressor model.")

            # Unfitted base estimators — StackingRegressor fits them internally
            base_estimators = _strategies_to_unfitted_estimators(self.regressors)

            # Unfitted final estimator
            dummy_X      = X_train.iloc[:4].copy()
            dummy_y      = y_train.iloc[:4].copy()
            final_fitted = self.final_estimator.build_and_train_model(dummy_X, dummy_y)
            final_model  = clone(final_fitted)

            model = StackingRegressor(
                estimators=base_estimators,
                final_estimator=final_model,
                cv=self.cv,
            )
            model.fit(X_train, y_train)
            logger.info("Stacking Regressor training completed.")
            return model
        except Exception as e:
            logger.error(f"StackingRegressor training failed: {e}")
            raise


class BaggingRegressorStrategy(ModelBuildingRegressorStrategy):
    """Bagging Regressor strategy."""

    def build_and_train_model(
        self, X_train: pd.DataFrame, y_train: pd.Series, **kwargs: Any
    ) -> BaggingRegressor:
        try:
            logger.info("Initializing Bagging Regressor model.")
            model = BaggingRegressor(**kwargs)
            model.fit(X_train, y_train)
            logger.info("Model training completed.")
            return model
        except Exception as e:
            logger.error(f"BaggingRegressor training failed: {e}")
            raise


class VotingRegressorStrategy(ModelBuildingRegressorStrategy):
    """
    Voting Regressor strategy.

    VotingRegressor expects UNFITTED base estimators — it fits them
    internally on the full training data.

    Parameters
    ----------
    regressors : {name: strategy} dict of regressor strategies to average.
    """

    def __init__(self, regressors: Dict[str, ModelBuildingRegressorStrategy]):
        self.regressors = regressors

    def build_and_train_model(
        self, X_train: pd.DataFrame, y_train: pd.Series, **kwargs: Any
    ) -> VotingRegressor:
        try:
            logger.info("Initializing Voting Regressor model.")

            # Pass unfitted estimators — VotingRegressor fits them internally
            base_estimators = _strategies_to_unfitted_estimators(self.regressors)
            model = VotingRegressor(estimators=base_estimators)
            model.fit(X_train, y_train)
            logger.info("Voting Regressor training completed.")
            return model
        except Exception as e:
            logger.error(f"VotingRegressor training failed: {e}")
            raise


# ---------------------------------------------------------------------------
# Context Class
# ---------------------------------------------------------------------------

class ModelBuilder:
    """
    Context class using the Strategy pattern for regression.

    Usage
    -----
    builder = ModelBuilder(RandomForestRegressorStrategy())
    model   = builder.build_and_train(X_train, y_train, n_estimators=100)
    r2      = model.score(X_test, y_test)

    builder.set_strategy(XGBRegressorStrategy())
    model2  = builder.build_and_train(X_train, y_train)
    """

    def __init__(self, strategy: ModelBuildingRegressorStrategy):
        if not isinstance(strategy, ModelBuildingRegressorStrategy):
            raise TypeError(
                f"strategy must be a ModelBuildingRegressorStrategy, "
                f"got {type(strategy).__name__}."
            )
        self._strategy = strategy
        logger.info(
            f"ModelBuilder initialised with {type(strategy).__name__}."
        )

    def set_strategy(self, strategy: ModelBuildingRegressorStrategy) -> None:
        """Hot-swap the active strategy."""
        if not isinstance(strategy, ModelBuildingRegressorStrategy):
            raise TypeError(
                f"strategy must be a ModelBuildingRegressorStrategy, "
                f"got {type(strategy).__name__}."
            )
        logger.info(f"Strategy switched to {type(strategy).__name__}.")
        self._strategy = strategy

    def build_and_train(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        **kwargs: Any,
    ) -> RegressorMixin:
        """
        Build and train a regression model using the active strategy.

        Parameters
        ----------
        X_train : Training feature matrix.
        y_train : Training target values.
        **kwargs: Forwarded to the model constructor.

        Returns
        -------
        RegressorMixin : Trained model.
        """
        try:
            return self._strategy.build_and_train_model(
                X_train, y_train, **kwargs
            )
        except Exception as e:
            logger.error(f"ModelBuilder.build_and_train failed: {e}")
            raise


# ---------------------------------------------------------------------------
# Example usage
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    """
    from sklearn.datasets import fetch_california_housing
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import r2_score, mean_squared_error
    import pandas as pd

    data = fetch_california_housing()
    X = pd.DataFrame(data.data, columns=data.feature_names)
    y = pd.Series(data.target, name="Price")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # Linear Regression
    builder = ModelBuilder(LinearRegressionStrategy())
    model = builder.build_and_train(X_train, y_train)
    print(f"Linear  R2: {r2_score(y_test, model.predict(X_test)):.4f}")

    # Random Forest
    builder.set_strategy(RandomForestRegressorStrategy())
    model = builder.build_and_train(X_train, y_train, n_estimators=100, random_state=42)
    print(f"RF      R2: {r2_score(y_test, model.predict(X_test)):.4f}")

    # Ridge
    builder.set_strategy(RidgeRegressionStrategy())
    model = builder.build_and_train(X_train, y_train, alpha=1.0)
    print(f"Ridge   R2: {r2_score(y_test, model.predict(X_test)):.4f}")

    # Voting (unfitted estimators — correct)
    voting = VotingRegressorStrategy({
        "lr":  LinearRegressionStrategy(),
        "rf":  RandomForestRegressorStrategy(),
        "knn": KNeighborsRegressorStrategy(),
    })
    builder.set_strategy(voting)
    model = builder.build_and_train(X_train, y_train)
    print(f"Voting  R2: {r2_score(y_test, model.predict(X_test)):.4f}")

    # Stacking (unfitted estimators + cv)
    stacking = StackingRegressorStrategy(
        regressors={"lr": LinearRegressionStrategy(), "rf": RandomForestRegressorStrategy()},
        final_estimator=RidgeRegressionStrategy(),
        cv=5,
    )
    builder.set_strategy(stacking)
    model = builder.build_and_train(X_train, y_train)
    print(f"Stacking R2: {r2_score(y_test, model.predict(X_test)):.4f}")
    """
    pass
