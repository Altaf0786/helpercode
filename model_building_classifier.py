"""
Model Building Classifier Module

Strategy pattern implementation for classification models.

Models supported (22 strategies):
- Linear/GLM : LogisticRegression, RidgeClassifier, SGDClassifier,
               PassiveAggressiveClassifier
- SVM        : SVC
- Tree       : DecisionTreeClassifier
- Neighbours : KNeighborsClassifier
- Naive Bayes: GaussianNB, BernoulliNB, MultinomialNB
- Discriminant: LinearDiscriminantAnalysis, QuadraticDiscriminantAnalysis
- Neural net : MLPClassifier
- Ensemble – Bagging  : RandomForestClassifier, ExtraTreesClassifier,
                        BaggingClassifier
- Ensemble – Boosting : GradientBoostingClassifier, AdaBoostClassifier,
                        XGBClassifier, LGBMClassifier, CatBoostClassifier
- Ensemble – Meta     : StackingClassifier, VotingClassifier
"""

import logging
from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd
from sklearn.base import ClassifierMixin
from sklearn.linear_model import (
    LogisticRegression,
    RidgeClassifier,
    SGDClassifier,
    PassiveAggressiveClassifier,
)
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB, BernoulliNB, MultinomialNB
# Correct imports — LDA/QDA are deprecated aliases since sklearn 0.17
from sklearn.discriminant_analysis import (
    LinearDiscriminantAnalysis,
    QuadraticDiscriminantAnalysis,
)
from sklearn.neural_network import MLPClassifier
from sklearn.ensemble import (
    RandomForestClassifier,
    ExtraTreesClassifier,
    BaggingClassifier,
    GradientBoostingClassifier,
    AdaBoostClassifier,
    StackingClassifier,
    VotingClassifier,
)
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier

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

class ModelBuildingClassifierStrategy(ABC):
    """
    Abstract base class for all classification model strategies.
    Every concrete strategy must implement build_and_train_model().
    """

    @abstractmethod
    def build_and_train_model(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        **kwargs: Any,
    ) -> ClassifierMixin:
        """
        Build and train a classification model.

        Parameters
        ----------
        X_train : Training feature matrix.
        y_train : Training target labels.
        **kwargs: Additional parameters forwarded to the model constructor.

        Returns
        -------
        ClassifierMixin : Trained model instance.
        """
        pass


# ---------------------------------------------------------------------------
# Helper — builds a named estimator list from strategy dict
# Used internally by Stacking and Voting strategies
# ---------------------------------------------------------------------------

def _strategies_to_unfitted_estimators(
    strategies: Dict[str, "ModelBuildingClassifierStrategy"],
) -> List[Tuple[str, ClassifierMixin]]:
    """
    Convert a {name: strategy} dict to a list of (name, unfitted_estimator)
    tuples suitable for StackingClassifier / VotingClassifier.

    StackingClassifier and VotingClassifier expect UNFITTED estimators —
    they handle their own internal cross-validation fitting.
    Passing pre-trained models bypasses cross-validation and gives wrong results.
    """
    result = []
    for name, strategy in strategies.items():
        # Instantiate a fresh unfitted model by calling build_and_train on a
        # tiny dummy dataset, then clone to get an unfitted copy
        from sklearn.base import clone
        import numpy as np
        dummy_X = pd.DataFrame({"f": [0.0, 1.0, 0.0, 1.0]})
        dummy_y = pd.Series([0, 1, 0, 1])
        fitted  = strategy.build_and_train_model(dummy_X, dummy_y)
        result.append((name, clone(fitted)))
    return result


# ---------------------------------------------------------------------------
# LINEAR / GLM CLASSIFIERS
# ---------------------------------------------------------------------------

class LogisticRegressionStrategy(ModelBuildingClassifierStrategy):
    """Logistic Regression classifier strategy."""

    def build_and_train_model(
        self, X_train: pd.DataFrame, y_train: pd.Series, **kwargs: Any
    ) -> LogisticRegression:
        try:
            logger.info("Initializing Logistic Regression classifier.")
            model = LogisticRegression(**kwargs)
            model.fit(X_train, y_train)
            logger.info("Model training completed.")
            return model
        except Exception as e:
            logger.error(f"LogisticRegression training failed: {e}")
            raise


class RidgeClassifierStrategy(ModelBuildingClassifierStrategy):
    """Ridge Classifier strategy."""

    def build_and_train_model(
        self, X_train: pd.DataFrame, y_train: pd.Series, **kwargs: Any
    ) -> RidgeClassifier:
        try:
            logger.info("Initializing Ridge Classifier.")
            model = RidgeClassifier(**kwargs)
            model.fit(X_train, y_train)
            logger.info("Model training completed.")
            return model
        except Exception as e:
            logger.error(f"RidgeClassifier training failed: {e}")
            raise


class SGDClassifierStrategy(ModelBuildingClassifierStrategy):
    """Stochastic Gradient Descent Classifier strategy."""

    def build_and_train_model(
        self, X_train: pd.DataFrame, y_train: pd.Series, **kwargs: Any
    ) -> SGDClassifier:
        try:
            logger.info("Initializing SGD Classifier.")
            model = SGDClassifier(**kwargs)
            model.fit(X_train, y_train)
            logger.info("Model training completed.")
            return model
        except Exception as e:
            logger.error(f"SGDClassifier training failed: {e}")
            raise


class PassiveAggressiveClassifierStrategy(ModelBuildingClassifierStrategy):
    """Passive-Aggressive Classifier strategy."""

    def build_and_train_model(
        self, X_train: pd.DataFrame, y_train: pd.Series, **kwargs: Any
    ) -> PassiveAggressiveClassifier:
        try:
            logger.info("Initializing Passive-Aggressive Classifier.")
            model = PassiveAggressiveClassifier(**kwargs)
            model.fit(X_train, y_train)
            logger.info("Model training completed.")
            return model
        except Exception as e:
            logger.error(f"PassiveAggressiveClassifier training failed: {e}")
            raise


# ---------------------------------------------------------------------------
# SUPPORT VECTOR CLASSIFIER
# ---------------------------------------------------------------------------

class SVCStrategy(ModelBuildingClassifierStrategy):
    """Support Vector Classifier strategy."""

    def build_and_train_model(
        self, X_train: pd.DataFrame, y_train: pd.Series, **kwargs: Any
    ) -> SVC:
        try:
            logger.info("Initializing Support Vector Classifier.")
            model = SVC(**kwargs)
            model.fit(X_train, y_train)
            logger.info("Model training completed.")
            return model
        except Exception as e:
            logger.error(f"SVC training failed: {e}")
            raise


# ---------------------------------------------------------------------------
# DECISION TREE
# ---------------------------------------------------------------------------

class DecisionTreeClassifierStrategy(ModelBuildingClassifierStrategy):
    """Decision Tree Classifier strategy."""

    def build_and_train_model(
        self, X_train: pd.DataFrame, y_train: pd.Series, **kwargs: Any
    ) -> DecisionTreeClassifier:
        try:
            logger.info("Initializing Decision Tree Classifier.")
            model = DecisionTreeClassifier(**kwargs)
            model.fit(X_train, y_train)
            logger.info("Model training completed.")
            return model
        except Exception as e:
            logger.error(f"DecisionTreeClassifier training failed: {e}")
            raise


# ---------------------------------------------------------------------------
# K-NEIGHBORS
# ---------------------------------------------------------------------------

class KNeighborsClassifierStrategy(ModelBuildingClassifierStrategy):
    """K-Nearest Neighbors Classifier strategy."""

    def build_and_train_model(
        self, X_train: pd.DataFrame, y_train: pd.Series, **kwargs: Any
    ) -> KNeighborsClassifier:
        try:
            logger.info("Initializing KNN Classifier.")
            model = KNeighborsClassifier(**kwargs)
            model.fit(X_train, y_train)
            logger.info("Model training completed.")
            return model
        except Exception as e:
            logger.error(f"KNeighborsClassifier training failed: {e}")
            raise


# ---------------------------------------------------------------------------
# NAIVE BAYES
# ---------------------------------------------------------------------------

class GaussianNBStrategy(ModelBuildingClassifierStrategy):
    """Gaussian Naive Bayes Classifier strategy."""

    def build_and_train_model(
        self, X_train: pd.DataFrame, y_train: pd.Series, **kwargs: Any
    ) -> GaussianNB:
        try:
            logger.info("Initializing Gaussian Naive Bayes Classifier.")
            model = GaussianNB(**kwargs)
            model.fit(X_train, y_train)
            logger.info("Model training completed.")
            return model
        except Exception as e:
            logger.error(f"GaussianNB training failed: {e}")
            raise


class BernoulliNBStrategy(ModelBuildingClassifierStrategy):
    """Bernoulli Naive Bayes Classifier strategy."""

    def build_and_train_model(
        self, X_train: pd.DataFrame, y_train: pd.Series, **kwargs: Any
    ) -> BernoulliNB:
        try:
            logger.info("Initializing Bernoulli Naive Bayes Classifier.")
            model = BernoulliNB(**kwargs)
            model.fit(X_train, y_train)
            logger.info("Model training completed.")
            return model
        except Exception as e:
            logger.error(f"BernoulliNB training failed: {e}")
            raise


class MultinomialNBStrategy(ModelBuildingClassifierStrategy):
    """Multinomial Naive Bayes Classifier strategy."""

    def build_and_train_model(
        self, X_train: pd.DataFrame, y_train: pd.Series, **kwargs: Any
    ) -> MultinomialNB:
        try:
            logger.info("Initializing Multinomial Naive Bayes Classifier.")
            model = MultinomialNB(**kwargs)
            model.fit(X_train, y_train)
            logger.info("Model training completed.")
            return model
        except Exception as e:
            logger.error(f"MultinomialNB training failed: {e}")
            raise


# ---------------------------------------------------------------------------
# DISCRIMINANT ANALYSIS
# ---------------------------------------------------------------------------

class LDAStrategy(ModelBuildingClassifierStrategy):
    """Linear Discriminant Analysis Classifier strategy."""

    def build_and_train_model(
        self, X_train: pd.DataFrame, y_train: pd.Series, **kwargs: Any
    ) -> LinearDiscriminantAnalysis:
        try:
            logger.info("Initializing Linear Discriminant Analysis Classifier.")
            model = LinearDiscriminantAnalysis(**kwargs)
            model.fit(X_train, y_train)
            logger.info("Model training completed.")
            return model
        except Exception as e:
            logger.error(f"LDA training failed: {e}")
            raise


class QDAStrategy(ModelBuildingClassifierStrategy):
    """Quadratic Discriminant Analysis Classifier strategy."""

    def build_and_train_model(
        self, X_train: pd.DataFrame, y_train: pd.Series, **kwargs: Any
    ) -> QuadraticDiscriminantAnalysis:
        try:
            logger.info("Initializing Quadratic Discriminant Analysis Classifier.")
            model = QuadraticDiscriminantAnalysis(**kwargs)
            model.fit(X_train, y_train)
            logger.info("Model training completed.")
            return model
        except Exception as e:
            logger.error(f"QDA training failed: {e}")
            raise


# ---------------------------------------------------------------------------
# NEURAL NETWORK
# ---------------------------------------------------------------------------

class MLPClassifierStrategy(ModelBuildingClassifierStrategy):
    """Multi-layer Perceptron Classifier strategy."""

    def build_and_train_model(
        self, X_train: pd.DataFrame, y_train: pd.Series, **kwargs: Any
    ) -> MLPClassifier:
        try:
            logger.info("Initializing MLP Classifier.")
            model = MLPClassifier(**kwargs)
            model.fit(X_train, y_train)
            logger.info("Model training completed.")
            return model
        except Exception as e:
            logger.error(f"MLPClassifier training failed: {e}")
            raise


# ---------------------------------------------------------------------------
# ENSEMBLE — BAGGING
# ---------------------------------------------------------------------------

class RandomForestClassifierStrategy(ModelBuildingClassifierStrategy):
    """Random Forest Classifier strategy."""

    def build_and_train_model(
        self, X_train: pd.DataFrame, y_train: pd.Series, **kwargs: Any
    ) -> RandomForestClassifier:
        try:
            logger.info("Initializing Random Forest Classifier.")
            model = RandomForestClassifier(**kwargs)
            model.fit(X_train, y_train)
            logger.info("Model training completed.")
            return model
        except Exception as e:
            logger.error(f"RandomForestClassifier training failed: {e}")
            raise


class ExtraTreesClassifierStrategy(ModelBuildingClassifierStrategy):
    """Extra Trees Classifier strategy."""

    def build_and_train_model(
        self, X_train: pd.DataFrame, y_train: pd.Series, **kwargs: Any
    ) -> ExtraTreesClassifier:
        try:
            logger.info("Initializing Extra Trees Classifier.")
            model = ExtraTreesClassifier(**kwargs)
            model.fit(X_train, y_train)
            logger.info("Model training completed.")
            return model
        except Exception as e:
            logger.error(f"ExtraTreesClassifier training failed: {e}")
            raise


class BaggingClassifierStrategy(ModelBuildingClassifierStrategy):
    """Bagging Classifier strategy."""

    def build_and_train_model(
        self, X_train: pd.DataFrame, y_train: pd.Series, **kwargs: Any
    ) -> BaggingClassifier:
        try:
            logger.info("Initializing Bagging Classifier.")
            model = BaggingClassifier(**kwargs)
            model.fit(X_train, y_train)
            logger.info("Model training completed.")
            return model
        except Exception as e:
            logger.error(f"BaggingClassifier training failed: {e}")
            raise


# ---------------------------------------------------------------------------
# ENSEMBLE — BOOSTING
# ---------------------------------------------------------------------------

class GradientBoostingClassifierStrategy(ModelBuildingClassifierStrategy):
    """Gradient Boosting Classifier strategy."""

    def build_and_train_model(
        self, X_train: pd.DataFrame, y_train: pd.Series, **kwargs: Any
    ) -> GradientBoostingClassifier:
        try:
            logger.info("Initializing Gradient Boosting Classifier.")
            model = GradientBoostingClassifier(**kwargs)
            model.fit(X_train, y_train)
            logger.info("Model training completed.")
            return model
        except Exception as e:
            logger.error(f"GradientBoostingClassifier training failed: {e}")
            raise


class AdaBoostClassifierStrategy(ModelBuildingClassifierStrategy):
    """AdaBoost Classifier strategy."""

    def build_and_train_model(
        self, X_train: pd.DataFrame, y_train: pd.Series, **kwargs: Any
    ) -> AdaBoostClassifier:
        try:
            logger.info("Initializing AdaBoost Classifier.")
            model = AdaBoostClassifier(**kwargs)
            model.fit(X_train, y_train)
            logger.info("Model training completed.")
            return model
        except Exception as e:
            logger.error(f"AdaBoostClassifier training failed: {e}")
            raise


class XGBClassifierStrategy(ModelBuildingClassifierStrategy):
    """XGBoost Classifier strategy."""

    def build_and_train_model(
        self, X_train: pd.DataFrame, y_train: pd.Series, **kwargs: Any
    ) -> XGBClassifier:
        try:
            logger.info("Initializing XGBoost Classifier.")
            model = XGBClassifier(**kwargs)
            model.fit(X_train, y_train)
            logger.info("Model training completed.")
            return model
        except Exception as e:
            logger.error(f"XGBClassifier training failed: {e}")
            raise


class LGBMClassifierStrategy(ModelBuildingClassifierStrategy):
    """LightGBM Classifier strategy."""

    def build_and_train_model(
        self, X_train: pd.DataFrame, y_train: pd.Series, **kwargs: Any
    ) -> LGBMClassifier:
        try:
            logger.info("Initializing LightGBM Classifier.")
            model = LGBMClassifier(**kwargs)
            model.fit(X_train, y_train)
            logger.info("Model training completed.")
            return model
        except Exception as e:
            logger.error(f"LGBMClassifier training failed: {e}")
            raise


class CatBoostClassifierStrategy(ModelBuildingClassifierStrategy):
    """CatBoost Classifier strategy."""

    def build_and_train_model(
        self, X_train: pd.DataFrame, y_train: pd.Series, **kwargs: Any
    ) -> CatBoostClassifier:
        try:
            logger.info("Initializing CatBoost Classifier.")
            model = CatBoostClassifier(**kwargs)
            model.fit(X_train, y_train)
            logger.info("Model training completed.")
            return model
        except Exception as e:
            logger.error(f"CatBoostClassifier training failed: {e}")
            raise


# ---------------------------------------------------------------------------
# ENSEMBLE — META (Stacking, Voting)
# ---------------------------------------------------------------------------

class StackingClassifierStrategy(ModelBuildingClassifierStrategy):
    """
    Stacking Classifier strategy.

    StackingClassifier expects UNFITTED base estimators — it handles
    cross-validation internally to avoid data leakage.
    This strategy clones unfitted models from each base strategy.

    Parameters
    ----------
    classifiers     : {name: strategy} dict of base classifier strategies.
    final_estimator : Strategy for the meta-learner.
    cv              : Cross-validation folds for stacking (default 5).
    """

    def __init__(
        self,
        classifiers: Dict[str, ModelBuildingClassifierStrategy],
        final_estimator: ModelBuildingClassifierStrategy,
        cv: int = 5,
    ):
        self.classifiers     = classifiers
        self.final_estimator = final_estimator
        self.cv              = cv

    def build_and_train_model(
        self, X_train: pd.DataFrame, y_train: pd.Series, **kwargs: Any
    ) -> StackingClassifier:
        try:
            logger.info("Initializing Stacking Classifier.")
            from sklearn.base import clone

            # Build unfitted estimators for base models
            base_estimators = _strategies_to_unfitted_estimators(self.classifiers)

            # Build unfitted final estimator
            dummy_X = X_train.iloc[:4].copy()
            dummy_y = y_train.iloc[:4].copy()
            final_fitted   = self.final_estimator.build_and_train_model(dummy_X, dummy_y)
            final_unfitted = clone(final_fitted)

            model = StackingClassifier(
                estimators=base_estimators,
                final_estimator=final_unfitted,
                cv=self.cv,
            )
            model.fit(X_train, y_train)
            logger.info("Stacking Classifier training completed.")
            return model
        except Exception as e:
            logger.error(f"StackingClassifier training failed: {e}")
            raise


class VotingClassifierStrategy(ModelBuildingClassifierStrategy):
    """
    Voting Classifier strategy (soft or hard voting).

    VotingClassifier expects UNFITTED base estimators — it fits them
    internally on the full training data.

    Parameters
    ----------
    classifiers : {name: strategy} dict of classifier strategies.
    voting      : 'hard' (majority label) or 'soft' (average probabilities).
                  Default 'soft'.
    """

    def __init__(
        self,
        classifiers: Dict[str, ModelBuildingClassifierStrategy],
        voting: str = "soft",
    ):
        if voting not in ("hard", "soft"):
            raise ValueError("voting must be 'hard' or 'soft'.")
        self.classifiers = classifiers
        self.voting      = voting

    def build_and_train_model(
        self, X_train: pd.DataFrame, y_train: pd.Series, **kwargs: Any
    ) -> VotingClassifier:
        try:
            logger.info(
                f"Initializing Voting Classifier (voting='{self.voting}')."
            )
            # Pass unfitted estimators — VotingClassifier fits them internally
            base_estimators = _strategies_to_unfitted_estimators(self.classifiers)
            model = VotingClassifier(
                estimators=base_estimators,
                voting=self.voting,
            )
            model.fit(X_train, y_train)
            logger.info("Voting Classifier training completed.")
            return model
        except Exception as e:
            logger.error(f"VotingClassifier training failed: {e}")
            raise


# ---------------------------------------------------------------------------
# Context Class
# ---------------------------------------------------------------------------

class ClassifierBuilder:
    """
    Context class using the Strategy pattern for classification.

    Usage
    -----
    builder = ClassifierBuilder(RandomForestClassifierStrategy())
    model   = builder.build_and_train(X_train, y_train, n_estimators=100)
    acc     = model.score(X_test, y_test)

    builder.set_strategy(XGBClassifierStrategy())
    model2 = builder.build_and_train(X_train, y_train)
    """

    def __init__(self, strategy: ModelBuildingClassifierStrategy):
        if not isinstance(strategy, ModelBuildingClassifierStrategy):
            raise TypeError(
                f"strategy must be a ModelBuildingClassifierStrategy, "
                f"got {type(strategy).__name__}."
            )
        self._strategy = strategy
        logger.info(
            f"ClassifierBuilder initialised with {type(strategy).__name__}."
        )

    def set_strategy(self, strategy: ModelBuildingClassifierStrategy) -> None:
        """Hot-swap the active strategy."""
        if not isinstance(strategy, ModelBuildingClassifierStrategy):
            raise TypeError(
                f"strategy must be a ModelBuildingClassifierStrategy, "
                f"got {type(strategy).__name__}."
            )
        logger.info(f"Strategy switched to {type(strategy).__name__}.")
        self._strategy = strategy

    def build_and_train(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        **kwargs: Any,
    ) -> ClassifierMixin:
        """
        Build and train a classifier using the active strategy.

        Parameters
        ----------
        X_train : Training feature matrix.
        y_train : Training target labels.
        **kwargs: Forwarded to the model constructor.

        Returns
        -------
        ClassifierMixin : Trained model.
        """
        try:
            return self._strategy.build_and_train_model(
                X_train, y_train, **kwargs
            )
        except Exception as e:
            logger.error(f"ClassifierBuilder.build_and_train failed: {e}")
            raise


# ---------------------------------------------------------------------------
# Example usage
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    """
    from sklearn.datasets import load_iris
    from sklearn.model_selection import train_test_split
    import pandas as pd

    data = load_iris()
    X = pd.DataFrame(data.data, columns=data.feature_names)
    y = pd.Series(data.target, name="Species")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # Logistic Regression
    builder = ClassifierBuilder(LogisticRegressionStrategy())
    model = builder.build_and_train(X_train, y_train, max_iter=1000)
    print(f"LR Accuracy   : {model.score(X_test, y_test):.4f}")

    # Random Forest
    builder.set_strategy(RandomForestClassifierStrategy())
    model = builder.build_and_train(X_train, y_train, n_estimators=100, random_state=42)
    print(f"RF Accuracy   : {model.score(X_test, y_test):.4f}")

    # LDA (correct import — not deprecated alias)
    builder.set_strategy(LDAStrategy())
    model = builder.build_and_train(X_train, y_train)
    print(f"LDA Accuracy  : {model.score(X_test, y_test):.4f}")

    # Voting (soft) — unfitted estimators passed correctly
    voting_strategy = VotingClassifierStrategy(
        classifiers={
            "lr":  LogisticRegressionStrategy(),
            "rf":  RandomForestClassifierStrategy(),
            "knn": KNeighborsClassifierStrategy(),
        },
        voting="soft",
    )
    builder.set_strategy(voting_strategy)
    model = builder.build_and_train(X_train, y_train)
    print(f"Voting Accuracy: {model.score(X_test, y_test):.4f}")
    """
    pass
