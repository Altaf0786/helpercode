"""
Model Building Classifier Module

This module provides a Strategy pattern implementation for various classification models.
Each classifier strategy encapsulates model initialization, training, and error handling.

Models supported (20 strategies):
- Linear/GLM: LogisticRegression, RidgeClassifier, SGDClassifier, PassiveAggressiveClassifier
- SVM: SVC
- Tree-based: DecisionTreeClassifier
- Neighbours: KNeighborsClassifier
- Naive Bayes: GaussianNB, BernoulliNB, MultinomialNB
- Discriminant Analysis: LDA, QDA
- Neural networks: MLPClassifier
- Ensemble – Bagging: RandomForestClassifier, ExtraTreesClassifier, BaggingClassifier
- Ensemble – Boosting: GradientBoostingClassifier, AdaBoostClassifier, XGBClassifier, LGBMClassifier, CatBoostClassifier
- Ensemble – Meta: StackingClassifier, VotingClassifier
"""

import logging
from abc import ABC, abstractmethod
from typing import Any, Dict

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
from sklearn.discriminant_analysis import LDA, QDA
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

# Setup logging configuration
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


# Abstract Base Class for Classifier Strategy
class ModelBuildingClassifierStrategy(ABC):
    """
    Abstract base class defining the interface for all classification model strategies.
    
    Every concrete strategy must implement build_and_train_model() method.
    """

    @abstractmethod
    def build_and_train_model(
        self, X_train: pd.DataFrame, y_train: pd.Series, **kwargs: Any
    ) -> ClassifierMixin:
        """
        Build and train a classification model.

        Parameters:
        -----------
        X_train : pd.DataFrame
            Training feature matrix.
        y_train : pd.Series
            Training target labels.
        **kwargs : Any
            Additional parameters to pass to the model.

        Returns:
        --------
        ClassifierMixin
            Trained classification model instance.

        Raises:
        -------
        Exception
            If model training fails.
        """
        pass


# ============================================================================
# LINEAR / GLM CLASSIFIERS
# ============================================================================

class LogisticRegressionStrategy(ModelBuildingClassifierStrategy):
    """Logistic Regression classification strategy."""

    def build_and_train_model(
        self, X_train: pd.DataFrame, y_train: pd.Series, **kwargs: Any
    ) -> LogisticRegression:
        """Train a Logistic Regression classifier."""
        try:
            logger.info("Initializing Logistic Regression classifier.")
            model = LogisticRegression(**kwargs)
            model.fit(X_train, y_train)
            logger.info("Model training completed.")
            return model
        except Exception as e:
            logger.error(f"Error in training Logistic Regression classifier: {e}")
            raise


class RidgeClassifierStrategy(ModelBuildingClassifierStrategy):
    """Ridge Classifier strategy."""

    def build_and_train_model(
        self, X_train: pd.DataFrame, y_train: pd.Series, **kwargs: Any
    ) -> RidgeClassifier:
        """Train a Ridge classifier."""
        try:
            logger.info("Initializing Ridge Classifier.")
            model = RidgeClassifier(**kwargs)
            model.fit(X_train, y_train)
            logger.info("Model training completed.")
            return model
        except Exception as e:
            logger.error(f"Error in training Ridge Classifier: {e}")
            raise


class SGDClassifierStrategy(ModelBuildingClassifierStrategy):
    """Stochastic Gradient Descent Classifier strategy."""

    def build_and_train_model(
        self, X_train: pd.DataFrame, y_train: pd.Series, **kwargs: Any
    ) -> SGDClassifier:
        """Train an SGD classifier."""
        try:
            logger.info("Initializing SGD Classifier.")
            model = SGDClassifier(**kwargs)
            model.fit(X_train, y_train)
            logger.info("Model training completed.")
            return model
        except Exception as e:
            logger.error(f"Error in training SGD Classifier: {e}")
            raise


class PassiveAggressiveClassifierStrategy(ModelBuildingClassifierStrategy):
    """Passive-Aggressive Classifier strategy."""

    def build_and_train_model(
        self, X_train: pd.DataFrame, y_train: pd.Series, **kwargs: Any
    ) -> PassiveAggressiveClassifier:
        """Train a Passive-Aggressive classifier."""
        try:
            logger.info("Initializing Passive-Aggressive Classifier.")
            model = PassiveAggressiveClassifier(**kwargs)
            model.fit(X_train, y_train)
            logger.info("Model training completed.")
            return model
        except Exception as e:
            logger.error(f"Error in training Passive-Aggressive Classifier: {e}")
            raise


# ============================================================================
# SUPPORT VECTOR CLASSIFIER
# ============================================================================

class SVCStrategy(ModelBuildingClassifierStrategy):
    """Support Vector Classifier strategy."""

    def build_and_train_model(
        self, X_train: pd.DataFrame, y_train: pd.Series, **kwargs: Any
    ) -> SVC:
        """Train an SVM classifier."""
        try:
            logger.info("Initializing Support Vector Classifier (SVM).")
            model = SVC(**kwargs)
            model.fit(X_train, y_train)
            logger.info("Model training completed.")
            return model
        except Exception as e:
            logger.error(f"Error in training SVM Classifier: {e}")
            raise


# ============================================================================
# DECISION TREE CLASSIFIER
# ============================================================================

class DecisionTreeClassifierStrategy(ModelBuildingClassifierStrategy):
    """Decision Tree Classifier strategy."""

    def build_and_train_model(
        self, X_train: pd.DataFrame, y_train: pd.Series, **kwargs: Any
    ) -> DecisionTreeClassifier:
        """Train a Decision Tree classifier."""
        try:
            logger.info("Initializing Decision Tree Classifier.")
            model = DecisionTreeClassifier(**kwargs)
            model.fit(X_train, y_train)
            logger.info("Model training completed.")
            return model
        except Exception as e:
            logger.error(f"Error in training Decision Tree Classifier: {e}")
            raise


# ============================================================================
# K-NEIGHBORS CLASSIFIER
# ============================================================================

class KNeighborsClassifierStrategy(ModelBuildingClassifierStrategy):
    """K-Nearest Neighbors Classifier strategy."""

    def build_and_train_model(
        self, X_train: pd.DataFrame, y_train: pd.Series, **kwargs: Any
    ) -> KNeighborsClassifier:
        """Train a KNN classifier."""
        try:
            logger.info("Initializing K-Nearest Neighbors Classifier.")
            model = KNeighborsClassifier(**kwargs)
            model.fit(X_train, y_train)
            logger.info("Model training completed.")
            return model
        except Exception as e:
            logger.error(f"Error in training KNN Classifier: {e}")
            raise


# ============================================================================
# NAIVE BAYES CLASSIFIERS
# ============================================================================

class GaussianNBStrategy(ModelBuildingClassifierStrategy):
    """Gaussian Naive Bayes Classifier strategy."""

    def build_and_train_model(
        self, X_train: pd.DataFrame, y_train: pd.Series, **kwargs: Any
    ) -> GaussianNB:
        """Train a Gaussian Naive Bayes classifier."""
        try:
            logger.info("Initializing Gaussian Naive Bayes Classifier.")
            model = GaussianNB(**kwargs)
            model.fit(X_train, y_train)
            logger.info("Model training completed.")
            return model
        except Exception as e:
            logger.error(f"Error in training Gaussian Naive Bayes Classifier: {e}")
            raise


class BernoulliNBStrategy(ModelBuildingClassifierStrategy):
    """Bernoulli Naive Bayes Classifier strategy."""

    def build_and_train_model(
        self, X_train: pd.DataFrame, y_train: pd.Series, **kwargs: Any
    ) -> BernoulliNB:
        """Train a Bernoulli Naive Bayes classifier."""
        try:
            logger.info("Initializing Bernoulli Naive Bayes Classifier.")
            model = BernoulliNB(**kwargs)
            model.fit(X_train, y_train)
            logger.info("Model training completed.")
            return model
        except Exception as e:
            logger.error(f"Error in training Bernoulli Naive Bayes Classifier: {e}")
            raise


class MultinomialNBStrategy(ModelBuildingClassifierStrategy):
    """Multinomial Naive Bayes Classifier strategy."""

    def build_and_train_model(
        self, X_train: pd.DataFrame, y_train: pd.Series, **kwargs: Any
    ) -> MultinomialNB:
        """Train a Multinomial Naive Bayes classifier."""
        try:
            logger.info("Initializing Multinomial Naive Bayes Classifier.")
            model = MultinomialNB(**kwargs)
            model.fit(X_train, y_train)
            logger.info("Model training completed.")
            return model
        except Exception as e:
            logger.error(f"Error in training Multinomial Naive Bayes Classifier: {e}")
            raise


# ============================================================================
# DISCRIMINANT ANALYSIS CLASSIFIERS
# ============================================================================

class LDAStrategy(ModelBuildingClassifierStrategy):
    """Linear Discriminant Analysis Classifier strategy."""

    def build_and_train_model(
        self, X_train: pd.DataFrame, y_train: pd.Series, **kwargs: Any
    ) -> LDA:
        """Train an LDA classifier."""
        try:
            logger.info("Initializing Linear Discriminant Analysis Classifier.")
            model = LDA(**kwargs)
            model.fit(X_train, y_train)
            logger.info("Model training completed.")
            return model
        except Exception as e:
            logger.error(f"Error in training LDA Classifier: {e}")
            raise


class QDAStrategy(ModelBuildingClassifierStrategy):
    """Quadratic Discriminant Analysis Classifier strategy."""

    def build_and_train_model(
        self, X_train: pd.DataFrame, y_train: pd.Series, **kwargs: Any
    ) -> QDA:
        """Train a QDA classifier."""
        try:
            logger.info("Initializing Quadratic Discriminant Analysis Classifier.")
            model = QDA(**kwargs)
            model.fit(X_train, y_train)
            logger.info("Model training completed.")
            return model
        except Exception as e:
            logger.error(f"Error in training QDA Classifier: {e}")
            raise


# ============================================================================
# NEURAL NETWORK CLASSIFIER
# ============================================================================

class MLPClassifierStrategy(ModelBuildingClassifierStrategy):
    """Multi-layer Perceptron Classifier strategy."""

    def build_and_train_model(
        self, X_train: pd.DataFrame, y_train: pd.Series, **kwargs: Any
    ) -> MLPClassifier:
        """Train an MLP classifier."""
        try:
            logger.info("Initializing MLP Classifier.")
            model = MLPClassifier(**kwargs)
            model.fit(X_train, y_train)
            logger.info("Model training completed.")
            return model
        except Exception as e:
            logger.error(f"Error in training MLP Classifier: {e}")
            raise


# ============================================================================
# ENSEMBLE - BAGGING CLASSIFIERS
# ============================================================================

class RandomForestClassifierStrategy(ModelBuildingClassifierStrategy):
    """Random Forest Classifier strategy."""

    def build_and_train_model(
        self, X_train: pd.DataFrame, y_train: pd.Series, **kwargs: Any
    ) -> RandomForestClassifier:
        """Train a Random Forest classifier."""
        try:
            logger.info("Initializing Random Forest Classifier.")
            model = RandomForestClassifier(**kwargs)
            model.fit(X_train, y_train)
            logger.info("Model training completed.")
            return model
        except Exception as e:
            logger.error(f"Error in training Random Forest Classifier: {e}")
            raise


class ExtraTreesClassifierStrategy(ModelBuildingClassifierStrategy):
    """Extra Trees Classifier strategy."""

    def build_and_train_model(
        self, X_train: pd.DataFrame, y_train: pd.Series, **kwargs: Any
    ) -> ExtraTreesClassifier:
        """Train an Extra Trees classifier."""
        try:
            logger.info("Initializing Extra Trees Classifier.")
            model = ExtraTreesClassifier(**kwargs)
            model.fit(X_train, y_train)
            logger.info("Model training completed.")
            return model
        except Exception as e:
            logger.error(f"Error in training Extra Trees Classifier: {e}")
            raise


class BaggingClassifierStrategy(ModelBuildingClassifierStrategy):
    """Bagging Classifier strategy."""

    def build_and_train_model(
        self, X_train: pd.DataFrame, y_train: pd.Series, **kwargs: Any
    ) -> BaggingClassifier:
        """Train a Bagging classifier."""
        try:
            logger.info("Initializing Bagging Classifier.")
            model = BaggingClassifier(**kwargs)
            model.fit(X_train, y_train)
            logger.info("Model training completed.")
            return model
        except Exception as e:
            logger.error(f"Error in training Bagging Classifier: {e}")
            raise


# ============================================================================
# ENSEMBLE - BOOSTING CLASSIFIERS
# ============================================================================

class GradientBoostingClassifierStrategy(ModelBuildingClassifierStrategy):
    """Gradient Boosting Classifier strategy."""

    def build_and_train_model(
        self, X_train: pd.DataFrame, y_train: pd.Series, **kwargs: Any
    ) -> GradientBoostingClassifier:
        """Train a Gradient Boosting classifier."""
        try:
            logger.info("Initializing Gradient Boosting Classifier.")
            model = GradientBoostingClassifier(**kwargs)
            model.fit(X_train, y_train)
            logger.info("Model training completed.")
            return model
        except Exception as e:
            logger.error(f"Error in training Gradient Boosting Classifier: {e}")
            raise


class AdaBoostClassifierStrategy(ModelBuildingClassifierStrategy):
    """AdaBoost Classifier strategy."""

    def build_and_train_model(
        self, X_train: pd.DataFrame, y_train: pd.Series, **kwargs: Any
    ) -> AdaBoostClassifier:
        """Train an AdaBoost classifier."""
        try:
            logger.info("Initializing AdaBoost Classifier.")
            model = AdaBoostClassifier(**kwargs)
            model.fit(X_train, y_train)
            logger.info("Model training completed.")
            return model
        except Exception as e:
            logger.error(f"Error in training AdaBoost Classifier: {e}")
            raise


class XGBClassifierStrategy(ModelBuildingClassifierStrategy):
    """XGBoost Classifier strategy."""

    def build_and_train_model(
        self, X_train: pd.DataFrame, y_train: pd.Series, **kwargs: Any
    ) -> XGBClassifier:
        """Train an XGBoost classifier."""
        try:
            logger.info("Initializing XGBoost Classifier.")
            model = XGBClassifier(**kwargs)
            model.fit(X_train, y_train)
            logger.info("Model training completed.")
            return model
        except Exception as e:
            logger.error(f"Error in training XGBoost Classifier: {e}")
            raise


class LGBMClassifierStrategy(ModelBuildingClassifierStrategy):
    """LightGBM Classifier strategy."""

    def build_and_train_model(
        self, X_train: pd.DataFrame, y_train: pd.Series, **kwargs: Any
    ) -> LGBMClassifier:
        """Train a LightGBM classifier."""
        try:
            logger.info("Initializing LightGBM Classifier.")
            model = LGBMClassifier(**kwargs)
            model.fit(X_train, y_train)
            logger.info("Model training completed.")
            return model
        except Exception as e:
            logger.error(f"Error in training LightGBM Classifier: {e}")
            raise


class CatBoostClassifierStrategy(ModelBuildingClassifierStrategy):
    """CatBoost Classifier strategy."""

    def build_and_train_model(
        self, X_train: pd.DataFrame, y_train: pd.Series, **kwargs: Any
    ) -> CatBoostClassifier:
        """Train a CatBoost classifier."""
        try:
            logger.info("Initializing CatBoost Classifier.")
            model = CatBoostClassifier(**kwargs)
            model.fit(X_train, y_train)
            logger.info("Model training completed.")
            return model
        except Exception as e:
            logger.error(f"Error in training CatBoost Classifier: {e}")
            raise


# ============================================================================
# ENSEMBLE - META CLASSIFIERS
# ============================================================================

class StackingClassifierStrategy(ModelBuildingClassifierStrategy):
    """Stacking Classifier strategy."""

    def __init__(
        self,
        classifiers: Dict[str, ModelBuildingClassifierStrategy],
        final_estimator: ModelBuildingClassifierStrategy,
    ):
        """
        Initialize Stacking Classifier Strategy.

        Parameters:
        -----------
        classifiers : Dict[str, ModelBuildingClassifierStrategy]
            Dictionary of base classifier strategies.
        final_estimator : ModelBuildingClassifierStrategy
            Strategy for the final meta-learner.
        """
        self.classifiers = classifiers
        self.final_estimator = final_estimator

    def build_and_train_model(
        self, X_train: pd.DataFrame, y_train: pd.Series, **kwargs: Any
    ) -> StackingClassifier:
        """Train a Stacking classifier."""
        try:
            logger.info("Initializing Stacking Classifier.")
            base_models = {
                name: strategy.build_and_train_model(X_train, y_train, **kwargs)
                for name, strategy in self.classifiers.items()
            }
            final_model = self.final_estimator.build_and_train_model(
                X_train, y_train, **kwargs
            )
            model = StackingClassifier(
                estimators=list(base_models.items()), final_estimator=final_model
            )
            model.fit(X_train, y_train)
            logger.info("Model training completed.")
            return model
        except Exception as e:
            logger.error(f"Error in training Stacking Classifier: {e}")
            raise


class VotingClassifierStrategy(ModelBuildingClassifierStrategy):
    """Voting Classifier strategy (soft or hard voting)."""

    def __init__(
        self,
        classifiers: Dict[str, ModelBuildingClassifierStrategy],
        voting: str = "soft",
    ):
        """
        Initialize Voting Classifier Strategy.

        Parameters:
        -----------
        classifiers : Dict[str, ModelBuildingClassifierStrategy]
            Dictionary of classifier strategies to vote on.
        voting : str, default='soft'
            Voting strategy: 'hard' (majority) or 'soft' (average probabilities).
        """
        if voting not in ("hard", "soft"):
            raise ValueError("voting must be 'hard' or 'soft'")
        self.classifiers = classifiers
        self.voting = voting

    def build_and_train_model(
        self, X_train: pd.DataFrame, y_train: pd.Series, **kwargs: Any
    ) -> VotingClassifier:
        """Train a Voting classifier."""
        try:
            logger.info(f"Initializing Voting Classifier ({self.voting} voting).")
            base_models = {
                name: strategy.build_and_train_model(X_train, y_train, **kwargs)
                for name, strategy in self.classifiers.items()
            }
            model = VotingClassifier(
                estimators=list(base_models.items()), voting=self.voting
            )
            model.fit(X_train, y_train)
            logger.info("Model training completed.")
            return model
        except Exception as e:
            logger.error(f"Error in training Voting Classifier: {e}")
            raise


# ============================================================================
# MODEL BUILDER CONTEXT CLASS
# ============================================================================

class ClassifierBuilder:
    """
    Classifier builder context class using the Strategy pattern.
    
    Encapsulates strategy selection and model building.
    """

    def __init__(self, strategy: ModelBuildingClassifierStrategy):
        """
        Initialize ClassifierBuilder with a strategy.

        Parameters:
        -----------
        strategy : ModelBuildingClassifierStrategy
            The classification model strategy to use.
        """
        if not isinstance(strategy, ModelBuildingClassifierStrategy):
            raise TypeError(
                f"Strategy must be an instance of ModelBuildingClassifierStrategy, "
                f"got {type(strategy).__name__}"
            )
        self._strategy = strategy
        logger.info(f"ClassifierBuilder initialized with {strategy.__class__.__name__}")

    def build_and_train(
        self, X_train: pd.DataFrame, y_train: pd.Series, **kwargs: Any
    ) -> ClassifierMixin:
        """
        Build and train a classification model using the configured strategy.

        Parameters:
        -----------
        X_train : pd.DataFrame
            Training feature matrix.
        y_train : pd.Series
            Training target labels.
        **kwargs : Any
            Additional parameters to pass to the model.

        Returns:
        --------
        ClassifierMixin
            Trained classification model.

        Raises:
        -------
        Exception
            If model building or training fails.
        """
        try:
            return self._strategy.build_and_train_model(X_train, y_train, **kwargs)
        except Exception as e:
            logger.error(f"Error in building and training classifier: {e}")
            raise


# Example Usage
if __name__ == "__main__":
    """
    Example demonstrating various classification model strategies.
    """
    from sklearn.datasets import load_iris
    from sklearn.model_selection import train_test_split

    try:
        # Load sample dataset
        data = load_iris()
        X = pd.DataFrame(data.data, columns=data.feature_names)
        y = pd.Series(data.target, name="Species")

        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )

        # Example 1: Logistic Regression
        print("\n=== Logistic Regression ===")
        lr_builder = ClassifierBuilder(LogisticRegressionStrategy())
        lr_model = lr_builder.build_and_train(X_train, y_train, max_iter=1000)
        lr_acc = lr_model.score(X_test, y_test)
        print(f"Accuracy: {lr_acc:.4f}")

        # Example 2: Random Forest
        print("\n=== Random Forest ===")
        rf_builder = ClassifierBuilder(RandomForestClassifierStrategy())
        rf_model = rf_builder.build_and_train(
            X_train, y_train, n_estimators=100, random_state=42
        )
        rf_acc = rf_model.score(X_test, y_test)
        print(f"Accuracy: {rf_acc:.4f}")

        # Example 3: SVM
        print("\n=== Support Vector Classifier ===")
        svm_builder = ClassifierBuilder(SVCStrategy())
        svm_model = svm_builder.build_and_train(X_train, y_train, kernel="rbf")
        svm_acc = svm_model.score(X_test, y_test)
        print(f"Accuracy: {svm_acc:.4f}")

    except Exception as e:
        logger.error(f"Example failed: {e}", exc_info=True)
