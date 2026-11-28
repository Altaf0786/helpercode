"""
Model Evaluation Classifier Module

This module provides a Strategy pattern implementation for evaluating classification models.
It calculates comprehensive metrics and generates visualizations for classification performance.

Evaluation strategies (6 strategies):
- ComprehensiveClassificationEvaluationStrategy: Accuracy, Balanced Accuracy, Precision, Recall, F1, 
  ROC-AUC, Average Precision, Log Loss, MCC, Cohen's Kappa, full classification report
- ConfusionMatrixEvaluationStrategy: Heatmap of confusion matrix (raw or normalised)
- ROCCurveEvaluationStrategy: ROC curve plot + AUC value (binary & multiclass)
- PrecisionRecallCurveEvaluationStrategy: PR curve plot + Average Precision (ideal for imbalanced data)
- CalibrationCurveEvaluationStrategy: Calibration curve showing reliability of predicted probabilities
- DETCurveEvaluationStrategy: Detection Error Tradeoff curve for analyzing False Positives vs False Negatives
"""

import logging
from abc import ABC, abstractmethod
from typing import Any, Dict, Optional, Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.base import ClassifierMixin
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    log_loss,
    matthews_corrcoef,
    cohen_kappa_score,
    confusion_matrix,
    classification_report,
    roc_curve,
    auc,
    precision_recall_curve,
    det_curve,
)
from sklearn.calibration import calibration_curve

# Setup logging configuration
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


# Abstract Base Class for Classification Evaluation Strategy
class ClassificationEvaluationStrategy(ABC):
    """
    Abstract base class defining the interface for all classification evaluation strategies.
    
    Every concrete strategy must implement evaluate_model() method.
    """

    @abstractmethod
    def evaluate_model(
        self, model: ClassifierMixin, X_test: pd.DataFrame, y_test: pd.Series
    ) -> Dict[str, Any]:
        """
        Evaluate a trained classification model.

        Parameters:
        -----------
        model : ClassifierMixin
            The trained classification model to evaluate.
        X_test : pd.DataFrame
            The test feature matrix.
        y_test : pd.Series
            The test target labels.

        Returns:
        --------
        Dict[str, Any]
            Dictionary containing evaluation metrics and/or visualizations.

        Raises:
        -------
        Exception
            If model evaluation fails.
        """
        pass


# ============================================================================
# COMPREHENSIVE CLASSIFICATION EVALUATION STRATEGY
# ============================================================================

class ComprehensiveClassificationEvaluationStrategy(ClassificationEvaluationStrategy):
    """
    Comprehensive classification evaluation strategy.
    
    Calculates: Accuracy, Balanced Accuracy, Precision, Recall, F1, ROC-AUC,
    Average Precision, Log Loss, MCC, Cohen's Kappa, and full classification report.
    """

    def __init__(self, average: str = "weighted"):
        """
        Initialize Comprehensive Classification Evaluation Strategy.

        Parameters:
        -----------
        average : str, default='weighted'
            How to calculate metrics for multiclass: 'weighted', 'macro', 'micro', 'binary'.
        """
        self.average = average

    def evaluate_model(
        self, model: ClassifierMixin, X_test: pd.DataFrame, y_test: pd.Series
    ) -> Dict[str, Any]:
        """
        Evaluate a classification model using comprehensive metrics.

        Parameters:
        -----------
        model : ClassifierMixin
            The trained classification model.
        X_test : pd.DataFrame
            The test feature matrix.
        y_test : pd.Series
            The test target labels.

        Returns:
        --------
        Dict[str, Any]
            Dictionary containing all evaluation metrics and classification report.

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

            logger.info("Calculating comprehensive evaluation metrics.")

            # Core metrics
            accuracy = accuracy_score(y_test, y_pred)
            balanced_accuracy = balanced_accuracy_score(y_test, y_pred)
            precision = precision_score(y_test, y_pred, average=self.average, zero_division=0)
            recall = recall_score(y_test, y_pred, average=self.average, zero_division=0)
            f1 = f1_score(y_test, y_pred, average=self.average, zero_division=0)
            mcc = matthews_corrcoef(y_test, y_pred)
            kappa = cohen_kappa_score(y_test, y_pred)

            # Advanced metrics (only if probabilities available)
            try:
                y_pred_proba = model.predict_proba(X_test)
                n_classes = y_pred_proba.shape[1]

                roc_auc = roc_auc_score(
                    y_test, y_pred_proba,
                    multi_class="ovr", average=self.average,
                )

                if n_classes == 2:
                    # Binary — average_precision_score needs 1-D probability
                    avg_precision = average_precision_score(
                        y_test, y_pred_proba[:, 1]
                    )
                else:
                    # Multiclass — compute macro-average of per-class AP
                    from sklearn.preprocessing import label_binarize
                    classes = np.unique(y_test)
                    y_bin   = label_binarize(y_test, classes=classes)
                    avg_precision = average_precision_score(
                        y_bin, y_pred_proba, average=self.average
                    )

                logloss = log_loss(y_test, y_pred_proba)
            except (AttributeError, ValueError) as e:
                logger.warning(f"Could not calculate probability-based metrics: {e}")
                roc_auc       = np.nan
                avg_precision = np.nan
                logloss       = np.nan

            # Generate classification report
            class_report = classification_report(y_test, y_pred, output_dict=False)

            metrics = {
                "Accuracy": float(accuracy),
                "Balanced Accuracy": float(balanced_accuracy),
                "Precision": float(precision),
                "Recall": float(recall),
                "F1-Score": float(f1),
                "ROC-AUC": float(roc_auc),
                "Average Precision": float(avg_precision),
                "Log Loss": float(logloss),
                "Matthews Correlation Coefficient": float(mcc),
                "Cohen's Kappa": float(kappa),
                "Classification Report": class_report,
            }

            logger.info(f"Model Evaluation Metrics: {metrics}")
            return metrics

        except Exception as e:
            logger.error(f"Error during model evaluation: {e}")
            raise


# ============================================================================
# CONFUSION MATRIX EVALUATION STRATEGY
# ============================================================================

class ConfusionMatrixEvaluationStrategy(ClassificationEvaluationStrategy):
    """
    Confusion Matrix evaluation strategy.
    
    Generates heatmap of confusion matrix (raw or normalized).
    """

    def __init__(self, normalize: bool = False, figsize: Tuple[int, int] = (8, 6)):
        """
        Initialize Confusion Matrix Evaluation Strategy.

        Parameters:
        -----------
        normalize : bool, default=False
            If True, normalize confusion matrix by row (True Positive Rate).
        figsize : Tuple[int, int], default=(8, 6)
            Figure size for the heatmap.
        """
        self.normalize = normalize
        self.figsize = figsize

    def evaluate_model(
        self, model: ClassifierMixin, X_test: pd.DataFrame, y_test: pd.Series
    ) -> Dict[str, Any]:
        """
        Evaluate using confusion matrix visualization.

        Parameters:
        -----------
        model : ClassifierMixin
            The trained classification model.
        X_test : pd.DataFrame
            The test feature matrix.
        y_test : pd.Series
            The test target labels.

        Returns:
        --------
        Dict[str, Any]
            Dictionary containing confusion matrix and figure.
        """
        try:
            logger.info("Predicting using the trained model.")
            y_pred = model.predict(X_test)

            logger.info("Computing confusion matrix.")
            cm = confusion_matrix(y_test, y_pred)

            if self.normalize:
                cm = cm.astype("float") / cm.sum(axis=1)[:, np.newaxis]
                title = "Normalized Confusion Matrix"
                fmt = ".2f"
            else:
                title = "Confusion Matrix"
                fmt = "d"

            # Create heatmap
            fig, ax = plt.subplots(figsize=self.figsize)
            sns.heatmap(
                cm,
                annot=True,
                fmt=fmt,
                cmap="Blues",
                ax=ax,
                cbar_kws={"label": "Count" if not self.normalize else "Proportion"},
            )
            ax.set_xlabel("Predicted Label")
            ax.set_ylabel("True Label")
            ax.set_title(title)
            plt.tight_layout()
            plt.show()

            logger.info("Confusion matrix heatmap created successfully.")

            return {
                "Confusion Matrix": cm,
                "Figure": fig,
                "Normalize": self.normalize,
            }

        except Exception as e:
            logger.error(f"Error during confusion matrix evaluation: {e}")
            raise


# ============================================================================
# ROC CURVE EVALUATION STRATEGY
# ============================================================================

class ROCCurveEvaluationStrategy(ClassificationEvaluationStrategy):
    """
    ROC Curve evaluation strategy.
    
    Generates ROC curve plot + AUC value (for binary and multiclass).
    """

    def __init__(self, figsize: Tuple[int, int] = (8, 6)):
        """
        Initialize ROC Curve Evaluation Strategy.

        Parameters:
        -----------
        figsize : Tuple[int, int], default=(8, 6)
            Figure size for the ROC curve plot.
        """
        self.figsize = figsize

    def evaluate_model(
        self, model: ClassifierMixin, X_test: pd.DataFrame, y_test: pd.Series
    ) -> Dict[str, Any]:
        """
        Evaluate using ROC curve visualization.

        Parameters:
        -----------
        model : ClassifierMixin
            The trained classification model.
        X_test : pd.DataFrame
            The test feature matrix.
        y_test : pd.Series
            The test target labels.

        Returns:
        --------
        Dict[str, Any]
            Dictionary containing ROC AUC score and figure.
        """
        try:
            logger.info("Getting prediction probabilities.")
            y_pred_proba = model.predict_proba(X_test)
            
            # Determine if binary or multiclass
            n_classes = y_pred_proba.shape[1]
            
            fig, ax = plt.subplots(figsize=self.figsize)

            if n_classes == 2:
                # Binary classification
                logger.info("Computing binary ROC curve.")
                fpr, tpr, _ = roc_curve(y_test, y_pred_proba[:, 1])
                roc_auc = auc(fpr, tpr)
                ax.plot(fpr, tpr, color="darkorange", lw=2,
                        label=f"ROC curve (AUC = {roc_auc:.3f})")
                ax.set_xlim([0.0, 1.0])
                ax.set_ylim([0.0, 1.05])
                ax.set_xlabel("False Positive Rate")
                ax.set_ylabel("True Positive Rate")
                ax.set_title("Receiver Operating Characteristic (ROC)")

            else:
                # Multiclass — One-vs-Rest
                logger.info("Computing multiclass ROC curves (One-vs-Rest).")
                roc_auc = roc_auc_score(y_test, y_pred_proba, multi_class="ovr")
                colors  = ["blue", "red", "green", "orange", "purple"]
                for i in range(n_classes):
                    y_test_bin    = (y_test == i).astype(int)
                    fpr, tpr, _   = roc_curve(y_test_bin, y_pred_proba[:, i])
                    roc_auc_class = auc(fpr, tpr)
                    ax.plot(fpr, tpr, color=colors[i % len(colors)], lw=2,
                            label=f"Class {i} (AUC = {roc_auc_class:.3f})")
                ax.set_xlim([0.0, 1.0])
                ax.set_ylim([0.0, 1.05])
                ax.set_xlabel("False Positive Rate")
                ax.set_ylabel("True Positive Rate")
                ax.set_title("ROC Curve (Multiclass — One-vs-Rest)")

            # Add diagonal line — added BEFORE legend so it appears in it
            ax.plot([0, 1], [0, 1], "k--", lw=1, label="Random Classifier")
            ax.legend(loc="lower right")
            plt.tight_layout()
            plt.show()

            logger.info(f"ROC curve created with AUC = {roc_auc:.4f}")

            return {
                "ROC AUC": float(roc_auc),
                "Figure": fig,
                "N Classes": n_classes,
            }

        except Exception as e:
            logger.error(f"Error during ROC curve evaluation: {e}")
            raise


# ============================================================================
# PRECISION-RECALL CURVE EVALUATION STRATEGY
# ============================================================================

class PrecisionRecallCurveEvaluationStrategy(ClassificationEvaluationStrategy):
    """
    Precision-Recall Curve evaluation strategy.
    
    Generates PR curve plot + Average Precision (ideal for imbalanced data).
    """

    def __init__(self, figsize: Tuple[int, int] = (8, 6)):
        """
        Initialize Precision-Recall Curve Evaluation Strategy.

        Parameters:
        -----------
        figsize : Tuple[int, int], default=(8, 6)
            Figure size for the PR curve plot.
        """
        self.figsize = figsize

    def evaluate_model(
        self, model: ClassifierMixin, X_test: pd.DataFrame, y_test: pd.Series
    ) -> Dict[str, Any]:
        """
        Evaluate using Precision-Recall curve visualization.

        Parameters:
        -----------
        model : ClassifierMixin
            The trained classification model.
        X_test : pd.DataFrame
            The test feature matrix.
        y_test : pd.Series
            The test target labels.

        Returns:
        --------
        Dict[str, Any]
            Dictionary containing Average Precision score and figure.
        """
        try:
            logger.info("Getting prediction probabilities.")
            y_pred_proba = model.predict_proba(X_test)
            
            # Resolve binary positive class
            n_classes = y_pred_proba.shape[1]
            if n_classes != 2:
                # For multiclass we use class at index 1 (sorted class order) as proxy
                logger.warning(
                    "PR curve is designed for binary classification. "
                    "Binarizing against the first positive class (index 1)."
                )
                classes = np.unique(y_test)
                positive_class = classes[1] if len(classes) > 1 else classes[0]
                y_test_binary = (y_test == positive_class).astype(int)
                y_pred_prob = y_pred_proba[:, 1]
            else:
                # Binary — positive class is the second in sorted order
                classes = np.unique(y_test)
                positive_class = classes[-1]
                y_test_binary = (y_test == positive_class).astype(int)
                y_pred_prob = y_pred_proba[:, 1]

            logger.info("Computing precision-recall curve.")
            precision, recall, _ = precision_recall_curve(y_test_binary, y_pred_prob)
            avg_precision = average_precision_score(y_test_binary, y_pred_prob)

            fig, ax = plt.subplots(figsize=self.figsize)
            ax.plot(recall, precision, color="darkblue", lw=2, 
                   label=f"PR curve (AP = {avg_precision:.3f})")
            ax.set_xlim([0.0, 1.0])
            ax.set_ylim([0.0, 1.05])
            ax.set_xlabel("Recall")
            ax.set_ylabel("Precision")
            ax.set_title("Precision-Recall Curve (Ideal for Imbalanced Data)")
            ax.legend(loc="upper right")
            ax.grid(alpha=0.3)
            plt.tight_layout()
            plt.show()

            logger.info(f"PR curve created with Average Precision = {avg_precision:.4f}")

            return {
                "Average Precision": float(avg_precision),
                "Figure": fig,
            }

        except Exception as e:
            logger.error(f"Error during PR curve evaluation: {e}")
            raise


# ============================================================================
# CALIBRATION CURVE EVALUATION STRATEGY
# ============================================================================

class CalibrationCurveEvaluationStrategy(ClassificationEvaluationStrategy):
    """
    Calibration Curve evaluation strategy.
    
    Assesses if predicted probabilities match actual outcomes.
    If model predicts 90% probability, is it actually correct 90% of the time?
    Ideal for applications where you need to trust probability outputs (e.g., medical diagnosis, risk scoring).
    """

    def __init__(self, n_bins: int = 10, figsize: Tuple[int, int] = (8, 6)):
        """
        Initialize Calibration Curve Evaluation Strategy.

        Parameters:
        -----------
        n_bins : int, default=10
            Number of bins for calibration curve (higher = more detailed).
        figsize : Tuple[int, int], default=(8, 6)
            Figure size for the calibration curve plot.
        """
        self.n_bins = n_bins
        self.figsize = figsize

    def evaluate_model(
        self, model: ClassifierMixin, X_test: pd.DataFrame, y_test: pd.Series
    ) -> Dict[str, Any]:
        """
        Evaluate using calibration curve visualization.

        Parameters:
        -----------
        model : ClassifierMixin
            The trained classification model.
        X_test : pd.DataFrame
            The test feature matrix.
        y_test : pd.Series
            The test target labels.

        Returns:
        --------
        Dict[str, Any]
            Dictionary containing calibration results and figure.
            
        Raises:
        -------
        ValueError
            If model doesn't support probability predictions.
        """
        try:
            logger.info("Getting prediction probabilities for calibration curve.")
            y_pred_proba = model.predict_proba(X_test)
            
            # Resolve positive class robustly
            n_classes = y_pred_proba.shape[1]
            if n_classes != 2:
                logger.warning(
                    "Calibration curve is designed for binary classification. "
                    "Binarizing against the first positive class (index 1)."
                )
                classes = np.unique(y_test)
                positive_class = classes[1] if len(classes) > 1 else classes[0]
                y_proba = y_pred_proba[:, 1]
                y_test_binary = (y_test == positive_class).astype(int)
            else:
                classes = np.unique(y_test)
                positive_class = classes[-1]
                y_proba = y_pred_proba[:, 1]
                y_test_binary = (y_test == positive_class).astype(int)

            logger.info("Computing calibration curve.")
            fraction_pos, mean_pred = calibration_curve(y_test_binary, y_proba, n_bins=self.n_bins)

            # Create calibration plot
            fig, ax = plt.subplots(figsize=self.figsize)
            
            # Plot calibration curve
            ax.plot(mean_pred, fraction_pos, marker='o', linewidth=2, label='Calibration Curve')
            
            # Plot perfect calibration (diagonal line)
            ax.plot([0, 1], [0, 1], 'k--', linewidth=1, label='Perfect Calibration')
            
            ax.set_xlim([0.0, 1.0])
            ax.set_ylim([0.0, 1.05])
            ax.set_xlabel('Mean Predicted Probability')
            ax.set_ylabel('Fraction of Positives (True Probability)')
            ax.set_title('Calibration Curve: Does the Model Trust Match Reality?')
            ax.legend(loc='lower right')
            ax.grid(True, alpha=0.3)
            plt.tight_layout()
            plt.show()

            logger.info("Calibration curve created successfully.")

            # Calculate calibration error (Expected Calibration Error - ECE)
            ece = np.mean(np.abs(fraction_pos - mean_pred))

            return {
                "Calibration Curve": (mean_pred, fraction_pos),
                "Expected Calibration Error": float(ece),
                "Figure": fig,
                "N Bins": self.n_bins,
            }

        except Exception as e:
            logger.error(f"Error during calibration curve evaluation: {e}")
            raise


# ============================================================================
# DETECTION ERROR TRADEOFF (DET) CURVE EVALUATION STRATEGY
# ============================================================================

class DETCurveEvaluationStrategy(ClassificationEvaluationStrategy):
    """
    Detection Error Tradeoff (DET) Curve evaluation strategy.
    
    Focuses strictly on error types: False Positives vs False Negatives.
    Widely used in security, biometrics, speech recognition, and fraud detection
    where minimizing BOTH error types is critical.
    
    Unlike ROC curve (which uses True Positive Rate), DET directly compares error rates.
    """

    def __init__(self, figsize: Tuple[int, int] = (8, 6)):
        """
        Initialize DET Curve Evaluation Strategy.

        Parameters:
        -----------
        figsize : Tuple[int, int], default=(8, 6)
            Figure size for the DET curve plot.
        """
        self.figsize = figsize

    def evaluate_model(
        self, model: ClassifierMixin, X_test: pd.DataFrame, y_test: pd.Series
    ) -> Dict[str, Any]:
        """
        Evaluate using DET curve visualization.

        Parameters:
        -----------
        model : ClassifierMixin
            The trained classification model.
        X_test : pd.DataFrame
            The test feature matrix.
        y_test : pd.Series
            The test target labels.

        Returns:
        --------
        Dict[str, Any]
            Dictionary containing DET curve data and figure.
            
        Raises:
        -------
        ValueError
            If model doesn't support probability predictions.
        """
        try:
            logger.info("Getting prediction probabilities for DET curve.")
            y_pred_proba = model.predict_proba(X_test)
            
            # Resolve positive class robustly
            n_classes = y_pred_proba.shape[1]
            if n_classes != 2:
                logger.warning(
                    "DET curve is designed for binary classification. "
                    "Binarizing against the first positive class (index 1)."
                )
                classes = np.unique(y_test)
                positive_class = classes[1] if len(classes) > 1 else classes[0]
                y_proba = y_pred_proba[:, 1]
                y_test_binary = (y_test == positive_class).astype(int)
            else:
                classes = np.unique(y_test)
                positive_class = classes[-1]
                y_proba = y_pred_proba[:, 1]
                y_test_binary = (y_test == positive_class).astype(int)

            logger.info("Computing DET curve.")
            fpr, fnr, _ = det_curve(y_test_binary, y_proba)

            # Clip zeros before log scale to avoid log(0) = -inf crash
            eps = 1e-6
            fpr_plot = np.clip(fpr, eps, 1.0)
            fnr_plot = np.clip(fnr, eps, 1.0)

            fig, ax = plt.subplots(figsize=self.figsize)
            ax.plot(fpr_plot, fnr_plot, marker="o", linewidth=2,
                    color="darkred", label="DET Curve")
            ax.set_xlabel("False Positive Rate (False Alarms)")
            ax.set_ylabel("False Negative Rate (Misses)")
            ax.set_title(
                "Detection Error Tradeoff (DET) Curve\n"
                "Optimize Balance Between Both Error Types"
            )
            ax.legend(loc="upper right")
            ax.grid(True, alpha=0.3)
            ax.set_xscale("log")
            ax.set_yscale("log")
            plt.tight_layout()
            plt.show()

            logger.info("DET curve created successfully.")

            # Calculate Equal Error Rate (EER) - point where FPR = FNR
            abs_diff = np.abs(fpr - fnr)
            eer_idx = np.argmin(abs_diff)
            eer_fpr = fpr[eer_idx]
            eer_fnr = fnr[eer_idx]
            eer = (eer_fpr + eer_fnr) / 2

            return {
                "FPR": fpr,
                "FNR": fnr,
                "Equal Error Rate": float(eer),
                "Figure": fig,
            }

        except Exception as e:
            logger.error(f"Error during DET curve evaluation: {e}")
            raise


# ============================================================================
# CLASSIFIER EVALUATOR CONTEXT CLASS
# ============================================================================

class ClassifierEvaluator:
    """
    Classifier evaluator context class using the Strategy pattern.
    
    Allows switching between different evaluation strategies.
    """

    def __init__(self, strategy: ClassificationEvaluationStrategy):
        """
        Initialize ClassifierEvaluator with a strategy.

        Parameters:
        -----------
        strategy : ClassificationEvaluationStrategy
            The evaluation strategy to use.

        Raises:
        -------
        TypeError
            If strategy is not a ClassificationEvaluationStrategy instance.
        """
        if not isinstance(strategy, ClassificationEvaluationStrategy):
            raise TypeError(
                f"Strategy must be an instance of ClassificationEvaluationStrategy, "
                f"got {type(strategy).__name__}"
            )
        self._strategy = strategy
        logger.info(f"ClassifierEvaluator initialized with {strategy.__class__.__name__}")

    def set_strategy(self, strategy: ClassificationEvaluationStrategy) -> None:
        """
        Switch to a different evaluation strategy.

        Parameters:
        -----------
        strategy : ClassificationEvaluationStrategy
            The new strategy to use for evaluation.

        Raises:
        -------
        TypeError
            If strategy is not a ClassificationEvaluationStrategy instance.
        """
        if not isinstance(strategy, ClassificationEvaluationStrategy):
            raise TypeError(
                f"Strategy must be an instance of ClassificationEvaluationStrategy, "
                f"got {type(strategy).__name__}"
            )
        logger.info(f"Switching evaluation strategy to {strategy.__class__.__name__}")
        self._strategy = strategy

    def evaluate(
        self, model: ClassifierMixin, X_test: pd.DataFrame, y_test: pd.Series
    ) -> Dict[str, Any]:
        """
        Evaluate a trained classifier using the current strategy.

        Parameters:
        -----------
        model : ClassifierMixin
            The trained classification model.
        X_test : pd.DataFrame
            The test feature matrix.
        y_test : pd.Series
            The test target labels.

        Returns:
        --------
        Dict[str, Any]
            Dictionary containing evaluation results.

        Raises:
        -------
        ValueError
            If input data is invalid.
        Exception
            If model evaluation fails.
        """
        if not isinstance(model, ClassifierMixin):
            raise ValueError("Model must be a scikit-learn ClassifierMixin instance")
        
        if X_test.empty or y_test.empty:
            raise ValueError("Test data cannot be empty")
        
        logger.info("Evaluating the model using the selected strategy.")
        return self._strategy.evaluate_model(model, X_test, y_test)


# Example Usage
if __name__ == "__main__":
    """
    Comprehensive example demonstrating all 6 classification evaluation strategies on Titanic dataset.
    
    The Titanic dataset is ideal for demonstrating evaluation curves because:
    - It's imbalanced (37% survived, 63% died) - perfect for PR curves
    - Binary classification (survived or not)
    - Real-world application (predict survival probability)
    """
    import warnings
    warnings.filterwarnings('ignore')
    
    from sklearn.model_selection import train_test_split
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.preprocessing import LabelEncoder

    try:
        print("\n" + "="*80)
        print("COMPREHENSIVE CLASSIFICATION EVALUATION - TITANIC DATASET")
        print("="*80)
        
        # Load Titanic dataset
        print("\n[1/5] Loading Titanic dataset...")
        titanic_url = "https://raw.githubusercontent.com/pandas-dev/pandas/master/doc/data/titanic.csv"
        df = pd.read_csv(titanic_url)
        
        # Basic preprocessing
        print("[2/5] Preprocessing data...")
        df = df.dropna(subset=['Survived', 'Age', 'Fare', 'Pclass', 'Sex'])
        
        # Encode categorical variables
        le_sex = LabelEncoder()
        df['Sex_encoded'] = le_sex.fit_transform(df['Sex'])
        
        # Select features
        X = df[['Pclass', 'Sex_encoded', 'Age', 'Fare', 'SibSp', 'Parch']]
        y = df['Survived']
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        
        X_train = pd.DataFrame(X_train, columns=X.columns)
        X_test = pd.DataFrame(X_test, columns=X.columns)
        y_test = pd.Series(y_test, name='Survived')
        
        # Train model
        print("[3/5] Training Random Forest classifier...")
        model = RandomForestClassifier(n_estimators=100, random_state=42, max_depth=5)
        model.fit(X_train, y_train)
        print(f"      Model trained on {len(X_train)} samples")
        
        print("[4/5] Evaluating model with 6 different strategies...")
        print("\n" + "-"*80)
        
        # Strategy 1: Comprehensive Metrics
        print("\n[Strategy 1] Comprehensive Classification Evaluation")
        print("-" * 80)
        evaluator = ClassifierEvaluator(ComprehensiveClassificationEvaluationStrategy())
        metrics = evaluator.evaluate(model, X_test, y_test)
        print("\nKey Metrics:")
        for metric_name, metric_value in metrics.items():
            if metric_name != "Classification Report":
                if isinstance(metric_value, float):
                    print(f"  {metric_name:.<45} {metric_value:>10.4f}")
        print(f"\nClassification Report:\n{metrics['Classification Report']}")
        
        # Strategy 2: Confusion Matrix
        print("\n" + "-"*80)
        print("\n[Strategy 2] Confusion Matrix Evaluation")
        print("-" * 80)
        cm_evaluator = ClassifierEvaluator(ConfusionMatrixEvaluationStrategy(normalize=False))
        cm_results = cm_evaluator.evaluate(model, X_test, y_test)
        print(f"\nConfusion Matrix (Raw Counts):\n{cm_results['Confusion Matrix']}")
        
        # Strategy 3: ROC Curve
        print("\n" + "-"*80)
        print("\n[Strategy 3] ROC Curve Evaluation")
        print("-" * 80)
        roc_evaluator = ClassifierEvaluator(ROCCurveEvaluationStrategy())
        roc_results = roc_evaluator.evaluate(model, X_test, y_test)
        print(f"\nROC AUC Score:.................... {roc_results['ROC AUC']:.4f}")
        print("  → Measures trade-off between True Positives and False Positives")
        print("  → Best for: Balanced datasets")
        
        # Strategy 4: Precision-Recall Curve
        print("\n" + "-"*80)
        print("\n[Strategy 4] Precision-Recall Curve Evaluation")
        print("-" * 80)
        pr_evaluator = ClassifierEvaluator(PrecisionRecallCurveEvaluationStrategy())
        pr_results = pr_evaluator.evaluate(model, X_test, y_test)
        print(f"\nAverage Precision Score:.......... {pr_results['Average Precision']:.4f}")
        print("  → Measures trade-off between Precision and Recall")
        print("  → Best for: Imbalanced datasets (like Titanic survival prediction)")
        print(f"  → Titanic class balance: {y_test.value_counts().values[0]} died vs {y_test.value_counts().values[1]} survived")
        
        # Strategy 5: Calibration Curve
        print("\n" + "-"*80)
        print("\n[Strategy 5] Calibration Curve Evaluation")
        print("-" * 80)
        cal_evaluator = ClassifierEvaluator(CalibrationCurveEvaluationStrategy(n_bins=10))
        cal_results = cal_evaluator.evaluate(model, X_test, y_test)
        print(f"\nExpected Calibration Error:...... {cal_results['Expected Calibration Error']:.4f}")
        print("  → Measures if predicted probabilities match actual outcomes")
        print("  → If model predicts 70% survival, are 70% actually survived?")
        print("  → Critical for: Medical diagnosis, risk scoring, insurance pricing")
        
        # Strategy 6: DET Curve
        print("\n" + "-"*80)
        print("\n[Strategy 6] Detection Error Tradeoff (DET) Curve Evaluation")
        print("-" * 80)
        det_evaluator = ClassifierEvaluator(DETCurveEvaluationStrategy())
        det_results = det_evaluator.evaluate(model, X_test, y_test)
        print(f"\nEqual Error Rate (EER):........... {det_results['Equal Error Rate']:.4f}")
        print("  → Point where False Positive Rate = False Negative Rate")
        print("  → Focuses on minimizing BOTH error types equally")
        print("  → Critical for: Security systems, biometrics, fraud detection")
        
        # Summary and interpretation
        print("\n" + "="*80)
        print("SUMMARY: Which Curve To Use For Titanic Survival Prediction?")
        print("="*80)
        print("""
1. ROC Curve (AUC)
   ✓ Good general-purpose metric
   ✗ Can be misleading for imbalanced data (Titanic is 63% No, 37% Yes)
   Use When: Dataset is balanced
   
2. Precision-Recall Curve ⭐ RECOMMENDED FOR TITANIC
   ✓ Handles imbalanced data better
   ✓ Focuses on minority class (survivors) correctly
   ✓ More realistic assessment than ROC
   Use When: You care more about predicting the rare event correctly
   
3. Calibration Curve
   ✓ Tells you if probability estimates are trustworthy
   ✓ If model says "80% chance of survival", is it actually 80%?
   Use When: You need to trust probability outputs for decision-making
   
4. DET Curve
   ✓ Shows error rate trade-off clearly
   ✓ Useful for security/fraud detection where both errors matter
   Use When: False Positives AND False Negatives are both costly
   
5. Confusion Matrix
   ✓ Absolute clarity on all 4 outcomes (TP, TN, FP, FN)
   Use When: You need actionable numbers for your domain
   
6. Comprehensive Metrics
   ✓ All metrics in one place
   Use When: You want to document full model performance
""")
        
        print("="*80)
        print("EVALUATION COMPLETE")
        print("="*80)
        print("\nNote: Figures would display in interactive environment (plt.show())")
        
    except Exception as e:
        logger.error(f"Example execution failed: {e}", exc_info=True)
