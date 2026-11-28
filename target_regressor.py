"""
target_regressor.py
~~~~~~~~~~~~~~~~~~~~
Target variable transformation for regression using sklearn's
TransformedTargetRegressor as the sole backbone.

Direct sklearn usage (as requested):
-------------------------------------
    import numpy as np
    from sklearn.linear_model import LinearRegression
    from sklearn.compose import TransformedTargetRegressor

    tt = TransformedTargetRegressor(regressor=LinearRegression(),
                                    func=np.log, inverse_func=np.exp)
    X = np.arange(4).reshape(-1, 1)
    y = np.exp(2 * X).ravel()
    tt.fit(X, y)
    tt.score(X, y)
    tt.regressor_.coef_

This file extends that pattern:
- func / inverse_func come from numpy (np.log1p/np.expm1, np.sqrt/np.square, np.square/np.sqrt)
  wrapped in sklearn FunctionTransformer(check_inverse=False)
- Stateful transforms (Yeo-Johnson, Box-Cox) use sklearn PowerTransformer directly
- Transform CLASSES are imported from feature_encoding.py  (used as keys to look up
  the correct sklearn transformer — no logic defined here)
- Model strategies are imported from model_building_regressor.py
- Auto mode detects skewness and selects the right sklearn transformer automatically
"""

import logging
from typing import Any, Optional

import numpy as np
import pandas as pd
from scipy.stats import skew
from sklearn.base import clone, RegressorMixin
from sklearn.compose import TransformedTargetRegressor
from sklearn.preprocessing import FunctionTransformer, PowerTransformer

# ---------------------------------------------------------------------------
# Imports from feature_encoding.py — transform classes used as registry keys
# ---------------------------------------------------------------------------
from feature_encoding import (
    BoxCoxTransformation,
    LogTransformation,
    SquareRootTransformation,
    SquareTransformation,
    YeoJohnsonTransformation,
)

# ---------------------------------------------------------------------------
# Imports from model_building_regressor.py — all models come from here
# ---------------------------------------------------------------------------
from model_building_regressor import (
    AdaBoostRegressorStrategy,
    BaggingRegressorStrategy,
    CatBoostRegressorStrategy,
    DecisionTreeRegressorStrategy,
    ElasticNetRegressionStrategy,
    ExtraTreesRegressorStrategy,
    GradientBoostingRegressorStrategy,
    KNeighborsRegressorStrategy,
    LassoRegressionStrategy,
    LGBMRegressorStrategy,
    LinearRegressionStrategy,
    MLPRegressorStrategy,
    ModelBuildingRegressorStrategy,
    ModelBuilder,
    RandomForestRegressorStrategy,
    RidgeRegressionStrategy,
    StackingRegressorStrategy,
    SVRStrategy,
    VotingRegressorStrategy,
    XGBRegressorStrategy,
)

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)

# Skewness thresholds for auto mode
_SKEW_HIGH = 1.0   # |skew| >= 1.0  -> log
_SKEW_MOD  = 0.5   # 0.5 <= |skew| < 1.0 -> sqrt
                   # |skew| < 0.5  -> none

# ---------------------------------------------------------------------------
# Named helper functions for FunctionTransformer — lambdas are not
# picklable and cannot be cloned reliably by sklearn.base.clone().
# ---------------------------------------------------------------------------

def _sqrt_clip(x):
    """sqrt with clipping at 0 — safe for non-negative inputs and inverse of np.square."""
    return np.sqrt(np.clip(x, 0, None))


# ---------------------------------------------------------------------------
# Transform registry
# Transform classes from feature_encoding.py map to sklearn transformers.
# FunctionTransformer(check_inverse=False) so sklearn skips the round-trip
# validation that caused errors with stateless transforms.
# All func / inverse_func are pure numpy — no custom functions defined here.
# ---------------------------------------------------------------------------
_SKLEARN_TRANSFORMER_REGISTRY = {
    # feature_encoding class        sklearn transformer
    LogTransformation:       FunctionTransformer(
                                 func=np.log1p,
                                 inverse_func=np.expm1,
                                 check_inverse=False,
                             ),
    SquareRootTransformation: FunctionTransformer(
                                 func=_sqrt_clip,
                                 inverse_func=np.square,
                                 check_inverse=False,
                             ),
    SquareTransformation:    FunctionTransformer(
                                 func=np.square,
                                 inverse_func=_sqrt_clip,
                                 check_inverse=False,
                             ),
    YeoJohnsonTransformation: PowerTransformer(
                                 method="yeo-johnson",
                                 standardize=False,
                             ),
    BoxCoxTransformation:    PowerTransformer(
                                 method="box-cox",
                                 standardize=False,
                             ),
}


def get_sklearn_transformer(transform_class):
    """
    Return a fresh clone of the sklearn transformer for the given
    feature_encoding transform class.

    Parameters
    ----------
    transform_class : A class from feature_encoding.py, or None.

    Returns
    -------
    sklearn transformer instance, or None (identity / no transform).
    """
    if transform_class is None:
        return None
    transformer = _SKLEARN_TRANSFORMER_REGISTRY.get(transform_class)
    if transformer is None:
        raise ValueError(
            f"No sklearn transformer registered for '{transform_class.__name__}'. "
            f"Supported: {[c.__name__ for c in _SKLEARN_TRANSFORMER_REGISTRY]}"
        )
    # clone() gives a fresh unfitted copy every time
    return clone(transformer)


# ---------------------------------------------------------------------------
# Auto skewness-based transform selection
# ---------------------------------------------------------------------------

def auto_select_transform_class(y: pd.Series):
    """
    Inspect skewness of y and return the appropriate
    feature_encoding transform CLASS.

    Rules
    -----
    |skew| < 0.5          -> None  (no transform)
    0.5 <= |skew| < 1.0   -> SquareRootTransformation
    |skew| >= 1.0          -> LogTransformation  (if all y > -1)
                              YeoJohnsonTransformation  (otherwise)

    Returns
    -------
    (transform_class, skewness_value)
    transform_class is one of the feature_encoding classes, or None.
    """
    s     = float(skew(y.dropna()))
    abs_s = abs(s)
    logger.info(f"auto_select_transform_class: skewness = {s:.4f}")

    if abs_s < _SKEW_MOD:
        logger.info("  -> None (distribution approximately symmetric).")
        return None, s
    elif abs_s < _SKEW_HIGH:
        logger.info("  -> SquareRootTransformation (moderate skew).")
        return SquareRootTransformation, s
    else:
        if (y > -1).all():
            logger.info("  -> LogTransformation (high skew, y > -1).")
            return LogTransformation, s
        else:
            logger.info("  -> YeoJohnsonTransformation (high skew, y has values <= -1).")
            return YeoJohnsonTransformation, s


# ---------------------------------------------------------------------------
# TransformedTargetRegressorPipeline
# ---------------------------------------------------------------------------

class TransformedTargetRegressorPipeline:
    """
    Combines any ModelBuildingRegressorStrategy with any feature_encoding
    transform class inside sklearn's TransformedTargetRegressor.

    The fitted object is a real sklearn TransformedTargetRegressor so you get:
        .fit(X, y)
        .predict(X)          -> predictions in ORIGINAL scale
        .score(X, y)         -> R2 on original scale
        .regressor_.coef_    -> underlying model attributes

    Parameters
    ----------
    model_strategy   : ModelBuildingRegressorStrategy from model_building_regressor.py
    transform_class  : A class from feature_encoding.py, None, or "auto" (default).
                       "auto" detects skewness and picks automatically.
    transform_kwargs : Extra kwargs for PowerTransformer (e.g. {"standardize": True}).
    **model_kwargs   : Extra kwargs for the model (e.g. n_estimators=100).

    Attributes after fit()
    ----------------------
    tt               : fitted TransformedTargetRegressor (sklearn object)
    transform_used_  : name of the transform class actually used
    skewness_        : skewness of y_train

    Usage
    -----
    from feature_encoding import LogTransformation, YeoJohnsonTransformation
    from model_building_regressor import RandomForestRegressorStrategy

    # Auto mode
    p = TransformedTargetRegressorPipeline(
            model_strategy=RandomForestRegressorStrategy(),
            transform_class="auto",
            n_estimators=100, random_state=42)
    p.fit(X_train, y_train)
    p.predict(X_test)        # original scale
    p.score(X_test, y_test)
    p.tt.regressor_.feature_importances_

    # Manual
    p = TransformedTargetRegressorPipeline(
            model_strategy=LinearRegressionStrategy(),
            transform_class=LogTransformation)
    p.fit(X_train, y_train)
    p.tt.regressor_.coef_    # same as sklearn example
    """

    def __init__(
        self,
        model_strategy: ModelBuildingRegressorStrategy,
        transform_class=  "auto",
        transform_kwargs: Optional[dict] = None,
        **model_kwargs: Any,
    ):
        self.model_strategy   = model_strategy
        self.transform_class  = transform_class
        self.transform_kwargs = transform_kwargs or {}
        self.model_kwargs     = model_kwargs

        self._builder                              = ModelBuilder(model_strategy)
        self.tt: Optional[TransformedTargetRegressor] = None
        self.transform_used_: Optional[str]        = None
        self.skewness_:        Optional[float]     = None

    # ------------------------------------------------------------------

    def fit(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
    ) -> "TransformedTargetRegressorPipeline":
        """
        Select transform -> get sklearn transformer -> wrap with
        TransformedTargetRegressor -> fit on training data.
        """
        logger.info("TransformedTargetRegressorPipeline.fit() started.")

        # 1. Resolve which feature_encoding class to use
        if self.transform_class == "auto":
            chosen_class, self.skewness_ = auto_select_transform_class(y_train)
        else:
            chosen_class   = self.transform_class
            self.skewness_ = float(skew(y_train.dropna()))

        self.transform_used_ = (
            chosen_class.__name__ if chosen_class is not None else "none"
        )
        logger.info(f"  transform_used = '{self.transform_used_}'")

        # 2. Get unfitted sklearn regressor via clone trick
        raw_model = self._get_unfitted_model(X_train, y_train)

        # 3. Get sklearn transformer from registry (fresh clone each fit)
        sklearn_transformer = get_sklearn_transformer(chosen_class)
        if self.transform_kwargs and sklearn_transformer is not None:
            sklearn_transformer.set_params(**self.transform_kwargs)

        # 4. Build TransformedTargetRegressor
        #    - sklearn TTR with transformer= (PowerTransformer etc.)
        #    - sklearn TTR with func=/inverse_func= (FunctionTransformer)
        #    - sklearn TTR with func=None (identity, no transform)
        if sklearn_transformer is None:
            # Identity — same as plain regressor
            self.tt = TransformedTargetRegressor(
                regressor=raw_model,
                func=None,
                inverse_func=None,
            )
            logger.info("  TransformedTargetRegressor: identity (no transform).")

        elif isinstance(sklearn_transformer, FunctionTransformer):
            # Stateless: pass func/inverse_func directly
            # This is exactly the sklearn docs pattern:
            #   TransformedTargetRegressor(regressor=..., func=np.log1p, inverse_func=np.expm1)
            self.tt = TransformedTargetRegressor(
                regressor=raw_model,
                func=sklearn_transformer.func,
                inverse_func=sklearn_transformer.inverse_func,
            )
            logger.info(
                f"  TransformedTargetRegressor("
                f"func={sklearn_transformer.func.__name__}, "
                f"inverse_func={sklearn_transformer.inverse_func.__name__})."
            )

        else:
            # Stateful (PowerTransformer): pass as transformer=
            self.tt = TransformedTargetRegressor(
                regressor=raw_model,
                transformer=sklearn_transformer,
            )
            logger.info(
                f"  TransformedTargetRegressor(transformer={sklearn_transformer})."
            )

        # 5. Fit — sklearn handles transform(y_train) internally
        self.tt.fit(X_train, y_train)
        logger.info("TransformedTargetRegressorPipeline.fit() complete.")
        return self

    # ------------------------------------------------------------------

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Predict in original scale — inverse_func applied automatically."""
        self._check_fitted()
        return self.tt.predict(X)

    def score(self, X: pd.DataFrame, y: pd.Series) -> float:
        """R2 score on original scale."""
        self._check_fitted()
        return self.tt.score(X, y)

    def set_model_strategy(
        self,
        strategy: ModelBuildingRegressorStrategy,
        **model_kwargs: Any,
    ) -> None:
        """Swap model strategy. Pass new model_kwargs if needed. Call fit() again."""
        logger.info(f"Model strategy -> {type(strategy).__name__}.")
        self.model_strategy = strategy
        self.model_kwargs   = model_kwargs
        self._builder       = ModelBuilder(strategy)
        self.tt             = None

    def set_transform(self, transform_class, **transform_kwargs) -> None:
        """Swap transform class (from feature_encoding.py). Call fit() again."""
        name = transform_class.__name__ if hasattr(transform_class, "__name__") else str(transform_class)
        logger.info(f"Transform -> {name}.")
        self.transform_class  = transform_class
        self.transform_kwargs = transform_kwargs
        self.tt               = None

    @property
    def regressor_(self) -> RegressorMixin:
        """The underlying fitted sklearn regressor (same as tt.regressor_)."""
        self._check_fitted()
        return self.tt.regressor_

    @property
    def transform_summary(self) -> dict:
        return {
            "transform_requested": (
                self.transform_class.__name__
                if hasattr(self.transform_class, "__name__")
                else str(self.transform_class)
            ),
            "transform_used":  self.transform_used_,
            "skewness":        round(self.skewness_, 4) if self.skewness_ is not None else None,
            "fitted":          self.tt is not None,
        }

    # ------------------------------------------------------------------
    # Private
    # ------------------------------------------------------------------

    def _check_fitted(self) -> None:
        if self.tt is None:
            raise RuntimeError(
                "Pipeline not fitted. Call fit(X_train, y_train) first."
            )

    def _get_unfitted_model(
        self,
        X_ref: pd.DataFrame,
        y_ref: pd.Series,
    ) -> RegressorMixin:
        """
        Use ModelBuilder for a tiny dummy fit, then sklearn clone() to get
        a fresh unfitted model with the same hyperparameters.
        No changes to model_building_regressor.py needed.
        """
        dummy_X = X_ref.iloc[:2].copy()
        dummy_y = y_ref.iloc[:2].copy()
        fitted  = self._builder.build_and_train(
            dummy_X, dummy_y, **self.model_kwargs
        )
        return clone(fitted)


# ---------------------------------------------------------------------------
# Example usage
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    """
    # ── Exact sklearn docs pattern ──────────────────────────────────────
    import numpy as np
    from sklearn.linear_model import LinearRegression
    from sklearn.compose import TransformedTargetRegressor

    tt = TransformedTargetRegressor(regressor=LinearRegression(),
                                    func=np.log, inverse_func=np.exp)
    X = np.arange(4).reshape(-1, 1)
    y = np.exp(2 * X).ravel()
    tt.fit(X, y)
    print(tt.score(X, y))
    print(tt.regressor_.coef_)

    # ── Pipeline with feature_encoding classes + model strategies ───────
    import pandas as pd
    from sklearn.datasets import fetch_california_housing
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import r2_score

    from feature_encoding import (
        LogTransformation, SquareRootTransformation,
        YeoJohnsonTransformation, BoxCoxTransformation,
        SquareTransformation,
    )
    from model_building_regressor import (
        LinearRegressionStrategy, RandomForestRegressorStrategy,
        RidgeRegressionStrategy, XGBRegressorStrategy,
    )

    data = fetch_california_housing()
    X = pd.DataFrame(data.data, columns=data.feature_names)
    y = pd.Series(data.target, name="Price")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # Auto mode — detects skewness, picks transform automatically
    p = TransformedTargetRegressorPipeline(
            model_strategy=RandomForestRegressorStrategy(),
            transform_class="auto",
            n_estimators=100, random_state=42)
    p.fit(X_train, y_train)
    print(p.transform_summary)
    print(f"R2: {p.score(X_test, y_test):.4f}")
    print(p.tt.regressor_.feature_importances_)   # sklearn TTR attribute

    # Manual — LogTransformation from feature_encoding.py
    p2 = TransformedTargetRegressorPipeline(
             model_strategy=LinearRegressionStrategy(),
             transform_class=LogTransformation)
    p2.fit(X_train, y_train)
    print(p2.tt.regressor_.coef_)    # same as sklearn docs example
    print(f"R2: {p2.score(X_test, y_test):.4f}")

    # Yeo-Johnson (stateful PowerTransformer)
    p3 = TransformedTargetRegressorPipeline(
             model_strategy=XGBRegressorStrategy(),
             transform_class=YeoJohnsonTransformation)
    p3.fit(X_train, y_train)
    print(f"R2: {p3.score(X_test, y_test):.4f}")
    """
    pass
