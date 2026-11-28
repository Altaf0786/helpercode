import logging
from abc import ABC, abstractmethod
from typing import Any, Dict, List, Literal, Optional, Tuple

import category_encoders as ce
import numpy as np
import pandas as pd
from scipy.special import boxcox1p
from scipy.special import inv_boxcox1p
from scipy.stats import skew
from sklearn.preprocessing import (
    MinMaxScaler, Normalizer, PowerTransformer,
    RobustScaler, StandardScaler,
)

# Setup logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")


# ---------------------------------------------------------------------------
# Abstract Base Class
# ---------------------------------------------------------------------------

class FeatureEngineeringStrategy(ABC):
    """
    Interface for all feature engineering strategies.

    Every strategy must implement:
    - fit_transform(df, y)  — fit on training data and transform it
    - transform(df)         — transform new data using already-fitted parameters

    This two-method design prevents data leakage: fit_transform() is called
    once on train data, then transform() is called on validation/test data.
    """

    @abstractmethod
    def fit_transform(self, df: pd.DataFrame, y=None) -> pd.DataFrame:
        """
        Fit on df and return the transformed DataFrame.

        Parameters:
        df (pd.DataFrame): Training DataFrame.
        y (pd.Series | None): Target for supervised encoders.

        Returns:
        pd.DataFrame: Transformed DataFrame.
        """
        pass

    @abstractmethod
    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Transform df using already-fitted parameters (no re-fitting).

        Parameters:
        df (pd.DataFrame): Validation / test DataFrame.

        Returns:
        pd.DataFrame: Transformed DataFrame.

        Raises:
        RuntimeError: If called before fit_transform().
        """
        pass

    # Keep apply_transformation as a convenience alias for fit_transform
    # so existing code that calls apply_transformation() still works.
    def apply_transformation(self, df: pd.DataFrame, y=None) -> pd.DataFrame:
        """Alias for fit_transform(). Use fit_transform / transform for new code."""
        return self.fit_transform(df, y)


# ---------------------------------------------------------------------------
# Encoding Strategies (category_encoders)
# ---------------------------------------------------------------------------

class CommonEncoder(FeatureEngineeringStrategy):
    """
    Generic wrapper around any category_encoders encoder class.

    Separates fit_transform (train) from transform (test) so that
    encoder statistics learned on training data are not recalculated
    on test data.

    Parameters:
    features (list): Columns to encode.
    encoder_class: A category_encoders encoder class.
    **params: Keyword arguments forwarded to the encoder constructor.
    """

    def __init__(self, features: List[str], encoder_class, **params):
        self.features      = features
        self.encoder_class = encoder_class
        self.params        = params
        self.encoder       = None
        logging.info(
            f"Initialized {self.__class__.__name__} | "
            f"features={features} | params={params}"
        )

    def fit_transform(self, df: pd.DataFrame, y=None) -> pd.DataFrame:
        """Fit encoder on df[features] and return transformed DataFrame."""
        try:
            logging.info(f"{self.__class__.__name__}: fit_transform on {self.features}.")
            self.encoder = self.encoder_class(cols=self.features, **self.params)
            transformed  = self.encoder.fit_transform(df[self.features], y)
            # Some category_encoders reset the index — restore it before joining
            # to prevent NaN rows when the original DataFrame has a non-default index.
            transformed.index = df.index
            result = df.drop(columns=self.features).join(transformed)
            logging.info(f"  Output columns: {result.columns.tolist()}")
            return result
        except Exception as e:
            logging.error(f"fit_transform failed: {e}")
            raise

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Transform df using the already-fitted encoder (no re-fitting)."""
        if self.encoder is None:
            raise RuntimeError(
                f"{self.__class__.__name__}.transform() called before fit_transform(). "
                "Call fit_transform() on training data first."
            )
        try:
            logging.info(f"{self.__class__.__name__}: transform on {self.features}.")
            transformed = self.encoder.transform(df[self.features])
            # Restore original index in case the encoder reset it
            transformed.index = df.index
            return df.drop(columns=self.features).join(transformed)
        except Exception as e:
            logging.error(f"transform failed: {e}")
            raise


# ---------------------------------------------------------------------------
# Concrete Encoding Strategies
# ---------------------------------------------------------------------------

class BackwardDifferenceEncoding(CommonEncoder):
    def __init__(self, features: List[str], **params):
        super().__init__(features, ce.BackwardDifferenceEncoder, **params)

class BaseNEncoding(CommonEncoder):
    def __init__(self, features: List[str], base: int = 3, **params):
        params.setdefault("base", base)
        super().__init__(features, ce.BaseNEncoder, **params)

class BinaryEncoding(CommonEncoder):
    def __init__(self, features: List[str], **params):
        super().__init__(features, ce.BinaryEncoder, **params)

class CatBoostEncoding(CommonEncoder):
    def __init__(self, features: List[str], **params):
        super().__init__(features, ce.CatBoostEncoder, **params)

class CountEncoding(CommonEncoder):
    def __init__(self, features: List[str], **params):
        super().__init__(features, ce.CountEncoder, **params)

class GLMMEncoding(CommonEncoder):
    def __init__(self, features: List[str], **params):
        super().__init__(features, ce.GLMMEncoder, **params)

class GrayEncoding(CommonEncoder):
    def __init__(self, features: List[str], **params):
        super().__init__(features, ce.GrayEncoder, **params)

class HashingEncoding(CommonEncoder):
    def __init__(self, features: List[str], **params):
        super().__init__(features, ce.HashingEncoder, **params)

class HelmertEncoding(CommonEncoder):
    def __init__(self, features: List[str], **params):
        super().__init__(features, ce.HelmertEncoder, **params)

class JamesSteinEncoding(CommonEncoder):
    def __init__(self, features: List[str], **params):
        super().__init__(features, ce.JamesSteinEncoder, **params)

class LeaveOneOutEncoding(CommonEncoder):
    def __init__(self, features: List[str], **params):
        super().__init__(features, ce.LeaveOneOutEncoder, **params)

class OneHotEncoding(CommonEncoder):
    def __init__(self, features: List[str], **params):
        super().__init__(features, ce.OneHotEncoder, **params)

class OrdinalEncoding(CommonEncoder):
    def __init__(self, features: List[str], **params):
        super().__init__(features, ce.OrdinalEncoder, **params)

class PolynomialEncoding(CommonEncoder):
    def __init__(self, features: List[str], **params):
        super().__init__(features, ce.PolynomialEncoder, **params)

class TargetEncoding(CommonEncoder):
    def __init__(self, features: List[str], **params):
        super().__init__(features, ce.TargetEncoder, **params)

class SumEncoding(CommonEncoder):
    def __init__(self, features: List[str], **params):
        super().__init__(features, ce.SumEncoder, **params)

class WoEEncoding(CommonEncoder):
    def __init__(self, features: List[str], **params):
        super().__init__(features, ce.WOEEncoder, **params)


# ---------------------------------------------------------------------------
# Transformation Strategies (mathematical transforms)
# ---------------------------------------------------------------------------

class TransformationStrategy(FeatureEngineeringStrategy):
    """
    Applies a stateless element-wise function to selected numeric columns.

    Because these transforms are stateless (no fitting required), both
    fit_transform() and transform() apply the same function.

    Parameters:
    features (list): Columns to transform.
    transformer_func (callable): Function(pd.Series, **params) → pd.Series.
    **params: Extra keyword arguments forwarded to transformer_func.
    """

    def __init__(self, features: List[str], transformer_func, **params):
        self.features         = features
        self.transformer_func = transformer_func
        self.params           = params
        logging.info(
            f"Initialized {self.__class__.__name__} | "
            f"features={features} | params={params}"
        )

    def _apply(self, df: pd.DataFrame) -> pd.DataFrame:
        result = df.copy()
        for feature in self.features:
            if feature in result.columns:
                result[feature] = self.transformer_func(result[feature], **self.params)
            else:
                logging.warning(f"Feature '{feature}' not found — skipping.")
        return result

    def fit_transform(self, df: pd.DataFrame, y=None) -> pd.DataFrame:
        logging.info(f"{self.__class__.__name__}: fit_transform on {self.features}.")
        return self._apply(df)

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        logging.info(f"{self.__class__.__name__}: transform on {self.features}.")
        return self._apply(df)


# ---------------------------------------------------------------------------
# Stateful Transformation Strategies (fit required)
# ---------------------------------------------------------------------------

class YeoJohnsonTransformation(FeatureEngineeringStrategy):
    """
    Yeo-Johnson power transformation.
    Fits a PowerTransformer on training data (learns lambda per feature),
    then applies the same lambdas when transforming test data.

    Parameters:
    features (list): Numeric columns to transform.
    standardize (bool): Whether to standardize output (default False).
    """

    def __init__(self, features: List[str], standardize: bool = False):
        self.features    = features
        self.standardize = standardize
        self._transformer: Optional[PowerTransformer] = None

    def fit_transform(self, df: pd.DataFrame, y=None) -> pd.DataFrame:
        logging.info(f"YeoJohnsonTransformation: fit_transform on {self.features}.")
        result = df.copy()
        self._transformer = PowerTransformer(
            method="yeo-johnson", standardize=self.standardize, copy=True
        )
        result[self.features] = self._transformer.fit_transform(result[self.features])
        return result

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        if self._transformer is None:
            raise RuntimeError(
                "YeoJohnsonTransformation.transform() called before fit_transform()."
            )
        logging.info(f"YeoJohnsonTransformation: transform on {self.features}.")
        result = df.copy()
        result[self.features] = self._transformer.transform(result[self.features])
        return result

    def inverse_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Reverse the Yeo-Johnson transform using the fitted lambdas."""
        if self._transformer is None:
            raise RuntimeError(
                "YeoJohnsonTransformation.inverse_transform() called before fit_transform()."
            )
        logging.info(f"YeoJohnsonTransformation: inverse_transform on {self.features}.")
        result = df.copy()
        result[self.features] = self._transformer.inverse_transform(result[self.features])
        return result


class BoxCoxTransformation(FeatureEngineeringStrategy):
    """
    Box-Cox power transformation via scipy's boxcox1p.
    Uses a fixed lambda (no fitting) — stateless but requires positive values.

    Note: Box-Cox requires strictly positive feature values.
    If any value is ≤ 0, a small constant (1e-9) is added automatically
    and a warning is logged.

    Parameters:
    features (list): Numeric columns to transform.
    lmbda (float): Box-Cox lambda parameter (default 0.5).
    """

    def __init__(self, features: List[str], lmbda: float = 0.5):
        self.features = features
        self.lmbda    = lmbda

    def _apply(self, df: pd.DataFrame) -> pd.DataFrame:
        result = df.copy()
        for feature in self.features:
            if feature not in result.columns:
                logging.warning(f"Feature '{feature}' not found — skipping.")
                continue
            series = result[feature]
            if (series <= 0).any():
                logging.warning(
                    f"BoxCox: '{feature}' contains values ≤ 0. "
                    "Adding 1e-9 shift. Consider using YeoJohnsonTransformation instead."
                )
                series = series + 1e-9
            result[feature] = boxcox1p(series, self.lmbda)
        return result

    def fit_transform(self, df: pd.DataFrame, y=None) -> pd.DataFrame:
        logging.info(f"BoxCoxTransformation: fit_transform on {self.features}.")
        return self._apply(df)

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        logging.info(f"BoxCoxTransformation: transform on {self.features}.")
        return self._apply(df)

    def inverse_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Reverse the boxcox1p transform: inv_boxcox1p(x, lmbda)."""
        logging.info(f"BoxCoxTransformation: inverse_transform on {self.features}.")
        result = df.copy()
        for feature in self.features:
            if feature not in result.columns:
                logging.warning(f"Feature '{feature}' not found — skipping.")
                continue
            result[feature] = inv_boxcox1p(result[feature], self.lmbda)
        return result


# ---------------------------------------------------------------------------
# Stateless element-wise transform functions
# ---------------------------------------------------------------------------

def log_transform(series: pd.Series, **kwargs) -> pd.Series:
    """log1p transform — handles zero values (log(1+x))."""
    return np.log1p(series)

def reciprocal_transform(series: pd.Series, **kwargs) -> pd.Series:
    """1/x transform — zeros are replaced with NaN to avoid division by zero."""
    return np.reciprocal(series.replace(0, np.nan))

def square_transform(series: pd.Series, **kwargs) -> pd.Series:
    return series ** 2

def square_root_transform(series: pd.Series, **kwargs) -> pd.Series:
    """sqrt transform — negative values become NaN."""
    return np.sqrt(series.clip(lower=0))

def cube_transform(series: pd.Series, **kwargs) -> pd.Series:
    return series ** 3


# Concrete stateless transformation strategy classes
class LogTransformation(TransformationStrategy):
    def __init__(self, features: List[str], **params):
        super().__init__(features, log_transform, **params)

class ReciprocalTransformation(TransformationStrategy):
    def __init__(self, features: List[str], **params):
        super().__init__(features, reciprocal_transform, **params)

class SquareTransformation(TransformationStrategy):
    def __init__(self, features: List[str], **params):
        super().__init__(features, square_transform, **params)

class SquareRootTransformation(TransformationStrategy):
    def __init__(self, features: List[str], **params):
        super().__init__(features, square_root_transform, **params)

class CubeTransformation(TransformationStrategy):
    def __init__(self, features: List[str], **params):
        super().__init__(features, cube_transform, **params)


# ---------------------------------------------------------------------------
# Scaling Strategies
# ---------------------------------------------------------------------------

class ScalingStrategy(FeatureEngineeringStrategy):
    """
    Scales selected numeric columns using a sklearn scaler.

    Separates fit_transform (train) from transform (test):
    - fit_transform: fits the scaler on training data and transforms it.
    - transform: applies the already-fitted scaler to test data — no re-fitting.

    Parameters:
    scaler_class: sklearn scaler class (e.g. StandardScaler).
    features (list): Columns to scale.
    **kwargs: Extra keyword arguments forwarded to the scaler constructor.
    """

    def __init__(self, scaler_class, features: List[str], **kwargs):
        self.scaler_class = scaler_class
        self.features     = features
        self.kwargs       = kwargs
        self._scaler      = None
        logging.info(
            f"Initialized {self.__class__.__name__} | "
            f"features={features} | params={kwargs}"
        )

    def fit_transform(self, df: pd.DataFrame, y=None) -> pd.DataFrame:
        """Fit scaler on df[features] and transform in-place (copy returned)."""
        logging.info(f"{self.__class__.__name__}: fit_transform on {self.features}.")
        result = df.copy()
        self._scaler = self.scaler_class(**self.kwargs)
        result[self.features] = self._scaler.fit_transform(result[self.features])
        return result

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Transform df using the already-fitted scaler — no re-fitting."""
        if self._scaler is None:
            raise RuntimeError(
                f"{self.__class__.__name__}.transform() called before fit_transform(). "
                "Call fit_transform() on training data first."
            )
        logging.info(f"{self.__class__.__name__}: transform on {self.features}.")
        result = df.copy()
        result[self.features] = self._scaler.transform(result[self.features])
        return result


# Concrete Scaling Implementations
class StandardScaling(ScalingStrategy):
    def __init__(self, features: List[str], **kwargs):
        super().__init__(StandardScaler, features, **kwargs)

class MinMaxScaling(ScalingStrategy):
    def __init__(self, features: List[str], **kwargs):
        super().__init__(MinMaxScaler, features, **kwargs)

class RobustScaling(ScalingStrategy):
    def __init__(self, features: List[str], **kwargs):
        super().__init__(RobustScaler, features, **kwargs)

class NormalizationScaling(ScalingStrategy):
    def __init__(self, features: List[str], **kwargs):
        super().__init__(Normalizer, features, **kwargs)


# ---------------------------------------------------------------------------
# Context Class
# ---------------------------------------------------------------------------

class FeatureEngineering:
    """
    Context class that delegates feature engineering to the active strategy.

    Correct usage pattern (no data leakage):
        eng = FeatureEngineering(StandardScaling(features=['age', 'salary']))
        X_train_scaled = eng.fit_transform(X_train)   # fits + transforms train
        X_test_scaled  = eng.transform(X_test)         # transforms test only

    Parameters:
    strategy (FeatureEngineeringStrategy): Initial strategy.
    """

    def __init__(self, strategy: FeatureEngineeringStrategy):
        self._strategy = strategy
        logging.info(f"FeatureEngineering initialized with {type(strategy).__name__}.")

    def set_strategy(self, strategy: FeatureEngineeringStrategy) -> None:
        """Hot-swap the active strategy."""
        logging.info(f"Strategy switched to {type(strategy).__name__}.")
        self._strategy = strategy

    def fit_transform(self, df: pd.DataFrame, y=None) -> pd.DataFrame:
        """
        Fit and transform training data.

        Parameters:
        df (pd.DataFrame): Training DataFrame.
        y (pd.Series | None): Target for supervised encoders.

        Returns:
        pd.DataFrame: Transformed DataFrame.
        """
        logging.info("FeatureEngineering: fit_transform.")
        return self._strategy.fit_transform(df, y)

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Transform test / validation data using fitted parameters.

        Parameters:
        df (pd.DataFrame): Test DataFrame.

        Returns:
        pd.DataFrame: Transformed DataFrame.
        """
        logging.info("FeatureEngineering: transform.")
        return self._strategy.transform(df)

    # Backward-compat alias
    def apply_transformation(self, df: pd.DataFrame, y=None) -> pd.DataFrame:
        """Alias for fit_transform(). Use fit_transform / transform for new code."""
        return self.fit_transform(df, y)


# Backward-compat alias for the old class name
Feature_Engineering = FeatureEngineering


# ---------------------------------------------------------------------------
# Example usage
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    """
    import pandas as pd
    import numpy as np
    import seaborn as sns
    from sklearn.model_selection import train_test_split

    df = sns.load_dataset('titanic')[['survived', 'sex', 'embarked', 'age', 'fare']].dropna()
    X = df.drop(columns='survived')
    y = df['survived']

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # ---- Encoding ----
    eng = FeatureEngineering(TargetEncoding(features=['sex', 'embarked']))
    X_train_enc = eng.fit_transform(X_train, y_train)   # fits on train
    X_test_enc  = eng.transform(X_test)                  # uses train statistics

    # ---- Scaling ----
    eng.set_strategy(StandardScaling(features=['age', 'fare']))
    X_train_sc = eng.fit_transform(X_train_enc)
    X_test_sc  = eng.transform(X_test_enc)

    # ---- Transformation ----
    eng.set_strategy(LogTransformation(features=['fare']))
    X_train_log = eng.fit_transform(X_train)
    X_test_log  = eng.transform(X_test)

    # ---- Yeo-Johnson (stateful) ----
    eng.set_strategy(YeoJohnsonTransformation(features=['age', 'fare']))
    X_train_yj = eng.fit_transform(X_train)
    X_test_yj  = eng.transform(X_test)
    """
    pass
