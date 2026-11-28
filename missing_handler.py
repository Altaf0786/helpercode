import logging
from abc import ABC, abstractmethod
from typing import List, Optional

import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer, KNNImputer, MissingIndicator, SimpleImputer

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)


# ---------------------------------------------------------------------------
# Abstract Base Class
# ---------------------------------------------------------------------------

class MissingValueHandlingStrategy(ABC):
    """
    Interface for all missing value handling strategies.

    Two-method design — same pattern as feature_encoding.py — prevents
    data leakage: fit_transform() is called once on training data,
    then transform() is called on validation / test data without re-fitting.

    Every strategy must NOT mutate the input DataFrame (always returns a copy).
    """

    @abstractmethod
    def fit_transform(
        self,
        df: pd.DataFrame,
        columns: Optional[List[str]] = None,
    ) -> pd.DataFrame:
        """
        Fit imputation parameters on df and return the imputed DataFrame.

        Parameters
        ----------
        df      : Training DataFrame. Never mutated.
        columns : Columns to impute. None = all columns.

        Returns
        -------
        pd.DataFrame : Imputed copy of df.
        """
        pass

    @abstractmethod
    def transform(
        self,
        df: pd.DataFrame,
        columns: Optional[List[str]] = None,
    ) -> pd.DataFrame:
        """
        Impute df using already-fitted parameters (no re-fitting).

        Parameters
        ----------
        df      : Validation / test DataFrame. Never mutated.
        columns : Same columns used in fit_transform.

        Returns
        -------
        pd.DataFrame : Imputed copy of df.

        Raises
        ------
        RuntimeError : If called before fit_transform().
        """
        pass

    # Convenience alias so existing code using handle() still works
    def handle(
        self,
        df: pd.DataFrame,
        columns: Optional[List[str]] = None,
    ) -> pd.DataFrame:
        """Alias for fit_transform(). Use fit_transform/transform for new code."""
        return self.fit_transform(df, columns)

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}()"

    # ------------------------------------------------------------------
    # Shared helper
    # ------------------------------------------------------------------

    @staticmethod
    def _resolve_columns(
        df: pd.DataFrame,
        columns: Optional[List[str]],
    ) -> List[str]:
        """Return columns list, defaulting to all columns if None."""
        if columns is not None:
            missing = [c for c in columns if c not in df.columns]
            if missing:
                raise ValueError(f"Columns not found in DataFrame: {missing}")
            return columns
        return df.columns.tolist()


# ---------------------------------------------------------------------------
# Strategy 1 — KNN Imputation
# ---------------------------------------------------------------------------

class KNNImputationStrategy(MissingValueHandlingStrategy):
    """
    K-Nearest Neighbours imputation.

    Parameters
    ----------
    n_neighbors : Number of neighbours (default 5).
    """

    def __init__(self, n_neighbors: int = 5):
        self.n_neighbors = n_neighbors
        self._imputer: Optional[KNNImputer] = None
        self._columns:  Optional[List[str]] = None

    def fit_transform(
        self,
        df: pd.DataFrame,
        columns: Optional[List[str]] = None,
    ) -> pd.DataFrame:
        cols = self._resolve_columns(df, columns)
        self._columns = cols
        logging.info(f"KNNImputationStrategy: fit_transform on {cols}.")
        df_out = df.copy()
        self._imputer = KNNImputer(n_neighbors=self.n_neighbors)
        df_out[cols]  = self._imputer.fit_transform(df_out[cols])
        logging.info("KNN fit_transform complete.")
        return df_out

    def transform(
        self,
        df: pd.DataFrame,
        columns: Optional[List[str]] = None,
    ) -> pd.DataFrame:
        if self._imputer is None:
            raise RuntimeError(
                "KNNImputationStrategy.transform() called before fit_transform()."
            )
        cols = columns if columns is not None else self._columns
        logging.info(f"KNNImputationStrategy: transform on {cols}.")
        df_out = df.copy()
        df_out[cols] = self._imputer.transform(df_out[cols])
        return df_out


# ---------------------------------------------------------------------------
# Strategy 2 — MICE Imputation
# ---------------------------------------------------------------------------

class MICEImputationStrategy(MissingValueHandlingStrategy):
    """
    MICE — Multiple Imputation by Chained Equations (sklearn IterativeImputer).

    Parameters
    ----------
    max_iter     : Maximum iterations (default 10).
    random_state : Seed (default 42).
    """

    def __init__(self, max_iter: int = 10, random_state: int = 42):
        self.max_iter     = max_iter
        self.random_state = random_state
        self._imputer: Optional[IterativeImputer] = None
        self._columns:  Optional[List[str]]       = None

    def fit_transform(
        self,
        df: pd.DataFrame,
        columns: Optional[List[str]] = None,
    ) -> pd.DataFrame:
        cols = self._resolve_columns(df, columns)
        self._columns = cols
        logging.info(f"MICEImputationStrategy: fit_transform on {cols}.")
        df_out = df.copy()
        self._imputer = IterativeImputer(
            max_iter=self.max_iter, random_state=self.random_state
        )
        df_out[cols] = self._imputer.fit_transform(df_out[cols])
        logging.info("MICE fit_transform complete.")
        return df_out

    def transform(
        self,
        df: pd.DataFrame,
        columns: Optional[List[str]] = None,
    ) -> pd.DataFrame:
        if self._imputer is None:
            raise RuntimeError(
                "MICEImputationStrategy.transform() called before fit_transform()."
            )
        cols = columns if columns is not None else self._columns
        logging.info(f"MICEImputationStrategy: transform on {cols}.")
        df_out = df.copy()
        df_out[cols] = self._imputer.transform(df_out[cols])
        return df_out


# ---------------------------------------------------------------------------
# Strategy 3 — Simple Imputation
# ---------------------------------------------------------------------------

class SimpleImputationStrategy(MissingValueHandlingStrategy):
    """
    Statistical imputation using sklearn SimpleImputer.

    Parameters
    ----------
    strategy   : 'mean', 'median', 'most_frequent', or 'constant'.
    fill_value : Value used when strategy='constant'.
    """

    def __init__(self, strategy: str = "mean", fill_value=None):
        self.strategy   = strategy
        self.fill_value = fill_value
        self._imputer: Optional[SimpleImputer] = None
        self._columns:  Optional[List[str]]    = None

    def fit_transform(
        self,
        df: pd.DataFrame,
        columns: Optional[List[str]] = None,
    ) -> pd.DataFrame:
        cols = self._resolve_columns(df, columns)
        self._columns = cols
        logging.info(
            f"SimpleImputationStrategy: fit_transform on {cols} "
            f"(strategy='{self.strategy}')."
        )
        df_out = df.copy()
        self._imputer = SimpleImputer(
            strategy=self.strategy, fill_value=self.fill_value
        )
        df_out[cols] = self._imputer.fit_transform(df_out[cols])
        logging.info("Simple fit_transform complete.")
        return df_out

    def transform(
        self,
        df: pd.DataFrame,
        columns: Optional[List[str]] = None,
    ) -> pd.DataFrame:
        if self._imputer is None:
            raise RuntimeError(
                "SimpleImputationStrategy.transform() called before fit_transform()."
            )
        cols = columns if columns is not None else self._columns
        logging.info(
            f"SimpleImputationStrategy: transform on {cols} "
            f"(strategy='{self.strategy}')."
        )
        df_out = df.copy()
        df_out[cols] = self._imputer.transform(df_out[cols])
        return df_out


# ---------------------------------------------------------------------------
# Strategy 4 — Random Forest Imputation
# ---------------------------------------------------------------------------

class RandomForestImputationStrategy(MissingValueHandlingStrategy):
    """
    Random Forest imputation.

    For each column with missing values, trains a Random Forest on complete rows
    using all other columns as features, then predicts the missing values.

    - Numeric columns  → RandomForestRegressor
    - Categorical cols → RandomForestClassifier

    Fitted models are stored so transform() reuses them on test data.

    Parameters
    ----------
    n_estimators : Number of trees (default 100).
    random_state : Seed (default 42).
    max_iter     : Number of passes over all missing columns (default 5).
    """

    def __init__(
        self,
        n_estimators: int = 100,
        random_state: int = 42,
        max_iter: int = 5,
    ):
        self.n_estimators = n_estimators
        self.random_state = random_state
        self.max_iter     = max_iter
        # {col: (fitted_model, usable_feature_cols)}
        self._models: dict = {}
        self._columns: Optional[List[str]] = None

    def fit_transform(
        self,
        df: pd.DataFrame,
        columns: Optional[List[str]] = None,
    ) -> pd.DataFrame:
        cols = self._resolve_columns(df, columns)
        self._columns = cols
        self._models  = {}
        logging.info(
            f"RandomForestImputationStrategy: fit_transform "
            f"(n_estimators={self.n_estimators}, max_iter={self.max_iter})."
        )
        df_out = df.copy()
        missing_cols = [c for c in cols if df_out[c].isnull().any()]

        if not missing_cols:
            logging.info("No missing values found — skipping RF imputation.")
            return df_out

        for iteration in range(self.max_iter):
            logging.info(f"  RF pass {iteration + 1}/{self.max_iter}.")
            for col in missing_cols:
                missing_mask = df_out[col].isnull()
                if not missing_mask.any():
                    continue

                feature_cols = [c for c in cols if c != col]
                train_rows   = df_out[~missing_mask]
                pred_rows    = df_out[missing_mask]

                usable = [
                    c for c in feature_cols
                    if train_rows[c].isnull().sum() == 0
                    and pred_rows[c].isnull().sum() == 0
                ]
                if not usable:
                    logging.warning(
                        f"  No usable features for '{col}'. Skipping."
                    )
                    continue

                if pd.api.types.is_numeric_dtype(df_out[col]):
                    model = RandomForestRegressor(
                        n_estimators=self.n_estimators,
                        random_state=self.random_state,
                        n_jobs=-1,
                    )
                else:
                    model = RandomForestClassifier(
                        n_estimators=self.n_estimators,
                        random_state=self.random_state,
                        n_jobs=-1,
                    )

                model.fit(train_rows[usable], train_rows[col])
                df_out.loc[missing_mask, col] = model.predict(pred_rows[usable])

                # Store last fitted model + feature set for transform()
                self._models[col] = (model, usable)

        logging.info("RF fit_transform complete.")
        return df_out

    def transform(
        self,
        df: pd.DataFrame,
        columns: Optional[List[str]] = None,
    ) -> pd.DataFrame:
        if not self._models:
            raise RuntimeError(
                "RandomForestImputationStrategy.transform() called before fit_transform()."
            )
        cols = columns if columns is not None else self._columns
        logging.info("RandomForestImputationStrategy: transform.")
        df_out = df.copy()

        for col, (model, usable) in self._models.items():
            if col not in df_out.columns:
                logging.warning(f"Column '{col}' not in DataFrame — skipping.")
                continue
            missing_mask = df_out[col].isnull()
            if not missing_mask.any():
                continue
            pred_rows = df_out[missing_mask]
            # Only use usable features that are available and complete in pred set
            available = [
                c for c in usable
                if c in pred_rows.columns and pred_rows[c].isnull().sum() == 0
            ]
            if not available:
                logging.warning(
                    f"  No usable features available for '{col}' in transform. "
                    "Skipping."
                )
                continue
            df_out.loc[missing_mask, col] = model.predict(pred_rows[available])

        logging.info("RF transform complete.")
        return df_out


# ---------------------------------------------------------------------------
# Strategy 5 — Missing Indicator
# ---------------------------------------------------------------------------

class MissingIndicatorStrategy(MissingValueHandlingStrategy):
    """
    Adds binary (0/1) indicator columns for each column that has missing values,
    then drops the original columns with missingness.

    Useful to let a downstream model learn the missingness pattern itself.
    The set of indicator columns is fixed at fit_transform time — transform()
    uses the same columns (no re-fitting).

    Parameters
    ----------
    columns : Explicit list of columns to create indicators for.
              None = all columns with missing values (detected at fit time).
    """

    def __init__(self) -> None:
        self._indicator: Optional[MissingIndicator] = None
        self._missing_cols: Optional[List[str]]     = None
        self._indicator_names: Optional[List[str]]  = None

    def fit_transform(
        self,
        df: pd.DataFrame,
        columns: Optional[List[str]] = None,
    ) -> pd.DataFrame:
        scope = df[columns] if columns is not None else df
        logging.info("MissingIndicatorStrategy: fit_transform.")
        df_out = df.copy()

        self._indicator = MissingIndicator(features="missing-only")
        indicator_array = self._indicator.fit_transform(scope)

        self._missing_cols    = scope.columns[self._indicator.features_].tolist()
        self._indicator_names = [f"{c}_missing" for c in self._missing_cols]

        indicator_df = pd.DataFrame(
            indicator_array.astype(int),
            columns=self._indicator_names,
            index=df_out.index,
        )
        df_out = pd.concat([df_out, indicator_df], axis=1)
        df_out.drop(columns=self._missing_cols, inplace=True)

        logging.info(
            f"  Added: {self._indicator_names}. "
            f"  Dropped: {self._missing_cols}."
        )
        return df_out

    def transform(
        self,
        df: pd.DataFrame,
        columns: Optional[List[str]] = None,
    ) -> pd.DataFrame:
        if self._indicator is None:
            raise RuntimeError(
                "MissingIndicatorStrategy.transform() called before fit_transform()."
            )
        logging.info("MissingIndicatorStrategy: transform.")
        scope  = df[self._missing_cols] if self._missing_cols is not None else df
        df_out = df.copy()

        indicator_array = self._indicator.transform(scope)
        indicator_df = pd.DataFrame(
            indicator_array.astype(int),
            columns=self._indicator_names,
            index=df_out.index,
        )
        df_out = pd.concat([df_out, indicator_df], axis=1)
        df_out.drop(columns=self._missing_cols, inplace=True)
        return df_out


# ---------------------------------------------------------------------------
# Strategy 6 — Delete by Missing Threshold
# ---------------------------------------------------------------------------

class DeleteMissingValuesStrategy(MissingValueHandlingStrategy):
    """
    Drops rows or columns whose non-missing fraction falls below `threshold`.

    This strategy is stateless — fit_transform and transform do the same thing
    (deletion is applied to whatever data is passed, no fitting required).

    Parameters
    ----------
    axis      : 0 = drop rows, 1 = drop columns (default 0).
    threshold : Minimum fraction of NON-missing values to keep (default 0.5).
    """

    def __init__(self, axis: int = 0, threshold: float = 0.5):
        if axis not in (0, 1):
            raise ValueError(f"axis must be 0 or 1, got {axis}.")
        if not 0.0 < threshold <= 1.0:
            raise ValueError(
                f"threshold must be in (0, 1], got {threshold}."
            )
        self.axis      = axis
        self.threshold = threshold

    def fit_transform(
        self,
        df: pd.DataFrame,
        columns: Optional[List[str]] = None,
    ) -> pd.DataFrame:
        return self._delete(df, columns)

    def transform(
        self,
        df: pd.DataFrame,
        columns: Optional[List[str]] = None,
    ) -> pd.DataFrame:
        """Stateless — applies the same threshold deletion as fit_transform."""
        return self._delete(df, columns)

    def _delete(
        self,
        df: pd.DataFrame,
        columns: Optional[List[str]],
    ) -> pd.DataFrame:
        label = "rows" if self.axis == 0 else "columns"
        logging.info(
            f"DeleteMissingValuesStrategy: dropping {label} with "
            f"< {self.threshold * 100:.0f}% non-missing values."
        )
        # When columns specified and axis=1, filter to those columns only
        if columns is not None and self.axis == 1:
            df_scope = df[columns]
        else:
            df_scope = df.copy()

        if self.axis == 0:
            thresh = int(df_scope.shape[1] * self.threshold)
        else:
            thresh = int(df_scope.shape[0] * self.threshold)

        df_cleaned = df_scope.dropna(axis=self.axis, thresh=thresh)

        if self.axis == 0:
            dropped = df.shape[0] - df_cleaned.shape[0]
            logging.info(
                f"  Rows dropped: {dropped}. "
                f"Remaining shape: {df_cleaned.shape}."
            )
        else:
            # Count against scoped shape so the log reflects what was actually eligible
            scoped_cols = len(columns) if columns is not None else df.shape[1]
            dropped = scoped_cols - df_cleaned.shape[1]
            logging.info(
                f"  Columns dropped: {dropped}. "
                f"Remaining shape: {df_cleaned.shape}."
            )

        return df_cleaned


# ---------------------------------------------------------------------------
# Context Class
# ---------------------------------------------------------------------------

class MissingValueHandler:
    """
    Context class that delegates to the active strategy.

    Follows the same fit/transform pattern as FeatureEngineering in
    feature_encoding.py — prevents data leakage on test data.

    Usage
    -----
    handler = MissingValueHandler(SimpleImputationStrategy(strategy='median'))

    # Train
    X_train_clean = handler.fit_transform(X_train, columns=['age', 'salary'])
    # Test — uses training statistics, no re-fitting
    X_test_clean  = handler.transform(X_test, columns=['age', 'salary'])

    # Swap strategy
    handler.set_strategy(KNNImputationStrategy(n_neighbors=3))
    X_train_clean = handler.fit_transform(X_train)
    X_test_clean  = handler.transform(X_test)
    """

    def __init__(self, strategy: MissingValueHandlingStrategy):
        self._strategy = strategy
        logging.info(
            f"MissingValueHandler initialised with {type(strategy).__name__}."
        )

    def set_strategy(self, strategy: MissingValueHandlingStrategy) -> None:
        logging.info(f"Strategy switched to {type(strategy).__name__}.")
        self._strategy = strategy

    def fit_transform(
        self,
        df: pd.DataFrame,
        columns: Optional[List[str]] = None,
    ) -> pd.DataFrame:
        """Fit on training data and return the imputed DataFrame."""
        logging.info(
            f"MissingValueHandler.fit_transform — "
            f"strategy: {type(self._strategy).__name__}."
        )
        return self._strategy.fit_transform(df, columns)

    def transform(
        self,
        df: pd.DataFrame,
        columns: Optional[List[str]] = None,
    ) -> pd.DataFrame:
        """
        Apply fitted parameters to new data — no re-fitting.
        Call fit_transform() on training data first.
        """
        logging.info(
            f"MissingValueHandler.transform — "
            f"strategy: {type(self._strategy).__name__}."
        )
        return self._strategy.transform(df, columns)

    # Backward-compat alias
    def handle_missing_values(
        self,
        df: pd.DataFrame,
        columns: Optional[List[str]] = None,
    ) -> pd.DataFrame:
        """Alias for fit_transform(). Use fit_transform/transform for new code."""
        return self.fit_transform(df, columns)


# ---------------------------------------------------------------------------
# Example usage
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    """
    import pandas as pd
    import numpy as np
    from sklearn.model_selection import train_test_split

    np.random.seed(42)
    n = 200
    df = pd.DataFrame({
        'A': np.where(np.random.rand(n) < 0.15, np.nan, np.random.normal(5, 1, n)),
        'B': np.where(np.random.rand(n) < 0.10, np.nan, np.random.normal(10, 2, n)),
        'C': np.where(np.random.rand(n) < 0.20, np.nan, np.random.normal(0, 1, n)),
        'target': np.random.randint(0, 2, n),
    })

    X = df.drop(columns='target')
    y = df['target']
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # --- Simple (mean) ---
    handler = MissingValueHandler(SimpleImputationStrategy(strategy='mean'))
    X_train_clean = handler.fit_transform(X_train)   # fits on train
    X_test_clean  = handler.transform(X_test)         # uses train stats

    # --- KNN ---
    handler.set_strategy(KNNImputationStrategy(n_neighbors=3))
    X_train_knn = handler.fit_transform(X_train)
    X_test_knn  = handler.transform(X_test)

    # --- MICE ---
    handler.set_strategy(MICEImputationStrategy(max_iter=5))
    X_train_mice = handler.fit_transform(X_train)
    X_test_mice  = handler.transform(X_test)

    # --- Random Forest ---
    handler.set_strategy(RandomForestImputationStrategy(n_estimators=50))
    X_train_rf = handler.fit_transform(X_train)
    X_test_rf  = handler.transform(X_test)

    # --- Missing Indicator ---
    handler.set_strategy(MissingIndicatorStrategy())
    X_train_ind = handler.fit_transform(X_train)
    X_test_ind  = handler.transform(X_test)

    # --- Delete ---
    handler.set_strategy(DeleteMissingValuesStrategy(axis=0, threshold=0.6))
    X_train_del = handler.fit_transform(X_train)
    """
    pass
