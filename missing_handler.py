import logging
from abc import ABC, abstractmethod
from typing import List, Optional

import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer, KNNImputer, MissingIndicator, SimpleImputer

# Setup logging configuration
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")


# ---------------------------------------------------------------------------
# Abstract Base Class
# ---------------------------------------------------------------------------

class MissingValueHandlingStrategy(ABC):
    """
    Interface for all missing value handling strategies.
    Every strategy must NOT mutate the input DataFrame.
    Always returns a new DataFrame.
    """

    @abstractmethod
    def handle(
        self,
        df: pd.DataFrame,
        columns: Optional[List[str]] = None,
    ) -> pd.DataFrame:
        """
        Handle missing values in df.

        Parameters:
        df (pd.DataFrame): Input DataFrame. Never mutated.
        columns (list | None): Columns to process. None = all columns.

        Returns:
        pd.DataFrame: New DataFrame with missing values handled.
        """
        pass


# ---------------------------------------------------------------------------
# Strategy 1 — KNN Imputation
# ---------------------------------------------------------------------------

class KNNImputationStrategy(MissingValueHandlingStrategy):
    """
    K-Nearest Neighbours imputation.
    Fills each missing value with the mean of the k nearest non-missing neighbours.

    Parameters:
    n_neighbors (int): Number of neighbours (default 5).
    """

    def __init__(self, n_neighbors: int = 5):
        self.imputer = KNNImputer(n_neighbors=n_neighbors)

    def handle(
        self,
        df: pd.DataFrame,
        columns: Optional[List[str]] = None,
    ) -> pd.DataFrame:
        logging.info(f"Applying KNN imputation (n_neighbors={self.imputer.n_neighbors}).")
        df_out = df.copy()
        cols = columns if columns is not None else df_out.columns.tolist()
        df_out[cols] = self.imputer.fit_transform(df_out[cols])
        logging.info("KNN imputation completed.")
        return df_out


# ---------------------------------------------------------------------------
# Strategy 2 — MICE Imputation
# ---------------------------------------------------------------------------

class MICEImputationStrategy(MissingValueHandlingStrategy):
    """
    MICE — Multiple Imputation by Chained Equations (sklearn IterativeImputer).
    Models each feature as a function of the others and iterates to convergence.

    Parameters:
    max_iter (int): Maximum iterations (default 10).
    random_state (int): Seed (default 42).
    """

    def __init__(self, max_iter: int = 10, random_state: int = 42):
        self.imputer = IterativeImputer(max_iter=max_iter, random_state=random_state)

    def handle(
        self,
        df: pd.DataFrame,
        columns: Optional[List[str]] = None,
    ) -> pd.DataFrame:
        logging.info("Applying MICE (IterativeImputer) imputation.")
        df_out = df.copy()
        cols = columns if columns is not None else df_out.columns.tolist()
        df_out[cols] = self.imputer.fit_transform(df_out[cols])
        logging.info("MICE imputation completed.")
        return df_out


# ---------------------------------------------------------------------------
# Strategy 3 — Simple Imputation
# ---------------------------------------------------------------------------

class SimpleImputationStrategy(MissingValueHandlingStrategy):
    """
    Statistical imputation using sklearn SimpleImputer.

    Parameters:
    strategy (str): 'mean', 'median', 'most_frequent', or 'constant'.
    fill_value: Value used when strategy='constant'.
    """

    def __init__(self, strategy: str = "mean", fill_value=None):
        self.imputer = SimpleImputer(strategy=strategy, fill_value=fill_value)

    def handle(
        self,
        df: pd.DataFrame,
        columns: Optional[List[str]] = None,
    ) -> pd.DataFrame:
        logging.info(f"Applying Simple imputation (strategy='{self.imputer.strategy}').")
        df_out = df.copy()
        cols = columns if columns is not None else df_out.columns.tolist()
        df_out[cols] = self.imputer.fit_transform(df_out[cols])
        logging.info("Simple imputation completed.")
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

    Parameters:
    n_estimators (int): Number of trees (default 100).
    random_state (int): Seed (default 42).
    max_iter (int): Passes over all missing columns (default 5).
    """

    def __init__(
        self,
        n_estimators: int = 100,
        random_state: int = 42,
        max_iter: int = 5,
    ):
        self.n_estimators = n_estimators
        self.random_state = random_state
        self.max_iter = max_iter

    def handle(
        self,
        df: pd.DataFrame,
        columns: Optional[List[str]] = None,
    ) -> pd.DataFrame:
        logging.info(
            f"Applying Random Forest imputation "
            f"(n_estimators={self.n_estimators}, max_iter={self.max_iter})."
        )
        df_out = df.copy()
        cols = columns if columns is not None else df_out.columns.tolist()
        missing_cols = [c for c in cols if df_out[c].isnull().any()]

        if not missing_cols:
            logging.info("No missing values found in selected columns. Skipping.")
            return df_out

        for iteration in range(self.max_iter):
            logging.info(f"  RF imputation pass {iteration + 1}/{self.max_iter}.")
            for col in missing_cols:
                missing_mask = df_out[col].isnull()
                if not missing_mask.any():
                    continue

                feature_cols = [c for c in cols if c != col]
                train_rows = df_out[~missing_mask]
                pred_rows  = df_out[missing_mask]

                # Only use feature columns that are complete in both train and predict sets
                usable = [
                    c for c in feature_cols
                    if train_rows[c].isnull().sum() == 0
                    and pred_rows[c].isnull().sum() == 0
                ]
                if not usable:
                    logging.warning(f"  No usable features for '{col}'. Skipping.")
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

        logging.info("Random Forest imputation completed.")
        return df_out


# ---------------------------------------------------------------------------
# Strategy 5 — Missing Indicator
# ---------------------------------------------------------------------------

class MissingIndicatorStrategy(MissingValueHandlingStrategy):
    """
    Adds binary (0/1) indicator columns for each column that has missing values,
    then drops the original columns with missingness.

    Useful to let a downstream model learn the missingness pattern itself.
    """

    def __init__(self) -> None:
        self.indicator = MissingIndicator(features="missing-only")

    def handle(
        self,
        df: pd.DataFrame,
        columns: Optional[List[str]] = None,
    ) -> pd.DataFrame:
        logging.info("Creating missing value indicator columns.")
        df_out = df.copy()

        indicator_array = self.indicator.fit_transform(df_out)
        missing_cols    = df_out.columns[self.indicator.features_]
        indicator_names = [f"{c}_missing" for c in missing_cols]

        indicator_df = pd.DataFrame(
            indicator_array.astype(int),
            columns=indicator_names,
            index=df_out.index,
        )
        df_out = pd.concat([df_out, indicator_df], axis=1)
        df_out.drop(columns=missing_cols, inplace=True)

        logging.info(
            f"Added indicator column(s): {indicator_names}. "
            f"Dropped originals: {list(missing_cols)}."
        )
        return df_out


# ---------------------------------------------------------------------------
# Strategy 6 — Delete by Missing Threshold
# ---------------------------------------------------------------------------

class DeleteMissingValuesStrategy(MissingValueHandlingStrategy):
    """
    Drops rows or columns whose non-missing fraction falls below `threshold`.

    Parameters:
    axis (int): 0 = drop rows, 1 = drop columns (default 0).
    threshold (float): Minimum fraction of NON-missing values required to keep
                       a row/column (default 0.5 → keep rows/cols ≥ 50% complete).
    """

    def __init__(self, axis: int = 0, threshold: float = 0.5):
        if axis not in (0, 1):
            raise ValueError(f"axis must be 0 or 1, got {axis}.")
        if not 0.0 < threshold <= 1.0:
            raise ValueError(f"threshold must be in (0, 1], got {threshold}.")
        self.axis = axis
        self.threshold = threshold

    def handle(
        self,
        df: pd.DataFrame,
        columns: Optional[List[str]] = None,
    ) -> pd.DataFrame:
        logging.info(
            f"Dropping {'rows' if self.axis == 0 else 'columns'} "
            f"with < {self.threshold * 100:.0f}% non-missing values."
        )
        df_out = df.copy()

        # thresh = minimum number of NON-NaN values required to keep
        # axis=0: each row needs thresh non-NaN values across its columns
        # axis=1: each col needs thresh non-NaN values across its rows
        if self.axis == 0:
            thresh = int(df_out.shape[1] * self.threshold)
        else:
            thresh = int(df_out.shape[0] * self.threshold)

        # Do NOT pass how= alongside thresh — they are mutually exclusive in pandas
        df_cleaned = df_out.dropna(axis=self.axis, thresh=thresh)

        rows_dropped = df_out.shape[0] - df_cleaned.shape[0]
        cols_dropped = df_out.shape[1] - df_cleaned.shape[1]
        logging.info(
            f"Deletion complete — rows dropped: {rows_dropped}, "
            f"cols dropped: {cols_dropped}, remaining shape: {df_cleaned.shape}."
        )
        return df_cleaned


# ---------------------------------------------------------------------------
# Context Class
# ---------------------------------------------------------------------------

class MissingValueHandler:
    """
    Context class that delegates handling to the active strategy.

    Usage:
        handler = MissingValueHandler(SimpleImputationStrategy(strategy='median'))
        df_clean = handler.handle_missing_values(df, columns=['age', 'salary'])
    """

    def __init__(self, strategy: MissingValueHandlingStrategy):
        self._strategy = strategy

    def set_strategy(self, strategy: MissingValueHandlingStrategy) -> None:
        logging.info(f"Switching strategy to {type(strategy).__name__}.")
        self._strategy = strategy

    def handle_missing_values(
        self,
        df: pd.DataFrame,
        columns: Optional[List[str]] = None,
    ) -> pd.DataFrame:
        """
        Handle missing values using the active strategy.

        Parameters:
        df (pd.DataFrame): Input DataFrame. Never mutated.
        columns (list | None): Columns to process. None = all columns.

        Returns:
        pd.DataFrame: New DataFrame with missing values handled.
        """
        logging.info(f"Executing strategy: {type(self._strategy).__name__}.")
        return self._strategy.handle(df, columns)


# ---------------------------------------------------------------------------
# Example usage
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    """
    import pandas as pd
    import numpy as np

    np.random.seed(42)
    df = pd.DataFrame({
        'A': [1.0, 2.0, None, 4.0, 5.0],
        'B': [None, 2.0, 3.0, 4.0, None],
        'C': [1.0, None, None, 4.0, 5.0],
        'D': ['cat', 'dog', None, 'cat', 'dog'],
    })

    handler = MissingValueHandler(SimpleImputationStrategy(strategy='mean'))
    print(handler.handle_missing_values(df, columns=['A', 'B']))

    handler.set_strategy(KNNImputationStrategy(n_neighbors=2))
    print(handler.handle_missing_values(df, columns=['A', 'B', 'C']))

    handler.set_strategy(MICEImputationStrategy())
    print(handler.handle_missing_values(df, columns=['A', 'B', 'C']))

    handler.set_strategy(RandomForestImputationStrategy(n_estimators=50, max_iter=3))
    print(handler.handle_missing_values(df, columns=['A', 'B', 'C']))

    handler.set_strategy(MissingIndicatorStrategy())
    print(handler.handle_missing_values(df))

    handler.set_strategy(DeleteMissingValuesStrategy(axis=0, threshold=0.5))
    print(handler.handle_missing_values(df))
    """
    pass
