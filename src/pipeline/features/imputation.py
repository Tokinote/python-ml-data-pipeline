import pandas as pd
import numpy as np
import logging

logger = logging.getLogger(__name__)

class DataImputer:
    """Handles missing value imputation with support for multiple strategies."""
    
    def __init__(self, strategy: str = 'mean', fill_value=None):
        self.strategy = strategy
        self.fill_value = fill_value
        self.statistics_ = {}

    def fit(self, X):
        if not isinstance(X, pd.DataFrame):
            X = pd.DataFrame(X)

        for col in X.columns:
            if self.strategy == 'mean':
                val = X[col].mean()
            elif self.strategy == 'median':
                val = X[col].median()
            elif self.strategy == 'most_frequent':
                mode_vals = X[col].mode()
                val = mode_vals.iloc[0] if not mode_vals.empty else np.nan
            elif self.strategy == 'constant':
                val = self.fill_value
            else:
                raise ValueError(f"Unknown strategy: {self.strategy}")

            # Fallback for completely empty or NaN columns to prevent downstream failures
            if pd.isna(val) and self.strategy != 'constant':
                logger.warning(f"Column '{col}' resulted in NaN statistic during fit. Defaulting to 0.")
                val = 0.0

            self.statistics_[col] = val
        return self

    def transform(self, X):
        if not isinstance(X, pd.DataFrame):
            is_df = False
            df = pd.DataFrame(X)
        else:
            is_df = True
            df = X.copy()

        for col in df.columns:
            if col in self.statistics_:
                fill_val = self.statistics_[col]
                df[col] = df[col].fillna(fill_val)

        return df if is_df else df.values

    def fit_transform(self, X):
        return self.fit(X).transform(X)
