import pandas as pd
import numpy as np
import logging

logger = logging.getLogger(__name__)

class DataScaler:
    """Scales numerical features using standardization or min-max normalization."""
    
    def __init__(self, method: str = 'standard'):
        self.method = method
        self.params_ = {}
        self.epsilon = 1e-8  # Prevents division by zero

    def fit(self, X):
        if not isinstance(X, pd.DataFrame):
            X = pd.DataFrame(X)

        for col in X.columns:
            if self.method == 'standard':
                mean = X[col].mean()
                std = X[col].std()
                
                if pd.isna(std) or std == 0:
                    logger.warning(f"Column '{col}' has zero variance. Setting scaling std to 1.0")
                    std = 1.0
                    
                self.params_[col] = {'mean': mean, 'std': std}
                
            elif self.method == 'minmax':
                col_min = X[col].min()
                col_max = X[col].max()
                self.params_[col] = {'min': col_min, 'max': col_max}
            else:
                raise ValueError(f"Unknown scaling method: {self.method}")
        return self

    def transform(self, X):
        is_df = isinstance(X, pd.DataFrame)
        df = X.copy() if is_df else pd.DataFrame(X)

        for col in df.columns:
            if col not in self.params_:
                continue

            if self.method == 'standard':
                mean = self.params_[col]['mean']
                std = self.params_[col]['std']
                df[col] = (df[col] - mean) / (std + self.epsilon)
                
            elif self.method == 'minmax':
                col_min = self.params_[col]['min']
                col_max = self.params_[col]['max']
                scale = (col_max - col_min)
                
                if scale == 0:
                    scale = 1.0  # Prevent division by zero when min == max
                    
                df[col] = (df[col] - col_min) / (scale + self.epsilon)

        return df if is_df else df.values

    def fit_transform(self, X):
        return self.fit(X).transform(X)
