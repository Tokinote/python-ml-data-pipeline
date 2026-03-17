import pandas as pd
import numpy as np
from typing import Union, List, Optional
from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler

class FeatureScaler:
    """Scales numerical features using various scikit-learn scalers."""
    
    def __init__(self, method: str = 'standard'):
        self.method = method
        self.scaler = self._get_scaler()
        self.feature_names_in_ = None

    def _get_scaler(self):
        if self.method == 'standard':
            return StandardScaler()
        elif self.method == 'minmax':
            return MinMaxScaler()
        elif self.method == 'robust':
            return RobustScaler()
        else:
            raise ValueError(f"Unknown scaling method: {self.method}")

    def fit(self, X: Union[pd.DataFrame, np.ndarray], y=None):
        if isinstance(X, pd.DataFrame):
            self.feature_names_in_ = X.columns.tolist()
        self.scaler.fit(X)
        return self

    def transform(self, X: Union[pd.DataFrame, np.ndarray]) -> Union[pd.DataFrame, np.ndarray]:
        if isinstance(X, pd.DataFrame) and self.feature_names_in_ is not None:
            missing_cols = set(self.feature_names_in_) - set(X.columns)
            if missing_cols:
                raise ValueError(f"Missing columns in transform: {missing_cols}")
            # Reorder columns to match fit
            X = X[self.feature_names_in_]
            
        scaled_data = self.scaler.transform(X)
        
        if isinstance(X, pd.DataFrame):
            return pd.DataFrame(scaled_data, columns=X.columns, index=X.index)
        return scaled_data

    def fit_transform(self, X: Union[pd.DataFrame, np.ndarray], y=None) -> Union[pd.DataFrame, np.ndarray]:
        return self.fit(X, y).transform(X)
