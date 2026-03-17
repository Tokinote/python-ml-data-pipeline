import pandas as pd
import numpy as np
from typing import List, Optional, Union, Dict
from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler
import logging

logger = logging.getLogger(__name__)

class FeatureScaler:
    """Scales numerical features using various scikit-learn scalers."""
    
    def __init__(self, method: str = 'standard'):
        """
        Initialize the scaler.
        
        Args:
            method: 'standard', 'minmax', or 'robust'
        """
        self.method = method
        self.scalers: Dict[str, object] = {}
        self._is_fitted = False
        
        if self.method == 'standard':
            self._scaler_class = StandardScaler
        elif self.method == 'minmax':
            self._scaler_class = MinMaxScaler
        elif self.method == 'robust':
            self._scaler_class = RobustScaler
        else:
            raise ValueError(f"Unknown scaling method: {self.method}")

    def fit(self, df: pd.DataFrame, columns: List[str]) -> 'FeatureScaler':
        """
        Fit the scalers to the specified columns.
        """
        missing_cols = [c for c in columns if c not in df.columns]
        if missing_cols:
            raise ValueError(f"Columns not found in DataFrame: {missing_cols}")
            
        for col in columns:
            scaler = self._scaler_class()
            # Array reshape required by sklearn for single column fitting
            scaler.fit(df[col].values.reshape(-1, 1))
            self.scalers[col] = scaler
            
        self._is_fitted = True
        logger.info(f"Fitted {self.method} scaler for {len(columns)} columns.")
        return self

    def transform(self, df: pd.DataFrame, columns: List[str]) -> pd.DataFrame:
        """
        Transform the specified columns using fitted scalers.
        """
        if not self._is_fitted:
            raise RuntimeError("Scaler must be fitted before calling transform.")
            
        df_scaled = df.copy()
        for col in columns:
            if col not in self.scalers:
                raise ValueError(f"Scaler not fitted for column: {col}")
            if col not in df_scaled.columns:
                raise ValueError(f"Column {col} not found in DataFrame during transform.")
                
            # Array reshape required by sklearn for single column transform
            df_scaled[col] = self.scalers[col].transform(df_scaled[col].values.reshape(-1, 1)).flatten()
            
        return df_scaled
        
    def fit_transform(self, df: pd.DataFrame, columns: List[str]) -> pd.DataFrame:
        """Fit to data, then transform it."""
        return self.fit(df, columns).transform(df, columns)
