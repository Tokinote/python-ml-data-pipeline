import pandas as pd
from typing import List, Dict

class FeatureScaler:
    """
    Scales and normalizes numerical features in the dataset.
    """
    def __init__(self, method: str = 'standard'):
        """
        Initialize the FeatureScaler.
        
        Args:
            method: 'standard' for z-score scaling, 'minmax' for min-max scaling.
        """
        if method not in ['standard', 'minmax']:
            raise ValueError(f"Unsupported scaling method: {method}")
        self.method = method
        self.params: Dict[str, Dict[str, float]] = {}
        
    def fit(self, df: pd.DataFrame, columns: List[str]) -> 'FeatureScaler':
        """
        Compute scaling parameters for the specified columns.
        """
        for col in columns:
            if col not in df.columns:
                raise KeyError(f"Column '{col}' not found in dataframe")
                
            if self.method == 'standard':
                self.params[col] = {
                    'mean': float(df[col].mean()),
                    'std': float(df[col].std())
                }
            elif self.method == 'minmax':
                self.params[col] = {
                    'min': float(df[col].min()),
                    'max': float(df[col].max())
                }
        return self
        
    def transform(self, df: pd.DataFrame, columns: List[str]) -> pd.DataFrame:
        """
        Apply scaling to the specified columns.
        """
        df_scaled = df.copy()
        for col in columns:
            if col not in self.params:
                raise ValueError(f"Scaler has not been fitted for column '{col}'")
                
            if self.method == 'standard':
                mean = self.params[col]['mean']
                std = self.params[col]['std']
                if std > 0:
                    df_scaled[col] = (df_scaled[col] - mean) / std
                else:
                    df_scaled[col] = 0.0
            elif self.method == 'minmax':
                c_min = self.params[col]['min']
                c_max = self.params[col]['max']
                if c_max > c_min:
                    df_scaled[col] = (df_scaled[col] - c_min) / (c_max - c_min)
                else:
                    df_scaled[col] = 0.0
                    
        return df_scaled

    def fit_transform(self, df: pd.DataFrame, columns: List[str]) -> pd.DataFrame:
        """
        Fit the scaler and then transform the columns.
        """
        return self.fit(df, columns).transform(df, columns)
