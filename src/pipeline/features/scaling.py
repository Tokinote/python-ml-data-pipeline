"""
Feature scaling module.

Provides classes and functions for scaling numerical features
using various strategies such as standardization and normalization.
"""

from typing import List, Optional
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler


class FeatureScaler:
    """
    Applies scaling to numerical features to ensure they are on a similar scale,
    which is important for many machine learning algorithms.
    """

    def __init__(self, method: str = "standard", columns: Optional[List[str]] = None):
        """
        Initialize the FeatureScaler.

        Args:
            method: The scaling method ('standard', 'minmax', or 'robust').
            columns: Optional list of columns to scale. If None, scales all numeric columns.
        """
        self.method = method.lower()
        self.columns = columns
        
        if self.method == "standard":
            self.scaler = StandardScaler()
        elif self.method == "minmax":
            self.scaler = MinMaxScaler()
        elif self.method == "robust":
            self.scaler = RobustScaler()
        else:
            raise ValueError(f"Unknown scaling method: {method}")

    def fit(self, df: pd.DataFrame) -> 'FeatureScaler':
        """
        Fit the scaler to the dataframe.

        Args:
            df: The input pandas DataFrame.

        Returns:
            Self, for method chaining.
        """
        cols = self.columns if self.columns else df.select_dtypes(include=[np.number]).columns
        if not len(cols):
            return self
            
        self.scaler.fit(df[cols])
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Transform the dataframe using the fitted scaler.

        Args:
            df: The input pandas DataFrame.

        Returns:
            A new DataFrame with scaled numeric columns.
        """
        cols = self.columns if self.columns else df.select_dtypes(include=[np.number]).columns
        if not len(cols):
            return df

        df_out = df.copy()
        df_out[cols] = self.scaler.transform(df[cols])
        return df_out
        
    def fit_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Fit and transform the dataframe in a single operation.

        Args:
            df: The input pandas DataFrame.

        Returns:
            A new DataFrame with scaled numeric columns.
        """
        return self.fit(df).transform(df)
