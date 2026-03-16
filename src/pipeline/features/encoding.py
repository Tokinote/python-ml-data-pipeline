"""
Categorical feature encoding module.

Provides utilities for encoding categorical variables
into numerical formats suitable for machine learning models.
"""

from typing import List, Optional, Dict, Any
import pandas as pd
from sklearn.preprocessing import OneHotEncoder, LabelEncoder


class CategoricalEncoder:
    """
    Handles encoding of categorical features into numerical formats.
    """

    def __init__(self, method: str = "onehot", columns: Optional[List[str]] = None, **kwargs: Any):
        """
        Initialize the CategoricalEncoder.

        Args:
            method: The encoding method ('onehot' or 'label').
            columns: Optional list of columns to encode. If None, encodes all categorical columns.
            **kwargs: Additional keyword arguments to pass to the underlying sklearn encoder.
        """
        self.method = method.lower()
        self.columns = columns
        self.kwargs = kwargs
        self.encoders: Dict[str, Any] = {}
        self.encoder: Optional[Any] = None
        
        if self.method not in ["onehot", "label"]:
            raise ValueError(f"Unsupported encoding method: {method}")

    def fit(self, df: pd.DataFrame) -> 'CategoricalEncoder':
        """
        Fit encoders to the categorical columns.

        Args:
            df: The input pandas DataFrame.

        Returns:
            Self, for method chaining.
        """
        cols = self.columns if self.columns is not None else df.select_dtypes(include=['object', 'category']).columns
        self.columns = list(cols)

        if self.method == "onehot":
            # Using sparse_output=False for scikit-learn >= 1.2 compatibility
            self.encoder = OneHotEncoder(sparse_output=False, **self.kwargs)
            if len(self.columns) > 0:
                self.encoder.fit(df[self.columns])
        elif self.method == "label":
            for col in self.columns:
                le = LabelEncoder(**self.kwargs)
                le.fit(df[col])
                self.encoders[col] = le
                
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Transform the dataframe using the fitted encoders.

        Args:
            df: The input pandas DataFrame.

        Returns:
            A new DataFrame with encoded categorical columns.
        """
        if not self.columns:
            return df
            
        df_out = df.copy()
        
        if self.method == "onehot" and self.encoder is not None:
            encoded = self.encoder.transform(df_out[self.columns])
            encoded_df = pd.DataFrame(
                encoded, 
                columns=self.encoder.get_feature_names_out(self.columns),
                index=df_out.index
            )
            df_out = pd.concat([df_out.drop(columns=self.columns), encoded_df], axis=1)
        elif self.method == "label":
            for col in self.columns:
                if col in self.encoders:
                    df_out[col] = self.encoders[col].transform(df_out[col])
                
        return df_out

    def fit_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Fit and transform in a single step.

        Args:
            df: The input pandas DataFrame.

        Returns:
            A new DataFrame with encoded categorical columns.
        """
        return self.fit(df).transform(df)
