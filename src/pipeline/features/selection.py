"""
Feature Selection Module.

This module implements various feature selection techniques to reduce
dimensionality, improve model performance, and prevent overfitting.
Methods include correlation-based filtering, variance thresholding,
and model-based selection.
"""
import pandas as pd
import numpy as np
from typing import List

class FeatureSelector:
    """
    Class to perform feature selection on datasets.

    Provides methods to drop low variance features, highly correlated features,
    and features with a high percentage of missing values.
    """

    def __init__(self, variance_threshold: float = 0.01, correlation_threshold: float = 0.9):
        """
        Initialize the FeatureSelector with specified thresholds.

        Args:
            variance_threshold (float): Minimum variance required to keep a feature.
            correlation_threshold (float): Maximum allowed correlation between two features.
        """
        self.variance_threshold = variance_threshold
        self.correlation_threshold = correlation_threshold
        self.dropped_features_: List[str] = []

    def remove_low_variance(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Remove features with variance below the configured threshold.

        Args:
            df (pd.DataFrame): The input dataframe.

        Returns:
            pd.DataFrame: Dataframe with low variance features removed.
        """
        numeric_df = df.select_dtypes(include=[np.number])
        variances = numeric_df.var()
        low_var_cols = variances[variances < self.variance_threshold].index.tolist()

        self.dropped_features_.extend(low_var_cols)
        return df.drop(columns=low_var_cols, errors='ignore')

    def remove_highly_correlated(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Remove features that are highly correlated with each other.

        Keeps the first feature and drops subsequent highly correlated features.

        Args:
            df (pd.DataFrame): The input dataframe.

        Returns:
            pd.DataFrame: Dataframe with highly correlated features removed.
        """
        numeric_df = df.select_dtypes(include=[np.number])
        corr_matrix = numeric_df.corr().abs()

        # Select upper triangle of correlation matrix
        upper = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))

        # Find features with correlation greater than threshold
        to_drop = [column for column in upper.columns if any(upper[column] > self.correlation_threshold)]

        self.dropped_features_.extend(to_drop)
        return df.drop(columns=to_drop, errors='ignore')
