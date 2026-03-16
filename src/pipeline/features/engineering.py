"""
Feature Engineering Module.

This module provides classes and functions for creating new features
from existing data in the ML pipeline. It includes utilities for
datetime extraction, polynomial feature generation, and custom
mathematical transformations.
"""
import pandas as pd
import numpy as np
from typing import List, Optional

class FeatureEngineer:
    """
    Main class for orchestrating feature engineering steps.

    Attributes:
        target_col (Optional[str]): The name of the target column, if any.
        features_created (List[str]): A track record of newly created features.
    """

    def __init__(self, target_col: Optional[str] = None):
        """
        Initialize the FeatureEngineer.

        Args:
            target_col (Optional[str]): The target column to exclude from transformations.
        """
        self.target_col = target_col
        self.features_created: List[str] = []

    def extract_datetime_features(self, df: pd.DataFrame, column: str) -> pd.DataFrame:
        """
        Extract datetime components (year, month, day, dayofweek) from a date column.

        Args:
            df (pd.DataFrame): The input dataframe.
            column (str): The name of the datetime column.

        Returns:
            pd.DataFrame: A new dataframe with the extracted datetime features added.

        Raises:
            ValueError: If the specified column is not in the dataframe.
        """
        if column not in df.columns:
            raise ValueError(f"Column {column} not found in dataframe.")

        df = df.copy()
        df[column] = pd.to_datetime(df[column])
        df[f"{column}_year"] = df[column].dt.year
        df[f"{column}_month"] = df[column].dt.month
        df[f"{column}_day"] = df[column].dt.day
        df[f"{column}_dayofweek"] = df[column].dt.dayofweek

        new_features = [f"{column}_year", f"{column}_month", f"{column}_day", f"{column}_dayofweek"]
        self.features_created.extend(new_features)

        return df

    def create_polynomial_features(self, df: pd.DataFrame, columns: List[str], degree: int = 2) -> pd.DataFrame:
        """
        Generate polynomial and interaction features.

        Args:
            df (pd.DataFrame): The input dataframe.
            columns (List[str]): Columns to generate polynomial features for.
            degree (int, optional): The maximum degree of polynomial features. Defaults to 2.

        Returns:
            pd.DataFrame: The dataframe with added polynomial features.
        """
        df = df.copy()
        for col in columns:
            if col in df.columns:
                for d in range(2, degree + 1):
                    new_col = f"{col}_poly_{d}"
                    df[new_col] = df[col] ** d
                    self.features_created.append(new_col)
        return df
