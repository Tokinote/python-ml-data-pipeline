import logging
import pandas as pd
import numpy as np
from typing import List, Dict, Any

logger = logging.getLogger(__name__)

class FeatureEngineer:
    """Handles standard feature engineering tasks for the ML data pipeline."""

    def __init__(self, config: Dict[str, Any] = None):
        self.config = config or {}
        logger.info("Initialized FeatureEngineer")

    def create_interaction_terms(self, df: pd.DataFrame, col1: str, col2: str, operation: str = 'mul') -> pd.DataFrame:
        """Create interaction terms between two numerical columns."""
        logger.debug(f"Creating interaction term between {col1} and {col2} using {operation}")
        df_out = df.copy()
        new_col = f"{col1}_{operation}_{col2}"
        
        if operation == 'mul':
            df_out[new_col] = df_out[col1] * df_out[col2]
        elif operation == 'add':
            df_out[new_col] = df_out[col1] + df_out[col2]
        elif operation == 'div':
            df_out[new_col] = df_out[col1] / df_out[col2].replace(0, np.nan)
        elif operation == 'sub':
            df_out[new_col] = df_out[col1] - df_out[col2]
        else:
            logger.error(f"Unsupported operation: {operation}")
            raise ValueError(f"Unsupported operation: {operation}")
            
        return df_out

    def encode_categorical(self, df: pd.DataFrame, columns: List[str]) -> pd.DataFrame:
        """One-hot encode categorical features."""
        logger.debug(f"Encoding categorical columns: {columns}")
        return pd.get_dummies(df, columns=columns, drop_first=True)

    def extract_datetime_features(self, df: pd.DataFrame, date_column: str) -> pd.DataFrame:
        """Extract year, month, day, hour, and dayofweek from a datetime column."""
        logger.debug(f"Extracting datetime features from {date_column}")
        df_out = df.copy()
        
        if not pd.api.types.is_datetime64_any_dtype(df_out[date_column]):
            df_out[date_column] = pd.to_datetime(df_out[date_column])
            
        df_out[f"{date_column}_year"] = df_out[date_column].dt.year
        df_out[f"{date_column}_month"] = df_out[date_column].dt.month
        df_out[f"{date_column}_day"] = df_out[date_column].dt.day
        df_out[f"{date_column}_hour"] = df_out[date_column].dt.hour
        df_out[f"{date_column}_dayofweek"] = df_out[date_column].dt.dayofweek
        
        return df_out
