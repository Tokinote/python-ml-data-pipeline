import pandas as pd
import numpy as np
from typing import List, Optional
from pipeline.utils.logger import get_logger

logger = get_logger(__name__)

class Scaler:
    """
    Scales numerical features.
    """
    
    def __init__(self, method: str = "standard"):
        if method not in ["standard", "minmax"]:
            raise ValueError(f"Unsupported scaling method: {method}")
        self.method = method
        self._params = {}
        
    def fit(self, df: pd.DataFrame, columns: List[str]) -> 'Scaler':
        for col in columns:
            if not pd.api.types.is_numeric_dtype(df[col]):
                logger.warning(f"Column {col} is not numeric. Skipping.")
                continue
                
            if self.method == "standard":
                mean = df[col].mean()
                std = df[col].std()
                if std == 0 or pd.isna(std):
                    logger.warning(f"Column {col} has zero or NaN variance. Setting scale to 1.0 to avoid division by zero.")
                    std = 1.0
                self._params[col] = {"mean": mean, "std": std}
            elif self.method == "minmax":
                min_val = df[col].min()
                max_val = df[col].max()
                if min_val == max_val or pd.isna(min_val):
                    logger.warning(f"Column {col} has zero range. Setting scale range to 1.0 to avoid division by zero.")
                    max_val = min_val + 1.0
                self._params[col] = {"min": min_val, "max": max_val}
                
        logger.info(f"Fitted scaler using {self.method} method for {len(self._params)} columns")
        return self
        
    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        result = df.copy()
        for col, params in self._params.items():
            if col in result.columns:
                if self.method == "standard":
                    result[col] = (result[col] - params["mean"]) / params["std"]
                elif self.method == "minmax":
                    result[col] = (result[col] - params["min"]) / (params["max"] - params["min"])
        return result
        
    def fit_transform(self, df: pd.DataFrame, columns: List[str]) -> pd.DataFrame:
        return self.fit(df, columns).transform(df)
