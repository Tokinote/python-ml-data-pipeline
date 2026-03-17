import pandas as pd
import numpy as np
from typing import List, Dict, Union, Optional
from pipeline.utils.logger import get_logger

logger = get_logger(__name__)

class Imputer:
    """
    Handles missing value imputation for both numerical and categorical features.
    """
    
    def __init__(self, numeric_strategy: str = "mean", categorical_strategy: str = "mode", fill_value: any = None):
        self.numeric_strategy = numeric_strategy
        self.categorical_strategy = categorical_strategy
        self.fill_value = fill_value
        self._statistics = {}
        
    def fit(self, df: pd.DataFrame, columns: Optional[List[str]] = None) -> 'Imputer':
        """
        Calculates the statistics for imputation.
        """
        cols_to_fit = columns if columns else df.columns
        
        for col in cols_to_fit:
            if pd.api.types.is_numeric_dtype(df[col]):
                if self.numeric_strategy == "mean":
                    self._statistics[col] = df[col].mean()
                elif self.numeric_strategy == "median":
                    self._statistics[col] = df[col].median()
                elif self.numeric_strategy == "constant":
                    self._statistics[col] = self.fill_value
            else:
                if self.categorical_strategy == "mode":
                    modes = df[col].mode()
                    # Safely handle multiple modes or empty modes
                    self._statistics[col] = modes.iloc[0] if not modes.empty else "Unknown"
                elif self.categorical_strategy == "constant":
                    self._statistics[col] = self.fill_value
                    
        logger.info(f"Fitted imputer for {len(self._statistics)} columns")
        return self
        
    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Applies the imputed values to the dataframe.
        """
        if not self._statistics:
            logger.warning("Imputer has not been fitted. Returning original dataframe.")
            return df
            
        result = df.copy()
        for col, value in self._statistics.items():
            if col in result.columns:
                # Avoid deprecated fillna behavior on series with categorical type
                if result[col].dtype.name == "category" and value not in result[col].cat.categories:
                    result[col] = result[col].cat.add_categories([value])
                result[col] = result[col].fillna(value)
                
        logger.info("Transformation complete")
        return result
        
    def fit_transform(self, df: pd.DataFrame, columns: Optional[List[str]] = None) -> pd.DataFrame:
        return self.fit(df, columns).transform(df)
