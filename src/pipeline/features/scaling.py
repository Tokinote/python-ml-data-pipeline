import logging
from typing import Dict, List, Union

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler, RobustScaler, StandardScaler

logger = logging.getLogger(__name__)


class FeatureScaler:
    """
    Refactored FeatureScaler to support multiple scaling strategies and maintain state 
    for transforming validation/test sets consistently.
    """
    
    def __init__(self, strategy: str = 'standard'):
        self.strategy = strategy.lower()
        self.scalers: Dict[str, Union[StandardScaler, MinMaxScaler, RobustScaler]] = {}
        
    def _get_scaler(self):
        if self.strategy == 'standard':
            return StandardScaler()
        elif self.strategy == 'minmax':
            return MinMaxScaler()
        elif self.strategy == 'robust':
            return RobustScaler()
        else:
            raise ValueError(f"Unknown scaling strategy: {self.strategy}")

    def fit_transform(self, df: pd.DataFrame, columns: List[str]) -> pd.DataFrame:
        """
        Fit scalers to the specified columns and return the transformed dataframe.
        """
        logger.info(f"Fitting and transforming {len(columns)} columns using {self.strategy} scaling.")
        result = df.copy()
        
        for col in columns:
            if col not in result.columns:
                logger.warning(f"Column '{col}' not found in DataFrame. Skipping.")
                continue
                
            scaler = self._get_scaler()
            col_data = result[[col]].values
            result[col] = scaler.fit_transform(col_data)
            self.scalers[col] = scaler
            
        return result

    def transform(self, df: pd.DataFrame, columns: List[str]) -> pd.DataFrame:
        """
        Transform the specified columns using previously fitted scalers.
        """
        logger.info(f"Transforming {len(columns)} columns using fitted scalers.")
        result = df.copy()
        
        for col in columns:
            if col not in self.scalers:
                logger.warning(f"No fitted scaler found for column '{col}'. Skipping.")
                continue
            if col not in result.columns:
                logger.warning(f"Column '{col}' not found in DataFrame. Skipping.")
                continue
                
            scaler = self.scalers[col]
            result[col] = scaler.transform(result[[col]].values)
            
        return result
