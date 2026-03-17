import pandas as pd
from typing import List, Dict, Union, Optional
from sklearn.impute import SimpleImputer
import logging

logger = logging.getLogger(__name__)

class MissingValueImputer:
    """Imputes missing values in dataframes."""
    
    def __init__(self, strategy: str = 'mean', fill_value: Optional[Union[int, float, str]] = None):
        """
        Args:
            strategy: 'mean', 'median', 'most_frequent', or 'constant'
            fill_value: Value to use when strategy is 'constant'
        """
        self.strategy = strategy
        self.fill_value = fill_value
        self.imputers: Dict[str, SimpleImputer] = {}
        self._is_fitted = False
        
    def fit(self, df: pd.DataFrame, columns: List[str]) -> 'MissingValueImputer':
        """Fit imputers to the specified columns."""
        for col in columns:
            if col not in df.columns:
                logger.warning(f"Column {col} not found in dataframe during fit.")
                continue
                
            imputer = SimpleImputer(strategy=self.strategy, fill_value=self.fill_value)
            
            # Skip fitting if column is entirely NaN and strategy isn't constant
            if df[col].isna().all() and self.strategy != 'constant':
                logger.warning(f"Column {col} is entirely NaN. Cannot fit with strategy {self.strategy}.")
                continue
                
            imputer.fit(df[[col]])
            self.imputers[col] = imputer
            
        self._is_fitted = True
        return self

    def transform(self, df: pd.DataFrame, columns: List[str]) -> pd.DataFrame:
        """Impute missing values in the specified columns."""
        if not self._is_fitted:
            raise RuntimeError("Imputer must be fitted before transform.")
            
        df_imputed = df.copy()
        for col in columns:
            if col in self.imputers and col in df_imputed.columns:
                # Use df[[col]] to maintain 2D array structure expected by sklearn
                df_imputed[col] = self.imputers[col].transform(df_imputed[[col]])
            elif col not in self.imputers:
                logger.debug(f"No fitted imputer for column: {col}")
                
        return df_imputed

    def fit_transform(self, df: pd.DataFrame, columns: List[str]) -> pd.DataFrame:
        """Fit and transform."""
        return self.fit(df, columns).transform(df, columns)
