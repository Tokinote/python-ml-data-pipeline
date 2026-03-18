import pandas as pd
from typing import List, Optional
from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler
from pipeline.utils.logger import get_logger
from pipeline.exceptions import PipelineError

logger = get_logger(__name__)

class FeatureScaler:
    """
    Stateful feature scaler to ensure consistent transformations
    between training and inference datasets without data leakage.
    """
    def __init__(self, method: str = 'standard', columns: Optional[List[str]] = None):
        self.method = method.lower()
        self.columns = columns
        self.scaler = self._get_scaler()
        self._is_fitted = False

    def _get_scaler(self):
        scalers = {
            'standard': StandardScaler(),
            'minmax': MinMaxScaler(),
            'robust': RobustScaler()
        }
        if self.method not in scalers:
            raise PipelineError(f"Unknown scaling method: {self.method}. Available methods: {list(scalers.keys())}")
        return scalers[self.method]

    def fit(self, df: pd.DataFrame) -> 'FeatureScaler':
        """Fits the scaler to the specified columns."""
        self.columns = self.columns if self.columns else df.select_dtypes(include=['number']).columns.tolist()
        
        if not self.columns:
            logger.warning("No numeric columns found to scale.")
            return self
            
        self.scaler.fit(df[self.columns])
        self._is_fitted = True
        logger.info(f"Fitted {self.method} scaler on {len(self.columns)} columns.")
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Transforms the data using the fitted scaler."""
        if not self._is_fitted:
            raise PipelineError("Scaler must be fitted before calling transform.")
            
        if not self.columns:
            return df.copy()
            
        df_scaled = df.copy()
        df_scaled[self.columns] = self.scaler.transform(df[self.columns])
        logger.debug(f"Successfully transformed {len(self.columns)} columns.")
        return df_scaled

    def fit_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Convenience method to fit and transform in one step."""
        return self.fit(df).transform(df)
