import pandas as pd
from typing import Dict, Any
from ..utils.logger import get_logger
from .imputation import DataImputer
from .encoding import CategoricalEncoder
from .scaling import FeatureScaler

logger = get_logger(__name__)

class FeatureEngineer:
    """
    Coordinates the feature engineering pipeline.
    Refactored to delegate to specific feature transformation modules (imputation, encoding, scaling).
    """
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self._imputer = DataImputer(config.get("imputation", {}))
        self._encoder = CategoricalEncoder(config.get("encoding", {}))
        self._scaler = FeatureScaler(config.get("scaling", {}))
        
    def fit_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Fits the transformers on the data and returns the transformed dataframe.
        Should be used on training data.
        """
        logger.info("Starting feature engineering fit_transform pipeline")
        df_processed = df.copy()
        
        # 1. Imputation
        df_processed = self._imputer.fit_transform(df_processed)
        
        # 2. Encoding
        df_processed = self._encoder.fit_transform(df_processed)
        
        # 3. Scaling
        df_processed = self._scaler.fit_transform(df_processed)
        
        logger.info(f"Feature engineering complete. Output shape: {df_processed.shape}")
        return df_processed

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Transforms the data using already fitted transformers.
        Should be used on validation/test/inference data.
        """
        logger.info("Starting feature engineering transform pipeline")
        df_processed = df.copy()
        
        df_processed = self._imputer.transform(df_processed)
        df_processed = self._encoder.transform(df_processed)
        df_processed = self._scaler.transform(df_processed)
        
        logger.info(f"Feature engineering transform complete. Output shape: {df_processed.shape}")
        return df_processed
