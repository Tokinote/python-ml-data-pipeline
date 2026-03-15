import logging
import pandas as pd
from typing import Optional, Dict, Any

from src.pipeline.features.scaling import FeatureScaler
from src.pipeline.features.encoding import CategoricalEncoder
from src.pipeline.features.imputation import DataImputer
from src.pipeline.features.selection import FeatureSelector

logger = logging.getLogger(__name__)


class FeatureEngineeringPipeline:
    """
    Orchestrates the feature engineering process.
    Refactored to cleanly encapsulate the sequential application of:
    - Imputation
    - Encoding
    - Scaling
    - Feature Selection
    """
    
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.imputer = DataImputer(config.get("imputation", {}))
        self.encoder = CategoricalEncoder(config.get("encoding", {}))
        self.scaler = FeatureScaler(config.get("scaling", {}))
        self.selector = FeatureSelector(config.get("selection", {}))
        self._is_fitted = False

    def fit(self, df: pd.DataFrame, target_col: Optional[str] = None) -> 'FeatureEngineeringPipeline':
        logger.info("Fitting feature engineering pipeline...")
        
        y = df[target_col] if target_col and target_col in df.columns else None
        X = df.drop(columns=[target_col]) if target_col and target_col in df.columns else df.copy()

        X = self.imputer.fit_transform(X)
        X = self.encoder.fit_transform(X)
        X = self.scaler.fit_transform(X)
        
        if y is not None:
            self.selector.fit(X, y)
        else:
            self.selector.fit(X)
            
        self._is_fitted = True
        logger.info("Feature engineering pipeline fitted successfully.")
        return self

    def transform(self, df: pd.DataFrame, target_col: Optional[str] = None) -> pd.DataFrame:
        if not self._is_fitted:
            raise RuntimeError("Pipeline must be fitted before calling transform.")
            
        logger.info("Transforming data through feature engineering pipeline...")
        y = df[target_col] if target_col and target_col in df.columns else None
        X = df.drop(columns=[target_col]) if target_col and target_col in df.columns else df.copy()

        X = self.imputer.transform(X)
        X = self.encoder.transform(X)
        X = self.scaler.transform(X)
        X = self.selector.transform(X)
        
        if y is not None:
            X[target_col] = y.values
            
        return X

    def fit_transform(self, df: pd.DataFrame, target_col: Optional[str] = None) -> pd.DataFrame:
        return self.fit(df, target_col).transform(df, target_col)
