import pandas as pd
import numpy as np
from typing import List, Optional
from sklearn.feature_selection import VarianceThreshold
from src.pipeline.utils.logger import get_logger

logger = get_logger(__name__)

class FeatureSelector:
    """
    Handles feature selection operations for the machine learning pipeline.
    """
    
    def __init__(self, variance_threshold: float = 0.0, correlation_threshold: float = 0.95):
        self.variance_threshold = variance_threshold
        self.correlation_threshold = correlation_threshold
        self.var_selector = VarianceThreshold(threshold=variance_threshold)
        self.drop_cols: List[str] = []
        logger.info(f"Initialized FeatureSelector with var_thresh={variance_threshold}, corr_thresh={correlation_threshold}")

    def fit(self, df: pd.DataFrame) -> 'FeatureSelector':
        """
        Fit the feature selector to identify columns to drop based on variance and correlation.
        """
        logger.info("Fitting FeatureSelector")
        numeric_df = df.select_dtypes(include=[np.number])
        
        if numeric_df.empty:
            logger.warning("No numeric columns found for feature selection.")
            return self

        # 1. Variance Threshold
        try:
            self.var_selector.fit(numeric_df)
            var_drop = [
                col for col in numeric_df.columns 
                if col not in numeric_df.columns[self.var_selector.get_support()]
            ]
            logger.info(f"Found {len(var_drop)} low variance features to drop.")
        except ValueError as e:
            logger.warning(f"VarianceThreshold fitting failed: {e}")
            var_drop = []

        # 2. Correlation
        corr_matrix = numeric_df.corr().abs()
        upper = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))
        corr_drop = [column for column in upper.columns if any(upper[column] > self.correlation_threshold)]
        logger.info(f"Found {len(corr_drop)} highly correlated features to drop.")

        self.drop_cols = list(set(var_drop + corr_drop))
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Drop the identified features.
        """
        logger.info(f"Transforming dataset, dropping {len(self.drop_cols)} features.")
        cols_to_drop = [col for col in self.drop_cols if col in df.columns]
        return df.drop(columns=cols_to_drop)

    def fit_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Fit and transform in one step.
        """
        return self.fit(df).transform(df)
