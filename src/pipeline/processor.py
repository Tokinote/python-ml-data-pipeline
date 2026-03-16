import pandas as pd
from typing import Dict, Any
from .utils.logger import get_logger
from .validation.validator import DataValidator
from .features.engineering import FeatureEngineer
from .monitoring.metrics import MetricsTracker
from .exceptions import ProcessingError

logger = get_logger(__name__)

class DataProcessor:
    """
    Main data processor that orchestrates validation and feature engineering.
    Refactored to cleanly separate train and inference logic and delegate feature generation.
    """
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.validator = DataValidator(config.get('validation', {}))
        self.feature_engineer = FeatureEngineer(config.get('features', {}))
        self.metrics = MetricsTracker()

    def process_train(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Processes training data (fits feature transformers).
        """
        logger.info(f"Starting training data processing. Initial shape: {df.shape}")
        try:
            # Validate raw data
            self.validator.validate(df)
            
            # Feature Engineering (fit & transform)
            processed_df = self.feature_engineer.fit_transform(df)
            
            # Record metrics
            self.metrics.record_processing_metrics(
                initial_rows=len(df),
                final_rows=len(processed_df),
                features_count=len(processed_df.columns)
            )
            
            return processed_df
            
        except Exception as e:
            logger.error(f"Error in process_train: {str(e)}")
            raise ProcessingError(f"Failed to process training data: {str(e)}") from e

    def process_inference(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Processes inference/test data (uses fitted transformers).
        """
        logger.info(f"Starting inference data processing. Initial shape: {df.shape}")
        try:
            # Validate raw data
            self.validator.validate(df)
            
            # Feature Engineering (transform only)
            processed_df = self.feature_engineer.transform(df)
            
            return processed_df
            
        except Exception as e:
            logger.error(f"Error in process_inference: {str(e)}")
            raise ProcessingError(f"Failed to process inference data: {str(e)}") from e
