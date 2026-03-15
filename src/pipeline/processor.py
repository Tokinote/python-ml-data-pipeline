import logging
import pandas as pd
from typing import Dict, Any

from src.pipeline.features.engineering import FeatureEngineeringPipeline
from src.pipeline.validation.validator import DataValidator
from src.pipeline.exceptions import ProcessingError

logger = logging.getLogger(__name__)


class DataProcessor:
    """
    Core processor for the ML Data Pipeline.
    Refactored to delegate feature engineering logic to FeatureEngineeringPipeline,
    simplifying the processor's responsibilities to just orchestration and validation.
    """
    
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.validator = DataValidator(config.get("validation", {}))
        self.feature_pipeline = FeatureEngineeringPipeline(config.get("features", {}))
        self.target_col = config.get("target_col", "target")

    def process_train_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """Process training data: validate, fit, and transform."""
        logger.info("Starting processing of training data.")
        try:
            self.validator.validate(df)
            processed_df = self.feature_pipeline.fit_transform(df, target_col=self.target_col)
            logger.info("Training data processing completed successfully.")
            return processed_df
        except Exception as e:
            logger.error(f"Failed to process training data: {str(e)}")
            raise ProcessingError(f"Training data processing failed: {str(e)}") from e

    def process_inference_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """Process inference data: validate and transform using fitted pipeline."""
        logger.info("Starting processing of inference data.")
        try:
            # Validation might have different parameters during inference if needed
            self.validator.validate(df, is_train=False)
            processed_df = self.feature_pipeline.transform(df, target_col=self.target_col)
            logger.info("Inference data processing completed successfully.")
            return processed_df
        except Exception as e:
            logger.error(f"Failed to process inference data: {str(e)}")
            raise ProcessingError(f"Inference data processing failed: {str(e)}") from e
