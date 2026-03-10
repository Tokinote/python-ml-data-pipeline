import pandas as pd
from typing import Optional, Dict, Any
from src.pipeline.utils.logger import get_logger
from src.pipeline.exceptions import PipelineProcessingError

logger = get_logger(__name__)

class DataProcessor:
    """
    Responsible for transforming and cleaning raw data.
    Refactored to break down complex transformations into smaller, testable private methods.
    """
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        self.config = config or {}
        self._features_to_scale = self.config.get("scale_features", [])
        self._fill_method = self.config.get("fill_missing_method", "ffill")

    def process(self, df: pd.DataFrame) -> pd.DataFrame:
        """Main entry point for data processing pipeline."""
        logger.info("Starting data processing")
        try:
            df = self._handle_missing_values(df)
            df = self._normalize_features(df)
            df = self._encode_categorical(df)
            logger.info("Data processing completed successfully")
            return df
        except Exception as e:
            logger.error(f"Error during data processing: {str(e)}")
            raise PipelineProcessingError(f"Failed to process data: {str(e)}") from e

    def _handle_missing_values(self, df: pd.DataFrame) -> pd.DataFrame:
        logger.debug(f"Handling missing values using method: {self._fill_method}")
        # Standardize missing value handling
        if self._fill_method == "ffill":
            return df.ffill().bfill()
        elif self._fill_method == "median":
            return df.fillna(df.median(numeric_only=True))
        return df.dropna()

    def _normalize_features(self, df: pd.DataFrame) -> pd.DataFrame:
        logger.debug("Normalizing selected numerical features")
        for col in self._features_to_scale:
            if col in df.columns:
                mean_val = df[col].mean()
                std_val = df[col].std()
                if std_val != 0:
                    df[col] = (df[col] - mean_val) / std_val
        return df

    def _encode_categorical(self, df: pd.DataFrame) -> pd.DataFrame:
        logger.debug("Encoding categorical variables")
        categorical_cols = df.select_dtypes(include=['object', 'category']).columns
        if not categorical_cols.empty:
            df = pd.get_dummies(df, columns=categorical_cols, drop_first=True)
        return df
