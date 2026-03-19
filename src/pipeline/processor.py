import logging
from typing import List, Dict, Any, Optional
import pandas as pd

from src.pipeline.config import Config
from src.pipeline.exceptions import ProcessingError

logger = logging.getLogger(__name__)

class DataProcessor:
    """Handles core data cleaning and transformation tasks."""

    def __init__(self, config: Config):
        self.config = config
        self._setup_processor()

    def _setup_processor(self) -> None:
        """Initialize processing rules from config."""
        processor_config = self.config.get("processor", {})
        self.drop_columns = processor_config.get("drop_columns", [])
        self.fill_na_values = processor_config.get("fill_na_values", {})
        self.datetime_columns = processor_config.get("datetime_columns", [])

    def process(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        Apply processing steps to the input DataFrame.
        
        Args:
            data: Raw pandas DataFrame
            
        Returns:
            Processed pandas DataFrame
            
        Raises:
            ProcessingError: If processing fails
        """
        logger.debug(f"Starting data processing on DataFrame of shape {data.shape}")
        
        try:
            df = data.copy()
            df = self._remove_unwanted_columns(df)
            df = self._handle_missing_values(df)
            df = self._convert_datatypes(df)
            
            logger.debug(f"Finished processing. Output shape: {df.shape}")
            return df
            
        except Exception as e:
            logger.error(f"Data processing failed: {str(e)}")
            raise ProcessingError(f"Failed to process data: {str(e)}") from e

    def _remove_unwanted_columns(self, df: pd.DataFrame) -> pd.DataFrame:
        """Drop configured columns if they exist."""
        cols_to_drop = [col for col in self.drop_columns if col in df.columns]
        if cols_to_drop:
            logger.debug(f"Dropping columns: {cols_to_drop}")
            df = df.drop(columns=cols_to_drop)
        return df

    def _handle_missing_values(self, df: pd.DataFrame) -> pd.DataFrame:
        """Fill NA values based on configuration."""
        for col, fill_val in self.fill_na_values.items():
            if col in df.columns:
                df[col] = df[col].fillna(fill_val)
        return df

    def _convert_datatypes(self, df: pd.DataFrame) -> pd.DataFrame:
        """Convert columns to appropriate dtypes."""
        for col in self.datetime_columns:
            if col in df.columns:
                df[col] = pd.to_datetime(df[col], errors='coerce')
        return df
