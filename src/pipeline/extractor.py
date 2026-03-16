import pandas as pd
from typing import Any, Dict, Optional
from io import BytesIO

from src.pipeline.utils.logger import get_logger
from src.pipeline.storage.base import BaseStorage
from src.pipeline.storage.local import LocalStorage
from src.pipeline.exceptions import PipelineError

logger = get_logger(__name__)

class DataExtractor:
    """
    Handles retrieving data from various storage sources.
    Refactored to use standardized storage backend interfaces.
    """
    
    def __init__(self, storage: Optional[BaseStorage] = None):
        """
        Initialize the DataExtractor.
        
        Args:
            storage: The storage backend to use for data retrieval. Defaults to LocalStorage.
        """
        self.storage = storage or LocalStorage(base_path="data/raw")
        logger.debug(f"DataExtractor initialized with storage backend: {self.storage.__class__.__name__}")
        
    def load(self, file_name: str, fmt: str = "csv", **kwargs) -> pd.DataFrame:
        """
        Load the dataframe from the configured storage backend.
        
        Args:
            file_name: The source file name or path relative to storage root
            fmt: Format of the file ('csv' or 'parquet')
            **kwargs: Additional arguments passed to pandas reading methods
            
        Returns:
            pd.DataFrame: The loaded dataset
        """
        logger.info(f"Loading data from {file_name} (format: {fmt})")
        
        try:
            data = self.storage.read(file_name)
            buffer = BytesIO(data)
            
            if fmt == "csv":
                df = pd.read_csv(buffer, **kwargs)
            elif fmt == "parquet":
                df = pd.read_parquet(buffer, **kwargs)
            else:
                raise ValueError(f"Unsupported format: {fmt}. Supported formats: 'csv', 'parquet'")
                
            logger.info(f"Successfully loaded dataset. Shape: {df.shape}")
            return df
            
        except Exception as e:
            logger.error(f"Failed to load data from {file_name}: {str(e)}")
            raise PipelineError(f"DataExtractor encountered an error while loading {file_name}") from e
