import pandas as pd
from typing import Any, Dict, Optional

from src.pipeline.utils.logger import get_logger
from src.pipeline.storage.base import BaseStorage
from src.pipeline.storage.local import LocalStorage
from src.pipeline.exceptions import PipelineError

logger = get_logger(__name__)

class DataLoader:
    """
    Handles persisting data to various storage destinations.
    Refactored to use standardized storage backend interfaces.
    """
    
    def __init__(self, storage: Optional[BaseStorage] = None):
        """
        Initialize the DataLoader.
        
        Args:
            storage: The storage backend to use for saving data. Defaults to LocalStorage.
        """
        self.storage = storage or LocalStorage(base_path="data/output")
        logger.debug(f"DataLoader initialized with storage backend: {self.storage.__class__.__name__}")
        
    def save(self, df: pd.DataFrame, file_name: str, fmt: str = "csv", **kwargs) -> str:
        """
        Save the dataframe using the configured storage backend.
        
        Args:
            df: The DataFrame to save
            file_name: The destination file name or path relative to storage root
            fmt: Format to save as ('csv' or 'parquet')
            **kwargs: Additional arguments passed to pandas writing methods
            
        Returns:
            str: The path or identifier where the data was saved
        """
        logger.info(f"Saving data to {file_name} in {fmt} format")
        
        try:
            if fmt == "csv":
                data = df.to_csv(index=False, **kwargs).encode('utf-8')
            elif fmt == "parquet":
                data = df.to_parquet(index=False, **kwargs)
            else:
                raise ValueError(f"Unsupported format: {fmt}. Supported formats: 'csv', 'parquet'")
                
            self.storage.write(file_name, data)
            logger.info(f"Successfully saved dataset to {file_name}")
            return file_name
            
        except Exception as e:
            logger.error(f"Failed to save data to {file_name}: {str(e)}")
            raise PipelineError(f"DataLoader encountered an error while saving {file_name}") from e
