import os
import pandas as pd
import json
from typing import Any, Union, Dict
from src.pipeline.storage.base import BaseStorage
from src.pipeline.utils.logger import get_logger

logger = get_logger(__name__)

class LocalStorage(BaseStorage):
    """Local file system implementation for storage."""
    
    def __init__(self, base_path: str = "./data"):
        self.base_path = base_path
        os.makedirs(self.base_path, exist_ok=True)
        logger.info(f"Initialized LocalStorage at {self.base_path}")

    def save(self, data: Union[pd.DataFrame, Dict[str, Any]], path: str) -> None:
        """Save data to local path, creating parent directories if they don't exist."""
        full_path = os.path.join(self.base_path, path)
        
        # Fix: Create parent directories before saving to prevent FileNotFoundError
        parent_dir = os.path.dirname(full_path)
        if parent_dir:
            os.makedirs(parent_dir, exist_ok=True)
            
        if isinstance(data, pd.DataFrame):
            if full_path.endswith('.csv'):
                data.to_csv(full_path, index=False)
            elif full_path.endswith('.parquet'):
                data.to_parquet(full_path, index=False)
            else:
                raise ValueError(f"Unsupported format for DataFrame: {path}")
        elif isinstance(data, dict):
            if full_path.endswith('.json'):
                with open(full_path, 'w') as f:
                    json.dump(data, f, indent=4)
            else:
                raise ValueError(f"Unsupported format for Dict: {path}")
        else:
            raise TypeError(f"Unsupported data type: {type(data)}")
            
        logger.debug(f"Successfully saved data to {full_path}")

    def load(self, path: str) -> Union[pd.DataFrame, Dict[str, Any]]:
        """Load data from a local path."""
        full_path = os.path.join(self.base_path, path)
        
        if not os.path.exists(full_path):
            logger.error(f"File not found: {full_path}")
            raise FileNotFoundError(f"File not found: {full_path}")
            
        if full_path.endswith('.csv'):
            return pd.read_csv(full_path)
        elif full_path.endswith('.parquet'):
            return pd.read_parquet(full_path)
        elif full_path.endswith('.json'):
            with open(full_path, 'r') as f:
                return json.load(f)
        else:
            raise ValueError(f"Unsupported format: {path}")

    def delete(self, path: str) -> None:
        """Delete file from local storage."""
        full_path = os.path.join(self.base_path, path)
        if os.path.exists(full_path):
            os.remove(full_path)
            logger.debug(f"Deleted file {full_path}")
        else:
            logger.warning(f"Attempted to delete non-existent file: {full_path}")
