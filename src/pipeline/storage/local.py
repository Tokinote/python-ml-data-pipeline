import os
import json
import pandas as pd
from typing import Any, Dict, Union
from .base import BaseStorage


class LocalStorage(BaseStorage):
    """Local file system storage implementation."""
    
    def __init__(self, base_path: str):
        self.base_path = base_path
        
    def _get_full_path(self, path: str) -> str:
        """Constructs the absolute path."""
        return os.path.join(self.base_path, path.lstrip('/'))

    def read(self, path: str, format: str = "csv") -> Union[pd.DataFrame, Dict[str, Any]]:
        """Reads data from the local file system."""
        full_path = self._get_full_path(path)
        if not os.path.exists(full_path):
            raise FileNotFoundError(f"File not found: {full_path}")
            
        if format == "csv":
            return pd.read_csv(full_path)
        elif format == "json":
            with open(full_path, "r", encoding="utf-8") as f:
                return json.load(f)
        else:
            raise ValueError(f"Unsupported format: {format}")

    def write(self, data: Union[pd.DataFrame, Dict[str, Any]], path: str, format: str = "csv") -> None:
        """Writes data to the local file system."""
        full_path = self._get_full_path(path)
        
        # Ensure parent directories exist before writing to prevent FileNotFoundError
        os.makedirs(os.path.dirname(full_path), exist_ok=True)
        
        if format == "csv":
            if not isinstance(data, pd.DataFrame):
                raise TypeError("Data must be a pandas DataFrame for csv format")
            data.to_csv(full_path, index=False)
        elif format == "json":
            with open(full_path, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=4)
        else:
            raise ValueError(f"Unsupported format: {format}")
