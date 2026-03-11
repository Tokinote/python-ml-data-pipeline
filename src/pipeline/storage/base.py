from abc import ABC, abstractmethod
from typing import Any, Union, Dict
import pandas as pd

class BaseStorage(ABC):
    """Abstract base class for storage implementations."""
    
    @abstractmethod
    def save(self, data: Union[pd.DataFrame, Dict[str, Any]], path: str) -> None:
        """
        Save data to the storage backend.
        
        Args:
            data: The data to save (DataFrame or Dict)
            path: The relative path or key where data should be saved
        """
        pass

    @abstractmethod
    def load(self, path: str) -> Union[pd.DataFrame, Dict[str, Any]]:
        """
        Load data from the storage backend.
        
        Args:
            path: The relative path or key where data is located
            
        Returns:
            Loaded data as a DataFrame or Dict
        """
        pass

    @abstractmethod
    def delete(self, path: str) -> None:
        """
        Delete data from the storage backend.
        
        Args:
            path: The relative path or key to delete
        """
        pass
