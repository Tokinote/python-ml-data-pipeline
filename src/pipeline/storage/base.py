from abc import ABC, abstractmethod
from typing import Any, Dict, Union
import pandas as pd

class StorageBackend(ABC):
    """Abstract base class for storage backends."""

    @abstractmethod
    def save_data(self, data: Union[pd.DataFrame, Dict[str, Any]], path: str, **kwargs) -> str:
        """Save data to the storage backend.

        Args:
            data: The data to save (DataFrame or dict).
            path: The relative path or key to save to.
            **kwargs: Additional backend-specific arguments.

        Returns:
            str: The full path or URI where data was saved.
        """
        pass

    @abstractmethod
    def load_data(self, path: str, **kwargs) -> Union[pd.DataFrame, Dict[str, Any]]:
        """Load data from the storage backend.

        Args:
            path: The relative path or key to load from.
            **kwargs: Additional backend-specific arguments.

        Returns:
            The loaded data.
        """
        pass

    @abstractmethod
    def exists(self, path: str) -> bool:
        """Check if a path exists in the storage backend.

        Args:
            path: The path or key to check.

        Returns:
            bool: True if it exists, False otherwise.
        """
        pass
