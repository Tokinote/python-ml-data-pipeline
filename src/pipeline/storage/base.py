from abc import ABC, abstractmethod
from typing import Any


class BaseStorage(ABC):
    """Abstract base class defining the standard interface for storage backends."""

    @abstractmethod
    def save(self, data: Any, path: str, **kwargs) -> None:
        """
        Save data to the specified path.
        
        Args:
            data (Any): The data to save (e.g., DataFrame, dict, string).
            path (str): The relative destination path.
            **kwargs: Additional backend-specific save parameters.
        """
        pass

    @abstractmethod
    def load(self, path: str, **kwargs) -> Any:
        """
        Load data from the specified path.
        
        Args:
            path (str): The relative path to load data from.
            **kwargs: Additional backend-specific load parameters.
            
        Returns:
            Any: The loaded data.
        """
        pass

    @abstractmethod
    def exists(self, path: str) -> bool:
        """
        Check if a file exists at the specified path.
        
        Args:
            path (str): The path to check.
            
        Returns:
            bool: True if the file exists, False otherwise.
        """
        pass

    @abstractmethod
    def delete(self, path: str) -> bool:
        """
        Delete the file at the specified path.
        
        Args:
            path (str): The path of the file to delete.
            
        Returns:
            bool: True if deleted successfully, False otherwise.
        """
        pass
