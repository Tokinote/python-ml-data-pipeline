"""Base storage interface."""
from abc import ABC, abstractmethod
from typing import List


class BaseStorage(ABC):
    """Abstract base class for storage backends in the data pipeline."""

    @abstractmethod
    def read(self, path: str) -> bytes:
        """Read data from the given path.

        Args:
            path (str): The path to the file.

        Returns:
            bytes: The file contents.
        """
        pass

    @abstractmethod
    def write(self, path: str, data: bytes) -> None:
        """Write data to the given path.

        Args:
            path (str): The destination path.
            data (bytes): The data to write.
        """
        pass

    @abstractmethod
    def exists(self, path: str) -> bool:
        """Check if a path exists.

        Args:
            path (str): The path to check.

        Returns:
            bool: True if the path exists, False otherwise.
        """
        pass

    @abstractmethod
    def list_files(self, prefix: str) -> List[str]:
        """List files matching a prefix or within a directory.

        Args:
            prefix (str): Directory or prefix to search.

        Returns:
            List[str]: A list of file paths.
        """
        pass
