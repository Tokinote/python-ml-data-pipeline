import abc
import pandas as pd
from typing import Any, Dict, Optional

from src.pipeline.utils.logger import get_logger
from src.pipeline.exceptions import LoaderError

logger = get_logger(__name__)

class BaseLoader(abc.ABC):
    """Abstract base class for data loaders."""
    
    @abc.abstractmethod
    def load(self, df: pd.DataFrame, destination: str, **kwargs: Any) -> None:
        """Load DataFrame to a destination."""
        pass

class CSVLoader(BaseLoader):
    """Loader for CSV files."""
    
    def load(self, df: pd.DataFrame, destination: str, **kwargs: Any) -> None:
        logger.info(f"Loading data to CSV at {destination}")
        try:
            kwargs.setdefault('index', False)
            df.to_csv(destination, **kwargs)
            logger.info(f"Successfully loaded {len(df)} rows to {destination}")
        except Exception as e:
            logger.error(f"Failed to load CSV to {destination}: {str(e)}")
            raise LoaderError(f"Error writing CSV: {str(e)}") from e

class JSONLoader(BaseLoader):
    """Loader for JSON files."""
    
    def load(self, df: pd.DataFrame, destination: str, **kwargs: Any) -> None:
        logger.info(f"Loading data to JSON at {destination}")
        try:
            kwargs.setdefault('orient', 'records')
            df.to_json(destination, **kwargs)
            logger.info(f"Successfully loaded {len(df)} rows to {destination}")
        except Exception as e:
            logger.error(f"Failed to load JSON to {destination}: {str(e)}")
            raise LoaderError(f"Error writing JSON: {str(e)}") from e

class LoaderFactory:
    """Factory to get the appropriate loader based on format type."""
    
    @staticmethod
    def get_loader(format_type: str) -> BaseLoader:
        loaders = {
            "csv": CSVLoader,
            "json": JSONLoader,
        }
        format_type = format_type.lower()
        if format_type not in loaders:
            raise ValueError(f"Unsupported loading format: {format_type}")
        return loaders[format_type]()
