import pandas as pd
from typing import Union, Dict, Any
from pathlib import Path
import logging

logger = logging.getLogger(__name__)

class DataLoader:
    """Handles ingestion of raw data from various sources."""

    def __init__(self, config: Dict[str, Any] = None):
        self.config = config or {}

    def load_csv(self, file_path: Union[str, Path]) -> pd.DataFrame:
        """Loads a CSV file into a pandas DataFrame."""
        path = Path(file_path)
        if not path.exists():
            logger.error(f"File not found: {path}")
            raise FileNotFoundError(f"Cannot find CSV at {path}")

        logger.info(f"Loading CSV data from {path}")
        try:
            df = pd.read_csv(path)
            logger.info(f"Successfully loaded {len(df)} rows from {path}")
            return df
        except Exception as e:
            logger.error(f"Error loading CSV {path}: {str(e)}")
            raise

    def load_json(self, file_path: Union[str, Path]) -> pd.DataFrame:
        """Loads a JSON file into a pandas DataFrame."""
        path = Path(file_path)
        if not path.exists():
            logger.error(f"File not found: {path}")
            raise FileNotFoundError(f"Cannot find JSON at {path}")

        logger.info(f"Loading JSON data from {path}")
        try:
            df = pd.read_json(path)
            logger.info(f"Successfully loaded {len(df)} rows from {path}")
            return df
        except Exception as e:
            logger.error(f"Error loading JSON {path}: {str(e)}")
            raise
