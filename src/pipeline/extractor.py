import abc
import pandas as pd
from typing import Any, Dict, Optional

from src.pipeline.utils.logger import get_logger
from src.pipeline.exceptions import ExtractorError

logger = get_logger(__name__)

class BaseExtractor(abc.ABC):
    """Abstract base class for data extractors."""
    
    @abc.abstractmethod
    def extract(self, source: str, **kwargs: Any) -> pd.DataFrame:
        """Extract data from a source and return a DataFrame."""
        pass

class CSVExtractor(BaseExtractor):
    """Extractor for CSV files."""
    
    def extract(self, source: str, **kwargs: Any) -> pd.DataFrame:
        logger.info(f"Extracting CSV data from {source}")
        try:
            df = pd.read_csv(source, **kwargs)
            logger.info(f"Successfully extracted {len(df)} rows from {source}")
            return df
        except Exception as e:
            logger.error(f"Failed to extract CSV from {source}: {str(e)}")
            raise ExtractorError(f"Error reading CSV: {str(e)}") from e

class JSONExtractor(BaseExtractor):
    """Extractor for JSON files."""
    
    def extract(self, source: str, **kwargs: Any) -> pd.DataFrame:
        logger.info(f"Extracting JSON data from {source}")
        try:
            df = pd.read_json(source, **kwargs)
            logger.info(f"Successfully extracted {len(df)} rows from {source}")
            return df
        except Exception as e:
            logger.error(f"Failed to extract JSON from {source}: {str(e)}")
            raise ExtractorError(f"Error reading JSON: {str(e)}") from e

class ExtractorFactory:
    """Factory to get the appropriate extractor based on format type."""
    
    @staticmethod
    def get_extractor(format_type: str) -> BaseExtractor:
        extractors = {
            "csv": CSVExtractor,
            "json": JSONExtractor,
        }
        format_type = format_type.lower()
        if format_type not in extractors:
            raise ValueError(f"Unsupported extraction format: {format_type}")
        return extractors[format_type]()
