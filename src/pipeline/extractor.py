import logging
from typing import Any, Dict, Optional
from .exceptions import ExtractionError

logger = logging.getLogger(__name__)

class DataExtractor:
    """
    Base class for extracting data from various sources (files, databases, APIs).
    """
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        self.config = config or {}
        logger.info("Initialized DataExtractor")

    def extract(self) -> Any:
        """
        Extract data based on the provided configuration.
        
        Returns:
            Any: The extracted data (e.g., pandas DataFrame, dict, etc.)
            
        Raises:
            ExtractionError: If the extraction process fails.
        """
        raise NotImplementedError("The extract() method must be implemented by subclasses.")
