import pandas as pd
from typing import Dict, Any, List

from src.pipeline.utils.logger import get_logger
from src.pipeline.validation.exceptions import SchemaMismatchError, DataTypeMismatchError

logger = get_logger(__name__)

class DataValidator:
    """
    Core validation component to ensure data integrity across pipeline stages.
    """
    
    def __init__(self, strict_mode: bool = True):
        self.strict_mode = strict_mode
        self.logger = logger
        
    def validate_columns(self, df: pd.DataFrame, required_columns: List[str]) -> bool:
        """
        Check if all required columns are present in the DataFrame.
        
        Args:
            df: The pandas DataFrame to validate.
            required_columns: List of column names that must exist.
            
        Returns:
            bool: True if validation passes.
            
        Raises:
            SchemaMismatchError: If validation fails and strict_mode is True.
        """
        self.logger.info("Starting column validation")
        missing_cols = [col for col in required_columns if col not in df.columns]
        
        if missing_cols:
            msg = f"Data validation failed. Missing required columns: {missing_cols}"
            self.logger.error(msg)
            if self.strict_mode:
                raise SchemaMismatchError(msg)
            return False
            
        self.logger.debug("Column validation passed successfully.")
        return True
        
    def validate_types(self, df: pd.DataFrame, schema_types: Dict[str, Any]) -> bool:
        """
        Validate DataFrame column types against expected schema types.
        """
        self.logger.info("Starting data type validation")
        # Placeholder for type validation logic to be implemented later
        return True
