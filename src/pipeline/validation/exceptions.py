"""
Validation-specific exceptions.
"""

class ValidationError(Exception):
    """Base exception for data validation errors in the pipeline."""
    pass

class SchemaMismatchError(ValidationError):
    """Raised when data does not match the expected schema or is missing columns."""
    pass

class DataTypeMismatchError(ValidationError):
    """Raised when data types do not match expected schema types."""
    pass
