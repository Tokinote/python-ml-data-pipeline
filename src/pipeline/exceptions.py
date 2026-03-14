class PipelineError(Exception):
    """Base exception for the data pipeline."""
    pass

class ExtractorError(PipelineError):
    """Exception raised for errors during data extraction."""
    pass

class LoaderError(PipelineError):
    """Exception raised for errors during data loading."""
    pass

class ProcessorError(PipelineError):
    """Exception raised for errors during data processing."""
    pass

class ConfigurationError(PipelineError):
    """Exception raised for configuration related errors."""
    pass
