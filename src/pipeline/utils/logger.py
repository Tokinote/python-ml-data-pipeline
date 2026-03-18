import logging
import sys
from typing import Optional


def setup_logger(
    name: str = "pipeline",
    level: int = logging.INFO,
    log_file: Optional[str] = None,
) -> logging.Logger:
    """
    Configure and return a standard logger for the pipeline.
    
    Args:
        name: The name of the logger.
        level: Logging level (e.g., logging.INFO).
        log_file: Optional path to a file to write logs to.
        
    Returns:
        Configured logging.Logger instance.
    """
    logger = logging.getLogger(name)
    
    # Prevent adding multiple handlers if already configured
    if logger.handlers:
        return logger
        
    logger.setLevel(level)
    
    formatter = logging.Formatter(
        fmt="%(asctime)s | %(name)s | %(levelname)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S"
    )
    
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)
    
    if log_file:
        file_handler = logging.FileHandler(log_file)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)
        
    return logger


def get_logger(name: str) -> logging.Logger:
    """
    Retrieve an existing logger by name.
    
    Args:
        name: The name of the logger to retrieve.
        
    Returns:
        The requested logging.Logger instance.
    """
    return logging.getLogger(name)
