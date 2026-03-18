import logging
import sys
import os
from typing import Optional

def setup_logger(name: str, level: Optional[str] = None) -> logging.Logger:
    """
    Configure and return a structured logger for the pipeline.
    """
    logger = logging.getLogger(name)
    
    log_level_str = level or os.getenv("LOG_LEVEL", "INFO")
    log_level = getattr(logging, log_level_str.upper(), logging.INFO)
    
    logger.setLevel(log_level)
    
    if not logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        handler.setLevel(log_level)
        
        formatter = logging.Formatter(
            '%(asctime)s - %(name)s - [%(levelname)s] - %(message)s',
            datefmt='%Y-%m-%d %H:%M:%S'
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)
        
        # Prevent log messages from being propagated to the root logger
        logger.propagate = False
        
    return logger

def get_logger(name: str) -> logging.Logger:
    """
    Retrieve an existing logger or create a new one with environment defaults.
    """
    return setup_logger(name)
