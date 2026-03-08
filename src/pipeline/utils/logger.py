import logging
import sys
from pipeline.config import get_config


def setup_logger(name: str) -> logging.Logger:
    """
    Configure and return a standard logger for the pipeline.
    
    Args:
        name (str): Name of the logger (typically __name__ of the calling module).
        
    Returns:
        logging.Logger: Configured logger instance.
    """
    config = get_config()
    logger = logging.getLogger(name)

    if not logger.handlers:
        formatter = logging.Formatter(
            "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
        )
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(formatter)
        logger.addHandler(handler)

    # Set log level dynamically based on config
    logger.setLevel(getattr(logging, config.log_level.upper(), logging.INFO))
    
    return logger
