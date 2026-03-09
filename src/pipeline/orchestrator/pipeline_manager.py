import logging
from typing import Any, Dict, Optional

from pipeline.extractor import Extractor
from pipeline.processor import Processor
from pipeline.loader import Loader
from pipeline.validation.validator import Validator

logger = logging.getLogger(__name__)

class PipelineManager:
    """
    Manages the execution of the ML data pipeline.
    Coordinates extraction, validation, processing, and loading.
    """

    def __init__(
        self,
        extractor: Extractor,
        validator: Validator,
        processor: Processor,
        loader: Loader
    ) -> None:
        self.extractor = extractor
        self.validator = validator
        self.processor = processor
        self.loader = loader

    def run(self, source_config: Dict[str, Any], target_config: Dict[str, Any]) -> Optional[Any]:
        """
        Execute the full pipeline.
        
        Args:
            source_config: Configuration for data extraction.
            target_config: Configuration for data loading.
            
        Returns:
            The final result of the pipeline execution, or None if failed.
        """
        logger.info("Starting pipeline execution.")
        
        try:
            # 1. Extract
            logger.info("Extracting data...")
            raw_data = self.extractor.extract(source_config)
            
            # 2. Validate
            logger.info("Validating raw data...")
            self.validator.validate(raw_data)
            
            # 3. Process
            logger.info("Processing data...")
            processed_data = self.processor.process(raw_data)
            
            # 4. Load
            logger.info("Loading processed data...")
            result = self.loader.load(processed_data, target_config)
            
            logger.info("Pipeline execution completed successfully.")
            return result
            
        except Exception as e:
            logger.error(f"Pipeline execution failed: {str(e)}")
            raise
