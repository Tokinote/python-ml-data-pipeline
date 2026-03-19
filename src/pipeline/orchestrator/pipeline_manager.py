import logging
import time
from typing import Dict, Any, Callable

from src.pipeline.config import PipelineConfig
from src.pipeline.extractor import DataExtractor
from src.pipeline.validation.validator import DataValidator
from src.pipeline.processor import DataProcessor
from src.pipeline.features.engineering import FeatureEngineer
from src.pipeline.storage.base import StorageBackend
from src.pipeline.monitoring.metrics import MetricsCollector

logger = logging.getLogger(__name__)

class PipelineManager:
    """Manages the end-to-end execution of the data pipeline."""

    def __init__(
        self,
        config: PipelineConfig,
        extractor: DataExtractor,
        validator: DataValidator,
        processor: DataProcessor,
        feature_engineer: FeatureEngineer,
        storage: StorageBackend,
        metrics: MetricsCollector
    ):
        self.config = config
        self.extractor = extractor
        self.validator = validator
        self.processor = processor
        self.feature_engineer = feature_engineer
        self.storage = storage
        self.metrics = metrics

    def run(self, source_uri: str, destination_uri: str) -> Dict[str, Any]:
        """Run the complete data pipeline."""
        start_time = time.time()
        logger.info(f"Starting pipeline run from {source_uri} to {destination_uri}")

        try:
            # 1. Extraction
            raw_data = self._execute_step("extract", self.extractor.extract, source_uri)
            
            # 2. Validation
            self._execute_step("validate", self.validator.validate, raw_data)
            
            # 3. Processing
            processed_data = self._execute_step("process", self.processor.process, raw_data)
            
            # 4. Feature Engineering
            featured_data = self._execute_step("feature_engineering", self.feature_engineer.transform, processed_data)
            
            # 5. Storage
            self._execute_step("store", self.storage.save, featured_data, destination_uri)
            
            execution_time = time.time() - start_time
            self.metrics.record_pipeline_success(execution_time)
            
            logger.info("Pipeline completed successfully")
            return {
                "status": "success",
                "execution_time_seconds": execution_time,
                "records_processed": len(featured_data)
            }

        except Exception as e:
            execution_time = time.time() - start_time
            self.metrics.record_pipeline_failure(str(e))
            logger.error(f"Pipeline failed: {str(e)}", exc_info=True)
            raise RuntimeError(f"Pipeline execution failed: {str(e)}") from e

    def _execute_step(self, step_name: str, step_func: Callable, *args, **kwargs) -> Any:
        """Execute a pipeline step with timing and logging."""
        logger.info(f"Starting step: {step_name}")
        step_start = time.time()
        
        try:
            result = step_func(*args, **kwargs)
            step_duration = time.time() - step_start
            self.metrics.record_step_duration(step_name, step_duration)
            logger.info(f"Completed step: {step_name} in {step_duration:.2f}s")
            return result
        except Exception as e:
            logger.error(f"Error in step {step_name}: {str(e)}")
            raise
