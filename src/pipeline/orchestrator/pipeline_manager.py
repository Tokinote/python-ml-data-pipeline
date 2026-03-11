import logging
from typing import Dict, Any

from pipeline.extractor import Extractor
from pipeline.processor import Processor
from pipeline.loader import Loader
from pipeline.config import PipelineConfig
from pipeline.monitoring.metrics import MetricsCollector

logger = logging.getLogger(__name__)

class PipelineManager:
    def __init__((self, config: PipelineConfig):
        self.config = config
        self.extractor = Extractor(config.extractor_config)
        self.processor = Processor(config.processor_config)
        self.loader = Loader(config.loader_config)
        self.metrics = MetricsCollector()

    def run(self) -> Dict[str, Any]:
        """Executes the data pipeline."""
        logger.info("Starting pipeline execution")
        
        try:
            self.metrics.start_timer("total_execution_time")
            
            # Extract
            self.metrics.start_timer("extract_time")
            raw_data = self.extractor.extract()
            self.metrics.stop_timer("extract_time")
            self.metrics.record("rows_extracted", len(raw_data) if raw_data else 0)
            
            # Process
            self.metrics.start_timer("process_time")
            if not raw_data:
                logger.warning("No data extracted. Pipeline finishing early.")
                self.metrics.stop_timer("process_time")
                self.metrics.stop_timer("total_execution_time")
                return {"status": "success", "message": "No data to process", "metrics": self.metrics.get_metrics()}
                
            processed_data = self.processor.process(raw_data)
            self.metrics.stop_timer("process_time")
            self.metrics.record("rows_processed", len(processed_data) if processed_data else 0)
            
            # Load
            self.metrics.start_timer("load_time")
            if not processed_data:
                logger.warning("No data after processing. Skipping load step.")
            else:
                self.loader.load(processed_data)
                self.metrics.record("rows_loaded", len(processed_data))
            self.metrics.stop_timer("load_time")
            
            self.metrics.stop_timer("total_execution_time")
            logger.info("Pipeline execution completed successfully")
            
            return {
                "status": "success",
                "metrics": self.metrics.get_metrics()
            }
            
        except Exception as e:
            logger.error(f"Pipeline execution failed: {str(e)}", exc_info=True)
            self.metrics.record("pipeline_errors", 1)
            # Ensure total_execution_time is safely stopped even on error
            self.metrics.stop_timer("total_execution_time")
            raise
