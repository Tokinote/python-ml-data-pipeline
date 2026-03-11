import time
import logging
from typing import Dict, Any

logger = logging.getLogger(__name__)

class MetricsCollector:
    """
    Collects performance and operational metrics for the pipeline.
    """
    def __init__(self):
        self.counters: Dict[str, int] = {}
        self.timers: Dict[str, float] = {}
        self._active_timers: Dict[str, float] = {}

    def record(self, metric_name: str, value: int = 1) -> None:
        """Records or increments a counter metric."""
        if metric_name not in self.counters:
            self.counters[metric_name] = 0
        self.counters[metric_name] += value

    def start_timer(self, timer_name: str) -> None:
        """Starts a timer for tracking duration."""
        self._active_timers[timer_name] = time.time()

    def stop_timer(self, timer_name: str) -> None:
        """Stops a timer and records the duration."""
        if timer_name in self._active_timers:
            start_time = self._active_timers.pop(timer_name)
            duration = time.time() - start_time
            self.timers[timer_name] = duration
        else:
            # Fixed issue where stopping a non-existent timer would throw KeyError
            logger.debug(f"Attempted to stop timer '{timer_name}' that was not started or already stopped.")

    def get_metrics(self) -> Dict[str, Any]:
        """Returns all recorded metrics."""
        return {
            "counters": self.counters,
            "timers": self.timers
        }
