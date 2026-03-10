import time
from typing import Dict, Any, Optional
import logging

logger = logging.getLogger(__name__)

class MetricsTracker:
    """Tracks metrics, counters, and execution times for pipeline components."""

    def __init__(self) -> None:
        self._metrics: Dict[str, Any] = {}
        self._start_times: Dict[str, float] = {}

    def start_timer(self, name: str) -> None:
        """Start a timer for a specific pipeline operation."""
        self._start_times[name] = time.time()

    def stop_timer(self, name: str) -> Optional[float]:
        """Stop a timer and record the duration."""
        if name not in self._start_times:
            logger.warning(f"Attempted to stop timer '{name}' which was never started.")
            return None
        
        elapsed = time.time() - self._start_times[name]
        self.record_metric(f"{name}_duration_seconds", elapsed)
        del self._start_times[name]
        return elapsed

    def record_metric(self, name: str, value: Any) -> None:
        """Record a single metric value (e.g., row count, null count)."""
        self._metrics[name] = value

    def increment_metric(self, name: str, amount: int = 1) -> None:
        """Increment a numerical metric by a specified amount."""
        current = self._metrics.get(name, 0)
        if not isinstance(current, (int, float)):
            logger.warning(f"Cannot increment non-numeric metric '{name}'.")
            return
        self._metrics[name] = current + amount

    def get_metrics(self) -> Dict[str, Any]:
        """Retrieve all recorded metrics."""
        return self._metrics.copy()

    def clear(self) -> None:
        """Clear all tracked metrics and active timers."""
        self._metrics.clear()
        self._start_times.clear()
