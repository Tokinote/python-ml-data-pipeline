from typing import Dict, Any, Callable
import time
import logging

logger = logging.getLogger(__name__)

class HealthChecker:
    """Runs health checks on pipeline dependencies."""
    
    def __init__(self):
        self._checks: Dict[str, Callable[[], bool]] = {}
        self._status: Dict[str, Any] = {}

    def register_check(self, name: str, check_func: Callable[[], bool]) -> None:
        """Register a new health check function."""
        self._checks[name] = check_func
        logger.debug(f"Registered health check: {name}")

    def run_all(self) -> Dict[str, Any]:
        """Run all registered health checks."""
        start_time = time.time()
        results = {}
        all_passed = True
        
        for name, check_func in self._checks.items():
            try:
                passed = check_func()
                results[name] = "PASS" if passed else "FAIL"
                if not passed:
                    all_passed = False
            except Exception as e:
                logger.error(f"Health check '{name}' failed with error: {str(e)}")
                results[name] = "ERROR"
                all_passed = False

        self._status = {
            "timestamp": start_time,
            "duration": time.time() - start_time,
            "all_passed": all_passed,
            "results": results
        }
        return self._status

    def is_healthy(self) -> bool:
        """Return True if the last health check passed completely."""
        return self._status.get("all_passed", False)
