import logging
from typing import Dict, Any, List
from dataclasses import dataclass

logger = logging.getLogger(__name__)

@dataclass
class AlertRule:
    metric_name: str
    threshold: float
    operator: str  # '>', '<', '>=', '<=', '=='
    severity: str  # 'INFO', 'WARNING', 'CRITICAL'

class AlertManager:
    """Manages monitoring alerts based on predefined rules."""
    
    def __init__(self):
        self.rules: List[AlertRule] = []
        self.active_alerts: List[Dict[str, Any]] = []

    def add_rule(self, rule: AlertRule) -> None:
        """Add a new alert rule."""
        self.rules.append(rule)
        logger.info(f"Added alert rule: {rule}")

    def evaluate_metric(self, metric_name: str, value: float) -> None:
        """Evaluate a metric against all rules for that metric."""
        for rule in self.rules:
            if rule.metric_name == metric_name:
                self._check_rule(rule, value)

    def _check_rule(self, rule: AlertRule, value: float) -> None:
        """Check a single rule against a value."""
        triggered = False
        if rule.operator == '>' and value > rule.threshold:
            triggered = True
        elif rule.operator == '<' and value < rule.threshold:
            triggered = True
        elif rule.operator == '>=' and value >= rule.threshold:
            triggered = True
        elif rule.operator == '<=' and value <= rule.threshold:
            triggered = True
        elif rule.operator == '==' and value == rule.threshold:
            triggered = True

        if triggered:
            self._trigger_alert(rule, value)

    def _trigger_alert(self, rule: AlertRule, value: float) -> None:
        """Trigger an alert for a violated rule."""
        alert = {
            "metric": rule.metric_name,
            "value": value,
            "threshold": rule.threshold,
            "operator": rule.operator,
            "severity": rule.severity
        }
        self.active_alerts.append(alert)
        
        msg = f"ALERT [{rule.severity}]: Metric '{rule.metric_name}' value {value} {rule.operator} {rule.threshold}"
        if rule.severity == 'CRITICAL':
            logger.error(msg)
        elif rule.severity == 'WARNING':
            logger.warning(msg)
        else:
            logger.info(msg)

    def get_active_alerts(self) -> List[Dict[str, Any]]:
        """Return all active alerts."""
        return self.active_alerts

    def clear_alerts(self) -> None:
        """Clear all active alerts."""
        self.active_alerts = []
        logger.debug("Cleared all active alerts.")
