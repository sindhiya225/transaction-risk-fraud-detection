"""
Alerting system for transaction risk monitoring.
"""
import logging
import json
import smtplib
import requests
from typing import Dict, List, Optional, Any
from datetime import datetime, timedelta
from dataclasses import dataclass, asdict
from enum import Enum
import pandas as pd
import numpy as np
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
import asyncio
import aiohttp
import redis
import pickle

logger = logging.getLogger(__name__)


class AlertSeverity(Enum):
    """Alert severity levels."""
    INFO = "INFO"
    WARNING = "WARNING"
    CRITICAL = "CRITICAL"
    EMERGENCY = "EMERGENCY"


class AlertType(Enum):
    """Types of alerts."""
    HIGH_RISK_TRANSACTION = "HIGH_RISK_TRANSACTION"
    MODEL_PERFORMANCE_DEGRADATION = "MODEL_PERFORMANCE_DEGRADATION"
    DATA_DRIFT_DETECTED = "DATA_DRIFT_DETECTED"
    SYSTEM_ERROR = "SYSTEM_ERROR"
    HIGH_FRAUD_VOLUME = "HIGH_FRAUD_VOLUME"
    ANOMALOUS_PATTERN = "ANOMALOUS_PATTERN"
    RATE_LIMIT_EXCEEDED = "RATE_LIMIT_EXCEEDED"


@dataclass
class Alert:
    """Alert data structure."""
    alert_id: str
    alert_type: AlertType
    severity: AlertSeverity
    title: str
    message: str
    metadata: Dict[str, Any]
    timestamp: datetime
    source: str
    acknowledged: bool = False
    resolved: bool = False
    
    def to_dict(self) -> Dict:
        """Convert alert to dictionary."""
        data = asdict(self)
        data['alert_type'] = self.alert_type.value
        data['severity'] = self.severity.value
        data['timestamp'] = self.timestamp.isoformat()
        return data
    
    def to_json(self) -> str:
        """Convert alert to JSON string."""
        return json.dumps(self.to_dict(), indent=2)


class AlertManager:
    """Manages alert generation and notification."""
    
    def __init__(self, config: Dict):
        self.config = config
        self.redis_client = self._init_redis()
        self.alerts_window_hours = config.get('alerts_window_hours', 24)
        self.rate_limits = config.get('rate_limits', {})
        
    def _init_redis(self) -> redis.Redis:
        """Initialize Redis connection."""
        try:
            redis_config = self.config.get('redis', {})
            return redis.Redis(
                host=redis_config.get('host', 'localhost'),
                port=redis_config.get('port', 6379),
                db=redis_config.get('db', 0),
                password=redis_config.get('password'),
                decode_responses=False
            )
        except Exception as e:
            logger.error(f"Failed to connect to Redis: {str(e)}")
            return None
    
    def check_rate_limit(self, alert_type: AlertType) -> bool:
        """Check if alert rate limit is exceeded."""
        if not self.redis_client:
            return False
            
        key = f"alert_rate:{alert_type.value}:{datetime.now().hour}"
        current_count = self.redis_client.get(key)
        
        if current_count:
            current_count = int(current_count)
            limit = self.rate_limits.get(alert_type.value, 10)
            if current_count >= limit:
                return False
        
        return True
    
    def increment_rate_counter(self, alert_type: AlertType):
        """Increment rate counter for alert type."""
        if not self.redis_client:
            return
            
        key = f"alert_rate:{alert_type.value}:{datetime.now().hour}"
        self.redis_client.incr(key, 1)
        self.redis_client.expire(key, 3600)  # Expire in 1 hour
    
    def create_alert(
        self,
        alert_type: AlertType,
        severity: AlertSeverity,
        title: str,
        message: str,
        metadata: Dict[str, Any],
        source: str = "fraud_detection_system"
    ) -> Optional[Alert]:
        """Create and store a new alert."""
        try:
            # Check rate limit
            if not self.check_rate_limit(alert_type):
                logger.warning(f"Rate limit exceeded for alert type: {alert_type}")
                return None
            
            # Create alert
            alert_id = f"ALERT_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{len(metadata)}"
            alert = Alert(
                alert_id=alert_id,
                alert_type=alert_type,
                severity=severity,
                title=title,
                message=message,
                metadata=metadata,
                timestamp=datetime.now(),
                source=source
            )
            
            # Store alert
            self._store_alert(alert)
            
            # Send notifications
            asyncio.create_task(self._send_notifications(alert))
            
            # Increment rate counter
            self.increment_rate_counter(alert_type)
            
            logger.info(f"Alert created: {alert_id} - {title}")
            return alert
            
        except Exception as e:
            logger.error(f"Failed to create alert: {str(e)}")
            return None
    
    def _store_alert(self, alert: Alert):
        """Store alert in Redis and database."""
        try:
            # Store in Redis for fast access
            if self.redis_client:
                alert_key = f"alert:{alert.alert_id}"
                self.redis_client.setex(
                    alert_key,
                    86400,  # 24 hours TTL
                    pickle.dumps(alert)
                )
                
                # Add to alert list
                alerts_list_key = f"alerts:{datetime.now().strftime('%Y%m%d')}"
                self.redis_client.lpush(alerts_list_key, alert.alert_id)
                self.redis_client.ltrim(alerts_list_key, 0, 999)  # Keep last 1000 alerts
            
            # TODO: Store in database for persistence
            # This would involve writing to PostgreSQL
            
        except Exception as e:
            logger.error(f"Failed to store alert: {str(e)}")
    
    async def _send_notifications(self, alert: Alert):
        """Send alert notifications through configured channels."""
        notification_tasks = []
        
        # Email notification
        if self.config.get('email', {}).get('enabled', False):
            notification_tasks.append(self._send_email_notification(alert))
        
        # Slack notification
        if self.config.get('slack', {}).get('enabled', False):
            notification_tasks.append(self._send_slack_notification(alert))
        
        # Webhook notification
        if self.config.get('webhook', {}).get('enabled', False):
            notification_tasks.append(self._send_webhook_notification(alert))
        
        # SMS notification (for critical alerts)
        if alert.severity in [AlertSeverity.CRITICAL, AlertSeverity.EMERGENCY]:
            if self.config.get('sms', {}).get('enabled', False):
                notification_tasks.append(self._send_sms_notification(alert))
        
        # Execute all notification tasks
        if notification_tasks:
            results = await asyncio.gather(*notification_tasks, return_exceptions=True)
            for result in results:
                if isinstance(result, Exception):
                    logger.error(f"Notification failed: {str(result)}")
    
    async def _send_email_notification(self, alert: Alert) -> bool:
        """Send email notification."""
        try:
            email_config = self.config.get('email', {})
            
            msg = MIMEMultipart('alternative')
            msg['Subject'] = f"[{alert.severity.value}] {alert.title}"
            msg['From'] = email_config.get('from_email')
            msg['To'] = ', '.join(email_config.get('recipients', []))
            
            # Create HTML content
            html = f"""
            <html>
              <head>
                <style>
                  body {{ font-family: Arial, sans-serif; }}
                  .alert {{ border: 2px solid #f0f0f0; padding: 20px; margin: 20px; }}
                  .critical {{ border-color: #ff4444; background-color: #ffeeee; }}
                  .warning {{ border-color: #ffbb33; background-color: #ffffcc; }}
                  .info {{ border-color: #00C851; background-color: #f1fff5; }}
                  .metadata {{ background-color: #f9f9f9; padding: 10px; margin-top: 15px; }}
                  pre {{ background-color: #f5f5f5; padding: 10px; overflow-x: auto; }}
                </style>
              </head>
              <body>
                <div class="alert {alert.severity.value.lower()}">
                  <h2>🚨 {alert.title}</h2>
                  <p><strong>Type:</strong> {alert.alert_type.value}</p>
                  <p><strong>Severity:</strong> {alert.severity.value}</p>
                  <p><strong>Time:</strong> {alert.timestamp.strftime('%Y-%m-%d %H:%M:%S')}</p>
                  <p><strong>Source:</strong> {alert.source}</p>
                  <hr>
                  <p>{alert.message}</p>
                  <div class="metadata">
                    <h4>Metadata:</h4>
                    <pre>{json.dumps(alert.metadata, indent=2)}</pre>
                  </div>
                </div>
                <p><small>Alert ID: {alert.alert_id}</small></p>
              </body>
            </html>
            """
            
            msg.attach(MIMEText(html, 'html'))
            
            # Send email
            with smtplib.SMTP(email_config.get('smtp_server'), email_config.get('smtp_port')) as server:
                server.starttls()
                server.login(email_config.get('username'), email_config.get('password'))
                server.send_message(msg)
            
            logger.info(f"Email notification sent for alert: {alert.alert_id}")
            return True
            
        except Exception as e:
            logger.error(f"Failed to send email notification: {str(e)}")
            return False
    
    async def _send_slack_notification(self, alert: Alert) -> bool:
        """Send Slack notification."""
        try:
            slack_config = self.config.get('slack', {})
            webhook_url = slack_config.get('webhook_url')
            
            if not webhook_url:
                return False
            
            # Determine color based on severity
            colors = {
                AlertSeverity.EMERGENCY: "#ff0000",
                AlertSeverity.CRITICAL: "#ff4444",
                AlertSeverity.WARNING: "#ffbb33",
                AlertSeverity.INFO: "#00C851"
            }
            
            payload = {
                "attachments": [{
                    "color": colors.get(alert.severity, "#666666"),
                    "title": f"{alert.severity.value}: {alert.title}",
                    "text": alert.message,
                    "fields": [
                        {
                            "title": "Alert Type",
                            "value": alert.alert_type.value,
                            "short": True
                        },
                        {
                            "title": "Severity",
                            "value": alert.severity.value,
                            "short": True
                        },
                        {
                            "title": "Timestamp",
                            "value": alert.timestamp.strftime('%Y-%m-%d %H:%M:%S'),
                            "short": True
                        },
                        {
                            "title": "Source",
                            "value": alert.source,
                            "short": True
                        }
                    ],
                    "footer": f"Alert ID: {alert.alert_id}",
                    "ts": alert.timestamp.timestamp()
                }]
            }
            
            async with aiohttp.ClientSession() as session:
                async with session.post(webhook_url, json=payload) as response:
                    if response.status == 200:
                        logger.info(f"Slack notification sent for alert: {alert.alert_id}")
                        return True
                    else:
                        logger.error(f"Slack notification failed: {response.status}")
                        return False
                        
        except Exception as e:
            logger.error(f"Failed to send Slack notification: {str(e)}")
            return False
    
    async def _send_webhook_notification(self, alert: Alert) -> bool:
        """Send webhook notification."""
        try:
            webhook_config = self.config.get('webhook', {})
            webhook_url = webhook_config.get('url')
            
            if not webhook_url:
                return False
            
            payload = alert.to_dict()
            
            async with aiohttp.ClientSession() as session:
                async with session.post(
                    webhook_url,
                    json=payload,
                    headers={'Content-Type': 'application/json'}
                ) as response:
                    if response.status in [200, 201, 202]:
                        logger.info(f"Webhook notification sent for alert: {alert.alert_id}")
                        return True
                    else:
                        logger.error(f"Webhook notification failed: {response.status}")
                        return False
                        
        except Exception as e:
            logger.error(f"Failed to send webhook notification: {str(e)}")
            return False
    
    async def _send_sms_notification(self, alert: Alert) -> bool:
        """Send SMS notification (Twilio example)."""
        try:
            sms_config = self.config.get('sms', {})
            
            if not sms_config.get('enabled', False):
                return False
            
            # This is a placeholder for SMS integration
            # In production, integrate with Twilio, AWS SNS, etc.
            
            logger.info(f"SMS notification would be sent for alert: {alert.alert_id}")
            return True
            
        except Exception as e:
            logger.error(f"Failed to send SMS notification: {str(e)}")
            return False
    
    def get_recent_alerts(self, hours: int = 24, limit: int = 100) -> List[Alert]:
        """Get recent alerts from Redis."""
        alerts = []
        
        if not self.redis_client:
            return alerts
        
        try:
            # Get alerts from last N days
            for i in range(hours // 24 + 1):
                date_str = (datetime.now() - timedelta(days=i)).strftime('%Y%m%d')
                alerts_list_key = f"alerts:{date_str}"
                
                alert_ids = self.redis_client.lrange(alerts_list_key, 0, limit - 1)
                for alert_id_bytes in alert_ids:
                    alert_id = alert_id_bytes.decode('utf-8')
                    alert_key = f"alert:{alert_id}"
                    
                    alert_bytes = self.redis_client.get(alert_key)
                    if alert_bytes:
                        try:
                            alert = pickle.loads(alert_bytes)
                            alerts.append(alert)
                        except Exception as e:
                            logger.error(f"Failed to deserialize alert {alert_id}: {str(e)}")
            
            # Sort by timestamp (newest first)
            alerts.sort(key=lambda x: x.timestamp, reverse=True)
            
            return alerts[:limit]
            
        except Exception as e:
            logger.error(f"Failed to get recent alerts: {str(e)}")
            return []
    
    def acknowledge_alert(self, alert_id: str) -> bool:
        """Mark an alert as acknowledged."""
        try:
            if not self.redis_client:
                return False
            
            alert_key = f"alert:{alert_id}"
            alert_bytes = self.redis_client.get(alert_key)
            
            if alert_bytes:
                alert = pickle.loads(alert_bytes)
                alert.acknowledged = True
                self.redis_client.setex(alert_key, 86400, pickle.dumps(alert))
                return True
            
            return False
            
        except Exception as e:
            logger.error(f"Failed to acknowledge alert {alert_id}: {str(e)}")
            return False
    
    def resolve_alert(self, alert_id: str) -> bool:
        """Mark an alert as resolved."""
        try:
            if not self.redis_client:
                return False
            
            alert_key = f"alert:{alert_id}"
            alert_bytes = self.redis_client.get(alert_key)
            
            if alert_bytes:
                alert = pickle.loads(alert_bytes)
                alert.resolved = True
                self.redis_client.setex(alert_key, 86400, pickle.dumps(alert))
                return True
            
            return False
            
        except Exception as e:
            logger.error(f"Failed to resolve alert {alert_id}: {str(e)}")
            return False


class FraudAlertGenerator:
    """Generates fraud-specific alerts."""
    
    def __init__(self, alert_manager: AlertManager):
        self.alert_manager = alert_manager
        self.high_risk_threshold = 0.7
        self.critical_risk_threshold = 0.9
        
    def alert_high_risk_transaction(self, transaction: Dict, risk_score: float) -> Optional[Alert]:
        """Generate alert for high-risk transaction."""
        try:
            if risk_score < self.high_risk_threshold:
                return None
            
            severity = AlertSeverity.CRITICAL if risk_score >= self.critical_risk_threshold else AlertSeverity.WARNING
            
            title = f"High Risk Transaction Detected"
            message = f"Transaction {transaction.get('transaction_id')} scored {risk_score:.3f} risk"
            
            metadata = {
                "transaction_id": transaction.get('transaction_id'),
                "risk_score": risk_score,
                "amount": transaction.get('amount'),
                "customer_id": transaction.get('customer_id'),
                "merchant_id": transaction.get('merchant_id'),
                "timestamp": transaction.get('timestamp'),
                "prediction_confidence": transaction.get('confidence', 0.0)
            }
            
            return self.alert_manager.create_alert(
                alert_type=AlertType.HIGH_RISK_TRANSACTION,
                severity=severity,
                title=title,
                message=message,
                metadata=metadata,
                source="risk_scoring_engine"
            )
            
        except Exception as e:
            logger.error(f"Failed to generate high-risk alert: {str(e)}")
            return None
    
    def alert_model_performance_degradation(self, metrics: Dict) -> Optional[Alert]:
        """Generate alert for model performance degradation."""
        try:
            current_auc = metrics.get('auc', 0)
            baseline_auc = metrics.get('baseline_auc', 0.95)
            
            degradation = baseline_auc - current_auc
            if degradation < 0.02:  # Less than 2% degradation
                return None
            
            severity = AlertSeverity.CRITICAL if degradation > 0.05 else AlertSeverity.WARNING
            
            title = f"Model Performance Degradation Detected"
            message = f"AUC dropped from {baseline_auc:.3f} to {current_auc:.3f} ({degradation:.3f} degradation)"
            
            metadata = {
                "current_auc": current_auc,
                "baseline_auc": baseline_auc,
                "degradation": degradation,
                "precision": metrics.get('precision'),
                "recall": metrics.get('recall'),
                "f1_score": metrics.get('f1_score'),
                "evaluation_timestamp": datetime.now().isoformat()
            }
            
            return self.alert_manager.create_alert(
                alert_type=AlertType.MODEL_PERFORMANCE_DEGRADATION,
                severity=severity,
                title=title,
                message=message,
                metadata=metadata,
                source="model_monitoring"
            )
            
        except Exception as e:
            logger.error(f"Failed to generate performance degradation alert: {str(e)}")
            return None
    
    def alert_data_drift(self, feature: str, psi_score: float) -> Optional[Alert]:
        """Generate alert for data drift."""
        try:
            if psi_score < 0.1:  # PSI threshold
                return None
            
            severity = AlertSeverity.WARNING if psi_score < 0.2 else AlertSeverity.CRITICAL
            
            title = f"Data Drift Detected for Feature: {feature}"
            message = f"PSI score of {psi_score:.3f} indicates significant data distribution shift"
            
            metadata = {
                "feature": feature,
                "psi_score": psi_score,
                "drift_threshold": 0.1,
                "detection_timestamp": datetime.now().isoformat()
            }
            
            return self.alert_manager.create_alert(
                alert_type=AlertType.DATA_DRIFT_DETECTED,
                severity=severity,
                title=title,
                message=message,
                metadata=metadata,
                source="data_monitoring"
            )
            
        except Exception as e:
            logger.error(f"Failed to generate data drift alert: {str(e)}")
            return None
    
    def alert_high_fraud_volume(self, fraud_count: int, total_count: int, time_window: str) -> Optional[Alert]:
        """Generate alert for high fraud volume."""
        try:
            fraud_rate = fraud_count / max(total_count, 1)
            baseline_rate = 0.01  # 1% baseline fraud rate
            
            if fraud_rate < baseline_rate * 2:  # Less than 2x baseline
                return None
            
            severity = AlertSeverity.CRITICAL if fraud_rate > baseline_rate * 3 else AlertSeverity.WARNING
            
            title = f"High Fraud Volume Detected"
            message = f"Fraud rate of {fraud_rate:.2%} ({fraud_count}/{total_count}) in {time_window}"
            
            metadata = {
                "fraud_count": fraud_count,
                "total_count": total_count,
                "fraud_rate": fraud_rate,
                "baseline_rate": baseline_rate,
                "time_window": time_window,
                "detection_timestamp": datetime.now().isoformat()
            }
            
            return self.alert_manager.create_alert(
                alert_type=AlertType.HIGH_FRAUD_VOLUME,
                severity=severity,
                title=title,
                message=message,
                metadata=metadata,
                source="fraud_analytics"
            )
            
        except Exception as e:
            logger.error(f"Failed to generate fraud volume alert: {str(e)}")
            return None
    
    def alert_anomalous_pattern(self, pattern_type: str, details: Dict) -> Optional[Alert]:
        """Generate alert for anomalous patterns."""
        try:
            title = f"Anomalous Pattern Detected: {pattern_type}"
            message = f"Unusual transaction pattern identified requiring investigation"
            
            metadata = {
                "pattern_type": pattern_type,
                "pattern_details": details,
                "detection_timestamp": datetime.now().isoformat()
            }
            
            return self.alert_manager.create_alert(
                alert_type=AlertType.ANOMALOUS_PATTERN,
                severity=AlertSeverity.WARNING,
                title=title,
                message=message,
                metadata=metadata,
                source="pattern_analysis"
            )
            
        except Exception as e:
            logger.error(f"Failed to generate anomalous pattern alert: {str(e)}")
            return None


class AlertDashboard:
    """Dashboard for viewing and managing alerts."""
    
    def __init__(self, alert_manager: AlertManager):
        self.alert_manager = alert_manager
    
    def get_alert_summary(self, hours: int = 24) -> Dict:
        """Get alert summary statistics."""
        alerts = self.alert_manager.get_recent_alerts(hours=hours)
        
        summary = {
            "total_alerts": len(alerts),
            "unacknowledged_alerts": sum(1 for a in alerts if not a.acknowledged),
            "critical_alerts": sum(1 for a in alerts if a.severity == AlertSeverity.CRITICAL),
            "warning_alerts": sum(1 for a in alerts if a.severity == AlertSeverity.WARNING),
            "info_alerts": sum(1 for a in alerts if a.severity == AlertSeverity.INFO),
            "by_type": {},
            "by_severity": {},
            "recent_alerts": []
        }
        
        # Count by alert type
        for alert in alerts:
            alert_type = alert.alert_type.value
            summary["by_type"][alert_type] = summary["by_type"].get(alert_type, 0) + 1
        
        # Count by severity
        for alert in alerts:
            severity = alert.severity.value
            summary["by_severity"][severity] = summary["by_severity"].get(severity, 0) + 1
        
        # Get recent alerts (last 10)
        for alert in alerts[:10]:
            summary["recent_alerts"].append({
                "id": alert.alert_id,
                "type": alert.alert_type.value,
                "severity": alert.severity.value,
                "title": alert.title,
                "timestamp": alert.timestamp.isoformat(),
                "acknowledged": alert.acknowledged,
                "resolved": alert.resolved
            })
        
        return summary
    
    def export_alerts(self, hours: int = 24, format: str = "json") -> str:
        """Export alerts in specified format."""
        alerts = self.alert_manager.get_recent_alerts(hours=hours)
        
        if format == "json":
            return json.dumps([alert.to_dict() for alert in alerts], indent=2)
        elif format == "csv":
            # Convert to DataFrame and then CSV
            data = [alert.to_dict() for alert in alerts]
            df = pd.DataFrame(data)
            return df.to_csv(index=False)
        else:
            raise ValueError(f"Unsupported format: {format}")