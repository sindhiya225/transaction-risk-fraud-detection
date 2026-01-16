"""
Risk scoring and decision engine for transactions.
"""
import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple, Any, Union
import logging
from datetime import datetime, timedelta
import json
from dataclasses import dataclass, asdict
from enum import Enum
import warnings
warnings.filterwarnings('ignore')

from .predictor import RiskPredictor
from ..evaluation.metrics import ModelEvaluator
from ..monitoring.alerts import AlertManager, AlertType, AlertSeverity

logger = logging.getLogger(__name__)


class RiskLevel(Enum):
    """Risk levels for transactions."""
    LOW = "low"          # 0.0 - 0.3
    MEDIUM = "medium"    # 0.3 - 0.7
    HIGH = "high"        # 0.7 - 0.9
    CRITICAL = "critical"  # 0.9 - 1.0


class ActionType(Enum):
    """Recommended actions based on risk."""
    ALLOW = "allow"
    MONITOR = "monitor"
    REVIEW = "review"
    BLOCK = "block"
    INVESTIGATE = "investigate"


@dataclass
class RiskDecision:
    """Risk assessment decision."""
    transaction_id: str
    risk_score: float
    risk_level: RiskLevel
    prediction: int
    confidence: float
    recommended_action: ActionType
    risk_factors: List[str]
    feature_contributions: List[Dict[str, Any]]
    timestamp: datetime
    model_version: str
    metadata: Dict[str, Any]
    
    def to_dict(self) -> Dict:
        """Convert to dictionary."""
        data = asdict(self)
        data['risk_level'] = self.risk_level.value
        data['recommended_action'] = self.recommended_action.value
        data['timestamp'] = self.timestamp.isoformat()
        return data


class RiskScorer:
    """Comprehensive risk scoring engine with decision logic."""
    
    def __init__(self, config: Dict):
        self.config = config
        self.predictor = RiskPredictor(config.get('predictor', {}))
        self.alert_manager = AlertManager(config.get('alerting', {}))
        
        # Risk thresholds
        self.risk_thresholds = config.get('risk_thresholds', {
            'low': 0.3,
            'medium': 0.7,
            'high': 0.9
        })
        
        # Action thresholds
        self.action_thresholds = config.get('action_thresholds', {
            'allow': 0.3,
            'monitor': 0.7,
            'review': 0.9
        })
        
        # Business rules
        self.business_rules = config.get('business_rules', {})
        
        # Customer risk profiles
        self.customer_risk_profiles = {}
        
        # Transaction history
        self.transaction_history = {}
        
        logger.info("Risk Scorer initialized")
    
    def assess_risk(self, transaction: Dict) -> RiskDecision:
        """Assess risk for a transaction with detailed decision."""
        try:
            # Get prediction from model
            prediction_result = self.predictor.predict_with_explanation(transaction)
            
            # Calculate risk score (can be adjusted by rules)
            risk_score = self._adjust_risk_score(
                prediction_result['risk_score'],
                transaction
            )
            
            # Determine risk level
            risk_level = self._determine_risk_level(risk_score)
            
            # Determine recommended action
            recommended_action = self._determine_action(
                risk_score,
                risk_level,
                transaction
            )
            
            # Extract risk factors
            risk_factors = self._extract_risk_factors(
                prediction_result,
                transaction
            )
            
            # Apply business rules
            final_action = self._apply_business_rules(
                recommended_action,
                transaction,
                risk_score
            )
            
            # Create risk decision
            decision = RiskDecision(
                transaction_id=transaction.get('transaction_id', 'unknown'),
                risk_score=float(risk_score),
                risk_level=risk_level,
                prediction=prediction_result['prediction'],
                confidence=prediction_result['confidence'],
                recommended_action=final_action,
                risk_factors=risk_factors,
                feature_contributions=prediction_result.get('feature_contributions', []),
                timestamp=datetime.now(),
                model_version=prediction_result.get('model_version', 'unknown'),
                metadata={
                    'original_risk_score': prediction_result['risk_score'],
                    'adjustment_applied': risk_score != prediction_result['risk_score'],
                    'customer_id': transaction.get('customer_id'),
                    'amount': transaction.get('amount'),
                    'merchant_id': transaction.get('merchant_id')
                }
            )
            
            # Update customer risk profile
            self._update_customer_profile(transaction, decision)
            
            # Update transaction history
            self._update_transaction_history(transaction, decision)
            
            # Generate alerts if needed
            self._generate_alerts(decision, transaction)
            
            logger.info(f"Risk assessment completed: {decision.transaction_id} - "
                       f"{risk_level.value} ({risk_score:.3f}) - {final_action.value}")
            
            return decision
            
        except Exception as e:
            logger.error(f"Risk assessment failed: {str(e)}")
            raise
    
    def _adjust_risk_score(self, base_score: float, transaction: Dict) -> float:
        """Adjust risk score based on business rules and context."""
        adjusted_score = base_score
        
        # 1. Customer history adjustment
        customer_id = transaction.get('customer_id')
        if customer_id in self.customer_risk_profiles:
            customer_profile = self.customer_risk_profiles[customer_id]
            
            # Reduce risk for trusted customers
            if customer_profile.get('trust_score', 0) > 0.8:
                adjusted_score *= 0.8  # 20% reduction
            # Increase risk for high-risk customers
            elif customer_profile.get('risk_score', 0) > 0.7:
                adjusted_score *= 1.2  # 20% increase
        
        # 2. Amount-based adjustment
        amount = transaction.get('amount', 0)
        amount_threshold = self.business_rules.get('high_amount_threshold', 1000)
        
        if amount > amount_threshold:
            # Increase risk for high amounts
            amount_multiplier = min(1.5, 1.0 + (amount / amount_threshold - 1) * 0.1)
            adjusted_score *= amount_multiplier
        
        # 3. Time-based adjustment
        timestamp = transaction.get('timestamp')
        if timestamp:
            try:
                trans_time = pd.to_datetime(timestamp)
                hour = trans_time.hour
                
                # Increase risk for unusual hours
                if hour < 6 or hour > 22:  # Late night/early morning
                    adjusted_score *= 1.1  # 10% increase
                
                # Reduce risk for business hours
                if 9 <= hour <= 17:  # Business hours
                    adjusted_score *= 0.95  # 5% reduction
            except:
                pass
        
        # 4. Location-based adjustment
        location = transaction.get('location')
        customer_usual_location = transaction.get('customer_usual_location')
        
        if location and customer_usual_location and location != customer_usual_location:
            adjusted_score *= 1.15  # 15% increase for unusual location
        
        # 5. Velocity-based adjustment
        customer_id = transaction.get('customer_id')
        if customer_id in self.transaction_history:
            recent_txs = self.transaction_history[customer_id]
            if len(recent_txs) >= 3:
                # Check for rapid transactions
                time_diffs = []
                for i in range(1, min(4, len(recent_txs))):
                    time_diffs.append(
                        (recent_txs[i]['timestamp'] - recent_txs[i-1]['timestamp']).total_seconds()
                    )
                
                avg_time_diff = np.mean(time_diffs) if time_diffs else 3600
                if avg_time_diff < 300:  # Less than 5 minutes between transactions
                    adjusted_score *= 1.25  # 25% increase
        
        # Clip to [0, 1] range
        adjusted_score = max(0, min(1, adjusted_score))
        
        return adjusted_score
    
    def _determine_risk_level(self, risk_score: float) -> RiskLevel:
        """Determine risk level based on score."""
        if risk_score < self.risk_thresholds['low']:
            return RiskLevel.LOW
        elif risk_score < self.risk_thresholds['medium']:
            return RiskLevel.MEDIUM
        elif risk_score < self.risk_thresholds['high']:
            return RiskLevel.HIGH
        else:
            return RiskLevel.CRITICAL
    
    def _determine_action(
        self,
        risk_score: float,
        risk_level: RiskLevel,
        transaction: Dict
    ) -> ActionType:
        """Determine recommended action."""
        amount = transaction.get('amount', 0)
        
        # Base action on risk score
        if risk_score < self.action_thresholds['allow']:
            base_action = ActionType.ALLOW
        elif risk_score < self.action_thresholds['monitor']:
            base_action = ActionType.MONITOR
        elif risk_score < self.action_thresholds['review']:
            base_action = ActionType.REVIEW
        else:
            base_action = ActionType.BLOCK
        
        # Adjust based on amount
        high_amount_threshold = self.business_rules.get('high_amount_action_threshold', 5000)
        
        if amount > high_amount_threshold:
            # Escalate action for high amounts
            if base_action == ActionType.ALLOW:
                base_action = ActionType.MONITOR
            elif base_action == ActionType.MONITOR:
                base_action = ActionType.REVIEW
            elif base_action == ActionType.REVIEW:
                base_action = ActionType.BLOCK
        
        # Adjust based on customer trust
        customer_id = transaction.get('customer_id')
        if customer_id in self.customer_risk_profiles:
            customer_profile = self.customer_risk_profiles[customer_id]
            
            # De-escalate for trusted customers
            if customer_profile.get('trust_score', 0) > 0.9:
                if base_action == ActionType.BLOCK:
                    base_action = ActionType.REVIEW
                elif base_action == ActionType.REVIEW:
                    base_action = ActionType.MONITOR
        
        return base_action
    
    def _extract_risk_factors(
        self,
        prediction_result: Dict,
        transaction: Dict
    ) -> List[str]:
        """Extract risk factors from prediction and transaction."""
        risk_factors = []
        
        # Get factors from model explanation
        if 'risk_factors' in prediction_result:
            risk_factors.extend(prediction_result['risk_factors'])
        
        # Add transaction-specific factors
        amount = transaction.get('amount', 0)
        if amount > self.business_rules.get('high_amount_threshold', 1000):
            risk_factors.append(f"High amount (${amount:,.2f})")
        
        # Check for unusual time
        timestamp = transaction.get('timestamp')
        if timestamp:
            try:
                trans_time = pd.to_datetime(timestamp)
                hour = trans_time.hour
                if hour < 6 or hour > 22:
                    risk_factors.append(f"Unusual time ({hour:02d}:00)")
            except:
                pass
        
        # Check for unusual location
        location = transaction.get('location')
        customer_usual_location = transaction.get('customer_usual_location')
        if location and customer_usual_location and location != customer_usual_location:
            risk_factors.append(f"Unusual location ({location} vs usual {customer_usual_location})")
        
        # Check for rapid transactions
        customer_id = transaction.get('customer_id')
        if customer_id in self.transaction_history:
            recent_txs = self.transaction_history[customer_id]
            if len(recent_txs) >= 3:
                time_diffs = []
                for i in range(1, min(4, len(recent_txs))):
                    time_diffs.append(
                        (recent_txs[i]['timestamp'] - recent_txs[i-1]['timestamp']).total_seconds()
                    )
                
                avg_time_diff = np.mean(time_diffs) if time_diffs else 3600
                if avg_time_diff < 300:  # Less than 5 minutes
                    risk_factors.append("Rapid transaction sequence")
        
        # Deduplicate and limit
        risk_factors = list(dict.fromkeys(risk_factors))[:5]  # Top 5 factors
        
        return risk_factors
    
    def _apply_business_rules(
        self,
        action: ActionType,
        transaction: Dict,
        risk_score: float
    ) -> ActionType:
        """Apply business rules to finalize action."""
        final_action = action
        
        # Rule 1: Always block extremely high risk
        if risk_score > 0.98:
            return ActionType.BLOCK
        
        # Rule 2: Special handling for VIP customers
        customer_id = transaction.get('customer_id')
        if customer_id in self.customer_risk_profiles:
            if self.customer_risk_profiles[customer_id].get('is_vip', False):
                if final_action == ActionType.BLOCK:
                    final_action = ActionType.REVIEW
        
        # Rule 3: Whitelisted merchants
        merchant_id = transaction.get('merchant_id')
        whitelisted_merchants = self.business_rules.get('whitelisted_merchants', [])
        if merchant_id in whitelisted_merchants:
            if final_action in [ActionType.BLOCK, ActionType.REVIEW]:
                final_action = ActionType.MONITOR
        
        # Rule 4: Blacklisted merchants
        blacklisted_merchants = self.business_rules.get('blacklisted_merchants', [])
        if merchant_id in blacklisted_merchants:
            if final_action != ActionType.BLOCK:
                final_action = ActionType.BLOCK
        
        # Rule 5: Country restrictions
        location = transaction.get('location')
        restricted_countries = self.business_rules.get('restricted_countries', [])
        if location in restricted_countries:
            if final_action != ActionType.BLOCK:
                final_action = ActionType.BLOCK
        
        return final_action
    
    def _update_customer_profile(self, transaction: Dict, decision: RiskDecision):
        """Update customer risk profile."""
        customer_id = transaction.get('customer_id')
        if not customer_id:
            return
        
        if customer_id not in self.customer_risk_profiles:
            self.customer_risk_profiles[customer_id] = {
                'total_transactions': 0,
                'fraud_transactions': 0,
                'total_amount': 0,
                'avg_risk_score': 0,
                'last_transaction': None,
                'trust_score': 0.5,  # Start with neutral trust
                'risk_score': 0.5,   # Start with neutral risk
                'is_vip': False,
                'created_at': datetime.now()
            }
        
        profile = self.customer_risk_profiles[customer_id]
        
        # Update counters
        profile['total_transactions'] += 1
        profile['fraud_transactions'] += decision.prediction
        profile['total_amount'] += transaction.get('amount', 0)
        profile['last_transaction'] = datetime.now()
        
        # Update average risk score (moving average)
        alpha = 0.1  # Learning rate
        profile['avg_risk_score'] = (1 - alpha) * profile['avg_risk_score'] + alpha * decision.risk_score
        
        # Update trust score
        fraud_rate = profile['fraud_transactions'] / profile['total_transactions']
        profile['trust_score'] = 1 - fraud_rate
        
        # Update customer risk score
        profile['risk_score'] = profile['avg_risk_score']
        
        # Check for VIP status (simplified)
        if profile['total_transactions'] > 100 and profile['trust_score'] > 0.95:
            profile['is_vip'] = True
        
        # Clean up old profiles
        self._cleanup_customer_profiles()
    
    def _update_transaction_history(self, transaction: Dict, decision: RiskDecision):
        """Update transaction history."""
        customer_id = transaction.get('customer_id')
        if not customer_id:
            return
        
        if customer_id not in self.transaction_history:
            self.transaction_history[customer_id] = []
        
        history_entry = {
            'transaction_id': transaction.get('transaction_id'),
            'timestamp': datetime.now(),
            'amount': transaction.get('amount', 0),
            'risk_score': decision.risk_score,
            'risk_level': decision.risk_level.value,
            'action': decision.recommended_action.value
        }
        
        self.transaction_history[customer_id].append(history_entry)
        
        # Keep only recent transactions (last 24 hours)
        cutoff_time = datetime.now() - timedelta(hours=24)
        self.transaction_history[customer_id] = [
            tx for tx in self.transaction_history[customer_id]
            if tx['timestamp'] > cutoff_time
        ]
        
        # Limit to 100 transactions per customer
        self.transaction_history[customer_id] = self.transaction_history[customer_id][-100:]
    
    def _cleanup_customer_profiles(self, max_age_days: int = 90):
        """Clean up old customer profiles."""
        cutoff_time = datetime.now() - timedelta(days=max_age_days)
        
        customers_to_remove = []
        for customer_id, profile in self.customer_risk_profiles.items():
            last_activity = profile.get('last_transaction') or profile.get('created_at')
            if last_activity and last_activity < cutoff_time:
                customers_to_remove.append(customer_id)
        
        for customer_id in customers_to_remove:
            del self.customer_risk_profiles[customer_id]
            if customer_id in self.transaction_history:
                del self.transaction_history[customer_id]
        
        if customers_to_remove:
            logger.debug(f"Cleaned up {len(customers_to_remove)} old customer profiles")
    
    def _generate_alerts(self, decision: RiskDecision, transaction: Dict):
        """Generate alerts based on risk decision."""
        try:
            # High risk alert
            if decision.risk_level in [RiskLevel.HIGH, RiskLevel.CRITICAL]:
                self.alert_manager.create_alert(
                    alert_type=AlertType.HIGH_RISK_TRANSACTION,
                    severity=AlertSeverity.CRITICAL if decision.risk_level == RiskLevel.CRITICAL else AlertSeverity.WARNING,
                    title=f"High Risk Transaction: {decision.transaction_id}",
                    message=f"Transaction scored {decision.risk_score:.3f} risk ({decision.risk_level.value})",
                    metadata={
                        'transaction_id': decision.transaction_id,
                        'risk_score': decision.risk_score,
                        'risk_level': decision.risk_level.value,
                        'recommended_action': decision.recommended_action.value,
                        'customer_id': transaction.get('customer_id'),
                        'amount': transaction.get('amount'),
                        'risk_factors': decision.risk_factors
                    },
                    source="risk_scorer"
                )
            
            # Block action alert
            if decision.recommended_action == ActionType.BLOCK:
                self.alert_manager.create_alert(
                    alert_type=AlertType.HIGH_RISK_TRANSACTION,
                    severity=AlertSeverity.CRITICAL,
                    title=f"Transaction Blocked: {decision.transaction_id}",
                    message=f"Transaction blocked due to high risk ({decision.risk_score:.3f})",
                    metadata=decision.to_dict(),
                    source="risk_scorer"
                )
            
        except Exception as e:
            logger.error(f"Failed to generate alerts: {str(e)}")
    
    def assess_batch(self, transactions: List[Dict]) -> List[RiskDecision]:
        """Assess risk for a batch of transactions."""
        decisions = []
        
        for transaction in transactions:
            try:
                decision = self.assess_risk(transaction)
                decisions.append(decision)
            except Exception as e:
                logger.error(f"Failed to assess transaction {transaction.get('transaction_id', 'unknown')}: {str(e)}")
        
        # Generate batch summary
        if decisions:
            self._generate_batch_summary(decisions)
        
        return decisions
    
    def _generate_batch_summary(self, decisions: List[RiskDecision]):
        """Generate summary for a batch of decisions."""
        try:
            risk_scores = [d.risk_score for d in decisions]
            risk_levels = [d.risk_level for d in decisions]
            actions = [d.recommended_action for d in decisions]
            
            summary = {
                'batch_size': len(decisions),
                'avg_risk_score': np.mean(risk_scores),
                'std_risk_score': np.std(risk_scores),
                'risk_level_distribution': {
                    'low': sum(1 for r in risk_levels if r == RiskLevel.LOW),
                    'medium': sum(1 for r in risk_levels if r == RiskLevel.MEDIUM),
                    'high': sum(1 for r in risk_levels if r == RiskLevel.HIGH),
                    'critical': sum(1 for r in risk_levels if r == RiskLevel.CRITICAL)
                },
                'action_distribution': {
                    'allow': sum(1 for a in actions if a == ActionType.ALLOW),
                    'monitor': sum(1 for a in actions if a == ActionType.MONITOR),
                    'review': sum(1 for a in actions if a == ActionType.REVIEW),
                    'block': sum(1 for a in actions if a == ActionType.BLOCK),
                    'investigate': sum(1 for a in actions if a == ActionType.INVESTIGATE)
                },
                'high_risk_count': sum(1 for r in risk_scores if r >= 0.7),
                'blocked_count': sum(1 for a in actions if a == ActionType.BLOCK),
                'timestamp': datetime.now().isoformat()
            }
            
            # Store summary
            self.last_batch_summary = summary
            
            logger.info(f"Batch processed: {summary}")
            
        except Exception as e:
            logger.error(f"Failed to generate batch summary: {str(e)}")
    
    def get_customer_profile(self, customer_id: str) -> Optional[Dict]:
        """Get risk profile for a customer."""
        return self.customer_risk_profiles.get(customer_id)
    
    def get_customer_history(self, customer_id: str) -> List[Dict]:
        """Get transaction history for a customer."""
        return self.transaction_history.get(customer_id, [])
    
    def update_business_rules(self, new_rules: Dict):
        """Update business rules."""
        self.business_rules.update(new_rules)
        logger.info(f"Business rules updated: {new_rules}")
    
    def get_risk_statistics(self) -> Dict:
        """Get risk scoring statistics."""
        total_customers = len(self.customer_risk_profiles)
        total_transactions = sum(p['total_transactions'] for p in self.customer_risk_profiles.values())
        
        avg_trust_score = np.mean([p['trust_score'] for p in self.customer_risk_profiles.values()]) if total_customers > 0 else 0
        avg_risk_score = np.mean([p['risk_score'] for p in self.customer_risk_profiles.values()]) if total_customers > 0 else 0
        
        return {
            'total_customers': total_customers,
            'total_transactions': total_transactions,
            'avg_trust_score': float(avg_trust_score),
            'avg_customer_risk_score': float(avg_risk_score),
            'vip_customers': sum(1 for p in self.customer_risk_profiles.values() if p.get('is_vip', False)),
            'high_risk_customers': sum(1 for p in self.customer_risk_profiles.values() if p.get('risk_score', 0) > 0.7),
            'timestamp': datetime.now().isoformat()
        }
    
    def export_decisions(self, decisions: List[RiskDecision], format: str = 'json') -> str:
        """Export decisions in specified format."""
        decisions_dict = [d.to_dict() for d in decisions]
        
        if format == 'json':
            return json.dumps(decisions_dict, indent=2)
        elif format == 'csv':
            import pandas as pd
            df = pd.DataFrame(decisions_dict)
            return df.to_csv(index=False)
        else:
            raise ValueError(f"Unsupported format: {format}")


class AdaptiveRiskScorer(RiskScorer):
    """Risk scorer that adapts thresholds based on performance."""
    
    def __init__(self, config: Dict):
        super().__init__(config)
        self.performance_history = []
        self.adaptive_thresholds = self.risk_thresholds.copy()
        self.learning_rate = config.get('learning_rate', 0.1)
        self.min_samples = config.get('min_samples', 1000)
    
    def update_thresholds(self, actual_labels: pd.Series, predictions: pd.Series):
        """Update thresholds based on actual performance."""
        if len(actual_labels) < self.min_samples:
            logger.warning(f"Insufficient samples for threshold update: {len(actual_labels)} < {self.min_samples}")
            return
        
        from ..evaluation.metrics import ModelEvaluator
        
        # Calculate current metrics
        evaluator = ModelEvaluator(self.config.get('evaluation', {}))
        
        # Convert predictions to probabilities if needed
        if predictions.dtype == 'int' or predictions.dtype == 'bool':
            # Assuming binary predictions, create dummy probabilities
            predictions_proba = predictions.astype(float)
        else:
            predictions_proba = predictions
        
        metrics = evaluator.calculate_all_metrics(actual_labels, predictions_proba)
        
        # Store performance
        self.performance_history.append({
            'timestamp': datetime.now().isoformat(),
            'sample_size': len(actual_labels),
            'metrics': metrics,
            'thresholds': self.adaptive_thresholds.copy()
        })
        
        # Adjust thresholds based on precision-recall tradeoff
        current_precision = metrics.get('precision', 0.5)
        current_recall = metrics.get('recall', 0.5)
        
        target_precision = self.config.get('target_precision', 0.9)
        target_recall = self.config.get('target_recall', 0.8)
        
        # Adjust thresholds
        if current_precision < target_precision:
            # Increase threshold to improve precision
            self.adaptive_thresholds['medium'] *= 1.05
            self.adaptive_thresholds['high'] *= 1.05
        elif current_recall < target_recall:
            # Decrease threshold to improve recall
            self.adaptive_thresholds['medium'] *= 0.95
            self.adaptive_thresholds['high'] *= 0.95
        
        # Ensure thresholds are within bounds
        self.adaptive_thresholds['low'] = max(0.1, min(0.4, self.adaptive_thresholds['low']))
        self.adaptive_thresholds['medium'] = max(0.3, min(0.8, self.adaptive_thresholds['medium']))
        self.adaptive_thresholds['high'] = max(0.6, min(0.95, self.adaptive_thresholds['high']))
        
        logger.info(f"Thresholds updated: {self.adaptive_thresholds}")
    
    def _determine_risk_level(self, risk_score: float) -> RiskLevel:
        """Use adaptive thresholds for risk level determination."""
        if risk_score < self.adaptive_thresholds['low']:
            return RiskLevel.LOW
        elif risk_score < self.adaptive_thresholds['medium']:
            return RiskLevel.MEDIUM
        elif risk_score < self.adaptive_thresholds['high']:
            return RiskLevel.HIGH
        else:
            return RiskLevel.CRITICAL


# Factory function
def create_risk_scorer(config: Dict = None, adaptive: bool = False) -> RiskScorer:
    """Create a risk scorer instance."""
    if config is None:
        config = {
            'predictor': {},
            'alerting': {},
            'risk_thresholds': {
                'low': 0.3,
                'medium': 0.7,
                'high': 0.9
            },
            'action_thresholds': {
                'allow': 0.3,
                'monitor': 0.7,
                'review': 0.9
            },
            'business_rules': {
                'high_amount_threshold': 1000,
                'high_amount_action_threshold': 5000,
                'whitelisted_merchants': [],
                'blacklisted_merchants': [],
                'restricted_countries': []
            }
        }
    
    if adaptive:
        config['learning_rate'] = 0.1
        config['min_samples'] = 1000
        config['target_precision'] = 0.9
        config['target_recall'] = 0.8
        return AdaptiveRiskScorer(config)
    else:
        return RiskScorer(config)