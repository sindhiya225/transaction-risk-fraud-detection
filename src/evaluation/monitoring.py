"""
Model monitoring and drift detection.
"""
import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple, Any, Union
import logging
from datetime import datetime, timedelta
from scipy import stats
import warnings
warnings.filterwarnings('ignore')

from sklearn.metrics import accuracy_score, roc_auc_score
import matplotlib.pyplot as plt
import seaborn as sns
import json
import pickle
from dataclasses import dataclass
from enum import Enum

logger = logging.getLogger(__name__)


class DriftType(Enum):
    """Types of data drift."""
    NO_DRIFT = "no_drift"
    FEATURE_DRIFT = "feature_drift"
    CONCEPT_DRIFT = "concept_drift"
    COVARIATE_SHIFT = "covariate_shift"
    PRIOR_SHIFT = "prior_shift"


class AlertLevel(Enum):
    """Alert levels for monitoring."""
    INFO = "info"
    WARNING = "warning"
    CRITICAL = "critical"


@dataclass
class DriftAlert:
    """Drift detection alert."""
    alert_id: str
    drift_type: DriftType
    alert_level: AlertLevel
    feature: Optional[str]
    metric: str
    value: float
    threshold: float
    timestamp: datetime
    details: Dict[str, Any]


class DataDriftDetector:
    """Detects data drift in features and predictions."""
    
    def __init__(self, config: Dict):
        self.config = config
        self.reference_data = None
        self.feature_stats = {}
        self.drift_history = []
        self.drift_alerts = []
        
    def set_reference_data(self, data: pd.DataFrame):
        """Set reference data for drift detection."""
        self.reference_data = data.copy()
        self._calculate_reference_stats(data)
        logger.info(f"Reference data set with {len(data)} samples")
    
    def _calculate_reference_stats(self, data: pd.DataFrame):
        """Calculate statistics for reference data."""
        for column in data.columns:
            if data[column].dtype in ['float64', 'int64']:
                self.feature_stats[column] = {
                    'mean': float(data[column].mean()),
                    'std': float(data[column].std()),
                    'min': float(data[column].min()),
                    'max': float(data[column].max()),
                    'percentiles': {
                        'p10': float(data[column].quantile(0.10)),
                        'p25': float(data[column].quantile(0.25)),
                        'p50': float(data[column].quantile(0.50)),
                        'p75': float(data[column].quantile(0.75)),
                        'p90': float(data[column].quantile(0.90))
                    }
                }
            else:
                # For categorical features
                value_counts = data[column].value_counts(normalize=True)
                self.feature_stats[column] = {
                    'value_distribution': value_counts.to_dict(),
                    'unique_count': int(data[column].nunique())
                }
    
    def detect_drift(
        self,
        current_data: pd.DataFrame,
        features: Optional[List[str]] = None
    ) -> Dict[str, Any]:
        """Detect drift between reference and current data."""
        logger.info("Detecting data drift")
        
        if self.reference_data is None:
            raise ValueError("Reference data not set. Call set_reference_data() first.")
        
        if features is None:
            features = [col for col in current_data.columns if col in self.reference_data.columns]
        
        drift_results = {
            'timestamp': datetime.now().isoformat(),
            'total_features_checked': len(features),
            'features_with_drift': [],
            'overall_drift_score': 0,
            'drift_type': DriftType.NO_DRIFT.value,
            'alerts': []
        }
        
        drift_scores = []
        
        for feature in features:
            if feature not in self.reference_data.columns:
                logger.warning(f"Feature {feature} not in reference data, skipping")
                continue
            
            ref_feature = self.reference_data[feature]
            curr_feature = current_data[feature]
            
            # Skip if too many missing values
            if curr_feature.isnull().mean() > 0.5:
                logger.warning(f"Feature {feature} has >50% missing values, skipping")
                continue
            
            # Detect drift based on feature type
            if ref_feature.dtype in ['float64', 'int64']:
                feature_drift = self._detect_numerical_drift(feature, ref_feature, curr_feature)
            else:
                feature_drift = self._detect_categorical_drift(feature, ref_feature, curr_feature)
            
            if feature_drift['has_drift']:
                drift_results['features_with_drift'].append(feature)
                drift_scores.append(feature_drift['drift_score'])
                
                # Create alert if drift is significant
                if feature_drift['drift_score'] > self.config.get('psi_threshold', 0.2):
                    alert = self._create_drift_alert(feature, feature_drift)
                    drift_results['alerts'].append(alert)
                    self.drift_alerts.append(alert)
            
            drift_results[feature] = feature_drift
        
        # Calculate overall drift
        if drift_scores:
            drift_results['overall_drift_score'] = float(np.mean(drift_scores))
            drift_results['drift_type'] = self._determine_drift_type(drift_results)
        
        # Store in history
        self.drift_history.append(drift_results)
        
        logger.info(f"Drift detection completed. {len(drift_results['features_with_drift'])} features with drift")
        return drift_results
    
    def _detect_numerical_drift(
        self,
        feature: str,
        ref_data: pd.Series,
        curr_data: pd.Series
    ) -> Dict[str, Any]:
        """Detect drift for numerical features."""
        results = {
            'feature': feature,
            'feature_type': 'numerical',
            'has_drift': False,
            'drift_score': 0,
            'tests': {}
        }
        
        # 1. Population Stability Index (PSI)
        psi_score = self._calculate_psi(ref_data, curr_data)
        results['tests']['psi'] = {
            'score': float(psi_score),
            'threshold': self.config.get('psi_threshold', 0.1),
            'has_drift': psi_score > self.config.get('psi_threshold', 0.1)
        }
        
        # 2. Kolmogorov-Smirnov test
        ks_stat, ks_pvalue = stats.ks_2samp(ref_data.dropna(), curr_data.dropna())
        results['tests']['ks_test'] = {
            'statistic': float(ks_stat),
            'p_value': float(ks_pvalue),
            'has_drift': ks_pvalue < 0.05
        }
        
        # 3. Wasserstein Distance (Earth Mover's Distance)
        wasserstein_dist = stats.wasserstein_distance(
            ref_data.dropna(), curr_data.dropna()
        )
        results['tests']['wasserstein'] = {
            'distance': float(wasserstein_dist),
            'threshold': self.config.get('wasserstein_threshold', 0.1),
            'has_drift': wasserstein_dist > self.config.get('wasserstein_threshold', 0.1)
        }
        
        # 4. Mean and variance comparison
        ref_mean, ref_std = ref_data.mean(), ref_data.std()
        curr_mean, curr_std = curr_data.mean(), curr_data.std()
        
        mean_ratio = abs(curr_mean - ref_mean) / max(abs(ref_mean), 1e-10)
        std_ratio = abs(curr_std - ref_std) / max(ref_std, 1e-10)
        
        results['tests']['distribution_stats'] = {
            'reference_mean': float(ref_mean),
            'current_mean': float(curr_mean),
            'reference_std': float(ref_std),
            'current_std': float(curr_std),
            'mean_change_ratio': float(mean_ratio),
            'std_change_ratio': float(std_ratio),
            'has_drift': mean_ratio > 0.1 or std_ratio > 0.2
        }
        
        # Determine overall drift
        drift_detected = any(test['has_drift'] for test in results['tests'].values())
        results['has_drift'] = drift_detected
        results['drift_score'] = float(psi_score)  # Use PSI as overall score
        
        return results
    
    def _detect_categorical_drift(
        self,
        feature: str,
        ref_data: pd.Series,
        curr_data: pd.Series
    ) -> Dict[str, Any]:
        """Detect drift for categorical features."""
        results = {
            'feature': feature,
            'feature_type': 'categorical',
            'has_drift': False,
            'drift_score': 0,
            'tests': {}
        }
        
        # Calculate value distributions
        ref_dist = ref_data.value_counts(normalize=True).sort_index()
        curr_dist = curr_data.value_counts(normalize=True).sort_index()
        
        # Align distributions (add missing categories with zero probability)
        all_categories = set(ref_dist.index) | set(curr_dist.index)
        ref_dist_aligned = pd.Series(0, index=list(all_categories))
        curr_dist_aligned = pd.Series(0, index=list(all_categories))
        
        ref_dist_aligned[ref_dist.index] = ref_dist.values
        curr_dist_aligned[curr_dist.index] = curr_dist.values
        
        # 1. Population Stability Index (PSI) for categorical
        psi_score = self._calculate_categorical_psi(ref_dist_aligned, curr_dist_aligned)
        results['tests']['psi'] = {
            'score': float(psi_score),
            'threshold': self.config.get('psi_threshold', 0.1),
            'has_drift': psi_score > self.config.get('psi_threshold', 0.1)
        }
        
        # 2. Chi-square test
        # Create contingency table
        ref_counts = ref_data.value_counts()
        curr_counts = curr_data.value_counts()
        
        # Align counts
        all_cats = list(set(ref_counts.index) | set(curr_counts.index))
        contingency = pd.DataFrame({
            'reference': [ref_counts.get(cat, 0) for cat in all_cats],
            'current': [curr_counts.get(cat, 0) for cat in all_cats]
        }, index=all_cats)
        
        chi2, p_value, _, _ = stats.chi2_contingency(contingency.T)
        results['tests']['chi_square'] = {
            'statistic': float(chi2),
            'p_value': float(p_value),
            'has_drift': p_value < 0.05
        }
        
        # 3. Jenson-Shannon Divergence
        js_divergence = self._calculate_js_divergence(ref_dist_aligned, curr_dist_aligned)
        results['tests']['js_divergence'] = {
            'divergence': float(js_divergence),
            'threshold': self.config.get('js_threshold', 0.1),
            'has_drift': js_divergence > self.config.get('js_threshold', 0.1)
        }
        
        # 4. Category statistics
        new_categories = set(curr_data.unique()) - set(ref_data.unique())
        missing_categories = set(ref_data.unique()) - set(curr_data.unique())
        
        results['tests']['category_changes'] = {
            'new_categories': list(new_categories),
            'missing_categories': list(missing_categories),
            'new_category_count': len(new_categories),
            'missing_category_count': len(missing_categories),
            'has_drift': len(new_categories) > 0 or len(missing_categories) > 0
        }
        
        # Determine overall drift
        drift_detected = any(test['has_drift'] for test in results['tests'].values())
        results['has_drift'] = drift_detected
        results['drift_score'] = float(psi_score)
        
        return results
    
    def _calculate_psi(self, ref_data: pd.Series, curr_data: pd.Series, n_bins: int = 10) -> float:
        """Calculate Population Stability Index."""
        # Create bins based on reference data
        min_val = min(ref_data.min(), curr_data.min())
        max_val = max(ref_data.max(), curr_data.max())
        
        # Handle edge case where min == max
        if min_val == max_val:
            return 0.0
        
        bins = np.linspace(min_val, max_val, n_bins + 1)
        
        # Calculate histograms
        ref_hist, _ = np.histogram(ref_data, bins=bins)
        curr_hist, _ = np.histogram(curr_data, bins=bins)
        
        # Convert to probabilities
        ref_probs = ref_hist / len(ref_data)
        curr_probs = curr_hist / len(curr_data)
        
        # Calculate PSI
        psi = 0
        for i in range(len(ref_probs)):
            if ref_probs[i] > 0 and curr_probs[i] > 0:
                psi += (curr_probs[i] - ref_probs[i]) * np.log(curr_probs[i] / ref_probs[i])
            elif ref_probs[i] > 0:
                psi += ref_probs[i] * np.log(1 / 1e-10)  # Small epsilon
            
        return psi
    
    def _calculate_categorical_psi(
        self,
        ref_dist: pd.Series,
        curr_dist: pd.Series
    ) -> float:
        """Calculate PSI for categorical distributions."""
        psi = 0
        for category in ref_dist.index:
            ref_prob = ref_dist[category]
            curr_prob = curr_dist[category]
            
            if ref_prob > 0 and curr_prob > 0:
                psi += (curr_prob - ref_prob) * np.log(curr_prob / ref_prob)
            elif ref_prob > 0:
                psi += ref_prob * np.log(1 / 1e-10)
            
        return psi
    
    def _calculate_js_divergence(self, p: pd.Series, q: pd.Series) -> float:
        """Calculate Jensen-Shannon divergence."""
        # Normalize
        p = p / p.sum()
        q = q / q.sum()
        
        m = 0.5 * (p + q)
        
        # Calculate KL divergences
        kl_pm = stats.entropy(p, m)
        kl_qm = stats.entropy(q, m)
        
        # JS divergence is average of KL divergences
        js_div = 0.5 * (kl_pm + kl_qm)
        
        return js_div
    
    def _determine_drift_type(self, drift_results: Dict) -> str:
        """Determine the type of drift."""
        features_with_drift = drift_results['features_with_drift']
        
        if not features_with_drift:
            return DriftType.NO_DRIFT.value
        
        # Check if drift is in features vs predictions
        if any('prediction' in f.lower() for f in features_with_drift):
            return DriftType.CONCEPT_DRIFT.value
        elif drift_results['overall_drift_score'] > 0.5:
            return DriftType.COVARIATE_SHIFT.value
        else:
            return DriftType.FEATURE_DRIFT.value
    
    def _create_drift_alert(
        self,
        feature: str,
        drift_info: Dict
    ) -> DriftAlert:
        """Create a drift alert."""
        alert_id = f"DRIFT_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{feature}"
        
        # Determine alert level
        drift_score = drift_info['drift_score']
        if drift_score > 0.5:
            alert_level = AlertLevel.CRITICAL
        elif drift_score > 0.2:
            alert_level = AlertLevel.WARNING
        else:
            alert_level = AlertLevel.INFO
        
        # Determine drift type
        if 'prediction' in feature.lower():
            drift_type = DriftType.CONCEPT_DRIFT
        else:
            drift_type = DriftType.FEATURE_DRIFT
        
        return DriftAlert(
            alert_id=alert_id,
            drift_type=drift_type,
            alert_level=alert_level,
            feature=feature,
            metric='psi',
            value=drift_score,
            threshold=self.config.get('psi_threshold', 0.1),
            timestamp=datetime.now(),
            details=drift_info
        )
    
    def plot_drift_analysis(
        self,
        drift_results: Dict,
        save_path: Optional[str] = None
    ) -> Dict[str, str]:
        """Generate drift analysis plots."""
        plots = {}
        
        # 1. Overall drift score heatmap
        drift_scores = {}
        for feature, info in drift_results.items():
            if isinstance(info, dict) and 'drift_score' in info:
                drift_scores[feature] = info['drift_score']
        
        if drift_scores:
            plt.figure(figsize=(12, 6))
            features = list(drift_scores.keys())
            scores = list(drift_scores.values())
            
            colors = ['green' if s < 0.1 else 'yellow' if s < 0.2 else 'red' for s in scores]
            
            plt.bar(range(len(features)), scores, color=colors)
            plt.axhline(y=0.1, color='orange', linestyle='--', label='Warning threshold')
            plt.axhline(y=0.2, color='red', linestyle='--', label='Critical threshold')
            
            plt.xlabel('Features')
            plt.ylabel('Drift Score (PSI)')
            plt.title('Feature Drift Scores')
            plt.xticks(range(len(features)), features, rotation=45, ha='right')
            plt.legend()
            plt.tight_layout()
            
            if save_path:
                drift_plot_path = f"{save_path}_drift_scores.png"
                plt.savefig(drift_plot_path, dpi=300, bbox_inches='tight')
                plots['drift_scores'] = drift_plot_path
            else:
                plt.show()
            
            plt.close()
        
        # 2. Feature distribution comparison for top drifting features
        top_drifting = sorted(
            [(f, s) for f, s in drift_scores.items() if s > 0.1],
            key=lambda x: x[1],
            reverse=True
        )[:5]
        
        if top_drifting and self.reference_data is not None:
            for feature, score in top_drifting:
                if feature in self.reference_data.columns:
                    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
                    
                    # Distribution plots
                    ref_data = self.reference_data[feature].dropna()
                    curr_data = self.current_data[feature].dropna()
                    
                    # Histogram
                    axes[0].hist(ref_data, bins=30, alpha=0.5, label='Reference', density=True)
                    axes[0].hist(curr_data, bins=30, alpha=0.5, label='Current', density=True)
                    axes[0].set_xlabel(feature)
                    axes[0].set_ylabel('Density')
                    axes[0].set_title(f'Distribution of {feature}\n(Drift Score: {score:.3f})')
                    axes[0].legend()
                    
                    # ECDF plot
                    ref_sorted = np.sort(ref_data)
                    curr_sorted = np.sort(curr_data)
                    
                    axes[1].plot(ref_sorted, np.arange(1, len(ref_sorted)+1)/len(ref_sorted),
                               label='Reference', linewidth=2)
                    axes[1].plot(curr_sorted, np.arange(1, len(curr_sorted)+1)/len(curr_sorted),
                               label='Current', linewidth=2)
                    axes[1].set_xlabel(feature)
                    axes[1].set_ylabel('Cumulative Probability')
                    axes[1].set_title(f'ECDF of {feature}')
                    axes[1].legend()
                    axes[1].grid(True, alpha=0.3)
                    
                    plt.tight_layout()
                    
                    if save_path:
                        feature_plot_path = f"{save_path}_{feature}_distribution.png"
                        plt.savefig(feature_plot_path, dpi=300, bbox_inches='tight')
                        plots[f'{feature}_distribution'] = feature_plot_path
                    else:
                        plt.show()
                    
                    plt.close()
        
        return plots
    
    def generate_drift_report(
        self,
        drift_results: Dict,
        save_path: Optional[str] = None
    ) -> Dict:
        """Generate comprehensive drift detection report."""
        report = {
            'report_date': datetime.now().isoformat(),
            'summary': {
                'total_features_checked': drift_results['total_features_checked'],
                'features_with_drift': len(drift_results['features_with_drift']),
                'overall_drift_score': drift_results['overall_drift_score'],
                'drift_type': drift_results['drift_type'],
                'alert_count': len(drift_results.get('alerts', []))
            },
            'feature_drift_details': {},
            'alerts': [
                {
                    'alert_id': alert.alert_id,
                    'drift_type': alert.drift_type.value,
                    'alert_level': alert.alert_level.value,
                    'feature': alert.feature,
                    'metric': alert.metric,
                    'value': alert.value,
                    'threshold': alert.threshold,
                    'timestamp': alert.timestamp.isoformat()
                }
                for alert in drift_results.get('alerts', [])
            ],
            'recommendations': []
        }
        
        # Add feature details
        for feature, info in drift_results.items():
            if isinstance(info, dict) and 'feature_type' in info:
                report['feature_drift_details'][feature] = {
                    'feature_type': info['feature_type'],
                    'has_drift': info['has_drift'],
                    'drift_score': info.get('drift_score', 0),
                    'tests': info.get('tests', {})
                }
        
        # Generate recommendations
        if drift_results['overall_drift_score'] > 0.2:
            report['recommendations'].append(
                "Significant data drift detected. Consider retraining the model."
            )
        
        if len(drift_results['features_with_drift']) > 5:
            report['recommendations'].append(
                f"Multiple features ({len(drift_results['features_with_drift'])}) "
                "show drift. Investigate data pipeline."
            )
        
        if drift_results['drift_type'] == DriftType.CONCEPT_DRIFT.value:
            report['recommendations'].append(
                "Concept drift detected. Model predictions are drifting. "
                "Immediate retraining recommended."
            )
        
        # Save report
        if save_path:
            report_path = f"{save_path}_drift_report.json"
            with open(report_path, 'w') as f:
                json.dump(report, f, indent=2, default=str)
            
            logger.info(f"Drift report saved to {report_path}")
            report['report_path'] = report_path
        
        return report


class PerformanceMonitor:
    """Monitors model performance over time."""
    
    def __init__(self, config: Dict):
        self.config = config
        self.performance_history = []
        self.degradation_alerts = []
        self.baseline_performance = None
        
    def track_performance(
        self,
        y_true: np.ndarray,
        y_pred_proba: np.ndarray,
        y_pred: Optional[np.ndarray] = None,
        metadata: Optional[Dict] = None
    ) -> Dict:
        """Track model performance metrics."""
        from .metrics import ModelEvaluator
        
        evaluator = ModelEvaluator(self.config)
        metrics = evaluator.calculate_all_metrics(y_true, y_pred_proba, y_pred)
        
        # Add metadata
        performance_record = {
            'timestamp': datetime.now().isoformat(),
            'metrics': metrics,
            'metadata': metadata or {},
            'sample_size': len(y_true),
            'fraud_rate': float(y_true.mean())
        }
        
        # Check for performance degradation
        if self.baseline_performance is not None:
            degradation = self._check_performance_degradation(metrics)
            if degradation['has_degradation']:
                performance_record['degradation'] = degradation
                self._create_degradation_alert(degradation)
        
        # Update baseline if not set
        if self.baseline_performance is None:
            self.baseline_performance = metrics
        
        # Store in history
        self.performance_history.append(performance_record)
        
        # Keep only recent history
        max_history = self.config.get('max_history_days', 30)
        cutoff_date = datetime.now() - timedelta(days=max_history)
        
        self.performance_history = [
            record for record in self.performance_history
            if datetime.fromisoformat(record['timestamp'].replace('Z', '+00:00')) > cutoff_date
        ]
        
        logger.info(f"Performance tracked: AUC={metrics['auc_roc']:.3f}, "
                   f"F1={metrics['f1']:.3f}")
        
        return performance_record
    
    def _check_performance_degradation(self, current_metrics: Dict) -> Dict:
        """Check if performance has degraded compared to baseline."""
        degradation_threshold = self.config.get('degradation_threshold', 0.05)
        
        degradation = {
            'has_degradation': False,
            'metrics_affected': [],
            'degradation_scores': {},
            'overall_degradation': 0
        }
        
        metrics_to_check = ['auc_roc', 'f1', 'precision', 'recall']
        degradation_scores = []
        
        for metric in metrics_to_check:
            if metric in current_metrics and metric in self.baseline_performance:
                baseline_val = self.baseline_performance[metric]
                current_val = current_metrics[metric]
                
                if baseline_val > 0:
                    relative_change = (baseline_val - current_val) / baseline_val
                    degradation_scores.append(relative_change)
                    
                    if relative_change > degradation_threshold:
                        degradation['metrics_affected'].append(metric)
                        degradation['degradation_scores'][metric] = float(relative_change)
        
        if degradation_scores:
            degradation['overall_degradation'] = float(np.mean(degradation_scores))
            degradation['has_degradation'] = degradation['overall_degradation'] > degradation_threshold
        
        return degradation
    
    def _create_degradation_alert(self, degradation: Dict):
        """Create performance degradation alert."""
        alert_id = f"PERF_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        
        alert_level = AlertLevel.CRITICAL if degradation['overall_degradation'] > 0.1 else AlertLevel.WARNING
        
        alert = {
            'alert_id': alert_id,
            'alert_level': alert_level.value,
            'timestamp': datetime.now().isoformat(),
            'overall_degradation': degradation['overall_degradation'],
            'metrics_affected': degradation['metrics_affected'],
            'degradation_scores': degradation['degradation_scores'],
            'threshold': self.config.get('degradation_threshold', 0.05)
        }
        
        self.degradation_alerts.append(alert)
        logger.warning(f"Performance degradation alert: {alert}")
    
    def plot_performance_trends(
        self,
        save_path: Optional[str] = None
    ) -> Dict[str, str]:
        """Plot performance trends over time."""
        if not self.performance_history:
            logger.warning("No performance history to plot")
            return {}
        
        plots = {}
        
        # Convert history to DataFrame
        history_df = pd.DataFrame(self.performance_history)
        history_df['timestamp'] = pd.to_datetime(history_df['timestamp'])
        history_df = history_df.sort_values('timestamp')
        
        # Plot key metrics over time
        metrics_to_plot = ['auc_roc', 'f1', 'precision', 'recall']
        
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        axes = axes.flatten()
        
        for i, metric in enumerate(metrics_to_plot):
            if i >= len(axes):
                break
            
            # Extract metric values
            metric_values = []
            timestamps = []
            
            for _, row in history_df.iterrows():
                if metric in row['metrics']:
                    metric_values.append(row['metrics'][metric])
                    timestamps.append(row['timestamp'])
            
            if metric_values:
                axes[i].plot(timestamps, metric_values, 'b-o', linewidth=2, markersize=4)
                
                # Add baseline if available
                if self.baseline_performance and metric in self.baseline_performance:
                    axes[i].axhline(
                        y=self.baseline_performance[metric],
                        color='r',
                        linestyle='--',
                        linewidth=1,
                        label=f'Baseline: {self.baseline_performance[metric]:.3f}'
                    )
                
                # Add degradation threshold
                threshold = self.config.get('degradation_threshold', 0.05)
                if self.baseline_performance and metric in self.baseline_performance:
                    lower_bound = self.baseline_performance[metric] * (1 - threshold)
                    axes[i].axhline(
                        y=lower_bound,
                        color='orange',
                        linestyle=':',
                        linewidth=1,
                        label=f'Threshold: {lower_bound:.3f}'
                    )
                
                axes[i].set_xlabel('Date')
                axes[i].set_ylabel(metric.upper())
                axes[i].set_title(f'{metric.upper()} Over Time')
                axes[i].legend(loc='best')
                axes[i].grid(True, alpha=0.3)
                axes[i].tick_params(axis='x', rotation=45)
        
        plt.tight_layout()
        
        if save_path:
            trend_path = f"{save_path}_performance_trends.png"
            plt.savefig(trend_path, dpi=300, bbox_inches='tight')
            plots['performance_trends'] = trend_path
        else:
            plt.show()
        
        plt.close()
        
        # Plot fraud rate over time
        if 'fraud_rate' in history_df.columns:
            plt.figure(figsize=(10, 6))
            plt.plot(history_df['timestamp'], history_df['fraud_rate'], 'g-o',
                    linewidth=2, markersize=4)
            plt.xlabel('Date')
            plt.ylabel('Fraud Rate')
            plt.title('Fraud Rate Over Time')
            plt.grid(True, alpha=0.3)
            plt.tick_params(axis='x', rotation=45)
            
            if save_path:
                fraud_path = f"{save_path}_fraud_rate_trend.png"
                plt.savefig(fraud_path, dpi=300, bbox_inches='tight')
                plots['fraud_rate_trend'] = fraud_path
            else:
                plt.show()
            
            plt.close()
        
        return plots
    
    def generate_performance_report(
        self,
        save_path: Optional[str] = None
    ) -> Dict:
        """Generate performance monitoring report."""
        if not self.performance_history:
            return {'error': 'No performance history available'}
        
        report = {
            'report_date': datetime.now().isoformat(),
            'monitoring_period': {
                'start_date': self.performance_history[0]['timestamp'],
                'end_date': self.performance_history[-1]['timestamp'],
                'total_records': len(self.performance_history)
            },
            'summary_statistics': {},
            'degradation_alerts': len(self.degradation_alerts),
            'recent_alerts': self.degradation_alerts[-5:] if self.degradation_alerts else [],
            'recommendations': []
        }
        
        # Calculate summary statistics
        metrics_to_summarize = ['auc_roc', 'f1', 'precision', 'recall']
        
        for metric in metrics_to_summarize:
            values = []
            for record in self.performance_history:
                if metric in record['metrics']:
                    values.append(record['metrics'][metric])
            
            if values:
                report['summary_statistics'][metric] = {
                    'mean': float(np.mean(values)),
                    'std': float(np.std(values)),
                    'min': float(np.min(values)),
                    'max': float(np.max(values)),
                    'trend': 'improving' if len(values) > 1 and values[-1] > values[0] else 'declining'
                }
        
        # Generate recommendations
        if self.degradation_alerts:
            recent_alert = self.degradation_alerts[-1]
            if recent_alert['alert_level'] == 'critical':
                report['recommendations'].append(
                    "Critical performance degradation detected. Immediate retraining required."
                )
            else:
                report['recommendations'].append(
                    "Performance degradation detected. Monitor closely and consider retraining."
                )
        
        if report['summary_statistics'].get('auc_roc', {}).get('mean', 0) < 0.7:
            report['recommendations'].append(
                "Average AUC-ROC below 0.7. Model performance is poor. "
                "Consider feature engineering or algorithm change."
            )
        
        # Save report
        if save_path:
            report_path = f"{save_path}_performance_report.json"
            with open(report_path, 'w') as f:
                json.dump(report, f, indent=2, default=str)
            
            logger.info(f"Performance report saved to {report_path}")
            report['report_path'] = report_path
        
        return report


class ModelMonitor:
    """Orchestrates comprehensive model monitoring."""
    
    def __init__(self, config: Dict):
        self.config = config
        self.drift_detector = DataDriftDetector(config.get('drift_detection', {}))
        self.performance_monitor = PerformanceMonitor(config.get('performance_monitoring', {}))
        self.alerts = []
        
    def monitor_batch(
        self,
        features: pd.DataFrame,
        predictions: np.ndarray,
        actuals: Optional[np.ndarray] = None,
        prediction_probas: Optional[np.ndarray] = None
    ) -> Dict:
        """Monitor a batch of predictions."""
        monitoring_results = {
            'timestamp': datetime.now().isoformat(),
            'batch_size': len(features),
            'drift_detection': None,
            'performance_monitoring': None,
            'alerts': []
        }
        
        # 1. Detect data drift
        if self.drift_detector.reference_data is not None:
            drift_results = self.drift_detector.detect_drift(features)
            monitoring_results['drift_detection'] = drift_results
            
            # Add drift alerts
            monitoring_results['alerts'].extend(drift_results.get('alerts', []))
            self.alerts.extend(drift_results.get('alerts', []))
        
        # 2. Monitor performance (if actuals are provided)
        if actuals is not None and prediction_probas is not None:
            performance_results = self.performance_monitor.track_performance(
                actuals, prediction_probas, predictions
            )
            monitoring_results['performance_monitoring'] = performance_results
            
            # Add performance alerts
            if 'degradation' in performance_results:
                monitoring_results['alerts'].append({
                    'type': 'performance_degradation',
                    'details': performance_results['degradation']
                })
        
        # 3. Update reference data periodically
        self._update_reference_data(features)
        
        logger.info(f"Monitoring completed: {len(monitoring_results['alerts'])} alerts generated")
        return monitoring_results
    
    def _update_reference_data(self, features: pd.DataFrame):
        """Update reference data periodically."""
        update_interval = self.config.get('reference_update_interval_days', 7)
        
        if self.drift_detector.reference_data is None:
            self.drift_detector.set_reference_data(features)
            return
        
        # Check if it's time to update
        last_update = getattr(self, '_last_reference_update', None)
        if last_update is None:
            self._last_reference_update = datetime.now()
            return
        
        days_since_update = (datetime.now() - last_update).days
        if days_since_update >= update_interval:
            logger.info(f"Updating reference data (last update: {days_since_update} days ago)")
            self.drift_detector.set_reference_data(features)
            self._last_reference_update = datetime.now()
    
    def generate_monitoring_report(
        self,
        period_days: int = 7,
        save_path: Optional[str] = None
    ) -> Dict:
        """Generate comprehensive monitoring report."""
        report = {
            'report_date': datetime.now().isoformat(),
            'monitoring_period_days': period_days,
            'summary': {
                'total_alerts': len(self.alerts),
                'drift_alerts': len([a for a in self.alerts if isinstance(a, DriftAlert)]),
                'performance_alerts': len(self.performance_monitor.degradation_alerts)
            },
            'drift_analysis': None,
            'performance_analysis': None,
            'alerts_summary': self._summarize_alerts(period_days),
            'recommendations': []
        }
        
        # Generate drift report
        if self.drift_detector.drift_history:
            recent_drift = self.drift_detector.drift_history[-1]
            report['drift_analysis'] = {
                'overall_drift_score': recent_drift.get('overall_drift_score', 0),
                'features_with_drift': recent_drift.get('features_with_drift', []),
                'drift_type': recent_drift.get('drift_type', 'no_drift')
            }
        
        # Generate performance report
        if self.performance_monitor.performance_history:
            performance_report = self.performance_monitor.generate_performance_report()
            report['performance_analysis'] = performance_report
        
        # Generate recommendations
        if report['summary']['total_alerts'] > 10:
            report['recommendations'].append(
                f"High alert volume ({report['summary']['total_alerts']}). "
                "Review monitoring thresholds."
            )
        
        if report['drift_analysis'] and report['drift_analysis']['overall_drift_score'] > 0.2:
            report['recommendations'].append(
                "Significant data drift detected. Consider retraining model."
            )
        
        # Save report
        if save_path:
            report_path = f"{save_path}_monitoring_report.json"
            with open(report_path, 'w') as f:
                json.dump(report, f, indent=2, default=str)
            
            logger.info(f"Monitoring report saved to {report_path}")
            report['report_path'] = report_path
        
        return report
    
    def _summarize_alerts(self, period_days: int) -> Dict:
        """Summarize alerts from the specified period."""
        cutoff_date = datetime.now() - timedelta(days=period_days)
        
        recent_alerts = [
            alert for alert in self.alerts
            if isinstance(alert, DriftAlert) and alert.timestamp > cutoff_date
        ]
        
        performance_alerts = [
            alert for alert in self.performance_monitor.degradation_alerts
            if datetime.fromisoformat(alert['timestamp'].replace('Z', '+00:00')) > cutoff_date
        ]
        
        return {
            'drift_alerts_by_level': self._count_alerts_by_level(recent_alerts),
            'performance_alerts': len(performance_alerts),
            'recent_drift_alerts': [
                {
                    'feature': alert.feature,
                    'drift_type': alert.drift_type.value,
                    'alert_level': alert.alert_level.value,
                    'value': alert.value,
                    'timestamp': alert.timestamp.isoformat()
                }
                for alert in recent_alerts[-5:]  # Last 5 alerts
            ]
        }
    
    def _count_alerts_by_level(self, alerts: List[DriftAlert]) -> Dict:
        """Count alerts by severity level."""
        counts = {
            'critical': 0,
            'warning': 0,
            'info': 0
        }
        
        for alert in alerts:
            if alert.alert_level == AlertLevel.CRITICAL:
                counts['critical'] += 1
            elif alert.alert_level == AlertLevel.WARNING:
                counts['warning'] += 1
            else:
                counts['info'] += 1
        
        return counts


class AlertGenerator:
    """Generates alerts based on monitoring results."""
    
    def __init__(self, config: Dict):
        self.config = config
        self.alert_channels = config.get('alert_channels', {})
        self.alert_history = []
    
    def generate_alert(
        self,
        alert_type: str,
        severity: str,
        title: str,
        message: str,
        details: Dict
    ) -> Dict:
        """Generate an alert."""
        alert = {
            'alert_id': f"ALERT_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
            'alert_type': alert_type,
            'severity': severity,
            'title': title,
            'message': message,
            'details': details,
            'timestamp': datetime.now().isoformat(),
            'status': 'new',
            'notifications_sent': []
        }
        
        # Send notifications based on severity
        self._send_notifications(alert)
        
        # Store in history
        self.alert_history.append(alert)
        
        logger.info(f"Alert generated: {alert['alert_id']} - {title}")
        return alert
    
    def _send_notifications(self, alert: Dict):
        """Send notifications through configured channels."""
        # Email notifications
        if self.alert_channels.get('email', {}).get('enabled', False):
            self._send_email_notification(alert)
            alert['notifications_sent'].append('email')
        
        # Slack notifications
        if self.alert_channels.get('slack', {}).get('enabled', False):
            self._send_slack_notification(alert)
            alert['notifications_sent'].append('slack')
        
        # Webhook notifications
        if self.alert_channels.get('webhook', {}).get('enabled', False):
            self._send_webhook_notification(alert)
            alert['notifications_sent'].append('webhook')
    
    def _send_email_notification(self, alert: Dict):
        """Send email notification (placeholder)."""
        # Implementation would use SMTP library
        logger.info(f"Email notification would be sent for alert: {alert['alert_id']}")
    
    def _send_slack_notification(self, alert: Dict):
        """Send Slack notification (placeholder)."""
        # Implementation would use Slack webhook
        logger.info(f"Slack notification would be sent for alert: {alert['alert_id']}")
    
    def _send_webhook_notification(self, alert: Dict):
        """Send webhook notification (placeholder)."""
        # Implementation would use requests library
        logger.info(f"Webhook notification would be sent for alert: {alert['alert_id']}")
    
    def get_recent_alerts(
        self,
        hours: int = 24,
        severity: Optional[str] = None
    ) -> List[Dict]:
        """Get recent alerts."""
        cutoff_time = datetime.now() - timedelta(hours=hours)
        
        recent_alerts = [
            alert for alert in self.alert_history
            if datetime.fromisoformat(alert['timestamp'].replace('Z', '+00:00')) > cutoff_time
        ]
        
        if severity:
            recent_alerts = [
                alert for alert in recent_alerts
                if alert['severity'] == severity
            ]
        
        return recent_alerts
    
    def acknowledge_alert(self, alert_id: str) -> bool:
        """Acknowledge an alert."""
        for alert in self.alert_history:
            if alert['alert_id'] == alert_id:
                alert['status'] = 'acknowledged'
                logger.info(f"Alert {alert_id} acknowledged")
                return True
        
        logger.warning(f"Alert {alert_id} not found")
        return False
    
    def resolve_alert(self, alert_id: str) -> bool:
        """Resolve an alert."""
        for alert in self.alert_history:
            if alert['alert_id'] == alert_id:
                alert['status'] = 'resolved'
                logger.info(f"Alert {alert_id} resolved")
                return True
        
        logger.warning(f"Alert {alert_id} not found")
        return False