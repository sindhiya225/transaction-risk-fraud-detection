"""
Model evaluation metrics and performance analysis.
"""
import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional, Any, Union
import logging
from datetime import datetime
import json
import warnings
warnings.filterwarnings('ignore')

from sklearn.metrics import (
    roc_auc_score, accuracy_score, precision_score, recall_score,
    f1_score, confusion_matrix, classification_report,
    precision_recall_curve, roc_curve, average_precision_score,
    cohen_kappa_score, matthews_corrcoef, log_loss,
    brier_score_loss
)
from sklearn.calibration import calibration_curve
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
import plotly.graph_objects as go
import plotly.express as px

logger = logging.getLogger(__name__)


class ModelEvaluator:
    """Evaluates model performance with comprehensive metrics."""
    
    def __init__(self, config: Dict = None):
        self.config = config or {}
        self.metrics_history = []
        self.best_metrics = {}
        self.threshold_analysis = {}
        
    def calculate_all_metrics(
        self,
        y_true: Union[np.ndarray, pd.Series, List],
        y_pred_proba: Union[np.ndarray, pd.Series, List],
        y_pred: Optional[Union[np.ndarray, pd.Series, List]] = None,
        threshold: float = 0.5
    ) -> Dict[str, Any]:
        """Calculate comprehensive performance metrics."""
        logger.info("Calculating model performance metrics")
        
        # Ensure numpy arrays
        y_true = np.array(y_true)
        y_pred_proba = np.array(y_pred_proba)
        
        # Calculate predictions if not provided
        if y_pred is None:
            y_pred = (y_pred_proba >= threshold).astype(int)
        else:
            y_pred = np.array(y_pred)
        
        metrics = {}
        
        # 1. Basic classification metrics
        metrics['threshold'] = threshold
        metrics['auc_roc'] = roc_auc_score(y_true, y_pred_proba)
        metrics['auc_pr'] = average_precision_score(y_true, y_pred_proba)
        metrics['accuracy'] = accuracy_score(y_true, y_pred)
        metrics['precision'] = precision_score(y_true, y_pred, zero_division=0)
        metrics['recall'] = recall_score(y_true, y_pred, zero_division=0)
        metrics['f1'] = f1_score(y_true, y_pred, zero_division=0)
        metrics['log_loss'] = log_loss(y_true, y_pred_proba)
        metrics['brier_score'] = brier_score_loss(y_true, y_pred_proba)
        
        # 2. Advanced metrics
        metrics['cohen_kappa'] = cohen_kappa_score(y_true, y_pred)
        metrics['matthews_corrcoef'] = matthews_corrcoef(y_true, y_pred)
        
        # 3. Confusion matrix and derived metrics
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
        
        metrics['confusion_matrix'] = {
            'true_negatives': int(tn),
            'false_positives': int(fp),
            'false_negatives': int(fn),
            'true_positives': int(tp)
        }
        
        metrics['true_negative_rate'] = tn / (tn + fp) if (tn + fp) > 0 else 0
        metrics['false_positive_rate'] = fp / (fp + tn) if (fp + tn) > 0 else 0
        metrics['false_negative_rate'] = fn / (fn + tp) if (fn + tp) > 0 else 0
        metrics['true_positive_rate'] = tp / (tp + fn) if (tp + fn) > 0 else 0
        
        # 4. Business-oriented metrics
        metrics = self._calculate_business_metrics(metrics, y_true, y_pred, y_pred_proba)
        
        # 5. Confidence intervals (bootstrapped)
        metrics['confidence_intervals'] = self._calculate_confidence_intervals(
            y_true, y_pred_proba, y_pred
        )
        
        # 6. Calibration metrics
        metrics['calibration'] = self._calculate_calibration_metrics(y_true, y_pred_proba)
        
        # 7. Store in history
        self.metrics_history.append({
            'timestamp': datetime.now().isoformat(),
            'metrics': metrics.copy()
        })
        
        # 8. Update best metrics
        self._update_best_metrics(metrics)
        
        logger.info(f"AUC-ROC: {metrics['auc_roc']:.4f}, F1-Score: {metrics['f1']:.4f}")
        return metrics
    
    def _calculate_business_metrics(
        self,
        metrics: Dict,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        y_pred_proba: np.ndarray
    ) -> Dict:
        """Calculate business-relevant metrics."""
        # Fraud detection specific metrics
        fraud_rate = y_true.mean()
        
        metrics['business_metrics'] = {
            'fraud_rate': float(fraud_rate),
            'detection_rate': metrics['recall'],
            'false_positive_rate': metrics['false_positive_rate'],
            'precision_at_k': self._calculate_precision_at_k(y_true, y_pred_proba, k=0.1),
            'capture_rate': self._calculate_capture_rate(y_true, y_pred_proba, threshold=0.7),
            'cost_savings_estimate': self._estimate_cost_savings(y_true, y_pred),
            'return_on_investment': self._calculate_roi(y_true, y_pred)
        }
        
        # Calculate for different thresholds
        thresholds = self.config.get('thresholds', [0.3, 0.5, 0.7, 0.9])
        threshold_metrics = {}
        
        for thresh in thresholds:
            y_pred_thresh = (y_pred_proba >= thresh).astype(int)
            threshold_metrics[thresh] = {
                'precision': precision_score(y_true, y_pred_thresh, zero_division=0),
                'recall': recall_score(y_true, y_pred_thresh, zero_division=0),
                'f1': f1_score(y_true, y_pred_thresh, zero_division=0),
                'predicted_fraud_rate': y_pred_thresh.mean()
            }
        
        metrics['threshold_analysis'] = threshold_metrics
        self.threshold_analysis = threshold_metrics
        
        return metrics
    
    def _calculate_confidence_intervals(
        self,
        y_true: np.ndarray,
        y_pred_proba: np.ndarray,
        y_pred: np.ndarray,
        n_bootstrap: int = 1000,
        confidence_level: float = 0.95
    ) -> Dict:
        """Calculate bootstrap confidence intervals for metrics."""
        n_samples = len(y_true)
        bootstrap_metrics = {
            'auc_roc': [],
            'precision': [],
            'recall': [],
            'f1': []
        }
        
        np.random.seed(42)
        
        for _ in range(n_bootstrap):
            # Sample with replacement
            indices = np.random.choice(n_samples, n_samples, replace=True)
            y_true_boot = y_true[indices]
            y_pred_proba_boot = y_pred_proba[indices]
            y_pred_boot = y_pred[indices]
            
            # Calculate metrics
            try:
                bootstrap_metrics['auc_roc'].append(
                    roc_auc_score(y_true_boot, y_pred_proba_boot)
                )
                bootstrap_metrics['precision'].append(
                    precision_score(y_true_boot, y_pred_boot, zero_division=0)
                )
                bootstrap_metrics['recall'].append(
                    recall_score(y_true_boot, y_pred_boot, zero_division=0)
                )
                bootstrap_metrics['f1'].append(
                    f1_score(y_true_boot, y_pred_boot, zero_division=0)
                )
            except:
                continue
        
        # Calculate confidence intervals
        confidence_intervals = {}
        alpha = (1 - confidence_level) / 2
        
        for metric_name, values in bootstrap_metrics.items():
            if values:
                lower = np.percentile(values, alpha * 100)
                upper = np.percentile(values, (1 - alpha) * 100)
                confidence_intervals[metric_name] = {
                    'lower': float(lower),
                    'upper': float(upper),
                    'mean': float(np.mean(values)),
                    'std': float(np.std(values))
                }
        
        return confidence_intervals
    
    def _calculate_calibration_metrics(
        self,
        y_true: np.ndarray,
        y_pred_proba: np.ndarray,
        n_bins: int = 10
    ) -> Dict:
        """Calculate model calibration metrics."""
        prob_true, prob_pred = calibration_curve(
            y_true, y_pred_proba, n_bins=n_bins, strategy='uniform'
        )
        
        # Calculate calibration error
        calibration_error = np.mean(np.abs(prob_true - prob_pred))
        
        # Expected Calibration Error (ECE)
        ece = self._calculate_expected_calibration_error(
            y_true, y_pred_proba, n_bins=n_bins
        )
        
        return {
            'calibration_curve': {
                'prob_true': prob_true.tolist(),
                'prob_pred': prob_pred.tolist()
            },
            'calibration_error': float(calibration_error),
            'expected_calibration_error': float(ece),
            'brier_score': float(brier_score_loss(y_true, y_pred_proba))
        }
    
    def _calculate_expected_calibration_error(
        self,
        y_true: np.ndarray,
        y_pred_proba: np.ndarray,
        n_bins: int = 10
    ) -> float:
        """Calculate Expected Calibration Error (ECE)."""
        bin_edges = np.linspace(0, 1, n_bins + 1)
        bin_indices = np.digitize(y_pred_proba, bin_edges) - 1
        
        ece = 0
        for i in range(n_bins):
            mask = bin_indices == i
            if mask.any():
                bin_prob_true = y_true[mask].mean()
                bin_prob_pred = y_pred_proba[mask].mean()
                bin_weight = mask.sum() / len(y_true)
                ece += bin_weight * np.abs(bin_prob_true - bin_prob_pred)
        
        return ece
    
    def _calculate_precision_at_k(
        self,
        y_true: np.ndarray,
        y_pred_proba: np.ndarray,
        k: float = 0.1
    ) -> float:
        """Calculate precision at top k% of predictions."""
        n_top = int(len(y_true) * k)
        top_indices = np.argsort(y_pred_proba)[-n_top:]
        precision_at_k = y_true[top_indices].mean()
        return float(precision_at_k)
    
    def _calculate_capture_rate(
        self,
        y_true: np.ndarray,
        y_pred_proba: np.ndarray,
        threshold: float = 0.7
    ) -> float:
        """Calculate fraud capture rate at given threshold."""
        high_risk_indices = y_pred_proba >= threshold
        if high_risk_indices.any():
            fraud_in_high_risk = y_true[high_risk_indices].sum()
            total_fraud = y_true.sum()
            capture_rate = fraud_in_high_risk / total_fraud if total_fraud > 0 else 0
        else:
            capture_rate = 0
        
        return float(capture_rate)
    
    def _estimate_cost_savings(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray
    ) -> Dict[str, float]:
        """Estimate cost savings from fraud detection."""
        # Assumptions (should be configured)
        avg_fraud_amount = 500  # Average fraudulent transaction amount
        investigation_cost = 10  # Cost to investigate a flagged transaction
        fraud_cost_multiplier = 10  # Fraud costs 10x the amount
        
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
        
        # Costs
        fp_cost = fp * investigation_cost
        fn_cost = fn * avg_fraud_amount * fraud_cost_multiplier
        total_cost = fp_cost + fn_cost
        
        # Savings (compared to no model - investigate all or none)
        investigate_all_cost = len(y_true) * investigation_cost
        investigate_none_cost = y_true.sum() * avg_fraud_amount * fraud_cost_multiplier
        baseline_cost = min(investigate_all_cost, investigate_none_cost)
        
        cost_savings = baseline_cost - total_cost
        savings_percentage = (cost_savings / baseline_cost * 100) if baseline_cost > 0 else 0
        
        return {
            'total_cost': float(total_cost),
            'false_positive_cost': float(fp_cost),
            'false_negative_cost': float(fn_cost),
            'cost_savings': float(cost_savings),
            'savings_percentage': float(savings_percentage),
            'cost_per_prediction': float(total_cost / len(y_true))
        }
    
    def _calculate_roi(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray
    ) -> Dict[str, float]:
        """Calculate Return on Investment (ROI)."""
        cost_savings = self._estimate_cost_savings(y_true, y_pred)
        
        # Assumptions (should be configured)
        model_development_cost = 50000
        annual_maintenance_cost = 10000
        
        annual_savings = cost_savings['cost_savings'] * 365  # Assuming daily transactions
        
        roi = (annual_savings - annual_maintenance_cost) / model_development_cost
        payback_period = model_development_cost / max(annual_savings - annual_maintenance_cost, 1)
        
        return {
            'annual_savings': float(annual_savings),
            'roi': float(roi),
            'payback_period_years': float(payback_period / 365),
            'net_present_value': float(annual_savings * 5 - model_development_cost)  # 5-year NPV
        }
    
    def _update_best_metrics(self, metrics: Dict):
        """Update best metrics based on F1 score."""
        if not self.best_metrics or metrics['f1'] > self.best_metrics.get('f1', 0):
            self.best_metrics = metrics.copy()
            self.best_metrics['timestamp'] = datetime.now().isoformat()
    
    def plot_performance_curves(
        self,
        y_true: np.ndarray,
        y_pred_proba: np.ndarray,
        save_path: Optional[str] = None
    ) -> Dict[str, str]:
        """Generate performance visualization plots."""
        plt.style.use('seaborn-v0_8-darkgrid')
        
        plots = {}
        
        # 1. ROC Curve
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        
        # ROC Curve
        fpr, tpr, _ = roc_curve(y_true, y_pred_proba)
        auc_score = roc_auc_score(y_true, y_pred_proba)
        
        axes[0, 0].plot(fpr, tpr, color='darkorange', lw=2,
                       label=f'ROC curve (AUC = {auc_score:.3f})')
        axes[0, 0].plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
        axes[0, 0].set_xlim([0.0, 1.0])
        axes[0, 0].set_ylim([0.0, 1.05])
        axes[0, 0].set_xlabel('False Positive Rate')
        axes[0, 0].set_ylabel('True Positive Rate')
        axes[0, 0].set_title('Receiver Operating Characteristic (ROC) Curve')
        axes[0, 0].legend(loc="lower right")
        axes[0, 0].grid(True, alpha=0.3)
        
        # Precision-Recall Curve
        precision, recall, _ = precision_recall_curve(y_true, y_pred_proba)
        ap_score = average_precision_score(y_true, y_pred_proba)
        
        axes[0, 1].plot(recall, precision, color='darkgreen', lw=2,
                       label=f'PR curve (AP = {ap_score:.3f})')
        axes[0, 1].set_xlim([0.0, 1.0])
        axes[0, 1].set_ylim([0.0, 1.05])
        axes[0, 1].set_xlabel('Recall')
        axes[0, 1].set_ylabel('Precision')
        axes[0, 1].set_title('Precision-Recall Curve')
        axes[0, 1].legend(loc="lower left")
        axes[0, 1].grid(True, alpha=0.3)
        
        # Calibration Curve
        prob_true, prob_pred = calibration_curve(y_true, y_pred_proba, n_bins=10)
        
        axes[1, 0].plot(prob_pred, prob_true, 's-', color='darkred', lw=2,
                       label='Calibration curve')
        axes[1, 0].plot([0, 1], [0, 1], 'k:', lw=2, label='Perfectly calibrated')
        axes[1, 0].set_xlabel('Mean predicted probability')
        axes[1, 0].set_ylabel('Fraction of positives')
        axes[1, 0].set_title('Calibration Curve (Reliability Diagram)')
        axes[1, 0].legend(loc="upper left")
        axes[1, 0].grid(True, alpha=0.3)
        
        # Threshold Analysis
        thresholds = np.arange(0, 1.01, 0.01)
        precisions = []
        recalls = []
        f1_scores = []
        
        for thresh in thresholds:
            y_pred_thresh = (y_pred_proba >= thresh).astype(int)
            precisions.append(precision_score(y_true, y_pred_thresh, zero_division=0))
            recalls.append(recall_score(y_true, y_pred_thresh, zero_division=0))
            f1_scores.append(f1_score(y_true, y_pred_thresh, zero_division=0))
        
        axes[1, 1].plot(thresholds, precisions, 'b-', lw=2, label='Precision')
        axes[1, 1].plot(thresholds, recalls, 'g-', lw=2, label='Recall')
        axes[1, 1].plot(thresholds, f1_scores, 'r-', lw=2, label='F1-Score')
        axes[1, 1].set_xlabel('Threshold')
        axes[1, 1].set_ylabel('Score')
        axes[1, 1].set_title('Threshold Analysis')
        axes[1, 1].legend(loc="lower left")
        axes[1, 1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            roc_path = f"{save_path}_performance_curves.png"
            plt.savefig(roc_path, dpi=300, bbox_inches='tight')
            plots['performance_curves'] = roc_path
        else:
            plt.show()
        
        plt.close()
        
        # 2. Confusion Matrix
        y_pred = (y_pred_proba >= 0.5).astype(int)
        cm = confusion_matrix(y_true, y_pred)
        
        fig, ax = plt.subplots(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax,
                   xticklabels=['Legitimate', 'Fraud'],
                   yticklabels=['Legitimate', 'Fraud'])
        ax.set_xlabel('Predicted Label')
        ax.set_ylabel('True Label')
        ax.set_title('Confusion Matrix')
        
        if save_path:
            cm_path = f"{save_path}_confusion_matrix.png"
            plt.savefig(cm_path, dpi=300, bbox_inches='tight')
            plots['confusion_matrix'] = cm_path
        else:
            plt.show()
        
        plt.close()
        
        # 3. Probability Distribution
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))
        
        # Fraud vs Non-fraud distributions
        fraud_probs = y_pred_proba[y_true == 1]
        non_fraud_probs = y_pred_proba[y_true == 0]
        
        axes[0].hist(non_fraud_probs, bins=50, alpha=0.7, label='Legitimate',
                    color='blue', density=True)
        axes[0].hist(fraud_probs, bins=50, alpha=0.7, label='Fraud',
                    color='red', density=True)
        axes[0].set_xlabel('Predicted Probability')
        axes[0].set_ylabel('Density')
        axes[0].set_title('Probability Distribution by Class')
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)
        
        # Cumulative distribution
        axes[1].hist(y_pred_proba, bins=50, alpha=0.7, color='purple',
                    density=True, cumulative=True, histtype='step', linewidth=2)
        axes[1].axvline(x=0.5, color='red', linestyle='--', label='Threshold=0.5')
        axes[1].set_xlabel('Predicted Probability')
        axes[1].set_ylabel('Cumulative Density')
        axes[1].set_title('Cumulative Probability Distribution')
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            prob_path = f"{save_path}_probability_distribution.png"
            plt.savefig(prob_path, dpi=300, bbox_inches='tight')
            plots['probability_distribution'] = prob_path
        else:
            plt.show()
        
        plt.close()
        
        return plots
    
    def generate_interactive_dashboard(
        self,
        y_true: np.ndarray,
        y_pred_proba: np.ndarray,
        save_path: Optional[str] = None
    ) -> go.Figure:
        """Generate interactive Plotly dashboard."""
        # Create subplots
        fig = go.Figure()
        
        # ROC Curve
        fpr, tpr, _ = roc_curve(y_true, y_pred_proba)
        auc_score = roc_auc_score(y_true, y_pred_proba)
        
        fig.add_trace(go.Scatter(
            x=fpr,
            y=tpr,
            mode='lines',
            name=f'ROC Curve (AUC={auc_score:.3f})',
            line=dict(color='darkorange', width=3)
        ))
        
        fig.add_trace(go.Scatter(
            x=[0, 1],
            y=[0, 1],
            mode='lines',
            name='Random Classifier',
            line=dict(color='navy', width=2, dash='dash')
        ))
        
        fig.update_layout(
            title='Interactive ROC Curve',
            xaxis_title='False Positive Rate',
            yaxis_title='True Positive Rate',
            hovermode='x unified'
        )
        
        if save_path:
            fig.write_html(f"{save_path}_interactive_dashboard.html")
        
        return fig
    
    def generate_evaluation_report(
        self,
        y_true: np.ndarray,
        y_pred_proba: np.ndarray,
        model_name: str = "fraud_detection_model",
        save_path: Optional[str] = None
    ) -> Dict:
        """Generate comprehensive evaluation report."""
        logger.info(f"Generating evaluation report for {model_name}")
        
        # Calculate metrics
        metrics = self.calculate_all_metrics(y_true, y_pred_proba)
        
        # Generate plots
        plots = self.plot_performance_curves(y_true, y_pred_proba, save_path)
        
        # Create report
        report = {
            'model_name': model_name,
            'evaluation_date': datetime.now().isoformat(),
            'dataset_statistics': {
                'total_samples': len(y_true),
                'fraud_samples': int(y_true.sum()),
                'fraud_rate': float(y_true.mean()),
                'average_predicted_probability': float(y_pred_proba.mean())
            },
            'performance_metrics': metrics,
            'best_metrics': self.best_metrics,
            'threshold_analysis': self.threshold_analysis,
            'plots': list(plots.keys()) if plots else [],
            'recommendations': self._generate_recommendations(metrics)
        }
        
        # Save report
        if save_path:
            report_path = f"{save_path}_evaluation_report.json"
            with open(report_path, 'w') as f:
                json.dump(report, f, indent=2, default=str)
            
            logger.info(f"Evaluation report saved to {report_path}")
            report['report_path'] = report_path
        
        return report
    
    def _generate_recommendations(self, metrics: Dict) -> List[str]:
        """Generate recommendations based on metrics."""
        recommendations = []
        
        # Threshold recommendations
        best_f1_threshold = max(
            metrics['threshold_analysis'].items(),
            key=lambda x: x[1]['f1']
        )[0]
        
        recommendations.append(
            f"Optimal threshold for balanced performance: {best_f1_threshold}"
        )
        
        # Model performance recommendations
        if metrics['auc_roc'] < 0.7:
            recommendations.append(
                "Model performance is poor (AUC-ROC < 0.7). Consider feature engineering or different algorithm."
            )
        elif metrics['auc_roc'] < 0.8:
            recommendations.append(
                "Model performance is moderate (0.7 ≤ AUC-ROC < 0.8). Consider hyperparameter tuning."
            )
        elif metrics['auc_roc'] < 0.9:
            recommendations.append(
                "Model performance is good (0.8 ≤ AUC-ROC < 0.9). Monitor for degradation."
            )
        else:
            recommendations.append(
                "Model performance is excellent (AUC-ROC ≥ 0.9). Consider deployment with monitoring."
            )
        
        # Business recommendations
        cost_savings = metrics.get('business_metrics', {}).get('cost_savings_estimate', {})
        if cost_savings.get('savings_percentage', 0) > 0:
            recommendations.append(
                f"Estimated cost savings: ${cost_savings['cost_savings']:.2f} "
                f"({cost_savings['savings_percentage']:.1f}%)"
            )
        
        # Calibration recommendations
        if metrics.get('calibration', {}).get('expected_calibration_error', 1) > 0.05:
            recommendations.append(
                "Model is poorly calibrated. Consider Platt scaling or isotonic regression."
            )
        
        return recommendations
    
    def compare_models(
        self,
        models_metrics: Dict[str, Dict],
        save_path: Optional[str] = None
    ) -> Dict:
        """Compare multiple models."""
        logger.info(f"Comparing {len(models_metrics)} models")
        
        comparison = {
            'comparison_date': datetime.now().isoformat(),
            'models': {},
            'ranking': {},
            'summary': {}
        }
        
        # Collect metrics for each model
        for model_name, metrics in models_metrics.items():
            comparison['models'][model_name] = metrics
        
        # Rank models by F1 score
        ranked_models = sorted(
            models_metrics.items(),
            key=lambda x: x[1].get('f1', 0),
            reverse=True
        )
        
        for i, (model_name, _) in enumerate(ranked_models, 1):
            comparison['ranking'][model_name] = i
        
        # Generate summary statistics
        f1_scores = [m.get('f1', 0) for m in models_metrics.values()]
        auc_scores = [m.get('auc_roc', 0) for m in models_metrics.values()]
        
        comparison['summary'] = {
            'best_f1': float(max(f1_scores)) if f1_scores else 0,
            'best_auc': float(max(auc_scores)) if auc_scores else 0,
            'avg_f1': float(np.mean(f1_scores)) if f1_scores else 0,
            'avg_auc': float(np.mean(auc_scores)) if auc_scores else 0,
            'std_f1': float(np.std(f1_scores)) if f1_scores else 0,
            'std_auc': float(np.std(auc_scores)) if auc_scores else 0
        }
        
        # Save comparison
        if save_path:
            comparison_path = f"{save_path}_model_comparison.json"
            with open(comparison_path, 'w') as f:
                json.dump(comparison, f, indent=2, default=str)
            
            logger.info(f"Model comparison saved to {comparison_path}")
            comparison['comparison_path'] = comparison_path
        
        return comparison


# Standalone utility functions
def calculate_metrics(y_true, y_pred_proba, y_pred=None, threshold=0.5):
    """Calculate basic metrics."""
    evaluator = ModelEvaluator()
    return evaluator.calculate_all_metrics(y_true, y_pred_proba, y_pred, threshold)

def plot_confusion_matrix(y_true, y_pred, save_path=None):
    """Plot confusion matrix."""
    cm = confusion_matrix(y_true, y_pred)
    
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
               xticklabels=['Legitimate', 'Fraud'],
               yticklabels=['Legitimate', 'Fraud'])
    plt.xlabel('Predicted Label')
    plt.ylabel('True Label')
    plt.title('Confusion Matrix')
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        return save_path
    else:
        plt.show()
        return None

def plot_roc_curve(y_true, y_pred_proba, save_path=None):
    """Plot ROC curve."""
    fpr, tpr, _ = roc_curve(y_true, y_pred_proba)
    auc_score = roc_auc_score(y_true, y_pred_proba)
    
    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, color='darkorange', lw=2,
            label=f'ROC curve (AUC = {auc_score:.3f})')
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('Receiver Operating Characteristic (ROC) Curve')
    plt.legend(loc="lower right")
    plt.grid(True, alpha=0.3)
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        return save_path
    else:
        plt.show()
        return None

def plot_precision_recall_curve(y_true, y_pred_proba, save_path=None):
    """Plot precision-recall curve."""
    precision, recall, _ = precision_recall_curve(y_true, y_pred_proba)
    ap_score = average_precision_score(y_true, y_pred_proba)
    
    plt.figure(figsize=(8, 6))
    plt.plot(recall, precision, color='darkgreen', lw=2,
            label=f'PR curve (AP = {ap_score:.3f})')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('Recall')
    plt.ylabel('Precision')
    plt.title('Precision-Recall Curve')
    plt.legend(loc="lower left")
    plt.grid(True, alpha=0.3)
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        return save_path
    else:
        plt.show()
        return None

def calculate_business_metrics(y_true, y_pred, avg_fraud_amount=500):
    """Calculate business-oriented metrics."""
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    
    return {
        'true_positives': int(tp),
        'false_positives': int(fp),
        'false_negatives': int(fn),
        'true_negatives': int(tn),
        'fraud_detection_rate': tp / (tp + fn) if (tp + fn) > 0 else 0,
        'false_positive_rate': fp / (fp + tn) if (fp + tn) > 0 else 0,
        'estimated_cost_savings': tp * avg_fraud_amount - fp * 10,  # Simple cost model
        'precision': tp / (tp + fp) if (tp + fp) > 0 else 0,
        'recall': tp / (tp + fn) if (tp + fn) > 0 else 0
    }