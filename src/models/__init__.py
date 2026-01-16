"""
Evaluation package for Transaction Risk & Fraud Detection System.

This package provides modules for:
- Model performance evaluation metrics
- SHAP-based model explainability
- Model monitoring and drift detection
- Performance visualization and reporting
"""

__version__ = "1.0.0"
__author__ = "Risk & Fraud Detection Team"
__email__ = "fraud-detection-team@yourcompany.com"

from .metrics import (
    ModelEvaluator,
    calculate_metrics,
    plot_confusion_matrix,
    plot_roc_curve,
    plot_precision_recall_curve,
    calculate_business_metrics
)
from .explainability import ModelExplainability
from .monitoring import (
    ModelMonitor,
    DataDriftDetector,
    PerformanceMonitor,
    AlertGenerator
)

__all__ = [
    'ModelEvaluator',
    'calculate_metrics',
    'plot_confusion_matrix',
    'plot_roc_curve',
    'plot_precision_recall_curve',
    'calculate_business_metrics',
    'ModelExplainability',
    'ModelMonitor',
    'DataDriftDetector',
    'PerformanceMonitor',
    'AlertGenerator'
]

# Initialize logging
import logging

logging.getLogger(__name__).addHandler(logging.NullHandler())

# Default configuration
DEFAULT_EVALUATION_CONFIG = {
    "metrics": ["auc", "precision", "recall", "f1", "accuracy"],
    "thresholds": [0.3, 0.5, 0.7, 0.9],
    "drift_detection": {
        "psi_threshold": 0.1,
        "ks_threshold": 0.05,
        "window_size": 1000
    },
    "monitoring": {
        "check_interval_hours": 24,
        "performance_degradation_threshold": 0.05
    }
}