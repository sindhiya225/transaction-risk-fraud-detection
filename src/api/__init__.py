"""
API package for Transaction Risk & Fraud Detection System.

This package provides REST API endpoints for:
- Real-time transaction risk prediction
- Batch prediction processing
- Model explanation and interpretability
- System monitoring and health checks
- Model management and retraining
"""

__version__ = "1.0.0"
__author__ = "Risk & Fraud Detection Team"
__email__ = "fraud-detection-team@yourcompany.com"

from .app import app
from .endpoints import (
    predict_risk,
    predict_batch_risk,
    get_model_info,
    health_check,
    explain_prediction,
    get_feature_importance,
    retrain_model
)
from .schemas import (
    TransactionRequest,
    RiskPredictionResponse,
    BatchPredictionRequest,
    ModelInfoResponse,
    HealthCheckResponse,
    ErrorResponse,
    FeatureContribution,
    ExplanationResponse
)

__all__ = [
    'app',
    'predict_risk',
    'predict_batch_risk',
    'get_model_info',
    'health_check',
    'explain_prediction',
    'get_feature_importance',
    'retrain_model',
    'TransactionRequest',
    'RiskPredictionResponse',
    'BatchPredictionRequest',
    'ModelInfoResponse',
    'HealthCheckResponse',
    'ErrorResponse',
    'FeatureContribution',
    'ExplanationResponse'
]

# Initialize logging
import logging

logging.getLogger(__name__).addHandler(logging.NullHandler())

# Configuration
DEFAULT_CONFIG = {
    "api_host": "0.0.0.0",
    "api_port": 8000,
    "api_workers": 4,
    "log_level": "info",
    "model_path": "models/best_model.pkl",
    "cache_enabled": True,
    "cache_ttl_seconds": 3600
}