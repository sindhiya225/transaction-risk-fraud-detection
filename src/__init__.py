"""
Transaction Risk & Fraud Detection System

An end-to-end fintech analytics system for assessing financial transaction risk
using statistical and machine learning models.
"""

__version__ = "1.0.0"
__author__ = "Your Name"
__email__ = "your.email@example.com"

from src.utils.logger import get_logger, logger
from src.utils.helpers import (
    generate_transaction_id,
    calculate_time_features,
    safe_division,
    calculate_statistical_features,
    hash_sensitive_data,
    round_decimal,
    validate_transaction_data,
    load_pickle,
    save_pickle,
    format_risk_score,
    timer,
    detect_outliers_iqr,
    create_batch_predictions,
    safe_json_serialize,
    DataValidationError,
    ModelPredictionError,
)

# Export main components
__all__ = [
    # Core components
    "data",
    "features",
    "models",
    "evaluation",
    "api",
    "utils",
    
    # Version info
    "__version__",
    "__author__",
    "__email__",
    
    # Logger
    "get_logger",
    "logger",
    
    # Helper functions
    "generate_transaction_id",
    "calculate_time_features",
    "safe_division",
    "calculate_statistical_features",
    "hash_sensitive_data",
    "round_decimal",
    "validate_transaction_data",
    "load_pickle",
    "save_pickle",
    "format_risk_score",
    "timer",
    "detect_outliers_iqr",
    "create_batch_predictions",
    "safe_json_serialize",
    "DataValidationError",
    "ModelPredictionError",
]

# Package metadata
PACKAGE_NAME = "transaction-risk-fraud-detection"
DESCRIPTION = "End-to-end fintech analytics system for financial transaction risk assessment"
KEYWORDS = ["fintech", "fraud-detection", "risk-scoring", "machine-learning"]

# Initialize package logger
package_logger = get_logger(__name__)
package_logger.info(f"Initializing {PACKAGE_NAME} v{__version__}")

# Check Python version
import sys
if sys.version_info < (3, 8):
    package_logger.warning(
        f"Python {sys.version} detected. Minimum required version is 3.8. "
        "Some features may not work correctly."
    )