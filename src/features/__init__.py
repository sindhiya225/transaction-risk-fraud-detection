"""
Features package for Transaction Risk & Fraud Detection System.

This package provides modules for:
- Feature building and engineering
- Feature store management
- Feature versioning and catalog
- Feature validation and monitoring
"""

__version__ = "1.0.0"
__author__ = "Risk & Fraud Detection Team"
__email__ = "fraud-detection-team@yourcompany.com"

from .feature_builder import (
    FeatureBuilder,
    FeaturePipeline,
    FeatureTransformer,
    create_feature_signature
)
from .feature_store import (
    FeatureStore,
    RedisFeatureStore,
    DatabaseFeatureStore,
    FeatureCatalog
)

__all__ = [
    'FeatureBuilder',
    'FeaturePipeline',
    'FeatureTransformer',
    'create_feature_signature',
    'FeatureStore',
    'RedisFeatureStore',
    'DatabaseFeatureStore',
    'FeatureCatalog'
]

# Initialize logging
import logging

logging.getLogger(__name__).addHandler(logging.NullHandler())

# Default configuration
DEFAULT_FEATURE_CONFIG = {
    "feature_store": {
        "type": "redis",
        "redis_host": "localhost",
        "redis_port": 6379,
        "redis_db": 0,
        "ttl_seconds": 86400
    },
    "feature_groups": {
        "basic": ["amount_log", "amount_squared", "transaction_type_encoded"],
        "time": ["transaction_hour", "is_weekend", "is_business_hours"],
        "customer": ["customer_avg_amount", "time_since_last_tx"],
        "merchant": ["merchant_historical_fraud_rate"],
        "pattern": ["is_unusual_location", "is_high_amount"]
    },
    "validation": {
        "null_threshold": 0.1,
        "drift_threshold": 0.1,
        "correlation_threshold": 0.95
    }
}