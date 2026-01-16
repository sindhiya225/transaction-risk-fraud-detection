"""
Data processing package for Transaction Risk & Fraud Detection System.

This package provides modules for:
- Data loading and validation
- Feature engineering
- Data preprocessing
- Feature store management
"""

__version__ = "1.0.0"
__author__ = "Risk & Fraud Detection Team"
__email__ = "fraud-detection-team@yourcompany.com"

from .data_loader import TransactionDataLoader
from .preprocessing import DataPreprocessor
from .feature_engineering import TransactionFeatureEngineer
from .feature_store import FeatureStore

__all__ = [
    'TransactionDataLoader',
    'DataPreprocessor',
    'TransactionFeatureEngineer',
    'FeatureStore'
]

# Initialize logging
import logging

logging.getLogger(__name__).addHandler(logging.NullHandler())

# Configuration defaults
DEFAULT_DATA_CONFIG = {
    "required_columns": [
        'transaction_id',
        'timestamp',
        'amount',
        'merchant_id',
        'customer_id',
        'transaction_type',
        'currency',
        'device_type',
        'ip_address',
        'location',
        'is_fraud'
    ],
    "categorical_columns": [
        'transaction_type',
        'currency',
        'device_type',
        'merchant_category',
        'location'
    ],
    "numerical_columns": [
        'amount',
        'customer_age_days',
        'customer_total_transactions',
        'customer_avg_amount',
        'time_since_last_tx'
    ],
    "datetime_columns": ['timestamp'],
    "id_columns": ['transaction_id', 'customer_id', 'merchant_id'],
    "target_column": 'is_fraud',
    "test_size": 0.2,
    "random_state": 42,
    "time_based_split": True
}