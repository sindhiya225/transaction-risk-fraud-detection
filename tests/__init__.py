"""
Test suite for Transaction Risk & Fraud Detection System.

This package contains unit tests, integration tests, and performance tests
for the fraud detection system.
"""

import sys
from pathlib import Path

# Add src to path for imports
src_path = Path(__file__).parent.parent
if src_path not in sys.path:
    sys.path.insert(0, str(src_path))

__version__ = "1.0.0"
__all__ = [
    "test_data",
    "test_features",
    "test_models",
    "test_api",
]

# Test configuration
TEST_DATA_DIR = Path(__file__).parent / "test_data"
TEST_MODELS_DIR = Path(__file__).parent / "test_models"
TEST_LOGS_DIR = Path(__file__).parent / "test_logs"

# Create test directories if they don't exist
TEST_DATA_DIR.mkdir(exist_ok=True)
TEST_MODELS_DIR.mkdir(exist_ok=True)
TEST_LOGS_DIR.mkdir(exist_ok=True)

# Test constants
SAMPLE_TRANSACTION = {
    "transaction_id": "TEST_TX_001",
    "amount": 150.75,
    "currency": "USD",
    "timestamp": "2024-01-15T14:30:00Z",
    "merchant_id": "M123456",
    "user_id": "U789012",
    "merchant_category": "electronics",
    "user_age": 35,
    "user_income": 75000,
    "device_type": "mobile",
    "ip_address": "192.168.1.100",
    "location": "New York, US",
}

VALIDATION_TEST_CASES = [
    {
        "name": "valid_transaction",
        "data": SAMPLE_TRANSACTION,
        "expected_valid": True,
        "expected_errors": [],
    },
    {
        "name": "missing_amount",
        "data": {k: v for k, v in SAMPLE_TRANSACTION.items() if k != "amount"},
        "expected_valid": False,
        "expected_errors": ["Missing required field: amount"],
    },
    {
        "name": "negative_amount",
        "data": {**SAMPLE_TRANSACTION, "amount": -50.0},
        "expected_valid": False,
        "expected_errors": ["Amount must be positive"],
    },
    {
        "name": "invalid_currency",
        "data": {**SAMPLE_TRANSACTION, "currency": "XYZ"},
        "expected_valid": False,
        "expected_errors": ["Invalid currency. Must be one of: ['USD', 'EUR', 'GBP', 'JPY', 'CAD', 'AUD']"],
    },
    {
        "name": "invalid_timestamp",
        "data": {**SAMPLE_TRANSACTION, "timestamp": "not-a-timestamp"},
        "expected_valid": False,
        "expected_errors": ["Invalid timestamp format"],
    },
]

MODEL_TEST_CASES = [
    {
        "name": "low_risk_transaction",
        "features": {
            "amount": 25.50,
            "hour_of_day": 14,
            "day_of_week": 2,
            "transaction_count_24h": 3,
            "avg_transaction_amount": 45.75,
            "distance_from_home": 5.2,
            "device_match": 1,
            "previous_chargebacks": 0,
        },
        "expected_risk_low": True,
    },
    {
        "name": "high_risk_transaction",
        "features": {
            "amount": 1250.00,
            "hour_of_day": 3,
            "day_of_week": 6,
            "transaction_count_24h": 15,
            "avg_transaction_amount": 85.20,
            "distance_from_home": 250.5,
            "device_match": 0,
            "previous_chargebacks": 2,
        },
        "expected_risk_low": False,
    },
]

API_TEST_CASES = [
    {
        "name": "single_prediction",
        "endpoint": "/predict",
        "method": "POST",
        "data": {"transactions": [SAMPLE_TRANSACTION]},
        "expected_status": 200,
    },
    {
        "name": "batch_prediction",
        "endpoint": "/predict/batch",
        "method": "POST",
        "data": {"transactions": [SAMPLE_TRANSACTION] * 5},
        "expected_status": 200,
    },
    {
        "name": "health_check",
        "endpoint": "/health",
        "method": "GET",
        "data": {},
        "expected_status": 200,
    },
]

# Test utilities
def create_test_transaction(**kwargs) -> dict:
    """
    Create a test transaction with default values that can be overridden.
    
    Args:
        **kwargs: Transaction attributes to override
        
    Returns:
        Test transaction dictionary
    """
    default_transaction = SAMPLE_TRANSACTION.copy()
    default_transaction["transaction_id"] = f"TEST_TX_{kwargs.get('counter', 1):03d}"
    default_transaction.update(kwargs)
    return default_transaction


def assert_dict_contains(expected: dict, actual: dict, path: str = "") -> None:
    """
    Assert that actual dictionary contains all items from expected dictionary.
    
    Args:
        expected: Dictionary with expected items
        actual: Dictionary to check
        path: Current path for error messages
        
    Raises:
        AssertionError: If actual doesn't contain expected items
    """
    for key, expected_value in expected.items():
        current_path = f"{path}.{key}" if path else key
        
        assert key in actual, f"Missing key: {current_path}"
        
        if isinstance(expected_value, dict) and isinstance(actual[key], dict):
            assert_dict_contains(expected_value, actual[key], current_path)
        elif expected_value != actual[key]:
            raise AssertionError(
                f"Mismatch at {current_path}: "
                f"expected {expected_value}, got {actual[key]}"
            )


def assert_risk_score_valid(risk_score: float) -> None:
    """
    Assert that risk score is valid (between 0 and 1).
    
    Args:
        risk_score: Risk score to validate
        
    Raises:
        AssertionError: If risk score is invalid
    """
    assert isinstance(risk_score, (int, float)), "Risk score must be numeric"
    assert 0 <= risk_score <= 1, f"Risk score must be between 0 and 1, got {risk_score}"


def assert_prediction_valid(prediction: dict) -> None:
    """
    Assert that prediction dictionary has valid structure.
    
    Args:
        prediction: Prediction dictionary to validate
        
    Raises:
        AssertionError: If prediction is invalid
    """
    required_keys = ["transaction_id", "risk_score", "prediction", "model_version"]
    for key in required_keys:
        assert key in prediction, f"Missing required key in prediction: {key}"
    
    assert_risk_score_valid(prediction["risk_score"])
    
    assert prediction["prediction"] in [0, 1], "Prediction must be 0 or 1"
    assert isinstance(prediction["model_version"], str), "Model version must be string"


# Cleanup function for tests
def cleanup_test_files() -> None:
    """
    Clean up test files and directories.
    """
    import shutil
    
    for test_dir in [TEST_DATA_DIR, TEST_MODELS_DIR, TEST_LOGS_DIR]:
        if test_dir.exists():
            shutil.rmtree(test_dir)
        test_dir.mkdir(exist_ok=True)


# Import test modules
from tests import test_data
from tests import test_features
from tests import test_models
from tests import test_api

# Export test functions
__all__ += [
    "create_test_transaction",
    "assert_dict_contains",
    "assert_risk_score_valid",
    "assert_prediction_valid",
    "cleanup_test_files",
    "TEST_DATA_DIR",
    "TEST_MODELS_DIR",
    "TEST_LOGS_DIR",
    "SAMPLE_TRANSACTION",
    "VALIDATION_TEST_CASES",
    "MODEL_TEST_CASES",
    "API_TEST_CASES",
]