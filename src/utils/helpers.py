"""
Utility helper functions for the transaction risk detection system.
"""

import json
import pickle
import gzip
import hashlib
import random
import string
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional, Tuple, Union
from pathlib import Path
import numpy as np
import pandas as pd
from decimal import Decimal, ROUND_HALF_UP
import warnings
from contextlib import contextmanager
import time


class DataValidationError(Exception):
    """Custom exception for data validation errors."""
    pass


class ModelPredictionError(Exception):
    """Custom exception for model prediction errors."""
    pass


def generate_transaction_id() -> str:
    """
    Generate a unique transaction ID.
    
    Returns:
        Unique transaction ID string
    """
    timestamp = datetime.utcnow().strftime("%Y%m%d%H%M%S%f")
    random_str = ''.join(random.choices(string.ascii_uppercase + string.digits, k=6))
    return f"TX{timestamp}{random_str}"


def calculate_time_features(transaction_time: datetime, 
                           reference_time: Optional[datetime] = None) -> Dict[str, Any]:
    """
    Calculate time-based features from transaction timestamp.
    
    Args:
        transaction_time: Transaction timestamp
        reference_time: Reference time (defaults to current UTC time)
        
    Returns:
        Dictionary of time-based features
    """
    if reference_time is None:
        reference_time = datetime.utcnow()
    
    time_diff = reference_time - transaction_time
    
    return {
        "hour_of_day": transaction_time.hour,
        "day_of_week": transaction_time.weekday(),  # 0=Monday, 6=Sunday
        "day_of_month": transaction_time.day,
        "month": transaction_time.month,
        "is_weekend": 1 if transaction_time.weekday() >= 5 else 0,
        "is_night": 1 if 0 <= transaction_time.hour < 6 else 0,
        "hours_since_reference": time_diff.total_seconds() / 3600,
        "days_since_reference": time_diff.days,
    }


def safe_division(numerator: float, denominator: float, default: float = 0.0) -> float:
    """
    Perform safe division to avoid division by zero.
    
    Args:
        numerator: Numerator value
        denominator: Denominator value
        default: Default value if denominator is zero
        
    Returns:
        Division result or default value
    """
    if denominator == 0:
        return default
    return numerator / denominator


def calculate_statistical_features(values: List[float]) -> Dict[str, float]:
    """
    Calculate statistical features from a list of values.
    
    Args:
        values: List of numerical values
        
    Returns:
        Dictionary of statistical features
    """
    if not values:
        return {
            "mean": 0.0,
            "std": 0.0,
            "min": 0.0,
            "max": 0.0,
            "median": 0.0,
            "iqr": 0.0,
        }
    
    values_array = np.array(values)
    
    return {
        "mean": float(np.mean(values_array)),
        "std": float(np.std(values_array)) if len(values) > 1 else 0.0,
        "min": float(np.min(values_array)),
        "max": float(np.max(values_array)),
        "median": float(np.median(values_array)),
        "iqr": float(np.percentile(values_array, 75) - np.percentile(values_array, 25)),
    }


def hash_sensitive_data(data: str, salt: Optional[str] = None) -> str:
    """
    Hash sensitive data using SHA-256 with optional salt.
    
    Args:
        data: Sensitive data string
        salt: Optional salt for additional security
        
    Returns:
        Hashed string
    """
    if salt:
        data = data + salt
    
    return hashlib.sha256(data.encode()).hexdigest()


def round_decimal(value: Union[float, Decimal], decimals: int = 2) -> Decimal:
    """
    Round decimal value to specified number of decimals.
    
    Args:
        value: Value to round
        decimals: Number of decimal places
        
    Returns:
        Rounded Decimal value
    """
    if isinstance(value, float):
        value = Decimal(str(value))
    
    return value.quantize(
        Decimal('1.' + '0' * decimals),
        rounding=ROUND_HALF_UP
    )


def validate_transaction_data(transaction: Dict[str, Any]) -> Tuple[bool, List[str]]:
    """
    Validate transaction data for required fields and constraints.
    
    Args:
        transaction: Transaction data dictionary
        
    Returns:
        Tuple of (is_valid, list_of_errors)
    """
    errors = []
    
    # Required fields
    required_fields = ['amount', 'currency', 'timestamp', 'merchant_id', 'user_id']
    for field in required_fields:
        if field not in transaction:
            errors.append(f"Missing required field: {field}")
    
    # Amount validation
    if 'amount' in transaction:
        amount = transaction['amount']
        if not isinstance(amount, (int, float, Decimal)):
            errors.append("Amount must be numeric")
        elif amount <= 0:
            errors.append("Amount must be positive")
        elif amount > 1000000:  # Example limit
            errors.append("Amount exceeds maximum limit")
    
    # Timestamp validation
    if 'timestamp' in transaction:
        timestamp = transaction['timestamp']
        if isinstance(timestamp, str):
            try:
                datetime.fromisoformat(timestamp.replace('Z', '+00:00'))
            except ValueError:
                errors.append("Invalid timestamp format")
        elif not isinstance(timestamp, datetime):
            errors.append("Timestamp must be datetime object or ISO format string")
    
    # Currency validation
    if 'currency' in transaction:
        currency = transaction['currency']
        valid_currencies = ['USD', 'EUR', 'GBP', 'JPY', 'CAD', 'AUD']
        if currency not in valid_currencies:
            errors.append(f"Invalid currency. Must be one of: {valid_currencies}")
    
    return len(errors) == 0, errors


def load_pickle(filepath: Union[str, Path]) -> Any:
    """
    Load object from pickle file with error handling.
    
    Args:
        filepath: Path to pickle file
        
    Returns:
        Unpickled object
        
    Raises:
        FileNotFoundError: If file doesn't exist
        pickle.UnpicklingError: If file cannot be unpickled
    """
    filepath = Path(filepath)
    
    if not filepath.exists():
        raise FileNotFoundError(f"File not found: {filepath}")
    
    try:
        if filepath.suffix == '.gz':
            with gzip.open(filepath, 'rb') as f:
                return pickle.load(f)
        else:
            with open(filepath, 'rb') as f:
                return pickle.load(f)
    except Exception as e:
        raise pickle.UnpicklingError(f"Failed to unpickle {filepath}: {e}")


def save_pickle(obj: Any, filepath: Union[str, Path], compress: bool = True) -> None:
    """
    Save object to pickle file.
    
    Args:
        obj: Object to pickle
        filepath: Path to save pickle file
        compress: Whether to compress with gzip
    """
    filepath = Path(filepath)
    filepath.parent.mkdir(parents=True, exist_ok=True)
    
    try:
        if compress:
            filepath = filepath.with_suffix('.pkl.gz')
            with gzip.open(filepath, 'wb') as f:
                pickle.dump(obj, f, protocol=pickle.HIGHEST_PROTOCOL)
        else:
            with open(filepath, 'wb') as f:
                pickle.dump(obj, f, protocol=pickle.HIGHEST_PROTOCOL)
    except Exception as e:
        raise IOError(f"Failed to pickle to {filepath}: {e}")


def format_risk_score(score: float, threshold: float = 0.5) -> Dict[str, Any]:
    """
    Format risk score with interpretation.
    
    Args:
        score: Risk score between 0 and 1
        threshold: Decision threshold
        
    Returns:
        Dictionary with formatted score and interpretation
    """
    if score < 0 or score > 1:
        raise ValueError("Risk score must be between 0 and 1")
    
    # Define risk bands
    if score < 0.2:
        band = "Very Low"
        color = "green"
    elif score < 0.4:
        band = "Low"
        color = "lightgreen"
    elif score < 0.6:
        band = "Medium"
        color = "yellow"
    elif score < 0.8:
        band = "High"
        color = "orange"
    else:
        band = "Very High"
        color = "red"
    
    return {
        "score": round(score, 4),
        "band": band,
        "color": color,
        "is_high_risk": score >= threshold,
        "threshold": threshold,
        "confidence": 1 - abs(score - threshold) * 2,
    }


@contextmanager
def timer(name: str):
    """
    Context manager for timing code execution.
    
    Args:
        name: Name for the timer
        
    Usage:
        with timer("processing"):
            # code to time
    """
    start_time = time.time()
    try:
        yield
    finally:
        elapsed = time.time() - start_time
        print(f"[{name}] Elapsed time: {elapsed:.4f} seconds")


def detect_outliers_iqr(data: List[float], multiplier: float = 1.5) -> List[bool]:
    """
    Detect outliers using the Interquartile Range (IQR) method.
    
    Args:
        data: List of numerical values
        multiplier: IQR multiplier for outlier detection
        
    Returns:
        List of boolean values indicating outliers
    """
    if len(data) < 4:
        return [False] * len(data)
    
    q1 = np.percentile(data, 25)
    q3 = np.percentile(data, 75)
    iqr = q3 - q1
    
    lower_bound = q1 - multiplier * iqr
    upper_bound = q3 + multiplier * iqr
    
    return [x < lower_bound or x > upper_bound for x in data]


def create_batch_predictions(transactions: List[Dict[str, Any]], 
                            batch_size: int = 100) -> List[List[Dict[str, Any]]]:
    """
    Create batches of transactions for batch prediction.
    
    Args:
        transactions: List of transaction dictionaries
        batch_size: Maximum batch size
        
    Returns:
        List of transaction batches
    """
    return [transactions[i:i + batch_size] 
            for i in range(0, len(transactions), batch_size)]


def get_memory_usage(obj: Any) -> int:
    """
    Estimate memory usage of an object in bytes.
    
    Args:
        obj: Any Python object
        
    Returns:
        Estimated memory usage in bytes
    """
    import sys
    return sys.getsizeof(obj)


def safe_json_serialize(obj: Any) -> Any:
    """
    Safely serialize objects to JSON.
    
    Args:
        obj: Object to serialize
        
    Returns:
        JSON-serializable object
    """
    if isinstance(obj, (np.integer, np.int64)):
        return int(obj)
    elif isinstance(obj, (np.floating, np.float64)):
        return float(obj)
    elif isinstance(obj, np.ndarray):
        return obj.tolist()
    elif isinstance(obj, pd.Timestamp):
        return obj.isoformat()
    elif isinstance(obj, datetime):
        return obj.isoformat()
    elif isinstance(obj, Decimal):
        return float(obj)
    elif isinstance(obj, pd.DataFrame):
        return obj.to_dict(orient='records')
    elif isinstance(obj, pd.Series):
        return obj.to_dict()
    elif hasattr(obj, 'to_dict'):
        return obj.to_dict()
    else:
        return str(obj)


# Example usage of the helper functions
if __name__ == "__main__":
    # Generate transaction ID
    tx_id = generate_transaction_id()
    print(f"Generated Transaction ID: {tx_id}")
    
    # Calculate time features
    tx_time = datetime.now()
    time_features = calculate_time_features(tx_time)
    print(f"Time Features: {time_features}")
    
    # Validate transaction data
    sample_tx = {
        'amount': 100.50,
        'currency': 'USD',
        'timestamp': tx_time.isoformat(),
        'merchant_id': 'M123',
        'user_id': 'U456'
    }
    is_valid, errors = validate_transaction_data(sample_tx)
    print(f"Is valid: {is_valid}, Errors: {errors}")
    
    # Format risk score
    risk_info = format_risk_score(0.75)
    print(f"Risk Info: {risk_info}")