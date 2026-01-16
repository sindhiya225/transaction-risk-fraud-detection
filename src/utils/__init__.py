"""
Utility package for Transaction Risk & Fraud Detection System.

This package provides:
- Configuration management
- Logging setup and management
- Helper functions and utilities
- Common constants and enums
"""

__version__ = "1.0.0"
__author__ = "Risk & Fraud Detection Team"
__email__ = "fraud-detection-team@yourcompany.com"

from .config import (
    load_config,
    save_config,
    get_config_value,
    update_config,
    validate_config,
    ConfigManager
)
from .logger import (
    setup_logger,
    get_logger,
    configure_logging,
    LogLevel,
    LogFormatter
)
from .helpers import (
    format_currency,
    format_timestamp,
    calculate_percentage,
    safe_divide,
    generate_id,
    validate_email,
    validate_phone,
    retry_operation,
    timer_decorator,
    memoize,
    chunk_list,
    flatten_dict,
    deep_update
)

__all__ = [
    'load_config',
    'save_config',
    'get_config_value',
    'update_config',
    'validate_config',
    'ConfigManager',
    'setup_logger',
    'get_logger',
    'configure_logging',
    'LogLevel',
    'LogFormatter',
    'format_currency',
    'format_timestamp',
    'calculate_percentage',
    'safe_divide',
    'generate_id',
    'validate_email',
    'validate_phone',
    'retry_operation',
    'timer_decorator',
    'memoize',
    'chunk_list',
    'flatten_dict',
    'deep_update'
]

# Initialize logging
import logging

logging.getLogger(__name__).addHandler(logging.NullHandler())

# Common constants
DEFAULT_CONFIG_PATH = "configs"
DEFAULT_LOG_LEVEL = "INFO"
DEFAULT_LOG_FORMAT = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
DEFAULT_DATE_FORMAT = "%Y-%m-%d %H:%M:%S"

# Version information
VERSION = "1.0.0"
API_VERSION = "v1"
SUPPORTED_PYTHON_VERSIONS = ["3.8", "3.9", "3.10", "3.11"]

# Feature flags
FEATURE_FLAGS = {
    "enable_explainability": True,
    "enable_monitoring": True,
    "enable_alerting": True,
    "enable_cache": True,
    "enable_batch_processing": True,
    "enable_streaming": False
}