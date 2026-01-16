"""
Logging configuration for the transaction risk detection system.
"""

import logging
import sys
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Optional
import json
from datetime import datetime


class JSONFormatter(logging.Formatter):
    """Custom JSON formatter for structured logging."""
    
    def format(self, record):
        log_record = {
            "timestamp": datetime.utcnow().isoformat() + "Z",
            "level": record.levelname,
            "logger": record.name,
            "module": record.module,
            "function": record.funcName,
            "line": record.lineno,
            "message": record.getMessage(),
        }
        
        # Add exception info if present
        if record.exc_info:
            log_record["exception"] = self.formatException(record.exc_info)
        
        # Add extra fields if present
        if hasattr(record, "extra"):
            log_record.update(record.extra)
        
        return json.dumps(log_record)


class RiskLogger:
    """Centralized logging utility for the risk detection system."""
    
    _instance = None
    
    def __new__(cls):
        if cls._instance is None:
            cls._instance = super(RiskLogger, cls).__new__(cls)
            cls._instance._initialized = False
        return cls._instance
    
    def __init__(self):
        if self._initialized:
            return
        
        self.log_level = logging.INFO
        self.log_dir = Path("logs")
        self.log_dir.mkdir(exist_ok=True)
        
        self._setup_loggers()
        self._initialized = True
    
    def _setup_loggers(self):
        """Configure all loggers for the application."""
        
        # Root logger
        self.root_logger = logging.getLogger()
        self.root_logger.setLevel(self.log_level)
        
        # Remove existing handlers
        for handler in self.root_logger.handlers[:]:
            self.root_logger.removeHandler(handler)
        
        # Console handler
        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setLevel(self.log_level)
        console_formatter = logging.Formatter(
            '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
        )
        console_handler.setFormatter(console_formatter)
        self.root_logger.addHandler(console_handler)
        
        # File handler with rotation
        file_handler = RotatingFileHandler(
            self.log_dir / "risk_detection.log",
            maxBytes=10485760,  # 10MB
            backupCount=10
        )
        file_handler.setLevel(self.log_level)
        file_formatter = JSONFormatter()
        file_handler.setFormatter(file_formatter)
        self.root_logger.addHandler(file_handler)
        
        # Error file handler
        error_handler = RotatingFileHandler(
            self.log_dir / "errors.log",
            maxBytes=10485760,
            backupCount=10
        )
        error_handler.setLevel(logging.ERROR)
        error_handler.setFormatter(file_formatter)
        self.root_logger.addHandler(error_handler)
        
        # Set logging levels for specific loggers
        logging.getLogger("uvicorn").setLevel(logging.WARNING)
        logging.getLogger("fastapi").setLevel(logging.WARNING)
        logging.getLogger("sqlalchemy").setLevel(logging.WARNING)
    
    def get_logger(self, name: str) -> logging.Logger:
        """
        Get a logger instance with the given name.
        
        Args:
            name: Logger name (usually __name__)
            
        Returns:
            Configured logger instance
        """
        return logging.getLogger(name)
    
    def set_level(self, level: str):
        """
        Set the logging level for all handlers.
        
        Args:
            level: Logging level (DEBUG, INFO, WARNING, ERROR, CRITICAL)
        """
        level = getattr(logging, level.upper())
        self.log_level = level
        self.root_logger.setLevel(level)
        for handler in self.root_logger.handlers:
            handler.setLevel(level)
    
    def log_transaction(self, transaction_id: str, features: dict, 
                       risk_score: float, prediction: int, 
                       model_version: str, additional_info: Optional[dict] = None):
        """
        Log transaction processing details.
        
        Args:
            transaction_id: Unique transaction identifier
            features: Dictionary of transaction features
            risk_score: Calculated risk score (0-1)
            prediction: Binary prediction (0=legitimate, 1=fraud)
            model_version: Model version used for prediction
            additional_info: Additional logging information
        """
        logger = self.get_logger("transaction")
        
        log_data = {
            "transaction_id": transaction_id,
            "risk_score": risk_score,
            "prediction": prediction,
            "model_version": model_version,
            "features": features,
            "extra": additional_info or {}
        }
        
        if prediction == 1:  # Fraudulent transaction
            logger.warning("Fraudulent transaction detected", extra=log_data)
        else:
            logger.info("Transaction processed", extra=log_data)
    
    def log_model_training(self, model_name: str, metrics: dict, 
                          parameters: dict, dataset_info: dict):
        """
        Log model training details.
        
        Args:
            model_name: Name of the trained model
            metrics: Evaluation metrics
            parameters: Model parameters
            dataset_info: Information about training dataset
        """
        logger = self.get_logger("training")
        
        log_data = {
            "model_name": model_name,
            "metrics": metrics,
            "parameters": parameters,
            "dataset_info": dataset_info,
            "timestamp": datetime.utcnow().isoformat() + "Z"
        }
        
        logger.info("Model training completed", extra=log_data)
    
    def log_api_request(self, endpoint: str, method: str, status_code: int,
                       response_time: float, client_ip: str, 
                       user_id: Optional[str] = None):
        """
        Log API request details.
        
        Args:
            endpoint: API endpoint
            method: HTTP method
            status_code: Response status code
            response_time: Response time in seconds
            client_ip: Client IP address
            user_id: User identifier (if authenticated)
        """
        logger = self.get_logger("api")
        
        log_data = {
            "endpoint": endpoint,
            "method": method,
            "status_code": status_code,
            "response_time": response_time,
            "client_ip": client_ip,
            "user_id": user_id,
            "timestamp": datetime.utcnow().isoformat() + "Z"
        }
        
        level = logging.ERROR if status_code >= 500 else (
            logging.WARNING if status_code >= 400 else logging.INFO
        )
        
        logger.log(level, "API request processed", extra=log_data)


# Singleton instance
logger = RiskLogger()


def get_logger(name: str) -> logging.Logger:
    """
    Convenience function to get a logger instance.
    
    Args:
        name: Logger name
        
    Returns:
        Configured logger instance
    """
    return logger.get_logger(name)


# Create module-level logger
module_logger = get_logger(__name__)