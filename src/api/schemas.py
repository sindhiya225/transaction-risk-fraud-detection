"""
Pydantic schemas for API request/response validation.
"""
from pydantic import BaseModel, Field, validator, constr
from typing import List, Optional, Dict, Any, Union
from datetime import datetime
from enum import Enum
import re


class TransactionType(str, Enum):
    """Transaction type enumeration."""
    ONLINE = "online"
    IN_STORE = "in-store"
    ATM = "atm"
    MOBILE = "mobile"
    RECURRING = "recurring"


class DeviceType(str, Enum):
    """Device type enumeration."""
    MOBILE = "mobile"
    DESKTOP = "desktop"
    TABLET = "tablelet"
    UNKNOWN = "unknown"


class CurrencyCode(str, Enum):
    """Currency code enumeration."""
    USD = "USD"
    EUR = "EUR"
    GBP = "GBP"
    JPY = "JPY"
    CAD = "CAD"
    AUD = "AUD"
    CHF = "CHF"
    CNY = "CNY"


class MerchantCategory(str, Enum):
    """Merchant category enumeration."""
    ELECTRONICS = "electronics"
    CLOTHING = "clothing"
    GROCERIES = "groceries"
    ENTERTAINMENT = "entertainment"
    TRAVEL = "travel"
    UTILITIES = "utilities"
    SERVICES = "services"
    LUXURY = "luxury"
    HEALTHCARE = "healthcare"
    EDUCATION = "education"
    OTHER = "other"


class RiskLevel(str, Enum):
    """Risk level enumeration."""
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


class FeatureContribution(BaseModel):
    """Feature contribution for explanation."""
    feature: str = Field(..., description="Feature name")
    value: Union[float, int, str] = Field(..., description="Feature value")
    contribution: float = Field(..., description="SHAP contribution value")
    direction: str = Field("neutral", description="Direction of contribution")
    
    class Config:
        schema_extra = {
            "example": {
                "feature": "amount_log",
                "value": 7.31,
                "contribution": 0.245,
                "direction": "increases"
            }
        }


class TransactionRequest(BaseModel):
    """Request schema for single transaction prediction."""
    transaction_id: constr(min_length=1, max_length=50) = Field(
        ..., description="Unique transaction identifier"
    )
    timestamp: Optional[datetime] = Field(
        None, description="Transaction timestamp (ISO 8601)"
    )
    amount: float = Field(
        ..., gt=0, description="Transaction amount (must be positive)"
    )
    customer_id: constr(min_length=1, max_length=50) = Field(
        ..., description="Customer identifier"
    )
    merchant_id: constr(min_length=1, max_length=50) = Field(
        ..., description="Merchant identifier"
    )
    merchant_category: MerchantCategory = Field(
        ..., description="Merchant category"
    )
    transaction_type: TransactionType = Field(
        ..., description="Type of transaction"
    )
    currency: CurrencyCode = Field(
        ..., description="Currency code"
    )
    device_type: DeviceType = Field(
        ..., description="Device used for transaction"
    )
    ip_address: Optional[constr(max_length=45)] = Field(
        None, description="IP address (IPv4 or IPv6)"
    )
    location: constr(min_length=2, max_length=2) = Field(
        ..., description="Country code (ISO 3166-1 alpha-2)"
    )
    customer_age_days: Optional[int] = Field(
        None, ge=0, description="Customer account age in days"
    )
    customer_total_transactions: Optional[int] = Field(
        None, ge=0, description="Total transactions by customer"
    )
    customer_avg_amount: Optional[float] = Field(
        None, ge=0, description="Customer's average transaction amount"
    )
    time_since_last_tx: Optional[float] = Field(
        None, ge=0, description="Time since last transaction in seconds"
    )
    is_unusual_location: Optional[bool] = Field(
        None, description="Whether location is unusual for customer"
    )
    is_unusual_hour: Optional[bool] = Field(
        None, description="Whether transaction hour is unusual"
    )
    
    @validator('ip_address')
    def validate_ip_address(cls, v):
        if v is None:
            return v
        
        # Simple IP validation
        ipv4_pattern = r'^(\d{1,3}\.){3}\d{1,3}$'
        ipv6_pattern = r'^([0-9a-fA-F]{1,4}:){7}[0-9a-fA-F]{1,4}$'
        
        if not (re.match(ipv4_pattern, v) or re.match(ipv6_pattern, v)):
            raise ValueError('Invalid IP address format')
        
        # Additional validation for IPv4
        if '.' in v:
            parts = v.split('.')
            if any(int(part) > 255 for part in parts):
                raise ValueError('Invalid IPv4 address')
        
        return v
    
    @validator('location')
    def validate_country_code(cls, v):
        # In production, validate against ISO 3166-1 alpha-2 codes
        valid_codes = {'US', 'GB', 'DE', 'FR', 'CA', 'AU', 'JP', 'CN', 'IN', 'BR'}
        if v.upper() not in valid_codes:
            raise ValueError('Invalid country code')
        return v.upper()
    
    class Config:
        schema_extra = {
            "example": {
                "transaction_id": "TX_123456789",
                "timestamp": "2024-01-15T10:30:00Z",
                "amount": 1500.75,
                "customer_id": "CUST_00123",
                "merchant_id": "MERCH_0456",
                "merchant_category": "electronics",
                "transaction_type": "online",
                "currency": "USD",
                "device_type": "mobile",
                "ip_address": "192.168.1.100",
                "location": "US",
                "customer_age_days": 180,
                "customer_total_transactions": 45,
                "customer_avg_amount": 250.50,
                "time_since_last_tx": 3600,
                "is_unusual_location": False,
                "is_unusual_hour": True
            }
        }


class RiskPredictionResponse(BaseModel):
    """Response schema for risk prediction."""
    transaction_id: str = Field(..., description="Transaction identifier")
    risk_score: float = Field(
        ..., ge=0, le=1, description="Risk score between 0 and 1"
    )
    prediction: int = Field(
        ..., ge=0, le=1, description="Binary prediction (0=legitimate, 1=fraud)"
    )
    explanation: Optional[Dict[str, Any]] = Field(
        None, description="SHAP-based explanation of prediction"
    )
    feature_contributions: Optional[List[FeatureContribution]] = Field(
        None, description="Top feature contributions"
    )
    confidence: float = Field(
        ..., ge=0, le=1, description="Prediction confidence score"
    )
    model_version: str = Field(..., description="Model version identifier")
    timestamp: datetime = Field(..., description="Prediction timestamp")
    recommended_action: Optional[str] = Field(
        None, description="Recommended action based on risk level"
    )
    
    @validator('recommended_action')
    def set_recommended_action(cls, v, values):
        if v is not None:
            return v
        
        # Auto-set based on risk score
        risk_score = values.get('risk_score', 0)
        if risk_score < 0.3:
            return "allow"
        elif risk_score < 0.7:
            return "monitor"
        elif risk_score < 0.9:
            return "review_manually"
        else:
            return "block_and_investigate"
    
    class Config:
        schema_extra = {
            "example": {
                "transaction_id": "TX_123456789",
                "risk_score": 0.723,
                "prediction": 1,
                "confidence": 0.892,
                "model_version": "1.0.0",
                "timestamp": "2024-01-15T10:30:01Z",
                "recommended_action": "review_manually"
            }
        }


class BatchPredictionRequest(BaseModel):
    """Request schema for batch prediction."""
    transactions: List[TransactionRequest] = Field(
        ..., description="List of transactions to analyze"
    )
    batch_id: Optional[str] = Field(
        None, description="Optional batch identifier for tracking"
    )
    include_explanations: bool = Field(
        False, description="Whether to include explanations for each prediction"
    )
    
    @validator('transactions')
    def validate_batch_size(cls, v):
        if len(v) > 1000:
            raise ValueError('Batch size cannot exceed 1000 transactions')
        return v
    
    class Config:
        schema_extra = {
            "example": {
                "transactions": [
                    {
                        "transaction_id": "TX_001",
                        "amount": 50.00,
                        "customer_id": "CUST_001",
                        "merchant_id": "MERCH_001",
                        "merchant_category": "groceries",
                        "transaction_type": "in-store",
                        "currency": "USD",
                        "device_type": "desktop",
                        "location": "US"
                    }
                ],
                "batch_id": "BATCH_20240115_001",
                "include_explanations": False
            }
        }


class ModelInfoResponse(BaseModel):
    """Response schema for model information."""
    model_type: str = Field(..., description="Type of model")
    model_version: str = Field(..., description="Model version")
    features_used: List[str] = Field(
        ..., description="List of features used by the model"
    )
    performance_metrics: Dict[str, float] = Field(
        ..., description="Model performance metrics"
    )
    load_time: Optional[datetime] = Field(
        None, description="When the model was loaded"
    )
    training_date: Optional[str] = Field(
        None, description="Date when model was trained"
    )
    
    class Config:
        schema_extra = {
            "example": {
                "model_type": "XGBClassifier",
                "model_version": "1.0.0",
                "features_used": [
                    "amount_log",
                    "transaction_hour",
                    "customer_avg_amount",
                    "is_unusual_location"
                ],
                "performance_metrics": {
                    "auc": 0.953,
                    "precision": 0.921,
                    "recall": 0.879,
                    "f1": 0.899
                },
                "load_time": "2024-01-15T08:00:00Z",
                "training_date": "2024-01-14"
            }
        }


class HealthCheckResponse(BaseModel):
    """Response schema for health check."""
    status: str = Field(..., description="Overall system status")
    model_status: str = Field(..., description="Model loading status")
    timestamp: datetime = Field(..., description="Check timestamp")
    version: str = Field(..., description="API version")
    uptime_seconds: Optional[float] = Field(
        None, description="System uptime in seconds"
    )
    dependencies: Optional[Dict[str, str]] = Field(
        None, description="Status of system dependencies"
    )
    
    class Config:
        schema_extra = {
            "example": {
                "status": "healthy",
                "model_status": "loaded",
                "timestamp": "2024-01-15T10:30:00Z",
                "version": "1.0.0",
                "uptime_seconds": 86400.5,
                "dependencies": {
                    "database": "connected",
                    "cache": "connected",
                    "model": "loaded"
                }
            }
        }


class ExplanationResponse(BaseModel):
    """Response schema for prediction explanation."""
    transaction_id: str = Field(..., description="Transaction identifier")
    explanation: Dict[str, Any] = Field(
        ..., description="Detailed explanation object"
    )
    timestamp: datetime = Field(..., description="Explanation timestamp")
    
    class Config:
        schema_extra = {
            "example": {
                "transaction_id": "TX_123456789",
                "explanation": {
                    "shap_values": {
                        "feature_names": ["amount_log", "is_unusual_location"],
                        "values": [0.245, 0.182],
                        "base_value": 0.15
                    },
                    "summary": "Transaction flagged due to high amount and unusual timing."
                },
                "timestamp": "2024-01-15T10:30:01Z"
            }
        }


class ErrorResponse(BaseModel):
    """Response schema for errors."""
    error: Dict[str, Any] = Field(
        ..., description="Error details"
    )
    
    class Config:
        schema_extra = {
            "example": {
                "error": {
                    "code": "VALIDATION_ERROR",
                    "message": "Invalid transaction amount",
                    "details": {
                        "field": "amount",
                        "issue": "Amount must be positive"
                    },
                    "timestamp": "2024-01-15T10:30:00Z",
                    "request_id": "REQ_123456789"
                }
            }
        }


class AlertResponse(BaseModel):
    """Response schema for alerts."""
    id: str = Field(..., description="Alert identifier")
    type: str = Field(..., description="Alert type")
    severity: str = Field(..., description="Alert severity")
    title: str = Field(..., description="Alert title")
    message: str = Field(..., description="Alert message")
    timestamp: datetime = Field(..., description="Alert timestamp")
    acknowledged: bool = Field(..., description="Whether alert is acknowledged")
    resolved: bool = Field(..., description="Whether alert is resolved")
    metadata: Optional[Dict[str, Any]] = Field(
        None, description="Alert metadata"
    )
    
    class Config:
        schema_extra = {
            "example": {
                "id": "ALERT_20240115_103000_001",
                "type": "HIGH_RISK_TRANSACTION",
                "severity": "WARNING",
                "title": "High Risk Transaction Detected",
                "message": "Transaction TX_123 scored 0.85 risk",
                "timestamp": "2024-01-15T10:30:00Z",
                "acknowledged": False,
                "resolved": False,
                "metadata": {
                    "transaction_id": "TX_123",
                    "risk_score": 0.85,
                    "amount": 1500.75
                }
            }
        }


class StatisticsResponse(BaseModel):
    """Response schema for statistics."""
    total_predictions: int = Field(
        ..., description="Total number of predictions made"
    )
    fraud_predictions: int = Field(
        ..., description="Number of fraud predictions"
    )
    fraud_rate: float = Field(
        ..., description="Fraud prediction rate"
    )
    average_risk_score: float = Field(
        ..., description="Average risk score across all predictions"
    )
    average_response_time_ms: float = Field(
        ..., description="Average response time in milliseconds"
    )
    model_accuracy: Optional[float] = Field(
        None, description="Model accuracy (if available)"
    )
    model_precision: Optional[float] = Field(
        None, description="Model precision (if available)"
    )
    model_recall: Optional[float] = Field(
        None, description="Model recall (if available)"
    )
    time_period_days: int = Field(
        ..., description="Time period covered in days"
    )
    timestamp: datetime = Field(..., description="Statistics timestamp")
    
    class Config:
        schema_extra = {
            "example": {
                "total_predictions": 125430,
                "fraud_predictions": 1254,
                "fraud_rate": 0.01,
                "average_risk_score": 0.15,
                "average_response_time_ms": 45,
                "model_accuracy": 0.991,
                "model_precision": 0.921,
                "model_recall": 0.879,
                "time_period_days": 7,
                "timestamp": "2024-01-15T10:30:00Z"
            }
        }


class RetrainResponse(BaseModel):
    """Response schema for retraining."""
    message: str = Field(..., description="Retraining status message")
    job_id: str = Field(..., description="Retraining job identifier")
    timestamp: datetime = Field(..., description="Request timestamp")
    estimated_completion: Optional[str] = Field(
        None, description="Estimated completion time"
    )
    
    class Config:
        schema_extra = {
            "example": {
                "message": "Model retraining started in background",
                "job_id": "TRAIN_20240115_103000",
                "timestamp": "2024-01-15T10:30:00Z",
                "estimated_completion": "2024-01-15T11:30:00Z"
            }
        }


# Export all schemas
__all__ = [
    'TransactionRequest',
    'RiskPredictionResponse',
    'BatchPredictionRequest',
    'ModelInfoResponse',
    'HealthCheckResponse',
    'ExplanationResponse',
    'ErrorResponse',
    'AlertResponse',
    'StatisticsResponse',
    'RetrainResponse',
    'FeatureContribution',
    'TransactionType',
    'DeviceType',
    'CurrencyCode',
    'MerchantCategory',
    'RiskLevel'
]