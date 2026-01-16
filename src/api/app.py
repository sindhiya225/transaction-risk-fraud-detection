"""
FastAPI application for transaction risk prediction API.
"""
from fastapi import FastAPI, HTTPException, Depends, status, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from pydantic import BaseModel, Field, validator
from typing import List, Optional, Dict, Any
import pandas as pd
import numpy as np
import pickle
import logging
from datetime import datetime
import asyncio
import json

from .schemas import (
    TransactionRequest, 
    RiskPredictionResponse,
    BatchPredictionRequest,
    ModelInfoResponse,
    HealthCheckResponse
)
from src.models.predictor import RiskPredictor
from src.utils.logger import setup_logger
from src.utils.config import load_config

# Setup logging
logger = setup_logger(__name__)
config = load_config()

# Initialize FastAPI app
app = FastAPI(
    title="Transaction Risk & Fraud Detection API",
    description="Real-time transaction risk scoring with explainable AI",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc"
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Security
security = HTTPBearer()

# Global model predictor
predictor = None

class ModelManager:
    """Manages model loading and prediction."""
    
    def __init__(self):
        self.predictor = None
        self.model_metadata = {}
        self.load_time = None
        
    def load_model(self, model_path: str = "models/best_model.pkl"):
        """Load the trained model."""
        try:
            logger.info(f"Loading model from {model_path}")
            with open(model_path, 'rb') as f:
                model_data = pickle.load(f)
            
            self.predictor = RiskPredictor(model_data['model'])
            self.predictor.scalers = model_data.get('scalers', {})
            self.predictor.encoders = model_data.get('encoders', {})
            self.model_metadata = model_data.get('config', {})
            self.load_time = datetime.now()
            
            logger.info("Model loaded successfully")
            return True
        except Exception as e:
            logger.error(f"Failed to load model: {str(e)}")
            return False
    
    async def predict_single(self, transaction: Dict) -> Dict:
        """Predict risk for a single transaction."""
        if not self.predictor:
            raise HTTPException(
                status_code=503,
                detail="Model not loaded. Service unavailable."
            )
        
        try:
            # Convert to DataFrame for prediction
            transaction_df = pd.DataFrame([transaction])
            
            # Get prediction with explanation
            result = self.predictor.predict_with_explanation(transaction_df)
            
            return {
                "transaction_id": transaction.get("transaction_id", ""),
                "risk_score": float(result["risk_score"]),
                "prediction": int(result["prediction"]),
                "explanation": result.get("explanation", {}),
                "feature_contributions": result.get("feature_contributions", []),
                "confidence": float(result.get("confidence", 0.0)),
                "model_version": self.model_metadata.get("version", "1.0.0"),
                "timestamp": datetime.now().isoformat()
            }
        except Exception as e:
            logger.error(f"Prediction error: {str(e)}")
            raise HTTPException(
                status_code=500,
                detail=f"Prediction failed: {str(e)}"
            )
    
    async def predict_batch(self, transactions: List[Dict]) -> List[Dict]:
        """Predict risk for a batch of transactions."""
        if not self.predictor:
            raise HTTPException(
                status_code=503,
                detail="Model not loaded. Service unavailable."
            )
        
        try:
            # Convert to DataFrame
            transactions_df = pd.DataFrame(transactions)
            
            # Get batch predictions
            results = self.predictor.predict_batch(transactions_df)
            
            return [
                {
                    "transaction_id": tx.get("transaction_id", f"tx_{i}"),
                    "risk_score": float(result["risk_score"]),
                    "prediction": int(result["prediction"]),
                    "confidence": float(result.get("confidence", 0.0)),
                    "model_version": self.model_metadata.get("version", "1.0.0"),
                    "timestamp": datetime.now().isoformat()
                }
                for i, (tx, result) in enumerate(zip(transactions, results))
            ]
        except Exception as e:
            logger.error(f"Batch prediction error: {str(e)}")
            raise HTTPException(
                status_code=500,
                detail=f"Batch prediction failed: {str(e)}"
            )

# Initialize model manager
model_manager = ModelManager()

# Startup event
@app.on_event("startup")
async def startup_event():
    """Load model on startup."""
    logger.info("Starting up Transaction Risk API")
    
    # Load model in background
    asyncio.create_task(load_model_async())

async def load_model_async():
    """Async model loading."""
    success = model_manager.load_model(config.get("model_path", "models/best_model.pkl"))
    if success:
        logger.info("Model loaded successfully on startup")
    else:
        logger.warning("Failed to load model on startup")

# Authentication dependency
async def verify_token(credentials: HTTPAuthorizationCredentials = Depends(security)):
    """Verify API token."""
    token = credentials.credentials
    valid_tokens = config.get("api_tokens", [])
    
    if token not in valid_tokens:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid authentication token",
            headers={"WWW-Authenticate": "Bearer"},
        )
    return token

# Health check endpoint
@app.get(
    "/health",
    response_model=HealthCheckResponse,
    summary="Health check",
    description="Check if the API is running and model is loaded"
)
async def health_check():
    """Health check endpoint."""
    status = "healthy" if model_manager.predictor else "unhealthy"
    model_status = "loaded" if model_manager.predictor else "not loaded"
    
    return {
        "status": status,
        "model_status": model_status,
        "timestamp": datetime.now().isoformat(),
        "version": "1.0.0"
    }

# Model info endpoint
@app.get(
    "/model/info",
    response_model=ModelInfoResponse,
    summary="Model information",
    description="Get information about the loaded model"
)
async def get_model_info(_: str = Depends(verify_token)):
    """Get model information."""
    if not model_manager.predictor:
        raise HTTPException(
            status_code=503,
            detail="Model not loaded"
        )
    
    return {
        "model_type": type(model_manager.predictor.model).__name__,
        "model_version": model_manager.model_metadata.get("version", "1.0.0"),
        "features_used": model_manager.predictor.feature_names[:20],
        "performance_metrics": model_manager.model_metadata.get("metrics", {}),
        "load_time": model_manager.load_time.isoformat() if model_manager.load_time else None,
        "training_date": model_manager.model_metadata.get("training_date", "unknown")
    }

# Single prediction endpoint
@app.post(
    "/predict",
    response_model=RiskPredictionResponse,
    summary="Predict transaction risk",
    description="Predict fraud risk for a single transaction with SHAP explanations"
)
async def predict_risk(
    transaction: TransactionRequest,
    background_tasks: BackgroundTasks,
    _: str = Depends(verify_token)
):
    """Predict risk for a single transaction."""
    # Convert to dict
    transaction_dict = transaction.dict(exclude_none=True)
    
    # Add timestamp if not provided
    if "timestamp" not in transaction_dict:
        transaction_dict["timestamp"] = datetime.now().isoformat()
    
    # Get prediction
    result = await model_manager.predict_single(transaction_dict)
    
    # Log prediction in background
    background_tasks.add_task(log_prediction, transaction_dict, result)
    
    return result

# Batch prediction endpoint
@app.post(
    "/predict/batch",
    response_model=List[RiskPredictionResponse],
    summary="Batch prediction",
    description="Predict fraud risk for multiple transactions"
)
async def predict_batch_risk(
    batch_request: BatchPredictionRequest,
    _: str = Depends(verify_token)
):
    """Predict risk for a batch of transactions."""
    # Convert to list of dicts
    transactions = [tx.dict(exclude_none=True) for tx in batch_request.transactions]
    
    # Add timestamps if not provided
    for tx in transactions:
        if "timestamp" not in tx:
            tx["timestamp"] = datetime.now().isoformat()
    
    # Get predictions
    results = await model_manager.predict_batch(transactions)
    
    return results

# Model retraining endpoint (admin only)
@app.post(
    "/model/retrain",
    summary="Retrain model",
    description="Retrain the model with new data (admin only)"
)
async def retrain_model(
    background_tasks: BackgroundTasks,
    _: str = Depends(verify_token)
):
    """Trigger model retraining."""
    # Check if user is admin (simplified)
    # In production, implement proper role-based access control
    
    # Schedule retraining in background
    background_tasks.add_task(retrain_model_async)
    
    return {
        "message": "Model retraining started in background",
        "timestamp": datetime.now().isoformat()
    }

# Feature importance endpoint
@app.get(
    "/features/importance",
    summary="Feature importance",
    description="Get feature importance scores from the model"
)
async def get_feature_importance(_: str = Depends(verify_token)):
    """Get feature importance."""
    if not model_manager.predictor:
        raise HTTPException(
            status_code=503,
            detail="Model not loaded"
        )
    
    try:
        importance = model_manager.predictor.get_feature_importance()
        return {
            "feature_importance": importance,
            "timestamp": datetime.now().isoformat()
        }
    except Exception as e:
        logger.error(f"Failed to get feature importance: {str(e)}")
        raise HTTPException(
            status_code=500,
            detail=f"Failed to get feature importance: {str(e)}"
        )

# Explanation endpoint
@app.post(
    "/explain",
    summary="Explain prediction",
    description="Get detailed explanation for a specific prediction"
)
async def explain_prediction(
    transaction: TransactionRequest,
    _: str = Depends(verify_token)
):
    """Get detailed explanation for a prediction."""
    transaction_dict = transaction.dict(exclude_none=True)
    
    if not model_manager.predictor:
        raise HTTPException(
            status_code=503,
            detail="Model not loaded"
        )
    
    try:
        # Convert to DataFrame
        transaction_df = pd.DataFrame([transaction_dict])
        
        # Get explanation
        explanation = model_manager.predictor.explain_prediction(transaction_df)
        
        return {
            "explanation": explanation,
            "transaction_id": transaction_dict.get("transaction_id", ""),
            "timestamp": datetime.now().isoformat()
        }
    except Exception as e:
        logger.error(f"Explanation error: {str(e)}")
        raise HTTPException(
            status_code=500,
            detail=f"Failed to generate explanation: {str(e)}"
        )

# Background tasks
async def log_prediction(transaction: Dict, result: Dict):
    """Log prediction for monitoring."""
    try:
        log_entry = {
            "transaction_id": transaction.get("transaction_id"),
            "timestamp": datetime.now().isoformat(),
            "risk_score": result["risk_score"],
            "prediction": result["prediction"],
            "features": {k: v for k, v in transaction.items() if k != "transaction_id"},
            "model_version": result.get("model_version", "1.0.0")
        }
        
        # In production, write to database or log service
        logger.info(f"Prediction logged: {json.dumps(log_entry)}")
        
    except Exception as e:
        logger.error(f"Failed to log prediction: {str(e)}")

async def retrain_model_async():
    """Async model retraining."""
    try:
        logger.info("Starting model retraining")
        
        # In production, implement actual retraining logic
        # This would involve:
        # 1. Fetching new training data
        # 2. Retraining the model
        # 3. Validating the new model
        # 4. Deploying the new model
        
        await asyncio.sleep(10)  # Simulate training time
        
        logger.info("Model retraining completed")
        
    except Exception as e:
        logger.error(f"Model retraining failed: {str(e)}")

# Error handlers
@app.exception_handler(HTTPException)
async def http_exception_handler(request, exc):
    """Handle HTTP exceptions."""
    return JSONResponse(
        status_code=exc.status_code,
        content={
            "error": exc.detail,
            "timestamp": datetime.now().isoformat()
        }
    )

@app.exception_handler(Exception)
async def general_exception_handler(request, exc):
    """Handle general exceptions."""
    logger.error(f"Unhandled exception: {str(exc)}")
    return JSONResponse(
        status_code=500,
        content={
            "error": "Internal server error",
            "timestamp": datetime.now().isoformat()
        }
    )

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        app,
        host=config.get("api_host", "0.0.0.0"),
        port=config.get("api_port", 8000),
        log_level="info"
    )