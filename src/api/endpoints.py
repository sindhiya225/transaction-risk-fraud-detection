"""
API endpoint handlers for transaction risk prediction.
"""
import logging
import uuid
import asyncio
from datetime import datetime
from typing import List, Dict, Any, Optional
from fastapi import APIRouter, HTTPException, Depends, BackgroundTasks, Query
from fastapi.responses import JSONResponse
from pydantic import ValidationError

from .schemas import (
    TransactionRequest,
    RiskPredictionResponse,
    BatchPredictionRequest,
    ModelInfoResponse,
    HealthCheckResponse,
    ExplanationResponse,
    ErrorResponse,
    FeatureContribution
)
from src.models.predictor import RiskPredictor
from src.evaluation.explainability import ModelExplainability
from src.utils.logger import setup_logger
from src.utils.config import load_config

logger = setup_logger(__name__)
config = load_config()

# Create router
router = APIRouter(prefix="/api/v1", tags=["fraud-detection"])

# Global model predictor instance
predictor = None
explainer = None

# Dependency for authentication
async def verify_token(token: str = Depends(lambda: "")):
    """Verify API token (placeholder for actual authentication)."""
    # In production, implement proper JWT or API key validation
    valid_tokens = config.get("api_tokens", ["dev_token_xyz789"])
    if token not in valid_tokens:
        raise HTTPException(
            status_code=401,
            detail="Invalid authentication token"
        )
    return token

@router.on_event("startup")
async def startup_event():
    """Initialize model on startup."""
    global predictor, explainer
    
    try:
        logger.info("Initializing model predictor...")
        
        # Load model from configured path
        model_path = config.get("model_path", "models/best_model.pkl")
        
        # Initialize predictor
        # This would load the actual model in production
        predictor = RiskPredictor(model_path=model_path)
        
        # Initialize explainer
        explainer = ModelExplainability(
            model=predictor.model,
            feature_names=predictor.feature_names,
            config=config
        )
        
        logger.info("Model predictor initialized successfully")
        
    except Exception as e:
        logger.error(f"Failed to initialize model predictor: {str(e)}")
        predictor = None
        explainer = None

@router.get(
    "/health",
    response_model=HealthCheckResponse,
    summary="Health check",
    description="Check API health and model status"
)
async def health_check():
    """Health check endpoint."""
    model_status = "loaded" if predictor else "not_loaded"
    overall_status = "healthy" if predictor else "degraded"
    
    return HealthCheckResponse(
        status=overall_status,
        model_status=model_status,
        timestamp=datetime.now().isoformat(),
        version="1.0.0",
        uptime_seconds=0  # Would be calculated in production
    )

@router.get(
    "/model/info",
    response_model=ModelInfoResponse,
    summary="Model information",
    description="Get information about the loaded model"
)
async def get_model_info(_: str = Depends(verify_token)):
    """Get model information."""
    if not predictor:
        raise HTTPException(
            status_code=503,
            detail="Model not loaded"
        )
    
    return ModelInfoResponse(
        model_type=type(predictor.model).__name__,
        model_version="1.0.0",
        features_used=predictor.feature_names[:20],
        performance_metrics={
            "auc": 0.953,
            "precision": 0.921,
            "recall": 0.879,
            "f1": 0.899
        },
        load_time=datetime.now().isoformat(),
        training_date="2024-01-14"
    )

@router.post(
    "/predict",
    response_model=RiskPredictionResponse,
    summary="Predict transaction risk",
    description="Predict fraud risk for a single transaction with explanations"
)
async def predict_risk(
    transaction: TransactionRequest,
    background_tasks: BackgroundTasks,
    include_explanation: bool = Query(True, description="Include SHAP explanation"),
    _: str = Depends(verify_token)
):
    """Predict risk for a single transaction."""
    if not predictor:
        raise HTTPException(
            status_code=503,
            detail="Model not loaded. Service unavailable."
        )
    
    try:
        # Convert to dict for processing
        transaction_dict = transaction.dict(exclude_none=True)
        
        # Add timestamp if not provided
        if "timestamp" not in transaction_dict:
            transaction_dict["timestamp"] = datetime.now().isoformat()
        
        # Generate prediction
        prediction_result = predictor.predict_with_explanation(transaction_dict)
        
        # Create response
        response = RiskPredictionResponse(
            transaction_id=transaction.transaction_id,
            risk_score=prediction_result["risk_score"],
            prediction=int(prediction_result["prediction"]),
            confidence=prediction_result.get("confidence", 0.0),
            model_version="1.0.0",
            timestamp=datetime.now().isoformat()
        )
        
        # Add explanation if requested
        if include_explanation and explainer:
            explanation = explainer.explain_prediction(
                transaction_dict,
                instance_index=0
            )
            response.explanation = explanation
            response.feature_contributions = [
                FeatureContribution(
                    feature=fc["feature"],
                    value=fc["value"],
                    contribution=fc["contribution"]
                )
                for fc in explanation.get("top_features", [])[:10]
            ]
        
        # Log prediction in background
        background_tasks.add_task(log_prediction, transaction_dict, response)
        
        # Check for high-risk and trigger alerts
        if response.risk_score > 0.7:
            background_tasks.add_task(trigger_high_risk_alert, transaction_dict, response)
        
        return response
        
    except ValidationError as e:
        logger.error(f"Validation error: {str(e)}")
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        logger.error(f"Prediction error: {str(e)}")
        raise HTTPException(
            status_code=500,
            detail=f"Prediction failed: {str(e)}"
        )

@router.post(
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
    if not predictor:
        raise HTTPException(
            status_code=503,
            detail="Model not loaded. Service unavailable."
        )
    
    try:
        # Convert to list of dicts
        transactions = [tx.dict(exclude_none=True) for tx in batch_request.transactions]
        
        # Process batch
        results = []
        for tx in transactions:
            # Add timestamp if not provided
            if "timestamp" not in tx:
                tx["timestamp"] = datetime.now().isoformat()
            
            # Predict
            prediction_result = predictor.predict_risk(tx)
            
            # Create response
            response = RiskPredictionResponse(
                transaction_id=tx.get("transaction_id", str(uuid.uuid4())),
                risk_score=prediction_result["risk_score"],
                prediction=int(prediction_result["prediction"]),
                confidence=prediction_result.get("confidence", 0.0),
                model_version="1.0.0",
                timestamp=datetime.now().isoformat()
            )
            
            results.append(response)
        
        return results
        
    except ValidationError as e:
        logger.error(f"Validation error: {str(e)}")
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        logger.error(f"Batch prediction error: {str(e)}")
        raise HTTPException(
            status_code=500,
            detail=f"Batch prediction failed: {str(e)}"
        )

@router.post(
    "/explain",
    response_model=ExplanationResponse,
    summary="Explain prediction",
    description="Get detailed explanation for a specific prediction"
)
async def explain_prediction(
    transaction: TransactionRequest,
    _: str = Depends(verify_token)
):
    """Get detailed explanation for a prediction."""
    if not predictor or not explainer:
        raise HTTPException(
            status_code=503,
            detail="Model or explainer not loaded"
        )
    
    try:
        # Convert to dict
        transaction_dict = transaction.dict(exclude_none=True)
        
        # Get explanation
        explanation = explainer.explain_prediction(transaction_dict, instance_index=0)
        
        return ExplanationResponse(
            transaction_id=transaction.transaction_id,
            explanation=explanation,
            timestamp=datetime.now().isoformat()
        )
        
    except Exception as e:
        logger.error(f"Explanation error: {str(e)}")
        raise HTTPException(
            status_code=500,
            detail=f"Failed to generate explanation: {str(e)}"
        )

@router.get(
    "/features/importance",
    summary="Feature importance",
    description="Get feature importance scores from the model"
)
async def get_feature_importance(
    top_n: int = Query(20, description="Number of top features to return"),
    _: str = Depends(verify_token)
):
    """Get feature importance."""
    if not predictor:
        raise HTTPException(
            status_code=503,
            detail="Model not loaded"
        )
    
    try:
        importance = predictor.get_feature_importance(top_n=top_n)
        
        return {
            "feature_importance": importance,
            "total_features": len(predictor.feature_names),
            "timestamp": datetime.now().isoformat()
        }
        
    except Exception as e:
        logger.error(f"Failed to get feature importance: {str(e)}")
        raise HTTPException(
            status_code=500,
            detail=f"Failed to get feature importance: {str(e)}"
        )

@router.post(
    "/model/retrain",
    summary="Retrain model",
    description="Trigger model retraining with new data (admin only)"
)
async def retrain_model(
    background_tasks: BackgroundTasks,
    force: bool = Query(False, description="Force retraining even if not needed"),
    _: str = Depends(verify_token)
):
    """Trigger model retraining."""
    # Check if user has admin privileges (simplified)
    # In production, implement proper role-based access control
    
    # Schedule retraining in background
    background_tasks.add_task(run_model_retraining, force)
    
    return {
        "message": "Model retraining started in background",
        "job_id": f"TRAIN_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
        "timestamp": datetime.now().isoformat(),
        "estimated_completion": "30 minutes"
    }

@router.get(
    "/alerts",
    summary="Get recent alerts",
    description="Get recent system alerts and notifications"
)
async def get_alerts(
    hours: int = Query(24, description="Hours of alerts to retrieve"),
    limit: int = Query(100, description="Maximum number of alerts to return"),
    _: str = Depends(verify_token)
):
    """Get recent alerts."""
    # This would query the alert system
    # For now, return mock data
    alerts = [
        {
            "id": f"ALERT_{i}",
            "type": "HIGH_RISK_TRANSACTION",
            "severity": "WARNING",
            "title": f"High risk transaction detected {i}",
            "message": "Transaction with high risk score requires review",
            "timestamp": datetime.now().isoformat(),
            "acknowledged": i % 2 == 0,
            "resolved": i % 3 == 0
        }
        for i in range(min(limit, 10))
    ]
    
    return {
        "alerts": alerts,
        "total": len(alerts),
        "time_range_hours": hours,
        "timestamp": datetime.now().isoformat()
    }

@router.get(
    "/stats",
    summary="Get prediction statistics",
    description="Get system prediction statistics and performance metrics"
)
async def get_statistics(
    days: int = Query(7, description="Number of days of statistics to retrieve"),
    _: str = Depends(verify_token)
):
    """Get prediction statistics."""
    # This would query the database for statistics
    # For now, return mock data
    
    return {
        "total_predictions": 125430,
        "fraud_predictions": 1254,
        "fraud_rate": 0.01,
        "average_risk_score": 0.15,
        "average_response_time_ms": 45,
        "model_accuracy": 0.991,
        "model_precision": 0.921,
        "model_recall": 0.879,
        "time_period_days": days,
        "timestamp": datetime.now().isoformat()
    }

# Background tasks
async def log_prediction(transaction: Dict, result: RiskPredictionResponse):
    """Log prediction for audit trail."""
    try:
        # In production, this would write to a database
        log_entry = {
            "transaction_id": transaction.get("transaction_id"),
            "customer_id": transaction.get("customer_id"),
            "amount": transaction.get("amount"),
            "risk_score": result.risk_score,
            "prediction": result.prediction,
            "timestamp": datetime.now().isoformat(),
            "model_version": result.model_version
        }
        
        logger.info(f"Prediction logged: {log_entry}")
        
    except Exception as e:
        logger.error(f"Failed to log prediction: {str(e)}")

async def trigger_high_risk_alert(transaction: Dict, result: RiskPredictionResponse):
    """Trigger alert for high-risk transaction."""
    try:
        # In production, this would call the alerting system
        alert_data = {
            "transaction_id": transaction.get("transaction_id"),
            "risk_score": result.risk_score,
            "amount": transaction.get("amount"),
            "customer_id": transaction.get("customer_id"),
            "timestamp": datetime.now().isoformat()
        }
        
        logger.warning(f"High risk alert triggered: {alert_data}")
        
    except Exception as e:
        logger.error(f"Failed to trigger alert: {str(e)}")

async def run_model_retraining(force: bool = False):
    """Run model retraining in background."""
    try:
        logger.info("Starting model retraining...")
        
        # Simulate retraining process
        await asyncio.sleep(10)  # Simulate training time
        
        # In production, this would:
        # 1. Fetch new training data
        # 2. Retrain the model
        # 3. Validate the new model
        # 4. Deploy the new model
        
        logger.info("Model retraining completed successfully")
        
    except Exception as e:
        logger.error(f"Model retraining failed: {str(e)}")

# Error handlers
@router.exception_handler(HTTPException)
async def http_exception_handler(request, exc):
    """Handle HTTP exceptions."""
    return JSONResponse(
        status_code=exc.status_code,
        content=ErrorResponse(
            error={
                "code": exc.status_code,
                "message": exc.detail,
                "details": {},
                "timestamp": datetime.now().isoformat(),
                "request_id": str(uuid.uuid4())
            }
        ).dict()
    )

@router.exception_handler(Exception)
async def general_exception_handler(request, exc):
    """Handle general exceptions."""
    logger.error(f"Unhandled exception: {str(exc)}")
    
    return JSONResponse(
        status_code=500,
        content=ErrorResponse(
            error={
                "code": 500,
                "message": "Internal server error",
                "details": {"exception": str(exc)},
                "timestamp": datetime.now().isoformat(),
                "request_id": str(uuid.uuid4())
            }
        ).dict()
    )