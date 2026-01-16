"""
Unit tests for API functionality.
"""

import unittest
import json
from unittest.mock import Mock, patch, MagicMock
from datetime import datetime
from fastapi.testclient import TestClient
import pandas as pd
import numpy as np

from tests import (
    cleanup_test_files,
    TEST_DATA_DIR,
    SAMPLE_TRANSACTION,
    API_TEST_CASES,
    create_test_transaction,
    assert_dict_contains,
    assert_risk_score_valid,
    assert_prediction_valid,
)
from src.api.app import app
from src.api.schemas import (
    TransactionRequest,
    BatchTransactionRequest,
    PredictionResponse,
    BatchPredictionResponse,
    HealthResponse,
    ModelInfo,
)
from src.models.predictor import Predictor
from src.models.risk_scorer import RiskScorer
from src.utils.helpers import validate_transaction_data


class TestAPISchemas(unittest.TestCase):
    """Test API schemas and validation."""
    
    def test_transaction_request_valid(self):
        """Test valid transaction request."""
        # Create valid request
        request_data = {
            "transactions": [SAMPLE_TRANSACTION]
        }
        
        # Should create schema without error
        request = TransactionRequest(**request_data)
        
        self.assertEqual(len(request.transactions), 1)
        self.assertEqual(request.transactions[0].amount, 150.75)
        self.assertEqual(request.transactions[0].currency, "USD")
    
    def test_transaction_request_invalid(self):
        """Test invalid transaction request."""
        # Missing required field
        invalid_transaction = SAMPLE_TRANSACTION.copy()
        del invalid_transaction["amount"]
        
        request_data = {
            "transactions": [invalid_transaction]
        }
        
        # Should raise validation error
        with self.assertRaises(ValueError):
            TransactionRequest(**request_data)
    
    def test_batch_transaction_request(self):
        """Test batch transaction request."""
        # Create batch request
        transactions = [create_test_transaction(counter=i) for i in range(5)]
        request_data = {
            "transactions": transactions
        }
        
        request = BatchTransactionRequest(**request_data)
        
        self.assertEqual(len(request.transactions), 5)
        self.assertEqual(request.transactions[0].transaction_id, "TEST_TX_001")
        self.assertEqual(request.transactions[4].transaction_id, "TEST_TX_005")
    
    def test_prediction_response(self):
        """Test prediction response schema."""
        prediction = {
            "transaction_id": "TX001",
            "risk_score": 0.75,
            "prediction": 1,
            "model_version": "v1.0.0",
            "features": {"amount": 150.0, "hour_of_day": 14},
            "explanations": {"feature_importance": {"amount": 0.3, "hour_of_day": 0.1}},
            "timestamp": datetime.utcnow().isoformat()
        }
        
        response = PredictionResponse(**prediction)
        
        self.assertEqual(response.transaction_id, "TX001")
        self.assertEqual(response.risk_score, 0.75)
        self.assertEqual(response.prediction, 1)
        self.assertEqual(response.model_version, "v1.0.0")
        assert_risk_score_valid(response.risk_score)
    
    def test_batch_prediction_response(self):
        """Test batch prediction response schema."""
        predictions = [
            {
                "transaction_id": f"TX{i:03d}",
                "risk_score": 0.1 + i * 0.1,
                "prediction": 1 if i > 5 else 0,
                "model_version": "v1.0.0",
                "features": {"amount": 100.0 + i * 50},
                "explanations": {},
                "timestamp": datetime.utcnow().isoformat()
            }
            for i in range(10)
        ]
        
        response_data = {
            "predictions": predictions,
            "batch_id": "BATCH_001",
            "total_transactions": 10,
            "fraud_count": 4,
            "avg_risk_score": 0.55,
            "processing_time_ms": 123.45,
            "model_version": "v1.0.0",
            "timestamp": datetime.utcnow().isoformat()
        }
        
        response = BatchPredictionResponse(**response_data)
        
        self.assertEqual(response.batch_id, "BATCH_001")
        self.assertEqual(response.total_transactions, 10)
        self.assertEqual(response.fraud_count, 4)
        self.assertAlmostEqual(response.avg_risk_score, 0.55)
        self.assertEqual(response.model_version, "v1.0.0")
    
    def test_health_response(self):
        """Test health response schema."""
        health_data = {
            "status": "healthy",
            "version": "1.0.0",
            "model_loaded": True,
            "model_version": "v1.0.0",
            "uptime_seconds": 3600.5,
            "memory_usage_mb": 128.75,
            "timestamp": datetime.utcnow().isoformat()
        }
        
        response = HealthResponse(**health_data)
        
        self.assertEqual(response.status, "healthy")
        self.assertEqual(response.version, "1.0.0")
        self.assertTrue(response.model_loaded)
        self.assertEqual(response.model_version, "v1.0.0")
        self.assertGreater(response.uptime_seconds, 0)
    
    def test_model_info(self):
        """Test model info schema."""
        model_info = {
            "model_id": "xgboost_v1",
            "version": "1.0.0",
            "algorithm": "XGBoost",
            "training_date": "2024-01-15",
            "performance": {
                "accuracy": 0.95,
                "precision": 0.92,
                "recall": 0.88,
                "f1_score": 0.90,
                "auc_roc": 0.97
            },
            "features": ["amount", "hour_of_day", "user_fraud_rate"],
            "threshold": 0.5,
            "description": "XGBoost model for fraud detection"
        }
        
        info = ModelInfo(**model_info)
        
        self.assertEqual(info.model_id, "xgboost_v1")
        self.assertEqual(info.version, "1.0.0")
        self.assertEqual(info.algorithm, "XGBoost")
        self.assertEqual(info.threshold, 0.5)
        self.assertAlmostEqual(info.performance["accuracy"], 0.95)


class TestAPIEndpoints(unittest.TestCase):
    """Test API endpoints using TestClient."""
    
    def setUp(self):
        """Set up test client and mocks."""
        self.client = TestClient(app)
        
        # Create test directory
        cleanup_test_files()
        
        # Mock predictor
        self.mock_predictor = Mock(spec=Predictor)
        self.mock_predictor.model_version = "test_v1.0.0"
        self.mock_predictor.threshold = 0.5
        
        # Mock risk scorer
        self.mock_risk_scorer = Mock(spec=RiskScorer)
        
        # Patch dependencies
        self.predictor_patcher = patch('src.api.endpoints.predictor', self.mock_predictor)
        self.risk_scorer_patcher = patch('src.api.endpoints.risk_scorer', self.mock_risk_scorer)
        
        self.predictor_patcher.start()
        self.risk_scorer_patcher.start()
        
        # Configure mock responses
        self.mock_predictor.predict.return_value = {
            "transaction_id": "TX001",
            "risk_score": 0.25,
            "prediction": 0,
            "model_version": "test_v1.0.0",
            "features": {"amount": 150.75},
            "explanations": {"amount": 0.15}
        }
        
        self.mock_risk_scorer.calculate_risk_score.return_value = 0.25
    
    def tearDown(self):
        """Clean up patches."""
        self.predictor_patcher.stop()
        self.risk_scorer_patcher.stop()
        cleanup_test_files()
    
    def test_health_endpoint(self):
        """Test health check endpoint."""
        response = self.client.get("/health")
        
        self.assertEqual(response.status_code, 200)
        
        data = response.json()
        self.assertIn("status", data)
        self.assertIn("version", data)
        self.assertIn("model_loaded", data)
        self.assertIn("timestamp", data)
        
        self.assertEqual(data["status"], "healthy")
    
    def test_predict_single_endpoint(self):
        """Test single prediction endpoint."""
        request_data = {
            "transactions": [SAMPLE_TRANSACTION]
        }
        
        response = self.client.post("/predict", json=request_data)
        
        self.assertEqual(response.status_code, 200)
        
        data = response.json()
        self.assertIn("predictions", data)
        self.assertEqual(len(data["predictions"]), 1)
        
        prediction = data["predictions"][0]
        assert_prediction_valid(prediction)
        
        # Verify mock was called
        self.mock_predictor.predict.assert_called_once()
    
    def test_predict_batch_endpoint(self):
        """Test batch prediction endpoint."""
        transactions = [create_test_transaction(counter=i) for i in range(3)]
        request_data = {
            "transactions": transactions
        }
        
        # Configure batch prediction response
        batch_response = {
            "predictions": [
                {
                    "transaction_id": tx["transaction_id"],
                    "risk_score": 0.1 + i * 0.2,
                    "prediction": 1 if i == 2 else 0,
                    "model_version": "test_v1.0.0",
                    "features": tx,
                    "explanations": {},
                    "timestamp": datetime.utcnow().isoformat()
                }
                for i, tx in enumerate(transactions)
            ],
            "batch_id": "test_batch_001",
            "total_transactions": 3,
            "fraud_count": 1,
            "avg_risk_score": 0.5,
            "processing_time_ms": 50.0,
            "model_version": "test_v1.0.0",
            "timestamp": datetime.utcnow().isoformat()
        }
        
        self.mock_predictor.predict_batch.return_value = batch_response
        
        response = self.client.post("/predict/batch", json=request_data)
        
        self.assertEqual(response.status_code, 200)
        
        data = response.json()
        self.assertIn("batch_id", data)
        self.assertEqual(data["total_transactions"], 3)
        self.assertEqual(data["fraud_count"], 1)
        
        # Verify predictions
        self.assertEqual(len(data["predictions"]), 3)
        for prediction in data["predictions"]:
            assert_prediction_valid(prediction)
    
    def test_predict_invalid_data(self):
        """Test prediction with invalid data."""
        invalid_transaction = SAMPLE_TRANSACTION.copy()
        invalid_transaction["amount"] = -100.0  # Invalid amount
        
        request_data = {
            "transactions": [invalid_transaction]
        }
        
        response = self.client.post("/predict", json=request_data)
        
        # Should return 422 for validation error
        self.assertEqual(response.status_code, 422)
        
        error_data = response.json()
        self.assertIn("detail", error_data)
    
    def test_risk_score_endpoint(self):
        """Test risk score calculation endpoint."""
        request_data = {
            "transactions": [SAMPLE_TRANSACTION]
        }
        
        response = self.client.post("/risk-score", json=request_data)
        
        self.assertEqual(response.status_code, 200)
        
        data = response.json()
        self.assertIn("risk_scores", data)
        self.assertEqual(len(data["risk_scores"]), 1)
        
        risk_score = data["risk_scores"][0]
        self.assertIn("transaction_id", risk_score)
        self.assertIn("risk_score", risk_score)
        self.assertIn("risk_band", risk_score)
        
        assert_risk_score_valid(risk_score["risk_score"])
        
        # Verify mock was called
        self.mock_risk_scorer.calculate_risk_score.assert_called_once()
    
    def test_model_info_endpoint(self):
        """Test model info endpoint."""
        # Configure mock model info
        model_info = {
            "model_id": "test_xgboost",
            "version": "test_v1.0.0",
            "algorithm": "XGBoost",
            "training_date": "2024-01-15",
            "performance": {
                "accuracy": 0.95,
                "precision": 0.92,
                "recall": 0.88,
                "f1_score": 0.90,
                "auc_roc": 0.97
            },
            "features": ["amount", "hour_of_day", "user_fraud_rate"],
            "threshold": 0.5,
            "description": "Test XGBoost model"
        }
        
        self.mock_predictor.get_model_info.return_value = model_info
        
        response = self.client.get("/model/info")
        
        self.assertEqual(response.status_code, 200)
        
        data = response.json()
        self.assertEqual(data["model_id"], "test_xgboost")
        self.assertEqual(data["version"], "test_v1.0.0")
        self.assertEqual(data["algorithm"], "XGBoost")
        self.assertIn("performance", data)
        self.assertIn("features", data)
    
    def test_explain_prediction_endpoint(self):
        """Test prediction explanation endpoint."""
        request_data = {
            "transaction": SAMPLE_TRANSACTION
        }
        
        # Configure mock explanation
        explanation = {
            "transaction_id": SAMPLE_TRANSACTION["transaction_id"],
            "risk_score": 0.75,
            "prediction": 1,
            "explanations": {
                "shap_values": {
                    "amount": 0.35,
                    "hour_of_day": 0.15,
                    "user_fraud_rate": 0.25,
                    "is_night": 0.10,
                    "distance_from_home": 0.15
                },
                "top_features": ["amount", "user_fraud_rate", "distance_from_home"],
                "decision_reason": "High amount combined with suspicious user history",
                "visualization": "base64_encoded_chart"
            },
            "model_version": "test_v1.0.0",
            "timestamp": datetime.utcnow().isoformat()
        }
        
        self.mock_predictor.explain_prediction.return_value = explanation
        
        response = self.client.post("/explain", json=request_data)
        
        self.assertEqual(response.status_code, 200)
        
        data = response.json()
        self.assertEqual(data["transaction_id"], SAMPLE_TRANSACTION["transaction_id"])
        self.assertIn("explanations", data)
        self.assertIn("shap_values", data["explanations"])
        self.assertIn("top_features", data["explanations"])
        self.assertIn("decision_reason", data["explanations"])
        
        assert_risk_score_valid(data["risk_score"])
    
    def test_rate_limiting(self):
        """Test rate limiting on prediction endpoints."""
        # Make multiple rapid requests
        request_data = {
            "transactions": [SAMPLE_TRANSACTION]
        }
        
        responses = []
        for _ in range(15):  # Make 15 rapid requests
            response = self.client.post("/predict", json=request_data)
            responses.append(response.status_code)
        
        # Most should succeed, but some might be rate limited (429)
        success_count = sum(1 for code in responses if code == 200)
        rate_limited_count = sum(1 for code in responses if code == 429)
        
        self.assertGreater(success_count, 0)
        # Note: Rate limiting depends on configuration
    
    def test_concurrent_requests(self):
        """Test handling concurrent requests."""
        import concurrent.futures
        import time
        
        request_data = {
            "transactions": [SAMPLE_TRANSACTION]
        }
        
        def make_request():
            time.sleep(0.1)  # Small delay
            return self.client.post("/predict", json=request_data)
        
        # Make concurrent requests
        with concurrent.futures.ThreadPoolExecutor(max_workers=5) as executor:
            futures = [executor.submit(make_request) for _ in range(5)]
            responses = [future.result() for future in concurrent.futures.as_completed(futures)]
        
        # All should succeed
        for response in responses:
            self.assertEqual(response.status_code, 200)
    
    def test_error_handling(self):
        """Test error handling in API."""
        # Make predictor raise an exception
        self.mock_predictor.predict.side_effect = Exception("Model prediction failed")
        
        request_data = {
            "transactions": [SAMPLE_TRANSACTION]
        }
        
        response = self.client.post("/predict", json=request_data)
        
        # Should return 500 for internal server error
        self.assertEqual(response.status_code, 500)
        
        error_data = response.json()
        self.assertIn("detail", error_data)
        self.assertIn("Model prediction failed", error_data["detail"])


class TestAPIIntegration(unittest.TestCase):
    """Integration tests for API with real components."""
    
    def setUp(self):
        """Set up integration test."""
        cleanup_test_files()
        
        # Note: In real integration tests, you would use actual components
        # For this example, we'll continue with mocks but simulate integration
        
        self.client = TestClient(app)
        
        # Create a more realistic mock that simulates actual processing
        self.mock_predictor = Mock(spec=Predictor)
        
        # Simulate feature engineering
        def simulate_prediction(transaction):
            # Simple rule-based simulation
            risk_factors = []
            
            # Amount factor
            amount_factor = min(transaction.get("amount", 0) / 1000, 1.0)
            risk_factors.append(amount_factor * 0.3)
            
            # Time factor (night transactions riskier)
            hour = transaction.get("hour_of_day", 12)
            time_factor = 1.0 if 0 <= hour < 6 else 0.2
            risk_factors.append(time_factor * 0.2)
            
            # User history factor (simulated)
            user_factor = transaction.get("user_fraud_rate", 0.0)
            risk_factors.append(user_factor * 0.5)
            
            # Calculate final risk score
            risk_score = sum(risk_factors)
            risk_score = min(max(risk_score, 0.0), 1.0)
            
            prediction = 1 if risk_score > 0.5 else 0
            
            return {
                "transaction_id": transaction.get("transaction_id", "UNKNOWN"),
                "risk_score": risk_score,
                "prediction": prediction,
                "model_version": "integration_v1.0.0",
                "features": {k: v for k, v in transaction.items() if isinstance(v, (int, float))},
                "explanations": {
                    "risk_factors": risk_factors,
                    "decision_threshold": 0.5
                },
                "timestamp": datetime.utcnow().isoformat()
            }
        
        self.mock_predictor.predict.side_effect = simulate_prediction
        self.mock_predictor.model_version = "integration_v1.0.0"
        self.mock_predictor.threshold = 0.5
        
        # Patch the predictor
        self.predictor_patcher = patch('src.api.endpoints.predictor', self.mock_predictor)
        self.predictor_patcher.start()
    
    def tearDown(self):
        """Clean up."""
        self.predictor_patcher.stop()
        cleanup_test_files()
    
    def test_integration_scenarios(self):
        """Test various integration scenarios."""
        test_scenarios = [
            {
                "name": "low_risk_daytime_small_amount",
                "transaction": create_test_transaction(
                    amount=50.0,
                    timestamp="2024-01-15T14:30:00Z",  # Daytime
                    user_fraud_rate=0.0
                ),
                "expected_risk_low": True,
            },
            {
                "name": "high_risk_night_large_amount",
                "transaction": create_test_transaction(
                    amount=1500.0,
                    timestamp="2024-01-15T03:30:00Z",  # Night
                    user_fraud_rate=0.3
                ),
                "expected_risk_low": False,
            },
            {
                "name": "borderline_risk",
                "transaction": create_test_transaction(
                    amount=800.0,
                    timestamp="2024-01-15T10:30:00Z",  # Daytime
                    user_fraud_rate=0.1
                ),
                "expected_risk_low": None,  # Could go either way
            },
        ]
        
        for scenario in test_scenarios:
            with self.subTest(scenario["name"]):
                request_data = {
                    "transactions": [scenario["transaction"]]
                }
                
                response = self.client.post("/predict", json=request_data)
                self.assertEqual(response.status_code, 200)
                
                data = response.json()
                prediction = data["predictions"][0]
                
                # Validate prediction structure
                assert_prediction_valid(prediction)
                
                # Check risk assessment
                if scenario["expected_risk_low"] is not None:
                    if scenario["expected_risk_low"]:
                        self.assertLess(prediction["risk_score"], 0.5)
                        self.assertEqual(prediction["prediction"], 0)
                    else:
                        self.assertGreater(prediction["risk_score"], 0.5)
                        self.assertEqual(prediction["prediction"], 1)
    
    def test_batch_integration(self):
        """Test batch processing integration."""
        # Create mixed batch of transactions
        transactions = []
        
        # Low risk transactions
        for i in range(3):
            transactions.append(create_test_transaction(
                counter=i,
                amount=50.0 + i * 20,
                timestamp=f"2024-01-15T1{i%12}:30:00Z",
                user_fraud_rate=0.0
            ))
        
        # High risk transactions
        for i in range(3, 6):
            transactions.append(create_test_transaction(
                counter=i,
                amount=1000.0 + i * 200,
                timestamp=f"2024-01-15T0{i%6}:30:00Z",  # Night hours
                user_fraud_rate=0.4
            ))
        
        request_data = {
            "transactions": transactions
        }
        
        response = self.client.post("/predict/batch", json=request_data)
        self.assertEqual(response.status_code, 200)
        
        data = response.json()
        
        # Check batch response structure
        self.assertIn("batch_id", data)
        self.assertIn("total_transactions", data)
        self.assertIn("fraud_count", data)
        self.assertIn("avg_risk_score", data)
        
        self.assertEqual(data["total_transactions"], 6)
        self.assertGreaterEqual(data["fraud_count"], 0)
        self.assertLessEqual(data["fraud_count"], 6)
        
        # Check individual predictions
        self.assertEqual(len(data["predictions"]), 6)
        
        for i, prediction in enumerate(data["predictions"]):
            assert_prediction_valid(prediction)
            
            # Verify transaction IDs match
            expected_id = f"TEST_TX_{i+1:03d}"
            self.assertEqual(prediction["transaction_id"], expected_id)
        
        # Calculate actual fraud count from predictions
        actual_fraud_count = sum(1 for p in data["predictions"] if p["prediction"] == 1)
        self.assertEqual(data["fraud_count"], actual_fraud_count)
    
    def test_performance_metrics(self):
        """Test performance metrics collection."""
        import time
        
        # Make multiple requests and measure performance
        request_data = {
            "transactions": [SAMPLE_TRANSACTION]
        }
        
        response_times = []
        for _ in range(10):
            start_time = time.time()
            response = self.client.post("/predict", json=request_data)
            end_time = time.time()
            
            self.assertEqual(response.status_code, 200)
            response_times.append((end_time - start_time) * 1000)  # Convert to ms
        
        # Calculate statistics
        avg_response_time = np.mean(response_times)
        max_response_time = np.max(response_times)
        
        print(f"\nPerformance Metrics:")
        print(f"  Average response time: {avg_response_time:.2f} ms")
        print(f"  Maximum response time: {max_response_time:.2f} ms")
        print(f"  Minimum response time: {np.min(response_times):.2f} ms")
        
        # Assert reasonable performance (adjust based on your requirements)
        self.assertLess(avg_response_time, 1000)  # Should be under 1 second
        self.assertLess(max_response_time, 2000)  # Should be under 2 seconds


def run_api_tests():
    """Run all API tests."""
    suite = unittest.TestLoader().loadTestsFromTestCase(TestAPISchemas)
    suite.addTests(unittest.TestLoader().loadTestsFromTestCase(TestAPIEndpoints))
    suite.addTests(unittest.TestLoader().loadTestsFromTestCase(TestAPIIntegration))
    
    runner = unittest.TextTestRunner(verbosity=2)
    return runner.run(suite)


if __name__ == "__main__":
    # Run tests
    test_result = run_api_tests()
    
    # Exit with appropriate code
    if test_result.wasSuccessful():
        print("\n✅ All API tests passed!")
        exit(0)
    else:
        print("\n❌ Some API tests failed!")
        exit(1)