"""
Unit tests for model training and prediction.
"""
import pytest
import pandas as pd
import numpy as np
from unittest.mock import Mock, patch
import pickle
import tempfile
import os

from src.models.trainer import RiskModelTrainer
from src.models.predictor import RiskPredictor
from src.evaluation.explainability import ModelExplainability


class TestRiskModelTrainer:
    """Test cases for RiskModelTrainer."""
    
    @pytest.fixture
    def sample_data(self):
        """Create sample transaction data for testing."""
        np.random.seed(42)
        n_samples = 1000
        
        data = {
            'transaction_id': [f'TX_{i}' for i in range(n_samples)],
            'amount': np.random.exponential(100, n_samples),
            'customer_id': [f'CUST_{np.random.randint(0, 100)}' for _ in range(n_samples)],
            'merchant_id': [f'MERCH_{np.random.randint(0, 50)}' for _ in range(n_samples)],
            'transaction_type': np.random.choice(['online', 'in-store'], n_samples),
            'is_fraud': np.random.choice([0, 1], n_samples, p=[0.95, 0.05])
        }
        
        df = pd.DataFrame(data)
        df['timestamp'] = pd.date_range(start='2023-01-01', periods=n_samples, freq='H')
        return df
    
    @pytest.fixture
    def trainer(self):
        """Create a RiskModelTrainer instance."""
        config = {
            'use_smote': False,
            'scale_pos_weight': 5,
            'xgboost_params': {
                'n_estimators': 10,
                'max_depth': 3
            }
        }
        return RiskModelTrainer(config)
    
    def test_prepare_data(self, trainer, sample_data):
        """Test data preparation."""
        X, y, feature_names = trainer.prepare_data(sample_data)
        
        assert isinstance(X, pd.DataFrame)
        assert isinstance(y, pd.Series)
        assert isinstance(feature_names, list)
        assert len(X) == len(sample_data)
        assert len(y) == len(sample_data)
        assert len(feature_names) == X.shape[1]
        assert 'is_fraud' not in X.columns
        assert 'transaction_id' not in X.columns
        
    def test_train_xgboost(self, trainer, sample_data):
        """Test XGBoost model training."""
        X, y, _ = trainer.prepare_data(sample_data)
        
        # Split data
        from sklearn.model_selection import train_test_split
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        
        # Train model
        model = trainer.train_xgboost(X_train, y_train, X_test, y_test)
        
        assert model is not None
        assert hasattr(model, 'predict_proba')
        assert 'xgboost' in trainer.models
        assert 'xgboost' in trainer.feature_importance
        
        # Test predictions
        y_pred_proba = model.predict_proba(X_test)[:, 1]
        assert len(y_pred_proba) == len(X_test)
        assert all(0 <= p <= 1 for p in y_pred_proba)
        
    def test_train_lightgbm(self, trainer, sample_data):
        """Test LightGBM model training."""
        X, y, _ = trainer.prepare_data(sample_data)
        
        # Split data
        from sklearn.model_selection import train_test_split
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        
        # Train model
        model = trainer.train_lightgbm(X_train, y_train, X_test, y_test)
        
        assert model is not None
        assert hasattr(model, 'predict_proba')
        assert 'lightgbm' in trainer.models
        assert 'lightgbm' in trainer.feature_importance
        
    def test_train_isolation_forest(self, trainer, sample_data):
        """Test Isolation Forest training."""
        X, y, _ = trainer.prepare_data(sample_data)
        X = X.fillna(0)
        
        # Train model
        model = trainer.train_isolation_forest(X)
        
        assert model is not None
        assert hasattr(model, 'predict')
        assert 'isolation_forest' in trainer.models
        
        # Test predictions
        y_pred = model.predict(X.iloc[:10])
        assert len(y_pred) == 10
        
    def test_evaluate_model(self, trainer):
        """Test model evaluation."""
        # Create synthetic predictions
        y_true = pd.Series([0, 1, 0, 1, 0, 1, 0, 1])
        y_pred = np.array([0, 1, 0, 0, 1, 1, 0, 1])
        y_pred_proba = np.array([0.1, 0.9, 0.2, 0.4, 0.6, 0.8, 0.3, 0.7])
        
        metrics = trainer.evaluate_model(y_true, y_pred, y_pred_proba)
        
        assert 'auc' in metrics
        assert 'precision' in metrics
        assert 'recall' in metrics
        assert 'f1' in metrics
        assert 'confusion_matrix' in metrics
        assert 'classification_report' in metrics
        assert 'threshold_analysis' in metrics
        
        assert isinstance(metrics['auc'], float)
        assert 0 <= metrics['auc'] <= 1
        
    def test_save_model(self, trainer, sample_data):
        """Test model saving."""
        X, y, _ = trainer.prepare_data(sample_data)
        
        # Train a model
        from sklearn.model_selection import train_test_split
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        
        trainer.train_xgboost(X_train, y_train, X_test, y_test)
        
        # Save model to temporary file
        with tempfile.NamedTemporaryFile(suffix='.pkl', delete=False) as tmp:
            trainer.save_model('xgboost', tmp.name)
            
            # Check file was created
            assert os.path.exists(tmp.name)
            
            # Load and verify
            with open(tmp.name, 'rb') as f:
                saved_data = pickle.load(f)
                
            assert 'model' in saved_data
            assert 'feature_importance' in saved_data
            assert 'config' in saved_data
            
            # Cleanup
            os.unlink(tmp.name)


class TestRiskPredictor:
    """Test cases for RiskPredictor."""
    
    @pytest.fixture
    def sample_model(self):
        """Create a sample trained model."""
        from sklearn.ensemble import RandomForestClassifier
        
        model = RandomForestClassifier(n_estimators=10, random_state=42)
        
        # Create sample data for training
        X = np.random.randn(100, 5)
        y = np.random.choice([0, 1], 100, p=[0.9, 0.1])
        
        model.fit(X, y)
        return model
    
    @pytest.fixture
    def predictor(self, sample_model):
        """Create a RiskPredictor instance."""
        predictor = RiskPredictor(sample_model)
        predictor.feature_names = [f'feature_{i}' for i in range(5)]
        return predictor
    
    @pytest.fixture
    def sample_transaction(self):
        """Create sample transaction data."""
        return pd.DataFrame({
            'amount': [150.0],
            'transaction_type': ['online'],
            'customer_id': ['CUST_001'],
            'merchant_id': ['MERCH_001']
        })
    
    def test_predict_risk(self, predictor, sample_transaction):
        """Test risk prediction."""
        result = predictor.predict_risk(sample_transaction)
        
        assert 'risk_score' in result
        assert 'prediction' in result
        assert 'confidence' in result
        
        risk_score = result['risk_score']
        assert 0 <= risk_score <= 1
        
    def test_predict_batch(self, predictor):
        """Test batch prediction."""
        batch_data = pd.DataFrame({
            'amount': np.random.randn(10) * 100 + 200,
            'transaction_type': ['online'] * 10,
            'customer_id': [f'CUST_{i}' for i in range(10)],
            'merchant_id': [f'MERCH_{i}' for i in range(10)]
        })
        
        results = predictor.predict_batch(batch_data)
        
        assert len(results) == 10
        for result in results:
            assert 'risk_score' in result
            assert 'prediction' in result
            assert 0 <= result['risk_score'] <= 1
            
    def test_explain_prediction(self, predictor, sample_transaction):
        """Test prediction explanation."""
        explanation = predictor.explain_prediction(sample_transaction)
        
        assert 'feature_contributions' in explanation
        assert 'risk_factors' in explanation
        assert 'summary' in explanation
        
        feature_contributions = explanation['feature_contributions']
        assert isinstance(feature_contributions, list)
        if feature_contributions:
            assert 'feature' in feature_contributions[0]
            assert 'contribution' in feature_contributions[0]


class TestModelExplainability:
    """Test cases for ModelExplainability."""
    
    @pytest.fixture
    def sample_model(self):
        """Create a sample model."""
        from sklearn.ensemble import RandomForestClassifier
        
        model = RandomForestClassifier(n_estimators=10, random_state=42)
        X = np.random.randn(100, 5)
        y = np.random.choice([0, 1], 100)
        model.fit(X, y)
        return model
    
    @pytest.fixture
    def explainer(self, sample_model):
        """Create a ModelExplainability instance."""
        feature_names = [f'feature_{i}' for i in range(5)]
        config = {'sample_size': 100}
        return ModelExplainability(sample_model, feature_names, config)
    
    @pytest.fixture
    def sample_data(self):
        """Create sample data."""
        return pd.DataFrame(np.random.randn(50, 5))
    
    def test_create_shap_explainer(self, explainer, sample_data):
        """Test SHAP explainer creation."""
        explainer.create_shap_explainer(sample_data)
        
        assert explainer.shap_explainer is not None
        assert explainer.shap_values is not None
        
    def test_get_feature_importance(self, explainer, sample_data):
        """Test feature importance extraction."""
        explainer.create_shap_explainer(sample_data)
        importance_df = explainer.get_feature_importance()
        
        assert isinstance(importance_df, pd.DataFrame)
        assert 'feature' in importance_df.columns
        assert 'shap_importance' in importance_df.columns
        assert len(importance_df) == len(explainer.feature_names)
        
    def test_explain_prediction(self, explainer, sample_data):
        """Test individual prediction explanation."""
        explainer.create_shap_explainer(sample_data)
        explanation = explainer.explain_prediction(sample_data, instance_index=0)
        
        assert 'prediction' in explanation
        assert 'prediction_probability' in explanation
        assert 'top_features' in explanation
        assert 'base_value' in explanation
        
        top_features = explanation['top_features']
        assert isinstance(top_features, list)
        if top_features:
            assert 'feature' in top_features[0]
            assert 'shap_value' in top_features[0]


if __name__ == '__main__':
    pytest.main([__file__, '-v'])