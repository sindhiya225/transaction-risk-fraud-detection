"""
Model prediction and inference module.
"""
import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple, Any, Union
import logging
from datetime import datetime
import pickle
import json
import warnings
warnings.filterwarnings('ignore')

from .model_registry import ModelRegistry, ModelStage
from ..data.preprocessing import DataPreprocessor
from ..data.feature_engineering import TransactionFeatureEngineer
from ..evaluation.explainability import ModelExplainability

logger = logging.getLogger(__name__)


class RiskPredictor:
    """Predicts transaction risk using trained models."""
    
    def __init__(self, config: Dict):
        self.config = config
        self.model_registry = ModelRegistry(config.get('model_registry', {}))
        self.preprocessor = DataPreprocessor(config.get('preprocessing', {}))
        self.feature_engineer = TransactionFeatureEngineer(config.get('feature_engineering', {}))
        self.current_model = None
        self.current_model_metadata = None
        self.explainer = None
        self.feature_names = []
        self.prediction_cache = {}
        self.load_production_model()
    
    def load_production_model(self, model_name: str = "fraud_detection"):
        """Load the current production model."""
        try:
            result = self.model_registry.get_production_model(model_name)
            if result is None:
                logger.error(f"No production model found for {model_name}")
                return False
            
            self.current_model, self.current_model_metadata = result
            self.feature_names = self.current_model_metadata.features
            
            # Initialize explainer
            self.explainer = ModelExplainability(
                model=self.current_model,
                feature_names=self.feature_names,
                config=self.config.get('explainability', {})
            )
            
            logger.info(f"Loaded production model: {self.current_model_metadata.model_id}")
            logger.info(f"Model features: {len(self.feature_names)}")
            logger.info(f"Model metrics: {self.current_model_metadata.metrics}")
            
            return True
            
        except Exception as e:
            logger.error(f"Failed to load production model: {str(e)}")
            return False
    
    def load_specific_model(self, model_id: str):
        """Load a specific model by ID."""
        try:
            self.current_model, self.current_model_metadata = self.model_registry.load_model(model_id)
            self.feature_names = self.current_model_metadata.features
            
            # Initialize explainer
            self.explainer = ModelExplainability(
                model=self.current_model,
                feature_names=self.feature_names,
                config=self.config.get('explainability', {})
            )
            
            logger.info(f"Loaded model: {model_id}")
            return True
            
        except Exception as e:
            logger.error(f"Failed to load model {model_id}: {str(e)}")
            return False
    
    def preprocess_transaction(self, transaction: Dict) -> pd.DataFrame:
        """Preprocess a single transaction."""
        try:
            # Convert to DataFrame
            transaction_df = pd.DataFrame([transaction])
            
            # Basic cleaning
            transaction_df = self.preprocessor.clean_data(transaction_df)
            
            # Handle missing values
            transaction_df = self.preprocessor.handle_missing_values(transaction_df, strategy='impute')
            
            # Create temporal features
            transaction_df = self.preprocessor.create_temporal_features(transaction_df)
            
            # Encode categorical features
            transaction_df = self.preprocessor.encode_categorical_features(transaction_df)
            
            # Scale numerical features
            transaction_df = self.preprocessor.scale_numerical_features(transaction_df)
            
            return transaction_df
            
        except Exception as e:
            logger.error(f"Failed to preprocess transaction: {str(e)}")
            raise
    
    def engineer_features(self, transaction_df: pd.DataFrame) -> pd.DataFrame:
        """Engineer features for a transaction."""
        try:
            # Create all features
            features_df = self.feature_engineer.create_all_features(transaction_df)
            
            # Ensure all required features are present
            missing_features = set(self.feature_names) - set(features_df.columns)
            if missing_features:
                logger.warning(f"Missing features: {missing_features}")
                for feature in missing_features:
                    features_df[feature] = 0  # Fill with default value
            
            # Select only the features needed by the model
            available_features = [f for f in self.feature_names if f in features_df.columns]
            features_df = features_df[available_features]
            
            return features_df
            
        except Exception as e:
            logger.error(f"Failed to engineer features: {str(e)}")
            raise
    
    def predict_risk(self, transaction: Dict) -> Dict[str, Any]:
        """Predict risk for a single transaction."""
        try:
            # Generate cache key
            cache_key = self._generate_cache_key(transaction)
            
            # Check cache
            if cache_key in self.prediction_cache:
                logger.debug(f"Cache hit for transaction: {cache_key}")
                return self.prediction_cache[cache_key]
            
            # Preprocess transaction
            preprocessed_df = self.preprocess_transaction(transaction)
            
            # Engineer features
            features_df = self.engineer_features(preprocessed_df)
            
            # Ensure correct feature order
            features_df = features_df.reindex(columns=self.feature_names, fill_value=0)
            
            # Make prediction
            if hasattr(self.current_model, 'predict_proba'):
                risk_score = self.current_model.predict_proba(features_df)[0, 1]
            else:
                risk_score = float(self.current_model.predict(features_df)[0])
            
            # Apply threshold
            threshold = self.config.get('prediction_threshold', 0.5)
            prediction = 1 if risk_score >= threshold else 0
            
            # Calculate confidence
            confidence = self._calculate_confidence(risk_score, prediction)
            
            # Prepare result
            result = {
                'transaction_id': transaction.get('transaction_id', 'unknown'),
                'risk_score': float(risk_score),
                'prediction': int(prediction),
                'confidence': float(confidence),
                'model_id': self.current_model_metadata.model_id,
                'model_version': self.current_model_metadata.version,
                'timestamp': datetime.now().isoformat(),
                'features_used': len(self.feature_names),
                'threshold_used': threshold
            }
            
            # Cache result
            self.prediction_cache[cache_key] = result
            
            # Manage cache size
            self._manage_cache()
            
            logger.debug(f"Prediction completed: {result}")
            return result
            
        except Exception as e:
            logger.error(f"Prediction failed: {str(e)}")
            raise
    
    def predict_with_explanation(self, transaction: Dict) -> Dict[str, Any]:
        """Predict risk with SHAP explanation."""
        try:
            # Get basic prediction
            prediction = self.predict_risk(transaction)
            
            # Generate explanation if explainer is available
            if self.explainer:
                # Preprocess and engineer features
                preprocessed_df = self.preprocess_transaction(transaction)
                features_df = self.engineer_features(preprocessed_df)
                features_df = features_df.reindex(columns=self.feature_names, fill_value=0)
                
                # Generate explanation
                explanation = self.explainer.explain_prediction(features_df, instance_index=0)
                
                # Add explanation to result
                prediction['explanation'] = explanation
                prediction['feature_contributions'] = explanation.get('top_features', [])
                prediction['risk_factors'] = self._extract_risk_factors(explanation)
            
            return prediction
            
        except Exception as e:
            logger.error(f"Prediction with explanation failed: {str(e)}")
            # Return prediction without explanation
            return self.predict_risk(transaction)
    
    def predict_batch(self, transactions: List[Dict]) -> List[Dict]:
        """Predict risk for a batch of transactions."""
        try:
            results = []
            
            for transaction in transactions:
                try:
                    result = self.predict_risk(transaction)
                    results.append(result)
                except Exception as e:
                    logger.error(f"Failed to predict transaction {transaction.get('transaction_id', 'unknown')}: {str(e)}")
                    # Add error result
                    results.append({
                        'transaction_id': transaction.get('transaction_id', 'unknown'),
                        'error': str(e),
                        'timestamp': datetime.now().isoformat()
                    })
            
            # Add batch summary
            if results and not any('error' in r for r in results):
                batch_summary = self._create_batch_summary(results)
                for result in results:
                    result['batch_summary'] = batch_summary
            
            return results
            
        except Exception as e:
            logger.error(f"Batch prediction failed: {str(e)}")
            raise
    
    def _generate_cache_key(self, transaction: Dict) -> str:
        """Generate cache key for a transaction."""
        import hashlib
        
        # Create string representation of key transaction attributes
        key_parts = [
            str(transaction.get('transaction_id', '')),
            str(transaction.get('amount', 0)),
            str(transaction.get('customer_id', '')),
            str(transaction.get('merchant_id', '')),
            str(transaction.get('timestamp', ''))[:19]  # First 19 chars for YYYY-MM-DDTHH:MM:SS
        ]
        
        key_string = '|'.join(key_parts)
        return hashlib.md5(key_string.encode()).hexdigest()[:16]
    
    def _calculate_confidence(self, risk_score: float, prediction: int) -> float:
        """Calculate prediction confidence."""
        if prediction == 1:
            # Confidence increases as risk score moves away from threshold
            threshold = self.config.get('prediction_threshold', 0.5)
            confidence = (risk_score - threshold) / (1 - threshold)
        else:
            # Confidence increases as risk score moves away from threshold
            threshold = self.config.get('prediction_threshold', 0.5)
            confidence = (threshold - risk_score) / threshold
        
        # Clip to [0, 1] range
        confidence = max(0, min(1, confidence))
        
        # Apply sigmoid smoothing
        confidence = 1 / (1 + np.exp(-10 * (confidence - 0.5)))
        
        return confidence
    
    def _extract_risk_factors(self, explanation: Dict) -> List[str]:
        """Extract risk factors from explanation."""
        risk_factors = []
        
        top_features = explanation.get('top_features', [])
        for feature in top_features[:3]:  # Top 3 features
            feature_name = feature.get('feature', '')
            contribution = feature.get('contribution', 0)
            
            if contribution > 0:  # Only positive contributions increase risk
                if 'amount' in feature_name.lower():
                    risk_factors.append("High transaction amount")
                elif 'unusual' in feature_name.lower():
                    risk_factors.append("Unusual transaction pattern")
                elif 'time' in feature_name.lower() or 'hour' in feature_name.lower():
                    risk_factors.append("Unusual transaction time")
                elif 'location' in feature_name.lower():
                    risk_factors.append("Unusual location")
                elif 'velocity' in feature_name.lower():
                    risk_factors.append("High transaction velocity")
        
        return risk_factors
    
    def _create_batch_summary(self, results: List[Dict]) -> Dict:
        """Create summary statistics for a batch."""
        risk_scores = [r['risk_score'] for r in results]
        predictions = [r['prediction'] for r in results]
        
        return {
            'batch_size': len(results),
            'fraud_count': sum(predictions),
            'fraud_rate': sum(predictions) / len(results),
            'avg_risk_score': np.mean(risk_scores),
            'std_risk_score': np.std(risk_scores),
            'min_risk_score': min(risk_scores),
            'max_risk_score': max(risk_scores),
            'high_risk_count': sum(1 for r in risk_scores if r >= 0.7),
            'medium_risk_count': sum(1 for r in risk_scores if 0.3 <= r < 0.7),
            'low_risk_count': sum(1 for r in risk_scores if r < 0.3)
        }
    
    def _manage_cache(self, max_size: int = 10000):
        """Manage prediction cache size."""
        if len(self.prediction_cache) > max_size:
            # Remove oldest entries
            cache_keys = list(self.prediction_cache.keys())
            keys_to_remove = cache_keys[:len(cache_keys) - max_size // 2]
            
            for key in keys_to_remove:
                del self.prediction_cache[key]
            
            logger.debug(f"Cache cleaned: removed {len(keys_to_remove)} entries")
    
    def get_model_info(self) -> Dict:
        """Get information about the current model."""
        if not self.current_model_metadata:
            return {'error': 'No model loaded'}
        
        return {
            'model_id': self.current_model_metadata.model_id,
            'model_name': self.current_model_metadata.model_name,
            'version': self.current_model_metadata.version,
            'stage': self.current_model_metadata.stage.value,
            'status': self.current_model_metadata.status.value,
            'created_at': self.current_model_metadata.created_at.isoformat(),
            'metrics': self.current_model_metadata.metrics,
            'features_count': len(self.feature_names),
            'performance_thresholds': self.current_model_metadata.performance_thresholds
        }
    
    def get_feature_importance(self, top_n: int = 20) -> List[Dict]:
        """Get feature importance from the model."""
        if self.current_model is None:
            return []
        
        try:
            if hasattr(self.current_model, 'feature_importances_'):
                importances = self.current_model.feature_importances_
            elif hasattr(self.current_model, 'coef_'):
                importances = np.abs(self.current_model.coef_[0])
            else:
                return []
            
            # Create feature importance list
            feature_importance = []
            for i, (feature, importance) in enumerate(zip(self.feature_names, importances)):
                feature_importance.append({
                    'rank': i + 1,
                    'feature': feature,
                    'importance': float(importance),
                    'normalized_importance': float(importance / np.sum(importances))
                })
            
            # Sort by importance
            feature_importance.sort(key=lambda x: x['importance'], reverse=True)
            
            return feature_importance[:top_n]
            
        except Exception as e:
            logger.error(f"Failed to get feature importance: {str(e)}")
            return []
    
    def validate_model(self, validation_data: pd.DataFrame, actual_labels: pd.Series) -> Dict:
        """Validate model performance on new data."""
        try:
            from ..evaluation.metrics import ModelEvaluator
            
            # Preprocess and engineer features
            processed_data = self.preprocessor.transform(validation_data)
            features_df = self.feature_engineer.create_all_features(processed_data)
            features_df = features_df.reindex(columns=self.feature_names, fill_value=0)
            
            # Make predictions
            if hasattr(self.current_model, 'predict_proba'):
                predictions_proba = self.current_model.predict_proba(features_df)[:, 1]
            else:
                predictions_proba = self.current_model.predict(features_df).astype(float)
            
            # Evaluate
            evaluator = ModelEvaluator(self.config.get('evaluation', {}))
            metrics = evaluator.calculate_all_metrics(actual_labels, predictions_proba)
            
            # Check against performance thresholds
            thresholds = self.current_model_metadata.performance_thresholds
            validation_passed = True
            failed_metrics = []
            
            for metric_name, threshold_value in thresholds.items():
                if metric_name in metrics and metrics[metric_name] < threshold_value:
                    validation_passed = False
                    failed_metrics.append({
                        'metric': metric_name,
                        'threshold': threshold_value,
                        'actual': metrics[metric_name],
                        'deviation': metrics[metric_name] - threshold_value
                    })
            
            return {
                'validation_passed': validation_passed,
                'metrics': metrics,
                'failed_metrics': failed_metrics,
                'sample_size': len(validation_data),
                'fraud_rate': float(actual_labels.mean()),
                'timestamp': datetime.now().isoformat()
            }
            
        except Exception as e:
            logger.error(f"Model validation failed: {str(e)}")
            return {
                'validation_passed': False,
                'error': str(e),
                'timestamp': datetime.now().isoformat()
            }
    
    def clear_cache(self):
        """Clear prediction cache."""
        self.prediction_cache.clear()
        logger.info("Prediction cache cleared")


class StreamingPredictor(RiskPredictor):
    """Predictor optimized for streaming data."""
    
    def __init__(self, config: Dict):
        super().__init__(config)
        self.window_size = config.get('window_size', 1000)
        self.recent_predictions = []
        self.statistics = {
            'total_predictions': 0,
            'fraud_predictions': 0,
            'avg_processing_time_ms': 0,
            'window_statistics': {}
        }
    
    def predict_stream(self, transaction_stream, batch_size: int = 100):
        """Predict risk for streaming transactions."""
        batch = []
        
        for transaction in transaction_stream:
            batch.append(transaction)
            
            if len(batch) >= batch_size:
                # Process batch
                results = self.predict_batch(batch)
                
                # Update statistics
                self._update_statistics(results)
                
                # Yield results
                for result in results:
                    yield result
                
                batch = []
        
        # Process remaining transactions
        if batch:
            results = self.predict_batch(batch)
            self._update_statistics(results)
            for result in results:
                yield result
    
    def _update_statistics(self, results: List[Dict]):
        """Update streaming statistics."""
        valid_results = [r for r in results if 'error' not in r]
        
        if not valid_results:
            return
        
        # Update counts
        self.statistics['total_predictions'] += len(valid_results)
        self.statistics['fraud_predictions'] += sum(r['prediction'] for r in valid_results)
        
        # Update window statistics
        self.recent_predictions.extend(valid_results)
        if len(self.recent_predictions) > self.window_size:
            self.recent_predictions = self.recent_predictions[-self.window_size:]
        
        # Calculate window statistics
        if self.recent_predictions:
            window_risk_scores = [r['risk_score'] for r in self.recent_predictions]
            window_predictions = [r['prediction'] for r in self.recent_predictions]
            
            self.statistics['window_statistics'] = {
                'window_size': len(self.recent_predictions),
                'fraud_rate': sum(window_predictions) / len(window_predictions),
                'avg_risk_score': np.mean(window_risk_scores),
                'std_risk_score': np.std(window_risk_scores),
                'high_risk_rate': sum(1 for r in window_risk_scores if r >= 0.7) / len(window_risk_scores)
            }
    
    def get_streaming_statistics(self) -> Dict:
        """Get current streaming statistics."""
        return {
            **self.statistics,
            'current_window_size': len(self.recent_predictions),
            'timestamp': datetime.now().isoformat()
        }


# Factory function
def create_predictor(config: Dict = None, streaming: bool = False) -> RiskPredictor:
    """Create a predictor instance."""
    if config is None:
        config = {
            'prediction_threshold': 0.5,
            'model_registry': {'registry_path': 'models/registry'},
            'preprocessing': {},
            'feature_engineering': {},
            'explainability': {'sample_size': 1000}
        }
    
    if streaming:
        return StreamingPredictor(config)
    else:
        return RiskPredictor(config)