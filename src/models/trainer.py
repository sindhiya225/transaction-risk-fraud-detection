"""
Model training module for transaction risk detection.
"""
import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Optional, Any
import logging
from datetime import datetime
import pickle
import json
import warnings
warnings.filterwarnings('ignore')

from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV
from sklearn.metrics import (roc_auc_score, precision_score, recall_score, 
                           f1_score, confusion_matrix, classification_report)
from sklearn.ensemble import RandomForestClassifier, IsolationForest
from sklearn.preprocessing import StandardScaler, LabelEncoder
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline

import xgboost as xgb
import lightgbm as lgb
import catboost as cb

logger = logging.getLogger(__name__)


class RiskModelTrainer:
    """Trains and evaluates risk detection models."""
    
    def __init__(self, config: Dict):
        self.config = config
        self.models = {}
        self.scalers = {}
        self.encoders = {}
        self.feature_importance = {}
        self.best_params = {}
        
    def prepare_data(
        self, 
        df: pd.DataFrame, 
        target_col: str = 'is_fraud'
    ) -> Tuple[pd.DataFrame, pd.Series, List[str]]:
        """Prepare data for model training."""
        logger.info("Preparing data for model training")
        
        # Separate features and target
        X = df.drop(columns=[target_col, 'transaction_id', 'timestamp'], errors='ignore')
        y = df[target_col]
        
        # Identify categorical columns
        categorical_cols = X.select_dtypes(include=['object', 'category']).columns.tolist()
        numerical_cols = X.select_dtypes(include=[np.number]).columns.tolist()
        
        logger.info(f"Categorical columns: {categorical_cols}")
        logger.info(f"Numerical columns: {len(numerical_cols)}")
        
        # Encode categorical variables
        for col in categorical_cols:
            if col in X.columns:
                le = LabelEncoder()
                X[col] = le.fit_transform(X[col].astype(str))
                self.encoders[col] = le
        
        # Scale numerical features
        scaler = StandardScaler()
        X[numerical_cols] = scaler.fit_transform(X[numerical_cols])
        self.scalers['numerical'] = scaler
        
        # Handle missing values
        X = X.fillna(0)
        
        # Feature list for reference
        feature_names = X.columns.tolist()
        
        logger.info(f"Final feature matrix shape: {X.shape}")
        return X, y, feature_names
    
    def handle_class_imbalance(self, X: pd.DataFrame, y: pd.Series) -> Tuple[pd.DataFrame, pd.Series]:
        """Handle class imbalance using SMOTE."""
        logger.info(f"Original class distribution: {y.value_counts().to_dict()}")
        
        if self.config.get('use_smote', True):
            smote = SMOTE(random_state=42, sampling_strategy=0.5)
            X_resampled, y_resampled = smote.fit_resample(X, y)
            logger.info(f"Resampled class distribution: {pd.Series(y_resampled).value_counts().to_dict()}")
            return X_resampled, y_resampled
        
        return X, y
    
    def train_xgboost(
        self, 
        X_train: pd.DataFrame, 
        y_train: pd.Series,
        X_val: Optional[pd.DataFrame] = None,
        y_val: Optional[pd.Series] = None
    ) -> xgb.XGBClassifier:
        """Train XGBoost model."""
        logger.info("Training XGBoost model")
        
        # Default parameters
        params = {
            'objective': 'binary:logistic',
            'eval_metric': 'auc',
            'learning_rate': 0.01,
            'max_depth': 6,
            'min_child_weight': 1,
            'subsample': 0.8,
            'colsample_bytree': 0.8,
            'n_estimators': 1000,
            'random_state': 42,
            'scale_pos_weight': self.config.get('scale_pos_weight', 10),
            'n_jobs': -1,
            'verbosity': 0
        }
        
        # Update with config parameters if provided
        params.update(self.config.get('xgboost_params', {}))
        
        # Create and train model
        model = xgb.XGBClassifier(**params)
        
        if X_val is not None and y_val is not None:
            eval_set = [(X_train, y_train), (X_val, y_val)]
            model.fit(
                X_train, y_train,
                eval_set=eval_set,
                early_stopping_rounds=50,
                verbose=False
            )
        else:
            model.fit(X_train, y_train)
        
        # Store feature importance
        importance_df = pd.DataFrame({
            'feature': X_train.columns,
            'importance': model.feature_importances_
        }).sort_values('importance', ascending=False)
        
        self.feature_importance['xgboost'] = importance_df
        self.models['xgboost'] = model
        
        logger.info("XGBoost model training completed")
        return model
    
    def train_lightgbm(
        self, 
        X_train: pd.DataFrame, 
        y_train: pd.Series,
        X_val: Optional[pd.DataFrame] = None,
        y_val: Optional[pd.Series] = None
    ) -> lgb.LGBMClassifier:
        """Train LightGBM model."""
        logger.info("Training LightGBM model")
        
        params = {
            'objective': 'binary',
            'metric': 'auc',
            'boosting_type': 'gbdt',
            'learning_rate': 0.01,
            'num_leaves': 31,
            'max_depth': -1,
            'min_child_samples': 20,
            'subsample': 0.8,
            'colsample_bytree': 0.8,
            'reg_alpha': 0.1,
            'reg_lambda': 0.1,
            'n_estimators': 1000,
            'random_state': 42,
            'scale_pos_weight': self.config.get('scale_pos_weight', 10),
            'n_jobs': -1,
            'verbose': -1
        }
        
        params.update(self.config.get('lightgbm_params', {}))
        
        model = lgb.LGBMClassifier(**params)
        
        if X_val is not None and y_val is not None:
            eval_set = [(X_train, y_train), (X_val, y_val)]
            model.fit(
                X_train, y_train,
                eval_set=eval_set,
                early_stopping_rounds=50,
                verbose=False
            )
        else:
            model.fit(X_train, y_train)
        
        importance_df = pd.DataFrame({
            'feature': X_train.columns,
            'importance': model.feature_importances_
        }).sort_values('importance', ascending=False)
        
        self.feature_importance['lightgbm'] = importance_df
        self.models['lightgbm'] = model
        
        logger.info("LightGBM model training completed")
        return model
    
    def train_isolation_forest(self, X_train: pd.DataFrame) -> IsolationForest:
        """Train Isolation Forest for anomaly detection."""
        logger.info("Training Isolation Forest model")
        
        params = {
            'n_estimators': 100,
            'max_samples': 'auto',
            'contamination': 0.1,
            'random_state': 42,
            'n_jobs': -1,
            'verbose': 0
        }
        
        params.update(self.config.get('isolation_forest_params', {}))
        
        model = IsolationForest(**params)
        model.fit(X_train)
        
        self.models['isolation_forest'] = model
        logger.info("Isolation Forest training completed")
        return model
    
    def train_ensemble(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        X_val: pd.DataFrame,
        y_val: pd.Series
    ) -> Dict:
        """Train ensemble of models."""
        logger.info("Training ensemble model")
        
        # Train individual models
        xgb_model = self.train_xgboost(X_train, y_train, X_val, y_val)
        lgb_model = self.train_lightgbm(X_train, y_train, X_val, y_val)
        
        # Get predictions
        xgb_pred_proba = xgb_model.predict_proba(X_val)[:, 1]
        lgb_pred_proba = lgb_model.predict_proba(X_val)[:, 1]
        
        # Simple average ensemble
        ensemble_pred_proba = (xgb_pred_proba + lgb_pred_proba) / 2
        
        # Calculate ensemble metrics
        ensemble_metrics = self.evaluate_model(y_val, ensemble_pred_proba > 0.5, ensemble_pred_proba)
        
        self.models['ensemble'] = {
            'models': ['xgboost', 'lightgbm'],
            'weights': [0.5, 0.5],
            'metrics': ensemble_metrics
        }
        
        logger.info("Ensemble model training completed")
        return self.models['ensemble']
    
    def cross_validate(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        model_type: str = 'xgboost',
        n_splits: int = 5
    ) -> Dict:
        """Perform cross-validation."""
        logger.info(f"Performing {n_splits}-fold cross-validation for {model_type}")
        
        cv_scores = {
            'auc': [],
            'precision': [],
            'recall': [],
            'f1': []
        }
        
        skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
        
        for fold, (train_idx, val_idx) in enumerate(skf.split(X, y), 1):
            X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]
            y_train, y_val = y.iloc[train_idx], y.iloc[val_idx]
            
            # Handle imbalance for training fold
            X_train_res, y_train_res = self.handle_class_imbalance(X_train, y_train)
            
            # Train model
            if model_type == 'xgboost':
                model = self.train_xgboost(X_train_res, y_train_res, X_val, y_val)
            elif model_type == 'lightgbm':
                model = self.train_lightgbm(X_train_res, y_train_res, X_val, y_val)
            else:
                raise ValueError(f"Unknown model type: {model_type}")
            
            # Predict and evaluate
            y_pred_proba = model.predict_proba(X_val)[:, 1]
            y_pred = (y_pred_proba > 0.5).astype(int)
            
            # Calculate metrics
            cv_scores['auc'].append(roc_auc_score(y_val, y_pred_proba))
            cv_scores['precision'].append(precision_score(y_val, y_pred))
            cv_scores['recall'].append(recall_score(y_val, y_pred))
            cv_scores['f1'].append(f1_score(y_val, y_pred))
            
            logger.info(f"Fold {fold}: AUC = {cv_scores['auc'][-1]:.4f}, "
                       f"F1 = {cv_scores['f1'][-1]:.4f}")
        
        # Calculate average metrics
        avg_metrics = {k: np.mean(v) for k, v in cv_scores.items()}
        std_metrics = {k: np.std(v) for k, v in cv_scores.items()}
        
        logger.info(f"CV Results for {model_type}:")
        for metric in ['auc', 'f1']:
            logger.info(f"  {metric.upper()}: {avg_metrics[metric]:.4f} (±{std_metrics[metric]:.4f})")
        
        return {
            'avg_metrics': avg_metrics,
            'std_metrics': std_metrics,
            'fold_scores': cv_scores
        }
    
    def evaluate_model(
        self,
        y_true: pd.Series,
        y_pred: np.ndarray,
        y_pred_proba: np.ndarray
    ) -> Dict:
        """Evaluate model performance."""
        metrics = {
            'auc': roc_auc_score(y_true, y_pred_proba),
            'precision': precision_score(y_true, y_pred, zero_division=0),
            'recall': recall_score(y_true, y_pred, zero_division=0),
            'f1': f1_score(y_true, y_pred, zero_division=0),
            'confusion_matrix': confusion_matrix(y_true, y_pred).tolist()
        }
        
        # Classification report
        report = classification_report(y_true, y_pred, output_dict=True)
        metrics['classification_report'] = report
        
        # Calculate at different thresholds
        thresholds = [0.3, 0.5, 0.7, 0.9]
        threshold_metrics = {}
        
        for threshold in thresholds:
            y_pred_thresh = (y_pred_proba > threshold).astype(int)
            threshold_metrics[threshold] = {
                'precision': precision_score(y_true, y_pred_thresh, zero_division=0),
                'recall': recall_score(y_true, y_pred_thresh, zero_division=0),
                'f1': f1_score(y_true, y_pred_thresh, zero_division=0)
            }
        
        metrics['threshold_analysis'] = threshold_metrics
        
        logger.info(f"Model Evaluation:")
        logger.info(f"  AUC: {metrics['auc']:.4f}")
        logger.info(f"  Precision: {metrics['precision']:.4f}")
        logger.info(f"  Recall: {metrics['recall']:.4f}")
        logger.info(f"  F1-Score: {metrics['f1']:.4f}")
        
        return metrics
    
    def save_model(self, model_name: str, filepath: str):
        """Save trained model to disk."""
        if model_name in self.models:
            with open(filepath, 'wb') as f:
                pickle.dump({
                    'model': self.models[model_name],
                    'feature_importance': self.feature_importance.get(model_name),
                    'scalers': self.scalers,
                    'encoders': self.encoders,
                    'config': self.config,
                    'timestamp': datetime.now().isoformat()
                }, f)
            
            logger.info(f"Model saved to {filepath}")
        else:
            logger.error(f"Model {model_name} not found")
    
    def save_training_report(self, filepath: str):
        """Save comprehensive training report."""
        report = {
            'models_trained': list(self.models.keys()),
            'feature_importance': {
                name: df.head(20).to_dict('records') 
                for name, df in self.feature_importance.items()
            },
            'best_params': self.best_params,
            'training_date': datetime.now().isoformat(),
            'config': self.config
        }
        
        with open(filepath, 'w') as f:
            json.dump(report, f, indent=2)
        
        logger.info(f"Training report saved to {filepath}")