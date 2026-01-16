"""
Model registry for versioning, storage, and deployment of ML models.
"""
import pickle
import json
import yaml
import hashlib
import logging
import os
import shutil
from typing import Dict, List, Optional, Tuple, Any, Union
from datetime import datetime, timedelta
from dataclasses import dataclass, asdict
from enum import Enum
import boto3
from botocore.exceptions import ClientError
import mlflow
import mlflow.sklearn
from mlflow.tracking import MlflowClient
import pandas as pd
import numpy as np
from pathlib import Path
import tempfile
import zipfile
import warnings
warnings.filterwarnings('ignore')

logger = logging.getLogger(__name__)


class ModelStage(Enum):
    """Model lifecycle stages."""
    NONE = "None"
    STAGING = "Staging"
    PRODUCTION = "Production"
    ARCHIVED = "Archived"


class ModelStatus(Enum):
    """Model status."""
    TRAINED = "trained"
    VALIDATED = "validated"
    DEPLOYED = "deployed"
    FAILED = "failed"
    RETIRED = "retired"


@dataclass
class ModelMetadata:
    """Metadata for a registered model."""
    model_id: str
    model_name: str
    version: str
    stage: ModelStage
    status: ModelStatus
    created_at: datetime
    updated_at: datetime
    description: str
    tags: Dict[str, str]
    metrics: Dict[str, float]
    parameters: Dict[str, Any]
    features: List[str]
    training_data_info: Dict[str, Any]
    performance_thresholds: Dict[str, float]
    
    def to_dict(self) -> Dict:
        """Convert to dictionary."""
        data = asdict(self)
        data['stage'] = self.stage.value
        data['status'] = self.status.value
        data['created_at'] = self.created_at.isoformat()
        data['updated_at'] = self.updated_at.isoformat()
        return data
    
    @classmethod
    def from_dict(cls, data: Dict) -> 'ModelMetadata':
        """Create from dictionary."""
        data['stage'] = ModelStage(data['stage'])
        data['status'] = ModelStatus(data['status'])
        data['created_at'] = datetime.fromisoformat(data['created_at'])
        data['updated_at'] = datetime.fromisoformat(data['updated_at'])
        return cls(**data)


class ModelRegistry:
    """Manages model versioning, storage, and deployment."""
    
    def __init__(self, config: Dict):
        self.config = config
        self.registry_path = config.get('registry_path', 'models/registry')
        self.metadata_path = os.path.join(self.registry_path, 'metadata')
        self.models_path = os.path.join(self.registry_path, 'models')
        
        # Create directories if they don't exist
        os.makedirs(self.metadata_path, exist_ok=True)
        os.makedirs(self.models_path, exist_ok=True)
        
        # Initialize MLflow if configured
        self.mlflow_enabled = config.get('mlflow', {}).get('enabled', False)
        if self.mlflow_enabled:
            self._init_mlflow()
        
        # Initialize S3 if configured
        self.s3_enabled = config.get('s3', {}).get('enabled', False)
        if self.s3_enabled:
            self._init_s3()
        
        # Cache for loaded models
        self.model_cache = {}
        self.metadata_cache = {}
        
        logger.info(f"Model Registry initialized at {self.registry_path}")
    
    def _init_mlflow(self):
        """Initialize MLflow tracking."""
        mlflow_config = self.config.get('mlflow', {})
        mlflow.set_tracking_uri(mlflow_config.get('tracking_uri', 'http://localhost:5000'))
        mlflow.set_experiment(mlflow_config.get('experiment_name', 'fraud-detection'))
        self.mlflow_client = MlflowClient()
        logger.info("MLflow initialized")
    
    def _init_s3(self):
        """Initialize AWS S3 client."""
        s3_config = self.config.get('s3', {})
        self.s3_bucket = s3_config.get('bucket_name')
        self.s3_prefix = s3_config.get('prefix', 'models/')
        
        self.s3_client = boto3.client(
            's3',
            aws_access_key_id=s3_config.get('access_key_id'),
            aws_secret_access_key=s3_config.get('secret_access_key'),
            region_name=s3_config.get('region', 'us-east-1')
        )
        logger.info(f"S3 initialized with bucket: {self.s3_bucket}")
    
    def register_model(
        self,
        model: Any,
        model_name: str,
        version: str,
        metrics: Dict[str, float],
        parameters: Dict[str, Any],
        features: List[str],
        training_data_info: Dict[str, Any],
        description: str = "",
        tags: Optional[Dict[str, str]] = None,
        stage: ModelStage = ModelStage.NONE,
        performance_thresholds: Optional[Dict[str, float]] = None
    ) -> str:
        """Register a new model version."""
        logger.info(f"Registering model: {model_name} version {version}")
        
        # Generate unique model ID
        model_id = self._generate_model_id(model_name, version)
        
        # Create metadata
        metadata = ModelMetadata(
            model_id=model_id,
            model_name=model_name,
            version=version,
            stage=stage,
            status=ModelStatus.TRAINED,
            created_at=datetime.now(),
            updated_at=datetime.now(),
            description=description,
            tags=tags or {},
            metrics=metrics,
            parameters=parameters,
            features=features,
            training_data_info=training_data_info,
            performance_thresholds=performance_thresholds or {
                'min_auc': 0.85,
                'min_precision': 0.80,
                'min_recall': 0.75
            }
        )
        
        # Save model locally
        model_path = self._save_model_local(model, model_id, metadata)
        
        # Save metadata
        metadata_path = self._save_metadata_local(metadata)
        
        # Register with MLflow if enabled
        if self.mlflow_enabled:
            self._register_with_mlflow(model, metadata, model_path)
        
        # Upload to S3 if enabled
        if self.s3_enabled:
            self._upload_to_s3(model_path, metadata_path, model_id)
        
        # Cache metadata
        self.metadata_cache[model_id] = metadata
        
        logger.info(f"Model registered successfully: {model_id}")
        return model_id
    
    def _generate_model_id(self, model_name: str, version: str) -> str:
        """Generate unique model ID."""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        unique_str = f"{model_name}_{version}_{timestamp}"
        return hashlib.md5(unique_str.encode()).hexdigest()[:16]
    
    def _save_model_local(self, model: Any, model_id: str, metadata: ModelMetadata) -> str:
        """Save model to local filesystem."""
        model_dir = os.path.join(self.models_path, model_id)
        os.makedirs(model_dir, exist_ok=True)
        
        # Save model file
        model_file = os.path.join(model_dir, 'model.pkl')
        with open(model_file, 'wb') as f:
            pickle.dump(model, f)
        
        # Save additional model artifacts
        artifacts = {
            'metadata': metadata.to_dict(),
            'created_at': datetime.now().isoformat(),
            'model_type': type(model).__name__
        }
        
        artifacts_file = os.path.join(model_dir, 'artifacts.json')
        with open(artifacts_file, 'w') as f:
            json.dump(artifacts, f, indent=2, default=str)
        
        # Create version file
        version_file = os.path.join(model_dir, 'VERSION')
        with open(version_file, 'w') as f:
            f.write(metadata.version)
        
        logger.debug(f"Model saved locally: {model_file}")
        return model_dir
    
    def _save_metadata_local(self, metadata: ModelMetadata) -> str:
        """Save metadata to local filesystem."""
        metadata_file = os.path.join(self.metadata_path, f"{metadata.model_id}.json")
        
        with open(metadata_file, 'w') as f:
            json.dump(metadata.to_dict(), f, indent=2, default=str)
        
        logger.debug(f"Metadata saved locally: {metadata_file}")
        return metadata_file
    
    def _register_with_mlflow(self, model: Any, metadata: ModelMetadata, model_path: str):
        """Register model with MLflow."""
        try:
            with mlflow.start_run(run_name=f"{metadata.model_name}_{metadata.version}"):
                # Log parameters
                for key, value in metadata.parameters.items():
                    mlflow.log_param(key, value)
                
                # Log metrics
                for key, value in metadata.metrics.items():
                    mlflow.log_metric(key, value)
                
                # Log tags
                for key, value in metadata.tags.items():
                    mlflow.set_tag(key, value)
                
                # Log model
                mlflow.sklearn.log_model(
                    model,
                    "model",
                    registered_model_name=metadata.model_name
                )
                
                # Log additional artifacts
                mlflow.log_artifact(os.path.join(model_path, 'artifacts.json'))
                mlflow.log_dict(metadata.to_dict(), "metadata.json")
                
                # Set model stage
                if metadata.stage != ModelStage.NONE:
                    mlflow.register_model(
                        f"runs:/{mlflow.active_run().info.run_id}/model",
                        metadata.model_name
                    )
                    
                    # Transition to stage
                    self.mlflow_client.transition_model_version_stage(
                        name=metadata.model_name,
                        version=mlflow.active_run().info.run_id,
                        stage=metadata.stage.value
                    )
                
                logger.info(f"Model registered with MLflow: {metadata.model_name}")
                
        except Exception as e:
            logger.error(f"Failed to register with MLflow: {str(e)}")
    
    def _upload_to_s3(self, model_path: str, metadata_path: str, model_id: str):
        """Upload model and metadata to S3."""
        try:
            # Upload model directory as zip
            zip_path = f"{model_path}.zip"
            with zipfile.ZipFile(zip_path, 'w', zipfile.ZIP_DEFLATED) as zipf:
                for root, _, files in os.walk(model_path):
                    for file in files:
                        file_path = os.path.join(root, file)
                        arcname = os.path.relpath(file_path, model_path)
                        zipf.write(file_path, arcname)
            
            # Upload zip file
            s3_model_key = f"{self.s3_prefix}{model_id}/model.zip"
            self.s3_client.upload_file(zip_path, self.s3_bucket, s3_model_key)
            
            # Upload metadata
            s3_metadata_key = f"{self.s3_prefix}{model_id}/metadata.json"
            self.s3_client.upload_file(metadata_path, self.s3_bucket, s3_metadata_key)
            
            # Clean up zip file
            os.remove(zip_path)
            
            logger.info(f"Model uploaded to S3: {s3_model_key}")
            
        except Exception as e:
            logger.error(f"Failed to upload to S3: {str(e)}")
    
    def load_model(self, model_id: str) -> Tuple[Any, ModelMetadata]:
        """Load a model by ID."""
        # Check cache first
        if model_id in self.model_cache:
            logger.debug(f"Loading model {model_id} from cache")
            return self.model_cache[model_id], self.metadata_cache[model_id]
        
        # Try to load from local filesystem
        model, metadata = self._load_model_local(model_id)
        
        if model is None and self.s3_enabled:
            # Try to load from S3
            model, metadata = self._load_model_from_s3(model_id)
        
        if model is None:
            raise ValueError(f"Model not found: {model_id}")
        
        # Cache loaded model
        self.model_cache[model_id] = model
        self.metadata_cache[model_id] = metadata
        
        logger.info(f"Model loaded: {model_id}")
        return model, metadata
    
    def _load_model_local(self, model_id: str) -> Tuple[Optional[Any], Optional[ModelMetadata]]:
        """Load model from local filesystem."""
        model_dir = os.path.join(self.models_path, model_id)
        model_file = os.path.join(model_dir, 'model.pkl')
        metadata_file = os.path.join(self.metadata_path, f"{model_id}.json")
        
        if not os.path.exists(model_file) or not os.path.exists(metadata_file):
            return None, None
        
        try:
            # Load model
            with open(model_file, 'rb') as f:
                model = pickle.load(f)
            
            # Load metadata
            with open(metadata_file, 'r') as f:
                metadata_dict = json.load(f)
                metadata = ModelMetadata.from_dict(metadata_dict)
            
            return model, metadata
            
        except Exception as e:
            logger.error(f"Failed to load model locally: {str(e)}")
            return None, None
    
    def _load_model_from_s3(self, model_id: str) -> Tuple[Optional[Any], Optional[ModelMetadata]]:
        """Load model from S3."""
        try:
            # Create temporary directory
            with tempfile.TemporaryDirectory() as temp_dir:
                # Download model zip
                s3_model_key = f"{self.s3_prefix}{model_id}/model.zip"
                zip_path = os.path.join(temp_dir, 'model.zip')
                
                self.s3_client.download_file(self.s3_bucket, s3_model_key, zip_path)
                
                # Extract zip
                model_dir = os.path.join(temp_dir, 'model')
                with zipfile.ZipFile(zip_path, 'r') as zipf:
                    zipf.extractall(model_dir)
                
                # Load model
                model_file = os.path.join(model_dir, 'model.pkl')
                with open(model_file, 'rb') as f:
                    model = pickle.load(f)
                
                # Download metadata
                s3_metadata_key = f"{self.s3_prefix}{model_id}/metadata.json"
                metadata_path = os.path.join(temp_dir, 'metadata.json')
                self.s3_client.download_file(self.s3_bucket, s3_metadata_key, metadata_path)
                
                # Load metadata
                with open(metadata_path, 'r') as f:
                    metadata_dict = json.load(f)
                    metadata = ModelMetadata.from_dict(metadata_dict)
                
                return model, metadata
                
        except Exception as e:
            logger.error(f"Failed to load model from S3: {str(e)}")
            return None, None
    
    def get_model_metadata(self, model_id: str) -> Optional[ModelMetadata]:
        """Get metadata for a model."""
        if model_id in self.metadata_cache:
            return self.metadata_cache[model_id]
        
        metadata_file = os.path.join(self.metadata_path, f"{model_id}.json")
        
        if os.path.exists(metadata_file):
            with open(metadata_file, 'r') as f:
                metadata_dict = json.load(f)
                metadata = ModelMetadata.from_dict(metadata_dict)
                self.metadata_cache[model_id] = metadata
                return metadata
        
        return None
    
    def list_models(
        self,
        model_name: Optional[str] = None,
        stage: Optional[ModelStage] = None,
        status: Optional[ModelStatus] = None,
        limit: int = 100
    ) -> List[ModelMetadata]:
        """List models with optional filtering."""
        models = []
        
        # Load all metadata files
        for filename in os.listdir(self.metadata_path):
            if filename.endswith('.json'):
                try:
                    metadata_file = os.path.join(self.metadata_path, filename)
                    with open(metadata_file, 'r') as f:
                        metadata_dict = json.load(f)
                        metadata = ModelMetadata.from_dict(metadata_dict)
                    
                    # Apply filters
                    if model_name and metadata.model_name != model_name:
                        continue
                    if stage and metadata.stage != stage:
                        continue
                    if status and metadata.status != status:
                        continue
                    
                    models.append(metadata)
                    
                    if len(models) >= limit:
                        break
                        
                except Exception as e:
                    logger.error(f"Failed to load metadata from {filename}: {str(e)}")
        
        # Sort by creation date (newest first)
        models.sort(key=lambda x: x.created_at, reverse=True)
        
        return models
    
    def update_model_stage(self, model_id: str, stage: ModelStage) -> bool:
        """Update the stage of a model."""
        metadata = self.get_model_metadata(model_id)
        if not metadata:
            logger.error(f"Model not found: {model_id}")
            return False
        
        metadata.stage = stage
        metadata.updated_at = datetime.now()
        
        # Update local metadata
        metadata_file = os.path.join(self.metadata_path, f"{model_id}.json")
        with open(metadata_file, 'w') as f:
            json.dump(metadata.to_dict(), f, indent=2, default=str)
        
        # Update MLflow if enabled
        if self.mlflow_enabled:
            try:
                # Find the MLflow run for this model
                runs = mlflow.search_runs(
                    filter_string=f"tags.model_id='{model_id}'"
                )
                if not runs.empty:
                    run_id = runs.iloc[0]['run_id']
                    self.mlflow_client.transition_model_version_stage(
                        name=metadata.model_name,
                        version=run_id,
                        stage=stage.value
                    )
            except Exception as e:
                logger.error(f"Failed to update MLflow stage: {str(e)}")
        
        logger.info(f"Updated model {model_id} stage to {stage.value}")
        return True
    
    def update_model_status(self, model_id: str, status: ModelStatus) -> bool:
        """Update the status of a model."""
        metadata = self.get_model_metadata(model_id)
        if not metadata:
            logger.error(f"Model not found: {model_id}")
            return False
        
        metadata.status = status
        metadata.updated_at = datetime.now()
        
        # Update local metadata
        metadata_file = os.path.join(self.metadata_path, f"{model_id}.json")
        with open(metadata_file, 'w') as f:
            json.dump(metadata.to_dict(), f, indent=2, default=str)
        
        logger.info(f"Updated model {model_id} status to {status.value}")
        return True
    
    def promote_to_production(self, model_id: str) -> bool:
        """Promote a model to production stage."""
        # First, demote current production model if exists
        production_models = self.list_models(stage=ModelStage.PRODUCTION)
        for prod_model in production_models:
            if prod_model.model_id != model_id:
                self.update_model_stage(prod_model.model_id, ModelStage.STAGING)
                logger.info(f"Demoted model {prod_model.model_id} to staging")
        
        # Promote new model to production
        success = self.update_model_stage(model_id, ModelStage.PRODUCTION)
        
        if success:
            logger.info(f"Promoted model {model_id} to production")
        
        return success
    
    def validate_model_performance(
        self,
        model_id: str,
        validation_metrics: Dict[str, float]
    ) -> Tuple[bool, Dict[str, Any]]:
        """Validate model performance against thresholds."""
        metadata = self.get_model_metadata(model_id)
        if not metadata:
            return False, {"error": "Model not found"}
        
        thresholds = metadata.performance_thresholds
        validation_results = {
            'passed': True,
            'checks': {},
            'deviations': {}
        }
        
        # Check each metric against thresholds
        for metric_name, threshold_value in thresholds.items():
            if metric_name in validation_metrics:
                actual_value = validation_metrics[metric_name]
                passes = actual_value >= threshold_value
                
                validation_results['checks'][metric_name] = {
                    'threshold': threshold_value,
                    'actual': actual_value,
                    'passes': passes,
                    'deviation': actual_value - threshold_value
                }
                
                if not passes:
                    validation_results['passed'] = False
                    validation_results['deviations'][metric_name] = {
                        'threshold': threshold_value,
                        'actual': actual_value,
                        'deviation': actual_value - threshold_value
                    }
        
        # Update model status based on validation
        if validation_results['passed']:
            self.update_model_status(model_id, ModelStatus.VALIDATED)
        else:
            self.update_model_status(model_id, ModelStatus.FAILED)
        
        return validation_results['passed'], validation_results
    
    def get_production_model(self, model_name: str) -> Optional[Tuple[Any, ModelMetadata]]:
        """Get the current production model for a given model name."""
        production_models = self.list_models(
            model_name=model_name,
            stage=ModelStage.PRODUCTION
        )
        
        if not production_models:
            logger.warning(f"No production model found for {model_name}")
            return None
        
        # Get the most recent production model
        latest_model = production_models[0]
        
        try:
            model, metadata = self.load_model(latest_model.model_id)
            return model, metadata
        except Exception as e:
            logger.error(f"Failed to load production model: {str(e)}")
            return None
    
    def delete_model(self, model_id: str, force: bool = False) -> bool:
        """Delete a model from the registry."""
        metadata = self.get_model_metadata(model_id)
        if not metadata:
            logger.error(f"Model not found: {model_id}")
            return False
        
        # Check if model is in production
        if metadata.stage == ModelStage.PRODUCTION and not force:
            logger.error(f"Cannot delete production model {model_id} without force flag")
            return False
        
        try:
            # Delete local files
            model_dir = os.path.join(self.models_path, model_id)
            if os.path.exists(model_dir):
                shutil.rmtree(model_dir)
            
            metadata_file = os.path.join(self.metadata_path, f"{model_id}.json")
            if os.path.exists(metadata_file):
                os.remove(metadata_file)
            
            # Delete from S3 if enabled
            if self.s3_enabled:
                try:
                    # Delete model zip
                    s3_model_key = f"{self.s3_prefix}{model_id}/model.zip"
                    self.s3_client.delete_object(Bucket=self.s3_bucket, Key=s3_model_key)
                    
                    # Delete metadata
                    s3_metadata_key = f"{self.s3_prefix}{model_id}/metadata.json"
                    self.s3_client.delete_object(Bucket=self.s3_bucket, Key=s3_metadata_key)
                except Exception as e:
                    logger.error(f"Failed to delete from S3: {str(e)}")
            
            # Remove from cache
            self.model_cache.pop(model_id, None)
            self.metadata_cache.pop(model_id, None)
            
            logger.info(f"Deleted model: {model_id}")
            return True
            
        except Exception as e:
            logger.error(f"Failed to delete model {model_id}: {str(e)}")
            return False
    
    def cleanup_old_models(self, days_to_keep: int = 30) -> int:
        """Clean up models older than specified days."""
        cutoff_date = datetime.now() - timedelta(days=days_to_keep)
        deleted_count = 0
        
        all_models = self.list_models()
        for metadata in all_models:
            if metadata.created_at < cutoff_date and metadata.stage != ModelStage.PRODUCTION:
                if self.delete_model(metadata.model_id, force=True):
                    deleted_count += 1
        
        logger.info(f"Cleaned up {deleted_count} models older than {days_to_keep} days")
        return deleted_count
    
    def generate_registry_report(self) -> Dict:
        """Generate registry report."""
        all_models = self.list_models(limit=1000)
        
        report = {
            'generated_at': datetime.now().isoformat(),
            'total_models': len(all_models),
            'models_by_stage': {},
            'models_by_status': {},
            'models_by_name': {},
            'recent_models': [],
            'production_models': []
        }
        
        # Count by stage, status, and name
        for metadata in all_models:
            stage = metadata.stage.value
            status = metadata.status.value
            name = metadata.model_name
            
            report['models_by_stage'][stage] = report['models_by_stage'].get(stage, 0) + 1
            report['models_by_status'][status] = report['models_by_status'].get(status, 0) + 1
            report['models_by_name'][name] = report['models_by_name'].get(name, 0) + 1
        
        # Recent models (last 7 days)
        week_ago = datetime.now() - timedelta(days=7)
        recent_models = [
            {
                'model_id': m.model_id,
                'model_name': m.model_name,
                'version': m.version,
                'stage': m.stage.value,
                'created_at': m.created_at.isoformat(),
                'metrics': {k: v for k, v in m.metrics.items() if k in ['auc_roc', 'f1']}
            }
            for m in all_models if m.created_at > week_ago
        ][:10]  # Limit to 10 most recent
        report['recent_models'] = recent_models
        
        # Production models
        production_models = [
            {
                'model_id': m.model_id,
                'model_name': m.model_name,
                'version': m.version,
                'created_at': m.created_at.isoformat(),
                'metrics': m.metrics
            }
            for m in all_models if m.stage == ModelStage.PRODUCTION
        ]
        report['production_models'] = production_models
        
        return report
    
    def export_registry(self, export_path: str) -> bool:
        """Export entire registry to a directory."""
        try:
            os.makedirs(export_path, exist_ok=True)
            
            # Copy models directory
            models_dest = os.path.join(export_path, 'models')
            if os.path.exists(self.models_path):
                shutil.copytree(self.models_path, models_dest, dirs_exist_ok=True)
            
            # Copy metadata directory
            metadata_dest = os.path.join(export_path, 'metadata')
            if os.path.exists(self.metadata_path):
                shutil.copytree(self.metadata_path, metadata_dest, dirs_exist_ok=True)
            
            # Generate and save report
            report = self.generate_registry_report()
            report_file = os.path.join(export_path, 'registry_report.json')
            with open(report_file, 'w') as f:
                json.dump(report, f, indent=2, default=str)
            
            logger.info(f"Registry exported to {export_path}")
            return True
            
        except Exception as e:
            logger.error(f"Failed to export registry: {str(e)}")
            return False


# Model registry factory
def create_model_registry(config: Dict = None) -> ModelRegistry:
    """Create a model registry instance."""
    if config is None:
        config = {
            'registry_path': 'models/registry',
            'mlflow': {'enabled': False},
            's3': {'enabled': False}
        }
    
    return ModelRegistry(config)