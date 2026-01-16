"""
Feature building and transformation pipeline.
"""
import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple, Any, Union, Callable
import logging
from datetime import datetime, timedelta
import hashlib
import json
import pickle
from dataclasses import dataclass, asdict
from enum import Enum
import warnings
warnings.filterwarnings('ignore')

from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.preprocessing import StandardScaler, LabelEncoder, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer

logger = logging.getLogger(__name__)


class FeatureType(Enum):
    """Types of features."""
    NUMERICAL = "numerical"
    CATEGORICAL = "categorical"
    DATETIME = "datetime"
    BOOLEAN = "boolean"
    TEXT = "text"
    DERIVED = "derived"


@dataclass
class FeatureDefinition:
    """Definition of a feature."""
    name: str
    feature_type: FeatureType
    description: str
    source_columns: List[str]
    transformation: str
    version: str = "1.0.0"
    created_at: str = None
    validation_rules: Dict = None
    
    def __post_init__(self):
        if self.created_at is None:
            self.created_at = datetime.now().isoformat()
        if self.validation_rules is None:
            self.validation_rules = {}


class FeatureBuilder:
    """Builds features from raw transaction data."""
    
    def __init__(self, config: Dict):
        self.config = config
        self.feature_definitions: Dict[str, FeatureDefinition] = {}
        self.transformers: Dict[str, Any] = {}
        self.feature_stats: Dict[str, Dict] = {}
        self._initialize_feature_definitions()
        
    def _initialize_feature_definitions(self):
        """Initialize standard feature definitions."""
        # Basic features
        self._add_feature_definition(
            name="amount_log",
            feature_type=FeatureType.NUMERICAL,
            description="Natural logarithm of transaction amount",
            source_columns=["amount"],
            transformation="np.log1p(df['amount'])"
        )
        
        self._add_feature_definition(
            name="amount_squared",
            feature_type=FeatureType.NUMERICAL,
            description="Square of transaction amount",
            source_columns=["amount"],
            transformation="df['amount'] ** 2"
        )
        
        # Time-based features
        self._add_feature_definition(
            name="transaction_hour",
            feature_type=FeatureType.NUMERICAL,
            description="Hour of transaction (0-23)",
            source_columns=["timestamp"],
            transformation="df['timestamp'].dt.hour"
        )
        
        self._add_feature_definition(
            name="is_weekend",
            feature_type=FeatureType.BOOLEAN,
            description="Whether transaction occurred on weekend",
            source_columns=["timestamp"],
            transformation="(df['timestamp'].dt.dayofweek >= 5).astype(int)"
        )
        
        # Customer behavior features
        self._add_feature_definition(
            name="time_since_last_tx",
            feature_type=FeatureType.NUMERICAL,
            description="Seconds since customer's last transaction",
            source_columns=["timestamp", "customer_id"],
            transformation="self._compute_time_since_last(df)"
        )
        
        self._add_feature_definition(
            name="customer_avg_amount",
            feature_type=FeatureType.NUMERICAL,
            description="Customer's average transaction amount",
            source_columns=["amount", "customer_id"],
            transformation="self._compute_customer_avg(df, 'amount')"
        )
        
        # Merchant features
        self._add_feature_definition(
            name="merchant_historical_fraud_rate",
            feature_type=FeatureType.NUMERICAL,
            description="Historical fraud rate for merchant",
            source_columns=["merchant_id", "is_fraud"],
            transformation="self._compute_merchant_fraud_rate(df)"
        )
        
        # Pattern features
        self._add_feature_definition(
            name="is_unusual_location",
            feature_type=FeatureType.BOOLEAN,
            description="Transaction from unusual location for customer",
            source_columns=["customer_id", "location"],
            transformation="self._compute_unusual_location(df)"
        )
        
        self._add_feature_definition(
            name="is_high_amount",
            feature_type=FeatureType.BOOLEAN,
            description="Transaction amount above 95th percentile",
            source_columns=["amount"],
            transformation="(df['amount'] > df['amount'].quantile(0.95)).astype(int)"
        )
        
        logger.info(f"Initialized {len(self.feature_definitions)} feature definitions")
    
    def _add_feature_definition(
        self,
        name: str,
        feature_type: FeatureType,
        description: str,
        source_columns: List[str],
        transformation: str
    ):
        """Add a feature definition."""
        self.feature_definitions[name] = FeatureDefinition(
            name=name,
            feature_type=feature_type,
            description=description,
            source_columns=source_columns,
            transformation=transformation
        )
    
    def build_features(
        self,
        df: pd.DataFrame,
        feature_list: Optional[List[str]] = None,
        compute_stats: bool = True
    ) -> pd.DataFrame:
        """Build features from raw data."""
        logger.info(f"Building features from {len(df)} transactions")
        
        if feature_list is None:
            feature_list = list(self.feature_definitions.keys())
        
        # Create a copy of the dataframe
        features_df = df.copy()
        
        # Track which features were successfully built
        built_features = []
        failed_features = []
        
        for feature_name in feature_list:
            if feature_name not in self.feature_definitions:
                logger.warning(f"Feature definition not found: {feature_name}")
                failed_features.append(feature_name)
                continue
            
            feature_def = self.feature_definitions[feature_name]
            
            try:
                # Check if all source columns are available
                missing_cols = [
                    col for col in feature_def.source_columns
                    if col not in features_df.columns
                ]
                
                if missing_cols:
                    logger.warning(
                        f"Cannot build {feature_name}: missing columns {missing_cols}"
                    )
                    failed_features.append(feature_name)
                    continue
                
                # Build the feature
                feature_value = self._build_single_feature(features_df, feature_def)
                features_df[feature_name] = feature_value
                built_features.append(feature_name)
                
                logger.debug(f"Built feature: {feature_name}")
                
            except Exception as e:
                logger.error(f"Failed to build feature {feature_name}: {str(e)}")
                failed_features.append(feature_name)
        
        # Compute statistics for built features
        if compute_stats and built_features:
            self._compute_feature_statistics(features_df, built_features)
        
        logger.info(
            f"Feature building completed: {len(built_features)} built, "
            f"{len(failed_features)} failed"
        )
        
        return features_df
    
    def _build_single_feature(
        self,
        df: pd.DataFrame,
        feature_def: FeatureDefinition
    ) -> pd.Series:
        """Build a single feature based on its definition."""
        if feature_def.transformation.startswith("self."):
            # Call instance method
            method_name = feature_def.transformation.split("(")[0].replace("self.", "")
            method = getattr(self, method_name)
            
            # Extract arguments from transformation string
            args_str = feature_def.transformation.split("(")[1].rstrip(")")
            if args_str:
                args = [arg.strip().strip("'\"") for arg in args_str.split(",")]
                return method(df, *args)
            else:
                return method(df)
        else:
            # Evaluate transformation expression
            return eval(feature_def.transformation)
    
    def _compute_time_since_last(self, df: pd.DataFrame) -> pd.Series:
        """Compute time since last transaction for each customer."""
        df = df.sort_values(['customer_id', 'timestamp'])
        
        # Group by customer and compute time differences
        time_since_last = df.groupby('customer_id')['timestamp'].diff()
        
        # Convert to seconds
        time_since_last_seconds = time_since_last.dt.total_seconds()
        
        # For first transaction of each customer, use a default value
        time_since_last_seconds = time_since_last_seconds.fillna(86400)  # 24 hours
        
        return time_since_last_seconds
    
    def _compute_customer_avg(
        self,
        df: pd.DataFrame,
        column: str,
        window: str = "all"
    ) -> pd.Series:
        """Compute rolling average for customer."""
        df = df.sort_values(['customer_id', 'timestamp'])
        
        if window == "all":
            # Cumulative average
            customer_avg = df.groupby('customer_id')[column].expanding().mean().reset_index(level=0, drop=True)
        else:
            # Rolling window average
            df_indexed = df.set_index('timestamp')
            customer_avg = (
                df_indexed.groupby('customer_id', group_keys=False)[column]
                .rolling(window, min_periods=1)
                .mean()
            )
            customer_avg = customer_avg.reindex(df.index)
        
        return customer_avg.fillna(df[column].mean())
    
    def _compute_merchant_fraud_rate(self, df: pd.DataFrame) -> pd.Series:
        """Compute historical fraud rate for each merchant."""
        if 'is_fraud' not in df.columns:
            logger.warning("'is_fraud' column not found. Using placeholder fraud rate.")
            return pd.Series(0.01, index=df.index)
        
        # Calculate expanding fraud rate for each merchant
        df = df.sort_values(['merchant_id', 'timestamp'])
        
        # Group by merchant and compute expanding mean of fraud flag
        merchant_fraud_rate = (
            df.groupby('merchant_id')['is_fraud']
            .expanding()
            .mean()
            .reset_index(level=0, drop=True)
        )
        
        # Fill NaN with global fraud rate
        global_fraud_rate = df['is_fraud'].mean()
        merchant_fraud_rate = merchant_fraud_rate.fillna(global_fraud_rate)
        
        return merchant_fraud_rate
    
    def _compute_unusual_location(self, df: pd.DataFrame) -> pd.Series:
        """Compute if location is unusual for customer."""
        # For each customer, find their most common location
        customer_common_location = (
            df.groupby('customer_id')['location']
            .transform(lambda x: x.mode()[0] if len(x.mode()) > 0 else None)
        )
        
        # Determine if current location is unusual
        is_unusual = (df['location'] != customer_common_location).astype(int)
        
        return is_unusual
    
    def _compute_feature_statistics(self, df: pd.DataFrame, features: List[str]):
        """Compute statistics for features."""
        for feature in features:
            if feature not in df.columns:
                continue
            
            if df[feature].dtype in [np.float64, np.int64]:
                self.feature_stats[feature] = {
                    'mean': float(df[feature].mean()),
                    'std': float(df[feature].std()),
                    'min': float(df[feature].min()),
                    'max': float(df[feature].max()),
                    'median': float(df[feature].median()),
                    'q1': float(df[feature].quantile(0.25)),
                    'q3': float(df[feature].quantile(0.75)),
                    'null_count': int(df[feature].isnull().sum()),
                    'null_percentage': float(df[feature].isnull().mean() * 100)
                }
            elif df[feature].dtype == 'bool' or df[feature].dtype == 'int8':
                self.feature_stats[feature] = {
                    'true_count': int(df[feature].sum()),
                    'false_count': int((~df[feature]).sum()),
                    'true_percentage': float(df[feature].mean() * 100),
                    'null_count': int(df[feature].isnull().sum())
                }
            else:
                self.feature_stats[feature] = {
                    'unique_count': int(df[feature].nunique()),
                    'most_common': str(df[feature].mode().iloc[0]) if not df[feature].mode().empty else None,
                    'most_common_count': int(df[feature].value_counts().iloc[0]) if not df[feature].empty else 0,
                    'null_count': int(df[feature].isnull().sum())
                }
    
    def create_feature_pipeline(
        self,
        numerical_features: List[str],
        categorical_features: List[str],
        boolean_features: List[str]
    ) -> Pipeline:
        """Create a scikit-learn pipeline for feature transformation."""
        # Numerical transformers
        numerical_transformer = Pipeline(steps=[
            ('imputer', SimpleImputer(strategy='median')),
            ('scaler', StandardScaler())
        ])
        
        # Categorical transformers
        categorical_transformer = Pipeline(steps=[
            ('imputer', SimpleImputer(strategy='constant', fill_value='missing')),
            ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
        ])
        
        # Boolean transformers (just pass through)
        boolean_transformer = Pipeline(steps=[
            ('imputer', SimpleImputer(strategy='most_frequent'))
        ])
        
        # Column transformer
        preprocessor = ColumnTransformer(
            transformers=[
                ('num', numerical_transformer, numerical_features),
                ('cat', categorical_transformer, categorical_features),
                ('bool', boolean_transformer, boolean_features)
            ],
            remainder='drop'
        )
        
        # Create pipeline
        pipeline = Pipeline(steps=[
            ('preprocessor', preprocessor)
        ])
        
        return pipeline
    
    def save_feature_definitions(self, filepath: str):
        """Save feature definitions to file."""
        definitions_dict = {
            name: asdict(fd)
            for name, fd in self.feature_definitions.items()
        }
        
        with open(filepath, 'w') as f:
            json.dump(definitions_dict, f, indent=2, default=str)
        
        logger.info(f"Feature definitions saved to {filepath}")
    
    def load_feature_definitions(self, filepath: str):
        """Load feature definitions from file."""
        with open(filepath, 'r') as f:
            definitions_dict = json.load(f)
        
        self.feature_definitions.clear()
        for name, fd_dict in definitions_dict.items():
            self.feature_definitions[name] = FeatureDefinition(
                name=name,
                feature_type=FeatureType(fd_dict['feature_type']),
                description=fd_dict['description'],
                source_columns=fd_dict['source_columns'],
                transformation=fd_dict['transformation'],
                version=fd_dict.get('version', '1.0.0'),
                created_at=fd_dict.get('created_at'),
                validation_rules=fd_dict.get('validation_rules', {})
            )
        
        logger.info(f"Loaded {len(self.feature_definitions)} feature definitions from {filepath}")


class FeatureTransformer(BaseEstimator, TransformerMixin):
    """Scikit-learn compatible feature transformer."""
    
    def __init__(self, feature_builder: FeatureBuilder, feature_list: List[str]):
        self.feature_builder = feature_builder
        self.feature_list = feature_list
        self.fitted_features = []
        
    def fit(self, X: pd.DataFrame, y=None):
        """Fit the transformer."""
        # Build features to compute statistics
        _ = self.feature_builder.build_features(X, self.feature_list, compute_stats=True)
        self.fitted_features = self.feature_list
        return self
    
    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Transform data by building features."""
        return self.feature_builder.build_features(
            X, self.feature_list, compute_stats=False
        )[self.feature_list]
    
    def get_feature_names(self) -> List[str]:
        """Get feature names."""
        return self.fitted_features


class FeaturePipeline:
    """Orchestrates the complete feature engineering pipeline."""
    
    def __init__(self, config: Dict):
        self.config = config
        self.feature_builder = FeatureBuilder(config)
        self.transformers = {}
        self.pipeline = None
        
    def create_pipeline(
        self,
        feature_groups: Dict[str, List[str]]
    ) -> Pipeline:
        """Create a complete feature engineering pipeline."""
        steps = []
        
        # Add feature building step
        all_features = []
        for group_name, features in feature_groups.items():
            all_features.extend(features)
        
        feature_transformer = FeatureTransformer(self.feature_builder, all_features)
        steps.append(('feature_builder', feature_transformer))
        
        # Add preprocessing step
        numerical_features = [
            f for f in all_features
            if self.feature_builder.feature_definitions.get(f, FeatureDefinition(
                name=f, feature_type=FeatureType.NUMERICAL,
                description='', source_columns=[], transformation=''
            )).feature_type == FeatureType.NUMERICAL
        ]
        
        categorical_features = [
            f for f in all_features
            if self.feature_builder.feature_definitions.get(f, FeatureDefinition(
                name=f, feature_type=FeatureType.CATEGORICAL,
                description='', source_columns=[], transformation=''
            )).feature_type == FeatureType.CATEGORICAL
        ]
        
        boolean_features = [
            f for f in all_features
            if self.feature_builder.feature_definitions.get(f, FeatureDefinition(
                name=f, feature_type=FeatureType.BOOLEAN,
                description='', source_columns=[], transformation=''
            )).feature_type == FeatureType.BOOLEAN
        ]
        
        preprocessor = self.feature_builder.create_feature_pipeline(
            numerical_features, categorical_features, boolean_features
        )
        steps.append(('preprocessor', preprocessor))
        
        # Create pipeline
        self.pipeline = Pipeline(steps)
        return self.pipeline
    
    def fit(self, X: pd.DataFrame, y=None):
        """Fit the pipeline."""
        if self.pipeline is None:
            raise ValueError("Pipeline not created. Call create_pipeline() first.")
        
        self.pipeline.fit(X, y)
        return self
    
    def transform(self, X: pd.DataFrame) -> np.ndarray:
        """Transform data using the pipeline."""
        if self.pipeline is None:
            raise ValueError("Pipeline not created. Call create_pipeline() first.")
        
        return self.pipeline.transform(X)
    
    def fit_transform(self, X: pd.DataFrame, y=None) -> np.ndarray:
        """Fit and transform data."""
        return self.fit(X, y).transform(X)
    
    def get_feature_names(self) -> List[str]:
        """Get feature names after transformation."""
        if self.pipeline is None:
            return []
        
        # Get feature names from the preprocessor
        preprocessor = self.pipeline.named_steps.get('preprocessor')
        if preprocessor is None:
            return []
        
        # This is simplified - in practice would need to handle
        # one-hot encoded feature names
        feature_builder = self.pipeline.named_steps.get('feature_builder')
        if feature_builder:
            return feature_builder.get_feature_names()
        
        return []


def create_feature_signature(features: List[str], version: str = "1.0.0") -> str:
    """Create a unique signature for a feature set."""
    features_str = ','.join(sorted(features)) + f'|{version}'
    return hashlib.md5(features_str.encode()).hexdigest()[:16]