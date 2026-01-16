"""
Advanced feature engineering for transaction risk detection.
"""
import pandas as pd
import numpy as np
from typing import List, Dict, Optional, Tuple, Any
from datetime import datetime, timedelta
import logging
from scipy import stats
import hashlib
import json
from dataclasses import dataclass
from enum import Enum

logger = logging.getLogger(__name__)


class FeatureCategory(Enum):
    """Categories of features."""
    BASIC = "basic"
    TIME = "time"
    CUSTOMER = "customer"
    MERCHANT = "merchant"
    PATTERN = "pattern"
    RISK = "risk"
    AGGREGATION = "aggregation"
    DERIVED = "derived"


@dataclass
class FeatureDefinition:
    """Definition of a feature."""
    name: str
    category: FeatureCategory
    description: str
    dtype: str
    computation: str
    dependencies: List[str]
    version: str = "1.0.0"


class TransactionFeatureEngineer:
    """Engineers features for transaction risk detection."""
    
    def __init__(self, config: Dict):
        self.config = config
        self.feature_definitions: Dict[str, FeatureDefinition] = {}
        self.feature_store = {}
        self.customer_profiles = {}
        self.merchant_profiles = {}
        self._initialize_feature_definitions()
        
    def _initialize_feature_definitions(self):
        """Initialize feature definitions."""
        # Basic features
        self._add_feature_definition(
            name="amount_log",
            category=FeatureCategory.BASIC,
            description="Natural logarithm of transaction amount",
            dtype="float",
            computation="np.log1p(df['amount'])",
            dependencies=["amount"]
        )
        
        self._add_feature_definition(
            name="amount_squared",
            category=FeatureCategory.BASIC,
            description="Square of transaction amount",
            dtype="float",
            computation="df['amount'] ** 2",
            dependencies=["amount"]
        )
        
        # Time features
        self._add_feature_definition(
            name="transaction_hour",
            category=FeatureCategory.TIME,
            description="Hour of transaction (0-23)",
            dtype="int",
            computation="df['timestamp'].dt.hour",
            dependencies=["timestamp"]
        )
        
        self._add_feature_definition(
            name="transaction_dayofweek",
            category=FeatureCategory.TIME,
            description="Day of week (0=Monday, 6=Sunday)",
            dtype="int",
            computation="df['timestamp'].dt.dayofweek",
            dependencies=["timestamp"]
        )
        
        self._add_feature_definition(
            name="is_weekend",
            category=FeatureCategory.TIME,
            description="Indicator for weekend transactions",
            dtype="int",
            computation="(df['timestamp'].dt.dayofweek >= 5).astype(int)",
            dependencies=["timestamp"]
        )
        
        # Customer features
        self._add_feature_definition(
            name="time_since_last_tx",
            category=FeatureCategory.CUSTOMER,
            description="Time since customer's last transaction (seconds)",
            dtype="float",
            computation="self._compute_time_since_last_tx(df)",
            dependencies=["timestamp", "customer_id"]
        )
        
        self._add_feature_definition(
            name="customer_tx_count_24h",
            category=FeatureCategory.CUSTOMER,
            description="Customer transaction count in last 24 hours",
            dtype="int",
            computation="self._compute_customer_tx_count(df, '24h')",
            dependencies=["timestamp", "customer_id"]
        )
        
        # Merchant features
        self._add_feature_definition(
            name="merchant_historical_fraud_rate",
            category=FeatureCategory.MERCHANT,
            description="Historical fraud rate for merchant",
            dtype="float",
            computation="self._compute_merchant_fraud_rate(df)",
            dependencies=["merchant_id", "is_fraud"]
        )
        
        # Pattern features
        self._add_feature_definition(
            name="is_unusual_location",
            category=FeatureCategory.PATTERN,
            description="Indicator for unusual transaction location",
            dtype="int",
            computation="self._compute_unusual_location(df)",
            dependencies=["customer_id", "location"]
        )
        
        # Risk features
        self._add_feature_definition(
            name="is_high_amount",
            category=FeatureCategory.RISK,
            description="Indicator for high amount transactions",
            dtype="int",
            computation="(df['amount'] > df['amount'].quantile(0.95)).astype(int)",
            dependencies=["amount"]
        )
        
        # Aggregation features
        self._add_feature_definition(
            name="rolling_24h_amount_mean",
            category=FeatureCategory.AGGREGATION,
            description="24-hour rolling mean of transaction amounts",
            dtype="float",
            computation="self._compute_rolling_statistic(df, 'amount', '24h', 'mean')",
            dependencies=["timestamp", "customer_id", "amount"]
        )
    
    def _add_feature_definition(self, name: str, category: FeatureCategory, 
                               description: str, dtype: str, 
                               computation: str, dependencies: List[str]):
        """Add a feature definition."""
        self.feature_definitions[name] = FeatureDefinition(
            name=name,
            category=category,
            description=description,
            dtype=dtype,
            computation=computation,
            dependencies=dependencies
        )
    
    def create_all_features(self, df: pd.DataFrame, 
                          feature_categories: List[FeatureCategory] = None) -> pd.DataFrame:
        """Create all engineered features."""
        logger.info("Starting feature engineering")
        
        # Make a copy to avoid modifying original
        features_df = df.copy()
        
        # Determine which features to create
        if feature_categories is None:
            feature_categories = [cat for cat in FeatureCategory]
        
        # Track created features
        created_features = []
        
        # Create features by category
        for category in feature_categories:
            category_features = [
                fd for fd in self.feature_definitions.values() 
                if fd.category == category
            ]
            
            if not category_features:
                continue
            
            logger.info(f"Creating {len(category_features)} {category.value} features")
            
            for feature_def in category_features:
                try:
                    # Check if dependencies are available
                    missing_deps = [
                        dep for dep in feature_def.dependencies 
                        if dep not in features_df.columns
                    ]
                    
                    if missing_deps:
                        logger.warning(
                            f"Skipping {feature_def.name}: missing dependencies {missing_deps}"
                        )
                        continue
                    
                    # Compute feature
                    feature_value = self._compute_feature(features_df, feature_def)
                    features_df[feature_def.name] = feature_value
                    created_features.append(feature_def.name)
                    
                except Exception as e:
                    logger.error(f"Failed to create feature {feature_def.name}: {str(e)}")
        
        # Create derived features that depend on other engineered features
        features_df = self._create_derived_features(features_df, created_features)
        
        # Update feature store with computed values
        self._update_feature_store(features_df, created_features)
        
        logger.info(f"Created {len(created_features)} features")
        return features_df
    
    def _compute_feature(self, df: pd.DataFrame, feature_def: FeatureDefinition) -> pd.Series:
        """Compute a single feature based on its definition."""
        # Use eval for simple computations
        if feature_def.computation.startswith("df["):
            return eval(feature_def.computation)
        
        # Use method calls for complex computations
        elif feature_def.computation.startswith("self."):
            method_name = feature_def.computation.split("(")[0].replace("self.", "")
            method = getattr(self, method_name)
            return method(df, *feature_def.computation.split("(")[1].strip(")").split(","))
        
        else:
            raise ValueError(f"Unknown computation type: {feature_def.computation}")
    
    def _compute_time_since_last_tx(self, df: pd.DataFrame) -> pd.Series:
        """Compute time since last transaction for each customer."""
        df = df.sort_values(['customer_id', 'timestamp'])
        
        # Group by customer and compute time differences
        time_since_last = df.groupby('customer_id')['timestamp'].diff()
        
        # Convert to seconds
        time_since_last_seconds = time_since_last.dt.total_seconds()
        
        # For first transaction of each customer, use a large value
        time_since_last_seconds = time_since_last_seconds.fillna(86400)  # 24 hours
        
        return time_since_last_seconds
    
    def _compute_customer_tx_count(self, df: pd.DataFrame, window: str) -> pd.Series:
        """Compute customer transaction count in rolling window."""
        df = df.sort_values(['customer_id', 'timestamp'])
        
        # Create a copy with timestamp as index for rolling operations
        df_indexed = df.set_index('timestamp')
        
        # Group by customer and compute rolling count
        rolling_counts = (
            df_indexed.groupby('customer_id', group_keys=False)
            .rolling(window, min_periods=1)['transaction_id']
            .count()
            .reset_index(level=0, drop=True)
        )
        
        # Align with original dataframe
        rolling_counts = rolling_counts.reindex(df.index).fillna(1)
        
        return rolling_counts.astype(int)
    
    def _compute_merchant_fraud_rate(self, df: pd.DataFrame) -> pd.Series:
        """Compute historical fraud rate for each merchant."""
        if 'is_fraud' not in df.columns:
            logger.warning("'is_fraud' column not found. Using placeholder values.")
            return pd.Series(0.01, index=df.index)
        
        # Calculate fraud rate for each merchant
        merchant_fraud_rate = df.groupby('merchant_id')['is_fraud'].transform('mean')
        
        # Fill NaN with global fraud rate
        global_fraud_rate = df['is_fraud'].mean()
        merchant_fraud_rate = merchant_fraud_rate.fillna(global_fraud_rate)
        
        return merchant_fraud_rate
    
    def _compute_unusual_location(self, df: pd.DataFrame) -> pd.Series:
        """Compute if location is unusual for customer."""
        # For each customer, find their most common location
        customer_common_location = (
            df.groupby('customer_id')['location']
            .agg(lambda x: x.mode()[0] if len(x.mode()) > 0 else None)
        )
        
        # Map to dataframe
        df['customer_common_location'] = df['customer_id'].map(customer_common_location)
        
        # Determine if current location is unusual
        is_unusual = (df['location'] != df['customer_common_location']).astype(int)
        
        # Clean up
        df.drop('customer_common_location', axis=1, inplace=True)
        
        return is_unusual
    
    def _compute_rolling_statistic(self, df: pd.DataFrame, column: str, 
                                 window: str, statistic: str) -> pd.Series:
        """Compute rolling statistic for a column."""
        df = df.sort_values(['customer_id', 'timestamp'])
        
        # Create a copy with timestamp as index
        df_indexed = df.set_index('timestamp')
        
        # Group by customer and compute rolling statistic
        if statistic == 'mean':
            rolling_stat = (
                df_indexed.groupby('customer_id', group_keys=False)[column]
                .rolling(window, min_periods=1)
                .mean()
            )
        elif statistic == 'std':
            rolling_stat = (
                df_indexed.groupby('customer_id', group_keys=False)[column]
                .rolling(window, min_periods=2)
                .std()
            )
        elif statistic == 'sum':
            rolling_stat = (
                df_indexed.groupby('customer_id', group_keys=False)[column]
                .rolling(window, min_periods=1)
                .sum()
            )
        elif statistic == 'count':
            rolling_stat = (
                df_indexed.groupby('customer_id', group_keys=False)
                .rolling(window, min_periods=1)[column]
                .count()
            )
        else:
            raise ValueError(f"Unsupported statistic: {statistic}")
        
        # Align with original dataframe
        rolling_stat = rolling_stat.reindex(df.index).fillna(0)
        
        return rolling_stat
    
    def _create_derived_features(self, df: pd.DataFrame, 
                               existing_features: List[str]) -> pd.DataFrame:
        """Create derived features that depend on other engineered features."""
        derived_df = df.copy()
        
        # Amount deviation from customer average
        if 'amount' in df.columns and 'rolling_24h_amount_mean' in df.columns:
            derived_df['amount_deviation_from_avg'] = (
                df['amount'] - df['rolling_24h_amount_mean']
            ) / np.maximum(df['rolling_24h_amount_mean'], 1)
        
        # Z-score for transaction amount
        if 'amount' in df.columns:
            derived_df['amount_z_score'] = np.abs(stats.zscore(df['amount'].fillna(0)))
        
        # Time-based risk score
        if 'transaction_hour' in df.columns:
            # Higher risk during unusual hours (10 PM - 6 AM)
            derived_df['time_risk_score'] = (
                ((df['transaction_hour'] >= 22) | (df['transaction_hour'] <= 6))
                .astype(int) * 0.3
            )
        
        # Combined risk indicators
        risk_indicators = []
        if 'is_high_amount' in df.columns:
            risk_indicators.append(df['is_high_amount'] * 0.4)
        if 'is_unusual_location' in df.columns:
            risk_indicators.append(df['is_unusual_location'] * 0.3)
        if 'time_risk_score' in derived_df.columns:
            risk_indicators.append(derived_df['time_risk_score'])
        
        if risk_indicators:
            derived_df['combined_risk_indicator'] = sum(risk_indicators)
        
        # Customer behavior score
        customer_features = [
            f for f in existing_features 
            if f.startswith('customer_') or f.startswith('time_since_')
        ]
        
        if customer_features:
            # Simple average of normalized customer features
            customer_scores = []
            for feat in customer_features:
                if feat in df.columns:
                    # Normalize
                    if df[feat].std() > 0:
                        normalized = (df[feat] - df[feat].mean()) / df[feat].std()
                        customer_scores.append(normalized)
            
            if customer_scores:
                derived_df['customer_behavior_score'] = pd.concat(customer_scores, axis=1).mean(axis=1)
        
        return derived_df
    
    def _update_feature_store(self, df: pd.DataFrame, features: List[str]):
        """Update feature store with computed values."""
        for feature in features:
            if feature in df.columns:
                # Store feature statistics
                self.feature_store[feature] = {
                    'mean': float(df[feature].mean()),
                    'std': float(df[feature].std()),
                    'min': float(df[feature].min()),
                    'max': float(df[feature].max()),
                    'null_count': int(df[feature].isnull().sum()),
                    'computed_at': datetime.now().isoformat()
                }
    
    def create_feature_signature(self, features: List[str]) -> str:
        """Create a unique signature for a set of features."""
        features_str = ''.join(sorted(features))
        return hashlib.md5(features_str.encode()).hexdigest()[:8]
    
    def get_feature_summary(self) -> pd.DataFrame:
        """Get summary of all feature definitions."""
        summary_data = []
        for feature_def in self.feature_definitions.values():
            summary_data.append({
                'feature': feature_def.name,
                'category': feature_def.category.value,
                'description': feature_def.description,
                'dtype': feature_def.dtype,
                'dependencies': ', '.join(feature_def.dependencies),
                'version': feature_def.version
            })
        
        return pd.DataFrame(summary_data)
    
    def save_feature_metadata(self, filepath: str):
        """Save feature metadata to file."""
        metadata = {
            'feature_definitions': {
                name: {
                    'category': fd.category.value,
                    'description': fd.description,
                    'dtype': fd.dtype,
                    'dependencies': fd.dependencies,
                    'version': fd.version
                }
                for name, fd in self.feature_definitions.items()
            },
            'feature_store': self.feature_store,
            'created_at': datetime.now().isoformat(),
            'config': self.config
        }
        
        with open(filepath, 'w') as f:
            json.dump(metadata, f, indent=2)
        
        logger.info(f"Feature metadata saved to {filepath}")
    
    def load_feature_metadata(self, filepath: str):
        """Load feature metadata from file."""
        with open(filepath, 'r') as f:
            metadata = json.load(f)
        
        # Recreate feature definitions
        self.feature_definitions.clear()
        for name, fd_data in metadata['feature_definitions'].items():
            self.feature_definitions[name] = FeatureDefinition(
                name=name,
                category=FeatureCategory(fd_data['category']),
                description=fd_data['description'],
                dtype=fd_data['dtype'],
                computation="",  # Computation not saved
                dependencies=fd_data['dependencies'],
                version=fd_data['version']
            )
        
        self.feature_store = metadata.get('feature_store', {})
        logger.info(f"Feature metadata loaded from {filepath}")
    
    def validate_features(self, df: pd.DataFrame, features: List[str]) -> Dict[str, Any]:
        """Validate engineered features."""
        validation_results = {
            'missing_features': [],
            'null_features': [],
            'constant_features': [],
            'correlated_features': []
        }
        
        # Check for missing features
        for feature in features:
            if feature not in df.columns:
                validation_results['missing_features'].append(feature)
        
        # Check for null values
        null_counts = df[features].isnull().sum()
        for feature, count in null_counts.items():
            if count > 0:
                null_percentage = count / len(df) * 100
                validation_results['null_features'].append({
                    'feature': feature,
                    'null_count': int(count),
                    'null_percentage': float(null_percentage)
                })
        
        # Check for constant features
        for feature in features:
            if feature in df.columns:
                if df[feature].nunique() == 1:
                    validation_results['constant_features'].append(feature)
        
        # Check for highly correlated features
        if len(features) > 1:
            corr_matrix = df[features].corr().abs()
            upper_tri = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))
            high_corr_pairs = []
            
            for i in range(len(features)):
                for j in range(i+1, len(features)):
                    if abs(corr_matrix.iloc[i, j]) > 0.95:
                        high_corr_pairs.append({
                            'feature1': features[i],
                            'feature2': features[j],
                            'correlation': float(corr_matrix.iloc[i, j])
                        })
            
            validation_results['correlated_features'] = high_corr_pairs
        
        return validation_results


# Feature engineering pipeline
class FeatureEngineeringPipeline:
    """Orchestrates the feature engineering process."""
    
    def __init__(self, config: Dict):
        self.config = config
        self.feature_engineer = TransactionFeatureEngineer(config)
        self.preprocessor = None  # Would be initialized with a preprocessor
        self.feature_selector = None  # Would be initialized with a feature selector
    
    def fit_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Fit the pipeline and transform the data."""
        logger.info("Starting feature engineering pipeline")
        
        # Step 1: Preprocessing
        if self.preprocessor:
            df = self.preprocessor.fit_transform(df)
        
        # Step 2: Feature engineering
        df = self.feature_engineer.create_all_features(df)
        
        # Step 3: Feature selection (if configured)
        if self.feature_selector:
            df = self.feature_selector.fit_transform(df)
        
        logger.info(f"Feature engineering completed. Final shape: {df.shape}")
        return df
    
    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Transform new data using fitted pipeline."""
        # Step 1: Preprocessing
        if self.preprocessor:
            df = self.preprocessor.transform(df)
        
        # Step 2: Feature engineering
        df = self.feature_engineer.create_all_features(df)
        
        # Step 3: Feature selection
        if self.feature_selector:
            df = self.feature_selector.transform(df)
        
        return df
    
    def save_pipeline(self, filepath: str):
        """Save the feature engineering pipeline."""
        pipeline_data = {
            'feature_engineer': self.feature_engineer,
            'config': self.config,
            'saved_at': datetime.now().isoformat()
        }
        
        import pickle
        with open(filepath, 'wb') as f:
            pickle.dump(pipeline_data, f)
        
        logger.info(f"Feature engineering pipeline saved to {filepath}")
    
    def load_pipeline(self, filepath: str):
        """Load the feature engineering pipeline."""
        import pickle
        with open(filepath, 'rb') as f:
            pipeline_data = pickle.load(f)
        
        self.feature_engineer = pipeline_data['feature_engineer']
        self.config = pipeline_data['config']
        
        logger.info(f"Feature engineering pipeline loaded from {filepath}")