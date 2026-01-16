"""
Data preprocessing for transaction data.
"""
import pandas as pd
import numpy as np
from typing import List, Dict, Optional, Tuple, Any, Union
from datetime import datetime
import logging
import re
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.impute import SimpleImputer
import hashlib

logger = logging.getLogger(__name__)


class DataPreprocessor:
    """Preprocesses transaction data for modeling."""
    
    def __init__(self, config: Dict):
        self.config = config
        self.scalers = {}
        self.encoders = {}
        self.imputers = {}
        self.feature_stats = {}
        self.validation_rules = self._initialize_validation_rules()
    
    def _initialize_validation_rules(self) -> Dict:
        """Initialize data validation rules."""
        return {
            'amount': {
                'min': 0.01,
                'max': 1000000,
                'required': True
            },
            'timestamp': {
                'format': 'datetime',
                'required': True
            },
            'customer_id': {
                'pattern': r'^[A-Z0-9_\-]+$',
                'required': True
            },
            'merchant_id': {
                'pattern': r'^[A-Z0-9_\-]+$',
                'required': True
            },
            'transaction_type': {
                'allowed_values': ['online', 'in-store', 'atm', 'mobile', 'recurring'],
                'required': True
            },
            'currency': {
                'allowed_values': ['USD', 'EUR', 'GBP', 'JPY', 'CAD', 'AUD', 'CHF', 'CNY'],
                'required': True
            },
            'location': {
                'pattern': r'^[A-Z]{2}$',
                'required': True
            }
        }
    
    def validate_data(self, df: pd.DataFrame) -> Dict[str, Any]:
        """Validate transaction data against rules."""
        validation_results = {
            'errors': [],
            'warnings': [],
            'valid_rows': len(df),
            'invalid_rows': 0
        }
        
        # Check required columns
        required_columns = [
            col for col, rules in self.validation_rules.items() 
            if rules.get('required', False)
        ]
        
        missing_columns = [col for col in required_columns if col not in df.columns]
        if missing_columns:
            validation_results['errors'].append({
                'type': 'missing_columns',
                'columns': missing_columns
            })
        
        # Validate each column
        for column, rules in self.validation_rules.items():
            if column not in df.columns:
                continue
            
            # Check data type
            if rules.get('format') == 'datetime':
                try:
                    pd.to_datetime(df[column])
                except:
                    validation_results['errors'].append({
                        'type': 'invalid_format',
                        'column': column,
                        'expected': 'datetime'
                    })
            
            # Check allowed values
            if 'allowed_values' in rules:
                invalid_values = df[~df[column].isin(rules['allowed_values'])][column].unique()
                if len(invalid_values) > 0:
                    validation_results['warnings'].append({
                        'type': 'invalid_values',
                        'column': column,
                        'invalid_values': invalid_values.tolist()
                    })
            
            # Check pattern
            if 'pattern' in rules:
                pattern = rules['pattern']
                invalid_mask = ~df[column].astype(str).str.match(pattern)
                invalid_count = invalid_mask.sum()
                if invalid_count > 0:
                    validation_results['warnings'].append({
                        'type': 'pattern_mismatch',
                        'column': column,
                        'invalid_count': int(invalid_count)
                    })
            
            # Check range
            if 'min' in rules and 'max' in rules:
                out_of_range = df[(df[column] < rules['min']) | (df[column] > rules['max'])][column]
                if len(out_of_range) > 0:
                    validation_results['warnings'].append({
                        'type': 'out_of_range',
                        'column': column,
                        'min': rules['min'],
                        'max': rules['max'],
                        'out_of_range_count': len(out_of_range)
                    })
        
        # Check for duplicates
        duplicate_count = df.duplicated(subset=['transaction_id']).sum()
        if duplicate_count > 0:
            validation_results['warnings'].append({
                'type': 'duplicates',
                'column': 'transaction_id',
                'duplicate_count': int(duplicate_count)
            })
        
        # Check for null values in critical columns
        critical_columns = ['transaction_id', 'amount', 'customer_id', 'merchant_id']
        for col in critical_columns:
            if col in df.columns:
                null_count = df[col].isnull().sum()
                if null_count > 0:
                    validation_results['errors'].append({
                        'type': 'null_values',
                        'column': col,
                        'null_count': int(null_count)
                    })
        
        validation_results['invalid_rows'] = len(validation_results['errors'])
        return validation_results
    
    def clean_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """Clean transaction data."""
        logger.info("Cleaning transaction data")
        cleaned_df = df.copy()
        
        # Remove duplicates
        initial_count = len(cleaned_df)
        cleaned_df = cleaned_df.drop_duplicates(subset=['transaction_id'], keep='first')
        duplicate_count = initial_count - len(cleaned_df)
        if duplicate_count > 0:
            logger.info(f"Removed {duplicate_count} duplicate transactions")
        
        # Sort by timestamp
        if 'timestamp' in cleaned_df.columns:
            cleaned_df = cleaned_df.sort_values('timestamp')
            cleaned_df = cleaned_df.reset_index(drop=True)
        
        # Standardize column names
        cleaned_df.columns = [col.lower().replace(' ', '_') for col in cleaned_df.columns]
        
        # Convert timestamp to datetime
        if 'timestamp' in cleaned_df.columns:
            cleaned_df['timestamp'] = pd.to_datetime(cleaned_df['timestamp'], errors='coerce')
        
        # Clean amount column
        if 'amount' in cleaned_df.columns:
            # Convert to numeric, coercing errors
            cleaned_df['amount'] = pd.to_numeric(cleaned_df['amount'], errors='coerce')
            # Remove negative amounts (set to absolute value with warning)
            negative_mask = cleaned_df['amount'] < 0
            negative_count = negative_mask.sum()
            if negative_count > 0:
                logger.warning(f"Found {negative_count} negative amounts, taking absolute values")
                cleaned_df.loc[negative_mask, 'amount'] = cleaned_df.loc[negative_mask, 'amount'].abs()
        
        # Clean categorical columns
        categorical_cols = ['transaction_type', 'currency', 'device_type', 'merchant_category']
        for col in categorical_cols:
            if col in cleaned_df.columns:
                # Convert to string and strip whitespace
                cleaned_df[col] = cleaned_df[col].astype(str).str.strip().str.lower()
                # Replace empty strings with NaN
                cleaned_df[col] = cleaned_df[col].replace({'': np.nan, 'nan': np.nan})
        
        # Clean location codes
        if 'location' in cleaned_df.columns:
            cleaned_df['location'] = cleaned_df['location'].astype(str).str.upper().str.strip()
        
        logger.info(f"Data cleaning completed. Cleaned {len(cleaned_df)} transactions")
        return cleaned_df
    
    def handle_missing_values(self, df: pd.DataFrame, strategy: str = 'impute') -> pd.DataFrame:
        """Handle missing values in the data."""
        logger.info(f"Handling missing values with strategy: {strategy}")
        processed_df = df.copy()
        
        # Identify columns with missing values
        missing_cols = processed_df.columns[processed_df.isnull().any()].tolist()
        
        if not missing_cols:
            logger.info("No missing values found")
            return processed_df
        
        logger.info(f"Columns with missing values: {missing_cols}")
        
        if strategy == 'impute':
            for col in missing_cols:
                if col in self.imputers:
                    # Use fitted imputer
                    processed_df[col] = self.imputers[col].transform(processed_df[[col]])
                else:
                    # Create and fit new imputer
                    if processed_df[col].dtype in ['object', 'category']:
                        # Categorical imputation
                        imputer = SimpleImputer(strategy='most_frequent')
                    else:
                        # Numerical imputation
                        imputer = SimpleImputer(strategy='median')
                    
                    processed_df[col] = imputer.fit_transform(processed_df[[col]]).ravel()
                    self.imputers[col] = imputer
        
        elif strategy == 'drop':
            # Drop rows with missing values in critical columns
            critical_cols = ['amount', 'customer_id', 'merchant_id', 'timestamp']
            rows_before = len(processed_df)
            processed_df = processed_df.dropna(subset=critical_cols)
            rows_dropped = rows_before - len(processed_df)
            logger.info(f"Dropped {rows_dropped} rows with missing critical values")
        
        elif strategy == 'flag':
            # Create missing indicator columns
            for col in missing_cols:
                indicator_name = f"{col}_missing"
                processed_df[indicator_name] = processed_df[col].isnull().astype(int)
                # Fill missing values based on dtype
                if processed_df[col].dtype in ['object', 'category']:
                    processed_df[col] = processed_df[col].fillna('unknown')
                else:
                    processed_df[col] = processed_df[col].fillna(0)
        
        # Log missing value statistics
        missing_after = processed_df.isnull().sum().sum()
        logger.info(f"Missing values after handling: {missing_after}")
        
        return processed_df
    
    def encode_categorical_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Encode categorical features."""
        logger.info("Encoding categorical features")
        encoded_df = df.copy()
        
        # Identify categorical columns
        categorical_cols = encoded_df.select_dtypes(include=['object', 'category']).columns.tolist()
        
        # Remove ID columns from encoding
        id_cols = ['transaction_id', 'customer_id', 'merchant_id']
        categorical_cols = [col for col in categorical_cols if col not in id_cols]
        
        if not categorical_cols:
            logger.info("No categorical columns to encode")
            return encoded_df
        
        logger.info(f"Categorical columns to encode: {categorical_cols}")
        
        for col in categorical_cols:
            if col in self.encoders:
                # Use fitted encoder
                encoded_df[col] = self.encoders[col].transform(encoded_df[col].astype(str))
            else:
                # Create and fit new encoder
                le = LabelEncoder()
                # Handle unseen categories by adding 'unknown' category
                unique_vals = encoded_df[col].unique().tolist()
                if 'unknown' not in unique_vals:
                    unique_vals.append('unknown')
                le.fit(unique_vals)
                
                # Transform with handling of unseen categories
                encoded_df[col] = encoded_df[col].apply(
                    lambda x: le.transform([x])[0] if x in le.classes_ else le.transform(['unknown'])[0]
                )
                self.encoders[col] = le
        
        return encoded_df
    
    def scale_numerical_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Scale numerical features."""
        logger.info("Scaling numerical features")
        scaled_df = df.copy()
        
        # Identify numerical columns
        numerical_cols = scaled_df.select_dtypes(include=[np.number]).columns.tolist()
        
        # Remove ID columns and target from scaling
        exclude_cols = ['transaction_id', 'is_fraud', 'customer_id', 'merchant_id']
        numerical_cols = [col for col in numerical_cols if col not in exclude_cols]
        
        if not numerical_cols:
            logger.info("No numerical columns to scale")
            return scaled_df
        
        logger.info(f"Numerical columns to scale: {numerical_cols}")
        
        for col in numerical_cols:
            if col in self.scalers:
                # Use fitted scaler
                scaled_df[col] = self.scalers[col].transform(scaled_df[[col]])
            else:
                # Create and fit new scaler
                scaler = StandardScaler()
                scaled_df[col] = scaler.fit_transform(scaled_df[[col]]).ravel()
                self.scalers[col] = scaler
        
        return scaled_df
    
    def detect_and_handle_outliers(self, df: pd.DataFrame, method: str = 'clip') -> pd.DataFrame:
        """Detect and handle outliers in numerical features."""
        logger.info(f"Detecting and handling outliers with method: {method}")
        processed_df = df.copy()
        
        # Identify numerical columns
        numerical_cols = processed_df.select_dtypes(include=[np.number]).columns.tolist()
        
        # Remove ID columns and target from outlier handling
        exclude_cols = ['transaction_id', 'is_fraud', 'customer_id', 'merchant_id']
        numerical_cols = [col for col in numerical_cols if col not in exclude_cols]
        
        if not numerical_cols:
            logger.info("No numerical columns for outlier detection")
            return processed_df
        
        outlier_stats = {}
        
        for col in numerical_cols:
            # Calculate IQR
            Q1 = processed_df[col].quantile(0.25)
            Q3 = processed_df[col].quantile(0.75)
            IQR = Q3 - Q1
            
            # Define outlier bounds
            lower_bound = Q1 - 1.5 * IQR
            upper_bound = Q3 + 1.5 * IQR
            
            # Identify outliers
            outliers_mask = (processed_df[col] < lower_bound) | (processed_df[col] > upper_bound)
            outlier_count = outliers_mask.sum()
            
            if outlier_count > 0:
                outlier_stats[col] = {
                    'outlier_count': int(outlier_count),
                    'outlier_percentage': float(outlier_count / len(processed_df) * 100),
                    'lower_bound': float(lower_bound),
                    'upper_bound': float(upper_bound)
                }
                
                # Handle outliers
                if method == 'clip':
                    processed_df.loc[outliers_mask, col] = processed_df.loc[outliers_mask, col].clip(
                        lower_bound, upper_bound
                    )
                elif method == 'remove':
                    processed_df = processed_df[~outliers_mask]
                elif method == 'winsorize':
                    # Cap outliers at specified percentiles
                    lower_percentile = processed_df[col].quantile(0.01)
                    upper_percentile = processed_df[col].quantile(0.99)
                    processed_df.loc[processed_df[col] < lower_percentile, col] = lower_percentile
                    processed_df.loc[processed_df[col] > upper_percentile, col] = upper_percentile
        
        if outlier_stats:
            logger.info(f"Outlier statistics: {outlier_stats}")
        
        return processed_df
    
    def create_temporal_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Create temporal features from timestamp."""
        logger.info("Creating temporal features")
        temporal_df = df.copy()
        
        if 'timestamp' not in temporal_df.columns:
            logger.warning("Timestamp column not found, skipping temporal feature creation")
            return temporal_df
        
        # Extract time components
        temporal_df['transaction_hour'] = temporal_df['timestamp'].dt.hour
        temporal_df['transaction_day'] = temporal_df['timestamp'].dt.day
        temporal_df['transaction_month'] = temporal_df['timestamp'].dt.month
        temporal_df['transaction_year'] = temporal_df['timestamp'].dt.year
        temporal_df['transaction_dayofweek'] = temporal_df['timestamp'].dt.dayofweek
        temporal_df['transaction_weekofyear'] = temporal_df['timestamp'].dt.isocalendar().week
        temporal_df['transaction_quarter'] = temporal_df['timestamp'].dt.quarter
        
        # Cyclical encoding for hour
        temporal_df['hour_sin'] = np.sin(2 * np.pi * temporal_df['transaction_hour'] / 24)
        temporal_df['hour_cos'] = np.cos(2 * np.pi * temporal_df['transaction_hour'] / 24)
        
        # Cyclical encoding for day of week
        temporal_df['dayofweek_sin'] = np.sin(2 * np.pi * temporal_df['transaction_dayofweek'] / 7)
        temporal_df['dayofweek_cos'] = np.cos(2 * np.pi * temporal_df['transaction_dayofweek'] / 7)
        
        # Time-based indicators
        temporal_df['is_weekend'] = temporal_df['transaction_dayofweek'].isin([5, 6]).astype(int)
        temporal_df['is_business_hours'] = (
            (temporal_df['transaction_hour'] >= 9) & 
            (temporal_df['transaction_hour'] <= 17)
        ).astype(int)
        temporal_df['is_night'] = (
            (temporal_df['transaction_hour'] >= 22) | 
            (temporal_df['transaction_hour'] <= 6)
        ).astype(int)
        
        # Time since reference
        if 'timestamp' in temporal_df.columns:
            reference_time = temporal_df['timestamp'].max()
            temporal_df['days_since_reference'] = (
                reference_time - temporal_df['timestamp']
            ).dt.days
        
        logger.info(f"Created {len([c for c in temporal_df.columns if c.startswith('transaction_')])} temporal features")
        return temporal_df
    
    def anonymize_sensitive_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """Anonymize sensitive data for privacy."""
        logger.info("Anonymizing sensitive data")
        anonymized_df = df.copy()
        
        # Columns to anonymize
        sensitive_cols = ['customer_id', 'merchant_id', 'ip_address']
        
        for col in sensitive_cols:
            if col in anonymized_df.columns:
                # Create hash of the values
                anonymized_df[col] = anonymized_df[col].apply(
                    lambda x: hashlib.sha256(str(x).encode()).hexdigest()[:16]
                )
        
        # Mask IP addresses (keep first octet only)
        if 'ip_address' in anonymized_df.columns:
            anonymized_df['ip_address'] = anonymized_df['ip_address'].apply(
                lambda x: '.'.join(x.split('.')[:1]) + '.xxx.xxx.xxx' if isinstance(x, str) else x
            )
        
        return anonymized_df
    
    def calculate_feature_statistics(self, df: pd.DataFrame):
        """Calculate and store feature statistics."""
        logger.info("Calculating feature statistics")
        
        for col in df.columns:
            if df[col].dtype in [np.int64, np.float64]:
                self.feature_stats[col] = {
                    'mean': float(df[col].mean()),
                    'std': float(df[col].std()),
                    'min': float(df[col].min()),
                    'max': float(df[col].max()),
                    'median': float(df[col].median()),
                    'q1': float(df[col].quantile(0.25)),
                    'q3': float(df[col].quantile(0.75)),
                    'null_count': int(df[col].isnull().sum()),
                    'unique_count': int(df[col].nunique())
                }
            else:
                self.feature_stats[col] = {
                    'unique_count': int(df[col].nunique()),
                    'most_common': df[col].mode().iloc[0] if not df[col].mode().empty else None,
                    'null_count': int(df[col].isnull().sum())
                }
    
    def fit_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Fit preprocessing steps and transform the data."""
        logger.info("Starting full preprocessing pipeline")
        
        # Step 1: Validate data
        validation_results = self.validate_data(df)
        if validation_results['errors']:
            logger.warning(f"Validation errors found: {validation_results['errors']}")
        
        # Step 2: Clean data
        processed_df = self.clean_data(df)
        
        # Step 3: Handle missing values
        processed_df = self.handle_missing_values(processed_df, strategy='impute')
        
        # Step 4: Create temporal features
        processed_df = self.create_temporal_features(processed_df)
        
        # Step 5: Handle outliers
        processed_df = self.detect_and_handle_outliers(processed_df, method='clip')
        
        # Step 6: Encode categorical features
        processed_df = self.encode_categorical_features(processed_df)
        
        # Step 7: Scale numerical features
        processed_df = self.scale_numerical_features(processed_df)
        
        # Step 8: Calculate statistics
        self.calculate_feature_statistics(processed_df)
        
        logger.info(f"Preprocessing completed. Final shape: {processed_df.shape}")
        return processed_df
    
    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Transform new data using fitted preprocessing steps."""
        logger.info("Transforming new data with fitted preprocessing")
        
        # Apply all preprocessing steps in the same order
        processed_df = self.clean_data(df)
        processed_df = self.handle_missing_values(processed_df, strategy='impute')
        processed_df = self.create_temporal_features(processed_df)
        processed_df = self.detect_and_handle_outliers(processed_df, method='clip')
        processed_df = self.encode_categorical_features(processed_df)
        processed_df = self.scale_numerical_features(processed_df)
        
        return processed_df
    
    def save_preprocessor(self, filepath: str):
        """Save preprocessor state to file."""
        import pickle
        preprocessor_state = {
            'scalers': self.scalers,
            'encoders': self.encoders,
            'imputers': self.imputers,
            'feature_stats': self.feature_stats,
            'validation_rules': self.validation_rules,
            'config': self.config,
            'saved_at': datetime.now().isoformat()
        }
        
        with open(filepath, 'wb') as f:
            pickle.dump(preprocessor_state, f)
        
        logger.info(f"Preprocessor saved to {filepath}")
    
    def load_preprocessor(self, filepath: str):
        """Load preprocessor state from file."""
        import pickle
        with open(filepath, 'rb') as f:
            preprocessor_state = pickle.load(f)
        
        self.scalers = preprocessor_state['scalers']
        self.encoders = preprocessor_state['encoders']
        self.imputers = preprocessor_state['imputers']
        self.feature_stats = preprocessor_state['feature_stats']
        self.validation_rules = preprocessor_state['validation_rules']
        self.config = preprocessor_state['config']
        
        logger.info(f"Preprocessor loaded from {filepath}")


# Data preprocessing pipeline for streaming data
class StreamingDataPreprocessor:
    """Preprocesses streaming transaction data."""
    
    def __init__(self, config: Dict):
        self.config = config
        self.preprocessor = DataPreprocessor(config)
        self.window_size = config.get('window_size', 1000)
        self.feature_cache = {}
        self.stats_cache = {}
    
    def process_stream(self, data_stream, batch_size: int = 100):
        """Process streaming data in batches."""
        batch = []
        for transaction in data_stream:
            batch.append(transaction)
            
            if len(batch) >= batch_size:
                # Process batch
                processed_batch = self.process_batch(batch)
                yield processed_batch
                batch = []
        
        # Process remaining transactions
        if batch:
            processed_batch = self.process_batch(batch)
            yield processed_batch
    
    def process_batch(self, batch: List[Dict]) -> pd.DataFrame:
        """Process a batch of transactions."""
        logger.info(f"Processing batch of {len(batch)} transactions")
        
        # Convert to DataFrame
        df = pd.DataFrame(batch)
        
        # Apply preprocessing
        processed_df = self.preprocessor.transform(df)
        
        # Update statistics
        self._update_statistics(processed_df)
        
        # Cache features for window-based calculations
        self._update_feature_cache(processed_df)
        
        return processed_df
    
    def _update_statistics(self, df: pd.DataFrame):
        """Update streaming statistics."""
        for col in df.columns:
            if col not in self.stats_cache:
                self.stats_cache[col] = {
                    'count': 0,
                    'sum': 0,
                    'sum_sq': 0,
                    'min': float('inf'),
                    'max': float('-inf'),
                    'values': []
                }
            
            stats = self.stats_cache[col]
            stats['count'] += len(df[col])
            stats['sum'] += df[col].sum()
            stats['sum_sq'] += (df[col] ** 2).sum()
            stats['min'] = min(stats['min'], df[col].min())
            stats['max'] = max(stats['max'], df[col].max())
            
            # Keep only recent values for window statistics
            stats['values'].extend(df[col].tolist())
            if len(stats['values']) > self.window_size:
                stats['values'] = stats['values'][-self.window_size:]
    
    def _update_feature_cache(self, df: pd.DataFrame):
        """Update feature cache for window-based features."""
        # This would maintain a rolling window of features
        # for calculating window-based statistics
        
        # For simplicity, just store the most recent transactions
        for idx, row in df.iterrows():
            transaction_id = row.get('transaction_id', str(idx))
            self.feature_cache[transaction_id] = row.to_dict()
            
            # Limit cache size
            if len(self.feature_cache) > self.window_size:
                # Remove oldest entry
                oldest_key = next(iter(self.feature_cache))
                del self.feature_cache[oldest_key]
    
    def get_streaming_statistics(self) -> Dict:
        """Get current streaming statistics."""
        stats_summary = {}
        for col, stats in self.stats_cache.items():
            if stats['count'] > 0:
                mean = stats['sum'] / stats['count']
                variance = (stats['sum_sq'] / stats['count']) - (mean ** 2)
                std = np.sqrt(variance) if variance > 0 else 0
                
                stats_summary[col] = {
                    'count': stats['count'],
                    'mean': float(mean),
                    'std': float(std),
                    'min': float(stats['min']),
                    'max': float(stats['max']),
                    'window_mean': float(np.mean(stats['values'])) if stats['values'] else 0,
                    'window_std': float(np.std(stats['values'])) if len(stats['values']) > 1 else 0
                }
        
        return stats_summary