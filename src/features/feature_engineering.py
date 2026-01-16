"""
Advanced feature engineering for transaction risk detection.
"""
import pandas as pd
import numpy as np
from typing import List, Dict, Optional
from datetime import datetime, timedelta
import logging
from scipy import stats

logger = logging.getLogger(__name__)


class TransactionFeatureEngineer:
    """Engineers features for transaction risk detection."""
    
    def __init__(self, config: Dict):
        self.config = config
        self.customer_features = {}
        self.merchant_features = {}
        
    def create_all_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Create all engineered features."""
        logger.info("Starting feature engineering")
        
        # Make a copy to avoid modifying original
        features_df = df.copy()
        
        # 1. Basic transaction features
        features_df = self._create_basic_features(features_df)
        
        # 2. Time-based features
        features_df = self._create_time_features(features_df)
        
        # 3. Customer behavior features
        features_df = self._create_customer_features(features_df)
        
        # 4. Merchant features
        features_df = self._create_merchant_features(features_df)
        
        # 5. Transaction pattern features
        features_df = self._create_pattern_features(features_df)
        
        # 6. Risk indicators
        features_df = self._create_risk_indicator_features(features_df)
        
        # 7. Aggregation features
        features_df = self._create_aggregation_features(features_df)
        
        logger.info(f"Created {len(features_df.columns)} features total")
        return features_df
    
    def _create_basic_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Create basic transaction features."""
        # Amount-based features
        df['amount_log'] = np.log1p(df['amount'])
        df['amount_squared'] = df['amount'] ** 2
        df['amount_category'] = pd.cut(
            df['amount'], 
            bins=[0, 10, 50, 100, 500, 1000, np.inf],
            labels=['micro', 'small', 'medium', 'large', 'xlarge', 'xxlarge']
        )
        
        # Transaction type encoding
        df = pd.get_dummies(df, columns=['transaction_type'], prefix='tx_type')
        
        # Device type encoding
        df['is_mobile'] = df['device_type'].str.contains('mobile', case=False).astype(int)
        df['is_desktop'] = df['device_type'].str.contains('desktop', case=False).astype(int)
        
        return df
    
    def _create_time_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Create time-based features."""
        df['transaction_hour'] = df['timestamp'].dt.hour
        df['transaction_day'] = df['timestamp'].dt.day
        df['transaction_month'] = df['timestamp'].dt.month
        df['transaction_dayofweek'] = df['timestamp'].dt.dayofweek
        df['transaction_weekofyear'] = df['timestamp'].dt.isocalendar().week
        
        # Cyclical encoding for hour
        df['hour_sin'] = np.sin(2 * np.pi * df['transaction_hour']/24)
        df['hour_cos'] = np.cos(2 * np.pi * df['transaction_hour']/24)
        
        # Business hours
        df['is_business_hours'] = ((df['transaction_hour'] >= 9) & 
                                   (df['transaction_hour'] <= 17)).astype(int)
        
        # Time since last transaction
        df = df.sort_values(['customer_id', 'timestamp'])
        df['time_since_last_tx'] = df.groupby('customer_id')['timestamp'].diff().dt.total_seconds()
        
        return df
    
    def _create_customer_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Create customer behavior features."""
        # Customer transaction history
        customer_stats = df.groupby('customer_id').agg({
            'amount': ['mean', 'std', 'min', 'max', 'count'],
            'timestamp': ['min', 'max']
        }).round(2)
        
        customer_stats.columns = ['_'.join(col).strip() for col in customer_stats.columns.values]
        customer_stats = customer_stats.rename(columns={
            'amount_mean': 'customer_avg_amount',
            'amount_std': 'customer_std_amount',
            'amount_min': 'customer_min_amount',
            'amount_max': 'customer_max_amount',
            'amount_count': 'customer_total_transactions',
            'timestamp_min': 'customer_first_transaction',
            'timestamp_max': 'customer_last_transaction'
        })
        
        # Merge with main dataframe
        df = df.merge(customer_stats, on='customer_id', how='left')
        
        # Customer activity level
        df['customer_days_since_first_tx'] = (
            df['timestamp'] - df['customer_first_transaction']
        ).dt.days
        df['customer_tx_per_day'] = df['customer_total_transactions'] / np.maximum(
            df['customer_days_since_first_tx'], 1
        )
        
        # Amount deviation from customer average
        df['amount_deviation_from_avg'] = (
            df['amount'] - df['customer_avg_amount']
        ) / np.maximum(df['customer_std_amount'], 1)
        
        return df
    
    def _create_merchant_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Create merchant-related features."""
        # Merchant risk profile
        merchant_fraud_rate = df.groupby('merchant_id')['is_fraud'].agg(
            ['mean', 'count']
        ).round(4)
        merchant_fraud_rate = merchant_fraud_rate.rename(columns={
            'mean': 'merchant_historical_fraud_rate',
            'count': 'merchant_total_transactions'
        })
        
        # Merge with main dataframe
        df = df.merge(merchant_fraud_rate, on='merchant_id', how='left')
        
        # New merchant indicator
        df['is_new_merchant'] = (
            df['merchant_total_transactions'] < 10
        ).astype(int)
        
        return df
    
    def _create_pattern_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Create transaction pattern features."""
        # Transaction velocity (transactions per hour)
        df['hour_window'] = df['timestamp'].dt.floor('H')
        customer_hourly_count = df.groupby(
            ['customer_id', 'hour_window']
        )['transaction_id'].count().reset_index(name='hourly_tx_count')
        
        df = df.merge(customer_hourly_count, 
                      on=['customer_id', 'hour_window'], 
                      how='left')
        
        # Amount velocity (total amount per hour)
        customer_hourly_amount = df.groupby(
            ['customer_id', 'hour_window']
        )['amount'].sum().reset_index(name='hourly_amount_sum')
        
        df = df.merge(customer_hourly_amount,
                      on=['customer_id', 'hour_window'],
                      how='left')
        
        # Unusual time transaction
        df['is_unusual_hour'] = (
            (df['transaction_hour'] < 6) | (df['transaction_hour'] > 22)
        ).astype(int)
        
        return df
    
    def _create_risk_indicator_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Create risk indicator features."""
        # High amount flag
        df['is_high_amount'] = (df['amount'] > df['amount'].quantile(0.95)).astype(int)
        
        # Unusual location
        customer_locations = df.groupby('customer_id')['location'].agg(
            lambda x: x.mode()[0] if len(x.mode()) > 0 else None
        ).reset_index(name='customer_common_location')
        
        df = df.merge(customer_locations, on='customer_id', how='left')
        df['is_unusual_location'] = (df['location'] != df['customer_common_location']).astype(int)
        
        # Rapid succession transactions
        df['is_rapid_succession'] = (df['time_since_last_tx'] < 60).astype(int)  # Less than 1 minute
        
        return df
    
    def _create_aggregation_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Create aggregation-based features."""
        # Rolling window statistics
        df = df.sort_values(['customer_id', 'timestamp'])
        
        # 24-hour rolling statistics
        window_size = '24H'
        
        df['rolling_24h_count'] = df.groupby('customer_id')['transaction_id'].transform(
            lambda x: x.rolling(window_size, min_periods=1).count()
        )
        
        df['rolling_24h_amount_sum'] = df.groupby('customer_id')['amount'].transform(
            lambda x: x.rolling(window_size, min_periods=1).sum()
        )
        
        df['rolling_24h_amount_avg'] = df.groupby('customer_id')['amount'].transform(
            lambda x: x.rolling(window_size, min_periods=1).mean()
        )
        
        # Percentile-based features
        df['amount_percentile_global'] = df['amount'].rank(pct=True)
        
        # Z-score for amount
        df['amount_z_score'] = np.abs(stats.zscore(df['amount'].fillna(0)))
        
        return df
    
    def save_feature_metadata(self, filepath: str):
        """Save feature metadata for reproducibility."""
        metadata = {
            'customer_features': self.customer_features,
            'merchant_features': self.merchant_features,
            'created_at': datetime.now().isoformat()
        }
        
        import json
        with open(filepath, 'w') as f:
            json.dump(metadata, f, indent=2)
        
        logger.info(f"Feature metadata saved to {filepath}")