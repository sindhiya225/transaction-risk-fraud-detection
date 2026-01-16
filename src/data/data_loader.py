"""
Data loading and validation module for transaction data.
"""
import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple
from datetime import datetime
import logging
from pathlib import Path

logger = logging.getLogger(__name__)


class TransactionDataLoader:
    """Loads and validates transaction data from various sources."""
    
    def __init__(self, config: Dict):
        self.config = config
        self.required_columns = [
            'transaction_id',
            'timestamp',
            'amount',
            'merchant_id',
            'customer_id',
            'transaction_type',
            'currency',
            'device_type',
            'ip_address',
            'location',
            'is_fraud'
        ]
        
    def load_from_csv(self, filepath: str) -> pd.DataFrame:
        """Load transaction data from CSV file."""
        logger.info(f"Loading data from {filepath}")
        df = pd.read_csv(filepath, parse_dates=['timestamp'])
        
        # Validate data
        self._validate_data(df)
        
        # Basic preprocessing
        df = self._preprocess_data(df)
        
        logger.info(f"Loaded {len(df)} transactions")
        return df
    
    def load_from_database(self, query: str, connection) -> pd.DataFrame:
        """Load transaction data from database."""
        logger.info("Loading data from database")
        df = pd.read_sql(query, connection)
        self._validate_data(df)
        df = self._preprocess_data(df)
        return df
    
    def _validate_data(self, df: pd.DataFrame) -> None:
        """Validate data schema and quality."""
        missing_columns = set(self.required_columns) - set(df.columns)
        if missing_columns:
            raise ValueError(f"Missing required columns: {missing_columns}")
        
        # Check for null values in critical columns
        critical_columns = ['transaction_id', 'timestamp', 'amount', 'customer_id']
        null_counts = df[critical_columns].isnull().sum()
        if null_counts.any():
            logger.warning(f"Null values found: {null_counts[null_counts > 0]}")
        
        # Validate transaction amounts
        if (df['amount'] < 0).any():
            logger.warning("Negative transaction amounts found")
        
        logger.info("Data validation completed successfully")
    
    def _preprocess_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """Perform basic data preprocessing."""
        # Remove duplicates
        df = df.drop_duplicates(subset=['transaction_id'])
        
        # Sort by timestamp
        df = df.sort_values('timestamp')
        
        # Convert amount to float
        df['amount'] = pd.to_numeric(df['amount'], errors='coerce')
        
        # Extract time-based features
        df['hour'] = df['timestamp'].dt.hour
        df['day_of_week'] = df['timestamp'].dt.dayofweek
        df['is_weekend'] = df['day_of_week'].isin([5, 6]).astype(int)
        
        return df
    
    def create_train_test_split(
        self, 
        df: pd.DataFrame, 
        test_size: float = 0.2,
        time_based: bool = True
    ) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """Create train-test split, optionally time-based."""
        if time_based:
            # Time-based split for time-series data
            split_idx = int(len(df) * (1 - test_size))
            train_df = df.iloc[:split_idx].copy()
            test_df = df.iloc[split_idx:].copy()
        else:
            # Random split
            from sklearn.model_selection import train_test_split
            train_df, test_df = train_test_split(
                df, test_size=test_size, random_state=42, stratify=df['is_fraud']
            )
        
        logger.info(f"Train size: {len(train_df)}, Test size: {len(test_df)}")
        logger.info(f"Fraud rate - Train: {train_df['is_fraud'].mean():.4f}, "
                   f"Test: {test_df['is_fraud'].mean():.4f}")
        
        return train_df, test_df