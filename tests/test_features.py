"""
Unit tests for feature engineering functionality.
"""

import unittest
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from pathlib import Path

from tests import (
    cleanup_test_files,
    TEST_DATA_DIR,
    SAMPLE_TRANSACTION,
    create_test_transaction,
)
from src.features.feature_builder import FeatureBuilder
from src.features.feature_store import FeatureStore
from src.data.feature_engineering import FeatureEngineer
from src.utils.helpers import (
    calculate_time_features,
    calculate_statistical_features,
    safe_division,
)


class TestFeatureBuilder(unittest.TestCase):
    """Test FeatureBuilder class."""
    
    def setUp(self):
        """Set up test data."""
        cleanup_test_files()
        
        # Create sample transactions
        self.transactions = pd.DataFrame([
            create_test_transaction(
                transaction_id="TX001",
                amount=100.0,
                timestamp="2024-01-15T09:00:00Z",
                user_id="U001",
                merchant_id="M001"
            ),
            create_test_transaction(
                transaction_id="TX002",
                amount=200.0,
                timestamp="2024-01-15T10:00:00Z",
                user_id="U001",
                merchant_id="M002"
            ),
            create_test_transaction(
                transaction_id="TX003",
                amount=50.0,
                timestamp="2024-01-15T11:00:00Z",
                user_id="U002",
                merchant_id="M001"
            ),
            create_test_transaction(
                transaction_id="TX004",
                amount=500.0,  # High amount
                timestamp="2024-01-15T03:00:00Z",  # Night time
                user_id="U003",
                merchant_id="M003"
            ),
        ])
        
        # Convert timestamp to datetime
        self.transactions['timestamp'] = pd.to_datetime(self.transactions['timestamp'])
        
        # Create historical data
        self.historical_data = pd.DataFrame([
            {
                "transaction_id": "HIST001",
                "user_id": "U001",
                "amount": 75.0,
                "timestamp": pd.Timestamp("2024-01-14T15:00:00Z"),
                "merchant_id": "M001",
                "is_fraud": 0
            },
            {
                "transaction_id": "HIST002",
                "user_id": "U001",
                "amount": 25.0,
                "timestamp": pd.Timestamp("2024-01-15T08:00:00Z"),
                "merchant_id": "M003",
                "is_fraud": 0
            },
            {
                "transaction_id": "HIST003",
                "user_id": "U002",
                "amount": 300.0,
                "timestamp": pd.Timestamp("2024-01-14T20:00:00Z"),
                "merchant_id": "M002",
                "is_fraud": 1  # Fraudulent
            },
        ])
    
    def test_build_basic_features(self):
        """Test building basic transaction features."""
        builder = FeatureBuilder()
        
        # Test single transaction
        transaction = self.transactions.iloc[0].to_dict()
        features = builder.build_basic_features(transaction)
        
        # Check basic features exist
        self.assertIn("amount", features)
        self.assertIn("hour_of_day", features)
        self.assertIn("day_of_week", features)
        self.assertIn("is_weekend", features)
        self.assertIn("is_night", features)
        
        # Check values
        self.assertEqual(features["amount"], 100.0)
        self.assertEqual(features["hour_of_day"], 9)
        self.assertEqual(features["day_of_week"], 0)  # Monday
        self.assertEqual(features["is_weekend"], 0)
        self.assertEqual(features["is_night"], 0)
    
    def test_build_aggregate_features(self):
        """Test building aggregate features."""
        builder = FeatureBuilder()
        
        # Set historical data
        builder.set_historical_data(self.historical_data)
        
        # Test for user U001
        transaction = self.transactions.iloc[0].to_dict()
        features = builder.build_aggregate_features(transaction)
        
        # Check user aggregate features
        self.assertIn("user_transaction_count_24h", features)
        self.assertIn("user_avg_amount_24h", features)
        self.assertIn("user_total_amount_24h", features)
        self.assertIn("user_fraud_rate", features)
        
        # User U001 should have 2 historical transactions in last 24h
        # (HIST002 at 08:00 and current at 09:00)
        self.assertEqual(features["user_transaction_count_24h"], 2)
        self.assertAlmostEqual(features["user_avg_amount_24h"], (25.0 + 100.0) / 2)
        self.assertAlmostEqual(features["user_total_amount_24h"], 125.0)
        self.assertEqual(features["user_fraud_rate"], 0.0)  # No fraud for U001
        
        # Test for user U002 (has fraud history)
        transaction_u2 = self.transactions.iloc[2].to_dict()
        features_u2 = builder.build_aggregate_features(transaction_u2)
        self.assertEqual(features_u2["user_fraud_rate"], 1.0)  # 1 fraud out of 1 transaction
    
    def test_build_velocity_features(self):
        """Test building velocity features."""
        builder = FeatureBuilder()
        
        # Create velocity data
        velocity_data = pd.DataFrame([
            {
                "user_id": "U001",
                "timestamp": pd.Timestamp("2024-01-15T08:30:00Z"),
                "amount": 50.0
            },
            {
                "user_id": "U001",
                "timestamp": pd.Timestamp("2024-01-15T08:45:00Z"),
                "amount": 75.0
            },
            {
                "user_id": "U001",
                "timestamp": pd.Timestamp("2024-01-15T09:15:00Z"),
                "amount": 100.0
            },
        ])
        
        builder.set_historical_data(velocity_data)
        
        transaction = create_test_transaction(
            transaction_id="TX_VEL",
            amount=200.0,
            timestamp="2024-01-15T09:30:00Z",
            user_id="U001"
        )
        
        features = builder.build_velocity_features(transaction)
        
        # Check velocity features
        self.assertIn("transactions_last_hour", features)
        self.assertIn("amount_last_hour", features)
        self.assertIn("time_since_last_tx", features)
        self.assertIn("avg_time_between_tx", features)
        
        # Should have 3 transactions in last hour (08:30, 08:45, 09:15)
        self.assertEqual(features["transactions_last_hour"], 3)
        self.assertAlmostEqual(features["amount_last_hour"], 225.0)
    
    def test_build_merchant_features(self):
        """Test building merchant-based features."""
        builder = FeatureBuilder()
        
        # Create merchant data
        merchant_data = pd.DataFrame([
            {
                "merchant_id": "M001",
                "timestamp": pd.Timestamp("2024-01-15T08:00:00Z"),
                "amount": 100.0,
                "is_fraud": 0
            },
            {
                "merchant_id": "M001",
                "timestamp": pd.Timestamp("2024-01-15T09:00:00Z"),
                "amount": 200.0,
                "is_fraud": 1
            },
            {
                "merchant_id": "M002",
                "timestamp": pd.Timestamp("2024-01-15T10:00:00Z"),
                "amount": 50.0,
                "is_fraud": 0
            },
        ])
        
        builder.set_historical_data(merchant_data)
        
        # Test for merchant M001
        transaction = create_test_transaction(
            merchant_id="M001",
            amount=150.0,
            timestamp="2024-01-15T10:00:00Z"
        )
        
        features = builder.build_merchant_features(transaction)
        
        # Check merchant features
        self.assertIn("merchant_transaction_count", features)
        self.assertIn("merchant_avg_amount", features)
        self.assertIn("merchant_fraud_rate", features)
        self.assertIn("merchant_amount_std", features)
        
        # Merchant M001 has 2 historical transactions
        self.assertEqual(features["merchant_transaction_count"], 2)
        self.assertAlmostEqual(features["merchant_avg_amount"], 150.0)  # (100 + 200) / 2
        self.assertAlmostEqual(features["merchant_fraud_rate"], 0.5)  # 1 out of 2
    
    def test_build_behavioral_features(self):
        """Test building behavioral features."""
        builder = FeatureBuilder()
        
        # Create user behavior data
        behavior_data = pd.DataFrame([
            {
                "user_id": "U001",
                "timestamp": pd.Timestamp("2024-01-14T09:00:00Z"),
                "amount": 50.0,
                "merchant_category": "electronics"
            },
            {
                "user_id": "U001",
                "timestamp": pd.Timestamp("2024-01-14T14:00:00Z"),
                "amount": 30.0,
                "merchant_category": "groceries"
            },
            {
                "user_id": "U001",
                "timestamp": pd.Timestamp("2024-01-15T09:00:00Z"),
                "amount": 100.0,
                "merchant_category": "electronics"
            },
        ])
        
        builder.set_historical_data(behavior_data)
        
        transaction = create_test_transaction(
            user_id="U001",
            amount=80.0,
            timestamp="2024-01-15T14:00:00Z",
            merchant_category="electronics"
        )
        
        features = builder.build_behavioral_features(transaction)
        
        # Check behavioral features
        self.assertIn("usual_transaction_time", features)
        self.assertIn("time_deviation", features)
        self.assertIn("amount_deviation", features)
        self.assertIn("category_frequency", features)
        
        # User usually transacts at 09:00 and 14:00
        # Current transaction is at 14:00, so deviation should be low
        self.assertLess(features["time_deviation"], 2.0)  # Within 2 hours
    
    def test_build_all_features(self):
        """Test building all features together."""
        builder = FeatureBuilder()
        builder.set_historical_data(self.historical_data)
        
        transaction = self.transactions.iloc[0].to_dict()
        all_features = builder.build_all_features(transaction)
        
        # Should have features from all categories
        expected_feature_groups = [
            "amount",  # Basic
            "hour_of_day",  # Basic
            "user_transaction_count_24h",  # Aggregate
            "user_fraud_rate",  # Aggregate
            "time_since_last_tx",  # Velocity
            "merchant_fraud_rate",  # Merchant
            "amount_deviation",  # Behavioral
        ]
        
        for feature in expected_feature_groups:
            self.assertIn(feature, all_features)
        
        # Should have reasonable number of features
        self.assertGreater(len(all_features), 20)


class TestFeatureStore(unittest.TestCase):
    """Test FeatureStore class."""
    
    def setUp(self):
        """Set up test fixtures."""
        cleanup_test_files()
        
        # Create test feature store
        self.store_path = TEST_DATA_DIR / "feature_store"
        self.feature_store = FeatureStore(store_path=self.store_path)
        
        # Create test features
        self.test_features = {
            "user_001": {
                "transaction_count_24h": 5,
                "avg_amount_24h": 150.0,
                "fraud_rate": 0.1,
                "last_updated": datetime.utcnow() - timedelta(minutes=30)
            },
            "user_002": {
                "transaction_count_24h": 2,
                "avg_amount_24h": 75.0,
                "fraud_rate": 0.0,
                "last_updated": datetime.utcnow() - timedelta(hours=2)
            }
        }
        
        self.test_merchant_features = {
            "merchant_001": {
                "transaction_count": 100,
                "avg_amount": 89.5,
                "fraud_rate": 0.05,
                "last_updated": datetime.utcnow()
            }
        }
    
    def test_store_and_retrieve_user_features(self):
        """Test storing and retrieving user features."""
        user_id = "test_user_123"
        features = {
            "transaction_count_24h": 10,
            "avg_amount_24h": 200.0,
            "fraud_rate": 0.2,
            "last_updated": datetime.utcnow()
        }
        
        # Store features
        self.feature_store.store_user_features(user_id, features)
        
        # Retrieve features
        retrieved = self.feature_store.get_user_features(user_id)
        
        # Check retrieval
        self.assertEqual(retrieved["transaction_count_24h"], 10)
        self.assertEqual(retrieved["avg_amount_24h"], 200.0)
        self.assertEqual(retrieved["fraud_rate"], 0.2)
        
        # Test non-existent user
        non_existent = self.feature_store.get_user_features("non_existent_user")
        self.assertIsNone(non_existent)
    
    def test_store_and_retrieve_merchant_features(self):
        """Test storing and retrieving merchant features."""
        merchant_id = "test_merchant_456"
        features = {
            "transaction_count": 500,
            "avg_amount": 150.0,
            "fraud_rate": 0.03,
            "last_updated": datetime.utcnow()
        }
        
        # Store features
        self.feature_store.store_merchant_features(merchant_id, features)
        
        # Retrieve features
        retrieved = self.feature_store.get_merchant_features(merchant_id)
        
        # Check retrieval
        self.assertEqual(retrieved["transaction_count"], 500)
        self.assertEqual(retrieved["avg_amount"], 150.0)
        self.assertEqual(retrieved["fraud_rate"], 0.03)
    
    def test_update_user_features(self):
        """Test updating existing user features."""
        user_id = "update_test_user"
        
        # Initial features
        initial_features = {
            "transaction_count_24h": 5,
            "avg_amount_24h": 100.0,
            "fraud_rate": 0.1,
            "last_updated": datetime.utcnow() - timedelta(hours=1)
        }
        
        self.feature_store.store_user_features(user_id, initial_features)
        
        # Update features
        update_features = {
            "transaction_count_24h": 8,
            "avg_amount_24h": 120.0,
            "last_updated": datetime.utcnow()
        }
        
        self.feature_store.update_user_features(user_id, update_features)
        
        # Retrieve and check
        retrieved = self.feature_store.get_user_features(user_id)
        
        self.assertEqual(retrieved["transaction_count_24h"], 8)  # Updated
        self.assertEqual(retrieved["avg_amount_24h"], 120.0)  # Updated
        self.assertEqual(retrieved["fraud_rate"], 0.1)  # Should remain
        self.assertGreater(retrieved["last_updated"], initial_features["last_updated"])
    
    def test_batch_operations(self):
        """Test batch storage and retrieval."""
        # Batch store
        batch_features = {}
        for i in range(10):
            user_id = f"batch_user_{i}"
            batch_features[user_id] = {
                "transaction_count_24h": i * 2,
                "avg_amount_24h": i * 50.0,
                "fraud_rate": i * 0.01,
                "last_updated": datetime.utcnow()
            }
        
        self.feature_store.batch_store_user_features(batch_features)
        
        # Batch retrieve
        user_ids = [f"batch_user_{i}" for i in range(10)]
        batch_retrieved = self.feature_store.batch_get_user_features(user_ids)
        
        # Check batch retrieval
        self.assertEqual(len(batch_retrieved), 10)
        
        for i in range(10):
            user_id = f"batch_user_{i}"
            features = batch_retrieved[user_id]
            self.assertEqual(features["transaction_count_24h"], i * 2)
            self.assertEqual(features["avg_amount_24h"], i * 50.0)
    
    def test_feature_expiry(self):
        """Test feature expiry and cleanup."""
        user_id = "expiry_test_user"
        
        # Store features with old timestamp
        old_features = {
            "transaction_count_24h": 5,
            "avg_amount_24h": 100.0,
            "fraud_rate": 0.1,
            "last_updated": datetime.utcnow() - timedelta(days=2)  # 2 days old
        }
        
        self.feature_store.store_user_features(user_id, old_features)
        
        # Try to retrieve with 1-day expiry
        retrieved = self.feature_store.get_user_features(
            user_id, 
            max_age_hours=24  # 1 day
        )
        
        # Should return None because features are expired
        self.assertIsNone(retrieved)
        
        # Without expiry should still work
        retrieved_no_expiry = self.feature_store.get_user_features(user_id)
        self.assertIsNotNone(retrieved_no_expiry)
    
    def test_delete_features(self):
        """Test deleting features."""
        user_id = "delete_test_user"
        
        # Store features
        features = {
            "transaction_count_24h": 5,
            "avg_amount_24h": 100.0,
            "fraud_rate": 0.1,
            "last_updated": datetime.utcnow()
        }
        
        self.feature_store.store_user_features(user_id, features)
        
        # Verify stored
        retrieved = self.feature_store.get_user_features(user_id)
        self.assertIsNotNone(retrieved)
        
        # Delete
        self.feature_store.delete_user_features(user_id)
        
        # Verify deleted
        deleted_retrieved = self.feature_store.get_user_features(user_id)
        self.assertIsNone(deleted_retrieved)
    
    def test_feature_statistics(self):
        """Test feature store statistics."""
        # Store multiple features
        for i in range(5):
            user_id = f"stats_user_{i}"
            features = {
                "transaction_count_24h": i + 1,
                "avg_amount_24h": (i + 1) * 100.0,
                "fraud_rate": i * 0.05,
                "last_updated": datetime.utcnow()
            }
            self.feature_store.store_user_features(user_id, features)
        
        # Get statistics
        stats = self.feature_store.get_statistics()
        
        # Check statistics
        self.assertEqual(stats["total_users"], 5)
        self.assertIn("storage_size_mb", stats)
        self.assertIn("oldest_feature_age_hours", stats)
        self.assertIn("newest_feature_age_hours", stats)


class TestFeatureEngineeringIntegration(unittest.TestCase):
    """Integration tests for feature engineering pipeline."""
    
    def setUp(self):
        """Set up integration test data."""
        cleanup_test_files()
        
        # Create a realistic transaction dataset
        self.transactions = []
        base_time = datetime(2024, 1, 15, 10, 0, 0)
        
        for i in range(100):
            user_id = f"U{(i % 20) + 1:03d}"  # 20 unique users
            transaction_time = base_time + timedelta(minutes=i * 15)
            
            transaction = create_test_transaction(
                counter=i,
                transaction_id=f"INT_TX_{i:03d}",
                amount=np.random.uniform(10, 500),
                timestamp=transaction_time.isoformat(),
                user_id=user_id,
                merchant_id=f"M{(i % 10) + 1:03d}",  # 10 unique merchants
                merchant_category=np.random.choice(["electronics", "groceries", "clothing", "travel"]),
                user_age=np.random.randint(18, 70),
                user_income=np.random.randint(30000, 150000),
                device_type=np.random.choice(["mobile", "desktop", "tablet"]),
                is_fraud=1 if np.random.random() < 0.1 else 0  # 10% fraud rate
            )
            self.transactions.append(transaction)
        
        self.df = pd.DataFrame(self.transactions)
        self.df['timestamp'] = pd.to_datetime(self.df['timestamp'])
    
    def test_end_to_end_feature_pipeline(self):
        """Test complete feature engineering pipeline."""
        # Initialize components
        feature_engineer = FeatureEngineer()
        feature_builder = FeatureBuilder()
        feature_store = FeatureStore(store_path=TEST_DATA_DIR / "integration_store")
        
        # Split into historical and current data
        split_time = self.df['timestamp'].quantile(0.7)  # 70% historical, 30% current
        historical_data = self.df[self.df['timestamp'] < split_time]
        current_data = self.df[self.df['timestamp'] >= split_time].copy()
        
        # Build feature store from historical data
        print(f"Building feature store from {len(historical_data)} historical transactions...")
        
        for _, transaction in historical_data.iterrows():
            # Build features for this transaction
            features = feature_builder.build_all_features(transaction.to_dict())
            
            # Update feature store
            user_features = {
                "transaction_count_24h": features.get("user_transaction_count_24h", 0),
                "avg_amount_24h": features.get("user_avg_amount_24h", 0.0),
                "fraud_rate": features.get("user_fraud_rate", 0.0),
                "last_updated": transaction['timestamp']
            }
            feature_store.store_user_features(transaction['user_id'], user_features)
        
        print(f"Feature store built with {feature_store.get_statistics()['total_users']} users")
        
        # Process current transactions using feature store
        print(f"Processing {len(current_data)} current transactions...")
        
        engineered_features = []
        for _, transaction in current_data.iterrows():
            # Get features from store
            user_features = feature_store.get_user_features(
                transaction['user_id'],
                max_age_hours=24
            )
            
            # Build new features
            if user_features:
                # Combine with transaction features
                all_features = {
                    **transaction.to_dict(),
                    **user_features,
                    "hour_of_day": transaction['timestamp'].hour,
                    "day_of_week": transaction['timestamp'].weekday(),
                    "is_night": 1 if 0 <= transaction['timestamp'].hour < 6 else 0,
                }
                engineered_features.append(all_features)
            
            # Update feature store with this transaction
            if user_features:
                updated_features = user_features.copy()
                updated_features["transaction_count_24h"] += 1
                updated_features["avg_amount_24h"] = (
                    (updated_features["avg_amount_24h"] * 
                     (updated_features["transaction_count_24h"] - 1) +
                     transaction['amount']) / 
                    updated_features["transaction_count_24h"]
                )
                if transaction['is_fraud'] == 1:
                    # Update fraud rate
                    total_tx = updated_features["transaction_count_24h"]
                    fraud_count = updated_features.get("fraud_count", 0) + 1
                    updated_features["fraud_count"] = fraud_count
                    updated_features["fraud_rate"] = fraud_count / total_tx
                updated_features["last_updated"] = transaction['timestamp']
                
                feature_store.update_user_features(
                    transaction['user_id'], 
                    updated_features
                )
        
        # Verify results
        self.assertGreater(len(engineered_features), 0)
        
        # Check feature quality
        engineered_df = pd.DataFrame(engineered_features)
        
        # Should have expected columns
        expected_columns = [
            'transaction_id', 'amount', 'user_id',
            'transaction_count_24h', 'avg_amount_24h', 'fraud_rate',
            'hour_of_day', 'day_of_week', 'is_night'
        ]
        
        for col in expected_columns:
            self.assertIn(col, engineered_df.columns)
        
        # Feature distributions should be reasonable
        self.assertTrue((engineered_df['amount'] > 0).all())
        self.assertTrue((engineered_df['fraud_rate'] >= 0).all())
        self.assertTrue((engineered_df['fraud_rate'] <= 1).all())
        
        print(f"✅ Engineered {len(engineered_df)} transactions with {len(engineered_df.columns)} features")
        print(f"   Feature store now has {feature_store.get_statistics()['total_users']} users")


def run_feature_tests():
    """Run all feature tests."""
    suite = unittest.TestLoader().loadTestsFromTestCase(TestFeatureBuilder)
    suite.addTests(unittest.TestLoader().loadTestsFromTestCase(TestFeatureStore))
    suite.addTests(unittest.TestLoader().loadTestsFromTestCase(TestFeatureEngineeringIntegration))
    
    runner = unittest.TextTestRunner(verbosity=2)
    return runner.run(suite)


if __name__ == "__main__":
    # Run tests
    test_result = run_feature_tests()
    
    # Exit with appropriate code
    if test_result.wasSuccessful():
        print("\n✅ All feature tests passed!")
        exit(0)
    else:
        print("\n❌ Some feature tests failed!")
        exit(1)