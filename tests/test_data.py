"""
Unit tests for data loading and preprocessing functionality.
"""

import unittest
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from pathlib import Path
import tempfile
import json
import gzip

from tests import (
    cleanup_test_files,
    TEST_DATA_DIR,
    SAMPLE_TRANSACTION,
    VALIDATION_TEST_CASES,
)
from src.data.data_loader import DataLoader
from src.data.preprocessing import DataPreprocessor
from src.data.feature_engineering import FeatureEngineer
from src.utils.helpers import (
    validate_transaction_data,
    calculate_time_features,
    generate_transaction_id,
    safe_division,
    calculate_statistical_features,
    load_pickle,
    save_pickle,
    DataValidationError,
)


class TestDataHelpers(unittest.TestCase):
    """Test data utility functions."""
    
    def setUp(self):
        """Set up test fixtures."""
        cleanup_test_files()
    
    def tearDown(self):
        """Clean up after tests."""
        cleanup_test_files()
    
    def test_generate_transaction_id(self):
        """Test transaction ID generation."""
        tx_id = generate_transaction_id()
        
        self.assertIsInstance(tx_id, str)
        self.assertTrue(tx_id.startswith("TX"))
        self.assertEqual(len(tx_id), 27)  # TX + 14 timestamp + 6 random
    
    def test_validate_transaction_data(self):
        """Test transaction data validation."""
        for test_case in VALIDATION_TEST_CASES:
            with self.subTest(test_case["name"]):
                is_valid, errors = validate_transaction_data(test_case["data"])
                
                self.assertEqual(is_valid, test_case["expected_valid"])
                
                if test_case["expected_errors"]:
                    self.assertTrue(len(errors) > 0)
                    for expected_error in test_case["expected_errors"]:
                        self.assertIn(expected_error, errors)
                else:
                    self.assertEqual(len(errors), 0)
    
    def test_calculate_time_features(self):
        """Test time feature calculation."""
        # Test with explicit timestamp
        test_time = datetime(2024, 1, 15, 14, 30, 0)
        features = calculate_time_features(test_time)
        
        expected_features = {
            "hour_of_day": 14,
            "day_of_week": 0,  # Monday
            "day_of_month": 15,
            "month": 1,
            "is_weekend": 0,
            "is_night": 0,
            "hours_since_reference": 0.0,
            "days_since_reference": 0,
        }
        
        self.assertEqual(features["hour_of_day"], expected_features["hour_of_day"])
        self.assertEqual(features["day_of_week"], expected_features["day_of_week"])
        self.assertEqual(features["is_weekend"], expected_features["is_weekend"])
        self.assertEqual(features["is_night"], expected_features["is_night"])
        
        # Test with reference time
        reference_time = test_time + timedelta(hours=2)
        features_with_ref = calculate_time_features(test_time, reference_time)
        self.assertEqual(features_with_ref["hours_since_reference"], 2.0)
    
    def test_safe_division(self):
        """Test safe division function."""
        # Normal division
        result = safe_division(10, 2)
        self.assertEqual(result, 5.0)
        
        # Division by zero
        result = safe_division(10, 0)
        self.assertEqual(result, 0.0)
        
        # Division by zero with custom default
        result = safe_division(10, 0, default=100.0)
        self.assertEqual(result, 100.0)
        
        # Negative numbers
        result = safe_division(-10, 2)
        self.assertEqual(result, -5.0)
    
    def test_calculate_statistical_features(self):
        """Test statistical feature calculation."""
        # Test with normal data
        data = [1.0, 2.0, 3.0, 4.0, 5.0]
        stats = calculate_statistical_features(data)
        
        self.assertAlmostEqual(stats["mean"], 3.0)
        self.assertAlmostEqual(stats["std"], np.std(data))
        self.assertAlmostEqual(stats["min"], 1.0)
        self.assertAlmostEqual(stats["max"], 5.0)
        self.assertAlmostEqual(stats["median"], 3.0)
        
        # Test with empty data
        empty_stats = calculate_statistical_features([])
        self.assertEqual(empty_stats["mean"], 0.0)
        self.assertEqual(empty_stats["std"], 0.0)
        
        # Test with single value
        single_stats = calculate_statistical_features([42.0])
        self.assertEqual(single_stats["mean"], 42.0)
        self.assertEqual(single_stats["std"], 0.0)
        self.assertEqual(single_stats["min"], 42.0)
        self.assertEqual(single_stats["max"], 42.0)
    
    def test_pickle_operations(self):
        """Test pickle save/load operations."""
        test_data = {
            "numbers": [1, 2, 3, 4, 5],
            "text": "test string",
            "nested": {"key": "value"}
        }
        
        # Test regular pickle
        test_file = TEST_DATA_DIR / "test.pkl"
        save_pickle(test_data, test_file, compress=False)
        
        loaded_data = load_pickle(test_file)
        self.assertEqual(test_data, loaded_data)
        
        # Test compressed pickle
        test_file_gz = TEST_DATA_DIR / "test_compressed.pkl.gz"
        save_pickle(test_data, test_file_gz, compress=True)
        
        loaded_data_gz = load_pickle(test_file_gz)
        self.assertEqual(test_data, loaded_data_gz)
        
        # Test non-existent file
        with self.assertRaises(FileNotFoundError):
            load_pickle(TEST_DATA_DIR / "nonexistent.pkl")


class TestDataLoader(unittest.TestCase):
    """Test DataLoader class."""
    
    def setUp(self):
        """Set up test data."""
        cleanup_test_files()
        
        # Create test CSV data
        self.test_csv_data = [
            {
                "transaction_id": "TX001",
                "amount": 100.0,
                "currency": "USD",
                "timestamp": "2024-01-15T10:30:00Z",
                "merchant_id": "M001",
                "user_id": "U001",
                "is_fraud": 0
            },
            {
                "transaction_id": "TX002",
                "amount": 250.0,
                "currency": "EUR",
                "timestamp": "2024-01-15T11:45:00Z",
                "merchant_id": "M002",
                "user_id": "U002",
                "is_fraud": 1
            }
        ]
        
        self.csv_file = TEST_DATA_DIR / "transactions.csv"
        df = pd.DataFrame(self.test_csv_data)
        df.to_csv(self.csv_file, index=False)
        
        # Create test JSON data
        self.json_file = TEST_DATA_DIR / "transactions.json"
        with open(self.json_file, 'w') as f:
            json.dump(self.test_csv_data, f)
        
        # Create test Parquet data
        self.parquet_file = TEST_DATA_DIR / "transactions.parquet"
        df.to_parquet(self.parquet_file)
    
    def test_load_csv(self):
        """Test loading CSV data."""
        loader = DataLoader()
        df = loader.load_csv(self.csv_file)
        
        self.assertIsInstance(df, pd.DataFrame)
        self.assertEqual(len(df), 2)
        self.assertListEqual(list(df.columns), list(self.test_csv_data[0].keys()))
    
    def test_load_json(self):
        """Test loading JSON data."""
        loader = DataLoader()
        df = loader.load_json(self.json_file)
        
        self.assertIsInstance(df, pd.DataFrame)
        self.assertEqual(len(df), 2)
    
    def test_load_parquet(self):
        """Test loading Parquet data."""
        loader = DataLoader()
        df = loader.load_parquet(self.parquet_file)
        
        self.assertIsInstance(df, pd.DataFrame)
        self.assertEqual(len(df), 2)
    
    def test_load_from_string(self):
        """Test loading data from string content."""
        csv_content = """transaction_id,amount,currency,timestamp,merchant_id,user_id,is_fraud
TX001,100.0,USD,2024-01-15T10:30:00Z,M001,U001,0
TX002,250.0,EUR,2024-01-15T11:45:00Z,M002,U002,1"""
        
        loader = DataLoader()
        df = loader.load_from_string(csv_content, format='csv')
        
        self.assertIsInstance(df, pd.DataFrame)
        self.assertEqual(len(df), 2)
        self.assertEqual(df.iloc[0]['transaction_id'], 'TX001')
    
    def test_batch_loading(self):
        """Test batch loading of data."""
        # Create large test data
        large_data = []
        for i in range(1000):
            large_data.append({
                "transaction_id": f"TX{i:04d}",
                "amount": float(i % 100 + 1),
                "currency": "USD",
                "timestamp": f"2024-01-15T{i%24:02d}:00:00Z",
                "merchant_id": f"M{i%10:03d}",
                "user_id": f"U{i%100:03d}",
                "is_fraud": i % 10 == 0  # 10% fraud
            })
        
        large_file = TEST_DATA_DIR / "large_transactions.csv"
        pd.DataFrame(large_data).to_csv(large_file, index=False)
        
        loader = DataLoader(batch_size=100)
        batches = list(loader.load_in_batches(large_file))
        
        total_rows = sum(len(batch) for batch in batches)
        self.assertEqual(total_rows, 1000)
        self.assertEqual(len(batches), 10)  # 1000 / 100 = 10 batches


class TestDataPreprocessor(unittest.TestCase):
    """Test DataPreprocessor class."""
    
    def setUp(self):
        """Set up test data."""
        self.test_data = pd.DataFrame([
            {
                "transaction_id": "TX001",
                "amount": 100.0,
                "currency": "USD",
                "timestamp": "2024-01-15T10:30:00Z",
                "merchant_id": "M001",
                "user_id": "U001",
                "user_age": 30,
                "user_income": 50000,
                "is_fraud": 0
            },
            {
                "transaction_id": "TX002",
                "amount": 250.0,
                "currency": "EUR",
                "timestamp": "2024-01-15T11:45:00Z",
                "merchant_id": "M002",
                "user_id": "U002",
                "user_age": None,  # Missing value
                "user_income": None,  # Missing value
                "is_fraud": 1
            },
            {
                "transaction_id": "TX003",
                "amount": -50.0,  # Invalid amount
                "currency": "GBP",
                "timestamp": "invalid_timestamp",  # Invalid timestamp
                "merchant_id": "M003",
                "user_id": "U003",
                "user_age": 25,
                "user_income": 40000,
                "is_fraud": 0
            }
        ])
    
    def test_clean_data(self):
        """Test data cleaning."""
        preprocessor = DataPreprocessor()
        cleaned_df = preprocessor.clean_data(self.test_data.copy())
        
        # Should remove invalid transactions
        self.assertEqual(len(cleaned_df), 2)  # Third row has invalid data
        
        # Should have no negative amounts
        self.assertTrue((cleaned_df['amount'] > 0).all())
    
    def test_handle_missing_values(self):
        """Test missing value handling."""
        preprocessor = DataPreprocessor()
        
        # Test mean imputation for numerical columns
        df_with_nulls = self.test_data.copy()
        processed_df = preprocessor.handle_missing_values(df_with_nulls)
        
        # Check that nulls are filled
        self.assertFalse(processed_df['user_age'].isnull().any())
        self.assertFalse(processed_df['user_income'].isnull().any())
        
        # Check mean imputation
        expected_age_mean = (30 + 25) / 2  # Only two valid ages
        self.assertAlmostEqual(processed_df.loc[1, 'user_age'], expected_age_mean)
    
    def test_encode_categorical(self):
        """Test categorical encoding."""
        preprocessor = DataPreprocessor()
        
        # Add more categorical data
        df = pd.DataFrame({
            "currency": ["USD", "EUR", "GBP", "USD", "EUR"],
            "merchant_category": ["A", "B", "A", "C", "B"],
            "is_fraud": [0, 1, 0, 0, 1]
        })
        
        encoded_df = preprocessor.encode_categorical(df)
        
        # Check that categorical columns are encoded
        self.assertIn("currency_USD", encoded_df.columns)
        self.assertIn("currency_EUR", encoded_df.columns)
        self.assertIn("merchant_category_A", encoded_df.columns)
        
        # Check one-hot encoding
        self.assertEqual(encoded_df.loc[0, "currency_USD"], 1)
        self.assertEqual(encoded_df.loc[0, "currency_EUR"], 0)
    
    def test_normalize_numerical(self):
        """Test numerical feature normalization."""
        preprocessor = DataPreprocessor()
        
        df = pd.DataFrame({
            "amount": [100.0, 200.0, 300.0, 400.0, 500.0],
            "user_age": [20.0, 30.0, 40.0, 50.0, 60.0],
            "user_income": [30000, 40000, 50000, 60000, 70000]
        })
        
        normalized_df, scaler = preprocessor.normalize_numerical(df)
        
        # Check that values are scaled
        self.assertTrue(normalized_df['amount'].between(-2, 2).all())
        self.assertTrue(normalized_df['user_age'].between(-2, 2).all())
        
        # Check scaler can transform new data
        new_data = pd.DataFrame({"amount": [150.0], "user_age": [35.0], "user_income": [45000]})
        transformed = scaler.transform(new_data)
        self.assertEqual(transformed.shape, (1, 3))


class TestFeatureEngineer(unittest.TestCase):
    """Test FeatureEngineer class."""
    
    def setUp(self):
        """Set up test data."""
        # Create transaction history for a user
        self.transaction_history = pd.DataFrame([
            {
                "transaction_id": "TX001",
                "user_id": "U001",
                "amount": 50.0,
                "timestamp": "2024-01-15T09:00:00Z",
                "merchant_id": "M001",
                "is_fraud": 0
            },
            {
                "transaction_id": "TX002",
                "user_id": "U001",
                "amount": 150.0,
                "timestamp": "2024-01-15T10:30:00Z",
                "merchant_id": "M002",
                "is_fraud": 0
            },
            {
                "transaction_id": "TX003",
                "user_id": "U001",
                "amount": 25.0,
                "timestamp": "2024-01-15T12:00:00Z",
                "merchant_id": "M001",
                "is_fraud": 0
            },
            {
                "transaction_id": "TX004",
                "user_id": "U002",
                "amount": 500.0,
                "timestamp": "2024-01-15T14:00:00Z",
                "merchant_id": "M003",
                "is_fraud": 1
            }
        ])
        
        self.transaction_history['timestamp'] = pd.to_datetime(self.transaction_history['timestamp'])
    
    def test_calculate_user_stats(self):
        """Test user statistical feature calculation."""
        engineer = FeatureEngineer()
        
        # Test for user U001
        user_stats = engineer.calculate_user_stats(
            self.transaction_history,
            user_id="U001",
            current_time=pd.Timestamp("2024-01-15T13:00:00Z")
        )
        
        self.assertAlmostEqual(user_stats["transaction_count_24h"], 3)
        self.assertAlmostEqual(user_stats["total_amount_24h"], 225.0)
        self.assertAlmostEqual(user_stats["avg_transaction_amount_24h"], 75.0)
        self.assertAlmostEqual(user_stats["std_transaction_amount_24h"], np.std([50.0, 150.0, 25.0]))
        
        # Test for new user (no history)
        new_user_stats = engineer.calculate_user_stats(
            self.transaction_history,
            user_id="U999",
            current_time=pd.Timestamp("2024-01-15T13:00:00Z")
        )
        
        self.assertEqual(new_user_stats["transaction_count_24h"], 0)
        self.assertEqual(new_user_stats["total_amount_24h"], 0.0)
        self.assertEqual(new_user_stats["avg_transaction_amount_24h"], 0.0)
    
    def test_calculate_merchant_stats(self):
        """Test merchant statistical feature calculation."""
        engineer = FeatureEngineer()
        
        merchant_stats = engineer.calculate_merchant_stats(
            self.transaction_history,
            merchant_id="M001"
        )
        
        self.assertEqual(merchant_stats["merchant_transaction_count"], 2)
        self.assertAlmostEqual(merchant_stats["merchant_avg_amount"], 37.5)  # (50 + 25) / 2
        self.assertAlmostEqual(merchant_stats["merchant_fraud_rate"], 0.0)  # No fraud for M001
    
    def test_calculate_time_based_features(self):
        """Test time-based feature calculation."""
        engineer = FeatureEngineer()
        
        current_time = pd.Timestamp("2024-01-15T13:00:00Z")
        features = engineer.calculate_time_based_features(
            self.transaction_history,
            current_time
        )
        
        self.assertIn("transactions_last_hour", features)
        self.assertIn("transactions_last_6h", features)
        self.assertIn("hourly_pattern_deviation", features)
        
        # Should have transactions in last 6 hours
        self.assertGreater(features["transactions_last_6h"], 0)
    
    def test_create_aggregate_features(self):
        """Test aggregate feature creation."""
        engineer = FeatureEngineer()
        
        # Create some additional features
        test_data = pd.DataFrame({
            "user_id": ["U001", "U001", "U002", "U002", "U001"],
            "amount": [100.0, 200.0, 50.0, 150.0, 75.0],
            "is_fraud": [0, 0, 1, 0, 0],
            "merchant_id": ["M001", "M002", "M001", "M003", "M002"]
        })
        
        aggregate_features = engineer.create_aggregate_features(test_data)
        
        # Should have user-level aggregates
        self.assertIn("user_total_transactions", aggregate_features.columns)
        self.assertIn("user_fraud_rate", aggregate_features.columns)
        
        # Check specific user aggregates
        user_u001_agg = aggregate_features[aggregate_features["user_id"] == "U001"]
        self.assertEqual(user_u001_agg["user_total_transactions"].iloc[0], 3)
        self.assertEqual(user_u001_agg["user_fraud_rate"].iloc[0], 0.0)
        
        user_u002_agg = aggregate_features[aggregate_features["user_id"] == "U002"]
        self.assertEqual(user_u002_agg["user_fraud_rate"].iloc[0], 0.5)  # 1 out of 2


def run_data_tests():
    """Run all data tests."""
    suite = unittest.TestLoader().loadTestsFromTestCase(TestDataHelpers)
    suite.addTests(unittest.TestLoader().loadTestsFromTestCase(TestDataLoader))
    suite.addTests(unittest.TestLoader().loadTestsFromTestCase(TestDataPreprocessor))
    suite.addTests(unittest.TestLoader().loadTestsFromTestCase(TestFeatureEngineer))
    
    runner = unittest.TextTestRunner(verbosity=2)
    return runner.run(suite)


if __name__ == "__main__":
    # Run tests
    test_result = run_data_tests()
    
    # Exit with appropriate code
    if test_result.wasSuccessful():
        print("\n✅ All data tests passed!")
        exit(0)
    else:
        print("\n❌ Some data tests failed!")
        exit(1)