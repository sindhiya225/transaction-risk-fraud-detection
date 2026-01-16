"""
Generate sample transaction data for development and testing.
"""
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import random
from typing import List, Dict
import logging
import json

logger = logging.getLogger(__name__)


class TransactionDataGenerator:
    """Generate realistic transaction data with fraud patterns."""
    
    def __init__(self, seed: int = 42):
        self.seed = seed
        np.random.seed(seed)
        random.seed(seed)
        
        # Configuration
        self.n_customers = 10000
        self.n_merchants = 500
        self.days = 90  # Generate 90 days of data
        
        # Fraud parameters
        self.base_fraud_rate = 0.01  # 1% of transactions are fraudulent
        
        # Customer profiles
        self.customer_profiles = self._generate_customer_profiles()
        self.merchant_profiles = self._generate_merchant_profiles()
        
    def _generate_customer_profiles(self) -> Dict:
        """Generate customer profiles with different risk levels."""
        profiles = {}
        
        for i in range(self.n_customers):
            # Customer risk level (0: low, 1: medium, 2: high)
            risk_level = np.random.choice([0, 1, 2], p=[0.7, 0.25, 0.05])
            
            # Base transaction frequency (transactions per day)
            if risk_level == 0:
                freq_mean = 0.5
            elif risk_level == 1:
                freq_mean = 1.0
            else:
                freq_mean = 2.0
            
            # Common locations
            locations = ['US', 'UK', 'DE', 'FR', 'CA', 'AU', 'JP']
            common_location = random.choice(locations)
            
            # Common transaction amounts
            if risk_level == 0:
                amount_mean = 50
                amount_std = 30
            elif risk_level == 1:
                amount_mean = 100
                amount_std = 50
            else:
                amount_mean = 200
                amount_std = 100
            
            profiles[f"CUST_{i:06d}"] = {
                'risk_level': risk_level,
                'transaction_freq_mean': freq_mean,
                'common_location': common_location,
                'amount_mean': amount_mean,
                'amount_std': amount_std,
                'device_preference': random.choice(['mobile', 'desktop', 'tablet']),
                'preferred_hours': list(np.random.choice(range(24), size=3, replace=False)),
                'created_date': datetime.now() - timedelta(days=np.random.randint(30, 365))
            }
        
        return profiles
    
    def _generate_merchant_profiles(self) -> Dict:
        """Generate merchant profiles with different risk levels."""
        merchant_categories = [
            'electronics', 'clothing', 'groceries', 'entertainment', 
            'travel', 'utilities', 'services', 'luxury'
        ]
        
        profiles = {}
        
        for i in range(self.n_merchants):
            category = random.choice(merchant_categories)
            
            # Merchant risk level based on category
            category_risk = {
                'electronics': 0.02,
                'luxury': 0.03,
                'travel': 0.015,
                'services': 0.01,
                'clothing': 0.005,
                'groceries': 0.001,
                'entertainment': 0.008,
                'utilities': 0.002
            }
            
            profiles[f"MERCH_{i:05d}"] = {
                'category': category,
                'base_fraud_rate': category_risk[category],
                'location': random.choice(['US', 'UK', 'DE', 'FR', 'CA', 'AU', 'JP']),
                'avg_transaction_amount': np.random.lognormal(mean=4, sigma=1),
                'transaction_volume': np.random.poisson(lam=100)
            }
        
        return profiles
    
    def generate_transactions(self, n_transactions: int = 100000) -> pd.DataFrame:
        """Generate synthetic transaction data."""
        logger.info(f"Generating {n_transactions} transactions")
        
        transactions = []
        fraud_count = 0
        
        # Start date
        start_date = datetime.now() - timedelta(days=self.days)
        
        for i in range(n_transactions):
            # Random customer and merchant
            customer_id = f"CUST_{np.random.randint(0, self.n_customers):06d}"
            merchant_id = f"MERCH_{np.random.randint(0, self.n_merchants):05d}"
            
            customer_profile = self.customer_profiles[customer_id]
            merchant_profile = self.merchant_profiles[merchant_id]
            
            # Generate timestamp
            days_offset = np.random.uniform(0, self.days)
            hours_offset = np.random.uniform(0, 24)
            timestamp = start_date + timedelta(days=days_offset, hours=hours_offset)
            
            # Generate transaction amount
            base_amount = np.random.lognormal(
                mean=np.log(customer_profile['amount_mean']),
                sigma=np.log(customer_profile['amount_std']) / 2
            )
            
            # Adjust amount based on merchant category
            category_multiplier = {
                'luxury': 3.0,
                'electronics': 2.0,
                'travel': 1.5,
                'services': 1.0,
                'clothing': 0.8,
                'groceries': 0.5,
                'entertainment': 0.7,
                'utilities': 0.6
            }
            
            amount = base_amount * category_multiplier[merchant_profile['category']]
            
            # Determine if transaction is fraudulent
            base_fraud_prob = self.base_fraud_rate
            
            # Increase probability based on customer risk level
            risk_multiplier = {0: 1.0, 1: 2.0, 2: 5.0}
            base_fraud_prob *= risk_multiplier[customer_profile['risk_level']]
            
            # Increase probability based on merchant category
            base_fraud_prob *= (merchant_profile['base_fraud_rate'] / 0.01)
            
            # Unusual time transaction
            is_unusual_time = timestamp.hour not in customer_profile['preferred_hours']
            if is_unusual_time:
                base_fraud_prob *= 2.0
            
            # Unusual location
            is_unusual_location = random.random() < 0.1
            if is_unusual_location:
                base_fraud_prob *= 3.0
            
            # High amount
            is_high_amount = amount > customer_profile['amount_mean'] * 3
            if is_high_amount:
                base_fraud_prob *= 2.5
            
            # Determine if transaction is fraudulent
            is_fraud = np.random.random() < base_fraud_prob
            
            if is_fraud:
                fraud_count += 1
                
                # Apply fraud patterns
                if random.random() < 0.3:
                    # High amount fraud
                    amount *= np.random.uniform(5, 20)
                elif random.random() < 0.5:
                    # Unusual location fraud
                    is_unusual_location = True
                else:
                    # Rapid succession fraud
                    pass  # Will be handled in feature engineering
            
            # Generate transaction details
            transaction = {
                'transaction_id': f"TX_{i:08d}",
                'timestamp': timestamp,
                'amount': round(amount, 2),
                'merchant_id': merchant_id,
                'merchant_category': merchant_profile['category'],
                'customer_id': customer_id,
                'transaction_type': random.choice(['online', 'in-store', 'atm']),
                'currency': random.choice(['USD', 'EUR', 'GBP', 'JPY']),
                'device_type': customer_profile['device_preference'],
                'ip_address': f"{random.randint(1,255)}.{random.randint(1,255)}.{random.randint(1,255)}.{random.randint(1,255)}",
                'location': customer_profile['common_location'] if not is_unusual_location else random.choice(['RU', 'CN', 'BR', 'IN']),
                'is_fraud': int(is_fraud),
                'customer_risk_level': customer_profile['risk_level']
            }
            
            transactions.append(transaction)
            
            # Progress logging
            if (i + 1) % 10000 == 0:
                logger.info(f"Generated {i + 1} transactions")
        
        # Create DataFrame
        df = pd.DataFrame(transactions)
        
        # Add some rapid succession fraud patterns
        df = self._add_rapid_succession_fraud(df)
        
        logger.info(f"Generated {len(df)} transactions with {fraud_count} fraud cases "
                   f"({fraud_count/len(df)*100:.2f}%)")
        
        return df
    
    def _add_rapid_succession_fraud(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add rapid succession fraud patterns."""
        logger.info("Adding rapid succession fraud patterns")
        
        # Sort by customer and timestamp
        df = df.sort_values(['customer_id', 'timestamp']).reset_index(drop=True)
        
        # Identify potential rapid succession fraud opportunities
        high_risk_customers = [
            cust for cust, profile in self.customer_profiles.items() 
            if profile['risk_level'] == 2
        ]
        
        fraud_indices = []
        
        for customer in high_risk_customers[:100]:  # Limit to 100 high-risk customers
            customer_mask = df['customer_id'] == customer
            customer_txs = df[customer_mask]
            
            if len(customer_txs) < 10:
                continue
            
            # Randomly select some transactions to mark as rapid succession fraud
            potential_indices = customer_txs.index.tolist()
            
            # Create clusters of rapid transactions
            n_clusters = random.randint(1, 3)
            for _ in range(n_clusters):
                if len(potential_indices) < 5:
                    break
                
                cluster_size = random.randint(3, 7)
                cluster_indices = random.sample(potential_indices, min(cluster_size, len(potential_indices)))
                
                # Mark as fraud and modify timestamps to be close together
                base_time = df.loc[cluster_indices[0], 'timestamp']
                for i, idx in enumerate(cluster_indices):
                    # Make transactions within 5 minutes
                    time_delta = timedelta(minutes=random.randint(0, 5))
                    df.at[idx, 'timestamp'] = base_time + time_delta
                    
                    # Mark as fraud
                    df.at[idx, 'is_fraud'] = 1
                    fraud_indices.append(idx)
                
                # Remove used indices
                potential_indices = [idx for idx in potential_indices if idx not in cluster_indices]
        
        logger.info(f"Added {len(fraud_indices)} rapid succession fraud patterns")
        return df
    
    def save_data(self, df: pd.DataFrame, filepath: str):
        """Save generated data to CSV."""
        logger.info(f"Saving data to {filepath}")
        df.to_csv(filepath, index=False)
        
        # Save metadata
        metadata = {
            'generation_date': datetime.now().isoformat(),
            'total_transactions': len(df),
            'fraud_transactions': df['is_fraud'].sum(),
            'fraud_rate': df['is_fraud'].mean(),
            'date_range': {
                'start': df['timestamp'].min().isoformat(),
                'end': df['timestamp'].max().isoformat()
            },
            'customers': df['customer_id'].nunique(),
            'merchants': df['merchant_id'].nunique(),
            'seed': self.seed
        }
        
        metadata_path = filepath.replace('.csv', '_metadata.json')
        with open(metadata_path, 'w') as f:
            json.dump(metadata, f, indent=2)
        
        logger.info(f"Metadata saved to {metadata_path}")
    
    def generate_train_test_split(
        self, 
        df: pd.DataFrame, 
        test_size: float = 0.2
    ) -> tuple:
        """Generate train-test split with time-based partitioning."""
        # Sort by timestamp
        df = df.sort_values('timestamp').reset_index(drop=True)
        
        # Time-based split
        split_idx = int(len(df) * (1 - test_size))
        train_df = df.iloc[:split_idx].copy()
        test_df = df.iloc[split_idx:].copy()
        
        logger.info(f"Train size: {len(train_df)}, Test size: {len(test_df)}")
        logger.info(f"Train fraud rate: {train_df['is_fraud'].mean():.4f}")
        logger.info(f"Test fraud rate: {test_df['is_fraud'].mean():.4f}")
        
        return train_df, test_df


def main():
    """Main function to generate sample data."""
    import argparse
    
    parser = argparse.ArgumentParser(description="Generate sample transaction data")
    parser.add_argument("--n_transactions", type=int, default=100000,
                       help="Number of transactions to generate")
    parser.add_argument("--output_dir", type=str, default="data/raw",
                       help="Output directory for generated data")
    parser.add_argument("--seed", type=int, default=42,
                       help="Random seed for reproducibility")
    
    args = parser.parse_args()
    
    # Setup logging
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    
    # Generate data
    generator = TransactionDataGenerator(seed=args.seed)
    df = generator.generate_transactions(args.n_transactions)
    
    # Save full dataset
    import os
    os.makedirs(args.output_dir, exist_ok=True)
    
    full_data_path = os.path.join(args.output_dir, "transactions_full.csv")
    generator.save_data(df, full_data_path)
    
    # Generate train-test split
    train_df, test_df = generator.generate_train_test_split(df)
    
    # Save train and test data
    train_path = os.path.join(args.output_dir, "transactions_train.csv")
    test_path = os.path.join(args.output_dir, "transactions_test.csv")
    
    train_df.to_csv(train_path, index=False)
    test_df.to_csv(test_path, index=False)
    
    logger.info(f"Train data saved to: {train_path}")
    logger.info(f"Test data saved to: {test_path}")
    logger.info("Data generation completed successfully!")


if __name__ == "__main__":
    main()