"""
Feature store for caching and serving features.
"""
import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple, Any, Union
import logging
from datetime import datetime, timedelta
import json
import pickle
import hashlib
import redis
import sqlite3
from abc import ABC, abstractmethod
from dataclasses import dataclass, asdict
from enum import Enum
import warnings
warnings.filterwarnings('ignore')

logger = logging.getLogger(__name__)


class FeatureType(Enum):
    """Types of features in the store."""
    CUSTOMER = "customer"
    MERCHANT = "merchant"
    TRANSACTION = "transaction"
    AGGREGATE = "aggregate"
    DERIVED = "derived"


class FeatureStatus(Enum):
    """Status of features in the store."""
    ACTIVE = "active"
    DEPRECATED = "deprecated"
    EXPERIMENTAL = "experimental"
    VALIDATION_FAILED = "validation_failed"


@dataclass
class FeatureMetadata:
    """Metadata for a feature in the store."""
    name: str
    feature_type: FeatureType
    description: str
    version: str
    created_at: datetime
    updated_at: datetime
    status: FeatureStatus
    ttl_seconds: int
    statistics: Dict[str, Any]
    dependencies: List[str]
    validation_rules: Dict[str, Any]
    
    def to_dict(self) -> Dict:
        """Convert to dictionary."""
        data = asdict(self)
        data['feature_type'] = self.feature_type.value
        data['status'] = self.status.value
        data['created_at'] = self.created_at.isoformat()
        data['updated_at'] = self.updated_at.isoformat()
        return data


class FeatureStore(ABC):
    """Abstract base class for feature stores."""
    
    @abstractmethod
    def get_feature(self, entity_id: str, feature_name: str) -> Any:
        """Get a feature value for an entity."""
        pass
    
    @abstractmethod
    def set_feature(self, entity_id: str, feature_name: str, value: Any, 
                   metadata: Optional[Dict] = None):
        """Set a feature value for an entity."""
        pass
    
    @abstractmethod
    def batch_get_features(self, entity_ids: List[str], feature_names: List[str]) -> Dict:
        """Get multiple features for multiple entities."""
        pass
    
    @abstractmethod
    def batch_set_features(self, features: Dict[str, Dict[str, Any]]):
        """Set multiple features for multiple entities."""
        pass
    
    @abstractmethod
    def get_feature_metadata(self, feature_name: str) -> Optional[FeatureMetadata]:
        """Get metadata for a feature."""
        pass
    
    @abstractmethod
    def list_features(self, feature_type: Optional[FeatureType] = None) -> List[str]:
        """List all features in the store."""
        pass
    
    @abstractmethod
    def delete_feature(self, entity_id: str, feature_name: str):
        """Delete a feature for an entity."""
        pass
    
    @abstractmethod
    def delete_all_features(self, entity_id: str):
        """Delete all features for an entity."""
        pass
    
    @abstractmethod
    def cleanup_expired(self):
        """Clean up expired features."""
        pass


class RedisFeatureStore(FeatureStore):
    """Redis-backed feature store."""
    
    def __init__(self, config: Dict):
        self.config = config
        self.redis_client = self._init_redis()
        self.prefix = config.get('key_prefix', 'feature_store')
        self.default_ttl = config.get('default_ttl_seconds', 86400)  # 24 hours
        
    def _init_redis(self) -> redis.Redis:
        """Initialize Redis connection."""
        try:
            return redis.Redis(
                host=self.config.get('host', 'localhost'),
                port=self.config.get('port', 6379),
                db=self.config.get('db', 0),
                password=self.config.get('password'),
                decode_responses=False,
                socket_timeout=5,
                socket_connect_timeout=5
            )
        except Exception as e:
            logger.error(f"Failed to connect to Redis: {str(e)}")
            raise
    
    def _get_feature_key(self, entity_id: str, feature_name: str) -> str:
        """Get Redis key for a feature."""
        return f"{self.prefix}:{entity_id}:{feature_name}"
    
    def _get_metadata_key(self, feature_name: str) -> str:
        """Get Redis key for feature metadata."""
        return f"{self.prefix}:metadata:{feature_name}"
    
    def _get_entity_pattern(self, entity_id: str) -> str:
        """Get Redis pattern for all features of an entity."""
        return f"{self.prefix}:{entity_id}:*"
    
    def get_feature(self, entity_id: str, feature_name: str) -> Any:
        """Get a feature value for an entity."""
        key = self._get_feature_key(entity_id, feature_name)
        
        try:
            value_bytes = self.redis_client.get(key)
            if value_bytes is None:
                return None
            
            # Deserialize the value
            value = pickle.loads(value_bytes)
            return value
            
        except Exception as e:
            logger.error(f"Failed to get feature {feature_name} for {entity_id}: {str(e)}")
            return None
    
    def set_feature(self, entity_id: str, feature_name: str, value: Any, 
                   metadata: Optional[Dict] = None):
        """Set a feature value for an entity."""
        key = self._get_feature_key(entity_id, feature_name)
        
        try:
            # Serialize the value
            value_bytes = pickle.dumps(value)
            
            # Determine TTL
            ttl = self.default_ttl
            if metadata and 'ttl_seconds' in metadata:
                ttl = metadata['ttl_seconds']
            
            # Store in Redis
            self.redis_client.setex(key, ttl, value_bytes)
            
            # Update metadata if provided
            if metadata:
                self._update_feature_metadata(feature_name, metadata)
            
            logger.debug(f"Set feature {feature_name} for {entity_id} with TTL {ttl}s")
            
        except Exception as e:
            logger.error(f"Failed to set feature {feature_name} for {entity_id}: {str(e)}")
    
    def batch_get_features(self, entity_ids: List[str], feature_names: List[str]) -> Dict:
        """Get multiple features for multiple entities."""
        results = {}
        
        # Use pipeline for better performance
        pipe = self.redis_client.pipeline()
        
        # Queue all get operations
        operations = []
        for entity_id in entity_ids:
            results[entity_id] = {}
            for feature_name in feature_names:
                key = self._get_feature_key(entity_id, feature_name)
                pipe.get(key)
                operations.append((entity_id, feature_name))
        
        # Execute all operations
        try:
            values = pipe.execute()
            
            # Map results back to entities and features
            for (entity_id, feature_name), value_bytes in zip(operations, values):
                if value_bytes is not None:
                    try:
                        value = pickle.loads(value_bytes)
                        results[entity_id][feature_name] = value
                    except Exception as e:
                        logger.error(f"Failed to deserialize feature {feature_name} for {entity_id}: {str(e)}")
                        results[entity_id][feature_name] = None
                else:
                    results[entity_id][feature_name] = None
            
        except Exception as e:
            logger.error(f"Failed to batch get features: {str(e)}")
            # Return empty results for all entities
            for entity_id in entity_ids:
                results[entity_id] = {fn: None for fn in feature_names}
        
        return results
    
    def batch_set_features(self, features: Dict[str, Dict[str, Any]]):
        """Set multiple features for multiple entities."""
        pipe = self.redis_client.pipeline()
        
        try:
            for entity_id, entity_features in features.items():
                for feature_name, value in entity_features.items():
                    key = self._get_feature_key(entity_id, feature_name)
                    value_bytes = pickle.dumps(value)
                    pipe.setex(key, self.default_ttl, value_bytes)
            
            # Execute all operations
            pipe.execute()
            logger.info(f"Batch set {sum(len(f) for f in features.values())} features")
            
        except Exception as e:
            logger.error(f"Failed to batch set features: {str(e)}")
    
    def get_feature_metadata(self, feature_name: str) -> Optional[FeatureMetadata]:
        """Get metadata for a feature."""
        key = self._get_metadata_key(feature_name)
        
        try:
            metadata_bytes = self.redis_client.get(key)
            if metadata_bytes is None:
                return None
            
            metadata_dict = pickle.loads(metadata_bytes)
            
            # Convert string enums back to Enum types
            metadata_dict['feature_type'] = FeatureType(metadata_dict['feature_type'])
            metadata_dict['status'] = FeatureStatus(metadata_dict['status'])
            metadata_dict['created_at'] = datetime.fromisoformat(metadata_dict['created_at'])
            metadata_dict['updated_at'] = datetime.fromisoformat(metadata_dict['updated_at'])
            
            return FeatureMetadata(**metadata_dict)
            
        except Exception as e:
            logger.error(f"Failed to get metadata for feature {feature_name}: {str(e)}")
            return None
    
    def _update_feature_metadata(self, feature_name: str, metadata: Dict):
        """Update metadata for a feature."""
        key = self._get_metadata_key(feature_name)
        
        try:
            # Get existing metadata or create new
            existing_metadata = self.get_feature_metadata(feature_name)
            
            if existing_metadata:
                # Update existing metadata
                metadata_dict = existing_metadata.to_dict()
                metadata_dict.update(metadata)
                metadata_dict['updated_at'] = datetime.now().isoformat()
            else:
                # Create new metadata
                metadata_dict = {
                    'name': feature_name,
                    'feature_type': FeatureType.DERIVED.value,
                    'description': metadata.get('description', ''),
                    'version': '1.0.0',
                    'created_at': datetime.now().isoformat(),
                    'updated_at': datetime.now().isoformat(),
                    'status': FeatureStatus.ACTIVE.value,
                    'ttl_seconds': self.default_ttl,
                    'statistics': metadata.get('statistics', {}),
                    'dependencies': metadata.get('dependencies', []),
                    'validation_rules': metadata.get('validation_rules', {})
                }
            
            # Store in Redis
            metadata_bytes = pickle.dumps(metadata_dict)
            self.redis_client.set(key, metadata_bytes)
            
        except Exception as e:
            logger.error(f"Failed to update metadata for feature {feature_name}: {str(e)}")
    
    def list_features(self, feature_type: Optional[FeatureType] = None) -> List[str]:
        """List all features in the store."""
        try:
            # Get all metadata keys
            pattern = f"{self.prefix}:metadata:*"
            metadata_keys = self.redis_client.keys(pattern)
            
            features = []
            for key_bytes in metadata_keys:
                feature_name = key_bytes.decode('utf-8').split(':')[-1]
                
                if feature_type is not None:
                    metadata = self.get_feature_metadata(feature_name)
                    if metadata and metadata.feature_type == feature_type:
                        features.append(feature_name)
                else:
                    features.append(feature_name)
            
            return features
            
        except Exception as e:
            logger.error(f"Failed to list features: {str(e)}")
            return []
    
    def delete_feature(self, entity_id: str, feature_name: str):
        """Delete a feature for an entity."""
        key = self._get_feature_key(entity_id, feature_name)
        
        try:
            self.redis_client.delete(key)
            logger.debug(f"Deleted feature {feature_name} for {entity_id}")
        except Exception as e:
            logger.error(f"Failed to delete feature {feature_name} for {entity_id}: {str(e)}")
    
    def delete_all_features(self, entity_id: str):
        """Delete all features for an entity."""
        pattern = self._get_entity_pattern(entity_id)
        
        try:
            keys = self.redis_client.keys(pattern)
            if keys:
                self.redis_client.delete(*keys)
                logger.info(f"Deleted all features for {entity_id} ({len(keys)} keys)")
        except Exception as e:
            logger.error(f"Failed to delete all features for {entity_id}: {str(e)}")
    
    def cleanup_expired(self):
        """Clean up expired features."""
        # Redis handles expiration automatically
        logger.info("Redis handles expiration automatically, no cleanup needed")
    
    def get_stats(self) -> Dict:
        """Get store statistics."""
        try:
            # Count total features
            pattern = f"{self.prefix}:*"
            keys = self.redis_client.keys(pattern)
            feature_count = len([k for k in keys if b':metadata:' not in k])
            metadata_count = len([k for k in keys if b':metadata:' in k])
            
            # Get memory usage
            info = self.redis_client.info()
            
            return {
                'total_features': feature_count,
                'total_metadata': metadata_count,
                'redis_memory_used_mb': info['used_memory'] / 1024 / 1024,
                'redis_connected_clients': info['connected_clients'],
                'redis_ops_per_second': info['instantaneous_ops_per_sec'],
                'timestamp': datetime.now().isoformat()
            }
            
        except Exception as e:
            logger.error(f"Failed to get store stats: {str(e)}")
            return {}


class DatabaseFeatureStore(FeatureStore):
    """Database-backed feature store (SQLite example)."""
    
    def __init__(self, config: Dict):
        self.config = config
        self.db_path = config.get('db_path', 'feature_store.db')
        self.connection = self._init_database()
        self._create_tables()
    
    def _init_database(self) -> sqlite3.Connection:
        """Initialize database connection."""
        try:
            conn = sqlite3.connect(self.db_path, check_same_thread=False)
            conn.row_factory = sqlite3.Row
            return conn
        except Exception as e:
            logger.error(f"Failed to connect to database: {str(e)}")
            raise
    
    def _create_tables(self):
        """Create necessary tables."""
        with self.connection:
            # Features table
            self.connection.execute("""
                CREATE TABLE IF NOT EXISTS features (
                    entity_id TEXT,
                    feature_name TEXT,
                    feature_value BLOB,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    expires_at TIMESTAMP,
                    PRIMARY KEY (entity_id, feature_name)
                )
            """)
            
            # Feature metadata table
            self.connection.execute("""
                CREATE TABLE IF NOT EXISTS feature_metadata (
                    feature_name TEXT PRIMARY KEY,
                    feature_type TEXT,
                    description TEXT,
                    version TEXT,
                    created_at TIMESTAMP,
                    updated_at TIMESTAMP,
                    status TEXT,
                    ttl_seconds INTEGER,
                    statistics TEXT,
                    dependencies TEXT,
                    validation_rules TEXT
                )
            """)
            
            # Create indexes
            self.connection.execute("""
                CREATE INDEX IF NOT EXISTS idx_features_entity 
                ON features(entity_id)
            """)
            
            self.connection.execute("""
                CREATE INDEX IF NOT EXISTS idx_features_expires 
                ON features(expires_at)
            """)
    
    def get_feature(self, entity_id: str, feature_name: str) -> Any:
        """Get a feature value for an entity."""
        try:
            cursor = self.connection.execute("""
                SELECT feature_value, expires_at 
                FROM features 
                WHERE entity_id = ? AND feature_name = ?
            """, (entity_id, feature_name))
            
            row = cursor.fetchone()
            if row is None:
                return None
            
            # Check if expired
            expires_at = datetime.fromisoformat(row['expires_at']) if row['expires_at'] else None
            if expires_at and expires_at < datetime.now():
                self.delete_feature(entity_id, feature_name)
                return None
            
            # Deserialize value
            value = pickle.loads(row['feature_value'])
            return value
            
        except Exception as e:
            logger.error(f"Failed to get feature {feature_name} for {entity_id}: {str(e)}")
            return None
    
    def set_feature(self, entity_id: str, feature_name: str, value: Any, 
                   metadata: Optional[Dict] = None):
        """Set a feature value for an entity."""
        try:
            # Serialize value
            value_bytes = pickle.dumps(value)
            
            # Calculate expiration
            ttl = self.config.get('default_ttl_seconds', 86400)
            if metadata and 'ttl_seconds' in metadata:
                ttl = metadata['ttl_seconds']
            
            expires_at = datetime.now() + timedelta(seconds=ttl)
            
            # Insert or update
            self.connection.execute("""
                INSERT OR REPLACE INTO features 
                (entity_id, feature_name, feature_value, updated_at, expires_at)
                VALUES (?, ?, ?, CURRENT_TIMESTAMP, ?)
            """, (entity_id, feature_name, value_bytes, expires_at.isoformat()))
            
            self.connection.commit()
            
            # Update metadata if provided
            if metadata:
                self._update_feature_metadata(feature_name, metadata)
            
            logger.debug(f"Set feature {feature_name} for {entity_id}")
            
        except Exception as e:
            logger.error(f"Failed to set feature {feature_name} for {entity_id}: {str(e)}")
            self.connection.rollback()
    
    def batch_get_features(self, entity_ids: List[str], feature_names: List[str]) -> Dict:
        """Get multiple features for multiple entities."""
        results = {entity_id: {} for entity_id in entity_ids}
        
        if not entity_ids or not feature_names:
            return results
        
        try:
            # Build query with placeholders
            entity_placeholders = ','.join(['?'] * len(entity_ids))
            feature_placeholders = ','.join(['?'] * len(feature_names))
            
            query = f"""
                SELECT entity_id, feature_name, feature_value, expires_at
                FROM features
                WHERE entity_id IN ({entity_placeholders})
                AND feature_name IN ({feature_placeholders})
            """
            
            cursor = self.connection.execute(query, entity_ids + feature_names)
            
            for row in cursor.fetchall():
                entity_id = row['entity_id']
                feature_name = row['feature_name']
                
                # Check expiration
                expires_at = datetime.fromisoformat(row['expires_at']) if row['expires_at'] else None
                if expires_at and expires_at < datetime.now():
                    self.delete_feature(entity_id, feature_name)
                    continue
                
                # Deserialize value
                try:
                    value = pickle.loads(row['feature_value'])
                    results[entity_id][feature_name] = value
                except Exception as e:
                    logger.error(f"Failed to deserialize feature {feature_name}: {str(e)}")
                    results[entity_id][feature_name] = None
            
            # Fill in None for missing features
            for entity_id in entity_ids:
                for feature_name in feature_names:
                    if feature_name not in results[entity_id]:
                        results[entity_id][feature_name] = None
            
        except Exception as e:
            logger.error(f"Failed to batch get features: {str(e)}")
        
        return results
    
    def batch_set_features(self, features: Dict[str, Dict[str, Any]]):
        """Set multiple features for multiple entities."""
        try:
            # Use transaction for batch operations
            cursor = self.connection.cursor()
            
            for entity_id, entity_features in features.items():
                for feature_name, value in entity_features.items():
                    value_bytes = pickle.dumps(value)
                    expires_at = datetime.now() + timedelta(seconds=self.config.get('default_ttl_seconds', 86400))
                    
                    cursor.execute("""
                        INSERT OR REPLACE INTO features 
                        (entity_id, feature_name, feature_value, updated_at, expires_at)
                        VALUES (?, ?, ?, CURRENT_TIMESTAMP, ?)
                    """, (entity_id, feature_name, value_bytes, expires_at.isoformat()))
            
            self.connection.commit()
            logger.info(f"Batch set {sum(len(f) for f in features.values())} features")
            
        except Exception as e:
            logger.error(f"Failed to batch set features: {str(e)}")
            self.connection.rollback()
    
    def get_feature_metadata(self, feature_name: str) -> Optional[FeatureMetadata]:
        """Get metadata for a feature."""
        try:
            cursor = self.connection.execute("""
                SELECT * FROM feature_metadata WHERE feature_name = ?
            """, (feature_name,))
            
            row = cursor.fetchone()
            if row is None:
                return None
            
            # Parse JSON fields
            statistics = json.loads(row['statistics']) if row['statistics'] else {}
            dependencies = json.loads(row['dependencies']) if row['dependencies'] else []
            validation_rules = json.loads(row['validation_rules']) if row['validation_rules'] else {}
            
            return FeatureMetadata(
                name=row['feature_name'],
                feature_type=FeatureType(row['feature_type']),
                description=row['description'],
                version=row['version'],
                created_at=datetime.fromisoformat(row['created_at']),
                updated_at=datetime.fromisoformat(row['updated_at']),
                status=FeatureStatus(row['status']),
                ttl_seconds=row['ttl_seconds'],
                statistics=statistics,
                dependencies=dependencies,
                validation_rules=validation_rules
            )
            
        except Exception as e:
            logger.error(f"Failed to get metadata for feature {feature_name}: {str(e)}")
            return None
    
    def _update_feature_metadata(self, feature_name: str, metadata: Dict):
        """Update metadata for a feature."""
        try:
            existing_metadata = self.get_feature_metadata(feature_name)
            
            if existing_metadata:
                # Update existing
                metadata_dict = existing_metadata.to_dict()
                metadata_dict.update(metadata)
                metadata_dict['updated_at'] = datetime.now().isoformat()
            else:
                # Create new
                metadata_dict = {
                    'feature_name': feature_name,
                    'feature_type': FeatureType.DERIVED.value,
                    'description': metadata.get('description', ''),
                    'version': '1.0.0',
                    'created_at': datetime.now().isoformat(),
                    'updated_at': datetime.now().isoformat(),
                    'status': FeatureStatus.ACTIVE.value,
                    'ttl_seconds': self.config.get('default_ttl_seconds', 86400),
                    'statistics': json.dumps(metadata.get('statistics', {})),
                    'dependencies': json.dumps(metadata.get('dependencies', [])),
                    'validation_rules': json.dumps(metadata.get('validation_rules', {}))
                }
            
            # Insert or update
            self.connection.execute("""
                INSERT OR REPLACE INTO feature_metadata 
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                metadata_dict['feature_name'],
                metadata_dict['feature_type'],
                metadata_dict['description'],
                metadata_dict['version'],
                metadata_dict['created_at'],
                metadata_dict['updated_at'],
                metadata_dict['status'],
                metadata_dict['ttl_seconds'],
                metadata_dict['statistics'],
                metadata_dict['dependencies'],
                metadata_dict['validation_rules']
            ))
            
            self.connection.commit()
            
        except Exception as e:
            logger.error(f"Failed to update metadata for feature {feature_name}: {str(e)}")
            self.connection.rollback()
    
    def list_features(self, feature_type: Optional[FeatureType] = None) -> List[str]:
        """List all features in the store."""
        try:
            if feature_type:
                cursor = self.connection.execute("""
                    SELECT feature_name FROM feature_metadata WHERE feature_type = ?
                """, (feature_type.value,))
            else:
                cursor = self.connection.execute("""
                    SELECT feature_name FROM feature_metadata
                """)
            
            return [row['feature_name'] for row in cursor.fetchall()]
            
        except Exception as e:
            logger.error(f"Failed to list features: {str(e)}")
            return []
    
    def delete_feature(self, entity_id: str, feature_name: str):
        """Delete a feature for an entity."""
        try:
            self.connection.execute("""
                DELETE FROM features 
                WHERE entity_id = ? AND feature_name = ?
            """, (entity_id, feature_name))
            
            self.connection.commit()
            logger.debug(f"Deleted feature {feature_name} for {entity_id}")
            
        except Exception as e:
            logger.error(f"Failed to delete feature {feature_name} for {entity_id}: {str(e)}")
            self.connection.rollback()
    
    def delete_all_features(self, entity_id: str):
        """Delete all features for an entity."""
        try:
            self.connection.execute("""
                DELETE FROM features WHERE entity_id = ?
            """, (entity_id,))
            
            self.connection.commit()
            logger.info(f"Deleted all features for {entity_id}")
            
        except Exception as e:
            logger.error(f"Failed to delete all features for {entity_id}: {str(e)}")
            self.connection.rollback()
    
    def cleanup_expired(self):
        """Clean up expired features."""
        try:
            cursor = self.connection.execute("""
                DELETE FROM features 
                WHERE expires_at IS NOT NULL AND expires_at < CURRENT_TIMESTAMP
            """)
            
            deleted_count = cursor.rowcount
            self.connection.commit()
            
            if deleted_count > 0:
                logger.info(f"Cleaned up {deleted_count} expired features")
                
        except Exception as e:
            logger.error(f"Failed to cleanup expired features: {str(e)}")
            self.connection.rollback()
    
    def get_stats(self) -> Dict:
        """Get store statistics."""
        try:
            cursor = self.connection.cursor()
            
            # Count features
            cursor.execute("SELECT COUNT(*) as count FROM features")
            feature_count = cursor.fetchone()['count']
            
            # Count metadata
            cursor.execute("SELECT COUNT(*) as count FROM feature_metadata")
            metadata_count = cursor.fetchone()['count']
            
            # Count expired features
            cursor.execute("""
                SELECT COUNT(*) as count FROM features 
                WHERE expires_at < CURRENT_TIMESTAMP
            """)
            expired_count = cursor.fetchone()['count']
            
            # Database size
            import os
            db_size = os.path.getsize(self.db_path) if os.path.exists(self.db_path) else 0
            
            return {
                'total_features': feature_count,
                'total_metadata': metadata_count,
                'expired_features': expired_count,
                'database_size_mb': db_size / 1024 / 1024,
                'timestamp': datetime.now().isoformat()
            }
            
        except Exception as e:
            logger.error(f"Failed to get store stats: {str(e)}")
            return {}


class FeatureCatalog:
    """Manages feature catalog and metadata."""
    
    def __init__(self, feature_store: FeatureStore):
        self.feature_store = feature_store
        self.catalog = {}
        self._load_catalog()
    
    def _load_catalog(self):
        """Load feature catalog from store."""
        features = self.feature_store.list_features()
        
        for feature_name in features:
            metadata = self.feature_store.get_feature_metadata(feature_name)
            if metadata:
                self.catalog[feature_name] = metadata
    
    def register_feature(
        self,
        name: str,
        feature_type: FeatureType,
        description: str,
        version: str = "1.0.0",
        ttl_seconds: int = 86400,
        dependencies: List[str] = None,
        validation_rules: Dict = None
    ):
        """Register a new feature in the catalog."""
        metadata = FeatureMetadata(
            name=name,
            feature_type=feature_type,
            description=description,
            version=version,
            created_at=datetime.now(),
            updated_at=datetime.now(),
            status=FeatureStatus.ACTIVE,
            ttl_seconds=ttl_seconds,
            statistics={},
            dependencies=dependencies or [],
            validation_rules=validation_rules or {}
        )
        
        self.catalog[name] = metadata
        self._save_feature_metadata(metadata)
        
        logger.info(f"Registered feature: {name} ({feature_type.value})")
    
    def update_feature_statistics(self, feature_name: str, statistics: Dict):
        """Update statistics for a feature."""
        if feature_name not in self.catalog:
            logger.warning(f"Feature {feature_name} not found in catalog")
            return
        
        metadata = self.catalog[feature_name]
        metadata.statistics.update(statistics)
        metadata.updated_at = datetime.now()
        
        self._save_feature_metadata(metadata)
        logger.debug(f"Updated statistics for feature: {feature_name}")
    
    def deprecate_feature(self, feature_name: str, replacement: str = None):
        """Deprecate a feature."""
        if feature_name not in self.catalog:
            logger.warning(f"Feature {feature_name} not found in catalog")
            return
        
        metadata = self.catalog[feature_name]
        metadata.status = FeatureStatus.DEPRECATED
        metadata.updated_at = datetime.now()
        
        if replacement:
            metadata.description += f" [DEPRECATED - Use {replacement} instead]"
        
        self._save_feature_metadata(metadata)
        logger.info(f"Deprecated feature: {feature_name}")
    
    def get_feature_lineage(self, feature_name: str) -> Dict:
        """Get lineage/dependencies for a feature."""
        if feature_name not in self.catalog:
            return {}
        
        metadata = self.catalog[feature_name]
        lineage = {
            'feature': feature_name,
            'dependencies': metadata.dependencies,
            'dependent_features': self._get_dependent_features(feature_name),
            'version': metadata.version,
            'created_at': metadata.created_at.isoformat()
        }
        
        return lineage
    
    def _get_dependent_features(self, feature_name: str) -> List[str]:
        """Get features that depend on the given feature."""
        dependents = []
        
        for name, metadata in self.catalog.items():
            if feature_name in metadata.dependencies:
                dependents.append(name)
        
        return dependents
    
    def _save_feature_metadata(self, metadata: FeatureMetadata):
        """Save feature metadata to store."""
        self.feature_store.set_feature(
            entity_id='_metadata',
            feature_name=metadata.name,
            value=metadata.to_dict(),
            metadata={'description': 'feature metadata'}
        )
    
    def validate_feature(self, feature_name: str, value: Any) -> Tuple[bool, List[str]]:
        """Validate a feature value against its rules."""
        if feature_name not in self.catalog:
            return False, ["Feature not found in catalog"]
        
        metadata = self.catalog[feature_name]
        validation_rules = metadata.validation_rules
        errors = []
        
        # Type validation
        if 'type' in validation_rules:
            expected_type = validation_rules['type']
            if expected_type == 'numeric' and not isinstance(value, (int, float)):
                errors.append(f"Expected numeric type, got {type(value).__name__}")
            elif expected_type == 'categorical' and not isinstance(value, str):
                errors.append(f"Expected string type, got {type(value).__name__}")
        
        # Range validation
        if 'min' in validation_rules and isinstance(value, (int, float)):
            if value < validation_rules['min']:
                errors.append(f"Value {value} below minimum {validation_rules['min']}")
        
        if 'max' in validation_rules and isinstance(value, (int, float)):
            if value > validation_rules['max']:
                errors.append(f"Value {value} above maximum {validation_rules['max']}")
        
        # Allowed values validation
        if 'allowed_values' in validation_rules and isinstance(value, str):
            if value not in validation_rules['allowed_values']:
                errors.append(f"Value {value} not in allowed values")
        
        return len(errors) == 0, errors
    
    def generate_catalog_report(self) -> Dict:
        """Generate catalog report."""
        report = {
            'generated_at': datetime.now().isoformat(),
            'total_features': len(self.catalog),
            'features_by_type': {},
            'features_by_status': {},
            'recently_updated': [],
            'catalog_details': []
        }
        
        # Count by type and status
        for metadata in self.catalog.values():
            feature_type = metadata.feature_type.value
            status = metadata.status.value
            
            report['features_by_type'][feature_type] = report['features_by_type'].get(feature_type, 0) + 1
            report['features_by_status'][status] = report['features_by_status'].get(status, 0) + 1
        
        # Recently updated features (last 7 days)
        week_ago = datetime.now() - timedelta(days=7)
        recently_updated = [
            metadata.name for metadata in self.catalog.values()
            if metadata.updated_at > week_ago
        ]
        report['recently_updated'] = recently_updated
        
        # Catalog details
        for name, metadata in self.catalog.items():
            report['catalog_details'].append({
                'name': name,
                'type': metadata.feature_type.value,
                'description': metadata.description,
                'version': metadata.version,
                'status': metadata.status.value,
                'created_at': metadata.created_at.isoformat(),
                'updated_at': metadata.updated_at.isoformat(),
                'dependencies': metadata.dependencies
            })
        
        return report
    
    def export_catalog(self, format: str = 'json') -> str:
        """Export catalog in specified format."""
        report = self.generate_catalog_report()
        
        if format == 'json':
            return json.dumps(report, indent=2)
        elif format == 'csv':
            # Convert to DataFrame for CSV export
            import pandas as pd
            df = pd.DataFrame(report['catalog_details'])
            return df.to_csv(index=False)
        else:
            raise ValueError(f"Unsupported format: {format}")


# Factory function for creating feature stores
def create_feature_store(config: Dict) -> FeatureStore:
    """Create a feature store based on configuration."""
    store_type = config.get('type', 'redis').lower()
    
    if store_type == 'redis':
        return RedisFeatureStore(config)
    elif store_type == 'database':
        return DatabaseFeatureStore(config)
    else:
        raise ValueError(f"Unsupported feature store type: {store_type}")