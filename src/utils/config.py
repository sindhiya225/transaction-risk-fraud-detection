"""
Configuration management utilities.
"""
import os
import yaml
import json
import logging
import copy
from typing import Dict, List, Optional, Any, Union
from pathlib import Path
from dataclasses import dataclass, asdict, field
from enum import Enum
import dotenv

logger = logging.getLogger(__name__)


class ConfigSource(Enum):
    """Sources of configuration."""
    FILE = "file"
    ENVIRONMENT = "environment"
    DATABASE = "database"
    API = "api"
    DEFAULT = "default"


@dataclass
class ConfigMetadata:
    """Metadata for configuration."""
    source: ConfigSource
    loaded_at: str
    version: str
    checksum: str
    environment: str
    overrides: Dict[str, Any] = field(default_factory=dict)


class ConfigManager:
    """Manages configuration loading, validation, and access."""
    
    def __init__(self, config_dir: str = "configs", environment: str = None):
        self.config_dir = Path(config_dir)
        self.environment = environment or os.getenv("ENVIRONMENT", "development")
        self.configs: Dict[str, Any] = {}
        self.metadata: Dict[str, ConfigMetadata] = {}
        self.overrides: Dict[str, Any] = {}
        
        # Create config directory if it doesn't exist
        self.config_dir.mkdir(exist_ok=True)
        
        # Load environment variables
        self._load_environment()
        
        logger.info(f"Config Manager initialized for environment: {self.environment}")
    
    def _load_environment(self):
        """Load environment variables from .env file."""
        env_file = self.config_dir / ".env"
        if env_file.exists():
            dotenv.load_dotenv(env_file)
            logger.info(f"Loaded environment from {env_file}")
        
        # Also try project root .env
        root_env = Path.cwd() / ".env"
        if root_env.exists() and root_env != env_file:
            dotenv.load_dotenv(root_env)
            logger.info(f"Loaded environment from {root_env}")
    
    def load_config(self, config_name: str, required: bool = True) -> Dict:
        """Load configuration from file."""
        config_path = self._find_config_file(config_name)
        
        if not config_path and required:
            raise FileNotFoundError(f"Configuration file not found: {config_name}")
        elif not config_path:
            logger.warning(f"Configuration file not found: {config_name}, using empty config")
            self.configs[config_name] = {}
            return {}
        
        try:
            if config_path.suffix in ['.yaml', '.yml']:
                with open(config_path, 'r') as f:
                    config = yaml.safe_load(f)
            elif config_path.suffix == '.json':
                with open(config_path, 'r') as f:
                    config = json.load(f)
            else:
                raise ValueError(f"Unsupported config format: {config_path.suffix}")
            
            # Apply environment-specific overrides
            config = self._apply_environment_overrides(config, config_name)
            
            # Apply runtime overrides
            config = self._apply_runtime_overrides(config, config_name)
            
            # Interpolate environment variables
            config = self._interpolate_env_vars(config)
            
            # Store configuration
            self.configs[config_name] = config
            
            # Create metadata
            self.metadata[config_name] = ConfigMetadata(
                source=ConfigSource.FILE,
                loaded_at=self._current_timestamp(),
                version=config.get('version', '1.0.0'),
                checksum=self._calculate_checksum(config),
                environment=self.environment,
                overrides=self.overrides.get(config_name, {})
            )
            
            logger.info(f"Loaded configuration: {config_name} from {config_path}")
            return config
            
        except Exception as e:
            logger.error(f"Failed to load configuration {config_name}: {str(e)}")
            if required:
                raise
            return {}
    
    def _find_config_file(self, config_name: str) -> Optional[Path]:
        """Find configuration file with environment-specific variants."""
        # Check for environment-specific file first
        env_specific_name = f"{config_name}.{self.environment}"
        
        possible_paths = [
            self.config_dir / f"{env_specific_name}.yaml",
            self.config_dir / f"{env_specific_name}.yml",
            self.config_dir / f"{env_specific_name}.json",
            self.config_dir / f"{config_name}.yaml",
            self.config_dir / f"{config_name}.yml",
            self.config_dir / f"{config_name}.json",
            Path.cwd() / "configs" / f"{env_specific_name}.yaml",
            Path.cwd() / "configs" / f"{env_specific_name}.yml",
            Path.cwd() / "configs" / f"{env_specific_name}.json",
            Path.cwd() / "configs" / f"{config_name}.yaml",
            Path.cwd() / "configs" / f"{config_name}.yml",
            Path.cwd() / "configs" / f"{config_name}.json",
        ]
        
        for path in possible_paths:
            if path.exists():
                return path
        
        return None
    
    def _apply_environment_overrides(self, config: Dict, config_name: str) -> Dict:
        """Apply environment-specific overrides."""
        # Check for environment section in config
        if 'environments' in config and self.environment in config['environments']:
            env_config = config['environments'][self.environment]
            
            # Deep merge environment config with base config
            config = self._deep_merge(config, env_config)
            
            # Remove environments section after merging
            config.pop('environments', None)
        
        return config
    
    def _apply_runtime_overrides(self, config: Dict, config_name: str) -> Dict:
        """Apply runtime configuration overrides."""
        if config_name in self.overrides:
            config = self._deep_merge(config, self.overrides[config_name])
        
        return config
    
    def _interpolate_env_vars(self, config: Dict) -> Dict:
        """Interpolate environment variables in configuration."""
        if isinstance(config, dict):
            return {k: self._interpolate_env_vars(v) for k, v in config.items()}
        elif isinstance(config, list):
            return [self._interpolate_env_vars(v) for v in config]
        elif isinstance(config, str) and config.startswith("${") and config.endswith("}"):
            # Extract environment variable name
            env_var = config[2:-1]
            
            # Handle default values: ${VAR:-default}
            if ":-" in env_var:
                var_name, default_value = env_var.split(":-", 1)
                return os.getenv(var_name, default_value)
            else:
                value = os.getenv(env_var)
                if value is None:
                    logger.warning(f"Environment variable not found: {env_var}")
                return value
        else:
            return config
    
    def _deep_merge(self, base: Dict, override: Dict) -> Dict:
        """Deep merge two dictionaries."""
        result = copy.deepcopy(base)
        
        for key, value in override.items():
            if key in result and isinstance(result[key], dict) and isinstance(value, dict):
                result[key] = self._deep_merge(result[key], value)
            else:
                result[key] = value
        
        return result
    
    def _current_timestamp(self) -> str:
        """Get current timestamp in ISO format."""
        from datetime import datetime
        return datetime.now().isoformat()
    
    def _calculate_checksum(self, data: Any) -> str:
        """Calculate checksum for configuration data."""
        import hashlib
        import json
        
        data_str = json.dumps(data, sort_keys=True)
        return hashlib.md5(data_str.encode()).hexdigest()
    
    def get(self, config_name: str, key_path: str = None, default: Any = None) -> Any:
        """Get configuration value."""
        if config_name not in self.configs:
            self.load_config(config_name, required=False)
        
        config = self.configs.get(config_name, {})
        
        if key_path is None:
            return config
        
        # Navigate through nested keys
        keys = key_path.split('.')
        current = config
        
        for key in keys:
            if isinstance(current, dict) and key in current:
                current = current[key]
            else:
                return default
        
        return current
    
    def set_override(self, config_name: str, key_path: str, value: Any):
        """Set a runtime configuration override."""
        if config_name not in self.overrides:
            self.overrides[config_name] = {}
        
        # Create nested dictionary structure
        keys = key_path.split('.')
        current = self.overrides[config_name]
        
        for i, key in enumerate(keys[:-1]):
            if key not in current:
                current[key] = {}
            current = current[key]
        
        current[keys[-1]] = value
        
        # Reload config if already loaded
        if config_name in self.configs:
            logger.info(f"Override set for {config_name}.{key_path}, reloading config")
            self.load_config(config_name, required=False)
    
    def clear_overrides(self, config_name: str = None):
        """Clear runtime configuration overrides."""
        if config_name:
            if config_name in self.overrides:
                del self.overrides[config_name]
                logger.info(f"Cleared overrides for {config_name}")
        else:
            self.overrides.clear()
            logger.info("Cleared all overrides")
    
    def save_config(self, config_name: str, config: Dict, format: str = 'yaml'):
        """Save configuration to file."""
        # Add metadata
        config_with_meta = {
            'version': config.get('version', '1.0.0'),
            'environment': self.environment,
            'last_updated': self._current_timestamp(),
            **config
        }
        
        # Determine file path
        if format == 'yaml':
            file_path = self.config_dir / f"{config_name}.yaml"
        elif format == 'json':
            file_path = self.config_dir / f"{config_name}.json"
        else:
            raise ValueError(f"Unsupported format: {format}")
        
        try:
            with open(file_path, 'w') as f:
                if format == 'yaml':
                    yaml.dump(config_with_meta, f, default_flow_style=False)
                else:
                    json.dump(config_with_meta, f, indent=2)
            
            logger.info(f"Saved configuration to {file_path}")
            return file_path
            
        except Exception as e:
            logger.error(f"Failed to save configuration {config_name}: {str(e)}")
            raise
    
    def validate_config(self, config_name: str, schema: Dict = None) -> bool:
        """Validate configuration against schema."""
        config = self.get(config_name)
        
        if schema is None:
            # Use built-in schema if available
            schema = self._get_default_schema(config_name)
        
        if not schema:
            logger.warning(f"No schema available for {config_name}, skipping validation")
            return True
        
        try:
            # Simple validation - in production, use a schema validation library
            return self._validate_against_schema(config, schema)
        except Exception as e:
            logger.error(f"Configuration validation failed: {str(e)}")
            return False
    
    def _get_default_schema(self, config_name: str) -> Optional[Dict]:
        """Get default schema for configuration."""
        schemas = {
            'model_config': {
                'type': 'dict',
                'required': ['model', 'training'],
                'properties': {
                    'model': {'type': 'dict'},
                    'training': {'type': 'dict'},
                    'evaluation': {'type': 'dict', 'required': False}
                }
            },
            'api_config': {
                'type': 'dict',
                'required': ['server', 'security'],
                'properties': {
                    'server': {'type': 'dict'},
                    'security': {'type': 'dict'},
                    'database': {'type': 'dict', 'required': False}
                }
            }
        }
        
        return schemas.get(config_name)
    
    def _validate_against_schema(self, config: Dict, schema: Dict) -> bool:
        """Validate configuration against schema."""
        # This is a simplified validation
        # In production, use a proper schema validation library like jsonschema
        
        if schema.get('type') == 'dict':
            if not isinstance(config, dict):
                return False
            
            # Check required fields
            for field in schema.get('required', []):
                if field not in config:
                    logger.error(f"Missing required field: {field}")
                    return False
            
            # Check field types
            for field, field_schema in schema.get('properties', {}).items():
                if field in config:
                    field_type = field_schema.get('type')
                    if field_type == 'dict' and not isinstance(config[field], dict):
                        logger.error(f"Field {field} should be dict")
                        return False
                    elif field_type == 'list' and not isinstance(config[field], list):
                        logger.error(f"Field {field} should be list")
                        return False
                    elif field_type == 'str' and not isinstance(config[field], str):
                        logger.error(f"Field {field} should be string")
                        return False
                    elif field_type == 'int' and not isinstance(config[field], int):
                        logger.error(f"Field {field} should be integer")
                        return False
                    elif field_type == 'float' and not isinstance(config[field], (int, float)):
                        logger.error(f"Field {field} should be float")
                        return False
        
        return True
    
    def get_metadata(self, config_name: str) -> Optional[ConfigMetadata]:
        """Get metadata for a configuration."""
        return self.metadata.get(config_name)
    
    def list_configs(self) -> List[str]:
        """List all loaded configurations."""
        return list(self.configs.keys())
    
    def reload_all(self):
        """Reload all configurations."""
        logger.info("Reloading all configurations")
        config_names = list(self.configs.keys())
        self.configs.clear()
        self.metadata.clear()
        
        for config_name in config_names:
            self.load_config(config_name, required=False)


# Global configuration instance
_config_manager = None

def get_config_manager() -> ConfigManager:
    """Get or create global configuration manager."""
    global _config_manager
    if _config_manager is None:
        _config_manager = ConfigManager()
    return _config_manager

def load_config(config_name: str, required: bool = True) -> Dict:
    """Load configuration using global config manager."""
    return get_config_manager().load_config(config_name, required)

def get_config_value(config_name: str, key_path: str = None, default: Any = None) -> Any:
    """Get configuration value using global config manager."""
    return get_config_manager().get(config_name, key_path, default)

def save_config(config_name: str, config: Dict, format: str = 'yaml') -> Path:
    """Save configuration using global config manager."""
    return get_config_manager().save_config(config_name, config, format)

def update_config(config_name: str, updates: Dict):
    """Update configuration and save it."""
    config = load_config(config_name, required=False)
    config.update(updates)
    save_config(config_name, config)

def validate_config(config_name: str, schema: Dict = None) -> bool:
    """Validate configuration using global config manager."""
    return get_config_manager().validate_config(config_name, schema)