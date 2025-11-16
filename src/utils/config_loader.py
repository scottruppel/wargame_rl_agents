"""
Configuration Management System

This module provides a hierarchical configuration management system
that supports YAML files and environment variable overrides.

Author: Trident Island RL Team
Version: 1.0
Status: Phase 0 - Generic Infrastructure
"""

import yaml
import os
from typing import Any, Dict, Optional, Union, List
from pathlib import Path


class ConfigLoader:
    """
    Hierarchical configuration loader with environment variable support.
    
    Supports:
    - YAML configuration files
    - Environment variable overrides
    - Hierarchical configuration merging
    - Type validation and conversion
    """
    
    def __init__(self, config_dir: str = "configs"):
        """
        Initialize configuration loader.
        
        Args:
            config_dir: Directory containing configuration files
        """
        self.config_dir = Path(config_dir)
        self.config_dir.mkdir(exist_ok=True)
        self._config_cache = {}
    
    def load_config(self, config_name: str, 
                   env_overrides: bool = True) -> Dict[str, Any]:
        """
        Load configuration from file with optional environment overrides.
        
        Args:
            config_name: Name of configuration file (without .yaml extension)
            env_overrides: Whether to apply environment variable overrides
        
        Returns:
            config: Loaded configuration dictionary
        """
        config_path = self.config_dir / f"{config_name}.yaml"
        
        if not config_path.exists():
            raise FileNotFoundError(f"Configuration file not found: {config_path}")
        
        # Load base configuration
        with open(config_path, 'r') as f:
            config = yaml.safe_load(f)
        
        # Apply environment variable overrides
        if env_overrides:
            config = self._apply_env_overrides(config, config_name.upper())
        
        # Cache configuration
        self._config_cache[config_name] = config
        
        return config
    
    def _apply_env_overrides(self, config: Dict[str, Any], 
                           prefix: str) -> Dict[str, Any]:
        """
        Apply environment variable overrides to configuration.
        
        Args:
            config: Base configuration dictionary
            prefix: Environment variable prefix (e.g., 'TRAINING_')
        
        Returns:
            config: Configuration with environment overrides applied
        """
        for key, value in os.environ.items():
            if key.startswith(prefix):
                # Remove prefix and convert to nested key
                config_key = key[len(prefix):].lower()
                
                # Convert value to appropriate type
                typed_value = self._convert_env_value(value)
                
                # Set nested value
                self._set_nested_value(config, config_key, typed_value)
        
        return config
    
    def _convert_env_value(self, value: str) -> Union[str, int, float, bool]:
        """
        Convert environment variable string to appropriate type.
        
        Args:
            value: Environment variable value as string
        
        Returns:
            converted_value: Value converted to appropriate type
        """
        # Boolean conversion
        if value.lower() in ('true', 'false'):
            return value.lower() == 'true'
        
        # Numeric conversion
        try:
            if '.' in value:
                return float(value)
            else:
                return int(value)
        except ValueError:
            pass
        
        # String (default)
        return value
    
    def _set_nested_value(self, config: Dict[str, Any], 
                         key: str, value: Any) -> None:
        """
        Set nested configuration value using dot notation.
        
        Args:
            config: Configuration dictionary to modify
            key: Nested key (e.g., 'training.learning_rate')
            value: Value to set
        """
        keys = key.split('.')
        current = config
        
        for k in keys[:-1]:
            if k not in current:
                current[k] = {}
            current = current[k]
        
        current[keys[-1]] = value
    
    def get_config(self, config_name: str) -> Optional[Dict[str, Any]]:
        """
        Get cached configuration.
        
        Args:
            config_name: Name of configuration
        
        Returns:
            config: Cached configuration or None
        """
        return self._config_cache.get(config_name)
    
    def save_config(self, config: Dict[str, Any], 
                   config_name: str) -> None:
        """
        Save configuration to file.
        
        Args:
            config: Configuration dictionary to save
            config_name: Name of configuration file
        """
        config_path = self.config_dir / f"{config_name}.yaml"
        
        with open(config_path, 'w') as f:
            yaml.dump(config, f, default_flow_style=False, indent=2)
        
        # Update cache
        self._config_cache[config_name] = config
    
    def merge_configs(self, base_config: Dict[str, Any], 
                     override_config: Dict[str, Any]) -> Dict[str, Any]:
        """
        Merge two configurations with override taking precedence.
        
        Args:
            base_config: Base configuration
            override_config: Override configuration
        
        Returns:
            merged_config: Merged configuration
        """
        merged = base_config.copy()
        
        for key, value in override_config.items():
            if key in merged and isinstance(merged[key], dict) and isinstance(value, dict):
                merged[key] = self.merge_configs(merged[key], value)
            else:
                merged[key] = value
        
        return merged
    
    def validate_config(self, config: Dict[str, Any], 
                      required_keys: List[str]) -> bool:
        """
        Validate configuration has required keys.
        
        Args:
            config: Configuration to validate
            required_keys: List of required keys (supports dot notation)
        
        Returns:
            is_valid: Whether configuration is valid
        """
        for key in required_keys:
            if not self._has_nested_key(config, key):
                return False
        return True
    
    def _has_nested_key(self, config: Dict[str, Any], key: str) -> bool:
        """
        Check if nested key exists in configuration.
        
        Args:
            config: Configuration dictionary
            key: Nested key (e.g., 'training.learning_rate')
        
        Returns:
            has_key: Whether key exists
        """
        keys = key.split('.')
        current = config
        
        for k in keys:
            if not isinstance(current, dict) or k not in current:
                return False
            current = current[k]
        
        return True
    
    def get_nested_value(self, config: Dict[str, Any], 
                        key: str, default: Any = None) -> Any:
        """
        Get nested configuration value using dot notation.
        
        Args:
            config: Configuration dictionary
            key: Nested key (e.g., 'training.learning_rate')
            default: Default value if key not found
        
        Returns:
            value: Configuration value or default
        """
        keys = key.split('.')
        current = config
        
        for k in keys:
            if not isinstance(current, dict) or k not in current:
                return default
            current = current[k]
        
        return current


def create_base_config() -> Dict[str, Any]:
    """
    Create base configuration template.
    
    Returns:
        config: Base configuration dictionary
    """
    return {
        'environment': {
            'name': 'CartPole-v1',
            'max_episode_steps': 500,
            'render_mode': None
        },
        'training': {
            'total_timesteps': 100000,
            'learning_rate': 3e-4,
            'batch_size': 64,
            'n_epochs': 10,
            'gamma': 0.99,
            'gae_lambda': 0.95,
            'clip_ratio': 0.2,
            'value_loss_coef': 0.5,
            'entropy_coef': 0.01,
            'max_grad_norm': 0.5
        },
        'agent': {
            'type': 'random',
            'hidden_sizes': [64, 64],
            'activation': 'tanh'
        },
        'logging': {
            'log_interval': 10,
            'save_interval': 100,
            'eval_interval': 50,
            'log_dir': 'logs'
        },
        'device': {
            'use_gpu': True,
            'gpu_id': 0
        }
    }
