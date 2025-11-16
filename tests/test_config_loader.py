"""
Unit tests for configuration management.

Author: Trident Island RL Team
Version: 1.0
Status: Phase 0 - Generic Infrastructure
"""

import pytest
import tempfile
import os
from pathlib import Path
from unittest.mock import patch, mock_open

from src.utils.config_loader import ConfigLoader, create_base_config


class TestConfigLoader:
    """Test configuration loader functionality."""
    
    def test_config_loader_initialization(self):
        """Test ConfigLoader initialization."""
        with tempfile.TemporaryDirectory() as temp_dir:
            loader = ConfigLoader(config_dir=temp_dir)
            
            assert loader.config_dir == Path(temp_dir)
            assert loader.config_dir.exists()
    
    def test_create_base_config(self):
        """Test base configuration creation."""
        config = create_base_config()
        
        assert isinstance(config, dict)
        assert 'environment' in config
        assert 'training' in config
        assert 'agent' in config
        assert 'logging' in config
        assert 'device' in config
        
        # Check specific values
        assert config['environment']['name'] == 'CartPole-v1'
        assert config['training']['learning_rate'] == 3e-4
        assert config['agent']['type'] == 'random'
    
    def test_save_and_load_config(self):
        """Test saving and loading configuration."""
        with tempfile.TemporaryDirectory() as temp_dir:
            loader = ConfigLoader(config_dir=temp_dir)
            config = create_base_config()
            
            # Save configuration
            loader.save_config(config, 'test_config')
            
            # Check file exists
            config_file = Path(temp_dir) / 'test_config.yaml'
            assert config_file.exists()
            
            # Load configuration
            loaded_config = loader.load_config('test_config')
            
            assert loaded_config == config
    
    def test_config_validation(self):
        """Test configuration validation."""
        with tempfile.TemporaryDirectory() as temp_dir:
            loader = ConfigLoader(config_dir=temp_dir)
            config = create_base_config()
            
            # Test valid configuration
            required_keys = ['environment.name', 'training.learning_rate', 'agent.type']
            assert loader.validate_config(config, required_keys)
            
            # Test invalid configuration
            invalid_config = {'environment': {}}
            assert not loader.validate_config(invalid_config, required_keys)
    
    def test_nested_value_access(self):
        """Test nested value access."""
        with tempfile.TemporaryDirectory() as temp_dir:
            loader = ConfigLoader(config_dir=temp_dir)
            config = create_base_config()
            
            # Test existing nested value
            lr = loader.get_nested_value(config, 'training.learning_rate')
            assert lr == 3e-4
            
            # Test non-existing nested value
            default_value = loader.get_nested_value(config, 'non.existing.key', 'default')
            assert default_value == 'default'
    
    def test_merge_configs(self):
        """Test configuration merging."""
        with tempfile.TemporaryDirectory() as temp_dir:
            loader = ConfigLoader(config_dir=temp_dir)
            
            base_config = {
                'training': {
                    'learning_rate': 3e-4,
                    'batch_size': 64
                },
                'agent': {
                    'type': 'random'
                }
            }
            
            override_config = {
                'training': {
                    'learning_rate': 1e-3
                },
                'logging': {
                    'log_interval': 10
                }
            }
            
            merged = loader.merge_configs(base_config, override_config)
            
            # Check overridden values
            assert merged['training']['learning_rate'] == 1e-3
            assert merged['training']['batch_size'] == 64  # Should remain unchanged
            
            # Check new values
            assert merged['logging']['log_interval'] == 10
            
            # Check unchanged values
            assert merged['agent']['type'] == 'random'
    
    @patch.dict(os.environ, {'TRAINING_LEARNING_RATE': '1e-3', 'AGENT_TYPE': 'ppo'})
    def test_environment_variable_overrides(self):
        """Test environment variable overrides."""
        with tempfile.TemporaryDirectory() as temp_dir:
            loader = ConfigLoader(config_dir=temp_dir)
            config = create_base_config()
            
            # Save base config
            loader.save_config(config, 'test_config')
            
            # Load with environment overrides
            loaded_config = loader.load_config('test_config', env_overrides=True)
            
            # Check overridden values
            assert loaded_config['training']['learning_rate'] == 1e-3
            assert loaded_config['agent']['type'] == 'ppo'
    
    def test_environment_variable_type_conversion(self):
        """Test environment variable type conversion."""
        with tempfile.TemporaryDirectory() as temp_dir:
            loader = ConfigLoader(config_dir=temp_dir)
            
            # Test boolean conversion
            assert loader._convert_env_value('true') == True
            assert loader._convert_env_value('false') == False
            
            # Test integer conversion
            assert loader._convert_env_value('42') == 42
            
            # Test float conversion
            assert loader._convert_env_value('3.14') == 3.14
            
            # Test string (default)
            assert loader._convert_env_value('hello') == 'hello'
    
    def test_nested_value_setting(self):
        """Test setting nested configuration values."""
        with tempfile.TemporaryDirectory() as temp_dir:
            loader = ConfigLoader(config_dir=temp_dir)
            config = {}
            
            # Set nested values
            loader._set_nested_value(config, 'training.learning_rate', 1e-3)
            loader._set_nested_value(config, 'agent.type', 'ppo')
            loader._set_nested_value(config, 'logging.log_interval', 10)
            
            # Check values
            assert config['training']['learning_rate'] == 1e-3
            assert config['agent']['type'] == 'ppo'
            assert config['logging']['log_interval'] == 10
    
    def test_config_caching(self):
        """Test configuration caching."""
        with tempfile.TemporaryDirectory() as temp_dir:
            loader = ConfigLoader(config_dir=temp_dir)
            config = create_base_config()
            
            # Save and load config
            loader.save_config(config, 'test_config')
            loaded_config = loader.load_config('test_config')
            
            # Check caching
            cached_config = loader.get_config('test_config')
            assert cached_config == loaded_config
    
    def test_missing_config_file(self):
        """Test handling of missing configuration file."""
        with tempfile.TemporaryDirectory() as temp_dir:
            loader = ConfigLoader(config_dir=temp_dir)
            
            with pytest.raises(FileNotFoundError):
                loader.load_config('nonexistent_config')
    
    def test_config_loader_with_existing_directory(self):
        """Test ConfigLoader with existing directory."""
        with tempfile.TemporaryDirectory() as temp_dir:
            # Create directory first
            config_dir = Path(temp_dir) / 'configs'
            config_dir.mkdir()
            
            loader = ConfigLoader(config_dir=str(config_dir))
            assert loader.config_dir == config_dir
            assert loader.config_dir.exists()


if __name__ == '__main__':
    pytest.main([__file__])





