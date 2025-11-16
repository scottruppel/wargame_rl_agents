"""
Utility Functions for Remote W4A Training

This module provides utility functions for preprocessing, logging,
checkpointing, and other common tasks in remote W4A training.

Author: Trident Island RL Team
Version: 1.0
Status: Phase 0 - Generic Infrastructure
"""

import torch
import numpy as np
import logging
import json
import yaml
import time
import psutil
import os
from typing import Any, Dict, List, Optional, Tuple, Union
from pathlib import Path
from collections import defaultdict, deque
import threading
from datetime import datetime


def setup_logging(log_level: str = "INFO", log_file: Optional[str] = None) -> logging.Logger:
    """
    Setup basic logging configuration.
    
    Args:
        log_level: Logging level
        log_file: Optional log file path
    
    Returns:
        logger: Configured logger
    """
    # Create formatters
    formatter = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    
    # Setup handlers
    handlers = [logging.StreamHandler()]
    
    if log_file:
        handlers.append(logging.FileHandler(log_file))
    
    # Configure logging
    logging.basicConfig(
        level=getattr(logging, log_level.upper()),
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=handlers
    )
    
    return logging.getLogger(__name__)


def load_config(config_path: str) -> Dict[str, Any]:
    """
    Load configuration from YAML file.
    
    Args:
        config_path: Path to configuration file
    
    Returns:
        config: Loaded configuration dictionary
    """
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config


def save_config(config: Dict[str, Any], config_path: str) -> None:
    """
    Save configuration to YAML file.
    
    Args:
        config: Configuration dictionary
        config_path: Path to save configuration
    """
    with open(config_path, 'w') as f:
        yaml.dump(config, f, default_flow_style=False, indent=2)


def get_device_info() -> Dict[str, Any]:
    """
    Get device information for logging.
    
    Returns:
        device_info: Dictionary containing device information
    """
    device_info = {
        "cuda_available": torch.cuda.is_available(),
        "cuda_device_count": torch.cuda.device_count(),
        "current_device": torch.cuda.current_device() if torch.cuda.is_available() else None,
        "device_name": torch.cuda.get_device_name() if torch.cuda.is_available() else None,
        "memory_allocated": torch.cuda.memory_allocated() if torch.cuda.is_available() else 0,
        "memory_reserved": torch.cuda.memory_reserved() if torch.cuda.is_available() else 0
    }
    
    return device_info


def format_time(seconds: float) -> str:
    """
    Format time in seconds to human-readable string.
    
    Args:
        seconds: Time in seconds
    
    Returns:
        formatted_time: Human-readable time string
    """
    if seconds < 60:
        return f"{seconds:.1f}s"
    elif seconds < 3600:
        minutes = seconds / 60
        return f"{minutes:.1f}m"
    else:
        hours = seconds / 3600
        return f"{hours:.1f}h"


def preprocess_observation(obs: Union[Dict[str, Any], np.ndarray], 
                          agent_name: Optional[str] = None) -> np.ndarray:
    """
    Preprocess observation for agent.
    
    Args:
        obs: Raw observation
        agent_name: Agent name (for multi-agent)
    
    Returns:
        processed_obs: Preprocessed observation
    """
    if isinstance(obs, dict):
        if agent_name:
            obs = obs.get(agent_name, obs)
        else:
            # Use first agent's observation
            obs = next(iter(obs.values()))
    
    if isinstance(obs, np.ndarray):
        return obs.astype(np.float32)
    else:
        return np.array(obs, dtype=np.float32)


def preprocess_action(action: Any, action_space_type: str = "discrete") -> Any:
    """
    Preprocess action for environment.
    
    Args:
        action: Raw action
        action_space_type: Type of action space
    
    Returns:
        processed_action: Preprocessed action
    """
    if action_space_type == "discrete":
        return int(action)
    elif action_space_type == "continuous":
        return np.array(action, dtype=np.float32)
    else:
        return action


def calculate_episode_metrics(rewards: List[float], 
                             lengths: List[int]) -> Dict[str, float]:
    """
    Calculate episode metrics.
    
    Args:
        rewards: List of episode rewards
        lengths: List of episode lengths
    
    Returns:
        metrics: Dictionary of calculated metrics
    """
    if not rewards or not lengths:
        return {}
    
    return {
        "avg_reward": np.mean(rewards),
        "std_reward": np.std(rewards),
        "min_reward": np.min(rewards),
        "max_reward": np.max(rewards),
        "avg_length": np.mean(lengths),
        "std_length": np.std(lengths),
        "min_length": np.min(lengths),
        "max_length": np.max(lengths)
    }


def save_checkpoint(checkpoint_data: Dict[str, Any], 
                   checkpoint_path: str) -> None:
    """
    Save training checkpoint.
    
    Args:
        checkpoint_data: Dictionary containing checkpoint data
        checkpoint_path: Path to save checkpoint
    """
    # Add metadata
    checkpoint_data["metadata"] = {
        "timestamp": datetime.now().isoformat(),
        "pytorch_version": torch.__version__,
        "numpy_version": np.__version__
    }
    
    # Save checkpoint
    torch.save(checkpoint_data, checkpoint_path)


def load_checkpoint(checkpoint_path: str) -> Dict[str, Any]:
    """
    Load training checkpoint.
    
    Args:
        checkpoint_path: Path to checkpoint file
    
    Returns:
        checkpoint_data: Loaded checkpoint data
    """
    return torch.load(checkpoint_path, map_location='cpu')


def get_system_info() -> Dict[str, Any]:
    """
    Get system information.
    
    Returns:
        system_info: Dictionary containing system information
    """
    return {
        "cpu_count": psutil.cpu_count(),
        "cpu_percent": psutil.cpu_percent(),
        "memory_total": psutil.virtual_memory().total,
        "memory_available": psutil.virtual_memory().available,
        "memory_percent": psutil.virtual_memory().percent,
        "disk_usage": psutil.disk_usage('/').percent,
        "python_version": f"{psutil.sys.version_info.major}.{psutil.sys.version_info.minor}.{psutil.sys.version_info.micro}",
        "pytorch_version": torch.__version__,
        "numpy_version": np.__version__
    }


def create_experiment_dir(base_dir: str, experiment_name: str) -> Path:
    """
    Create experiment directory.
    
    Args:
        base_dir: Base directory for experiments
        experiment_name: Name of the experiment
    
    Returns:
        experiment_dir: Path to experiment directory
    """
    experiment_dir = Path(base_dir) / experiment_name
    experiment_dir.mkdir(parents=True, exist_ok=True)
    
    # Create subdirectories
    (experiment_dir / "checkpoints").mkdir(exist_ok=True)
    (experiment_dir / "logs").mkdir(exist_ok=True)
    (experiment_dir / "models").mkdir(exist_ok=True)
    
    return experiment_dir


def log_training_progress(episode: int,
                         rewards: Dict[str, float],
                         lengths: Dict[str, int],
                         metrics: Optional[Dict[str, float]] = None,
                         logger: Optional[logging.Logger] = None) -> None:
    """
    Log training progress.
    
    Args:
        episode: Episode number
        rewards: Rewards for each agent
        lengths: Episode lengths for each agent
        metrics: Additional metrics
        logger: Logger instance
    """
    if logger is None:
        logger = logging.getLogger(__name__)
    
    # Calculate totals
    total_reward = sum(rewards.values())
    avg_length = np.mean(list(lengths.values()))
    
    # Log episode summary
    logger.info(f"Episode {episode}: Total Reward: {total_reward:.2f}, Avg Length: {avg_length:.2f}")
    
    # Log individual agent rewards
    for agent_name, reward in rewards.items():
        logger.info(f"  {agent_name}: {reward:.2f}")
    
    # Log additional metrics
    if metrics:
        for name, value in metrics.items():
            logger.info(f"  {name}: {value:.4f}")


def validate_config(config: Dict[str, Any]) -> List[str]:
    """
    Validate configuration dictionary.
    
    Args:
        config: Configuration to validate
    
    Returns:
        errors: List of validation errors
    """
    errors = []
    
    # Required fields
    required_fields = ["environment", "training", "agent"]
    for field in required_fields:
        if field not in config:
            errors.append(f"Missing required field: {field}")
    
    # Environment validation
    if "environment" in config:
        env_config = config["environment"]
        if "server_url" not in env_config:
            errors.append("Missing environment.server_url")
        if "faction" not in env_config:
            errors.append("Missing environment.faction")
    
    # Training validation
    if "training" in config:
        train_config = config["training"]
        if "total_timesteps" not in train_config:
            errors.append("Missing training.total_timesteps")
        if "learning_rate" not in train_config:
            errors.append("Missing training.learning_rate")
    
    # Agent validation
    if "agent" in config:
        agent_config = config["agent"]
        if "default" not in agent_config:
            errors.append("Missing agent.default configuration")
    
    return errors


def setup_experiment(experiment_name: str, 
                    base_dir: str = "experiments",
                    config: Optional[Dict[str, Any]] = None) -> Tuple[Path, logging.Logger]:
    """
    Setup experiment directory and logging.
    
    Args:
        experiment_name: Name of the experiment
        base_dir: Base directory for experiments
        config: Optional configuration
    
    Returns:
        experiment_dir: Path to experiment directory
        logger: Configured logger
    """
    # Create experiment directory
    experiment_dir = create_experiment_dir(base_dir, experiment_name)
    
    # Setup logging
    log_file = experiment_dir / "training.log"
    logger = setup_logging(log_file=str(log_file))
    
    # Save configuration
    if config:
        config_path = experiment_dir / "config.yaml"
        save_config(config, str(config_path))
        logger.info(f"Saved configuration to: {config_path}")
    
    # Log system info
    system_info = get_system_info()
    logger.info(f"System info: {system_info}")
    
    return experiment_dir, logger


# Example usage
if __name__ == "__main__":
    # Setup experiment
    experiment_dir, logger = setup_experiment("test_experiment")
    
    # Log some info
    logger.info("Test experiment started")
    
    # Get system info
    system_info = get_system_info()
    logger.info(f"System info: {system_info}")
    
    # Create a simple config
    config = {
        "environment": {
            "server_url": "http://172.30.231.157:8000",
            "faction": "legacy"
        },
        "training": {
            "total_timesteps": 100000,
            "learning_rate": 3e-4
        },
        "agent": {
            "default": {
                "hidden_sizes": [128, 128],
                "activation": "tanh"
            }
        }
    }
    
    # Validate config
    errors = validate_config(config)
    if errors:
        logger.error(f"Config validation errors: {errors}")
    else:
        logger.info("Config validation passed")
    
    logger.info("Test completed")


