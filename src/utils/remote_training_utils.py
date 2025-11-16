"""
Remote Training Utilities

This module provides utility functions for remote W4A training including
preprocessing, logging, checkpointing, and monitoring.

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

from src.utils.gpu_monitor import GPUMonitor


class RemoteTrainingLogger:
    """
    Comprehensive logging system for remote training.
    
    This logger handles multiple output formats including console, file,
    TensorBoard, and Weights & Biases integration.
    """
    
    def __init__(self, 
                 log_dir: str = "logs",
                 experiment_name: str = "remote_training",
                 use_tensorboard: bool = True,
                 use_wandb: bool = False,
                 wandb_project: str = "w4a-remote-training",
                 wandb_entity: Optional[str] = None,
                 wandb_mode: str = "online"):
        """
        Initialize remote training logger.
        
        Args:
            log_dir: Directory for log files
            experiment_name: Name of the experiment
            use_tensorboard: Whether to use TensorBoard
            use_wandb: Whether to use Weights & Biases
            wandb_project: W&B project name
            wandb_entity: W&B entity name
        """
        self.log_dir = Path(log_dir)
        self.experiment_name = experiment_name
        self.use_tensorboard = use_tensorboard
        self.use_wandb = use_wandb
        
        # Create log directory
        self.log_dir.mkdir(parents=True, exist_ok=True)
        
        # Setup logging
        self.setup_logging()
        
        # Setup TensorBoard
        if use_tensorboard:
            self.setup_tensorboard()
        
        # Setup Weights & Biases
        if use_wandb:
            self.setup_wandb(wandb_project, wandb_entity, wandb_mode)
        
        # Metrics storage
        self.metrics = defaultdict(list)
        self.episode_metrics = defaultdict(list)
        self.step_metrics = defaultdict(list)
        
        # Thread safety
        self._lock = threading.Lock()
    
    def setup_logging(self) -> None:
        """Setup file and console logging."""
        # Create formatters
        formatter = logging.Formatter(
            '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
        )
        
        # Setup file handler
        log_file = self.log_dir / f"{self.experiment_name}.log"
        file_handler = logging.FileHandler(log_file)
        file_handler.setFormatter(formatter)
        file_handler.setLevel(logging.INFO)
        
        # Setup console handler
        console_handler = logging.StreamHandler()
        console_handler.setFormatter(formatter)
        console_handler.setLevel(logging.INFO)
        
        # Setup logger
        self.logger = logging.getLogger(self.experiment_name)
        self.logger.setLevel(logging.INFO)
        self.logger.addHandler(file_handler)
        self.logger.addHandler(console_handler)
        
        # Prevent duplicate logs
        self.logger.propagate = False
    
    def setup_tensorboard(self) -> None:
        """Setup TensorBoard logging."""
        try:
            from torch.utils.tensorboard import SummaryWriter
            self.tb_writer = SummaryWriter(log_dir=str(self.log_dir / "tensorboard"))
            self.logger.info("TensorBoard logging enabled")
        except ImportError:
            self.logger.warning("TensorBoard not available, disabling")
            self.use_tensorboard = False
            self.tb_writer = None
    
    def setup_wandb(self, project: str, entity: Optional[str] = None, mode: str = "online") -> None:
        """Setup Weights & Biases logging."""
        try:
            import wandb
            wandb.init(
                project=project,
                entity=entity,
                name=self.experiment_name,
                mode=mode,  # "online", "offline", or "disabled"
                config={}
            )
            self.wandb = wandb
            self.logger.info(f"Weights & Biases logging enabled (mode: {mode})")
        except ImportError:
            self.logger.warning("Weights & Biases not available, disabling")
            self.use_wandb = False
            self.wandb = None
    
    def log_metric(self, 
                   name: str, 
                   value: float, 
                   step: Optional[int] = None,
                   category: str = "training") -> None:
        """
        Log a metric value.
        
        Args:
            name: Metric name
            value: Metric value
            step: Step number (optional)
            category: Metric category (training, evaluation, etc.)
        """
        with self._lock:
            # Store metric
            self.metrics[name].append(value)
            
            # Log to console
            self.logger.info(f"{category.upper()} - {name}: {value:.4f}")
            
            # Log to TensorBoard
            if self.use_tensorboard and self.tb_writer:
                self.tb_writer.add_scalar(f"{category}/{name}", value, step or len(self.metrics[name]))
            
            # Log to Weights & Biases
            if self.use_wandb and self.wandb:
                self.wandb.log({f"{category}/{name}": value}, step=step)
    
    def log_metrics(self, 
                    metrics: Dict[str, float], 
                    step: Optional[int] = None,
                    category: str = "training") -> None:
        """
        Log multiple metrics at once.
        
        Args:
            metrics: Dictionary of metric names and values
            step: Step number (optional)
            category: Metric category
        """
        for name, value in metrics.items():
            self.log_metric(name, value, step, category)
    
    def log_episode(self, 
                    episode: int,
                    rewards: Dict[str, float],
                    lengths: Dict[str, int],
                    metrics: Optional[Dict[str, float]] = None) -> None:
        """
        Log episode information.
        
        Args:
            episode: Episode number
            rewards: Rewards for each agent
            lengths: Episode lengths for each agent
            metrics: Additional episode metrics
        """
        with self._lock:
            # Store episode data
            self.episode_metrics["episode"].append(episode)
            for agent_name, reward in rewards.items():
                self.episode_metrics[f"{agent_name}_reward"].append(reward)
            for agent_name, length in lengths.items():
                self.episode_metrics[f"{agent_name}_length"].append(length)
            
            # Log episode summary
            total_reward = sum(rewards.values())
            avg_length = np.mean(list(lengths.values()))
            
            self.logger.info(
                f"Episode {episode}: Total Reward: {total_reward:.2f}, "
                f"Avg Length: {avg_length:.2f}"
            )
            
            # Log individual agent rewards
            for agent_name, reward in rewards.items():
                self.logger.info(f"  {agent_name}: {reward:.2f}")
            
            # Log additional metrics
            if metrics:
                for name, value in metrics.items():
                    self.logger.info(f"  {name}: {value:.4f}")
            
            # Log to TensorBoard
            if self.use_tensorboard and self.tb_writer:
                self.tb_writer.add_scalar("episode/total_reward", total_reward, episode)
                self.tb_writer.add_scalar("episode/avg_length", avg_length, episode)
                for agent_name, reward in rewards.items():
                    self.tb_writer.add_scalar(f"episode/{agent_name}_reward", reward, episode)
            
            # Log to Weights & Biases
            if self.use_wandb and self.wandb:
                log_dict = {
                    "episode/total_reward": total_reward,
                    "episode/avg_length": avg_length
                }
                for agent_name, reward in rewards.items():
                    log_dict[f"episode/{agent_name}_reward"] = reward
                if metrics:
                    for name, value in metrics.items():
                        log_dict[f"episode/{name}"] = value
                self.wandb.log(log_dict, step=episode)
    
    def log_system_info(self, 
                        gpu_monitor: Optional[GPUMonitor] = None,
                        memory_usage: Optional[float] = None) -> None:
        """
        Log system information.
        
        Args:
            gpu_monitor: GPU monitor instance
            memory_usage: Current memory usage
        """
        # CPU information
        cpu_percent = psutil.cpu_percent()
        memory_percent = psutil.virtual_memory().percent
        
        self.logger.info(f"System - CPU: {cpu_percent:.1f}%, Memory: {memory_percent:.1f}%")
        
        # GPU information
        if gpu_monitor:
            gpu_info = gpu_monitor.get_gpu_info()
            if gpu_info:
                self.logger.info(
                    f"GPU - Usage: {gpu_info.get('gpu_util', 0):.1f}%, "
                    f"Memory: {gpu_info.get('memory_used', 0):.1f}MB/"
                    f"{gpu_info.get('memory_total', 0):.1f}MB"
                )
        
        # Memory usage
        if memory_usage is not None:
            self.logger.info(f"Training Memory: {memory_usage:.1f}MB")
    
    def save_metrics(self, filename: Optional[str] = None) -> None:
        """
        Save metrics to file.
        
        Args:
            filename: Optional filename (defaults to timestamp)
        """
        if filename is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"metrics_{timestamp}.json"
        
        metrics_file = self.log_dir / filename
        
        with self._lock:
            metrics_data = {
                "experiment_name": self.experiment_name,
                "timestamp": datetime.now().isoformat(),
                "metrics": dict(self.metrics),
                "episode_metrics": dict(self.episode_metrics),
                "step_metrics": dict(self.step_metrics)
            }
            
            with open(metrics_file, 'w') as f:
                json.dump(metrics_data, f, indent=2)
            
            self.logger.info(f"Metrics saved to: {metrics_file}")
    
    def close(self) -> None:
        """Close logger and cleanup resources."""
        if self.use_tensorboard and self.tb_writer:
            self.tb_writer.close()
        
        if self.use_wandb and self.wandb:
            self.wandb.finish()
        
        self.logger.info("Logger closed")


class RemoteTrainingCheckpointer:
    """
    Checkpointing system for remote training.
    
    This class handles saving and loading of training checkpoints including
    model states, optimizer states, and training metrics.
    """
    
    def __init__(self, 
                 checkpoint_dir: str = "logs/checkpoints",
                 max_checkpoints: int = 10,
                 save_best: bool = True,
                 save_last: bool = True):
        """
        Initialize checkpointer.
        
        Args:
            checkpoint_dir: Directory for checkpoints
            max_checkpoints: Maximum number of checkpoints to keep
            save_best: Whether to save best model
            save_last: Whether to save last model
        """
        self.checkpoint_dir = Path(checkpoint_dir)
        self.max_checkpoints = max_checkpoints
        self.save_best = save_best
        self.save_last = save_last
        
        # Create checkpoint directory
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        
        # Track best metrics
        self.best_metrics = {}
        self.checkpoint_history = []
        
        # Thread safety
        self._lock = threading.Lock()
    
    def save_checkpoint(self, 
                       checkpoint_data: Dict[str, Any],
                       episode: int,
                       is_best: bool = False,
                       filename: Optional[str] = None) -> str:
        """
        Save training checkpoint.
        
        Args:
            checkpoint_data: Dictionary containing checkpoint data
            episode: Episode number
            is_best: Whether this is the best checkpoint
            filename: Optional filename (defaults to episode-based name)
        
        Returns:
            checkpoint_path: Path to saved checkpoint
        """
        with self._lock:
            # Generate filename
            if filename is None:
                if is_best:
                    filename = f"best_checkpoint_episode_{episode}.pt"
                else:
                    filename = f"checkpoint_episode_{episode}.pt"
            
            checkpoint_path = self.checkpoint_dir / filename
            
            # Add metadata
            checkpoint_data["metadata"] = {
                "episode": episode,
                "timestamp": datetime.now().isoformat(),
                "is_best": is_best
            }
            
            # Save checkpoint
            torch.save(checkpoint_data, checkpoint_path)
            
            # Update history
            self.checkpoint_history.append({
                "path": str(checkpoint_path),
                "episode": episode,
                "is_best": is_best,
                "timestamp": datetime.now().isoformat()
            })
            
            # Cleanup old checkpoints
            self._cleanup_checkpoints()
            
            return str(checkpoint_path)
    
    def load_checkpoint(self, checkpoint_path: str) -> Dict[str, Any]:
        """
        Load training checkpoint.
        
        Args:
            checkpoint_path: Path to checkpoint file
        
        Returns:
            checkpoint_data: Loaded checkpoint data
        """
        checkpoint_data = torch.load(checkpoint_path, map_location='cpu')
        return checkpoint_data
    
    def get_latest_checkpoint(self) -> Optional[str]:
        """Get path to latest checkpoint."""
        if not self.checkpoint_history:
            return None
        
        latest = max(self.checkpoint_history, key=lambda x: x["episode"])
        return latest["path"]
    
    def get_best_checkpoint(self) -> Optional[str]:
        """Get path to best checkpoint."""
        best_checkpoints = [c for c in self.checkpoint_history if c["is_best"]]
        if not best_checkpoints:
            return None
        
        best = max(best_checkpoints, key=lambda x: x["episode"])
        return best["path"]
    
    def _cleanup_checkpoints(self) -> None:
        """Remove old checkpoints to stay within limit."""
        if len(self.checkpoint_history) <= self.max_checkpoints:
            return
        
        # Sort by episode number
        sorted_checkpoints = sorted(self.checkpoint_history, key=lambda x: x["episode"])
        
        # Remove oldest checkpoints (but keep best and last)
        to_remove = []
        for checkpoint in sorted_checkpoints[:-self.max_checkpoints]:
            if not checkpoint["is_best"] and checkpoint != sorted_checkpoints[-1]:
                to_remove.append(checkpoint)
        
        # Remove files
        for checkpoint in to_remove:
            try:
                os.remove(checkpoint["path"])
                self.checkpoint_history.remove(checkpoint)
            except OSError:
                pass  # File might already be removed


class RemoteTrainingMonitor:
    """
    Monitoring system for remote training.
    
    This class provides comprehensive monitoring of training progress,
    system resources, and performance metrics.
    """
    
    def __init__(self, 
                 log_interval: int = 100,
                 gpu_monitoring: bool = True,
                 memory_monitoring: bool = True):
        """
        Initialize training monitor.
        
        Args:
            log_interval: Interval for logging metrics
            gpu_monitoring: Whether to monitor GPU usage
            memory_monitoring: Whether to monitor memory usage
        """
        self.log_interval = log_interval
        self.gpu_monitoring = gpu_monitoring
        self.memory_monitoring = memory_monitoring
        
        # Monitoring state
        self.start_time = time.time()
        self.last_log_time = time.time()
        self.step_count = 0
        self.episode_count = 0
        
        # Performance metrics
        self.step_times = deque(maxlen=1000)
        self.episode_times = deque(maxlen=100)
        self.reward_history = deque(maxlen=1000)
        
        # System monitoring
        self.gpu_monitor = None
        if gpu_monitoring and torch.cuda.is_available():
            self.gpu_monitor = GPUMonitor()
        
        # Thread safety
        self._lock = threading.Lock()
    
    def start_step(self) -> None:
        """Start timing a step."""
        self.step_start_time = time.time()
    
    def end_step(self, reward: float = 0.0) -> None:
        """End timing a step."""
        step_time = time.time() - self.step_start_time
        
        with self._lock:
            self.step_times.append(step_time)
            self.reward_history.append(reward)
            self.step_count += 1
            
            # Log metrics if interval reached
            if self.step_count % self.log_interval == 0:
                self._log_metrics()
    
    def start_episode(self) -> None:
        """Start timing an episode."""
        self.episode_start_time = time.time()
    
    def end_episode(self, reward: float = 0.0) -> None:
        """End timing an episode."""
        episode_time = time.time() - self.episode_start_time
        
        with self._lock:
            self.episode_times.append(episode_time)
            self.episode_count += 1
    
    def _log_metrics(self) -> None:
        """Log current metrics."""
        current_time = time.time()
        time_since_last_log = current_time - self.last_log_time
        
        # Calculate metrics
        avg_step_time = np.mean(self.step_times) if self.step_times else 0
        avg_episode_time = np.mean(self.episode_times) if self.episode_times else 0
        avg_reward = np.mean(self.reward_history) if self.reward_history else 0
        
        # Steps per second
        steps_per_second = 1.0 / avg_step_time if avg_step_time > 0 else 0
        
        # Log metrics
        print(f"Step {self.step_count}: "
              f"Avg Step Time: {avg_step_time:.4f}s, "
              f"Steps/sec: {steps_per_second:.2f}, "
              f"Avg Reward: {avg_reward:.4f}")
        
        # System metrics
        if self.memory_monitoring:
            memory_usage = psutil.virtual_memory().percent
            print(f"  Memory Usage: {memory_usage:.1f}%")
        
        if self.gpu_monitor:
            gpu_info = self.gpu_monitor.get_gpu_info()
            if gpu_info:
                print(f"  GPU Usage: {gpu_info.get('gpu_util', 0):.1f}%, "
                      f"Memory: {gpu_info.get('memory_used', 0):.1f}MB")
        
        self.last_log_time = current_time
    
    def get_stats(self) -> Dict[str, Any]:
        """Get current monitoring statistics."""
        with self._lock:
            return {
                "step_count": self.step_count,
                "episode_count": self.episode_count,
                "avg_step_time": np.mean(self.step_times) if self.step_times else 0,
                "avg_episode_time": np.mean(self.episode_times) if self.episode_times else 0,
                "avg_reward": np.mean(self.reward_history) if self.reward_history else 0,
                "total_time": time.time() - self.start_time
            }
    
    def close(self) -> None:
        """Close monitor and cleanup resources."""
        if self.gpu_monitor:
            self.gpu_monitor.stop_monitoring()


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


def setup_logging(log_level: str = "INFO") -> logging.Logger:
    """
    Setup basic logging configuration.
    
    Args:
        log_level: Logging level
    
    Returns:
        logger: Configured logger
    """
    logging.basicConfig(
        level=getattr(logging, log_level.upper()),
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler('training.log')
        ]
    )
    
    return logging.getLogger(__name__)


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
