"""
Generic RL Training Framework

This module provides a generic, environment-agnostic training framework
that can work with any Gymnasium environment and RL agent.

Author: Trident Island RL Team
Version: 1.0
Status: Phase 0 - Generic Infrastructure
"""

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
from typing import Any, Dict, List, Optional, Tuple, Union
import logging
import time
from pathlib import Path

from src.agents.base_agent import BaseRLAgent
from src.utils.rl_components import (
    calculate_gae, normalize_advantages, apply_action_mask,
    ExperienceBuffer, TrajectoryBuffer, compute_returns, compute_advantages
)
from src.utils.gpu_monitor import GPUMonitor


class GenericRLTrainer:
    """
    Generic RL trainer that works with any Gymnasium environment and agent.
    
    This trainer provides:
    - Environment-agnostic training loop
    - Flexible agent interface
    - Comprehensive logging and monitoring
    - Checkpointing and resuming
    - GPU monitoring
    """
    
    def __init__(self, 
                 env: gym.Env,
                 agent: BaseRLAgent,
                 config: Dict[str, Any],
                 logger: Optional[logging.Logger] = None):
        """
        Initialize generic RL trainer.
        
        Args:
            env: Gymnasium environment
            agent: RL agent implementing BaseRLAgent interface
            config: Training configuration
            logger: Optional logger instance
        """
        self.env = env
        self.agent = agent
        self.config = config
        self.logger = logger or logging.getLogger(__name__)
        
        # Training state
        self.episode_count = 0
        self.timestep_count = 0
        self.best_reward = float('-inf')
        self.training_start_time = None
        
        # Monitoring
        self.gpu_monitor = None
        if config.get('device', {}).get('use_gpu', False):
            self.gpu_monitor = GPUMonitor(
                gpu_id=config.get('device', {}).get('gpu_id', 0)
            )
        
        # Logging setup
        self.setup_logging()
        
        # Training metrics
        self.episode_rewards = []
        self.episode_lengths = []
        self.training_metrics = []
        
        self.logger.info("GenericRLTrainer initialized")
    
    def setup_logging(self) -> None:
        """Setup logging configuration."""
        log_dir = Path(self.config.get('logging', {}).get('log_dir', 'logs'))
        log_dir.mkdir(exist_ok=True)
        
        # Configure logging
        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
            handlers=[
                logging.FileHandler(log_dir / 'training.log'),
                logging.StreamHandler()
            ]
        )
    
    def train(self) -> Dict[str, Any]:
        """
        Main training loop.
        
        Returns:
            training_results: Dictionary containing training results
        """
        self.logger.info("Starting training")
        self.training_start_time = time.time()
        
        # Start GPU monitoring if enabled
        if self.gpu_monitor:
            self.gpu_monitor.start_monitoring()
        
        try:
            # Training loop
            while self.timestep_count < self.config['training']['total_timesteps']:
                # Run episode
                episode_reward, episode_length = self.run_episode()
                
                # Update metrics
                self.episode_rewards.append(episode_reward)
                self.episode_lengths.append(episode_length)
                self.episode_count += 1
                
                # Log progress
                if self.episode_count % self.config['logging']['log_interval'] == 0:
                    self.log_episode_stats()
                
                # Save checkpoint
                if self.episode_count % self.config['logging']['save_interval'] == 0:
                    self.save_checkpoint()
                
                # Evaluate agent
                if self.episode_count % self.config['logging']['eval_interval'] == 0:
                    eval_reward = self.evaluate()
                    self.logger.info(f"Evaluation reward: {eval_reward:.2f}")
            
            # Final evaluation
            final_eval_reward = self.evaluate()
            
            # Training results
            results = {
                'total_episodes': self.episode_count,
                'total_timesteps': self.timestep_count,
                'final_eval_reward': final_eval_reward,
                'best_reward': self.best_reward,
                'training_time': time.time() - self.training_start_time,
                'avg_episode_reward': np.mean(self.episode_rewards),
                'avg_episode_length': np.mean(self.episode_lengths)
            }
            
            self.logger.info(f"Training completed: {results}")
            return results
            
        finally:
            # Stop GPU monitoring
            if self.gpu_monitor:
                self.gpu_monitor.stop_monitoring()
    
    def run_episode(self) -> Tuple[float, int]:
        """
        Run a single episode.
        
        Returns:
            episode_reward: Total reward for the episode
            episode_length: Length of the episode
        """
        obs, info = self.env.reset()
        episode_reward = 0.0
        episode_length = 0
        
        done = False
        while not done:
            # Get action from agent
            action = self.agent.act(obs, info)
            
            # Take step in environment
            next_obs, reward, terminated, truncated, info = self.env.step(action)
            done = terminated or truncated
            
            # Store experience
            self.agent.collect_experience(
                obs=obs,
                action=action,
                reward=reward,
                next_obs=next_obs,
                done=done,
                info=info
            )
            
            # Update agent if needed
            if self.timestep_count % self.config['training']['update_frequency'] == 0:
                metrics = self.agent.update()
                if metrics:
                    self.training_metrics.append(metrics)
            
            # Update state
            obs = next_obs
            episode_reward += reward
            episode_length += 1
            self.timestep_count += 1
        
        # Reset agent for next episode
        self.agent.reset()
        
        return episode_reward, episode_length
    
    def evaluate(self, num_episodes: int = 5) -> float:
        """
        Evaluate agent performance.
        
        Args:
            num_episodes: Number of episodes to evaluate
        
        Returns:
            avg_reward: Average reward over evaluation episodes
        """
        eval_rewards = []
        
        for _ in range(num_episodes):
            obs, info = self.env.reset()
            episode_reward = 0.0
            done = False
            
            while not done:
                action = self.agent.act(obs, info)
                obs, reward, terminated, truncated, info = self.env.step(action)
                done = terminated or truncated
                episode_reward += reward
            
            eval_rewards.append(episode_reward)
        
        avg_reward = np.mean(eval_rewards)
        
        # Update best reward
        if avg_reward > self.best_reward:
            self.best_reward = avg_reward
        
        return avg_reward
    
    def log_episode_stats(self) -> None:
        """Log episode statistics."""
        if not self.episode_rewards:
            return
        
        recent_rewards = self.episode_rewards[-self.config['logging']['log_interval']:]
        recent_lengths = self.episode_lengths[-self.config['logging']['log_interval']:]
        
        avg_reward = np.mean(recent_rewards)
        avg_length = np.mean(recent_lengths)
        
        self.logger.info(
            f"Episode {self.episode_count}: "
            f"Avg Reward: {avg_reward:.2f}, "
            f"Avg Length: {avg_length:.2f}, "
            f"Timesteps: {self.timestep_count}"
        )
        
        # Log GPU status if monitoring
        if self.gpu_monitor:
            self.gpu_monitor.log_gpu_status()
    
    def save_checkpoint(self) -> None:
        """Save training checkpoint."""
        checkpoint_dir = Path(self.config['logging']['log_dir']) / 'checkpoints'
        checkpoint_dir.mkdir(exist_ok=True)
        
        checkpoint_path = checkpoint_dir / f"checkpoint_episode_{self.episode_count}.pt"
        
        checkpoint = {
            'episode_count': self.episode_count,
            'timestep_count': self.timestep_count,
            'best_reward': self.best_reward,
            'episode_rewards': self.episode_rewards,
            'episode_lengths': self.episode_lengths,
            'training_metrics': self.training_metrics,
            'config': self.config
        }
        
        torch.save(checkpoint, checkpoint_path)
        self.logger.info(f"Checkpoint saved: {checkpoint_path}")
    
    def load_checkpoint(self, checkpoint_path: str) -> None:
        """
        Load training checkpoint.
        
        Args:
            checkpoint_path: Path to checkpoint file
        """
        checkpoint = torch.load(checkpoint_path)
        
        self.episode_count = checkpoint['episode_count']
        self.timestep_count = checkpoint['timestep_count']
        self.best_reward = checkpoint['best_reward']
        self.episode_rewards = checkpoint['episode_rewards']
        self.episode_lengths = checkpoint['episode_lengths']
        self.training_metrics = checkpoint['training_metrics']
        
        self.logger.info(f"Checkpoint loaded: {checkpoint_path}")
    
    def get_training_stats(self) -> Dict[str, Any]:
        """
        Get current training statistics.
        
        Returns:
            stats: Dictionary containing training statistics
        """
        if not self.episode_rewards:
            return {}
        
        return {
            'episode_count': self.episode_count,
            'timestep_count': self.timestep_count,
            'avg_reward': np.mean(self.episode_rewards),
            'std_reward': np.std(self.episode_rewards),
            'avg_length': np.mean(self.episode_lengths),
            'std_length': np.std(self.episode_lengths),
            'best_reward': self.best_reward,
            'training_time': time.time() - self.training_start_time if self.training_start_time else 0
        }
    
    def close(self) -> None:
        """Close trainer and cleanup resources."""
        if self.gpu_monitor:
            self.gpu_monitor.stop_monitoring()
        
        self.env.close()
        self.logger.info("Trainer closed")





