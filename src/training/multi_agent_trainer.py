"""
Multi-Agent RL Training Framework

This module provides a comprehensive training framework for multi-agent
reinforcement learning with support for both centralized and decentralized
training approaches. It's designed to work with the RemoteW4A environment.

Author: Trident Island RL Team
Version: 1.0
Status: Phase 0 - Generic Infrastructure
"""

import torch
import numpy as np
import logging
import time
from typing import Any, Dict, List, Optional, Tuple, Union
from pathlib import Path
import json
from collections import defaultdict

from src.envs.remote_w4a_env import RemoteW4AEnv, W4AConfig, W4AEnvironmentManager
from src.agents.ppo_agent import PPOAgent
from src.agents.base_agent import BaseRLAgent
from src.utils.rl_components import TrajectoryBuffer
from src.utils.gpu_monitor import GPUMonitor


class MultiAgentTrainer:
    """
    Multi-Agent RL Trainer
    
    This trainer supports both centralized and decentralized training approaches
    for multi-agent environments. It handles agent coordination, experience
    collection, and policy updates.
    """
    
    def __init__(self, 
                 env_config: W4AConfig,
                 agent_configs: Dict[str, Dict[str, Any]],
                 training_config: Dict[str, Any],
                 logger: Optional[logging.Logger] = None,
                 env_class = None):
        """
        Initialize multi-agent trainer.
        
        Args:
            env_config: W4A environment configuration
            agent_configs: Configuration for each agent
            training_config: Training configuration
            logger: Optional logger instance
            env_class: Environment class to use (defaults to RemoteW4AEnv)
        """
        self.env_config = env_config
        self.agent_configs = agent_configs
        self.training_config = training_config
        self.logger = logger or logging.getLogger(__name__)
        self.env_class = env_class or RemoteW4AEnv
        
        # Training state
        self.episode_count = 0
        self.timestep_count = 0
        self.best_reward = float('-inf')
        self.training_start_time = None
        
        # Environment and agents
        self.env = None
        self.agents = {}
        self.agent_names = []
        
        # Training mode
        self.training_mode = training_config.get("mode", "decentralized")  # "centralized" or "decentralized"
        self.shared_policy = training_config.get("shared_policy", False)
        
        # Monitoring
        self.gpu_monitor = None
        if training_config.get("device", {}).get("use_gpu", False):
            self.gpu_monitor = GPUMonitor(
                gpu_id=training_config.get("device", {}).get("gpu_id", 0)
            )
        
        # Logging setup
        self.setup_logging()
        
        # Training metrics
        self.episode_rewards = defaultdict(list)
        self.episode_lengths = defaultdict(list)
        self.training_metrics = defaultdict(list)
        self.win_rates = []
        
        # Initialize environment and agents
        self._initialize_environment()
        self._initialize_agents()
        
        self.logger.info(f"MultiAgentTrainer initialized - Mode: {self.training_mode}")
    
    def setup_logging(self) -> None:
        """Setup logging configuration."""
        log_dir = Path(self.training_config.get('logging', {}).get('log_dir', 'logs'))
        log_dir.mkdir(exist_ok=True)
        
        # Configure logging
        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
            handlers=[
                logging.FileHandler(log_dir / 'multi_agent_training.log'),
                logging.StreamHandler()
            ]
        )
    
    def _initialize_environment(self) -> None:
        """Initialize the remote W4A environment."""
        try:
            self.env = self.env_class(self.env_config)
            self.agent_names = self.env.agent_names
            
            # Create the environment on the server
            if hasattr(self.env, 'create'):
                if not self.env.create():
                    raise RuntimeError("Failed to create environment on server")
            
            self.logger.info(f"Environment initialized with agents: {self.agent_names}")
        except Exception as e:
            self.logger.error(f"Failed to initialize environment: {e}")
            raise
    
    def _initialize_agents(self) -> None:
        """Initialize agents for each agent in the environment."""
        try:
            for agent_name in self.agent_names:
                # Get agent configuration
                agent_config = self.agent_configs.get(agent_name, self.agent_configs.get("default", {}))
                
                # Get action and observation spaces
                action_space = self.env.get_action_space(agent_name)
                observation_space = self.env.get_observation_space(agent_name)
                
                # Create agent
                if self.shared_policy and len(self.agents) > 0:
                    # Reuse existing agent for shared policy
                    self.agents[agent_name] = list(self.agents.values())[0]
                    self.logger.info(f"Using shared policy for agent: {agent_name}")
                else:
                    # Create new agent
                    self.agents[agent_name] = PPOAgent(
                        action_space=action_space,
                        observation_space=observation_space,
                        config=agent_config,
                        logger=self.logger
                    )
                    self.logger.info(f"Created agent for: {agent_name}")
            
            self.logger.info(f"Initialized {len(self.agents)} agents")
        except Exception as e:
            self.logger.error(f"Failed to initialize agents: {e}")
            raise
    
    def train(self) -> Dict[str, Any]:
        """
        Main training loop.
        
        Returns:
            training_results: Dictionary containing training results
        """
        self.logger.info("Starting multi-agent training")
        self.training_start_time = time.time()
        
        # Start GPU monitoring if enabled
        if self.gpu_monitor:
            self.gpu_monitor.start_monitoring()
        
        try:
            # Training loop
            while self.timestep_count < self.training_config['total_timesteps']:
                # Run episode
                episode_rewards, episode_lengths = self.run_episode()
                
                # Update metrics
                for agent_name in self.agent_names:
                    self.episode_rewards[agent_name].append(episode_rewards[agent_name])
                    self.episode_lengths[agent_name].append(episode_lengths[agent_name])
                
                self.episode_count += 1
                
                # Log progress
                if self.episode_count % self.training_config['logging']['log_interval'] == 0:
                    self.log_episode_stats()
                
                # Save checkpoint
                if self.episode_count % self.training_config['logging']['save_interval'] == 0:
                    self.save_checkpoint()
                
                # Evaluate agents
                if self.episode_count % self.training_config['logging']['eval_interval'] == 0:
                    eval_rewards = self.evaluate()
                    self.logger.info(f"Evaluation rewards: {eval_rewards}")
            
            # Final evaluation
            final_eval_rewards = self.evaluate()
            
            # Training results
            results = {
                'total_episodes': self.episode_count,
                'total_timesteps': self.timestep_count,
                'final_eval_rewards': final_eval_rewards,
                'best_reward': self.best_reward,
                'training_time': time.time() - self.training_start_time,
                'avg_episode_rewards': {name: np.mean(rewards) for name, rewards in self.episode_rewards.items()},
                'avg_episode_lengths': {name: np.mean(lengths) for name, lengths in self.episode_lengths.items()}
            }
            
            self.logger.info(f"Training completed: {results}")
            return results
            
        finally:
            # Stop GPU monitoring
            if self.gpu_monitor:
                self.gpu_monitor.stop_monitoring()
    
    def run_episode(self) -> Tuple[Dict[str, float], Dict[str, int]]:
        """
        Run a single episode.
        
        Returns:
            episode_rewards: Total reward for each agent
            episode_lengths: Length of the episode for each agent
        """
        obs, info = self.env.reset()
        episode_rewards = {agent_name: 0.0 for agent_name in self.agent_names}
        episode_lengths = {agent_name: 0 for agent_name in self.agent_names}
        
        done = {agent_name: False for agent_name in self.agent_names}
        step_count = 0
        
        # Start episode timing
        if hasattr(self, 'monitor') and self.monitor:
            self.monitor.start_episode()
        
        while not all(done.values()):
            # Get actions from all agents
            actions = {}
            for agent_name in self.agent_names:
                if not done[agent_name]:
                    agent_obs = obs[agent_name] if isinstance(obs, dict) else obs
                    agent_info = info.get(agent_name, {}) if isinstance(info, dict) else info
                    actions[agent_name] = self.agents[agent_name].act(agent_obs, agent_info)
                else:
                    # Use no-op action for done agents
                    actions[agent_name] = 0  # Assuming discrete action space
            
            # Take step in environment
            next_obs, rewards, terminated, truncated, info = self.env.step(actions)
            
            # Update done status
            for agent_name in self.agent_names:
                done[agent_name] = terminated.get(agent_name, False) or truncated.get(agent_name, False)
            
            # Store experience for each agent
            for agent_name in self.agent_names:
                if not done[agent_name] or step_count == 0:  # Store final step
                    agent_obs = obs[agent_name] if isinstance(obs, dict) else obs
                    agent_next_obs = next_obs[agent_name] if isinstance(next_obs, dict) else next_obs
                    agent_reward = rewards.get(agent_name, 0.0) if isinstance(rewards, dict) else rewards
                    agent_done = done[agent_name]
                    agent_info = info.get(agent_name, {}) if isinstance(info, dict) else info
                    
                    self.agents[agent_name].collect_experience(
                        obs=agent_obs,
                        action=actions[agent_name],
                        reward=agent_reward,
                        next_obs=agent_next_obs,
                        done=agent_done,
                        info=agent_info
                    )
                    
                    # Update episode metrics
                    episode_rewards[agent_name] += agent_reward
                    episode_lengths[agent_name] += 1
            
            # Update agent if needed
            if self.timestep_count % self.training_config['update_frequency'] == 0:
                self.update_agents()
            
            # Update state
            obs = next_obs
            step_count += 1
            self.timestep_count += 1
        
        # Reset agents for next episode
        for agent_name in self.agent_names:
            self.agents[agent_name].reset()
        
        return episode_rewards, episode_lengths
    
    def update_agents(self) -> None:
        """Update all agents using collected experiences."""
        for agent_name in self.agent_names:
            metrics = self.agents[agent_name].update()
            if metrics:
                for key, value in metrics.items():
                    self.training_metrics[f"{agent_name}_{key}"].append(value)
    
    def evaluate(self, num_episodes: int = 5) -> Dict[str, float]:
        """
        Evaluate agent performance.
        
        Args:
            num_episodes: Number of episodes to evaluate
        
        Returns:
            avg_rewards: Average reward for each agent
        """
        eval_rewards = {agent_name: [] for agent_name in self.agent_names}
        
        # Set agents to evaluation mode
        for agent_name in self.agent_names:
            self.agents[agent_name].set_training_mode(False)
        
        try:
            for _ in range(num_episodes):
                obs, info = self.env.reset()
                episode_rewards = {agent_name: 0.0 for agent_name in self.agent_names}
                done = {agent_name: False for agent_name in self.agent_names}
                
                while not all(done.values()):
                    # Get actions from all agents
                    actions = {}
                    for agent_name in self.agent_names:
                        if not done[agent_name]:
                            agent_obs = obs[agent_name] if isinstance(obs, dict) else obs
                            agent_info = info.get(agent_name, {}) if isinstance(info, dict) else info
                            actions[agent_name] = self.agents[agent_name].act(agent_obs, agent_info)
                        else:
                            actions[agent_name] = 0
                    
                    # Take step
                    obs, rewards, terminated, truncated, info = self.env.step(actions)
                    
                    # Update done status and rewards
                    for agent_name in self.agent_names:
                        done[agent_name] = terminated.get(agent_name, False) or truncated.get(agent_name, False)
                        agent_reward = rewards.get(agent_name, 0.0) if isinstance(rewards, dict) else rewards
                        episode_rewards[agent_name] += agent_reward
                
                # Store episode rewards
                for agent_name in self.agent_names:
                    eval_rewards[agent_name].append(episode_rewards[agent_name])
        
        finally:
            # Set agents back to training mode
            for agent_name in self.agent_names:
                self.agents[agent_name].set_training_mode(True)
        
        # Calculate average rewards
        avg_rewards = {agent_name: np.mean(rewards) for agent_name, rewards in eval_rewards.items()}
        
        # Update best reward
        total_avg_reward = sum(avg_rewards.values())
        if total_avg_reward > self.best_reward:
            self.best_reward = total_avg_reward
        
        return avg_rewards
    
    def log_episode_stats(self) -> None:
        """Log episode statistics."""
        if not any(self.episode_rewards.values()):
            return
        
        # Calculate recent averages
        recent_rewards = {}
        recent_lengths = {}
        
        for agent_name in self.agent_names:
            if self.episode_rewards[agent_name]:
                recent_rewards[agent_name] = np.mean(
                    self.episode_rewards[agent_name][-self.training_config['logging']['log_interval']:]
                )
                recent_lengths[agent_name] = np.mean(
                    self.episode_lengths[agent_name][-self.training_config['logging']['log_interval']:]
                )
        
        # Log statistics
        self.logger.info(f"Episode {self.episode_count}:")
        for agent_name in self.agent_names:
            if agent_name in recent_rewards:
                self.logger.info(
                    f"  {agent_name}: Avg Reward: {recent_rewards[agent_name]:.2f}, "
                    f"Avg Length: {recent_lengths[agent_name]:.2f}"
                )
        
        self.logger.info(f"  Timesteps: {self.timestep_count}")
        
        # Log GPU status if monitoring
        if self.gpu_monitor:
            self.gpu_monitor.log_gpu_status()
    
    def save_checkpoint(self) -> None:
        """Save training checkpoint."""
        checkpoint_dir = Path(self.training_config['logging']['log_dir']) / 'checkpoints'
        checkpoint_dir.mkdir(exist_ok=True)
        
        checkpoint_path = checkpoint_dir / f"multi_agent_checkpoint_episode_{self.episode_count}.pt"
        
        # Save agent states
        agent_states = {}
        for agent_name, agent in self.agents.items():
            agent_states[agent_name] = {
                "policy_net_state_dict": agent.policy_net.state_dict(),
                "value_net_state_dict": agent.value_net.state_dict(),
                "policy_optimizer_state_dict": agent.policy_optimizer.state_dict(),
                "value_optimizer_state_dict": agent.value_optimizer.state_dict()
            }
        
        checkpoint = {
            'episode_count': self.episode_count,
            'timestep_count': self.timestep_count,
            'best_reward': self.best_reward,
            'episode_rewards': dict(self.episode_rewards),
            'episode_lengths': dict(self.episode_lengths),
            'training_metrics': dict(self.training_metrics),
            'agent_states': agent_states,
            'config': {
                'env_config': self.env_config,
                'agent_configs': self.agent_configs,
                'training_config': self.training_config
            }
        }
        
        torch.save(checkpoint, checkpoint_path)
        self.logger.info(f"Checkpoint saved: {checkpoint_path}")
    
    def load_checkpoint(self, checkpoint_path: str) -> None:
        """
        Load training checkpoint.
        
        Args:
            checkpoint_path: Path to checkpoint file
        """
        checkpoint = torch.load(checkpoint_path, map_location='cpu')
        
        # Load training state
        self.episode_count = checkpoint['episode_count']
        self.timestep_count = checkpoint['timestep_count']
        self.best_reward = checkpoint['best_reward']
        self.episode_rewards = defaultdict(list, checkpoint['episode_rewards'])
        self.episode_lengths = defaultdict(list, checkpoint['episode_lengths'])
        self.training_metrics = defaultdict(list, checkpoint['training_metrics'])
        
        # Load agent states
        agent_states = checkpoint['agent_states']
        for agent_name, agent in self.agents.items():
            if agent_name in agent_states:
                agent.policy_net.load_state_dict(agent_states[agent_name]["policy_net_state_dict"])
                agent.value_net.load_state_dict(agent_states[agent_name]["value_net_state_dict"])
                agent.policy_optimizer.load_state_dict(agent_states[agent_name]["policy_optimizer_state_dict"])
                agent.value_optimizer.load_state_dict(agent_states[agent_name]["value_optimizer_state_dict"])
        
        self.logger.info(f"Checkpoint loaded: {checkpoint_path}")
    
    def get_training_stats(self) -> Dict[str, Any]:
        """
        Get current training statistics.
        
        Returns:
            stats: Dictionary containing training statistics
        """
        if not any(self.episode_rewards.values()):
            return {}
        
        stats = {
            'episode_count': self.episode_count,
            'timestep_count': self.timestep_count,
            'best_reward': self.best_reward,
            'training_time': time.time() - self.training_start_time if self.training_start_time else 0
        }
        
        # Add per-agent statistics
        for agent_name in self.agent_names:
            if self.episode_rewards[agent_name]:
                stats[f'{agent_name}_avg_reward'] = np.mean(self.episode_rewards[agent_name])
                stats[f'{agent_name}_std_reward'] = np.std(self.episode_rewards[agent_name])
                stats[f'{agent_name}_avg_length'] = np.mean(self.episode_lengths[agent_name])
                stats[f'{agent_name}_std_length'] = np.std(self.episode_lengths[agent_name])
        
        return stats
    
    def close(self) -> None:
        """Close trainer and cleanup resources."""
        if self.gpu_monitor:
            self.gpu_monitor.stop_monitoring()
        
        if self.env:
            self.env.close()
        
        self.logger.info("MultiAgentTrainer closed")
