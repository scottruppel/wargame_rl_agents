"""
PPO Agent Implementation

This module implements a Proximal Policy Optimization (PPO) agent with support
for both single-agent and multi-agent environments. It includes policy and value
networks with proper action masking and experience collection.

Author: Trident Island RL Team
Version: 1.0
Status: Phase 0 - Generic Infrastructure
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import gymnasium as gym
from typing import Any, Dict, List, Optional, Tuple, Union
import logging
from pathlib import Path

from src.agents.base_agent import BaseRLAgent
from src.utils.rl_components import (
    calculate_gae, normalize_advantages, apply_action_mask,
    ExperienceBuffer, TrajectoryBuffer, compute_returns, compute_advantages
)


class MLPPolicy(nn.Module):
    """
    Multi-layer perceptron policy network.
    
    This network outputs action logits and can handle both discrete and
    continuous action spaces through proper output layers.
    """
    
    def __init__(self, 
                 obs_dim: int,
                 action_dim: int,
                 hidden_sizes: List[int] = [64, 64],
                 activation: str = "tanh",
                 action_type: str = "discrete"):
        """
        Initialize MLP policy network.
        
        Args:
            obs_dim: Observation dimension
            action_dim: Action dimension
            hidden_sizes: List of hidden layer sizes
            activation: Activation function ("tanh", "relu", "elu")
            action_type: Type of action space ("discrete", "continuous")
        """
        super().__init__()
        
        self.obs_dim = obs_dim
        self.action_dim = action_dim
        self.action_type = action_type
        
        # Build network layers
        layers = []
        prev_size = obs_dim
        
        for hidden_size in hidden_sizes:
            layers.append(nn.Linear(prev_size, hidden_size))
            prev_size = hidden_size
        
        self.layers = nn.ModuleList(layers)
        
        # Output layer
        if action_type == "discrete":
            self.output_layer = nn.Linear(prev_size, action_dim)
        elif action_type == "continuous":
            self.output_layer = nn.Linear(prev_size, action_dim * 2)  # mean and log_std
        else:
            raise ValueError(f"Unsupported action type: {action_type}")
        
        # Activation function
        if activation == "tanh":
            self.activation = torch.tanh
        elif activation == "relu":
            self.activation = F.relu
        elif activation == "elu":
            self.activation = F.elu
        else:
            raise ValueError(f"Unsupported activation: {activation}")
    
    def forward(self, obs: torch.Tensor) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """
        Forward pass through policy network.
        
        Args:
            obs: Observation tensor [batch_size, obs_dim]
        
        Returns:
            action_logits: Action logits [batch_size, action_dim]
            action_std: Action standard deviation (for continuous actions)
        """
        x = obs
        
        # Hidden layers
        for layer in self.layers:
            x = self.activation(layer(x))
        
        # Output layer
        output = self.output_layer(x)
        
        if self.action_type == "discrete":
            return output, None
        elif self.action_type == "continuous":
            mean, log_std = torch.chunk(output, 2, dim=-1)
            log_std = torch.clamp(log_std, -20, 2)  # Prevent numerical issues
            return mean, log_std.exp()
        else:
            raise ValueError(f"Unsupported action type: {self.action_type}")


class MLPValue(nn.Module):
    """
    Multi-layer perceptron value network.
    
    This network estimates the value function for the current state.
    """
    
    def __init__(self, 
                 obs_dim: int,
                 hidden_sizes: List[int] = [64, 64],
                 activation: str = "tanh"):
        """
        Initialize MLP value network.
        
        Args:
            obs_dim: Observation dimension
            hidden_sizes: List of hidden layer sizes
            activation: Activation function ("tanh", "relu", "elu")
        """
        super().__init__()
        
        self.obs_dim = obs_dim
        
        # Build network layers
        layers = []
        prev_size = obs_dim
        
        for hidden_size in hidden_sizes:
            layers.append(nn.Linear(prev_size, hidden_size))
            prev_size = hidden_size
        
        self.layers = nn.ModuleList(layers)
        self.output_layer = nn.Linear(prev_size, 1)
        
        # Activation function
        if activation == "tanh":
            self.activation = torch.tanh
        elif activation == "relu":
            self.activation = F.relu
        elif activation == "elu":
            self.activation = F.elu
        else:
            raise ValueError(f"Unsupported activation: {activation}")
    
    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through value network.
        
        Args:
            obs: Observation tensor [batch_size, obs_dim]
        
        Returns:
            value: Value estimate [batch_size, 1]
        """
        x = obs
        
        # Hidden layers
        for layer in self.layers:
            x = self.activation(layer(x))
        
        # Output layer
        value = self.output_layer(x)
        
        return value


class PPOAgent(BaseRLAgent):
    """
    Proximal Policy Optimization (PPO) Agent.
    
    This agent implements PPO with support for both single-agent and multi-agent
    environments. It includes proper action masking, experience collection,
    and policy updates.
    """
    
    def __init__(self, 
                 action_space: gym.Space,
                 observation_space: gym.Space,
                 config: Dict[str, Any],
                 logger: Optional[logging.Logger] = None):
        """
        Initialize PPO agent.
        
        Args:
            action_space: Environment action space
            observation_space: Environment observation space
            config: Agent configuration
            logger: Optional logger instance
        """
        super().__init__(action_space, observation_space)
        
        self.config = config
        self.logger = logger or logging.getLogger(__name__)
        
        # Device setup
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.logger.info(f"Using device: {self.device}")
        
        # Network configuration
        self.hidden_sizes = config.get("hidden_sizes", [64, 64])
        self.activation = config.get("activation", "tanh")
        self.use_action_masking = config.get("use_action_masking", True)
        
        # PPO hyperparameters
        self.learning_rate = config.get("learning_rate", 3e-4)
        self.gamma = config.get("gamma", 0.99)
        self.gae_lambda = config.get("gae_lambda", 0.95)
        self.clip_ratio = config.get("clip_ratio", 0.2)
        self.value_loss_coef = config.get("value_loss_coef", 0.5)
        self.entropy_coef = config.get("entropy_coef", 0.01)
        self.max_grad_norm = config.get("max_grad_norm", 0.5)
        self.n_epochs = config.get("n_epochs", 10)
        self.batch_size = config.get("batch_size", 64)
        
        # Experience collection
        self.trajectory_buffer = TrajectoryBuffer()
        self.experience_buffer = ExperienceBuffer(capacity=10000)
        
        # Network initialization
        self._build_networks()
        self._setup_optimizers()
        
        # Training state
        self.training_mode = True
        self.episode_rewards = []
        self.episode_lengths = []
        
        self.logger.info(f"PPO Agent initialized with {self._count_parameters()} parameters")
    
    def _build_networks(self) -> None:
        """Build policy and value networks."""
        # Get observation and action dimensions
        if isinstance(self.observation_space, gym.spaces.Dict):
            # Multi-agent: use first agent's spaces for now
            obs_space = next(iter(self.observation_space.spaces.values()))
            action_space = next(iter(self.action_space.spaces.values()))
        else:
            obs_space = self.observation_space
            action_space = self.action_space
        
        obs_dim = self._get_obs_dim(obs_space)
        action_dim = self._get_action_dim(action_space)
        action_type = self._get_action_type(action_space)
        
        # Build networks
        self.policy_net = MLPPolicy(
            obs_dim=obs_dim,
            action_dim=action_dim,
            hidden_sizes=self.hidden_sizes,
            activation=self.activation,
            action_type=action_type
        ).to(self.device)
        
        self.value_net = MLPValue(
            obs_dim=obs_dim,
            hidden_sizes=self.hidden_sizes,
            activation=self.activation
        ).to(self.device)
        
        self.logger.info(f"Built networks - Obs dim: {obs_dim}, Action dim: {action_dim}, Action type: {action_type}")
    
    def _get_obs_dim(self, obs_space: gym.Space) -> int:
        """Get observation dimension from space."""
        if isinstance(obs_space, gym.spaces.Box):
            return int(np.prod(obs_space.shape))
        elif isinstance(obs_space, gym.spaces.Discrete):
            return obs_space.n
        else:
            raise ValueError(f"Unsupported observation space: {obs_space}")
    
    def _get_action_dim(self, action_space: gym.Space) -> int:
        """Get action dimension from space."""
        if isinstance(action_space, gym.spaces.Box):
            return int(np.prod(action_space.shape))
        elif isinstance(action_space, gym.spaces.Discrete):
            return action_space.n
        elif isinstance(action_space, gym.spaces.MultiDiscrete):
            return int(np.sum(action_space.nvec))
        else:
            raise ValueError(f"Unsupported action space: {action_space}")
    
    def _get_action_type(self, action_space: gym.Space) -> str:
        """Get action type from space."""
        if isinstance(action_space, gym.spaces.Box):
            return "continuous"
        elif isinstance(action_space, gym.spaces.Discrete):
            return "discrete"
        elif isinstance(action_space, gym.spaces.MultiDiscrete):
            return "discrete"
        else:
            raise ValueError(f"Unsupported action space: {action_space}")
    
    def _setup_optimizers(self) -> None:
        """Setup optimizers for policy and value networks."""
        self.policy_optimizer = torch.optim.Adam(
            self.policy_net.parameters(),
            lr=self.learning_rate
        )
        
        self.value_optimizer = torch.optim.Adam(
            self.value_net.parameters(),
            lr=self.learning_rate
        )
    
    def _count_parameters(self) -> int:
        """Count total number of parameters."""
        policy_params = sum(p.numel() for p in self.policy_net.parameters())
        value_params = sum(p.numel() for p in self.value_net.parameters())
        return policy_params + value_params
    
    def act(self, observation: Union[Dict[str, Any], np.ndarray], info: Dict[str, Any]) -> Any:
        """
        Select action given observation and info.
        
        Args:
            observation: Environment observation
            info: Environment info dict (may contain valid action masks)
        
        Returns:
            action: Action in environment's action space format
        """
        with torch.no_grad():
            # Handle multi-agent observations
            if isinstance(observation, dict):
                # For now, use first agent's observation
                agent_name = next(iter(observation.keys()))
                obs = observation[agent_name]
            else:
                obs = observation
                agent_name = None
            
            # Convert to tensor
            obs_tensor = torch.FloatTensor(obs).unsqueeze(0).to(self.device)
            
            # Get action from policy
            action_logits, action_std = self.policy_net(obs_tensor)
            
            # Apply action masking if available
            if self.use_action_masking and "action_mask" in info:
                mask = torch.FloatTensor(info["action_mask"]).unsqueeze(0).to(self.device)
                action_logits = apply_action_mask(action_logits, mask)
            
            # Sample action
            if self.policy_net.action_type == "discrete":
                action_probs = F.softmax(action_logits, dim=-1)
                action = torch.multinomial(action_probs, 1).item()
            else:  # continuous
                action_dist = torch.distributions.Normal(action_logits, action_std)
                action = action_dist.sample().squeeze(0).cpu().numpy()
            
            # Convert back to dict format if multi-agent
            if isinstance(observation, dict):
                return {agent_name: action}
            else:
                return action
    
    def collect_experience(self, 
                          obs: Union[Dict[str, Any], np.ndarray],
                          action: Any,
                          reward: Union[Dict[str, float], float],
                          next_obs: Union[Dict[str, Any], np.ndarray],
                          done: Union[Dict[str, bool], bool],
                          info: Dict[str, Any]) -> None:
        """
        Store experience for training.
        
        Args:
            obs: Current observation
            action: Action taken
            reward: Reward received
            next_obs: Next observation
            done: Episode termination flag
            info: Environment info dict
        """
        # Handle multi-agent format
        if isinstance(obs, dict):
            # For now, use first agent's data
            agent_name = next(iter(obs.keys()))
            obs_data = obs[agent_name]
            action_data = action[agent_name] if isinstance(action, dict) else action
            reward_data = reward[agent_name] if isinstance(reward, dict) else reward
            next_obs_data = next_obs[agent_name] if isinstance(next_obs, dict) else next_obs
            done_data = done[agent_name] if isinstance(done, dict) else done
        else:
            obs_data = obs
            action_data = action
            reward_data = reward
            next_obs_data = next_obs
            done_data = done
        
        # Store in trajectory buffer
        self.trajectory_buffer.add_step(
            obs=obs_data,
            action=action_data,
            reward=reward_data,
            next_obs=next_obs_data,
            done=done_data,
            info=info
        )
        
        # Store in experience buffer for off-policy learning
        experience = {
            "obs": obs_data,
            "action": action_data,
            "reward": reward_data,
            "next_obs": next_obs_data,
            "done": done_data,
            "info": info
        }
        self.experience_buffer.push(experience)
    
    def update(self) -> Dict[str, float]:
        """
        Update agent parameters using collected experiences.
        
        Returns:
            metrics: Dictionary of training metrics (loss, etc.)
        """
        if len(self.trajectory_buffer) == 0:
            return {}
        
        # Get trajectories
        trajectories = self.trajectory_buffer.get_trajectories()
        
        if not trajectories:
            return {}
        
        # Flatten trajectories
        all_obs = []
        all_actions = []
        all_rewards = []
        all_dones = []
        all_values = []
        
        for trajectory in trajectories:
            for step in trajectory:
                all_obs.append(step["obs"])
                all_actions.append(step["action"])
                all_rewards.append(step["reward"])
                all_dones.append(step["done"])
                
                # Get value estimate
                obs_tensor = torch.FloatTensor(step["obs"]).unsqueeze(0).to(self.device)
                with torch.no_grad():
                    value = self.value_net(obs_tensor).item()
                all_values.append(value)
        
        # Convert to tensors
        obs_tensor = torch.FloatTensor(np.array(all_obs)).to(self.device)
        action_tensor = torch.LongTensor(all_actions).to(self.device) if self.policy_net.action_type == "discrete" else torch.FloatTensor(all_actions).to(self.device)
        reward_tensor = torch.FloatTensor(all_rewards).to(self.device)
        done_tensor = torch.BoolTensor(all_dones).to(self.device)
        value_tensor = torch.FloatTensor(all_values).to(self.device)
        
        # Calculate advantages and returns
        advantages, returns = calculate_gae(
            rewards=all_rewards,
            values=all_values,
            dones=all_dones,
            next_value=0.0,  # Terminal state
            gamma=self.gamma,
            gae_lambda=self.gae_lambda
        )
        
        advantages_tensor = torch.FloatTensor(advantages).to(self.device)
        returns_tensor = torch.FloatTensor(returns).to(self.device)
        
        # Normalize advantages
        advantages_tensor = normalize_advantages(advantages_tensor)
        
        # Training loop
        policy_losses = []
        value_losses = []
        entropy_losses = []
        
        for epoch in range(self.n_epochs):
            # Get current policy outputs
            action_logits, action_std = self.policy_net(obs_tensor)
            values = self.value_net(obs_tensor).squeeze(-1)
            
            # Calculate policy loss
            if self.policy_net.action_type == "discrete":
                action_probs = F.softmax(action_logits, dim=-1)
                old_log_probs = F.log_softmax(action_logits, dim=-1)
                action_log_probs = old_log_probs.gather(1, action_tensor.unsqueeze(1)).squeeze(1)
                
                # Calculate entropy
                entropy = -(action_probs * old_log_probs).sum(dim=-1).mean()
            else:  # continuous
                action_dist = torch.distributions.Normal(action_logits, action_std)
                action_log_probs = action_dist.log_prob(action_tensor).sum(dim=-1)
                
                # Calculate entropy
                entropy = action_dist.entropy().sum(dim=-1).mean()
            
            # PPO policy loss
            ratio = torch.exp(action_log_probs - action_log_probs.detach())
            surr1 = ratio * advantages_tensor
            surr2 = torch.clamp(ratio, 1.0 - self.clip_ratio, 1.0 + self.clip_ratio) * advantages_tensor
            policy_loss = -torch.min(surr1, surr2).mean()
            
            # Value loss
            value_loss = F.mse_loss(values, returns_tensor)
            
            # Total loss
            total_loss = policy_loss + self.value_loss_coef * value_loss - self.entropy_coef * entropy
            
            # Update policy
            self.policy_optimizer.zero_grad()
            policy_loss.backward()
            torch.nn.utils.clip_grad_norm_(self.policy_net.parameters(), self.max_grad_norm)
            self.policy_optimizer.step()
            
            # Update value
            self.value_optimizer.zero_grad()
            value_loss.backward()
            torch.nn.utils.clip_grad_norm_(self.value_net.parameters(), self.max_grad_norm)
            self.value_optimizer.step()
            
            # Store losses
            policy_losses.append(policy_loss.item())
            value_losses.append(value_loss.item())
            entropy_losses.append(entropy.item())
        
        # Clear trajectory buffer
        self.trajectory_buffer.clear()
        
        # Return metrics
        metrics = {
            "policy_loss": np.mean(policy_losses),
            "value_loss": np.mean(value_losses),
            "entropy_loss": np.mean(entropy_losses),
            "total_loss": np.mean(policy_losses) + self.value_loss_coef * np.mean(value_losses) - self.entropy_coef * np.mean(entropy_losses),
            "avg_advantage": advantages_tensor.mean().item(),
            "avg_return": returns_tensor.mean().item(),
            "trajectory_length": len(all_obs)
        }
        
        return metrics
    
    def save(self, path: str) -> None:
        """
        Save agent state to disk.
        
        Args:
            path: File path to save to
        """
        checkpoint = {
            "policy_net_state_dict": self.policy_net.state_dict(),
            "value_net_state_dict": self.value_net.state_dict(),
            "policy_optimizer_state_dict": self.policy_optimizer.state_dict(),
            "value_optimizer_state_dict": self.value_optimizer.state_dict(),
            "config": self.config,
            "episode_rewards": self.episode_rewards,
            "episode_lengths": self.episode_lengths
        }
        
        torch.save(checkpoint, path)
        self.logger.info(f"Agent saved to: {path}")
    
    def load(self, path: str) -> None:
        """
        Load agent state from disk.
        
        Args:
            path: File path to load from
        """
        checkpoint = torch.load(path, map_location=self.device)
        
        self.policy_net.load_state_dict(checkpoint["policy_net_state_dict"])
        self.value_net.load_state_dict(checkpoint["value_net_state_dict"])
        self.policy_optimizer.load_state_dict(checkpoint["policy_optimizer_state_dict"])
        self.value_optimizer.load_state_dict(checkpoint["value_optimizer_state_dict"])
        
        self.episode_rewards = checkpoint.get("episode_rewards", [])
        self.episode_lengths = checkpoint.get("episode_lengths", [])
        
        self.logger.info(f"Agent loaded from: {path}")
    
    def reset(self) -> None:
        """
        Reset agent state between episodes (if needed).
        
        This is called at the start of each new episode to ensure
        the agent starts with a clean state.
        """
        # Clear trajectory buffer
        self.trajectory_buffer.clear()
        
        # Reset training mode
        self.training_mode = True
    
    def set_training_mode(self, training: bool) -> None:
        """Set training mode for the agent."""
        self.training_mode = training
        self.policy_net.train(training)
        self.value_net.train(training)
    
    def get_info(self) -> Dict[str, Any]:
        """
        Get agent information for logging/debugging.
        
        Returns:
            info: Dictionary with agent information
        """
        return {
            "agent_type": self.__class__.__name__,
            "action_space": str(self.action_space),
            "observation_space": str(self.observation_space),
            "device": str(self.device),
            "total_parameters": self._count_parameters(),
            "policy_parameters": sum(p.numel() for p in self.policy_net.parameters()),
            "value_parameters": sum(p.numel() for p in self.value_net.parameters()),
            "config": self.config
        }


