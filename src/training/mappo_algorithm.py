"""
Multi-Agent Proximal Policy Optimization (MAPPO) Algorithm

This module implements the MAPPO algorithm for multi-agent reinforcement learning
with centralized training and decentralized execution.

Author: Trident Island RL Team
Version: 1.0
Status: Phase 0 - Generic Infrastructure
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Dict, List, Tuple, Any, Optional
import logging

from src.utils.rl_components import (
    calculate_gae, normalize_advantages, apply_action_mask,
    ExperienceBuffer, TrajectoryBuffer
)


class CentralizedCritic(nn.Module):
    """
    Centralized critic network for MAPPO.
    
    Takes global state and individual observations to estimate
    centralized value function for each agent.
    """
    
    def __init__(self, 
                 global_state_dim: int,
                 agent_obs_dim: int,
                 num_agents: int,
                 hidden_sizes: List[int] = [64, 64],
                 activation: str = 'tanh'):
        """
        Initialize centralized critic.
        
        Args:
            global_state_dim: Dimension of global state
            agent_obs_dim: Dimension of individual agent observation
            num_agents: Number of agents
            hidden_sizes: List of hidden layer sizes
            activation: Activation function ('tanh', 'relu', 'leaky_relu')
        """
        super().__init__()
        
        self.global_state_dim = global_state_dim
        self.agent_obs_dim = agent_obs_dim
        self.num_agents = num_agents
        
        # Activation function
        if activation == 'tanh':
            self.activation = torch.tanh
        elif activation == 'relu':
            self.activation = torch.relu
        elif activation == 'leaky_relu':
            self.activation = F.leaky_relu
        else:
            raise ValueError(f"Unknown activation: {activation}")
        
        # Input dimension: global state + all agent observations
        input_dim = global_state_dim + (agent_obs_dim * num_agents)
        
        # Build network layers
        layers = []
        prev_size = input_dim
        
        for hidden_size in hidden_sizes:
            layers.append(nn.Linear(prev_size, hidden_size))
            prev_size = hidden_size
        
        # Output layer (one value per agent)
        layers.append(nn.Linear(prev_size, num_agents))
        
        self.network = nn.ModuleList(layers)
        
    def forward(self, global_state: torch.Tensor, 
                agent_observations: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through centralized critic.
        
        Args:
            global_state: Global state tensor [batch_size, global_state_dim]
            agent_observations: Agent observations [batch_size, num_agents, agent_obs_dim]
        
        Returns:
            values: Centralized value estimates [batch_size, num_agents]
        """
        batch_size = global_state.shape[0]
        
        # Flatten agent observations
        agent_obs_flat = agent_observations.view(batch_size, -1)
        
        # Concatenate global state with all agent observations
        x = torch.cat([global_state, agent_obs_flat], dim=-1)
        
        # Forward pass through network
        for layer in self.network[:-1]:
            x = self.activation(layer(x))
        
        # Output layer (no activation for value function)
        values = self.network[-1](x)
        
        return values


class MAPPOAgent(nn.Module):
    """
    Individual agent network for MAPPO.
    
    Each agent has its own policy network but shares parameters
    with other agents of the same type.
    """
    
    def __init__(self,
                 obs_dim: int,
                 action_dim: int,
                 hidden_sizes: List[int] = [64, 64],
                 activation: str = 'tanh',
                 use_action_masking: bool = True):
        """
        Initialize MAPPO agent.
        
        Args:
            obs_dim: Observation dimension
            action_dim: Action dimension
            hidden_sizes: List of hidden layer sizes
            activation: Activation function
            use_action_masking: Whether to use action masking
        """
        super().__init__()
        
        self.obs_dim = obs_dim
        self.action_dim = action_dim
        self.use_action_masking = use_action_masking
        
        # Activation function
        if activation == 'tanh':
            self.activation = torch.tanh
        elif activation == 'relu':
            self.activation = torch.relu
        elif activation == 'leaky_relu':
            self.activation = F.leaky_relu
        else:
            raise ValueError(f"Unknown activation: {activation}")
        
        # Build policy network
        layers = []
        prev_size = obs_dim
        
        for hidden_size in hidden_sizes:
            layers.append(nn.Linear(prev_size, hidden_size))
            prev_size = hidden_size
        
        # Output layer for action logits
        layers.append(nn.Linear(prev_size, action_dim))
        
        self.policy_network = nn.ModuleList(layers)
        
    def forward(self, observations: torch.Tensor, 
                action_masks: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass through policy network.
        
        Args:
            observations: Agent observations [batch_size, obs_dim]
            action_masks: Action masks [batch_size, action_dim] (1=valid, 0=invalid)
        
        Returns:
            action_logits: Action logits [batch_size, action_dim]
            action_probs: Action probabilities [batch_size, action_dim]
        """
        x = observations
        
        # Forward pass through policy network
        for layer in self.policy_network[:-1]:
            x = self.activation(layer(x))
        
        # Output layer
        action_logits = self.policy_network[-1](x)
        
        # Apply action masking if provided
        if self.use_action_masking and action_masks is not None:
            action_logits = apply_action_mask(action_logits, action_masks)
        
        # Compute action probabilities
        action_probs = F.softmax(action_logits, dim=-1)
        
        return action_logits, action_probs
    
    def get_action(self, observations: torch.Tensor,
                   action_masks: Optional[torch.Tensor] = None,
                   deterministic: bool = False) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Sample action from policy.
        
        Args:
            observations: Agent observations
            action_masks: Action masks
            deterministic: Whether to use deterministic action selection
        
        Returns:
            actions: Sampled actions
            action_logits: Action logits
            action_probs: Action probabilities
        """
        action_logits, action_probs = self.forward(observations, action_masks)
        
        if deterministic:
            actions = torch.argmax(action_probs, dim=-1)
        else:
            # Sample from categorical distribution
            dist = torch.distributions.Categorical(action_probs)
            actions = dist.sample()
        
        return actions, action_logits, action_probs


class MAPPOAlgorithm:
    """
    Multi-Agent Proximal Policy Optimization algorithm.
    
    Implements centralized training with decentralized execution (CTDE)
    for multi-agent reinforcement learning.
    """
    
    def __init__(self,
                 num_agents: int,
                 global_state_dim: int,
                 agent_obs_dim: int,
                 agent_action_dim: int,
                 config: Dict[str, Any],
                 device: str = 'cpu'):
        """
        Initialize MAPPO algorithm.
        
        Args:
            num_agents: Number of agents
            global_state_dim: Dimension of global state
            agent_obs_dim: Dimension of individual agent observation
            agent_action_dim: Dimension of individual agent action
            config: Training configuration
            device: Device to run on ('cpu' or 'cuda')
        """
        self.num_agents = num_agents
        self.global_state_dim = global_state_dim
        self.agent_obs_dim = agent_obs_dim
        self.agent_action_dim = agent_action_dim
        self.config = config
        self.device = device
        
        # Training parameters
        self.learning_rate = config.get('learning_rate', 3e-4)
        self.gamma = config.get('gamma', 0.99)
        self.gae_lambda = config.get('gae_lambda', 0.95)
        self.clip_ratio = config.get('clip_ratio', 0.2)
        self.value_loss_coef = config.get('value_loss_coef', 0.5)
        self.entropy_coef = config.get('entropy_coef', 0.01)
        self.max_grad_norm = config.get('max_grad_norm', 0.5)
        self.n_epochs = config.get('n_epochs', 10)
        self.batch_size = config.get('batch_size', 64)
        
        # Network architecture
        hidden_sizes = config.get('hidden_sizes', [64, 64])
        activation = config.get('activation', 'tanh')
        use_action_masking = config.get('use_action_masking', True)
        
        # Initialize networks
        self.centralized_critic = CentralizedCritic(
            global_state_dim=global_state_dim,
            agent_obs_dim=agent_obs_dim,
            num_agents=num_agents,
            hidden_sizes=hidden_sizes,
            activation=activation
        ).to(device)
        
        # Create agent networks (shared parameters)
        self.agent_network = MAPPOAgent(
            obs_dim=agent_obs_dim,
            action_dim=agent_action_dim,
            hidden_sizes=hidden_sizes,
            activation=activation,
            use_action_masking=use_action_masking
        ).to(device)
        
        # Optimizers
        self.critic_optimizer = torch.optim.Adam(
            self.centralized_critic.parameters(),
            lr=self.learning_rate
        )
        
        self.agent_optimizer = torch.optim.Adam(
            self.agent_network.parameters(),
            lr=self.learning_rate
        )
        
        # Experience buffers
        self.experience_buffer = ExperienceBuffer(capacity=10000)
        self.trajectory_buffer = TrajectoryBuffer()
        
        # Logging
        self.logger = logging.getLogger(__name__)
        
    def collect_experience(self,
                          global_states: torch.Tensor,
                          agent_observations: torch.Tensor,
                          actions: torch.Tensor,
                          rewards: torch.Tensor,
                          next_global_states: torch.Tensor,
                          next_agent_observations: torch.Tensor,
                          dones: torch.Tensor,
                          action_masks: Optional[torch.Tensor] = None,
                          info: Optional[Dict[str, Any]] = None):
        """
        Collect experience for training.
        
        Args:
            global_states: Global states [batch_size, global_state_dim]
            agent_observations: Agent observations [batch_size, num_agents, agent_obs_dim]
            actions: Actions taken [batch_size, num_agents]
            rewards: Rewards received [batch_size, num_agents]
            next_global_states: Next global states [batch_size, global_state_dim]
            next_agent_observations: Next agent observations [batch_size, num_agents, agent_obs_dim]
            dones: Episode termination flags [batch_size]
            action_masks: Action masks [batch_size, num_agents, action_dim]
            info: Additional information
        """
        experience = {
            'global_states': global_states,
            'agent_observations': agent_observations,
            'actions': actions,
            'rewards': rewards,
            'next_global_states': next_global_states,
            'next_agent_observations': next_agent_observations,
            'dones': dones,
            'action_masks': action_masks,
            'info': info
        }
        
        self.experience_buffer.push(experience)
    
    def compute_advantages(self, 
                          global_states: torch.Tensor,
                          agent_observations: torch.Tensor,
                          rewards: torch.Tensor,
                          dones: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Compute advantages using GAE.
        
        Args:
            global_states: Global states [batch_size, global_state_dim]
            agent_observations: Agent observations [batch_size, num_agents, agent_obs_dim]
            rewards: Rewards [batch_size, num_agents]
            dones: Done flags [batch_size]
        
        Returns:
            advantages: Advantages [batch_size, num_agents]
            returns: Returns [batch_size, num_agents]
        """
        with torch.no_grad():
            # Get current value estimates
            values = self.centralized_critic(global_states, agent_observations)
            
            # Compute advantages using GAE
            advantages = []
            returns = []
            
            for agent_idx in range(self.num_agents):
                agent_rewards = rewards[:, agent_idx].cpu().numpy()
                agent_values = values[:, agent_idx].cpu().numpy()
                agent_dones = dones.cpu().numpy()
                
                # Compute GAE for this agent
                agent_advantages, agent_returns = calculate_gae(
                    rewards=agent_rewards.tolist(),
                    values=agent_values.tolist(),
                    dones=agent_dones.tolist(),
                    next_value=0.0,  # Terminal state
                    gamma=self.gamma,
                    gae_lambda=self.gae_lambda
                )
                
                advantages.append(agent_advantages)
                returns.append(agent_returns)
            
            # Convert to tensors
            advantages = torch.tensor(advantages, dtype=torch.float32).T.to(self.device)
            returns = torch.tensor(returns, dtype=torch.float32).T.to(self.device)
            
            # Normalize advantages
            advantages = normalize_advantages(advantages)
            
            return advantages, returns
    
    def update(self) -> Dict[str, float]:
        """
        Update MAPPO networks.
        
        Returns:
            metrics: Training metrics
        """
        if len(self.experience_buffer) < self.batch_size:
            return {}
        
        # Sample batch of experiences
        batch = self.experience_buffer.sample(self.batch_size)
        
        # Convert to tensors
        global_states = torch.stack([exp['global_states'] for exp in batch]).to(self.device)
        agent_observations = torch.stack([exp['agent_observations'] for exp in batch]).to(self.device)
        actions = torch.stack([exp['actions'] for exp in batch]).to(self.device)
        rewards = torch.stack([exp['rewards'] for exp in batch]).to(self.device)
        dones = torch.stack([exp['dones'] for exp in batch]).to(self.device)
        
        # Compute advantages and returns
        advantages, returns = self.compute_advantages(
            global_states, agent_observations, rewards, dones
        )
        
        # Training metrics
        total_policy_loss = 0.0
        total_value_loss = 0.0
        total_entropy = 0.0
        
        # Multiple epochs of training
        for epoch in range(self.n_epochs):
            # Policy loss
            action_logits, action_probs = self.agent_network(
                agent_observations.view(-1, self.agent_obs_dim)
            )
            action_logits = action_logits.view(-1, self.num_agents, self.agent_action_dim)
            action_probs = action_probs.view(-1, self.num_agents, self.agent_action_dim)
            
            # Compute policy loss for each agent
            policy_loss = 0.0
            entropy = 0.0
            
            for agent_idx in range(self.num_agents):
                agent_actions = actions[:, agent_idx]
                agent_advantages = advantages[:, agent_idx]
                agent_action_probs = action_probs[:, agent_idx]
                
                # Compute log probabilities
                log_probs = F.log_softmax(action_logits[:, agent_idx], dim=-1)
                old_log_probs = log_probs.gather(1, agent_actions.unsqueeze(1)).squeeze(1)
                
                # Compute new log probabilities
                new_log_probs = log_probs.gather(1, agent_actions.unsqueeze(1)).squeeze(1)
                
                # Compute ratio
                ratio = torch.exp(new_log_probs - old_log_probs)
                
                # Compute clipped policy loss
                surr1 = ratio * agent_advantages
                surr2 = torch.clamp(ratio, 1 - self.clip_ratio, 1 + self.clip_ratio) * agent_advantages
                agent_policy_loss = -torch.min(surr1, surr2).mean()
                
                policy_loss += agent_policy_loss
                
                # Compute entropy
                agent_entropy = -(agent_action_probs * log_probs).sum(dim=-1).mean()
                entropy += agent_entropy
            
            # Value loss
            values = self.centralized_critic(global_states, agent_observations)
            value_loss = F.mse_loss(values, returns)
            
            # Total loss
            total_loss = policy_loss + self.value_loss_coef * value_loss - self.entropy_coef * entropy
            
            # Backward pass
            self.agent_optimizer.zero_grad()
            self.critic_optimizer.zero_grad()
            total_loss.backward()
            
            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(self.agent_network.parameters(), self.max_grad_norm)
            torch.nn.utils.clip_grad_norm_(self.centralized_critic.parameters(), self.max_grad_norm)
            
            # Update parameters
            self.agent_optimizer.step()
            self.critic_optimizer.step()
            
            # Accumulate metrics
            total_policy_loss += policy_loss.item()
            total_value_loss += value_loss.item()
            total_entropy += entropy.item()
        
        # Average metrics over epochs
        avg_policy_loss = total_policy_loss / self.n_epochs
        avg_value_loss = total_value_loss / self.n_epochs
        avg_entropy = total_entropy / self.n_epochs
        
        metrics = {
            'policy_loss': avg_policy_loss,
            'value_loss': avg_value_loss,
            'entropy': avg_entropy,
            'total_loss': avg_policy_loss + self.value_loss_coef * avg_value_loss - self.entropy_coef * avg_entropy
        }
        
        return metrics
    
    def get_actions(self,
                   global_state: torch.Tensor,
                   agent_observations: torch.Tensor,
                   action_masks: Optional[torch.Tensor] = None,
                   deterministic: bool = False) -> torch.Tensor:
        """
        Get actions for all agents.
        
        Args:
            global_state: Global state [global_state_dim]
            agent_observations: Agent observations [num_agents, agent_obs_dim]
            action_masks: Action masks [num_agents, action_dim]
            deterministic: Whether to use deterministic actions
        
        Returns:
            actions: Actions for all agents [num_agents]
        """
        with torch.no_grad():
            # Reshape for batch processing
            global_state = global_state.unsqueeze(0)
            agent_observations = agent_observations.unsqueeze(0)
            
            if action_masks is not None:
                action_masks = action_masks.unsqueeze(0)
            
            # Get actions
            actions, _, _ = self.agent_network.get_action(
                agent_observations.view(-1, self.agent_obs_dim),
                action_masks.view(-1, self.agent_action_dim) if action_masks is not None else None,
                deterministic=deterministic
            )
            
            # Reshape back to [num_agents]
            actions = actions.view(self.num_agents)
            
            return actions
    
    def save(self, path: str):
        """Save MAPPO model."""
        torch.save({
            'centralized_critic': self.centralized_critic.state_dict(),
            'agent_network': self.agent_network.state_dict(),
            'critic_optimizer': self.critic_optimizer.state_dict(),
            'agent_optimizer': self.agent_optimizer.state_dict(),
            'config': self.config
        }, path)
    
    def load(self, path: str):
        """Load MAPPO model."""
        checkpoint = torch.load(path, map_location=self.device)
        
        self.centralized_critic.load_state_dict(checkpoint['centralized_critic'])
        self.agent_network.load_state_dict(checkpoint['agent_network'])
        self.critic_optimizer.load_state_dict(checkpoint['critic_optimizer'])
        self.agent_optimizer.load_state_dict(checkpoint['agent_optimizer'])
        
        self.logger.info(f"MAPPO model loaded from {path}")





