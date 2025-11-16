"""
Reusable RL Components

This module contains reusable components for reinforcement learning that work
across different environments and agent types.

Author: Trident Island RL Team
Version: 1.0
Status: Phase 0 - Generic Infrastructure
"""

import numpy as np
import torch
import torch.nn as nn
from typing import List, Tuple, Dict, Any, Optional
import random


def calculate_gae(
    rewards: List[float],
    values: List[float],
    dones: List[bool],
    next_value: float,
    gamma: float = 0.99,
    gae_lambda: float = 0.95
) -> Tuple[List[float], List[float]]:
    """
    Calculate Generalized Advantage Estimation (GAE).
    
    This is environment-agnostic and works with any reward structure.
    
    Args:
        rewards: List of rewards for each timestep
        values: List of value estimates for each timestep
        dones: List of done flags for each timestep
        next_value: Value estimate for the next state (for bootstrap)
        gamma: Discount factor
        gae_lambda: GAE lambda parameter
    
    Returns:
        advantages: List of advantage estimates
        returns: List of return estimates
    """
    advantages = []
    returns = []
    gae = 0
    
    # Calculate advantages backward through time
    for t in reversed(range(len(rewards))):
        if t == len(rewards) - 1:
            next_value_t = next_value
        else:
            next_value_t = values[t + 1]
        
        # TD error
        delta = rewards[t] + gamma * next_value_t * (1 - dones[t]) - values[t]
        
        # GAE
        gae = delta + gamma * gae_lambda * (1 - dones[t]) * gae
        advantages.insert(0, gae)
    
    # Calculate returns
    for t in range(len(advantages)):
        returns.append(advantages[t] + values[t])
    
    return advantages, returns


def normalize_advantages(advantages: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    """
    Normalize advantages for stable training.
    
    Args:
        advantages: Array of advantage estimates
        eps: Small constant to avoid division by zero
    
    Returns:
        normalized_advantages: Normalized advantage estimates
    """
    return (advantages - advantages.mean()) / (advantages.std() + eps)


def apply_action_mask(logits: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """
    Apply action mask to logits (set invalid actions to -inf).
    
    Args:
        logits: Action logits [batch_size, num_actions]
        mask: Binary mask [batch_size, num_actions] (1=valid, 0=invalid)
    
    Returns:
        masked_logits: Masked logits
    """
    return torch.where(
        mask.bool(),
        logits,
        torch.tensor(float('-inf'), device=logits.device)
    )


class ExperienceBuffer:
    """
    Generic experience replay buffer for storing and sampling experiences.
    
    This buffer can store any type of experience and supports both
    random sampling and sequential access.
    """
    
    def __init__(self, capacity: int):
        """
        Initialize experience buffer.
        
        Args:
            capacity: Maximum number of experiences to store
        """
        self.capacity = capacity
        self.buffer = []
        self.position = 0
    
    def push(self, experience: Dict[str, Any]) -> None:
        """
        Add experience to buffer.
        
        Args:
            experience: Dictionary containing experience data
        """
        if len(self.buffer) < self.capacity:
            self.buffer.append(experience)
        else:
            self.buffer[self.position] = experience
        self.position = (self.position + 1) % self.capacity
    
    def sample(self, batch_size: int) -> List[Dict[str, Any]]:
        """
        Sample random batch of experiences.
        
        Args:
            batch_size: Number of experiences to sample
        
        Returns:
            batch: List of sampled experiences
        """
        if len(self.buffer) < batch_size:
            return self.buffer.copy()
        
        return random.sample(self.buffer, batch_size)
    
    def sample_sequential(self, batch_size: int) -> List[Dict[str, Any]]:
        """
        Sample sequential batch of experiences.
        
        Args:
            batch_size: Number of experiences to sample
        
        Returns:
            batch: List of sequentially sampled experiences
        """
        if len(self.buffer) < batch_size:
            return self.buffer.copy()
        
        start_idx = random.randint(0, len(self.buffer) - batch_size)
        return self.buffer[start_idx:start_idx + batch_size]
    
    def clear(self) -> None:
        """Clear the buffer."""
        self.buffer.clear()
        self.position = 0
    
    def __len__(self) -> int:
        """Return current buffer size."""
        return len(self.buffer)
    
    def is_full(self) -> bool:
        """Check if buffer is full."""
        return len(self.buffer) == self.capacity


class TrajectoryBuffer:
    """
    Buffer for storing complete trajectories (episodes).
    
    This is useful for on-policy algorithms like PPO that need
    complete trajectories for training.
    """
    
    def __init__(self):
        """Initialize trajectory buffer."""
        self.trajectories = []
        self.current_trajectory = []
    
    def add_step(self, obs: np.ndarray, action: Any, reward: float, 
                 next_obs: np.ndarray, done: bool, info: Dict[str, Any]) -> None:
        """
        Add a single step to the current trajectory.
        
        Args:
            obs: Current observation
            action: Action taken
            reward: Reward received
            next_obs: Next observation
            done: Episode termination flag
            info: Environment info dict
        """
        step = {
            'obs': obs,
            'action': action,
            'reward': reward,
            'next_obs': next_obs,
            'done': done,
            'info': info
        }
        self.current_trajectory.append(step)
        
        if done:
            self.trajectories.append(self.current_trajectory.copy())
            self.current_trajectory.clear()
    
    def get_trajectories(self) -> List[List[Dict[str, Any]]]:
        """
        Get all stored trajectories.
        
        Returns:
            trajectories: List of trajectories
        """
        return self.trajectories.copy()
    
    def clear(self) -> None:
        """Clear all trajectories."""
        self.trajectories.clear()
        self.current_trajectory.clear()
    
    def __len__(self) -> int:
        """Return number of complete trajectories."""
        return len(self.trajectories)


def compute_returns(rewards: List[float], gamma: float = 0.99) -> List[float]:
    """
    Compute discounted returns from rewards.
    
    Args:
        rewards: List of rewards
        gamma: Discount factor
    
    Returns:
        returns: List of discounted returns
    """
    returns = []
    running_return = 0
    
    for reward in reversed(rewards):
        running_return = reward + gamma * running_return
        returns.insert(0, running_return)
    
    return returns


def compute_advantages(rewards: List[float], values: List[float], 
                      gamma: float = 0.99, gae_lambda: float = 0.95) -> List[float]:
    """
    Compute advantages using GAE.
    
    Args:
        rewards: List of rewards
        values: List of value estimates
        gamma: Discount factor
        gae_lambda: GAE lambda parameter
    
    Returns:
        advantages: List of advantage estimates
    """
    advantages = []
    gae = 0
    
    for t in reversed(range(len(rewards))):
        if t == len(rewards) - 1:
            next_value = 0  # Terminal state
        else:
            next_value = values[t + 1]
        
        delta = rewards[t] + gamma * next_value - values[t]
        gae = delta + gamma * gae_lambda * gae
        advantages.insert(0, gae)
    
    return advantages


def flatten_dict_actions(actions: List[Dict[str, Any]]) -> Dict[str, List[Any]]:
    """
    Flatten list of dictionary actions into separate lists.
    
    Args:
        actions: List of action dictionaries
    
    Returns:
        flattened: Dictionary with separate lists for each action component
    """
    if not actions:
        return {}
    
    flattened = {}
    for key in actions[0].keys():
        flattened[key] = [action[key] for action in actions]
    
    return flattened


def unflatten_dict_actions(flattened: Dict[str, List[Any]]) -> List[Dict[str, Any]]:
    """
    Unflatten separate lists back into list of action dictionaries.
    
    Args:
        flattened: Dictionary with separate lists for each action component
    
    Returns:
        actions: List of action dictionaries
    """
    if not flattened:
        return []
    
    actions = []
    num_actions = len(next(iter(flattened.values())))
    
    for i in range(num_actions):
        action = {key: values[i] for key, values in flattened.items()}
        actions.append(action)
    
    return actions





