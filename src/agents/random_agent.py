"""
Random Agent Implementation

A simple random agent for testing the generic training infrastructure.
This agent samples random actions from the action space without any learning.

Author: Trident Island RL Team
Version: 1.0
Status: Phase 0 - Generic Infrastructure
"""

import numpy as np
from typing import Any, Dict
from .base_agent import BaseRLAgent


class RandomAgent(BaseRLAgent):
    """
    Random agent that samples actions uniformly from the action space.
    
    This agent is useful for:
    - Testing the generic training infrastructure
    - Baseline comparisons
    - Environment exploration
    """
    
    def __init__(self, action_space, observation_space):
        """
        Initialize random agent.
        
        Args:
            action_space: Environment action space
            observation_space: Environment observation space
        """
        super().__init__(action_space, observation_space)
        self.episode_count = 0
        self.step_count = 0
    
    def act(self, observation: np.ndarray, info: Dict[str, Any]) -> Any:
        """
        Sample random action from action space.
        
        Args:
            observation: Environment observation (ignored)
            info: Environment info dict (ignored)
        
        Returns:
            action: Random action from action space
        """
        self.step_count += 1
        return self.action_space.sample()
    
    def collect_experience(self, 
                          obs: np.ndarray,
                          action: Any,
                          reward: float,
                          next_obs: np.ndarray,
                          done: bool,
                          info: Dict[str, Any]) -> None:
        """
        Store experience (no-op for random agent).
        
        Args:
            obs: Current observation (ignored)
            action: Action taken (ignored)
            reward: Reward received (ignored)
            next_obs: Next observation (ignored)
            done: Episode termination flag (ignored)
            info: Environment info dict (ignored)
        """
        # Random agent doesn't learn, so we don't store experiences
        pass
    
    def update(self) -> Dict[str, float]:
        """
        Update agent parameters (no-op for random agent).
        
        Returns:
            metrics: Empty metrics dictionary
        """
        return {
            'policy_loss': 0.0,
            'value_loss': 0.0,
            'entropy': 0.0,
            'total_loss': 0.0
        }
    
    def save(self, path: str) -> None:
        """
        Save agent state (no-op for random agent).
        
        Args:
            path: File path to save to (ignored)
        """
        # Random agent has no state to save
        pass
    
    def load(self, path: str) -> None:
        """
        Load agent state (no-op for random agent).
        
        Args:
            path: File path to load from (ignored)
        """
        # Random agent has no state to load
        pass
    
    def reset(self) -> None:
        """
        Reset agent state between episodes.
        
        Increments episode counter and resets step counter.
        """
        self.episode_count += 1
        self.step_count = 0
    
    def get_info(self) -> Dict[str, Any]:
        """
        Get agent information for logging/debugging.
        
        Returns:
            info: Dictionary with agent information
        """
        base_info = super().get_info()
        base_info.update({
            'episode_count': self.episode_count,
            'step_count': self.step_count,
            'learning': False
        })
        return base_info





