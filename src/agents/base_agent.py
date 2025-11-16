"""
Base RL Agent Interface

This module defines the abstract base class for all reinforcement learning agents.
All agents must implement this interface to work with the GenericRLTrainer.

Author: Trident Island RL Team
Version: 1.0
Status: Phase 0 - Generic Infrastructure
"""

from abc import ABC, abstractmethod
from typing import Any, Dict, Optional
import numpy as np


class BaseRLAgent(ABC):
    """
    Abstract base class for RL agents.
    
    All agents must implement this interface to work with the GenericRLTrainer.
    This ensures consistent behavior across different agent types and enables
    easy swapping of agents for experimentation.
    """
    
    def __init__(self, action_space, observation_space):
        """
        Initialize the agent.
        
        Args:
            action_space: Environment action space
            observation_space: Environment observation space
        """
        self.action_space = action_space
        self.observation_space = observation_space
    
    @abstractmethod
    def act(self, observation: np.ndarray, info: Dict[str, Any]) -> Any:
        """
        Select action given observation and info.
        
        Args:
            observation: Environment observation
            info: Environment info dict (may contain valid action masks)
        
        Returns:
            action: Action in environment's action space format
        """
        pass
    
    @abstractmethod
    def collect_experience(self, 
                          obs: np.ndarray,
                          action: Any,
                          reward: float,
                          next_obs: np.ndarray,
                          done: bool,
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
        pass
    
    @abstractmethod
    def update(self) -> Dict[str, float]:
        """
        Update agent parameters using collected experiences.
        
        Returns:
            metrics: Dictionary of training metrics (loss, etc.)
        """
        pass
    
    @abstractmethod
    def save(self, path: str) -> None:
        """
        Save agent state to disk.
        
        Args:
            path: File path to save to
        """
        pass
    
    @abstractmethod
    def load(self, path: str) -> None:
        """
        Load agent state from disk.
        
        Args:
            path: File path to load from
        """
        pass
    
    @abstractmethod
    def reset(self) -> None:
        """
        Reset agent state between episodes (if needed).
        
        This is called at the start of each new episode to ensure
        the agent starts with a clean state.
        """
        pass
    
    def get_info(self) -> Dict[str, Any]:
        """
        Get agent information for logging/debugging.
        
        Returns:
            info: Dictionary with agent information
        """
        return {
            'agent_type': self.__class__.__name__,
            'action_space': str(self.action_space),
            'observation_space': str(self.observation_space)
        }





