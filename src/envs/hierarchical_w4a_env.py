"""
Hierarchical W4A Environment Wrapper

This wrapper adapts the HTTPW4AEnv to work with the TridentHierarchicalAgent
by handling the multi-agent observation format and converting it to the
single-agent format expected by the hierarchical agent.

Author: Trident Island RL Team
Version: 1.0
Status: Competition Ready
"""

import numpy as np
import gymnasium as gym
from typing import Dict, Any, Tuple, Optional
import logging

from src.envs.http_w4a_env import HTTPW4AEnv, W4AConfig

class HierarchicalW4AEnv:
    """
    Wrapper for HTTPW4AEnv that adapts it for TridentHierarchicalAgent.
    
    This wrapper:
    1. Converts multi-agent observations to single-agent format
    2. Handles the regime detection observation structure
    3. Provides a single-agent interface for the hierarchical agent
    """
    
    def __init__(self, env_config: W4AConfig):
        """
        Initialize hierarchical environment wrapper.
        
        Args:
            env_config: W4A environment configuration
        """
        # Create the underlying HTTP environment
        self.http_env = HTTPW4AEnv(env_config)
        
        self.logger = logging.getLogger(__name__)
        
        # Store agent name (we'll use the first available agent)
        self.agent_name = None
        
        # Create single-agent observation and action spaces
        self.observation_space = self._create_observation_space()
        self.action_space = self._create_action_space()
        
        self.logger.info("HierarchicalW4AEnv wrapper initialized")
    
    def _create_observation_space(self) -> gym.Space:
        """Create single-agent observation space."""
        # Use the first agent's observation space as template
        if hasattr(self.http_env, 'observation_space') and self.http_env.observation_space:
            first_agent = list(self.http_env.observation_space.keys())[0]
            return self.http_env.observation_space[first_agent]
        else:
            # Fallback: create a default observation space
            return gym.spaces.Box(
                low=-np.inf,
                high=np.inf,
                shape=(2051,),
                dtype=np.float32
            )
    
    def _create_action_space(self) -> gym.Space:
        """Create single-agent action space."""
        # Use the first agent's action space as template
        if hasattr(self.http_env, 'action_space') and self.http_env.action_space:
            first_agent = list(self.http_env.action_space.keys())[0]
            return self.http_env.action_space[first_agent]
        else:
            # Fallback: create a default action space
            return gym.spaces.Box(
                low=-np.inf,
                high=np.inf,
                shape=(13,),
                dtype=np.float32
            )
    
    def create(self) -> bool:
        """Create environment on server."""
        success = self.http_env.create()
        if success:
            # Set the agent name to the first available agent
            if hasattr(self.http_env, 'agent_names') and self.http_env.agent_names:
                self.agent_name = self.http_env.agent_names[0]
                self.logger.info(f"Using agent: {self.agent_name}")
        return success
    
    def reset(self, seed: Optional[int] = None, options: Optional[Dict] = None) -> Tuple[np.ndarray, Dict]:
        """
        Reset environment and return single-agent observation.
        
        Returns:
            observation: Single-agent observation as numpy array
            info: Environment info dict
        """
        # Reset the underlying environment
        obs_dict, info = self.http_env.reset(seed=seed, options=options)
        
        # Convert multi-agent observation to single-agent format
        if self.agent_name and self.agent_name in obs_dict:
            observation = obs_dict[self.agent_name]
        else:
            # Use the first available agent's observation
            first_agent = list(obs_dict.keys())[0]
            observation = obs_dict[first_agent]
            self.agent_name = first_agent
        
        # Ensure observation is a numpy array
        if not isinstance(observation, np.ndarray):
            observation = np.array(observation, dtype=np.float32)
        
        # Add regime detection info to the info dict
        info['agent_name'] = self.agent_name
        info['regime_detection'] = {
            'obs_dim': len(observation),
            'max_entities': 20,
            'max_target_groups': 10
        }
        
        return observation, info
    
    def step(self, action: np.ndarray) -> Tuple[np.ndarray, float, bool, bool, Dict]:
        """
        Step environment with single-agent action.
        
        Args:
            action: Single-agent action as numpy array
        
        Returns:
            observation: Next observation
            reward: Reward value
            terminated: Episode termination flag
            truncated: Episode truncation flag
            info: Environment info dict
        """
        # Convert single-agent action to multi-agent format
        action_dict = {self.agent_name: action.tolist()}
        
        # Step the underlying environment
        obs_dict, rewards, terminations, truncations, info = self.http_env.step(action_dict)
        
        # Convert multi-agent observation to single-agent format
        if self.agent_name in obs_dict:
            observation = obs_dict[self.agent_name]
        else:
            # Use the first available agent's observation
            first_agent = list(obs_dict.keys())[0]
            observation = obs_dict[first_agent]
        
        # Ensure observation is a numpy array
        if not isinstance(observation, np.ndarray):
            observation = np.array(observation, dtype=np.float32)
        
        # Get reward for the current agent
        reward = rewards.get(self.agent_name, 0.0)
        
        # Get termination and truncation flags
        terminated = terminations.get(self.agent_name, False)
        truncated = truncations.get(self.agent_name, False)
        
        # Add regime detection info to the info dict
        info['agent_name'] = self.agent_name
        info['regime_detection'] = {
            'obs_dim': len(observation),
            'max_entities': 20,
            'max_target_groups': 10
        }
        
        return observation, reward, terminated, truncated, info
    
    def close(self):
        """Close the environment."""
        if hasattr(self.http_env, 'close'):
            self.http_env.close()
    
    def render(self, mode: str = "human") -> Optional[np.ndarray]:
        """Render the environment."""
        if hasattr(self.http_env, 'render'):
            return self.http_env.render(mode)
        return None
    
    def seed(self, seed: Optional[int] = None) -> None:
        """Set random seed."""
        if hasattr(self.http_env, 'seed'):
            self.http_env.seed(seed)
