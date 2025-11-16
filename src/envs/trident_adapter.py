
"""
Trident Island Environment Adapter

This adapter wraps the w4a environment to work with our training framework.
"""

import gymnasium as gym
import numpy as np
from typing import Dict, Any, Tuple, Optional
import logging

class TridentIslandAdapter(gym.Wrapper):
    """
    Adapter for Trident Island environment.
    
    This wrapper:
    1. Handles environment creation and configuration
    2. Processes observations into our expected format
    3. Applies reward shaping based on victory conditions
    4. Enforces action masking
    5. Provides additional monitoring info
    """
    
    def __init__(self, config: Dict[str, Any]):
        """
        Initialize the adapter.
        
        Args:
            config: Configuration dictionary
        """
        # Try to create the environment
        try:
            import w4a
            self.base_env = w4a.make()
        except Exception as e:
            raise RuntimeError(f"Failed to create w4a environment: {e}")
        
        super().__init__(self.base_env)
        
        self.config = config
        self.logger = logging.getLogger(__name__)
        
        # Environment properties
        self.episode_count = 0
        self.timestep_count = 0
        self.episode_reward = 0.0
        
        # Reward shaping
        self.reward_shaping = config.get('reward_shaping', {})
        self.enabled = self.reward_shaping.get('enabled', True)
        
        self.logger.info("TridentIslandAdapter initialized")
    
    def reset(self, **kwargs) -> Tuple[np.ndarray, Dict[str, Any]]:
        """Reset the environment and return initial observation."""
        obs, info = self.env.reset(**kwargs)
        
        # Process observation
        processed_obs = self._process_observation(obs)
        
        # Reset episode tracking
        self.episode_count += 1
        self.timestep_count = 0
        self.episode_reward = 0.0
        
        # Add processed observation to info
        info['processed_obs'] = processed_obs
        info['episode_count'] = self.episode_count
        
        return obs, info
    
    def step(self, action) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        """Take a step in the environment."""
        # Validate action if needed
        action = self._validate_action(action)
        
        # Take step
        obs, reward, terminated, truncated, info = self.env.step(action)
        
        # Process observation
        processed_obs = self._process_observation(obs)
        info['processed_obs'] = processed_obs
        
        # Apply reward shaping
        if self.enabled:
            shaped_reward = self._shape_reward(reward, obs, info)
            info['raw_reward'] = reward
            info['shaped_reward'] = shaped_reward
            total_reward = reward + shaped_reward
        else:
            total_reward = reward
        
        # Update tracking
        self.timestep_count += 1
        self.episode_reward += total_reward
        
        # Add episode info
        info['episode_reward'] = self.episode_reward
        info['timestep_count'] = self.timestep_count
        
        return obs, total_reward, terminated, truncated, info
    
    def _process_observation(self, obs: np.ndarray) -> Dict[str, np.ndarray]:
        """Process raw observation into structured format."""
        # This will be implemented based on actual environment structure
        return {
            'raw_obs': obs,
            'processed': True
        }
    
    def _validate_action(self, action) -> Any:
        """Validate and potentially fix action."""
        # This will be implemented based on actual action space
        return action
    
    def _shape_reward(self, reward: float, obs: np.ndarray, info: Dict[str, Any]) -> float:
        """Apply reward shaping based on victory conditions."""
        # This will be implemented based on game mechanics
        return 0.0
    
    def get_environment_info(self) -> Dict[str, Any]:
        """Get information about the environment."""
        return {
            'env_type': 'TridentIsland',
            'episode_count': self.episode_count,
            'timestep_count': self.timestep_count,
            'observation_space': str(self.observation_space),
            'action_space': str(self.action_space)
        }
