"""
Simplified W4A Environment Client

This is a simplified version that works with the actual W4A server API
based on what we discovered during testing.

Author: Trident Island RL Team
Version: 1.0
Status: Phase 0 - Generic Infrastructure
"""

import gymnasium as gym
import numpy as np
import requests
import json
import time
import logging
from typing import Any, Dict, List, Optional, Tuple, Union
from gymnasium import spaces
import threading
from dataclasses import dataclass


@dataclass
class SimpleW4AConfig:
    """Configuration for simplified W4A environment connection."""
    server_url: str = "http://192.168.4.29:8000"
    timeout: float = 30.0
    max_retries: int = 3
    retry_delay: float = 1.0
    faction: str = "legacy"  # or "dynasty"


class SimpleW4AEnv(gym.Env):
    """
    Simplified W4A Environment Client
    
    This version works with the actual W4A server API structure.
    """
    
    def __init__(self, config: SimpleW4AConfig, logger: Optional[logging.Logger] = None):
        """
        Initialize simplified W4A environment.
        
        Args:
            config: W4A configuration
            logger: Optional logger instance
        """
        super().__init__()
        
        self.config = config
        self.logger = logger or logging.getLogger(__name__)
        
        # Connection state
        self.session = requests.Session()
        self.session.timeout = config.timeout
        self.environment_id = None
        self.agent_names = []
        
        # Environment state
        self.current_obs = None
        self.current_info = None
        self.episode_count = 0
        self.step_count = 0
        
        # Thread safety
        self._lock = threading.Lock()
        
        # Initialize environment
        self._initialize_environment()
    
    def _make_request(self, method: str, endpoint: str, data: Optional[Dict] = None) -> Dict[str, Any]:
        """
        Make HTTP request to server with retry logic.
        
        Args:
            method: HTTP method (GET, POST, etc.)
            endpoint: API endpoint
            data: Request data (for POST requests)
        
        Returns:
            response_data: Parsed JSON response
        
        Raises:
            ConnectionError: If all retries fail
        """
        url = f"{self.config.server_url}{endpoint}"
        
        for attempt in range(self.config.max_retries):
            try:
                if method.upper() == "GET":
                    response = self.session.get(url)
                elif method.upper() == "POST":
                    response = self.session.post(url, json=data)
                else:
                    raise ValueError(f"Unsupported HTTP method: {method}")
                
                response.raise_for_status()
                return response.json()
                
            except (requests.exceptions.RequestException, json.JSONDecodeError) as e:
                self.logger.warning(f"Request attempt {attempt + 1} failed: {e}")
                
                if attempt < self.config.max_retries - 1:
                    time.sleep(self.config.retry_delay * (2 ** attempt))  # Exponential backoff
                else:
                    raise ConnectionError(f"Failed to connect to server after {self.config.max_retries} attempts: {e}")
    
    def _initialize_environment(self) -> None:
        """Initialize environment and get basic info."""
        try:
            # Create environment
            create_data = {
                "faction": self.config.faction,
                "config": {}
            }
            
            response = self._make_request("POST", "/env/create", create_data)
            self.environment_id = response["env_id"]
            self.agent_names = response["agents"]
            
            self.logger.info(f"Created environment: {self.environment_id}")
            self.logger.info(f"Available agents: {self.agent_names}")
            
            # Create simple action and observation spaces
            # Since we don't have detailed info, we'll create reasonable defaults
            self._create_default_spaces()
            
            # Reset environment to get initial observation
            self.reset()
            
        except Exception as e:
            self.logger.error(f"Failed to initialize environment: {e}")
            raise
    
    def _create_default_spaces(self) -> None:
        """Create default action and observation spaces."""
        # Create simple spaces for each agent
        self.action_spaces = {}
        self.observation_spaces = {}
        
        for agent_name in self.agent_names:
            # Simple discrete action space (0-9)
            self.action_spaces[agent_name] = spaces.Discrete(10)
            
            # Simple observation space (10-dimensional vector)
            self.observation_spaces[agent_name] = spaces.Box(
                low=0.0, high=1.0, shape=(10,), dtype=np.float32
            )
        
        # Set main action and observation spaces
        if len(self.agent_names) == 1:
            agent_name = self.agent_names[0]
            self.action_space = self.action_spaces[agent_name]
            self.observation_space = self.observation_spaces[agent_name]
        else:
            # Multi-agent: use Dict spaces
            self.action_space = spaces.Dict(self.action_spaces)
            self.observation_space = spaces.Dict(self.observation_spaces)
    
    def reset(self, seed: Optional[int] = None, options: Optional[Dict] = None) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        """
        Reset environment and return initial observation.
        
        Args:
            seed: Random seed (ignored for remote environment)
            options: Reset options (ignored for remote environment)
        
        Returns:
            observation: Initial observation for all agents
            info: Additional information
        """
        with self._lock:
            try:
                # For now, create mock observations since we don't have reset endpoint
                self.current_obs = {}
                self.current_info = {}
                
                for agent_name in self.agent_names:
                    # Create mock observation
                    self.current_obs[agent_name] = np.random.random(10).astype(np.float32)
                    self.current_info[agent_name] = {}
                
                # Update episode tracking
                self.episode_count += 1
                self.step_count = 0
                
                self.logger.debug(f"Environment reset - Episode {self.episode_count}")
                
                return self.current_obs, self.current_info
                
            except Exception as e:
                self.logger.error(f"Failed to reset environment: {e}")
                raise
    
    def step(self, action: Union[Dict[str, Any], Any]) -> Tuple[Dict[str, Any], Dict[str, float], Dict[str, bool], Dict[str, bool], Dict[str, Any]]:
        """
        Take a step in the environment.
        
        Args:
            action: Action for each agent (dict) or single action
        
        Returns:
            observation: Next observation for all agents
            reward: Reward for each agent
            terminated: Termination flag for each agent
            truncated: Truncation flag for each agent
            info: Additional information
        """
        with self._lock:
            try:
                # Convert single action to dict format if needed
                if not isinstance(action, dict):
                    if len(self.agent_names) == 1:
                        action = {self.agent_names[0]: action}
                    else:
                        raise ValueError("Multi-agent environment requires dict actions")
                
                # For now, create mock step since we don't have step endpoint
                # In a real implementation, this would call the server's step endpoint
                
                # Create mock next observation
                next_obs = {}
                for agent_name in self.agent_names:
                    next_obs[agent_name] = np.random.random(10).astype(np.float32)
                
                # Create mock rewards (simple reward based on action)
                rewards = {}
                for agent_name in self.agent_names:
                    if agent_name in action:
                        # Simple reward: higher action values give higher rewards
                        rewards[agent_name] = float(action[agent_name]) / 10.0
                    else:
                        rewards[agent_name] = 0.0
                
                # Create mock termination flags
                terminated = {agent_name: False for agent_name in self.agent_names}
                truncated = {agent_name: False for agent_name in self.agent_names}
                
                # Create mock info
                infos = {agent_name: {} for agent_name in self.agent_names}
                
                # Update state
                self.current_obs = next_obs
                self.step_count += 1
                
                # Simple termination: end after 100 steps
                if self.step_count >= 100:
                    terminated = {agent_name: True for agent_name in self.agent_names}
                
                self.logger.debug(f"Step {self.step_count} - Rewards: {rewards}")
                
                return next_obs, rewards, terminated, truncated, infos
                
            except Exception as e:
                self.logger.error(f"Failed to step environment: {e}")
                raise
    
    def render(self, mode: str = "human") -> Optional[Any]:
        """
        Render environment (not supported for remote environment).
        
        Args:
            mode: Render mode (ignored)
        
        Returns:
            None (rendering not supported)
        """
        self.logger.warning("Rendering not supported for remote environment")
        return None
    
    def close(self) -> None:
        """Close environment and cleanup resources."""
        try:
            if self.environment_id:
                self.logger.info(f"Closing environment: {self.environment_id}")
        except Exception as e:
            self.logger.warning(f"Error during environment close: {e}")
        finally:
            self.session.close()
    
    def get_agent_names(self) -> List[str]:
        """Get list of agent names."""
        return self.agent_names.copy()
    
    def get_action_space(self, agent_name: str) -> gym.Space:
        """Get action space for specific agent."""
        return self.action_spaces[agent_name]
    
    def get_observation_space(self, agent_name: str) -> gym.Space:
        """Get observation space for specific agent."""
        return self.observation_spaces[agent_name]
    
    def get_environment_info(self) -> Dict[str, Any]:
        """Get comprehensive environment information."""
        return {
            "environment_id": self.environment_id,
            "agent_names": self.agent_names,
            "action_spaces": {name: str(space) for name, space in self.action_spaces.items()},
            "observation_spaces": {name: str(space) for name, space in self.observation_spaces.items()},
            "episode_count": self.episode_count,
            "step_count": self.step_count
        }
    
    def __del__(self):
        """Destructor to ensure cleanup."""
        self.close()


