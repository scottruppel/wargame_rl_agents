"""
Remote W4A Environment Client

This module provides a client wrapper for connecting to a remote W4A wargame
environment server. It implements the Gymnasium interface for seamless
integration with RL training frameworks.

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
class W4AConfig:
    """Configuration for W4A environment connection."""
    server_url: str = "http://172.30.231.157:8000"
    timeout: float = 30.0
    max_retries: int = 3
    retry_delay: float = 1.0
    faction: str = "legacy"  # or "dynasty"
    action_mode: str = "rl"  # "rl" for RL training or "direct" for built-in agents
    environment_id: Optional[str] = None


class RemoteW4AEnv(gym.Env):
    """
    Remote W4A Environment Client
    
    This class provides a Gymnasium-compatible interface to a remote W4A
    wargame environment server. It handles all HTTP communication, error
    recovery, and data conversion.
    """
    
    def __init__(self, config: W4AConfig, logger: Optional[logging.Logger] = None):
        """
        Initialize remote W4A environment.
        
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
        self.action_spaces = {}
        self.observation_spaces = {}
        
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
                # FIXED: Reuse the same session instead of creating new ones
                if method.upper() == "GET":
                    response = self.session.get(url, timeout=self.config.timeout)
                elif method.upper() == "POST":
                    response = self.session.post(url, json=data, timeout=self.config.timeout)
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
        """Initialize environment and get action/observation spaces."""
        try:
            # Create environment with action translation mode
            create_data = {
                "faction": self.config.faction,
                "action_mode": self.config.action_mode,
                "config": {}  # Add any environment-specific config here
            }
            
            response = self._make_request("POST", "/env/create", create_data)
            self.environment_id = response["env_id"]  # Server returns 'env_id' not 'environment_id'
            self.logger.info(f"Created environment: {self.environment_id}")
            
            # Get environment info
            info_response = self._make_request("GET", f"/env/{self.environment_id}/info")
            
            # Parse agent information
            self.agent_names = info_response["agents"]  # agents is a list, not a dict
            self.logger.info(f"Agent names: {self.agent_names}")
            
            # Build action and observation spaces
            self._build_spaces(info_response)
            
            # Reset environment to get initial observation
            self.reset()
            
        except Exception as e:
            self.logger.error(f"Failed to initialize environment: {e}")
            raise
    
    def _build_spaces(self, info: Dict[str, Any]) -> None:
        """Build action and observation spaces from environment info."""
        self.action_spaces = {}
        self.observation_spaces = {}
        
        # For RL mode, the server handles action translation
        # We need to determine the action space based on what the server expects
        if self.config.action_mode == "rl":
            # RL mode: Server expects policy outputs that it translates to W4A actions
            # Server expects 13 values for discrete mode policy output
            action_dim = 13  # Server expects 13 values for RL mode
            action_space = spaces.Box(
                low=-np.inf, high=np.inf, shape=(action_dim,), dtype=np.float32
            )
        elif self.config.action_mode == "direct":
            # Direct mode: Use the original W4A action spaces
            for agent_name in self.agent_names:
                action_info = info["action_spaces"][agent_name]
                if action_info["type"] == "Discrete":
                    self.action_spaces[agent_name] = spaces.Discrete(action_info["n"])
                elif action_info["type"] == "Box":
                    self.action_spaces[agent_name] = spaces.Box(
                        low=np.array(action_info["low"]),
                        high=np.array(action_info["high"]),
                        dtype=np.float32
                    )
                elif action_info["type"] == "MultiDiscrete":
                    self.action_spaces[agent_name] = spaces.MultiDiscrete(action_info["nvec"])
                elif action_info["type"] == "Dict":
                    # Handle dict action spaces
                    dict_spaces = {}
                    for key, space_info in action_info["spaces"].items():
                        dict_spaces[key] = self._deserialize_space(space_info)
                    self.action_spaces[agent_name] = spaces.Dict(dict_spaces)
                else:
                    raise ValueError(f"Unsupported action space type: {action_info['type']}")
        else:
            raise ValueError(f"Unsupported action mode: {self.config.action_mode}")
        
        # Build observation spaces
        for agent_name in self.agent_names:
            # For RL mode, use the same action space for all agents
            if self.config.action_mode == "rl":
                self.action_spaces[agent_name] = action_space
            
            # Build observation space from server info
            obs_info = info["observation_spaces"][agent_name]
            if obs_info["type"] == "Box":
                self.observation_spaces[agent_name] = spaces.Box(
                    low=np.array(obs_info["low"]),
                    high=np.array(obs_info["high"]),
                    shape=tuple(obs_info["shape"]),
                    dtype=np.float32
                )
            elif obs_info["type"] == "Discrete":
                self.observation_spaces[agent_name] = spaces.Discrete(obs_info["n"])
            elif obs_info["type"] == "Dict":
                # Handle dict observation spaces
                dict_spaces = {}
                for key, space_info in obs_info["spaces"].items():
                    dict_spaces[key] = self._deserialize_space(space_info)
                self.observation_spaces[agent_name] = spaces.Dict(dict_spaces)
            else:
                raise ValueError(f"Unsupported observation space type: {obs_info['type']}")
        
        # Set main action and observation spaces (for single-agent compatibility)
        if len(self.agent_names) == 1:
            agent_name = self.agent_names[0]
            self.action_space = self.action_spaces[agent_name]
            self.observation_space = self.observation_spaces[agent_name]
        else:
            # Multi-agent: use Dict spaces
            self.action_space = spaces.Dict(self.action_spaces)
            self.observation_space = spaces.Dict(self.observation_spaces)
    
    def _deserialize_space(self, space_info: Dict[str, Any]) -> gym.Space:
        """Deserialize a space from server response."""
        if space_info["type"] == "Discrete":
            return spaces.Discrete(space_info["n"])
        elif space_info["type"] == "Box":
            return spaces.Box(
                low=np.array(space_info["low"]),
                high=np.array(space_info["high"]),
                shape=tuple(space_info["shape"]),
                dtype=np.float32
            )
        elif space_info["type"] == "MultiDiscrete":
            return spaces.MultiDiscrete(space_info["nvec"])
        elif space_info["type"] == "Dict":
            dict_spaces = {}
            for key, sub_space_info in space_info["spaces"].items():
                dict_spaces[key] = self._deserialize_space(sub_space_info)
            return spaces.Dict(dict_spaces)
        else:
            raise ValueError(f"Unsupported space type: {space_info['type']}")
    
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
                # Reset environment - using correct endpoint
                reset_data = {"env_id": self.environment_id, "seed": seed} if seed is not None else {"env_id": self.environment_id}
                response = self._make_request("POST", "/env/reset", reset_data)
                
                # Store observation and info - convert observations to numpy arrays
                self.current_obs = {}
                for agent_name, obs in response["observations"].items():
                    self.current_obs[agent_name] = np.array(obs, dtype=np.float32)
                self.current_info = response.get("infos", {})
                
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
                
                # Validate action format
                for agent_name in self.agent_names:
                    if agent_name not in action:
                        raise ValueError(f"Missing action for agent: {agent_name}")
                
                # Send step request - using correct endpoint
                # Convert numpy arrays to lists for JSON serialization
                serializable_actions = {}
                for agent_name, agent_action in action.items():
                    if isinstance(agent_action, np.ndarray):
                        serializable_actions[agent_name] = agent_action.tolist()
                    else:
                        serializable_actions[agent_name] = agent_action
                
                step_data = {
                    "env_id": self.environment_id,
                    "actions": serializable_actions
                }
                response = self._make_request("POST", "/env/step", step_data)
                
                # Update state - convert observations to numpy arrays
                self.current_obs = {}
                for agent_name, obs in response["observations"].items():
                    self.current_obs[agent_name] = np.array(obs, dtype=np.float32)
                
                rewards = response["rewards"]
                terminated = response["terminations"]  # Server returns "terminations"
                truncated = response["truncations"]    # Server returns "truncations"
                infos = response.get("infos", {})
                
                # Update step tracking
                self.step_count += 1
                
                self.logger.debug(f"Step {self.step_count} - Rewards: {rewards}")
                
                return self.current_obs, rewards, terminated, truncated, infos
                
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
                # Note: Server might not have a close endpoint
                # This is a placeholder for cleanup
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


class W4AEnvironmentManager:
    """
    Manager for multiple W4A environment instances.
    
    This class helps manage multiple environment instances for parallel
    training or evaluation.
    """
    
    def __init__(self, base_config: W4AConfig, num_envs: int = 1, logger: Optional[logging.Logger] = None):
        """
        Initialize environment manager.
        
        Args:
            base_config: Base configuration for environments
            num_envs: Number of environments to create
            logger: Optional logger instance
        """
        self.base_config = base_config
        self.num_envs = num_envs
        self.logger = logger or logging.getLogger(__name__)
        
        self.environments = []
        self._create_environments()
    
    def _create_environments(self) -> None:
        """Create multiple environment instances."""
        for i in range(self.num_envs):
            config = W4AConfig(
                server_url=self.base_config.server_url,
                timeout=self.base_config.timeout,
                max_retries=self.base_config.max_retries,
                retry_delay=self.base_config.retry_delay,
                faction=self.base_config.faction
            )
            
            env = RemoteW4AEnv(config, self.logger)
            self.environments.append(env)
            
            self.logger.info(f"Created environment {i+1}/{self.num_envs}")
    
    def get_environment(self, index: int) -> RemoteW4AEnv:
        """Get environment by index."""
        return self.environments[index]
    
    def close_all(self) -> None:
        """Close all environments."""
        for env in self.environments:
            env.close()
        self.environments.clear()
    
    def __len__(self) -> int:
        """Get number of environments."""
        return len(self.environments)
    
    def __del__(self):
        """Destructor to ensure cleanup."""
        self.close_all()
