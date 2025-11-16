#!/usr/bin/env python3
"""
HTTP-based W4A Environment Wrapper

A simple HTTP client that mimics the RemoteW4AEnv interface
but uses direct HTTP requests for maximum stability.
"""

import requests
import numpy as np
import time
import logging
from typing import Dict, Any, Tuple, Optional
import gymnasium as gym
from dataclasses import dataclass

@dataclass
class W4AConfig:
    """W4A configuration"""
    server_url: str = "http://192.168.4.29:8000"
    timeout: float = 30.0
    max_retries: int = 3
    retry_delay: float = 1.0
    faction: str = "legacy"
    action_mode: str = "rl"

class HTTPW4AEnv:
    """HTTP-based W4A environment that mimics Gymnasium interface"""
    
    def __init__(self, config: W4AConfig):
        self.config = config
        self.env_id = None
        self.agent_names = ['legacy', 'dynasty']
        self.logger = logging.getLogger(__name__)
        
        # Create spaces
        self.observation_space = gym.spaces.Dict({
            agent: gym.spaces.Box(
                low=-np.inf, 
                high=np.inf, 
                shape=(2051,), 
                dtype=np.float32
            ) for agent in self.agent_names
        })
        
        self.action_space = gym.spaces.Dict({
            agent: gym.spaces.Box(
                low=-np.inf, 
                high=np.inf, 
                shape=(13,), 
                dtype=np.float32
            ) for agent in self.agent_names
        })
        
        self.metadata = {}
        self.spec = None
        
    def reset(self, seed: Optional[int] = None, options: Optional[Dict] = None) -> Tuple[Dict[str, np.ndarray], Dict]:
        """Reset the environment"""
        try:
            reset_data = {'env_id': self.env_id}
            response = requests.post(
                f"{self.config.server_url}/env/reset", 
                json=reset_data, 
                timeout=self.config.timeout
            )
            
            if response.status_code == 200:
                data = response.json()
                observations = {}
                for agent, obs in data.get('observations', {}).items():
                    observations[agent] = np.array(obs, dtype=np.float32)
                return observations, {}
            else:
                raise RuntimeError(f"Reset failed: {response.status_code} - {response.text}")
                
        except Exception as e:
            self.logger.error(f"Reset error: {e}")
            raise
    
    def step(self, actions: Dict[str, np.ndarray]) -> Tuple[Dict[str, np.ndarray], Dict[str, float], Dict[str, bool], Dict[str, bool], Dict[str, Any]]:
        """Step the environment"""
        try:
            # Convert numpy arrays to lists for JSON serialization
            actions_list = {}
            for agent, action in actions.items():
                if hasattr(action, 'tolist'):
                    actions_list[agent] = action.tolist()
                else:
                    actions_list[agent] = action
            
            step_data = {
                'env_id': self.env_id,
                'actions': actions_list
            }
            
            response = requests.post(
                f"{self.config.server_url}/env/step", 
                json=step_data, 
                timeout=self.config.timeout
            )
            
            if response.status_code == 200:
                data = response.json()
                
                # Convert observations to numpy arrays
                observations = {}
                for agent, obs in data.get('observations', {}).items():
                    observations[agent] = np.array(obs, dtype=np.float32)
                
                # Extract rewards, terminations, truncations
                rewards = data.get('rewards', {})
                terminations = data.get('terminations', {})
                truncations = data.get('truncations', {})
                infos = data.get('infos', {})
                
                # Small delay for stability
                time.sleep(0.05)
                
                return observations, rewards, terminations, truncations, infos
            else:
                raise RuntimeError(f"Step failed: {response.status_code} - {response.text}")
                
        except Exception as e:
            self.logger.error(f"Step error: {e}")
            raise
    
    def close(self):
        """Close the environment"""
        if self.env_id:
            try:
                close_data = {'env_id': self.env_id}
                response = requests.post(
                    f"{self.config.server_url}/env/close", 
                    json=close_data, 
                    timeout=5
                )
                self.logger.info(f"Environment closed: {response.status_code}")
            except Exception as e:
                self.logger.error(f"Close error: {e}")
    
    def create(self) -> bool:
        """Create a new environment"""
        try:
            create_data = {
                'faction': self.config.faction, 
                'action_mode': self.config.action_mode, 
                'config': {}
            }
            
            response = requests.post(
                f"{self.config.server_url}/env/create", 
                json=create_data, 
                timeout=self.config.timeout
            )
            
            if response.status_code == 200:
                data = response.json()
                self.env_id = data['env_id']
                self.logger.info(f"Environment created: {self.env_id}")
                return True
            else:
                self.logger.error(f"Create failed: {response.status_code} - {response.text}")
                return False
                
        except Exception as e:
            self.logger.error(f"Create error: {e}")
            return False
    
    def render(self, mode: str = "human") -> Optional[np.ndarray]:
        """Render the environment (not implemented)"""
        return None
    
    def seed(self, seed: Optional[int] = None) -> None:
        """Set random seed (not implemented)"""
        pass
    
    def get_action_space(self, agent_name: str) -> gym.Space:
        """Get action space for a specific agent"""
        return self.action_space[agent_name]
    
    def get_observation_space(self, agent_name: str) -> gym.Space:
        """Get observation space for a specific agent"""
        return self.observation_space[agent_name]
    
    def get_agent_names(self) -> list:
        """Get list of agent names"""
        return self.agent_names
