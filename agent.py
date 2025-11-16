"""
Simplified Agent Interface

This module provides a simplified interface for creating and managing
RL agents for the remote W4A environment.

Author: Trident Island RL Team
Version: 1.0
Status: Phase 0 - Generic Infrastructure
"""

import torch
import numpy as np
import logging
from typing import Any, Dict, List, Optional, Tuple, Union
from pathlib import Path

# Import from our training system
from src.agents.ppo_agent import PPOAgent
from src.envs.remote_w4a_env import RemoteW4AEnv, W4AConfig


class SimpleAgent:
    """
    Simplified agent interface for easy use.
    
    This class provides a simple interface for creating and using
    RL agents without needing to understand the full training framework.
    """
    
    def __init__(self, 
                 server_url: str = "http://172.30.231.157:8000",
                 faction: str = "legacy",
                 config: Optional[Dict[str, Any]] = None,
                 logger: Optional[logging.Logger] = None):
        """
        Initialize simple agent.
        
        Args:
            server_url: W4A server URL
            faction: Faction to use
            config: Agent configuration
            logger: Optional logger
        """
        self.logger = logger or logging.getLogger(__name__)
        
        # Default configuration
        self.config = config or {
            "hidden_sizes": [128, 128],
            "activation": "tanh",
            "learning_rate": 3e-4,
            "gamma": 0.99,
            "gae_lambda": 0.95,
            "clip_ratio": 0.2,
            "value_loss_coef": 0.5,
            "entropy_coef": 0.01,
            "max_grad_norm": 0.5,
            "n_epochs": 10,
            "batch_size": 64,
            "use_action_masking": True
        }
        
        # Create environment
        env_config = W4AConfig(
            server_url=server_url,
            faction=faction
        )
        
        self.env = RemoteW4AEnv(env_config, self.logger)
        self.agent_names = self.env.get_agent_names()
        
        # Create agents
        self.agents = {}
        for agent_name in self.agent_names:
            action_space = self.env.get_action_space(agent_name)
            observation_space = self.env.get_observation_space(agent_name)
            
            self.agents[agent_name] = PPOAgent(
                action_space=action_space,
                observation_space=observation_space,
                config=self.config,
                logger=self.logger
            )
        
        self.logger.info(f"Created {len(self.agents)} agents for faction: {faction}")
    
    def act(self, observation: Dict[str, Any], info: Dict[str, Any]) -> Dict[str, Any]:
        """
        Get actions for all agents.
        
        Args:
            observation: Environment observation
            info: Environment info
        
        Returns:
            actions: Actions for all agents
        """
        actions = {}
        for agent_name, agent in self.agents.items():
            agent_obs = observation.get(agent_name, observation)
            agent_info = info.get(agent_name, info)
            actions[agent_name] = agent.act(agent_obs, agent_info)
        
        return actions
    
    def collect_experience(self, 
                          obs: Dict[str, Any],
                          actions: Dict[str, Any],
                          rewards: Dict[str, float],
                          next_obs: Dict[str, Any],
                          dones: Dict[str, bool],
                          info: Dict[str, Any]) -> None:
        """
        Collect experience for all agents.
        
        Args:
            obs: Current observations
            actions: Actions taken
            rewards: Rewards received
            next_obs: Next observations
            dones: Done flags
            info: Environment info
        """
        for agent_name, agent in self.agents.items():
            agent.collect_experience(
                obs=obs.get(agent_name, obs),
                action=actions.get(agent_name, actions),
                reward=rewards.get(agent_name, rewards),
                next_obs=next_obs.get(agent_name, next_obs),
                done=dones.get(agent_name, dones),
                info=info.get(agent_name, info)
            )
    
    def update(self) -> Dict[str, Dict[str, float]]:
        """
        Update all agents.
        
        Returns:
            metrics: Training metrics for each agent
        """
        metrics = {}
        for agent_name, agent in self.agents.items():
            agent_metrics = agent.update()
            if agent_metrics:
                metrics[agent_name] = agent_metrics
        
        return metrics
    
    def save(self, path: str) -> None:
        """
        Save all agents.
        
        Args:
            path: Directory to save agents
        """
        save_dir = Path(path)
        save_dir.mkdir(parents=True, exist_ok=True)
        
        for agent_name, agent in self.agents.items():
            agent_path = save_dir / f"{agent_name}.pt"
            agent.save(str(agent_path))
        
        self.logger.info(f"Saved agents to: {save_dir}")
    
    def load(self, path: str) -> None:
        """
        Load all agents.
        
        Args:
            path: Directory to load agents from
        """
        load_dir = Path(path)
        
        for agent_name, agent in self.agents.items():
            agent_path = load_dir / f"{agent_name}.pt"
            if agent_path.exists():
                agent.load(str(agent_path))
                self.logger.info(f"Loaded agent: {agent_name}")
            else:
                self.logger.warning(f"Agent file not found: {agent_path}")
    
    def reset(self) -> None:
        """Reset all agents."""
        for agent in self.agents.values():
            agent.reset()
    
    def set_training_mode(self, training: bool) -> None:
        """Set training mode for all agents."""
        for agent in self.agents.values():
            agent.set_training_mode(training)
    
    def get_info(self) -> Dict[str, Any]:
        """Get information about all agents."""
        info = {
            "num_agents": len(self.agents),
            "agent_names": list(self.agents.keys()),
            "config": self.config
        }
        
        for agent_name, agent in self.agents.items():
            info[f"{agent_name}_info"] = agent.get_info()
        
        return info
    
    def close(self) -> None:
        """Close environment and cleanup."""
        if hasattr(self, 'env'):
            self.env.close()
        self.logger.info("SimpleAgent closed")


def create_agent(server_url: str = "http://172.30.231.157:8000",
                 faction: str = "legacy",
                 config: Optional[Dict[str, Any]] = None) -> SimpleAgent:
    """
    Create a simple agent instance.
    
    Args:
        server_url: W4A server URL
        faction: Faction to use
        config: Agent configuration
    
    Returns:
        agent: SimpleAgent instance
    """
    return SimpleAgent(server_url=server_url, faction=faction, config=config)


# Example usage
if __name__ == "__main__":
    # Create agent
    agent = create_agent()
    
    # Get agent info
    info = agent.get_info()
    print(f"Agent info: {info}")
    
    # Close agent
    agent.close()


