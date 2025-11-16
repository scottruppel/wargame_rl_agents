#!/usr/bin/env python3
"""
Robust HTTP-based RL Training Script
Designed for long overnight training runs (7+ hours)
Uses direct HTTP requests for maximum stability
"""

import requests
import json
import numpy as np
import time
import sys
import os
import logging
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass
from datetime import datetime, timedelta
import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Normal
import threading
import signal

# Add project paths
sys.path.append('/home/scott/wargame')
from src.agents.ppo_agent import PPOAgent
from src.utils.remote_training_utils import setup_logging

@dataclass
class TrainingConfig:
    """Training configuration"""
    server_url: str = "http://192.168.4.29:8000"
    max_episodes: int = 1000
    max_steps_per_episode: int = 500
    learning_rate: float = 3e-4
    batch_size: int = 64
    update_frequency: int = 2048
    save_frequency: int = 100
    log_frequency: int = 10
    device: str = "cpu"
    delay_between_steps: float = 0.05  # 50ms delay for stability
    checkpoint_dir: str = "logs/http_training"
    experiment_name: str = "http-rl-training"

class HTTPRLTrainer:
    """Robust HTTP-based RL trainer for long training runs"""
    
    def __init__(self, config: TrainingConfig):
        self.config = config
        self.env_id = None
        self.step_count = 0
        self.episode_count = 0
        self.total_rewards = {'legacy': 0.0, 'dynasty': 0.0}
        self.episode_rewards = {'legacy': 0.0, 'dynasty': 0.0}
        self.episode_length = 0
        self.start_time = None
        self.running = True
        
        # Setup logging
        self.logger = setup_logging(log_level="INFO")
        
        # Initialize agents
        self.agents = {}
        self._initialize_agents()
        
        # Setup signal handlers for graceful shutdown
        signal.signal(signal.SIGINT, self._signal_handler)
        signal.signal(signal.SIGTERM, self._signal_handler)
        
        # Create checkpoint directory
        os.makedirs(config.checkpoint_dir, exist_ok=True)
        
    def _signal_handler(self, signum, frame):
        """Handle shutdown signals gracefully"""
        self.logger.info(f"Received signal {signum}, shutting down gracefully...")
        self.running = False
        
    def _initialize_agents(self):
        """Initialize PPO agents for both factions"""
        import gymnasium as gym
        
        # Create spaces
        obs_space = gym.spaces.Box(low=-np.inf, high=np.inf, shape=(2051,), dtype=np.float32)
        action_space = gym.spaces.Box(low=-np.inf, high=np.inf, shape=(13,), dtype=np.float32)
        
        # Agent config
        agent_config = {
            'learning_rate': self.config.learning_rate,
            'gamma': 0.99,
            'gae_lambda': 0.95,
            'clip_ratio': 0.2,
            'value_loss_coef': 0.5,
            'entropy_coef': 0.01,
            'max_grad_norm': 0.5,
            'n_epochs': 10,
            'batch_size': self.config.batch_size,
            'hidden_sizes': [128, 128],
            'activation': 'tanh',
            'action_type': 'continuous'
        }
        
        for faction in ['legacy', 'dynasty']:
            agent = PPOAgent(
                action_space=action_space,
                observation_space=obs_space,
                config=agent_config,
                logger=self.logger
            )
            self.agents[faction] = agent
            self.logger.info(f"Initialized {faction} agent")
    
    def create_environment(self) -> bool:
        """Create a new environment"""
        try:
            create_data = {
                'faction': 'legacy', 
                'action_mode': 'rl', 
                'config': {}
            }
            
            response = requests.post(
                f"{self.config.server_url}/env/create", 
                json=create_data, 
                timeout=10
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
    
    def reset_environment(self) -> bool:
        """Reset the environment"""
        try:
            reset_data = {'env_id': self.env_id}
            response = requests.post(
                f"{self.config.server_url}/env/reset", 
                json=reset_data, 
                timeout=10
            )
            
            if response.status_code == 200:
                self.episode_rewards = {'legacy': 0.0, 'dynasty': 0.0}
                self.episode_length = 0
                return True
            else:
                self.logger.error(f"Reset failed: {response.status_code} - {response.text}")
                return False
                
        except Exception as e:
            self.logger.error(f"Reset error: {e}")
            return False
    
    def step_environment(self, actions: Dict[str, List[float]]) -> Tuple[bool, Dict]:
        """Step the environment with actions"""
        try:
            step_data = {
                'env_id': self.env_id,
                'actions': actions
            }
            
            response = requests.post(
                f"{self.config.server_url}/env/step", 
                json=step_data, 
                timeout=10
            )
            
            if response.status_code == 200:
                data = response.json()
                self.step_count += 1
                self.episode_length += 1
                
                # Update rewards
                if 'rewards' in data:
                    for agent, reward in data['rewards'].items():
                        self.episode_rewards[agent] += reward
                        self.total_rewards[agent] += reward
                
                return True, data
            else:
                self.logger.error(f"Step {self.step_count + 1} failed: {response.status_code} - {response.text}")
                return False, {}
                
        except Exception as e:
            self.logger.error(f"Step {self.step_count + 1} error: {e}")
            return False, {}
    
    def close_environment(self):
        """Close the environment"""
        if self.env_id:
            try:
                close_data = {'env_id': self.env_id}
                response = requests.post(f"{self.config.server_url}/env/close", json=close_data, timeout=5)
                self.logger.info(f"Environment closed: {response.status_code}")
            except Exception as e:
                self.logger.error(f"Close error: {e}")
    
    def get_agent_actions(self, observations: Dict[str, np.ndarray]) -> Dict[str, List[float]]:
        """Get actions from all agents"""
        actions = {}
        
        for faction, obs in observations.items():
            if faction in self.agents:
                # Convert observation to tensor
                obs_tensor = torch.FloatTensor(obs).unsqueeze(0)
                
                # Get action from agent
                with torch.no_grad():
                    action_dist = self.agents[faction].get_action_distribution(obs_tensor)
                    action = action_dist.sample()
                    action_np = action.squeeze(0).numpy()
                
                actions[faction] = action_np.tolist()
        
        return actions
    
    def update_agents(self, observations: Dict[str, np.ndarray], actions: Dict[str, List[float]], 
                     rewards: Dict[str, float], next_observations: Dict[str, np.ndarray], 
                     dones: Dict[str, bool]):
        """Update agents with experience"""
        for faction in self.agents.keys():
            if faction in observations and faction in actions:
                obs = torch.FloatTensor(observations[faction]).unsqueeze(0)
                action = torch.FloatTensor(actions[faction]).unsqueeze(0)
                reward = rewards.get(faction, 0.0)
                next_obs = torch.FloatTensor(next_observations[faction]).unsqueeze(0)
                done = dones.get(faction, False)
                
                # Store experience in agent's buffer
                self.agents[faction].store_experience(obs, action, reward, next_obs, done)
    
    def train_agents(self):
        """Train all agents"""
        for faction, agent in self.agents.items():
            if len(agent.experience_buffer) >= self.config.batch_size:
                agent.update()
    
    def run_episode(self) -> bool:
        """Run a single episode"""
        if not self.reset_environment():
            return False
        
        # Get initial observations
        try:
            obs_data = requests.post(
                f"{self.config.server_url}/env/reset", 
                json={'env_id': self.env_id}, 
                timeout=10
            ).json()
            
            observations = {}
            for faction, obs in obs_data.get('observations', {}).items():
                observations[faction] = np.array(obs, dtype=np.float32)
        except Exception as e:
            self.logger.error(f"Failed to get initial observations: {e}")
            return False
        
        episode_start_time = time.time()
        step_count = 0
        
        while self.running and step_count < self.config.max_steps_per_episode:
            # Get actions from agents
            actions = self.get_agent_actions(observations)
            
            # Step environment
            success, data = self.step_environment(actions)
            
            if not success:
                self.logger.error(f"Episode failed at step {step_count}")
                return False
            
            # Get next observations and rewards
            next_observations = {}
            rewards = {}
            dones = {}
            
            for faction, obs in data.get('observations', {}).items():
                next_observations[faction] = np.array(obs, dtype=np.float32)
            
            for faction, reward in data.get('rewards', {}).items():
                rewards[faction] = reward
            
            for faction, done in data.get('terminations', {}).items():
                dones[faction] = done or data.get('truncations', {}).get(faction, False)
            
            # Update agents
            self.update_agents(observations, actions, rewards, next_observations, dones)
            
            # Train agents if needed
            if self.step_count % self.config.update_frequency == 0:
                self.train_agents()
            
            # Update state
            observations = next_observations
            step_count += 1
            
            # Small delay for stability
            if self.config.delay_between_steps > 0:
                time.sleep(self.config.delay_between_steps)
            
            # Check for episode end
            if any(dones.values()):
                break
        
        episode_time = time.time() - episode_start_time
        self.episode_count += 1
        
        # Log episode results
        if self.episode_count % self.config.log_frequency == 0:
            elapsed = time.time() - self.start_time
            rate = self.step_count / elapsed if elapsed > 0 else 0
            
            self.logger.info(
                f"Episode {self.episode_count:4d} | "
                f"Steps: {step_count:3d} | "
                f"Time: {episode_time:.1f}s | "
                f"Rate: {rate:.1f} steps/s | "
                f"Rewards: {self.episode_rewards}"
            )
        
        return True
    
    def save_training_state(self):
        """Save training state and checkpoints"""
        checkpoint_data = {
            'episode_count': self.episode_count,
            'step_count': self.step_count,
            'total_rewards': self.total_rewards,
            'config': self.config.__dict__,
            'timestamp': datetime.now().isoformat()
        }
        
        # Save agent states
        for faction, agent in self.agents.items():
            agent_path = os.path.join(self.config.checkpoint_dir, f"{faction}_agent.pt")
            torch.save(agent.state_dict(), agent_path)
        
        # Save training state
        state_path = os.path.join(self.config.checkpoint_dir, "training_state.json")
        with open(state_path, 'w') as f:
            json.dump(checkpoint_data, f, indent=2)
        
        self.logger.info(f"Training state saved to {self.config.checkpoint_dir}")
    
    def run_training(self):
        """Run the main training loop"""
        self.logger.info("🚀 Starting HTTP RL Training")
        self.logger.info(f"Config: {self.config.__dict__}")
        
        # Create environment
        if not self.create_environment():
            self.logger.error("Failed to create environment")
            return
        
        self.start_time = time.time()
        
        try:
            while self.running and self.episode_count < self.config.max_episodes:
                # Run episode
                success = self.run_episode()
                
                if not success:
                    self.logger.error(f"Episode {self.episode_count} failed, retrying...")
                    time.sleep(1)
                    continue
                
                # Save checkpoint
                if self.episode_count % self.config.save_frequency == 0:
                    self.save_training_state()
                
                # Log progress
                if self.episode_count % self.config.log_frequency == 0:
                    elapsed = time.time() - self.start_time
                    hours = elapsed / 3600
                    rate = self.step_count / elapsed if elapsed > 0 else 0
                    
                    self.logger.info(
                        f"Progress: {self.episode_count}/{self.config.max_episodes} episodes | "
                        f"Steps: {self.step_count} | "
                        f"Time: {hours:.1f}h | "
                        f"Rate: {rate:.1f} steps/s"
                    )
        
        except KeyboardInterrupt:
            self.logger.info("Training interrupted by user")
        except Exception as e:
            self.logger.error(f"Training error: {e}")
            import traceback
            traceback.print_exc()
        finally:
            # Final save and cleanup
            self.save_training_state()
            self.close_environment()
            
            # Final statistics
            total_time = time.time() - self.start_time
            hours = total_time / 3600
            
            self.logger.info("=" * 60)
            self.logger.info("🏁 TRAINING COMPLETED")
            self.logger.info("=" * 60)
            self.logger.info(f"Total episodes: {self.episode_count}")
            self.logger.info(f"Total steps: {self.step_count}")
            self.logger.info(f"Total time: {hours:.2f} hours")
            self.logger.info(f"Average rate: {self.step_count/total_time:.1f} steps/s")
            self.logger.info(f"Final rewards: {self.total_rewards}")
            self.logger.info("=" * 60)

def main():
    """Main function"""
    # Training configuration for 7-hour run
    config = TrainingConfig(
        server_url="http://192.168.4.29:8000",
        max_episodes=2000,  # Should run ~7 hours
        max_steps_per_episode=500,
        learning_rate=3e-4,
        batch_size=64,
        update_frequency=2048,
        save_frequency=50,  # Save every 50 episodes
        log_frequency=10,   # Log every 10 episodes
        device="cpu",
        delay_between_steps=0.05,  # 50ms delay for stability
        checkpoint_dir="logs/http_training",
        experiment_name="http-rl-overnight"
    )
    
    # Create and run trainer
    trainer = HTTPRLTrainer(config)
    trainer.run_training()

if __name__ == "__main__":
    main()
