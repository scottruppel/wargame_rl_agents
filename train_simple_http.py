#!/usr/bin/env python3
"""
Simple HTTP RL Training Script
Uses the proven stable HTTP approach that works for 100+ steps
"""

import requests
import numpy as np
import time
import logging
import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Normal
import json
import os
from datetime import datetime

# Setup logging
logging.basicConfig(
    level=logging.INFO, 
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler('logs/simple_http_training.log')
    ]
)
logger = logging.getLogger(__name__)

class SimplePolicy(nn.Module):
    """Simple neural network policy"""
    def __init__(self, obs_dim=2051, action_dim=13, hidden_dim=128):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, action_dim)
        )
    
    def forward(self, obs):
        return self.network(obs)

class SimpleRLTrainer:
    """Simple RL trainer using direct HTTP calls"""
    
    def __init__(self, server_url="http://192.168.4.29:8000"):
        self.server_url = server_url
        self.env_id = None
        self.step_count = 0
        self.successful_episodes = 0
        
        # Create policies for both agents
        self.policies = {
            'legacy': SimplePolicy(),
            'dynasty': SimplePolicy()
        }
        
        # Optimizers
        self.optimizers = {
            agent: optim.Adam(policy.parameters(), lr=3e-4)
            for agent, policy in self.policies.items()
        }
        
        logger.info("Simple RL Trainer initialized")
    
    def create_environment(self):
        """Create environment on server"""
        try:
            create_data = {
                'faction': 'legacy',
                'action_mode': 'rl',
                'config': {}
            }
            
            response = requests.post(
                f"{self.server_url}/env/create",
                json=create_data,
                timeout=10
            )
            
            if response.status_code == 200:
                data = response.json()
                self.env_id = data['env_id']
                logger.info(f"Environment created: {self.env_id}")
                return True
            else:
                logger.error(f"Create failed: {response.status_code} - {response.text}")
                return False
        except Exception as e:
            logger.error(f"Create error: {e}")
            return False
    
    def reset_environment(self):
        """Reset environment"""
        try:
            reset_data = {'env_id': self.env_id}
            response = requests.post(
                f"{self.server_url}/env/reset",
                json=reset_data,
                timeout=10
            )
            
            if response.status_code == 200:
                return response.json()
            elif response.status_code == 404:
                # Environment not found, recreate it
                logger.warning("Environment not found, recreating...")
                if self.create_environment():
                    reset_data = {'env_id': self.env_id}
                    response = requests.post(
                        f"{self.server_url}/env/reset",
                        json=reset_data,
                        timeout=10
                    )
                    if response.status_code == 200:
                        return response.json()
                return None
            else:
                logger.error(f"Reset failed: {response.status_code} - {response.text}")
                return None
        except Exception as e:
            logger.error(f"Reset error: {e}")
            return None
    
    def step_environment(self, actions):
        """Step environment"""
        try:
            step_data = {
                'env_id': self.env_id,
                'actions': actions
            }
            
            response = requests.post(
                f"{self.server_url}/env/step",
                json=step_data,
                timeout=10
            )
            
            if response.status_code == 200:
                return response.json()
            else:
                logger.error(f"Step failed: {response.status_code} - {response.text}")
                return None
        except Exception as e:
            logger.error(f"Step error: {e}")
            return None
    
    def get_actions(self, observations):
        """Get actions from policies"""
        actions = {}
        
        for agent, obs in observations.items():
            if agent in self.policies:
                obs_tensor = torch.FloatTensor(obs).unsqueeze(0)
                with torch.no_grad():
                    action_logits = self.policies[agent](obs_tensor)
                    action = torch.tanh(action_logits)  # Continuous actions in [-1, 1]
                    actions[agent] = action.squeeze(0).numpy().tolist()
        
        return actions
    
    def train_policies(self, observations, actions, rewards, next_observations, dones):
        """Simple policy training"""
        for agent in self.policies.keys():
            if agent in observations and agent in actions:
                obs = torch.FloatTensor(observations[agent]).unsqueeze(0)
                action = torch.FloatTensor(actions[agent]).unsqueeze(0)
                reward = rewards.get(agent, 0.0)
                
                # Simple policy gradient
                self.optimizers[agent].zero_grad()
                action_logits = self.policies[agent](obs)
                loss = -reward * torch.log(torch.sigmoid(action_logits)).sum()
                loss.backward()
                self.optimizers[agent].step()
    
    def run_episode(self, max_steps=1500):
        """Run a single episode"""
        # Reset environment
        reset_data = self.reset_environment()
        if not reset_data:
            return False
        
        observations = {}
        for agent, obs in reset_data.get('observations', {}).items():
            observations[agent] = np.array(obs, dtype=np.float32)
        
        episode_rewards = {agent: 0.0 for agent in self.policies.keys()}
        step_count = 0
        
        while step_count < max_steps:
            # Get actions
            actions = self.get_actions(observations)
            
            # Step environment
            step_data = self.step_environment(actions)
            if not step_data:
                logger.error(f"Episode failed at step {step_count}")
                return False
            
            # Process response
            next_observations = {}
            rewards = {}
            dones = {}
            
            for agent, obs in step_data.get('observations', {}).items():
                next_observations[agent] = np.array(obs, dtype=np.float32)
            
            for agent, reward in step_data.get('rewards', {}).items():
                rewards[agent] = reward
                episode_rewards[agent] += reward
            
            for agent, done in step_data.get('terminations', {}).items():
                dones[agent] = done or step_data.get('truncations', {}).get(agent, False)
            
            # Train policies
            self.train_policies(observations, actions, rewards, next_observations, dones)
            
            # Update state
            observations = next_observations
            step_count += 1
            self.step_count += 1
            
            # Small delay for stability
            time.sleep(0.05)
            
            # Check for episode end
            if any(dones.values()):
                break
        
        self.successful_episodes += 1
        return episode_rewards
    
    def train(self, num_episodes=35):
        """Main training loop"""
        logger.info(f"Starting training for {num_episodes} episodes")
        
        # Create environment
        if not self.create_environment():
            logger.error("Failed to create environment")
            return
        
        start_time = time.time()
        consecutive_failures = 0
        max_consecutive_failures = 5
        last_episode = 0
        
        try:
            for episode in range(num_episodes):
                last_episode = episode
                # Run episode
                episode_rewards = self.run_episode()
                
                if episode_rewards is False:
                    consecutive_failures += 1
                    logger.error(f"Episode {episode} failed (consecutive failures: {consecutive_failures})")
                    
                    # If server is dead, stop trying
                    if consecutive_failures >= max_consecutive_failures:
                        logger.error(f"Server appears unresponsive after {max_consecutive_failures} consecutive failures. Stopping training.")
                        break
                    
                    # Wait a bit before retrying
                    time.sleep(2)
                    continue
                
                # Reset failure counter on success
                consecutive_failures = 0
                
                # Log progress
                if episode % 5 == 0:
                    elapsed = time.time() - start_time
                    hours = elapsed / 3600
                    rate = self.step_count / elapsed if elapsed > 0 else 0
                    
                    logger.info(
                        f"Episode {episode:4d} | "
                        f"Steps: {self.step_count:6d} | "
                        f"Time: {hours:.1f}h | "
                        f"Rate: {rate:.1f} steps/s | "
                        f"Rewards: {episode_rewards}"
                    )
                
                # Log every episode with detailed rewards
                logger.info(f"Episode {episode} completed - Rewards: {episode_rewards} - Total steps: {self.step_count}")
                
                # Save checkpoint
                if episode % 10 == 0 and episode > 0:
                    self.save_checkpoint(episode)
        
        except KeyboardInterrupt:
            logger.info("Training interrupted by user")
        finally:
            # Close environment
            if self.env_id:
                try:
                    close_data = {'env_id': self.env_id}
                    requests.post(f"{self.server_url}/env/close", json=close_data, timeout=5)
                    logger.info("Environment closed")
                except:
                    pass
            
            # Final stats
            total_time = time.time() - start_time
            hours = total_time / 3600
            
            logger.info("=" * 60)
            logger.info("TRAINING COMPLETED")
            logger.info("=" * 60)
            logger.info(f"Total episodes attempted: {last_episode + 1}")
            logger.info(f"Successful episodes: {self.successful_episodes}")
            logger.info(f"Total steps: {self.step_count}")
            logger.info(f"Total time: {hours:.2f} hours")
            logger.info(f"Average rate: {self.step_count/total_time:.1f} steps/s")
            logger.info("=" * 60)
    
    def save_checkpoint(self, episode):
        """Save model checkpoint"""
        checkpoint_dir = "logs/simple_http_training"
        os.makedirs(checkpoint_dir, exist_ok=True)
        
        checkpoint = {
            'episode': episode,
            'step_count': self.step_count,
            'policies': {agent: policy.state_dict() for agent, policy in self.policies.items()},
            'optimizers': {agent: opt.state_dict() for agent, opt in self.optimizers.items()},
            'timestamp': datetime.now().isoformat()
        }
        
        checkpoint_path = os.path.join(checkpoint_dir, f"checkpoint_episode_{episode}.pt")
        torch.save(checkpoint, checkpoint_path)
        logger.info(f"Checkpoint saved: {checkpoint_path}")

def main():
    """Main function"""
    trainer = SimpleRLTrainer()
    trainer.train(num_episodes=1000)

if __name__ == "__main__":
    main()
