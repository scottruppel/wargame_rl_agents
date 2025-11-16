#!/usr/bin/env python3
"""
Test Hierarchical Training without Server

This script tests the hierarchical agent training loop without requiring
the W4A server to be running, using a mock environment.
"""

import sys
import numpy as np
import torch
import logging
from pathlib import Path

# Add src to path
sys.path.append(str(Path(__file__).parent / "src"))

from src.agents.trident_hierarchical_agent import TridentHierarchicalAgent
from src.training.generic_trainer import GenericRLTrainer
import gymnasium as gym

class MockW4AEnv:
    """Mock environment for testing hierarchical agent training."""
    
    def __init__(self):
        self.observation_space = gym.spaces.Box(
            low=-np.inf, 
            high=np.inf, 
            shape=(2051,), 
            dtype=np.float32
        )
        self.action_space = gym.spaces.Box(
            low=-np.inf, 
            high=np.inf, 
            shape=(13,), 
            dtype=np.float32
        )
        self.episode_count = 0
        self.step_count = 0
        
    def reset(self, seed=None, options=None):
        """Reset environment."""
        self.episode_count += 1
        self.step_count = 0
        
        # Generate random observation
        obs = np.random.randn(2051).astype(np.float32)
        info = {
            'episode': self.episode_count,
            'step': 0,
            'agent_name': 'legacy',
            'regime_detection': {
                'obs_dim': 2051,
                'max_entities': 20,
                'max_target_groups': 10
            }
        }
        
        return obs, info
    
    def step(self, action):
        """Step environment."""
        self.step_count += 1
        
        # Generate random next observation
        obs = np.random.randn(2051).astype(np.float32)
        
        # Simple reward based on action magnitude
        reward = -np.linalg.norm(action) * 0.01
        
        # Episode ends after 100 steps
        terminated = self.step_count >= 100
        truncated = False
        
        info = {
            'episode': self.episode_count,
            'step': self.step_count,
            'agent_name': 'legacy',
            'regime_detection': {
                'obs_dim': 2051,
                'max_entities': 20,
                'max_target_groups': 10
            }
        }
        
        return obs, reward, terminated, truncated, info
    
    def close(self):
        """Close environment."""
        pass

def test_hierarchical_training():
    """Test hierarchical agent training loop."""
    print("🧪 Testing Hierarchical Agent Training Loop")
    print("=" * 50)
    
    # Setup logging
    logging.basicConfig(level=logging.INFO)
    logger = logging.getLogger(__name__)
    
    try:
        # Create mock environment
        env = MockW4AEnv()
        
        # Create agent configuration
        agent_config = {
            'obs_dim': 2051,
            'max_entities': 20,
            'max_target_groups': 10,
            'device': 'cpu',
            'regime_detector': {
                'num_regimes': 10,
                'hidden_dim': 128,
                'use_liquid_cells': True,
                'learning_rate': 3e-4
            },
            'tactical_executor': {
                'action_dim': 13,
                'hidden_dim': 128,
                'learning_rate': 3e-4
            },
            'mappo': {
                'num_agents': 20,
                'global_state_dim': 2051,
                'agent_obs_dim': 36,
                'agent_action_dim': 13,
                'learning_rate': 3e-4,
                'gamma': 0.99,
                'gae_lambda': 0.95,
                'clip_ratio': 0.2,
                'value_loss_coef': 0.5,
                'entropy_coef': 0.01,
                'max_grad_norm': 0.5,
                'n_epochs': 10,
                'batch_size': 64
            }
        }
        
        # Create hierarchical agent
        print("✅ Creating TridentHierarchicalAgent...")
        agent = TridentHierarchicalAgent(
            action_space=env.action_space,
            observation_space=env.observation_space,
            config=agent_config
        )
        
        # Create trainer
        trainer_config = {
            'checkpoint_dir': 'test_checkpoints',
            'log_dir': 'test_logs',
            'checkpoint_interval': 5,
            'eval_interval': 3,
            'logging': {
                'log_interval': 1,
                'save_interval': 5
            },
            'training': {
                'total_timesteps': 10000,
                'update_frequency': 1000
            }
        }
        
        print("✅ Creating GenericRLTrainer...")
        trainer = GenericRLTrainer(
            env=env,
            agent=agent,
            config=trainer_config,
            logger=logger
        )
        
        # Test single episode
        print("\n🎯 Testing Single Episode...")
        episode_reward, episode_length = trainer.run_episode()
        print(f"   Episode reward: {episode_reward:.2f}")
        print(f"   Episode length: {episode_length}")
        
        # Test multiple episodes
        print("\n🔄 Testing Multiple Episodes...")
        for episode in range(3):
            episode_reward, episode_length = trainer.run_episode()
            print(f"   Episode {episode + 1}: reward={episode_reward:.2f}, length={episode_length}")
            
            # Test agent info
            agent_info = agent.get_agent_info()
            print(f"   Regime: {agent_info['regime_name']} (confidence: {agent_info['regime_confidence']:.2f})")
        
        # Test evaluation
        print("\n📊 Testing Evaluation...")
        eval_reward = trainer.evaluate(num_episodes=2)
        print(f"   Evaluation reward: {eval_reward:.2f}")
        
        print("\n🎉 All training tests passed!")
        return True
        
    except Exception as e:
        print(f"\n❌ Training test failed: {e}")
        import traceback
        traceback.print_exc()
        return False

def main():
    """Main test function."""
    print("🚀 Starting Hierarchical Training Tests")
    print("=" * 60)
    
    success = test_hierarchical_training()
    
    if success:
        print("\n🎉 Hierarchical training system is working correctly!")
        print("\nNext steps:")
        print("1. Start the W4A server on your laptop")
        print("2. Run: python train_hierarchical_w4a.py --episodes 35")
        print("3. Monitor the training progress")
    else:
        print("\n❌ Some tests failed. Please check the errors above.")
    
    return success

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
