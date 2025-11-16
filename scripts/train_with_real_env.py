#!/usr/bin/env python3
"""
Train RL Models with Real Trident Island Environment

This script trains your RL models using the actual w4a environment
once the SimulationInterface dependency is resolved.

Author: Trident Island RL Team
Version: 1.0
Status: Real Environment Training
"""

import sys
import os
import numpy as np
from pathlib import Path

# Add src to path
sys.path.append(str(Path(__file__).parent.parent / 'src'))

def test_real_environment():
    """Test if the real environment is working."""
    print("="*80)
    print("TESTING REAL TRIDENT ISLAND ENVIRONMENT")
    print("="*80)
    
    try:
        # Try to import w4a
        import w4a
        print("✅ w4a imported successfully!")
        
        # Try to create environment
        env = w4a.make()
        print("✅ Environment created successfully!")
        
        # Test environment properties
        print(f"Environment type: {type(env)}")
        print(f"Observation space: {env.observation_space}")
        print(f"Action space: {env.action_space}")
        
        # Test reset
        obs, info = env.reset()
        print(f"Initial observation shape: {obs.shape if hasattr(obs, 'shape') else type(obs)}")
        print(f"Initial info keys: {list(info.keys()) if isinstance(info, dict) else 'Not a dict'}")
        
        # Test step
        action = env.action_space.sample()
        print(f"Sample action: {action}")
        
        obs, reward, terminated, truncated, info = env.step(action)
        print(f"Step result - Reward: {reward}, Terminated: {terminated}, Truncated: {truncated}")
        print(f"Next observation shape: {obs.shape if hasattr(obs, 'shape') else type(obs)}")
        
        env.close()
        print("✅ Real environment test completed successfully!")
        return True
        
    except Exception as e:
        print(f"❌ Real environment test failed: {e}")
        import traceback
        traceback.print_exc()
        return False

def train_with_real_environment():
    """Train models with the real environment."""
    print("\n" + "="*80)
    print("TRAINING WITH REAL ENVIRONMENT")
    print("="*80)
    
    try:
        from src.agents.random_agent import RandomAgent
        from src.training.generic_trainer import GenericRLTrainer
        
        # Import real environment
        import w4a
        env = w4a.make()
        print("✅ Real environment created!")
        
        # Create agent
        agent = RandomAgent(env.action_space, env.observation_space)
        print("✅ Agent created!")
        
        # Training configuration
        trainer_config = {
            'training': {
                'total_timesteps': 5000,  # Start with 5k timesteps
                'update_frequency': 100
            },
            'logging': {
                'log_interval': 100,
                'save_interval': 1000,
                'eval_interval': 500,
                'log_dir': 'real_env_training'
            },
            'device': {'use_gpu': False}
        }
        
        # Create trainer
        trainer = GenericRLTrainer(env, agent, trainer_config)
        print("✅ Trainer created!")
        
        # Train the model
        print("\n🚀 Starting real environment training...")
        results = trainer.train()
        
        print(f"\n📊 Real Environment Training Results:")
        print(f"  Total Episodes: {results['total_episodes']}")
        print(f"  Total Timesteps: {results['total_timesteps']}")
        print(f"  Final Eval Reward: {results['final_eval_reward']:.3f}")
        print(f"  Best Reward: {results['best_reward']:.3f}")
        print(f"  Training Time: {results['training_time']:.2f}s")
        print(f"  Avg Episode Reward: {results['avg_episode_reward']:.3f}")
        print(f"  Avg Episode Length: {results['avg_episode_length']:.1f}")
        
        # Save the trained model
        model_path = 'real_env_model.pth'
        trainer.save_model(model_path)
        print(f"✅ Real environment model saved to {model_path}")
        
        # Final evaluation
        print("\n🏆 Final Real Environment Evaluation...")
        final_eval = trainer.evaluate(num_episodes=5)
        print(f"Final Real Environment Score: {final_eval:.3f}")
        
        trainer.close()
        env.close()
        
        print("\n🎉 Real environment training completed!")
        print("🚀 Your model is ready for the competition!")
        
        return True
        
    except Exception as e:
        print(f"❌ Real environment training failed: {e}")
        import traceback
        traceback.print_exc()
        return False

def main():
    """Main function."""
    print("="*80)
    print("REAL ENVIRONMENT RL TRAINING")
    print("="*80)
    
    # First test if the environment works
    if not test_real_environment():
        print("\n❌ Real environment not available. Please fix SimulationInterface dependency.")
        return False
    
    # If environment works, train with it
    if not train_with_real_environment():
        print("\n❌ Real environment training failed.")
        return False
    
    print("\n🎉 Real environment training completed!")
    print("🚀 Your models are ready for the competition!")
    
    return True

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
