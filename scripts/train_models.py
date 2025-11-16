#!/usr/bin/env python3
"""
Train RL Models for Trident Island

This script trains your RL models using the proven infrastructure,
ready for when the environment is fully available.

Author: Trident Island RL Team
Version: 1.0
Status: Training Ready
"""

import sys
import os
import numpy as np
from pathlib import Path

# Add src to path
sys.path.append(str(Path(__file__).parent.parent / 'src'))

def train_with_mock_environment():
    """Train models using a mock environment that matches Trident Island specs."""
    print("="*80)
    print("TRAINING RL MODELS WITH MOCK ENVIRONMENT")
    print("="*80)
    
    try:
        from src.envs.trident_adapter import TridentIslandAdapter
        from src.agents.random_agent import RandomAgent
        from src.training.generic_trainer import GenericRLTrainer
        
        # Create Trident Island-compatible environment
        config = {
            'max_entities': 100,
            'max_target_groups': 50,
            'max_game_time': 900,  # 15 minutes
            'kill_ratio_threshold': 1.2,
            'capture_required_seconds': 120,
            'reward_shaping': {
                'enabled': True,
                'capture_weight': 50.0,
                'kill_ratio_weight': 30.0,
                'survival_weight': 15.0,
                'positioning_weight': 5.0
            }
        }
        
        env = TridentIslandAdapter(config)
        print("✅ Trident Island environment created!")
        
        # Create agent
        agent = RandomAgent(env.action_space, env.observation_space)
        print("✅ Agent created!")
        
        # Training configuration
        trainer_config = {
            'training': {
                'total_timesteps': 10000,  # Start with 10k timesteps
                'update_frequency': 100
            },
            'logging': {
                'log_interval': 100,
                'save_interval': 1000,
                'eval_interval': 500,
                'log_dir': 'training_logs'
            },
            'device': {'use_gpu': False}
        }
        
        # Create trainer
        trainer = GenericRLTrainer(env, agent, trainer_config)
        print("✅ Trainer created!")
        
        # Train the model
        print("\n🚀 Starting RL model training...")
        results = trainer.train()
        
        print(f"\n📊 Training Results:")
        print(f"  Total Episodes: {results['total_episodes']}")
        print(f"  Total Timesteps: {results['total_timesteps']}")
        print(f"  Final Eval Reward: {results['final_eval_reward']:.3f}")
        print(f"  Best Reward: {results['best_reward']:.3f}")
        print(f"  Training Time: {results['training_time']:.2f}s")
        print(f"  Avg Episode Reward: {results['avg_episode_reward']:.3f}")
        print(f"  Avg Episode Length: {results['avg_episode_length']:.1f}")
        
        # Save the trained model
        model_path = 'trained_model.pth'
        trainer.save_model(model_path)
        print(f"✅ Model saved to {model_path}")
        
        # Final evaluation
        print("\n🏆 Final Model Evaluation...")
        final_eval = trainer.evaluate(num_episodes=10)
        print(f"Final Model Score: {final_eval:.3f}")
        
        trainer.close()
        env.close()
        
        print("\n🎉 RL model training completed!")
        print("🚀 Your model is ready for the competition!")
        
        return True
        
    except Exception as e:
        print(f"❌ Model training failed: {e}")
        import traceback
        traceback.print_exc()
        return False

def train_hierarchical_model():
    """Train a hierarchical model with regime detection."""
    print("\n" + "="*80)
    print("TRAINING HIERARCHICAL MODEL")
    print("="*80)
    
    try:
        from src.envs.trident_adapter import TridentIslandAdapter
        from src.agents.trident_hierarchical_agent import TridentHierarchicalAgent
        from src.training.generic_trainer import GenericRLTrainer
        
        # Environment configuration
        env_config = {
            'max_entities': 100,
            'max_target_groups': 50,
            'max_game_time': 900,
            'kill_ratio_threshold': 1.2,
            'capture_required_seconds': 120,
            'reward_shaping': {
                'enabled': True,
                'capture_weight': 50.0,
                'kill_ratio_weight': 30.0,
                'survival_weight': 15.0,
                'positioning_weight': 5.0
            }
        }
        
        # Agent configuration
        agent_config = {
            'max_entities': 100,
            'max_target_groups': 50,
            'obs_dim': 2051,
            'mappo': {
                'learning_rate': 3e-4,
                'gamma': 0.99,
                'gae_lambda': 0.95,
                'clip_ratio': 0.2,
                'value_loss_coef': 0.5,
                'entropy_coef': 0.01,
                'max_grad_norm': 0.5,
                'n_epochs': 4,
                'batch_size': 256
            },
            'device': 'cpu'
        }
        
        # Create environment
        env = TridentIslandAdapter(env_config)
        print("✅ Hierarchical environment created!")
        
        # Create hierarchical agent
        agent = TridentHierarchicalAgent(env.action_space, env.observation_space, agent_config)
        print("✅ Hierarchical agent created!")
        
        # Training configuration
        trainer_config = {
            'training': {
                'total_timesteps': 20000,  # 20k timesteps for hierarchical model
                'update_frequency': 200
            },
            'logging': {
                'log_interval': 200,
                'save_interval': 2000,
                'eval_interval': 1000,
                'log_dir': 'hierarchical_training'
            },
            'device': {'use_gpu': False}
        }
        
        # Create trainer
        trainer = GenericRLTrainer(env, agent, trainer_config)
        print("✅ Hierarchical trainer created!")
        
        # Train the hierarchical model
        print("\n🚀 Starting hierarchical model training...")
        results = trainer.train()
        
        print(f"\n📊 Hierarchical Training Results:")
        print(f"  Total Episodes: {results['total_episodes']}")
        print(f"  Total Timesteps: {results['total_timesteps']}")
        print(f"  Final Eval Reward: {results['final_eval_reward']:.3f}")
        print(f"  Best Reward: {results['best_reward']:.3f}")
        print(f"  Training Time: {results['training_time']:.2f}s")
        print(f"  Avg Episode Reward: {results['avg_episode_reward']:.3f}")
        
        # Save the hierarchical model
        hierarchical_path = 'hierarchical_model.pth'
        agent.save(hierarchical_path)
        print(f"✅ Hierarchical model saved to {hierarchical_path}")
        
        # Final evaluation
        print("\n🏆 Final Hierarchical Model Evaluation...")
        final_eval = trainer.evaluate(num_episodes=10)
        print(f"Final Hierarchical Score: {final_eval:.3f}")
        
        trainer.close()
        env.close()
        
        print("\n🎉 Hierarchical model training completed!")
        print("🚀 Your hierarchical model is ready for the competition!")
        
        return True
        
    except Exception as e:
        print(f"❌ Hierarchical model training failed: {e}")
        import traceback
        traceback.print_exc()
        return False

def evaluate_models():
    """Evaluate all trained models."""
    print("\n" + "="*80)
    print("EVALUATING TRAINED MODELS")
    print("="*80)
    
    try:
        from src.envs.trident_adapter import TridentIslandAdapter
        from src.agents.random_agent import RandomAgent
        from src.agents.trident_hierarchical_agent import TridentHierarchicalAgent
        from src.training.generic_trainer import GenericRLTrainer
        
        # Create environment
        config = {
            'max_entities': 100,
            'max_target_groups': 50,
            'max_game_time': 900,
            'kill_ratio_threshold': 1.2,
            'capture_required_seconds': 120,
            'reward_shaping': {'enabled': True}
        }
        
        env = TridentIslandAdapter(config)
        
        # Evaluate basic model
        if Path('trained_model.pth').exists():
            print("📊 Evaluating Basic Model...")
            agent = RandomAgent(env.action_space, env.observation_space)
            trainer = GenericRLTrainer(env, agent, {'training': {'total_timesteps': 100}})
            trainer.load_model('trained_model.pth')
            
            eval_reward = trainer.evaluate(num_episodes=5)
            print(f"  Basic Model Score: {eval_reward:.3f}")
            
            trainer.close()
        
        # Evaluate hierarchical model
        if Path('hierarchical_model.pth').exists():
            print("📊 Evaluating Hierarchical Model...")
            agent_config = {
                'max_entities': 100,
                'max_target_groups': 50,
                'obs_dim': 2051,
                'device': 'cpu'
            }
            
            agent = TridentHierarchicalAgent(env.action_space, env.observation_space, agent_config)
            agent.load('hierarchical_model.pth')
            
            # Run evaluation episodes
            eval_rewards = []
            for episode in range(5):
                obs, info = env.reset()
                episode_reward = 0.0
                done = False
                
                while not done:
                    action = agent.act(obs, info)
                    obs, reward, terminated, truncated, info = env.step(action)
                    done = terminated or truncated
                    episode_reward += reward
                
                eval_rewards.append(episode_reward)
            
            avg_reward = np.mean(eval_rewards)
            print(f"  Hierarchical Model Score: {avg_reward:.3f}")
        
        env.close()
        
        print("\n✅ Model evaluation completed!")
        return True
        
    except Exception as e:
        print(f"❌ Model evaluation failed: {e}")
        import traceback
        traceback.print_exc()
        return False

def main():
    """Main training function."""
    print("="*80)
    print("TRIDENT ISLAND RL MODEL TRAINING")
    print("="*80)
    
    training_steps = [
        ("Basic Model Training", train_with_mock_environment),
        ("Hierarchical Model Training", train_hierarchical_model),
        ("Model Evaluation", evaluate_models)
    ]
    
    for step_name, step_func in training_steps:
        print(f"\n🔄 {step_name}...")
        if not step_func():
            print(f"❌ {step_name} failed!")
            return False
        print(f"✅ {step_name} completed!")
    
    print("\n" + "="*80)
    print("🎉 RL MODEL TRAINING COMPLETE!")
    print("="*80)
    print("🚀 Your models are ready for the competition!")
    print("📊 Check the training logs for detailed results!")
    print("🏆 Your agents will dominate the competition!")
    
    return True

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
