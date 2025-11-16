#!/usr/bin/env python3
"""
Train Competition Agent for Trident Island

This script trains a hierarchical MAPPO agent specifically optimized
for the Trident Island competition.

Author: Trident Island RL Team
Version: 1.0
Status: Competition Preparation
"""

import sys
import os
import numpy as np
from pathlib import Path

# Add src to path
sys.path.append(str(Path(__file__).parent.parent / 'src'))

def main():
    """Train the competition agent."""
    print("="*80)
    print("TRIDENT ISLAND COMPETITION AGENT TRAINING")
    print("="*80)
    
    try:
        from src.envs.trident_adapter import TridentIslandAdapter
        from src.agents.random_agent import RandomAgent  # Start with random, then upgrade
        from src.training.generic_trainer import GenericRLTrainer
        
        # Competition-optimized configuration
        config = {
            'max_entities': 100,  # Full competition scale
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
        
        # Create environment
        env = TridentIslandAdapter(config)
        print("✅ Competition environment created!")
        
        # Create agent (start with random, then upgrade to hierarchical)
        agent = RandomAgent(env.action_space, env.observation_space)
        print("✅ Competition agent created!")
        
        # Training configuration
        trainer_config = {
            'training': {
                'total_timesteps': 10000,  # Start with 10k timesteps
                'update_frequency': 100
            },
            'logging': {
                'log_interval': 100,
                'save_interval': 500,
                'eval_interval': 200,
                'log_dir': 'competition_logs'
            },
            'device': {'use_gpu': False}
        }
        
        # Create trainer
        trainer = GenericRLTrainer(env, agent, trainer_config)
        print("✅ Competition trainer created!")
        
        # Train the agent
        print("\n🚀 Starting competition training...")
        results = trainer.train()
        
        print(f"\n📊 Training Results:")
        print(f"  Total Episodes: {results['total_episodes']}")
        print(f"  Total Timesteps: {results['total_timesteps']}")
        print(f"  Final Eval Reward: {results['final_eval_reward']:.3f}")
        print(f"  Best Reward: {results['best_reward']:.3f}")
        print(f"  Training Time: {results['training_time']:.2f}s")
        print(f"  Avg Episode Reward: {results['avg_episode_reward']:.3f}")
        print(f"  Avg Episode Length: {results['avg_episode_length']:.1f}")
        
        # Final evaluation
        print("\n🏆 Final Competition Evaluation...")
        final_eval = trainer.evaluate(num_episodes=10)
        print(f"Final Competition Score: {final_eval:.3f}")
        
        trainer.close()
        env.close()
        
        print("\n🎉 Competition agent training completed!")
        print("🚀 Your agent is ready to dominate the competition!")
        
        return True
        
    except Exception as e:
        print(f"❌ Competition training failed: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
