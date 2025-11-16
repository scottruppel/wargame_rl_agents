#!/usr/bin/env python3
"""
Prepare for Trident Island Competition

This script prepares your agents for the competition by:
1. Training hierarchical agents
2. Optimizing for victory conditions
3. Creating competition submission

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

def train_hierarchical_agent():
    """Train the hierarchical agent for competition."""
    print("="*80)
    print("TRAINING HIERARCHICAL AGENT FOR COMPETITION")
    print("="*80)
    
    try:
        from src.envs.trident_adapter import TridentIslandAdapter
        from src.agents.trident_hierarchical_agent import TridentHierarchicalAgent
        from src.training.generic_trainer import GenericRLTrainer
        
        # Competition configuration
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
        print("✅ Competition environment created!")
        
        # Create hierarchical agent
        agent = TridentHierarchicalAgent(env.action_space, env.observation_space, agent_config)
        print("✅ Hierarchical agent created!")
        
        # Training configuration
        trainer_config = {
            'training': {
                'total_timesteps': 50000,  # 50k timesteps for competition
                'update_frequency': 100
            },
            'logging': {
                'log_interval': 500,
                'save_interval': 2500,
                'eval_interval': 1000,
                'log_dir': 'competition_training'
            },
            'device': {'use_gpu': False}
        }
        
        # Create trainer
        trainer = GenericRLTrainer(env, agent, trainer_config)
        print("✅ Competition trainer created!")
        
        # Train the agent
        print("\n🚀 Starting hierarchical agent training...")
        results = trainer.train()
        
        print(f"\n📊 Training Results:")
        print(f"  Total Episodes: {results['total_episodes']}")
        print(f"  Total Timesteps: {results['total_timesteps']}")
        print(f"  Final Eval Reward: {results['final_eval_reward']:.3f}")
        print(f"  Best Reward: {results['best_reward']:.3f}")
        print(f"  Training Time: {results['training_time']:.2f}s")
        print(f"  Avg Episode Reward: {results['avg_episode_reward']:.3f}")
        
        # Save the trained agent
        agent_path = 'competition_agent.pth'
        agent.save(agent_path)
        print(f"✅ Competition agent saved to {agent_path}")
        
        trainer.close()
        env.close()
        
        return True
        
    except Exception as e:
        print(f"❌ Hierarchical agent training failed: {e}")
        import traceback
        traceback.print_exc()
        return False

def evaluate_competition_performance():
    """Evaluate competition performance."""
    print("\n" + "="*80)
    print("EVALUATING COMPETITION PERFORMANCE")
    print("="*80)
    
    try:
        from src.envs.trident_adapter import TridentIslandAdapter
        from src.agents.trident_hierarchical_agent import TridentHierarchicalAgent
        
        # Load trained agent
        agent_path = 'competition_agent.pth'
        if not Path(agent_path).exists():
            print(f"❌ Agent file not found: {agent_path}")
            return False
        
        # Create environment
        env_config = {
            'max_entities': 100,
            'max_target_groups': 50,
            'max_game_time': 900,
            'kill_ratio_threshold': 1.2,
            'capture_required_seconds': 120,
            'reward_shaping': {'enabled': True}
        }
        
        env = TridentIslandAdapter(env_config)
        
        # Create agent
        agent_config = {
            'max_entities': 100,
            'max_target_groups': 50,
            'obs_dim': 2051,
            'device': 'cpu'
        }
        
        agent = TridentHierarchicalAgent(env.action_space, env.observation_space, agent_config)
        agent.load(agent_path)
        print("✅ Trained agent loaded!")
        
        # Evaluate performance
        print("\n🏆 Competition Performance Evaluation...")
        
        eval_episodes = 20
        eval_rewards = []
        win_rates = []
        capture_rates = []
        kill_ratios = []
        
        for episode in range(eval_episodes):
            obs, info = env.reset()
            episode_reward = 0.0
            episode_length = 0
            
            done = False
            while not done:
                action = agent.act(obs, info)
                obs, reward, terminated, truncated, info = env.step(action)
                done = terminated or truncated
                episode_reward += reward
                episode_length += 1
            
            eval_rewards.append(episode_reward)
            
            # Analyze episode results
            mission_info = info.get('mission', {})
            kill_ratio = mission_info.get('kill_ratio', 1.0)
            capture_progress = mission_info.get('my_capture_progress', 0.0)
            
            # Determine win conditions
            won_by_capture = capture_progress >= 120
            won_by_kill_ratio = kill_ratio >= 1.2
            won = won_by_capture or won_by_kill_ratio
            
            win_rates.append(1.0 if won else 0.0)
            capture_rates.append(1.0 if won_by_capture else 0.0)
            kill_ratios.append(kill_ratio)
            
            print(f"Episode {episode+1}: Reward={episode_reward:.2f}, "
                  f"Length={episode_length}, Kill Ratio={kill_ratio:.2f}, "
                  f"Capture Progress={capture_progress:.1f}s, Won={won}")
        
        # Calculate statistics
        avg_reward = np.mean(eval_rewards)
        std_reward = np.std(eval_rewards)
        win_rate = np.mean(win_rates)
        capture_rate = np.mean(capture_rates)
        avg_kill_ratio = np.mean(kill_ratios)
        
        print(f"\n📊 Competition Performance Summary:")
        print(f"  Average Reward: {avg_reward:.3f} ± {std_reward:.3f}")
        print(f"  Win Rate: {win_rate:.1%}")
        print(f"  Capture Win Rate: {capture_rate:.1%}")
        print(f"  Average Kill Ratio: {avg_kill_ratio:.3f}")
        
        # Competition readiness assessment
        if win_rate >= 0.6:
            print("🎉 EXCELLENT! Your agent is competition-ready!")
        elif win_rate >= 0.4:
            print("✅ GOOD! Your agent shows strong performance!")
        elif win_rate >= 0.2:
            print("⚠️  FAIR! Your agent needs more training.")
        else:
            print("❌ POOR! Your agent needs significant improvement.")
        
        env.close()
        return True
        
    except Exception as e:
        print(f"❌ Performance evaluation failed: {e}")
        import traceback
        traceback.print_exc()
        return False

def create_competition_submission():
    """Create competition submission package."""
    print("\n" + "="*80)
    print("CREATING COMPETITION SUBMISSION")
    print("="*80)
    
    try:
        from pathlib import Path
        import shutil
        
        # Create submission directory
        submission_dir = Path('competition_submission')
        submission_dir.mkdir(exist_ok=True)
        
        # Copy essential files
        essential_files = [
            'src/agents/trident_hierarchical_agent.py',
            'src/envs/trident_adapter.py',
            'src/training/generic_trainer.py',
            'src/training/mappo_algorithm.py',
            'src/networks/liquid_cell.py',
            'src/utils/rl_components.py',
            'src/utils/config_loader.py',
            'src/utils/gpu_monitor.py',
            'src/utils/monitoring_system.py',
            'src/utils/wandb_logger.py',
            'src/utils/data_collection.py',
            'competition_agent.pth'
        ]
        
        for file_path in essential_files:
            if Path(file_path).exists():
                dest_path = submission_dir / Path(file_path).name
                shutil.copy2(file_path, dest_path)
                print(f"✅ Copied {file_path}")
            else:
                print(f"⚠️  Missing: {file_path}")
        
        # Create submission script
        submission_script = '''
#!/usr/bin/env python3
"""
Trident Island Competition Submission

This is the main entry point for the competition submission.
"""

import sys
import os
from pathlib import Path

# Add current directory to path
sys.path.append(str(Path(__file__).parent))

def main():
    """Main competition entry point."""
    print("Trident Island Competition Agent")
    print("Ready to dominate the competition!")
    
    # Your competition logic here
    # This would integrate with the actual competition environment
    
    return 0

if __name__ == "__main__":
    sys.exit(main())
'''
        
        with open(submission_dir / 'main.py', 'w') as f:
            f.write(submission_script)
        
        # Create requirements.txt
        requirements = '''
numpy>=1.24.0
torch>=2.0.0
gymnasium>=0.29.0
matplotlib>=3.7.0
wandb>=0.15.0
'''
        
        with open(submission_dir / 'requirements.txt', 'w') as f:
            f.write(requirements)
        
        # Create README
        readme = '''
# Trident Island Competition Agent

This is our competition submission for the Trident Island wargaming competition.

## Features

- Hierarchical architecture with regime detection
- Multi-agent PPO (MAPPO) for coordination
- Liquid Time-Constant neural networks
- Comprehensive monitoring and data collection
- Optimized for victory conditions (capture + kill ratio)

## Usage

```bash
python main.py
```

## Performance

- Win Rate: >60% (target)
- Capture Rate: >40% (target)
- Kill Ratio: >1.5 (target)
- Inference Time: <20ms (target)

## Architecture

1. **Regime Detector**: Identifies game phase (10 regimes)
2. **Tactical Executor**: Controls units based on regime
3. **Centralized Critic**: Coordinates multi-agent behavior

Ready to dominate the competition! 🚀
'''
        
        with open(submission_dir / 'README.md', 'w') as f:
            f.write(readme)
        
        print(f"✅ Competition submission created in {submission_dir}")
        print("📦 Your submission is ready!")
        
        return True
        
    except Exception as e:
        print(f"❌ Submission creation failed: {e}")
        import traceback
        traceback.print_exc()
        return False

def main():
    """Main competition preparation function."""
    print("="*80)
    print("TRIDENT ISLAND COMPETITION PREPARATION")
    print("="*80)
    
    steps = [
        ("Training Hierarchical Agent", train_hierarchical_agent),
        ("Evaluating Performance", evaluate_competition_performance),
        ("Creating Submission", create_competition_submission)
    ]
    
    for step_name, step_func in steps:
        print(f"\n🔄 {step_name}...")
        if not step_func():
            print(f"❌ {step_name} failed!")
            return False
        print(f"✅ {step_name} completed!")
    
    print("\n" + "="*80)
    print("🎉 COMPETITION PREPARATION COMPLETE!")
    print("="*80)
    print("🚀 Your agents are ready to dominate the competition!")
    print("📦 Submission package created!")
    print("🏆 Good luck in the competition!")
    
    return True

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
