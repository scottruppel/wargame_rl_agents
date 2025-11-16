#!/usr/bin/env python3
"""
Test Infrastructure Script

This script tests the generic RL infrastructure with a simple environment
to ensure all components work correctly before the Trident Island environment
becomes available.

Author: Trident Island RL Team
Version: 1.0
Status: Phase 0 - Generic Infrastructure
"""

import sys
import os
import logging
import gymnasium as gym
import numpy as np
from pathlib import Path

# Add src to path
sys.path.append(str(Path(__file__).parent / 'src'))

from src.agents.random_agent import RandomAgent
from src.training.generic_trainer import GenericRLTrainer
from src.utils.config_loader import ConfigLoader, create_base_config
from src.utils.rl_components import (
    calculate_gae, normalize_advantages, apply_action_mask,
    ExperienceBuffer, TrajectoryBuffer
)


def test_rl_components():
    """Test RL utility components."""
    print("Testing RL Components...")
    
    # Test GAE calculation
    rewards = [1.0, 0.5, 2.0, 0.0]
    values = [0.8, 1.2, 1.5, 0.0]
    dones = [False, False, False, True]
    next_value = 0.0
    
    advantages, returns = calculate_gae(rewards, values, dones, next_value)
    print(f"GAE calculation: advantages={advantages}, returns={returns}")
    
    # Test advantage normalization
    advantages_array = np.array(advantages)
    normalized = normalize_advantages(advantages_array)
    print(f"Normalized advantages: {normalized}")
    
    # Test experience buffer
    buffer = ExperienceBuffer(capacity=100)
    for i in range(5):
        buffer.push({'obs': np.random.randn(4), 'action': i, 'reward': i * 0.1})
    
    sample = buffer.sample(3)
    print(f"Experience buffer sample: {len(sample)} experiences")
    
    # Test trajectory buffer
    traj_buffer = TrajectoryBuffer()
    for i in range(3):
        traj_buffer.add_step(
            obs=np.random.randn(4),
            action=i,
            reward=i * 0.1,
            next_obs=np.random.randn(4),
            done=(i == 2),
            info={}
        )
    
    trajectories = traj_buffer.get_trajectories()
    print(f"Trajectory buffer: {len(trajectories)} trajectories")
    
    print("✓ RL Components test passed\n")


def test_config_loader():
    """Test configuration management."""
    print("Testing Configuration Loader...")
    
    # Create base config
    config = create_base_config()
    print(f"Base config created: {list(config.keys())}")
    
    # Test config loader
    loader = ConfigLoader()
    
    # Save base config
    loader.save_config(config, 'test_config')
    print("Base config saved")
    
    # Load config
    loaded_config = loader.load_config('test_config')
    print(f"Config loaded: {loaded_config['environment']['name']}")
    
    # Test nested value access
    lr = loader.get_nested_value(loaded_config, 'training.learning_rate')
    print(f"Learning rate: {lr}")
    
    print("✓ Configuration Loader test passed\n")


def test_agent_interface():
    """Test agent interface."""
    print("Testing Agent Interface...")
    
    # Create environment
    env = gym.make('CartPole-v1')
    
    # Create random agent
    agent = RandomAgent(env.action_space, env.observation_space)
    print(f"Random agent created: {type(agent).__name__}")
    
    # Test agent interface
    obs, info = env.reset()
    action = agent.act(obs, info)
    print(f"Agent action: {action}")
    
    # Test experience collection
    agent.collect_experience(obs, action, 1.0, obs, False, info)
    print("Experience collected")
    
    # Test update
    metrics = agent.update()
    print(f"Update metrics: {metrics}")
    
    # Test reset
    agent.reset()
    print("Agent reset")
    
    env.close()
    print("✓ Agent Interface test passed\n")


def test_training_framework():
    """Test generic training framework."""
    print("Testing Generic Training Framework...")
    
    # Create environment
    env = gym.make('CartPole-v1')
    
    # Create agent
    agent = RandomAgent(env.action_space, env.observation_space)
    
    # Create config
    config = create_base_config()
    config['training']['total_timesteps'] = 1000  # Short test
    config['training']['update_frequency'] = 100
    config['logging']['log_interval'] = 5
    config['logging']['save_interval'] = 10
    config['logging']['eval_interval'] = 5
    
    # Create trainer
    trainer = GenericRLTrainer(env, agent, config)
    print("Trainer created")
    
    # Run short training
    results = trainer.train()
    print(f"Training results: {results}")
    
    # Test evaluation
    eval_reward = trainer.evaluate(num_episodes=3)
    print(f"Evaluation reward: {eval_reward}")
    
    # Test checkpointing
    trainer.save_checkpoint()
    print("Checkpoint saved")
    
    # Test training stats
    stats = trainer.get_training_stats()
    print(f"Training stats: {stats}")
    
    # Cleanup
    trainer.close()
    print("✓ Generic Training Framework test passed\n")


def test_gpu_monitoring():
    """Test GPU monitoring (if available)."""
    print("Testing GPU Monitoring...")
    
    try:
        from src.utils.gpu_monitor import GPUMonitor
        
        monitor = GPUMonitor()
        gpu_info = monitor.get_gpu_info()
        
        if gpu_info:
            print(f"GPU info: {gpu_info['name']}, {gpu_info['gpu_utilization_percent']}% util")
        else:
            print("GPU monitoring not available")
        
        print("✓ GPU Monitoring test passed\n")
        
    except Exception as e:
        print(f"GPU monitoring test skipped: {e}\n")


def main():
    """Run all infrastructure tests."""
    print("=" * 60)
    print("TRIDENT ISLAND RL AGENT - INFRASTRUCTURE TEST")
    print("=" * 60)
    print()
    
    try:
        # Test individual components
        test_rl_components()
        test_config_loader()
        test_agent_interface()
        test_training_framework()
        test_gpu_monitoring()
        
        print("=" * 60)
        print("✓ ALL TESTS PASSED - INFRASTRUCTURE READY")
        print("=" * 60)
        print()
        print("The generic RL infrastructure is working correctly.")
        print("Ready for Trident Island environment integration!")
        
    except Exception as e:
        print(f"❌ TEST FAILED: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
