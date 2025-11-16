#!/usr/bin/env python3
"""
Test Trident Island Integration

This script tests the complete integration of our agents with the Trident Island environment.

Author: Trident Island RL Team
Version: 1.0
Status: Environment Integration
"""

import sys
import os
import numpy as np
from pathlib import Path

# Add src to path
sys.path.append(str(Path(__file__).parent.parent / 'src'))

def test_environment_adapter():
    """Test the Trident Island environment adapter."""
    print("="*80)
    print("TESTING TRIDENT ISLAND ENVIRONMENT ADAPTER")
    print("="*80)
    
    try:
        from src.envs.trident_adapter import TridentIslandAdapter
        
        # Create config
        config = {
            'max_entities': 50,
            'max_target_groups': 20,
            'max_game_time': 900,
            'kill_ratio_threshold': 1.2,
            'capture_required_seconds': 120,
            'reward_shaping': {'enabled': True}
        }
        
        # Create environment
        env = TridentIslandAdapter(config)
        print("✅ Environment created successfully!")
        
        # Test observation space
        print(f"Observation space: {env.observation_space}")
        print(f"Observation shape: {env.observation_space.shape}")
        print(f"Action space: {env.action_space}")
        
        # Test reset
        obs, info = env.reset()
        print(f"Initial observation shape: {obs.shape}")
        print(f"Initial info keys: {list(info.keys())}")
        
        # Test step
        action = env.action_space.sample()
        print(f"Sample action: {action}")
        
        obs, reward, terminated, truncated, info = env.step(action)
        print(f"Step result - Reward: {reward:.3f}, Terminated: {terminated}, Truncated: {truncated}")
        print(f"Next observation shape: {obs.shape}")
        
        # Test multiple steps
        print("\nTesting multiple steps...")
        for i in range(5):
            action = env.action_space.sample()
            obs, reward, terminated, truncated, info = env.step(action)
            print(f"Step {i+1}: Reward={reward:.3f}, Time={info['time_remaining']:.1f}s")
            if terminated or truncated:
                break
        
        env.close()
        print("✅ Environment adapter test completed successfully!")
        return True
        
    except Exception as e:
        print(f"❌ Environment adapter test failed: {e}")
        import traceback
        traceback.print_exc()
        return False

def test_agent_integration():
    """Test agent integration with the environment."""
    print("\n" + "="*80)
    print("TESTING AGENT INTEGRATION")
    print("="*80)
    
    try:
        from src.envs.trident_adapter import TridentIslandAdapter
        from src.agents.random_agent import RandomAgent
        from src.training.generic_trainer import GenericRLTrainer
        
        # Create environment
        config = {
            'max_entities': 50,
            'max_target_groups': 20,
            'max_game_time': 100,  # Short episode for testing
            'kill_ratio_threshold': 1.2,
            'capture_required_seconds': 120,
            'reward_shaping': {'enabled': True}
        }
        
        env = TridentIslandAdapter(config)
        
        # Create agent
        agent = RandomAgent(env.action_space, env.observation_space)
        print("✅ Agent created successfully!")
        
        # Create trainer
        trainer_config = {
            'training': {
                'total_timesteps': 50,
                'update_frequency': 10
            },
            'logging': {
                'log_interval': 10,
                'save_interval': 20,
                'eval_interval': 10,
                'log_dir': 'test_logs'
            },
            'device': {'use_gpu': False}
        }
        
        trainer = GenericRLTrainer(env, agent, trainer_config)
        print("✅ Trainer created successfully!")
        
        # Test single episode
        print("\nTesting single episode...")
        episode_reward, episode_length = trainer.run_episode()
        print(f"Episode reward: {episode_reward:.3f}, Length: {episode_length}")
        
        # Test evaluation
        print("\nTesting evaluation...")
        eval_reward = trainer.evaluate(num_episodes=3)
        print(f"Evaluation reward: {eval_reward:.3f}")
        
        trainer.close()
        env.close()
        print("✅ Agent integration test completed successfully!")
        return True
        
    except Exception as e:
        print(f"❌ Agent integration test failed: {e}")
        import traceback
        traceback.print_exc()
        return False

def test_observation_processing():
    """Test observation processing according to specification."""
    print("\n" + "="*80)
    print("TESTING OBSERVATION PROCESSING")
    print("="*80)
    
    try:
        from src.envs.trident_adapter import TridentIslandAdapter
        
        config = {
            'max_entities': 10,  # Small for testing
            'max_target_groups': 5,
            'max_game_time': 100,
            'kill_ratio_threshold': 1.2,
            'capture_required_seconds': 120
        }
        
        env = TridentIslandAdapter(config)
        obs, info = env.reset()
        
        # Verify observation structure
        expected_dim = 11 + (10 * 36) + (5 * 12)  # 11 + 360 + 60 = 431
        assert obs.shape == (expected_dim,), f"Expected shape {expected_dim}, got {obs.shape}"
        
        # Verify observation range
        assert np.all(obs >= 0.0), "Observations should be >= 0.0"
        assert np.all(obs <= 1.0), "Observations should be <= 1.0"
        
        # Test observation components
        global_features = obs[:11]
        entity_features = obs[11:11+360]
        target_features = obs[11+360:]
        
        print(f"Global features shape: {global_features.shape}")
        print(f"Entity features shape: {entity_features.shape}")
        print(f"Target features shape: {target_features.shape}")
        
        # Test info dict structure
        required_keys = ['step', 'time_remaining', 'mission', 'valid_masks']
        for key in required_keys:
            assert key in info, f"Missing key: {key}"
        
        env.close()
        print("✅ Observation processing test completed successfully!")
        return True
        
    except Exception as e:
        print(f"❌ Observation processing test failed: {e}")
        import traceback
        traceback.print_exc()
        return False

def test_action_validation():
    """Test action validation and processing."""
    print("\n" + "="*80)
    print("TESTING ACTION VALIDATION")
    print("="*80)
    
    try:
        from src.envs.trident_adapter import TridentIslandAdapter
        
        config = {
            'max_entities': 10,
            'max_target_groups': 5,
            'max_game_time': 100,
            'kill_ratio_threshold': 1.2,
            'capture_required_seconds': 120
        }
        
        env = TridentIslandAdapter(config)
        obs, info = env.reset()
        
        # Test valid actions
        for i in range(10):
            action = env.action_space.sample()
            obs, reward, terminated, truncated, info = env.step(action)
            
            # Verify action was processed
            assert isinstance(reward, float), "Reward should be float"
            assert isinstance(terminated, bool), "Terminated should be bool"
            assert isinstance(truncated, bool), "Truncated should be bool"
            
            if terminated or truncated:
                break
        
        env.close()
        print("✅ Action validation test completed successfully!")
        return True
        
    except Exception as e:
        print(f"❌ Action validation test failed: {e}")
        import traceback
        traceback.print_exc()
        return False

def main():
    """Run all integration tests."""
    print("="*80)
    print("TRIDENT ISLAND INTEGRATION TEST SUITE")
    print("="*80)
    
    tests = [
        ("Environment Adapter", test_environment_adapter),
        ("Agent Integration", test_agent_integration),
        ("Observation Processing", test_observation_processing),
        ("Action Validation", test_action_validation)
    ]
    
    passed = 0
    failed = 0
    
    for test_name, test_func in tests:
        try:
            if test_func():
                passed += 1
            else:
                failed += 1
        except Exception as e:
            print(f"❌ {test_name} failed with exception: {e}")
            failed += 1
    
    print("\n" + "="*80)
    print("INTEGRATION TEST RESULTS")
    print("="*80)
    print(f"Total Tests: {passed + failed}")
    print(f"Passed: {passed}")
    print(f"Failed: {failed}")
    
    if failed == 0:
        print("🎉 ALL INTEGRATION TESTS PASSED!")
        print("\n🚀 Your agents are ready to dominate the competition!")
        return True
    else:
        print(f"❌ {failed} TESTS FAILED")
        return False

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
