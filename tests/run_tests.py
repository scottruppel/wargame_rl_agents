#!/usr/bin/env python3
"""
Simple test runner for Trident Island RL Agent.

This script runs all unit tests without pytest to avoid ROS conflicts.

Author: Trident Island RL Team
Version: 1.0
Status: Phase 0 - Generic Infrastructure
"""

import sys
import os
import traceback
from pathlib import Path

# Add src to path
sys.path.append(str(Path(__file__).parent / 'src'))

def run_test_module(module_name, test_functions):
    """Run a test module and report results."""
    print(f"\n{'='*60}")
    print(f"Running {module_name}")
    print(f"{'='*60}")
    
    passed = 0
    failed = 0
    
    for test_name, test_func in test_functions:
        try:
            print(f"Running {test_name}...", end=" ")
            test_func()
            print("✓ PASSED")
            passed += 1
        except Exception as e:
            print(f"✗ FAILED: {e}")
            traceback.print_exc()
            failed += 1
    
    print(f"\n{module_name} Results: {passed} passed, {failed} failed")
    return passed, failed

def test_rl_components():
    """Test RL components."""
    from src.utils.rl_components import (
        calculate_gae, normalize_advantages, apply_action_mask,
        ExperienceBuffer, TrajectoryBuffer, compute_returns,
        compute_advantages, flatten_dict_actions, unflatten_dict_actions
    )
    import numpy as np
    import torch
    
    def test_calculate_gae_basic():
        rewards = [1.0, 0.5, 2.0, 0.0]
        values = [0.8, 1.2, 1.5, 0.0]
        dones = [False, False, False, True]
        next_value = 0.0
        
        advantages, returns = calculate_gae(rewards, values, dones, next_value)
        assert len(advantages) == len(rewards)
        assert len(returns) == len(rewards)
    
    def test_normalize_advantages():
        advantages = np.array([1.0, 2.0, 3.0, 4.0])
        normalized = normalize_advantages(advantages)
        assert np.isclose(normalized.mean(), 0.0, atol=1e-8)
        assert np.isclose(normalized.std(), 1.0, atol=1e-8)
    
    def test_apply_action_mask():
        logits = torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
        mask = torch.tensor([[1, 0, 1], [0, 1, 1]])
        masked_logits = apply_action_mask(logits, mask)
        assert torch.isinf(masked_logits[0, 1])
        assert torch.isinf(masked_logits[1, 0])
    
    def test_experience_buffer():
        buffer = ExperienceBuffer(capacity=5)
        for i in range(3):
            buffer.push({'obs': np.random.randn(4), 'action': i, 'reward': i * 0.1})
        assert len(buffer) == 3
        sample = buffer.sample(2)
        assert len(sample) == 2
    
    def test_trajectory_buffer():
        buffer = TrajectoryBuffer()
        for i in range(3):
            buffer.add_step(
                obs=np.random.randn(4),
                action=i,
                reward=i * 0.1,
                next_obs=np.random.randn(4),
                done=(i == 2),
                info={}
            )
        trajectories = buffer.get_trajectories()
        assert len(trajectories) == 1
        assert len(trajectories[0]) == 3
    
    def test_compute_returns():
        rewards = [1.0, 0.5, 2.0, 0.0]
        returns = compute_returns(rewards, gamma=0.9)
        assert len(returns) == len(rewards)
        assert returns[-1] == rewards[-1]
    
    def test_flatten_dict_actions():
        actions = [
            {'action1': 1, 'action2': 2},
            {'action1': 3, 'action2': 4}
        ]
        flattened = flatten_dict_actions(actions)
        assert flattened['action1'] == [1, 3]
        assert flattened['action2'] == [2, 4]
    
    def test_unflatten_dict_actions():
        flattened = {'action1': [1, 3], 'action2': [2, 4]}
        actions = unflatten_dict_actions(flattened)
        assert len(actions) == 2
        assert actions[0] == {'action1': 1, 'action2': 2}
        assert actions[1] == {'action1': 3, 'action2': 4}
    
    tests = [
        ("calculate_gae_basic", test_calculate_gae_basic),
        ("normalize_advantages", test_normalize_advantages),
        ("apply_action_mask", test_apply_action_mask),
        ("experience_buffer", test_experience_buffer),
        ("trajectory_buffer", test_trajectory_buffer),
        ("compute_returns", test_compute_returns),
        ("flatten_dict_actions", test_flatten_dict_actions),
        ("unflatten_dict_actions", test_unflatten_dict_actions)
    ]
    
    return run_test_module("RL Components", tests)

def test_config_loader():
    """Test configuration loader."""
    from src.utils.config_loader import ConfigLoader, create_base_config
    import tempfile
    
    def test_create_base_config():
        config = create_base_config()
        assert isinstance(config, dict)
        assert 'environment' in config
        assert 'training' in config
        assert 'agent' in config
        assert 'logging' in config
        assert 'device' in config
    
    def test_save_and_load_config():
        with tempfile.TemporaryDirectory() as temp_dir:
            loader = ConfigLoader(config_dir=temp_dir)
            config = create_base_config()
            loader.save_config(config, 'test_config')
            loaded_config = loader.load_config('test_config')
            assert loaded_config == config
    
    def test_nested_value_access():
        with tempfile.TemporaryDirectory() as temp_dir:
            loader = ConfigLoader(config_dir=temp_dir)
            config = create_base_config()
            lr = loader.get_nested_value(config, 'training.learning_rate')
            assert lr == 3e-4
    
    def test_merge_configs():
        with tempfile.TemporaryDirectory() as temp_dir:
            loader = ConfigLoader(config_dir=temp_dir)
            base_config = {'training': {'learning_rate': 3e-4, 'batch_size': 64}}
            override_config = {'training': {'learning_rate': 1e-3}}
            merged = loader.merge_configs(base_config, override_config)
            assert merged['training']['learning_rate'] == 1e-3
            assert merged['training']['batch_size'] == 64
    
    tests = [
        ("create_base_config", test_create_base_config),
        ("save_and_load_config", test_save_and_load_config),
        ("nested_value_access", test_nested_value_access),
        ("merge_configs", test_merge_configs)
    ]
    
    return run_test_module("Config Loader", tests)

def test_mappo_algorithm():
    """Test MAPPO algorithm."""
    from src.training.mappo_algorithm import CentralizedCritic, MAPPOAgent, MAPPOAlgorithm
    import torch
    
    def test_centralized_critic():
        critic = CentralizedCritic(
            global_state_dim=10,
            agent_obs_dim=5,
            num_agents=3,
            hidden_sizes=[64, 32],
            activation='tanh'
        )
        batch_size = 4
        global_state = torch.randn(batch_size, 10)
        agent_observations = torch.randn(batch_size, 3, 5)
        values = critic(global_state, agent_observations)
        assert values.shape == (batch_size, 3)
        assert not torch.isnan(values).any()
    
    def test_mappo_agent():
        agent = MAPPOAgent(
            obs_dim=8,
            action_dim=4,
            hidden_sizes=[64, 32],
            activation='tanh'
        )
        batch_size = 5
        observations = torch.randn(batch_size, 8)
        action_masks = torch.ones(batch_size, 4)
        action_logits, action_probs = agent(observations, action_masks)
        assert action_logits.shape == (batch_size, 4)
        assert action_probs.shape == (batch_size, 4)
        assert torch.allclose(action_probs.sum(dim=-1), torch.ones(batch_size), atol=1e-6)
    
    def test_mappo_algorithm():
        config = {
            'learning_rate': 3e-4,
            'gamma': 0.99,
            'gae_lambda': 0.95,
            'clip_ratio': 0.2,
            'value_loss_coef': 0.5,
            'entropy_coef': 0.01,
            'max_grad_norm': 0.5,
            'n_epochs': 1,
            'batch_size': 16,
            'hidden_sizes': [32],
            'activation': 'tanh',
            'use_action_masking': True
        }
        
        mappo = MAPPOAlgorithm(
            num_agents=2,
            global_state_dim=8,
            agent_obs_dim=4,
            agent_action_dim=3,
            config=config,
            device='cpu'
        )
        
        # Test action selection
        global_state = torch.randn(8)
        agent_observations = torch.randn(2, 4)
        action_masks = torch.ones(2, 3)
        actions = mappo.get_actions(global_state, agent_observations, action_masks)
        assert actions.shape == (2,)
        assert all(0 <= a < 3 for a in actions)
    
    tests = [
        ("centralized_critic", test_centralized_critic),
        ("mappo_agent", test_mappo_agent),
        ("mappo_algorithm", test_mappo_algorithm)
    ]
    
    return run_test_module("MAPPO Algorithm", tests)

def test_generic_trainer():
    """Test generic trainer."""
    from src.training.generic_trainer import GenericRLTrainer
    from src.agents.random_agent import RandomAgent
    import gymnasium as gym
    import numpy as np
    from unittest.mock import Mock
    
    def test_trainer_initialization():
        env = gym.make('CartPole-v1')
        agent = RandomAgent(env.action_space, env.observation_space)
        config = {
            'training': {'total_timesteps': 100, 'update_frequency': 10},
            'logging': {'log_interval': 5, 'save_interval': 10, 'eval_interval': 5, 'log_dir': 'test_logs'},
            'device': {'use_gpu': False}
        }
        trainer = GenericRLTrainer(env, agent, config)
        assert trainer.env == env
        assert trainer.agent == agent
        assert trainer.config == config
        trainer.close()
        env.close()
    
    def test_run_episode():
        env = gym.make('CartPole-v1')
        agent = RandomAgent(env.action_space, env.observation_space)
        config = {
            'training': {'total_timesteps': 100, 'update_frequency': 10},
            'logging': {'log_interval': 5, 'save_interval': 10, 'eval_interval': 5, 'log_dir': 'test_logs'},
            'device': {'use_gpu': False}
        }
        trainer = GenericRLTrainer(env, agent, config)
        
        # Mock episode to terminate quickly
        original_step = env.step
        def mock_step(action):
            obs, reward, terminated, truncated, info = original_step(action)
            return obs, reward, True, truncated, info  # Always terminate
        
        env.step = mock_step
        
        episode_reward, episode_length = trainer.run_episode()
        assert isinstance(episode_reward, float)
        assert isinstance(episode_length, int)
        assert episode_length > 0
        
        trainer.close()
        env.close()
    
    def test_evaluate():
        env = gym.make('CartPole-v1')
        agent = RandomAgent(env.action_space, env.observation_space)
        config = {
            'training': {'total_timesteps': 100, 'update_frequency': 10},
            'logging': {'log_interval': 5, 'save_interval': 10, 'eval_interval': 5, 'log_dir': 'test_logs'},
            'device': {'use_gpu': False}
        }
        trainer = GenericRLTrainer(env, agent, config)
        
        # Mock episodes to terminate quickly
        original_step = env.step
        def mock_step(action):
            obs, reward, terminated, truncated, info = original_step(action)
            return obs, reward, True, truncated, info  # Always terminate
        
        env.step = mock_step
        
        eval_reward = trainer.evaluate(num_episodes=2)
        assert isinstance(eval_reward, float)
        assert eval_reward > 0
        
        trainer.close()
        env.close()
    
    tests = [
        ("trainer_initialization", test_trainer_initialization),
        ("run_episode", test_run_episode),
        ("evaluate", test_evaluate)
    ]
    
    return run_test_module("Generic Trainer", tests)

def main():
    """Run all tests."""
    print("="*80)
    print("TRIDENT ISLAND RL AGENT - UNIT TEST SUITE")
    print("="*80)
    
    total_passed = 0
    total_failed = 0
    
    try:
        # Run all test modules
        passed, failed = test_rl_components()
        total_passed += passed
        total_failed += failed
        
        passed, failed = test_config_loader()
        total_passed += passed
        total_failed += failed
        
        passed, failed = test_mappo_algorithm()
        total_passed += passed
        total_failed += failed
        
        passed, failed = test_generic_trainer()
        total_passed += passed
        total_failed += failed
        
    except Exception as e:
        print(f"Test suite failed with error: {e}")
        traceback.print_exc()
        return 1
    
    # Print final results
    print("\n" + "="*80)
    print("FINAL RESULTS")
    print("="*80)
    print(f"Total Tests: {total_passed + total_failed}")
    print(f"Passed: {total_passed}")
    print(f"Failed: {total_failed}")
    
    if total_failed == 0:
        print("🎉 ALL TESTS PASSED!")
        return 0
    else:
        print(f"❌ {total_failed} TESTS FAILED")
        return 1

if __name__ == "__main__":
    sys.exit(main())
