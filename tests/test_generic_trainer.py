"""
Unit tests for generic RL trainer.

Author: Trident Island RL Team
Version: 1.0
Status: Phase 0 - Generic Infrastructure
"""

import pytest
import gymnasium as gym
import numpy as np
import torch
from unittest.mock import Mock, patch, MagicMock

from src.training.generic_trainer import GenericRLTrainer
from src.agents.random_agent import RandomAgent


class TestGenericRLTrainer:
    """Test generic RL trainer functionality."""
    
    @pytest.fixture
    def mock_env(self):
        """Create mock environment for testing."""
        env = Mock()
        env.reset.return_value = (np.random.randn(4), {})
        env.step.return_value = (np.random.randn(4), 1.0, False, False, {})
        env.close.return_value = None
        return env
    
    @pytest.fixture
    def mock_agent(self):
        """Create mock agent for testing."""
        agent = Mock()
        agent.act.return_value = 0
        agent.collect_experience.return_value = None
        agent.update.return_value = {'policy_loss': 0.1, 'value_loss': 0.2}
        agent.reset.return_value = None
        return agent
    
    @pytest.fixture
    def trainer_config(self):
        """Create trainer configuration for testing."""
        return {
            'training': {
                'total_timesteps': 100,
                'update_frequency': 10,
                'learning_rate': 3e-4
            },
            'logging': {
                'log_interval': 5,
                'save_interval': 10,
                'eval_interval': 5,
                'log_dir': 'test_logs'
            },
            'device': {
                'use_gpu': False
            }
        }
    
    def test_trainer_initialization(self, mock_env, mock_agent, trainer_config):
        """Test trainer initialization."""
        trainer = GenericRLTrainer(mock_env, mock_agent, trainer_config)
        
        assert trainer.env == mock_env
        assert trainer.agent == mock_agent
        assert trainer.config == trainer_config
        assert trainer.episode_count == 0
        assert trainer.timestep_count == 0
        assert trainer.best_reward == float('-inf')
    
    def test_trainer_with_gpu_monitoring(self, mock_env, mock_agent):
        """Test trainer with GPU monitoring enabled."""
        config = {
            'training': {'total_timesteps': 100, 'update_frequency': 10},
            'logging': {'log_interval': 5, 'save_interval': 10, 'eval_interval': 5, 'log_dir': 'test_logs'},
            'device': {'use_gpu': True, 'gpu_id': 0}
        }
        
        with patch('src.training.generic_trainer.GPUMonitor') as mock_gpu_monitor:
            trainer = GenericRLTrainer(mock_env, mock_agent, config)
            
            # Check that GPU monitor was created
            mock_gpu_monitor.assert_called_once_with(gpu_id=0)
    
    def test_run_episode(self, mock_env, mock_agent, trainer_config):
        """Test running a single episode."""
        trainer = GenericRLTrainer(mock_env, mock_agent, trainer_config)
        
        # Mock episode to terminate quickly
        mock_env.step.return_value = (np.random.randn(4), 1.0, True, False, {})
        
        episode_reward, episode_length = trainer.run_episode()
        
        assert isinstance(episode_reward, float)
        assert isinstance(episode_length, int)
        assert episode_length > 0
        
        # Check that agent methods were called
        mock_agent.act.assert_called()
        mock_agent.collect_experience.assert_called()
        mock_agent.reset.assert_called()
    
    def test_evaluate(self, mock_env, mock_agent, trainer_config):
        """Test agent evaluation."""
        trainer = GenericRLTrainer(mock_env, mock_agent, trainer_config)
        
        # Mock evaluation episodes
        mock_env.step.return_value = (np.random.randn(4), 1.0, True, False, {})
        
        eval_reward = trainer.evaluate(num_episodes=3)
        
        assert isinstance(eval_reward, float)
        assert eval_reward > 0
        
        # Check that agent.act was called for each episode
        assert mock_agent.act.call_count >= 3
    
    def test_training_loop_short(self, mock_env, mock_agent, trainer_config):
        """Test short training loop."""
        # Short training for testing
        config = trainer_config.copy()
        config['training']['total_timesteps'] = 20
        config['training']['update_frequency'] = 5
        
        trainer = GenericRLTrainer(mock_env, mock_agent, config)
        
        # Mock episodes to terminate quickly
        mock_env.step.return_value = (np.random.randn(4), 1.0, True, False, {})
        
        results = trainer.train()
        
        assert isinstance(results, dict)
        assert 'total_episodes' in results
        assert 'total_timesteps' in results
        assert 'final_eval_reward' in results
        assert 'best_reward' in results
        assert 'training_time' in results
        
        # Check that training completed
        assert results['total_timesteps'] >= 20
    
    def test_log_episode_stats(self, mock_env, mock_agent, trainer_config):
        """Test episode statistics logging."""
        trainer = GenericRLTrainer(mock_env, mock_agent, trainer_config)
        
        # Add some episode data
        trainer.episode_rewards = [10.0, 15.0, 20.0]
        trainer.episode_lengths = [5, 7, 8]
        trainer.episode_count = 3
        
        # Should not raise an exception
        trainer.log_episode_stats()
    
    def test_save_checkpoint(self, mock_env, mock_agent, trainer_config, tmp_path):
        """Test checkpoint saving."""
        config = trainer_config.copy()
        config['logging']['log_dir'] = str(tmp_path)
        
        trainer = GenericRLTrainer(mock_env, mock_agent, config)
        
        # Add some training data
        trainer.episode_count = 10
        trainer.timestep_count = 100
        trainer.best_reward = 25.0
        trainer.episode_rewards = [10.0, 15.0, 20.0]
        trainer.episode_lengths = [5, 7, 8]
        trainer.training_metrics = [{'loss': 0.1}]
        
        # Save checkpoint
        trainer.save_checkpoint()
        
        # Check that checkpoint directory was created
        checkpoint_dir = tmp_path / 'checkpoints'
        assert checkpoint_dir.exists()
        
        # Check that checkpoint file exists
        checkpoint_files = list(checkpoint_dir.glob('checkpoint_episode_*.pt'))
        assert len(checkpoint_files) == 1
    
    def test_load_checkpoint(self, mock_env, mock_agent, trainer_config, tmp_path):
        """Test checkpoint loading."""
        config = trainer_config.copy()
        config['logging']['log_dir'] = str(tmp_path)
        
        trainer = GenericRLTrainer(mock_env, mock_agent, config)
        
        # Create a mock checkpoint
        checkpoint_data = {
            'episode_count': 50,
            'timestep_count': 500,
            'best_reward': 30.0,
            'episode_rewards': [10.0, 15.0, 20.0],
            'episode_lengths': [5, 7, 8],
            'training_metrics': [{'loss': 0.1}]
        }
        
        checkpoint_path = tmp_path / 'test_checkpoint.pt'
        torch.save(checkpoint_data, checkpoint_path)
        
        # Load checkpoint
        trainer.load_checkpoint(str(checkpoint_path))
        
        # Check that values were loaded
        assert trainer.episode_count == 50
        assert trainer.timestep_count == 500
        assert trainer.best_reward == 30.0
        assert trainer.episode_rewards == [10.0, 15.0, 20.0]
        assert trainer.episode_lengths == [5, 7, 8]
        assert trainer.training_metrics == [{'loss': 0.1}]
    
    def test_get_training_stats(self, mock_env, mock_agent, trainer_config):
        """Test getting training statistics."""
        trainer = GenericRLTrainer(mock_env, mock_agent, trainer_config)
        
        # Add some training data
        trainer.episode_count = 10
        trainer.timestep_count = 100
        trainer.best_reward = 25.0
        trainer.episode_rewards = [10.0, 15.0, 20.0, 25.0, 30.0]
        trainer.episode_lengths = [5, 7, 8, 9, 10]
        
        stats = trainer.get_training_stats()
        
        assert isinstance(stats, dict)
        assert 'episode_count' in stats
        assert 'timestep_count' in stats
        assert 'avg_reward' in stats
        assert 'std_reward' in stats
        assert 'avg_length' in stats
        assert 'std_length' in stats
        assert 'best_reward' in stats
        assert 'training_time' in stats
        
        # Check specific values
        assert stats['episode_count'] == 10
        assert stats['timestep_count'] == 100
        assert stats['best_reward'] == 25.0
        assert stats['avg_reward'] == 20.0  # Mean of [10, 15, 20, 25, 30]
    
    def test_get_training_stats_empty(self, mock_env, mock_agent, trainer_config):
        """Test getting training statistics with no data."""
        trainer = GenericRLTrainer(mock_env, mock_agent, trainer_config)
        
        stats = trainer.get_training_stats()
        
        assert stats == {}
    
    def test_close(self, mock_env, mock_agent, trainer_config):
        """Test trainer cleanup."""
        trainer = GenericRLTrainer(mock_env, mock_agent, trainer_config)
        
        # Should not raise an exception
        trainer.close()
        
        # Check that environment was closed
        mock_env.close.assert_called_once()
    
    def test_trainer_with_real_agent(self):
        """Test trainer with real RandomAgent."""
        env = gym.make('CartPole-v1')
        agent = RandomAgent(env.action_space, env.observation_space)
        
        config = {
            'training': {
                'total_timesteps': 50,
                'update_frequency': 10
            },
            'logging': {
                'log_interval': 5,
                'save_interval': 10,
                'eval_interval': 5,
                'log_dir': 'test_logs'
            },
            'device': {
                'use_gpu': False
            }
        }
        
        trainer = GenericRLTrainer(env, agent, config)
        
        # Mock episodes to terminate quickly
        original_step = env.step
        def mock_step(action):
            obs, reward, terminated, truncated, info = original_step(action)
            return obs, reward, True, truncated, info  # Always terminate
        
        env.step = mock_step
        
        # Run short training
        results = trainer.train()
        
        assert isinstance(results, dict)
        assert results['total_episodes'] > 0
        assert results['total_timesteps'] > 0
        
        # Cleanup
        trainer.close()
        env.close()


if __name__ == '__main__':
    pytest.main([__file__])





