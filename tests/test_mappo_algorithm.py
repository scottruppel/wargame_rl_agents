"""
Unit tests for MAPPO algorithm.

Author: Trident Island RL Team
Version: 1.0
Status: Phase 0 - Generic Infrastructure
"""

import pytest
import torch
import numpy as np
from unittest.mock import Mock, patch

from src.training.mappo_algorithm import (
    CentralizedCritic, MAPPOAgent, MAPPOAlgorithm
)


class TestCentralizedCritic:
    """Test centralized critic network."""
    
    def test_centralized_critic_initialization(self):
        """Test centralized critic initialization."""
        critic = CentralizedCritic(
            global_state_dim=10,
            agent_obs_dim=5,
            num_agents=3,
            hidden_sizes=[64, 32],
            activation='tanh'
        )
        
        assert critic.global_state_dim == 10
        assert critic.agent_obs_dim == 5
        assert critic.num_agents == 3
        assert len(critic.network) == 3  # 2 hidden + 1 output
    
    def test_centralized_critic_forward(self):
        """Test centralized critic forward pass."""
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
        assert not torch.isinf(values).any()
    
    def test_centralized_critic_different_activations(self):
        """Test centralized critic with different activations."""
        for activation in ['tanh', 'relu', 'leaky_relu']:
            critic = CentralizedCritic(
                global_state_dim=5,
                agent_obs_dim=3,
                num_agents=2,
                hidden_sizes=[32],
                activation=activation
            )
            
            global_state = torch.randn(2, 5)
            agent_observations = torch.randn(2, 2, 3)
            
            values = critic(global_state, agent_observations)
            assert values.shape == (2, 2)


class TestMAPPOAgent:
    """Test MAPPO agent network."""
    
    def test_mappo_agent_initialization(self):
        """Test MAPPO agent initialization."""
        agent = MAPPOAgent(
            obs_dim=8,
            action_dim=4,
            hidden_sizes=[64, 32],
            activation='tanh',
            use_action_masking=True
        )
        
        assert agent.obs_dim == 8
        assert agent.action_dim == 4
        assert agent.use_action_masking == True
        assert len(agent.policy_network) == 3  # 2 hidden + 1 output
    
    def test_mappo_agent_forward(self):
        """Test MAPPO agent forward pass."""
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
        assert not torch.isnan(action_probs).any()
    
    def test_mappo_agent_get_action(self):
        """Test MAPPO agent action selection."""
        agent = MAPPOAgent(
            obs_dim=8,
            action_dim=4,
            hidden_sizes=[32],
            activation='tanh'
        )
        
        observations = torch.randn(3, 8)
        action_masks = torch.ones(3, 4)
        
        # Test stochastic action selection
        actions, logits, probs = agent.get_action(observations, action_masks, deterministic=False)
        
        assert actions.shape == (3,)
        assert logits.shape == (3, 4)
        assert probs.shape == (3, 4)
        assert all(0 <= a < 4 for a in actions)
        
        # Test deterministic action selection
        actions_det, _, _ = agent.get_action(observations, action_masks, deterministic=True)
        
        assert actions_det.shape == (3,)
        assert all(0 <= a < 4 for a in actions_det)
    
    def test_mappo_agent_action_masking(self):
        """Test MAPPO agent with action masking."""
        agent = MAPPOAgent(
            obs_dim=8,
            action_dim=4,
            hidden_sizes=[32],
            activation='tanh',
            use_action_masking=True
        )
        
        observations = torch.randn(2, 8)
        action_masks = torch.tensor([[1, 0, 1, 0], [0, 1, 0, 1]])  # Some actions invalid
        
        action_logits, action_probs = agent(observations, action_masks)
        
        # Check that invalid actions have zero probability
        assert torch.allclose(action_probs[0, 1], torch.tensor(0.0), atol=1e-6)
        assert torch.allclose(action_probs[0, 3], torch.tensor(0.0), atol=1e-6)
        assert torch.allclose(action_probs[1, 0], torch.tensor(0.0), atol=1e-6)
        assert torch.allclose(action_probs[1, 2], torch.tensor(0.0), atol=1e-6)
        
        # Check that valid actions have non-zero probability
        assert action_probs[0, 0] > 0
        assert action_probs[0, 2] > 0
        assert action_probs[1, 1] > 0
        assert action_probs[1, 3] > 0


class TestMAPPOAlgorithm:
    """Test MAPPO algorithm."""
    
    @pytest.fixture
    def mappo_config(self):
        """Create MAPPO configuration for testing."""
        return {
            'learning_rate': 3e-4,
            'gamma': 0.99,
            'gae_lambda': 0.95,
            'clip_ratio': 0.2,
            'value_loss_coef': 0.5,
            'entropy_coef': 0.01,
            'max_grad_norm': 0.5,
            'n_epochs': 2,
            'batch_size': 32,
            'hidden_sizes': [64, 32],
            'activation': 'tanh',
            'use_action_masking': True
        }
    
    def test_mappo_algorithm_initialization(self, mappo_config):
        """Test MAPPO algorithm initialization."""
        mappo = MAPPOAlgorithm(
            num_agents=3,
            global_state_dim=10,
            agent_obs_dim=5,
            agent_action_dim=4,
            config=mappo_config,
            device='cpu'
        )
        
        assert mappo.num_agents == 3
        assert mappo.global_state_dim == 10
        assert mappo.agent_obs_dim == 5
        assert mappo.agent_action_dim == 4
        assert mappo.device == 'cpu'
        
        # Check that networks are initialized
        assert mappo.centralized_critic is not None
        assert mappo.agent_network is not None
        assert mappo.critic_optimizer is not None
        assert mappo.agent_optimizer is not None
    
    def test_mappo_collect_experience(self, mappo_config):
        """Test experience collection."""
        mappo = MAPPOAlgorithm(
            num_agents=2,
            global_state_dim=8,
            agent_obs_dim=4,
            agent_action_dim=3,
            config=mappo_config,
            device='cpu'
        )
        
        batch_size = 5
        global_states = torch.randn(batch_size, 8)
        agent_observations = torch.randn(batch_size, 2, 4)
        actions = torch.randint(0, 3, (batch_size, 2))
        rewards = torch.randn(batch_size, 2)
        next_global_states = torch.randn(batch_size, 8)
        next_agent_observations = torch.randn(batch_size, 2, 4)
        dones = torch.randint(0, 2, (batch_size,)).bool()
        action_masks = torch.ones(batch_size, 2, 3)
        
        # Collect experience
        mappo.collect_experience(
            global_states, agent_observations, actions, rewards,
            next_global_states, next_agent_observations, dones,
            action_masks
        )
        
        assert len(mappo.experience_buffer) == 1
    
    def test_mappo_compute_advantages(self, mappo_config):
        """Test advantage computation."""
        mappo = MAPPOAlgorithm(
            num_agents=2,
            global_state_dim=8,
            agent_obs_dim=4,
            agent_action_dim=3,
            config=mappo_config,
            device='cpu'
        )
        
        batch_size = 4
        global_states = torch.randn(batch_size, 8)
        agent_observations = torch.randn(batch_size, 2, 4)
        rewards = torch.randn(batch_size, 2)
        dones = torch.randint(0, 2, (batch_size,)).bool()
        
        advantages, returns = mappo.compute_advantages(
            global_states, agent_observations, rewards, dones
        )
        
        assert advantages.shape == (batch_size, 2)
        assert returns.shape == (batch_size, 2)
        assert not torch.isnan(advantages).any()
        assert not torch.isnan(returns).any()
    
    def test_mappo_get_actions(self, mappo_config):
        """Test action selection."""
        mappo = MAPPOAlgorithm(
            num_agents=2,
            global_state_dim=8,
            agent_obs_dim=4,
            agent_action_dim=3,
            config=mappo_config,
            device='cpu'
        )
        
        global_state = torch.randn(8)
        agent_observations = torch.randn(2, 4)
        action_masks = torch.ones(2, 3)
        
        # Test stochastic actions
        actions = mappo.get_actions(
            global_state, agent_observations, action_masks, deterministic=False
        )
        
        assert actions.shape == (2,)
        assert all(0 <= a < 3 for a in actions)
        
        # Test deterministic actions
        actions_det = mappo.get_actions(
            global_state, agent_observations, action_masks, deterministic=True
        )
        
        assert actions_det.shape == (2,)
        assert all(0 <= a < 3 for a in actions_det)
    
    def test_mappo_update_empty_buffer(self, mappo_config):
        """Test update with empty experience buffer."""
        mappo = MAPPOAlgorithm(
            num_agents=2,
            global_state_dim=8,
            agent_obs_dim=4,
            agent_action_dim=3,
            config=mappo_config,
            device='cpu'
        )
        
        # Update with empty buffer
        metrics = mappo.update()
        
        assert metrics == {}
    
    def test_mappo_save_load(self, mappo_config, tmp_path):
        """Test saving and loading MAPPO model."""
        mappo = MAPPOAlgorithm(
            num_agents=2,
            global_state_dim=8,
            agent_obs_dim=4,
            agent_action_dim=3,
            config=mappo_config,
            device='cpu'
        )
        
        # Save model
        save_path = tmp_path / "mappo_model.pt"
        mappo.save(str(save_path))
        
        # Create new instance and load
        mappo_loaded = MAPPOAlgorithm(
            num_agents=2,
            global_state_dim=8,
            agent_obs_dim=4,
            agent_action_dim=3,
            config=mappo_config,
            device='cpu'
        )
        
        mappo_loaded.load(str(save_path))
        
        # Check that models are loaded
        assert mappo_loaded.centralized_critic is not None
        assert mappo_loaded.agent_network is not None


class TestMAPPOIntegration:
    """Test MAPPO algorithm integration."""
    
    def test_mappo_full_training_cycle(self):
        """Test full MAPPO training cycle."""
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
        
        # Collect some experience
        for _ in range(20):  # More than batch_size
            global_states = torch.randn(1, 8)
            agent_observations = torch.randn(1, 2, 4)
            actions = torch.randint(0, 3, (1, 2))
            rewards = torch.randn(1, 2)
            next_global_states = torch.randn(1, 8)
            next_agent_observations = torch.randn(1, 2, 4)
            dones = torch.randint(0, 2, (1,)).bool()
            action_masks = torch.ones(1, 2, 3)
            
            mappo.collect_experience(
                global_states, agent_observations, actions, rewards,
                next_global_states, next_agent_observations, dones,
                action_masks
            )
        
        # Update networks
        metrics = mappo.update()
        
        assert 'policy_loss' in metrics
        assert 'value_loss' in metrics
        assert 'entropy' in metrics
        assert 'total_loss' in metrics
        assert all(isinstance(v, float) for v in metrics.values())


if __name__ == '__main__':
    pytest.main([__file__])





