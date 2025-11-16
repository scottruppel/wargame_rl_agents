"""
Unit tests for RL components.

Author: Trident Island RL Team
Version: 1.0
Status: Phase 0 - Generic Infrastructure
"""

import pytest
import numpy as np
import torch
from unittest.mock import Mock, patch

from src.utils.rl_components import (
    calculate_gae, normalize_advantages, apply_action_mask,
    ExperienceBuffer, TrajectoryBuffer, compute_returns,
    compute_advantages, flatten_dict_actions, unflatten_dict_actions
)


class TestGAE:
    """Test Generalized Advantage Estimation."""
    
    def test_calculate_gae_basic(self):
        """Test basic GAE calculation."""
        rewards = [1.0, 0.5, 2.0, 0.0]
        values = [0.8, 1.2, 1.5, 0.0]
        dones = [False, False, False, True]
        next_value = 0.0
        
        advantages, returns = calculate_gae(rewards, values, dones, next_value)
        
        assert len(advantages) == len(rewards)
        assert len(returns) == len(rewards)
        assert all(isinstance(a, float) for a in advantages)
        assert all(isinstance(r, float) for r in returns)
    
    def test_calculate_gae_single_step(self):
        """Test GAE with single step."""
        rewards = [1.0]
        values = [0.5]
        dones = [True]
        next_value = 0.0
        
        advantages, returns = calculate_gae(rewards, values, dones, next_value)
        
        assert len(advantages) == 1
        assert len(returns) == 1
        assert advantages[0] == 0.5  # reward - value
        assert returns[0] == 1.0  # advantage + value
    
    def test_calculate_gae_different_gamma_lambda(self):
        """Test GAE with different gamma and lambda values."""
        rewards = [1.0, 0.5, 2.0]
        values = [0.8, 1.2, 1.5]
        dones = [False, False, True]
        next_value = 0.0
        
        advantages, returns = calculate_gae(
            rewards, values, dones, next_value, gamma=0.9, gae_lambda=0.8
        )
        
        assert len(advantages) == len(rewards)
        assert len(returns) == len(rewards)


class TestAdvantageNormalization:
    """Test advantage normalization."""
    
    def test_normalize_advantages_basic(self):
        """Test basic advantage normalization."""
        advantages = np.array([1.0, 2.0, 3.0, 4.0])
        normalized = normalize_advantages(advantages)
        
        assert np.isclose(normalized.mean(), 0.0, atol=1e-8)
        assert np.isclose(normalized.std(), 1.0, atol=1e-8)
    
    def test_normalize_advantages_constant(self):
        """Test normalization with constant advantages."""
        advantages = np.array([1.0, 1.0, 1.0, 1.0])
        normalized = normalize_advantages(advantages)
        
        assert np.allclose(normalized, 0.0, atol=1e-8)
    
    def test_normalize_advantages_single_value(self):
        """Test normalization with single value."""
        advantages = np.array([5.0])
        normalized = normalize_advantages(advantages)
        
        assert np.isclose(normalized[0], 0.0, atol=1e-8)


class TestActionMasking:
    """Test action masking functionality."""
    
    def test_apply_action_mask_basic(self):
        """Test basic action masking."""
        logits = torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
        mask = torch.tensor([[1, 0, 1], [0, 1, 1]])
        
        masked_logits = apply_action_mask(logits, mask)
        
        # Check that masked actions are set to -inf
        assert torch.isinf(masked_logits[0, 1])
        assert torch.isinf(masked_logits[1, 0])
        
        # Check that unmasked actions are unchanged
        assert torch.equal(masked_logits[0, 0], logits[0, 0])
        assert torch.equal(masked_logits[0, 2], logits[0, 2])
        assert torch.equal(masked_logits[1, 1], logits[1, 1])
        assert torch.equal(masked_logits[1, 2], logits[1, 2])
    
    def test_apply_action_mask_all_valid(self):
        """Test action masking with all actions valid."""
        logits = torch.tensor([[1.0, 2.0, 3.0]])
        mask = torch.tensor([[1, 1, 1]])
        
        masked_logits = apply_action_mask(logits, mask)
        
        assert torch.equal(masked_logits, logits)
    
    def test_apply_action_mask_all_invalid(self):
        """Test action masking with all actions invalid."""
        logits = torch.tensor([[1.0, 2.0, 3.0]])
        mask = torch.tensor([[0, 0, 0]])
        
        masked_logits = apply_action_mask(logits, mask)
        
        assert torch.all(torch.isinf(masked_logits))


class TestExperienceBuffer:
    """Test experience buffer functionality."""
    
    def test_experience_buffer_basic(self):
        """Test basic experience buffer operations."""
        buffer = ExperienceBuffer(capacity=5)
        
        # Test empty buffer
        assert len(buffer) == 0
        assert not buffer.is_full()
        
        # Add experiences
        for i in range(3):
            buffer.push({'obs': np.random.randn(4), 'action': i, 'reward': i * 0.1})
        
        assert len(buffer) == 3
        assert not buffer.is_full()
        
        # Test sampling
        sample = buffer.sample(2)
        assert len(sample) == 2
        
        # Test sequential sampling
        seq_sample = buffer.sample_sequential(2)
        assert len(seq_sample) == 2
    
    def test_experience_buffer_capacity(self):
        """Test experience buffer capacity handling."""
        buffer = ExperienceBuffer(capacity=3)
        
        # Fill buffer
        for i in range(5):
            buffer.push({'obs': np.random.randn(4), 'action': i, 'reward': i * 0.1})
        
        assert len(buffer) == 3
        assert buffer.is_full()
    
    def test_experience_buffer_clear(self):
        """Test clearing experience buffer."""
        buffer = ExperienceBuffer(capacity=5)
        
        # Add experiences
        for i in range(3):
            buffer.push({'obs': np.random.randn(4), 'action': i, 'reward': i * 0.1})
        
        assert len(buffer) == 3
        
        # Clear buffer
        buffer.clear()
        assert len(buffer) == 0
        assert not buffer.is_full()


class TestTrajectoryBuffer:
    """Test trajectory buffer functionality."""
    
    def test_trajectory_buffer_basic(self):
        """Test basic trajectory buffer operations."""
        buffer = TrajectoryBuffer()
        
        # Test empty buffer
        assert len(buffer) == 0
        
        # Add steps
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
    
    def test_trajectory_buffer_multiple_episodes(self):
        """Test trajectory buffer with multiple episodes."""
        buffer = TrajectoryBuffer()
        
        # First episode
        for i in range(2):
            buffer.add_step(
                obs=np.random.randn(4),
                action=i,
                reward=i * 0.1,
                next_obs=np.random.randn(4),
                done=(i == 1),
                info={}
            )
        
        # Second episode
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
        assert len(trajectories) == 2
        assert len(trajectories[0]) == 2
        assert len(trajectories[1]) == 3
    
    def test_trajectory_buffer_clear(self):
        """Test clearing trajectory buffer."""
        buffer = TrajectoryBuffer()
        
        # Add steps
        buffer.add_step(
            obs=np.random.randn(4),
            action=0,
            reward=0.1,
            next_obs=np.random.randn(4),
            done=True,
            info={}
        )
        
        assert len(buffer) == 1
        
        # Clear buffer
        buffer.clear()
        assert len(buffer) == 0


class TestUtilityFunctions:
    """Test utility functions."""
    
    def test_compute_returns(self):
        """Test return computation."""
        rewards = [1.0, 0.5, 2.0, 0.0]
        returns = compute_returns(rewards, gamma=0.9)
        
        assert len(returns) == len(rewards)
        assert all(isinstance(r, float) for r in returns)
        assert returns[-1] == rewards[-1]  # Last return equals last reward
    
    def test_compute_advantages(self):
        """Test advantage computation."""
        rewards = [1.0, 0.5, 2.0]
        values = [0.8, 1.2, 1.5]
        advantages = compute_advantages(rewards, values, gamma=0.9, gae_lambda=0.8)
        
        assert len(advantages) == len(rewards)
        assert all(isinstance(a, float) for a in advantages)
    
    def test_flatten_dict_actions(self):
        """Test flattening dictionary actions."""
        actions = [
            {'action1': 1, 'action2': 2},
            {'action1': 3, 'action2': 4},
            {'action1': 5, 'action2': 6}
        ]
        
        flattened = flatten_dict_actions(actions)
        
        assert 'action1' in flattened
        assert 'action2' in flattened
        assert flattened['action1'] == [1, 3, 5]
        assert flattened['action2'] == [2, 4, 6]
    
    def test_unflatten_dict_actions(self):
        """Test unflattening dictionary actions."""
        flattened = {
            'action1': [1, 3, 5],
            'action2': [2, 4, 6]
        }
        
        actions = unflatten_dict_actions(flattened)
        
        assert len(actions) == 3
        assert actions[0] == {'action1': 1, 'action2': 2}
        assert actions[1] == {'action1': 3, 'action2': 4}
        assert actions[2] == {'action1': 5, 'action2': 6}
    
    def test_flatten_unflatten_roundtrip(self):
        """Test roundtrip flattening and unflattening."""
        original_actions = [
            {'action1': 1, 'action2': 2},
            {'action1': 3, 'action2': 4}
        ]
        
        flattened = flatten_dict_actions(original_actions)
        unflattened = unflatten_dict_actions(flattened)
        
        assert unflattened == original_actions


if __name__ == '__main__':
    pytest.main([__file__])





