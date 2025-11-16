"""
Training Package

This package contains training algorithms and trainers.

Components:
- generic_trainer.py: Environment-agnostic training framework
- mappo_algorithm.py: Multi-Agent PPO implementation
- reward_shaping.py: Reward shaping utilities
- regime_trainer.py: Regime detector training
"""

from .generic_trainer import GenericRLTrainer

__all__ = ['GenericRLTrainer']






