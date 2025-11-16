"""
RL Agents Package

This package contains all reinforcement learning agent implementations.

Components:
- base_agent.py: Abstract base class for all agents
- random_agent.py: Simple random agent for testing
- hierarchical_agent.py: Hierarchical MAPPO agent
- trident_regime_detector.py: Regime detection for Trident Island
- trident_tactical_executor.py: Tactical execution for Trident Island
"""

from .base_agent import BaseRLAgent

__all__ = ['BaseRLAgent']






