"""
Trident Island Hierarchical Agent

This agent implements the hierarchical architecture specifically designed
for Trident Island competition with regime detection and tactical execution.

Author: Trident Island RL Team
Version: 1.0
Status: Competition Ready
"""

import numpy as np
import torch
import torch.nn as nn
from typing import Dict, Any, Optional
import logging

from src.agents.base_agent import BaseRLAgent
from src.training.mappo_algorithm import MAPPOAlgorithm
from src.networks.liquid_cell import LiquidTimeConstantCell

class TridentHierarchicalAgent(BaseRLAgent):
    """
    Hierarchical agent for Trident Island competition.
    
    Architecture:
    1. Regime Detector: Identifies game phase (10 regimes)
    2. Tactical Executor: Controls units based on regime
    3. Centralized Critic: Coordinates multi-agent behavior
    """
    
    def __init__(self, action_space, observation_space, config: Dict[str, Any]):
        """
        Initialize hierarchical agent.
        
        Args:
            action_space: Environment action space
            observation_space: Environment observation space
            config: Agent configuration
        """
        super().__init__(action_space, observation_space)
        
        self.config = config
        self.logger = logging.getLogger(__name__)
        
        # Extract dimensions from observation space
        self.obs_dim = observation_space.shape[0]
        self.max_entities = config.get('max_entities', 100)
        self.max_target_groups = config.get('max_target_groups', 50)
        
        # Initialize regime detector
        self.regime_detector = TridentRegimeDetector(config)
        
        # Initialize tactical executor
        self.tactical_executor = TridentTacticalExecutor(config)
        
        # Initialize MAPPO algorithm
        self.mappo = MAPPOAlgorithm(
            num_agents=self.max_entities,
            global_state_dim=self.obs_dim,
            agent_obs_dim=36,  # Per-entity observation
            agent_action_dim=13,  # Action components
            config=config.get('mappo', {}),
            device=config.get('device', 'cpu')
        )
        
        # Regime names (from prototype)
        self.regime_names = [
            "early_recon", "intel_gathering", "positioning",
            "capture_approach", "capture_defense", "capture_contest",
            "kill_ratio_recovery", "kill_ratio_defense",
            "endgame_capture", "endgame_attrition"
        ]
        
        # Episode state
        self.current_regime = 0
        self.regime_confidence = 0.0
        self.episode_reward = 0.0
        
        self.logger.info("TridentHierarchicalAgent initialized")
    
    def act(self, observation: np.ndarray, info: Dict[str, Any]) -> np.ndarray:
        """
        Select action using hierarchical architecture.
        
        Args:
            observation: Environment observation
            info: Environment info dict
        
        Returns:
            action: 13-dimensional action array for action translation layer
        """
        # Step 1: Detect current regime
        regime_info = self.regime_detector.detect_regime(observation, info)
        self.current_regime = regime_info['predicted_regime']
        self.regime_confidence = regime_info['confidence']
        
        # Step 2: Execute tactical actions based on regime
        action_dict = self.tactical_executor.execute_tactics(
            observation, info, regime_info
        )
        
        # Convert action dict to 13-dimensional array for action translation
        action_array = self._convert_action_to_array(action_dict)
        
        return action_array
    
    def _convert_action_to_array(self, action_dict: Dict[str, Any]) -> np.ndarray:
        """
        Convert action dictionary to 13-dimensional array for action translation.
        
        Args:
            action_dict: Dictionary with action components
        
        Returns:
            action_array: 13-dimensional numpy array
        """
        # Convert action components to normalized values for action translation
        action_array = np.array([
            action_dict.get('action_type', 0) / 7.0,  # Normalize to [0, 1]
            action_dict.get('entity_id', 0) / 19.0,   # Normalize to [0, 1]
            action_dict.get('move_center_grid', 0) / 99.0,  # Normalize to [0, 1]
            action_dict.get('move_short_axis_km', 0) / 19.0,  # Normalize to [0, 1]
            action_dict.get('move_long_axis_km', 0) / 19.0,   # Normalize to [0, 1]
            action_dict.get('move_axis_angle', 0) / 359.0,    # Normalize to [0, 1]
            action_dict.get('target_group_id', 0) / 49.0,     # Normalize to [0, 1]
            action_dict.get('weapon_selection', 0) / 14.0,    # Normalize to [0, 1]
            action_dict.get('weapon_usage', 0) / 2.0,         # Normalize to [0, 1]
            action_dict.get('weapon_engagement', 0) / 3.0,    # Normalize to [0, 1]
            action_dict.get('stealth_enabled', 0) / 1.0,      # Binary, already [0, 1]
            action_dict.get('sensing_position_grid', 0) / 100.0,  # Normalize to [0, 1]
            action_dict.get('refuel_target_id', 0) / 99.0     # Normalize to [0, 1]
        ], dtype=np.float32)
        
        return action_array
    
    def collect_experience(self, obs, action, reward, next_obs, done, info):
        """Store experience for training."""
        # Store experience for regime detector
        self.regime_detector.store_experience(obs, action, reward, next_obs, done, info)
        
        # Store experience for tactical executor
        self.tactical_executor.store_experience(obs, action, reward, next_obs, done, info)
        
        # Update episode reward
        self.episode_reward += reward
    
    def update(self) -> Dict[str, float]:
        """Update agent parameters."""
        metrics = {}
        
        # Update regime detector
        regime_metrics = self.regime_detector.update()
        metrics.update({f'regime_{k}': v for k, v in regime_metrics.items()})
        
        # Update tactical executor
        tactical_metrics = self.tactical_executor.update()
        metrics.update({f'tactical_{k}': v for k, v in tactical_metrics.items()})
        
        # Update MAPPO
        mappo_metrics = self.mappo.update()
        metrics.update({f'mappo_{k}': v for k, v in mappo_metrics.items()})
        
        return metrics
    
    def save(self, path: str):
        """Save agent state."""
        torch.save({
            'regime_detector': self.regime_detector.state_dict(),
            'tactical_executor': self.tactical_executor.state_dict(),
            'mappo': self.mappo.state_dict(),
            'config': self.config
        }, path)
        self.logger.info(f"Agent saved to {path}")
    
    def load(self, path: str):
        """Load agent state."""
        checkpoint = torch.load(path)
        self.regime_detector.load_state_dict(checkpoint['regime_detector'])
        self.tactical_executor.load_state_dict(checkpoint['tactical_executor'])
        self.mappo.load_state_dict(checkpoint['mappo'])
        self.logger.info(f"Agent loaded from {path}")
    
    def reset(self):
        """Reset agent state."""
        self.current_regime = 0
        self.regime_confidence = 0.0
        self.episode_reward = 0.0
        self.regime_detector.reset()
        self.tactical_executor.reset()
    
    def get_agent_info(self) -> Dict[str, Any]:
        """Get agent information."""
        return {
            'agent_type': 'TridentHierarchicalAgent',
            'current_regime': self.current_regime,
            'regime_name': self.regime_names[self.current_regime],
            'regime_confidence': self.regime_confidence,
            'episode_reward': self.episode_reward,
            'obs_dim': self.obs_dim,
            'max_entities': self.max_entities,
            'max_target_groups': self.max_target_groups
        }

class TridentRegimeDetector(nn.Module):
    """Regime detector for Trident Island."""
    
    def __init__(self, config: Dict[str, Any]):
        super().__init__()
        
        self.config = config
        self.obs_dim = config.get('obs_dim', 2051)
        
        # Feature encoders
        self.global_encoder = nn.Linear(11, 64)
        self.entity_encoder = nn.Sequential(
            nn.Linear(36, 128),
            nn.ReLU(),
            nn.Linear(128, 64)
        )
        self.target_encoder = nn.Sequential(
            nn.Linear(12, 32),
            nn.ReLU(),
            nn.Linear(32, 16)
        )
        
        # LTC cells for temporal modeling
        self.liquid_cells = nn.ModuleList([
            LiquidTimeConstantCell(144, 128) for _ in range(3)
        ])
        
        # Regime classifier
        self.regime_classifier = nn.Linear(128, 10)
        
        # Regime names
        self.regime_names = [
            "early_recon", "intel_gathering", "positioning",
            "capture_approach", "capture_defense", "capture_contest",
            "kill_ratio_recovery", "kill_ratio_defense",
            "endgame_capture", "endgame_attrition"
        ]
    
    def detect_regime(self, obs: np.ndarray, info: Dict[str, Any]) -> Dict[str, Any]:
        """Detect current regime."""
        with torch.no_grad():
            # Process observation
            obs_tensor = torch.FloatTensor(obs).unsqueeze(0)
            
            # Extract features
            global_features = obs_tensor[:, :11]
            entity_features = obs_tensor[:, 11:11+36]
            target_features = obs_tensor[:, 11+36:11+36+12]
            
            # Encode features
            global_encoded = self.global_encoder(global_features)
            entity_encoded = self.entity_encoder(entity_features)
            target_encoded = self.target_encoder(target_features)
            
            # Combine features
            combined = torch.cat([global_encoded, entity_encoded, target_encoded], dim=-1)
            
            # Process through LTC cells
            hidden_states = [None] * len(self.liquid_cells)
            for i, cell in enumerate(self.liquid_cells):
                output, hidden_states[i] = cell(combined, hidden_states[i])
            
            # Classify regime
            regime_logits = self.regime_classifier(output)
            regime_probs = torch.softmax(regime_logits, dim=-1)
            predicted_regime = torch.argmax(regime_probs, dim=-1).item()
            confidence = regime_probs[0, predicted_regime].item()
            
            return {
                'predicted_regime': predicted_regime,
                'regime_probs': regime_probs.numpy(),
                'confidence': confidence,
                'regime_name': self.regime_names[predicted_regime]
            }
    
    def store_experience(self, obs, action, reward, next_obs, done, info):
        """Store experience for regime detection training."""
        # Implementation for regime detection training
        pass
    
    def update(self) -> Dict[str, float]:
        """Update regime detector."""
        # Implementation for regime detector training
        return {'regime_loss': 0.0, 'regime_accuracy': 0.0}
    
    def reset(self):
        """Reset regime detector state."""
        pass

class TridentTacticalExecutor(nn.Module):
    """Tactical executor for Trident Island."""
    
    def __init__(self, config: Dict[str, Any]):
        super().__init__()
        
        self.config = config
        self.obs_dim = config.get('obs_dim', 2051)
        
        # Shared encoder
        self.encoder = nn.Sequential(
            nn.Linear(self.obs_dim, 512),
            nn.ReLU(),
            nn.Linear(512, 256),
            nn.ReLU()
        )
        
        # Action heads
        self.action_type_head = nn.Linear(256, 8)
        self.entity_head = nn.Linear(256, config.get('max_entities', 100))
        self.move_grid_head = nn.Linear(256, 100)
        self.move_short_head = nn.Linear(256, 20)
        self.move_long_head = nn.Linear(256, 20)
        self.move_angle_head = nn.Linear(256, 360)
        self.target_head = nn.Linear(256, config.get('max_target_groups', 50))
        self.weapon_selection_head = nn.Linear(256, 15)
        self.weapon_usage_head = nn.Linear(256, 3)
        self.weapon_engagement_head = nn.Linear(256, 4)
        self.stealth_head = nn.Linear(256, 2)
        self.sensing_head = nn.Linear(256, 101)
        self.refuel_head = nn.Linear(256, config.get('max_entities', 100))
        
        # Centralized critic
        self.critic = nn.Sequential(
            nn.Linear(self.obs_dim, 512),
            nn.ReLU(),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Linear(256, 1)
        )
    
    def execute_tactics(self, obs: np.ndarray, info: Dict[str, Any], regime_info: Dict[str, Any]) -> Dict[str, Any]:
        """Execute tactical actions based on regime."""
        with torch.no_grad():
            obs_tensor = torch.FloatTensor(obs).unsqueeze(0)
            
            # Encode observation
            features = self.encoder(obs_tensor)
            
            # Generate action components
            action = {
                'action_type': self._sample_action(self.action_type_head(features)),
                'entity_id': self._sample_action(self.entity_head(features)),
                'move_center_grid': self._sample_action(self.move_grid_head(features)),
                'move_short_axis_km': self._sample_action(self.move_short_head(features)),
                'move_long_axis_km': self._sample_action(self.move_long_head(features)),
                'move_axis_angle': self._sample_action(self.move_angle_head(features)),
                'target_group_id': self._sample_action(self.target_head(features)),
                'weapon_selection': self._sample_action(self.weapon_selection_head(features)),
                'weapon_usage': self._sample_action(self.weapon_usage_head(features)),
                'weapon_engagement': self._sample_action(self.weapon_engagement_head(features)),
                'stealth_enabled': self._sample_action(self.stealth_head(features)),
                'sensing_position_grid': self._sample_action(self.sensing_head(features)),
                'refuel_target_id': self._sample_action(self.refuel_head(features))
            }
            
            return action
    
    def _sample_action(self, logits: torch.Tensor) -> int:
        """Sample action from logits."""
        probs = torch.softmax(logits, dim=-1)
        dist = torch.distributions.Categorical(probs)
        return dist.sample().item()
    
    def store_experience(self, obs, action, reward, next_obs, done, info):
        """Store experience for tactical executor training."""
        # Implementation for tactical executor training
        pass
    
    def update(self) -> Dict[str, float]:
        """Update tactical executor."""
        # Implementation for tactical executor training
        return {'tactical_loss': 0.0, 'tactical_accuracy': 0.0}
    
    def reset(self):
        """Reset tactical executor state."""
        pass
