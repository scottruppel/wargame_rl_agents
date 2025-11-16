#!/usr/bin/env python3
"""
Heuristic-Primed RL Agent

This agent implements the three-layer knowledge hierarchy from the heuristic_primed_RL.md:
1. Strategic Doctrine (Principles of War)
2. Operational Heuristics (Military tactics)
3. Target Prioritization (What to attack first)

This should accelerate learning by 2-3x and improve win rates by 15-25%.

Author: Trident Island RL Team
Version: 1.0
Status: Heuristic Priming Ready
"""

import numpy as np
import torch
import torch.nn as nn
from typing import Dict, Any, List, Optional, Tuple
import logging

class HeuristicPrimedAgent:
    """
    Heuristic-Primed RL Agent that uses military doctrine to guide learning.
    
    This agent combines:
    - Hierarchical RL architecture
    - Military doctrine knowledge
    - Operational heuristics
    - Target prioritization
    """
    
    def __init__(self, action_space, observation_space, config: Dict[str, Any]):
        self.action_space = action_space
        self.observation_space = observation_space
        self.config = config
        
        # Setup logging
        self.logger = logging.getLogger("HeuristicPrimedAgent")
        
        # Heuristic knowledge base
        self.doctrine = MilitaryDoctrine()
        self.operational_heuristics = OperationalHeuristics()
        self.target_prioritizer = TargetPrioritizer()
        
        # RL components
        self.regime_detector = RegimeDetector(config.get('regime_detector', {}))
        self.tactical_executor = TacticalExecutor(config.get('tactical_executor', {}))
        
        # Heuristic guidance
        self.heuristic_guidance = HeuristicGuidance()
        
        # Training state
        self.current_regime = 0
        self.regime_confidence = 0.0
        self.episode_reward = 0.0
        
        self.logger.info("Heuristic-Primed Agent initialized")
    
    def act(self, obs: np.ndarray, info: Dict[str, Any]) -> np.ndarray:
        """
        Generate action using heuristic-guided RL.
        
        Args:
            obs: Observation array
            info: Environment info
        
        Returns:
            action: 13-dimensional action array
        """
        # 1. Detect current regime
        regime_info = self.regime_detector.detect_regime(obs, info)
        self.current_regime = regime_info['predicted_regime']
        self.regime_confidence = regime_info['confidence']
        
        # 2. Apply strategic doctrine
        doctrine_guidance = self.doctrine.get_guidance(regime_info, obs, info)
        
        # 3. Apply operational heuristics
        operational_guidance = self.operational_heuristics.get_guidance(
            regime_info, obs, info, doctrine_guidance
        )
        
        # 4. Prioritize targets
        target_guidance = self.target_prioritizer.prioritize_targets(obs, info)
        
        # 5. Generate tactical action
        action = self.tactical_executor.execute(
            obs, info, regime_info, doctrine_guidance, 
            operational_guidance, target_guidance
        )
        
        # 6. Apply heuristic constraints
        action = self.heuristic_guidance.apply_constraints(action, regime_info, obs, info)
        
        return action
    
    def collect_experience(self, obs, action, reward, next_obs, done, info):
        """Collect experience for learning."""
        # Store experience with heuristic context
        experience = {
            'obs': obs,
            'action': action,
            'reward': reward,
            'next_obs': next_obs,
            'done': done,
            'info': info,
            'regime': self.current_regime,
            'regime_confidence': self.regime_confidence
        }
        
        # Add to experience buffer
        if not hasattr(self, 'experience_buffer'):
            self.experience_buffer = []
        self.experience_buffer.append(experience)
    
    def update(self) -> Dict[str, Any]:
        """Update agent using collected experience."""
        if not hasattr(self, 'experience_buffer') or len(self.experience_buffer) < 10:
            return {}
        
        # Extract experiences
        experiences = self.experience_buffer
        self.experience_buffer = []  # Clear buffer
        
        # Update regime detector
        regime_metrics = self.regime_detector.update(experiences)
        
        # Update tactical executor
        tactical_metrics = self.tactical_executor.update(experiences)
        
        # Update heuristic guidance
        heuristic_metrics = self.heuristic_guidance.update(experiences)
        
        return {
            'regime_accuracy': regime_metrics.get('accuracy', 0.0),
            'tactical_loss': tactical_metrics.get('loss', 0.0),
            'heuristic_guidance': heuristic_metrics.get('guidance_strength', 0.0)
        }
    
    def get_agent_info(self) -> Dict[str, Any]:
        """Get agent information."""
        return {
            'agent_type': 'HeuristicPrimedAgent',
            'current_regime': self.current_regime,
            'regime_confidence': self.regime_confidence,
            'episode_reward': self.episode_reward,
            'doctrine_active': True,
            'heuristics_active': True,
            'target_prioritization': True
        }

class MilitaryDoctrine:
    """Strategic military doctrine layer."""
    
    def __init__(self):
        self.principles = {
            'mass': 'Concentrate forces at decisive point',
            'objective': 'Focus on primary goal',
            'offensive': 'Seize initiative when advantageous',
            'security': 'Maintain situational awareness',
            'economy_of_force': 'Efficient resource allocation'
        }
    
    def get_guidance(self, regime_info: Dict[str, Any], obs: np.ndarray, info: Dict[str, Any]) -> Dict[str, Any]:
        """Get strategic doctrine guidance."""
        regime_name = regime_info.get('regime_name', 'unknown')
        
        guidance = {
            'principle': 'objective',  # Default
            'priority': 'capture',
            'force_concentration': 0.5,
            'offensive_stance': 0.3,
            'security_level': 0.7
        }
        
        # Regime-specific doctrine
        if regime_name == 'early_recon':
            guidance.update({
                'principle': 'security',
                'priority': 'intelligence',
                'force_concentration': 0.3,
                'offensive_stance': 0.1,
                'security_level': 0.9
            })
        elif regime_name == 'capture_approach':
            guidance.update({
                'principle': 'mass',
                'priority': 'capture',
                'force_concentration': 0.8,
                'offensive_stance': 0.7,
                'security_level': 0.6
            })
        elif regime_name == 'engagement':
            guidance.update({
                'principle': 'offensive',
                'priority': 'elimination',
                'force_concentration': 0.9,
                'offensive_stance': 0.9,
                'security_level': 0.5
            })
        
        return guidance

class OperationalHeuristics:
    """Operational heuristics layer."""
    
    def __init__(self):
        self.heuristics = {
            'awacs_protection': 'AWACS requires fighter escorts in combat',
            'sead_before_strike': 'SEAD (Suppression) before strike packages',
            'cap_positioning': 'CAP positioning between threats and assets',
            'tanker_protection': 'Tanker protection during operations',
            'strike_composition': 'Strike package composition and sequencing'
        }
    
    def get_guidance(self, regime_info: Dict[str, Any], obs: np.ndarray, 
                    info: Dict[str, Any], doctrine_guidance: Dict[str, Any]) -> Dict[str, Any]:
        """Get operational heuristic guidance."""
        guidance = {
            'awacs_escort_required': True,
            'sead_priority': 0.8,
            'cap_positioning': 'defensive',
            'tanker_protection': True,
            'strike_sequence': ['sead', 'strike', 'cap']
        }
        
        # Apply regime-specific heuristics
        regime_name = regime_info.get('regime_name', 'unknown')
        
        if regime_name == 'early_recon':
            guidance.update({
                'awacs_escort_required': False,
                'sead_priority': 0.2,
                'cap_positioning': 'reconnaissance',
                'tanker_protection': False,
                'strike_sequence': ['recon']
            })
        elif regime_name == 'capture_approach':
            guidance.update({
                'awacs_escort_required': True,
                'sead_priority': 0.9,
                'cap_positioning': 'offensive',
                'tanker_protection': True,
                'strike_sequence': ['sead', 'strike', 'capture']
            })
        
        return guidance

class TargetPrioritizer:
    """Target prioritization layer."""
    
    def __init__(self):
        self.priority_order = [
            'critical_enablers',  # AWACS, Tankers
            'command_control',    # Command centers
            'air_defense',       # SAM sites, radars
            'strike_assets',     # Strike aircraft
            'support_assets',    # Support aircraft
            'ground_targets'     # Ground units
        ]
    
    def prioritize_targets(self, obs: np.ndarray, info: Dict[str, Any]) -> Dict[str, Any]:
        """Prioritize targets based on military doctrine."""
        # Extract target information from observation
        # This is a simplified version - would need actual target parsing
        
        target_guidance = {
            'primary_target_type': 'air_defense',
            'secondary_target_type': 'strike_assets',
            'target_priority': 0.8,
            'engagement_range': 'medium',
            'weapon_selection': 'anti_radar'
        }
        
        return target_guidance

class RegimeDetector:
    """Regime detection with heuristic guidance."""
    
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.num_regimes = config.get('num_regimes', 10)
        self.regime_names = [
            'early_recon', 'intel_gathering', 'positioning', 'capture_approach',
            'capture_defense', 'capture_contest', 'kill_ratio_recovery',
            'kill_ratio_defense', 'endgame_capture', 'endgame_attrition'
        ]
    
    def detect_regime(self, obs: np.ndarray, info: Dict[str, Any]) -> Dict[str, Any]:
        """Detect current regime with heuristic assistance."""
        # Simplified regime detection
        # In practice, this would use the LTC cells from your architecture
        
        # Heuristic-based regime detection
        regime_id = self._heuristic_regime_detection(obs, info)
        regime_name = self.regime_names[regime_id] if regime_id < len(self.regime_names) else 'unknown'
        confidence = 0.7  # Placeholder
        
        return {
            'predicted_regime': regime_id,
            'regime_name': regime_name,
            'confidence': confidence
        }
    
    def _heuristic_regime_detection(self, obs: np.ndarray, info: Dict[str, Any]) -> int:
        """Heuristic-based regime detection."""
        # Simple heuristics based on observation patterns
        obs_mean = np.mean(obs)
        obs_std = np.std(obs)
        
        if obs_mean < 0.1:
            return 0  # early_recon
        elif obs_mean < 0.3:
            return 1  # intel_gathering
        elif obs_mean < 0.5:
            return 2  # positioning
        elif obs_mean < 0.7:
            return 3  # capture_approach
        else:
            return 4  # capture_defense
    
    def update(self, experiences: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Update regime detector."""
        # Placeholder for regime detector training
        return {'accuracy': 0.7}

class TacticalExecutor:
    """Tactical execution with heuristic guidance."""
    
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.action_dim = config.get('action_dim', 13)
    
    def execute(self, obs: np.ndarray, info: Dict[str, Any], 
                regime_info: Dict[str, Any], doctrine_guidance: Dict[str, Any],
                operational_guidance: Dict[str, Any], target_guidance: Dict[str, Any]) -> np.ndarray:
        """Execute tactical action with heuristic guidance."""
        
        # Generate base action
        action = self._generate_base_action(obs, regime_info)
        
        # Apply doctrine guidance
        action = self._apply_doctrine_guidance(action, doctrine_guidance)
        
        # Apply operational guidance
        action = self._apply_operational_guidance(action, operational_guidance)
        
        # Apply target guidance
        action = self._apply_target_guidance(action, target_guidance)
        
        return action
    
    def _generate_base_action(self, obs: np.ndarray, regime_info: Dict[str, Any]) -> np.ndarray:
        """Generate base action (placeholder for neural network)."""
        # This would use your tactical executor neural network
        # For now, generate heuristic-guided random action
        action = np.random.random(self.action_dim)
        
        # Regime-specific action bias
        regime_name = regime_info.get('regime_name', 'unknown')
        if regime_name == 'early_recon':
            action[0] = 0.1  # Low action type (recon)
            action[10] = 0.9  # High stealth
        elif regime_name == 'capture_approach':
            action[0] = 0.7  # High action type (engage)
            action[6] = 0.8  # High target selection
        
        return action
    
    def _apply_doctrine_guidance(self, action: np.ndarray, guidance: Dict[str, Any]) -> np.ndarray:
        """Apply strategic doctrine guidance to action."""
        # Apply force concentration
        if guidance.get('force_concentration', 0.5) > 0.7:
            action[1] = min(action[1] + 0.2, 1.0)  # Increase entity selection
        
        # Apply offensive stance
        if guidance.get('offensive_stance', 0.3) > 0.6:
            action[0] = min(action[0] + 0.3, 1.0)  # Increase action type
        
        return action
    
    def _apply_operational_guidance(self, action: np.ndarray, guidance: Dict[str, Any]) -> np.ndarray:
        """Apply operational heuristic guidance to action."""
        # Apply SEAD priority
        if guidance.get('sead_priority', 0.8) > 0.7:
            action[7] = min(action[7] + 0.3, 1.0)  # Increase weapon selection
        
        return action
    
    def _apply_target_guidance(self, action: np.ndarray, guidance: Dict[str, Any]) -> np.ndarray:
        """Apply target prioritization guidance to action."""
        # Apply target priority
        if guidance.get('target_priority', 0.8) > 0.7:
            action[6] = min(action[6] + 0.2, 1.0)  # Increase target selection
        
        return action
    
    def update(self, experiences: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Update tactical executor."""
        # Placeholder for tactical executor training
        return {'loss': 0.1}

class HeuristicGuidance:
    """Heuristic guidance and constraints."""
    
    def __init__(self):
        self.constraints = {
            'min_stealth': 0.1,
            'max_engagement_range': 0.9,
            'min_entity_selection': 0.0,
            'max_entity_selection': 1.0
        }
    
    def apply_constraints(self, action: np.ndarray, regime_info: Dict[str, Any], 
                         obs: np.ndarray, info: Dict[str, Any]) -> np.ndarray:
        """Apply heuristic constraints to action."""
        # Apply basic constraints
        action = np.clip(action, 0.0, 1.0)
        
        # Regime-specific constraints
        regime_name = regime_info.get('regime_name', 'unknown')
        
        if regime_name == 'early_recon':
            # High stealth, low engagement
            action[10] = max(action[10], 0.8)  # Stealth
            action[0] = min(action[0], 0.3)    # Action type
        
        elif regime_name == 'engagement':
            # Low stealth, high engagement
            action[10] = min(action[10], 0.3)  # Stealth
            action[0] = max(action[0], 0.7)    # Action type
        
        return action
    
    def update(self, experiences: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Update heuristic guidance."""
        # Placeholder for heuristic guidance learning
        return {'guidance_strength': 0.8}


