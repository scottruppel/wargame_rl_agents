Heuristic-Primed RL Agent: Implementation Guide
Purpose: This document provides a comprehensive guide for incorporating military doctrine, operational rules, and target prioritization into your RL agent to accelerate learning and improve performance.
Expected Impact: 2-3x faster learning, 15-25% better win rates, more robust tactical decisions.
Implementation Timeline: 8-12 hours for core system, 20+ hours for advanced features.

Table of Contents

Architecture Overview
Layer 1: Military Doctrine
Layer 2: Operational Heuristics
Layer 3: Target Prioritization
Integration Methods
Guided Exploration Training
Implementation Checklist
Expected Results


Architecture Overview
The Three-Layer Knowledge Hierarchy
┌─────────────────────────────────────────────────────────┐
│ LAYER 1: STRATEGIC DOCTRINE                            │
│ "What should we generally do?"                          │
│                                                          │
│ Principles of War:                                      │
│ - Mass: Concentrate forces at decisive point           │
│ - Objective: Focus on primary goal                     │
│ - Offensive: Seize initiative when advantageous        │
│ - Security: Maintain situational awareness             │
│ - Economy of Force: Efficient resource allocation      │
└─────────────────┬───────────────────────────────────────┘
                  │
                  ↓
┌─────────────────────────────────────────────────────────┐
│ LAYER 2: OPERATIONAL HEURISTICS                         │
│ "How should we do it?"                                  │
│                                                          │
│ - AWACS requires fighter escorts in combat              │
│ - SEAD (Suppression) before strike packages            │
│ - CAP positioning between threats and assets            │
│ - Tanker protection during operations                   │
│ - Strike package composition and sequencing             │
└─────────────────┬───────────────────────────────────────┘
                  │
                  ↓
┌─────────────────────────────────────────────────────────┐
│ LAYER 3: TACTICAL TARGET PRIORITIZATION                │
│ "What should we attack first?"                          │
│                                                          │
│ Priority Order:                                         │
│ 1. Critical Enablers (AWACS, Tankers)                  │
│ 2. Air Defense (SAMs, AAA)                             │
│ 3. Command & Control                                    │
│ 4. Strike Assets (Bombers)                             │
│ 5. Fighters                                             │
│ 6. Logistics                                            │
└─────────────────────────────────────────────────────────┘
How Layers Connect
python# Conceptual flow during decision-making:

# 1. Observe state
obs, info = env.step(action)
regime = regime_detector(obs)

# 2. Strategic doctrine informs overall approach
doctrinal_guidance = evaluate_doctrine(obs, regime)
# → "Focus on objective", "Maintain offensive", "Concentrate forces"

# 3. Operational heuristics provide specific rules
operational_rules = evaluate_operations(obs, info, regime)
# → "AWACS needs 2 escorts", "Execute SEAD before strike"

# 4. Tactical prioritization ranks immediate actions
target_priorities = prioritize_targets(obs, info, regime)
# → "Attack AWACS (priority 9.5)", "Then attack Tanker (priority 10.0)"

# 5. Combine all guidance for action selection
action = select_action(
    learned_policy=policy(obs),
    doctrinal_guidance=doctrinal_guidance,
    operational_rules=operational_rules,
    target_priorities=target_priorities,
    guidance_strength=0.3  # 30% heuristic, 70% learned
)

Layer 1: Military Doctrine
Principles of War Implementation
File Structure
src/
├── heuristics/
│   ├── __init__.py
│   ├── doctrine/
│   │   ├── __init__.py
│   │   ├── principles.py          # Doctrinal principles
│   │   ├── doctrine_evaluator.py  # Evaluate doctrine in game state
│   │   └── reward_shaper.py       # Doctrine-based reward shaping
Core Principles Data Structure
python# src/heuristics/doctrine/principles.py
"""
Structured representation of military doctrine principles.
"""

from dataclasses import dataclass
from typing import Callable, List

@dataclass
class MilitaryPrinciple:
    """Single principle of war."""
    name: str
    description: str
    conditions: Callable[[dict], bool]  # When does this apply?
    implications: List[str]  # What actions does this suggest?
    priority_weight: float  # How important? (0-1)

# Example: Principle of Mass
PRINCIPLE_MASS = MilitaryPrinciple(
    name="Mass",
    description="Concentrate combat power at decisive point",
    conditions=lambda state: state['force_ratio'] < 1.5,
    implications=[
        "concentrate_forces",
        "avoid_dispersal", 
        "focus_main_effort"
    ],
    priority_weight=0.9
)

# Example: Principle of Objective
PRINCIPLE_OBJECTIVE = MilitaryPrinciple(
    name="Objective",
    description="Direct operations toward clear, decisive objective",
    conditions=lambda state: True,  # Always applies
    implications=[
        "identify_primary_objective",
        "subordinate_secondary_efforts",
        "maintain_objective_focus"
    ],
    priority_weight=1.0
)

# Example: Principle of Offensive
PRINCIPLE_OFFENSIVE = MilitaryPrinciple(
    name="Offensive",
    description="Seize and maintain initiative",
    conditions=lambda state: state['relative_strength'] > 0.7,
    implications=[
        "maintain_initiative",
        "aggressive_posture",
        "deny_enemy_rest"
    ],
    priority_weight=0.8
)

# Example: Principle of Security
PRINCIPLE_SECURITY = MilitaryPrinciple(
    name="Security",
    description="Never permit enemy to acquire unexpected advantage",
    conditions=lambda state: state['intelligence_quality'] < 0.6,
    implications=[
        "maintain_situational_awareness",
        "prevent_surprise",
        "gather_intelligence"
    ],
    priority_weight=0.85
)

ALL_PRINCIPLES = [
    PRINCIPLE_MASS,
    PRINCIPLE_OBJECTIVE,
    PRINCIPLE_OFFENSIVE,
    PRINCIPLE_SECURITY,
    # Add remaining principles...
]
Doctrine Evaluator
python# src/heuristics/doctrine/doctrine_evaluator.py
"""
Evaluates game state against military doctrine.
"""

import numpy as np
from .principles import ALL_PRINCIPLES

class DoctrineEvaluator:
    """
    Maps game state to doctrinal principles.
    Creates features indicating which principles apply.
    """
    
    def __init__(self):
        self.principles = ALL_PRINCIPLES
    
    def evaluate_state(self, obs, info, regime):
        """
        Evaluate which doctrinal principles apply to current state.
        
        Args:
            obs: Environment observation
            info: Environment info dict
            regime: Current regime from regime detector
            
        Returns:
            dict: {
                'activations': Active principles and strengths,
                'suggestions': Recommended actions,
                'doctrinal_vector': Fixed-size feature vector
            }
        """
        # Convert observation to doctrinal state
        game_state = self._obs_to_game_state(obs, info)
        
        # Evaluate each principle
        principle_activations = {}
        suggested_actions = {}
        
        for principle in self.principles:
            # Check if principle conditions met
            is_active = principle.conditions(game_state)
            
            # Compute activation strength (0-1)
            strength = self._compute_activation_strength(
                principle, game_state
            )
            
            principle_activations[principle.name] = {
                'active': is_active,
                'strength': strength,
                'weight': principle.priority_weight
            }
            
            # Collect action implications
            if is_active:
                suggested_actions[principle.name] = principle.implications
        
        # Create fixed-size feature vector for neural network
        doctrinal_vector = self._create_doctrinal_vector(
            principle_activations
        )
        
        return {
            'activations': principle_activations,
            'suggestions': suggested_actions,
            'doctrinal_vector': doctrinal_vector
        }
    
    def _obs_to_game_state(self, obs, info):
        """
        Extract doctrinal-relevant features from observation.
        
        Returns dict with metrics like:
        - force_ratio: friendly/enemy unit count
        - relative_strength: overall power balance
        - intelligence_quality: sensing tier average
        - etc.
        """
        # Parse observation components
        global_feats = obs['strategic'][:7]
        
        friendly_count = info.get('controllable_entities_count', 1)
        enemy_count = info.get('detected_targets_count', 1)
        
        # Calculate doctrinal metrics
        force_ratio = friendly_count / max(1, enemy_count)
        
        relative_strength = (
            (friendly_count - enemy_count) / 
            max(1, friendly_count + enemy_count)
        )
        
        # Intelligence quality from sensing tiers
        intelligence_quality = self._estimate_intel_quality(obs)
        
        # Additional metrics
        capture_progress = global_feats[4]
        time_remaining = global_feats[0]
        
        return {
            'force_ratio': force_ratio,
            'relative_strength': relative_strength,
            'intelligence_quality': intelligence_quality,
            'capture_progress': capture_progress,
            'time_remaining': time_remaining,
            'friendly_count': friendly_count,
            'enemy_count': enemy_count
        }
    
    def _estimate_intel_quality(self, obs):
        """
        Estimate intelligence quality from sensing tiers.
        Returns 0-1, where 1 = perfect intel.
        """
        # Extract enemy sensing tiers from observation
        # This depends on your observation structure
        # Placeholder implementation:
        return 0.5  # TODO: Implement based on actual observation format
    
    def _compute_activation_strength(self, principle, game_state):
        """
        Compute how strongly a principle applies (0-1).
        """
        if principle.name == "Mass":
            # Stronger when force ratio near parity
            return 1.0 - min(1.0, game_state['force_ratio'] / 2.0)
        
        elif principle.name == "Offensive":
            # Stronger with strength advantage
            return max(0.0, game_state['relative_strength'])
        
        elif principle.name == "Security":
            # Stronger with poor intel
            return 1.0 - game_state['intelligence_quality']
        
        else:
            # Default: binary activation
            return 1.0 if principle.conditions(game_state) else 0.0
    
    def _create_doctrinal_vector(self, activations):
        """
        Create fixed-size vector encoding doctrinal state.
        
        For 8 principles × 2 features = 16 dimensions
        """
        vector = np.zeros(16, dtype=np.float32)
        
        for i, principle in enumerate(self.principles):
            activation = activations[principle.name]
            
            # Feature 1: Weighted activation
            vector[i*2] = activation['active'] * activation['weight']
            
            # Feature 2: Activation strength
            vector[i*2 + 1] = activation['strength']
        
        return vector
Doctrine-Based Reward Shaping
python# src/heuristics/doctrine/reward_shaper.py
"""
Shape rewards based on doctrinal compliance.
"""

class DoctrinalRewardShaper:
    """
    Add reward bonuses/penalties for following/violating doctrine.
    """
    
    def __init__(self, doctrine_evaluator):
        self.doctrine_eval = doctrine_evaluator
        self.action_mapper = self._build_action_mapper()
    
    def shape_reward(self, obs, action, base_reward, next_obs, info, regime):
        """
        Augment environment reward with doctrinal shaping.
        
        Args:
            obs: Current observation
            action: Action taken
            base_reward: Environment reward
            next_obs: Next observation
            info: Environment info
            regime: Current regime
            
        Returns:
            float: Shaped reward (base + doctrinal bonus)
        """
        bonus = 0.0
        
        # 1. OBJECTIVE: Reward actions toward primary goal
        bonus += self._reward_objective_focus(obs, action, next_obs)
        
        # 2. MASS: Reward concentration, penalize dispersal
        bonus += self._reward_concentration(obs, next_obs)
        
        # 3. SECURITY: Reward intelligence gathering
        bonus += self._reward_security(obs, action, info, regime)
        
        # 4. OFFENSIVE: Reward initiative when advantageous
        bonus += self._reward_offensive_action(obs, action, info, regime)
        
        # Scale bonus (keep small relative to terminal reward)
        return base_reward + (bonus * 0.01)
    
    def _reward_objective_focus(self, obs, action, next_obs):
        """Reward actions that advance primary objective."""
        bonus = 0.0
        
        # Capture actions strongly rewarded
        if action['action_type'] == 5:  # CAPTURE
            bonus += 2.0
        
        # Progress toward capture
        capture_before = obs['strategic'][4]
        capture_after = next_obs['strategic'][4]
        if capture_after > capture_before:
            bonus += 1.0
        
        return bonus
    
    def _reward_concentration(self, obs, next_obs):
        """Reward force concentration, penalize dispersal."""
        # Calculate force dispersion before/after
        dispersion_before = self._calculate_dispersion(obs)
        dispersion_after = self._calculate_dispersion(next_obs)
        
        if dispersion_after < dispersion_before:
            return 0.5  # Became more concentrated
        elif dispersion_after > dispersion_before * 1.5:
            return -0.5  # Became too dispersed
        
        return 0.0
    
    def _reward_security(self, obs, action, info, regime):
        """Reward maintaining situational awareness."""
        bonus = 0.0
        
        # Poor intelligence? Reward sensing
        intel_quality = self.doctrine_eval._estimate_intel_quality(obs)
        
        if intel_quality < 0.4:
            if action['action_type'] == 4:  # SENSE_DIRECTION
                bonus += 1.0  # Good, gathering intel
            elif action['action_type'] == 2:  # ENGAGE
                bonus -= 1.0  # Bad, engaging with poor intel
        
        return bonus
    
    def _reward_offensive_action(self, obs, action, info, regime):
        """Reward offensive action when advantageous."""
        bonus = 0.0
        
        # Calculate force ratio
        friendly = info.get('controllable_entities_count', 1)
        enemy = info.get('detected_targets_count', 1)
        force_ratio = friendly / max(1, enemy)
        
        # We have advantage?
        if force_ratio > 1.2:
            if action['action_type'] == 2:  # ENGAGE
                bonus += 0.5  # Good, pressing advantage
            elif action['action_type'] == 6:  # RTB
                bonus -= 0.5  # Bad, retreating when strong
        
        return bonus
    
    def _calculate_dispersion(self, obs):
        """
        Calculate force dispersion (std dev of positions).
        """
        # Extract friendly unit positions from tactical observation
        tactical = obs['tactical']  # Shape: (50, 64)
        
        positions = []
        for i in range(50):
            if tactical[i, 8] > 0:  # health_ok flag
                x = tactical[i, 3]  # grid_x_norm
                y = tactical[i, 4]  # grid_y_norm
                positions.append([x, y])
        
        if len(positions) < 2:
            return 0.0
        
        positions = np.array(positions)
        centroid = positions.mean(axis=0)
        distances = np.linalg.norm(positions - centroid, axis=1)
        
        return distances.std()
    
    def _build_action_mapper(self):
        """Map doctrinal implications to action preferences."""
        return {
            'concentrate_forces': {'move': 1.5},
            'avoid_dispersal': {'move': 0.5},
            'identify_primary_objective': {'capture': 2.0},
            'maintain_initiative': {'engage': 1.5, 'rtb': 0.5},
            'gather_intelligence': {'sense_direction': 1.5},
            # ... add more mappings
        }

Layer 2: Operational Heuristics
Asset Protection Rules
File Structure
src/
├── heuristics/
│   ├── operations/
│   │   ├── __init__.py
│   │   ├── asset_protection.py
│   │   ├── strike_packages.py
│   │   └── cap_positioning.py
Asset Protection Implementation
python# src/heuristics/operations/asset_protection.py
"""
High-value asset protection heuristics.
"""

from dataclasses import dataclass
from typing import List

@dataclass
class ProtectionRule:
    """Rule for protecting high-value assets."""
    asset_type: str
    threat_regimes: List[str]
    required_escort_ratio: float  # Escorts per asset
    escort_types: List[str]
    escort_positioning: str
    priority: float

# Define protection rules
AWACS_PROTECTION = ProtectionRule(
    asset_type="AWACS",
    threat_regimes=["early_conflict", "intense_combat", "capture_contest"],
    required_escort_ratio=2.0,  # 2 fighters per AWACS
    escort_types=["FIGHTER", "INTERCEPTOR"],
    escort_positioning="cap_screen",
    priority=0.95
)

TANKER_PROTECTION = ProtectionRule(
    asset_type="TANKER",
    threat_regimes=["early_conflict", "intense_combat"],
    required_escort_ratio=1.0,
    escort_types=["FIGHTER"],
    escort_positioning="close_escort",
    priority=0.85
)

PROTECTION_RULES = [AWACS_PROTECTION, TANKER_PROTECTION]

class AssetProtectionHeuristic:
    """
    Enforce asset protection rules.
    """
    
    def __init__(self):
        self.rules = PROTECTION_RULES
    
    def evaluate_protection_status(self, obs, info, regime):
        """
        Check if high-value assets are properly protected.
        
        Returns:
            violations: List of protection rule violations
            recommendations: Suggested actions to fix violations
        """
        violations = []
        recommendations = []
        
        # Parse friendly entities from observation
        friendly_entities = self._parse_friendly_entities(obs)
        
        # Group by type (AWACS, TANKER, FIGHTER, etc.)
        assets_by_type = self._group_by_type(friendly_entities)
        
        # Check each protection rule
        for rule in self.rules:
            # Does rule apply in this regime?
            if regime not in rule.threat_regimes and "all" not in rule.threat_regimes:
                continue
            
            # Get assets of this type
            assets = assets_by_type.get(rule.asset_type, [])
            
            for asset in assets:
                # Count escorts near this asset
                escorts = self._count_escorts_near(
                    asset,
                    friendly_entities,
                    rule.escort_types,
                    max_distance=5.0  # Grid units
                )
                
                required = rule.required_escort_ratio
                
                if escorts < required:
                    # Violation detected
                    violations.append({
                        'rule': rule.asset_type,
                        'asset_id': asset['entity_id'],
                        'escorts_actual': escorts,
                        'escorts_required': required,
                        'priority': rule.priority
                    })
                    
                    # Generate recommendation
                    recommendations.append({
                        'action_type': 'assign_escort',
                        'asset_id': asset['entity_id'],
                        'escorts_needed': int(required - escorts),
                        'positioning': rule.escort_positioning,
                        'priority': rule.priority,
                        'rationale': f"Protect {rule.asset_type} from threats"
                    })
        
        return violations, recommendations
    
    def reward_bonus(self, violations_before, violations_after):
        """
        Reward for reducing protection violations.
        """
        if len(violations_after) < len(violations_before):
            # Improved protection
            return 2.0 * (len(violations_before) - len(violations_after))
        elif len(violations_after) > len(violations_before):
            # Worsened protection
            return -1.0 * (len(violations_after) - len(violations_before))
        return 0.0
    
    def _parse_friendly_entities(self, obs):
        """Extract friendly entity information from observation."""
        # This depends on your observation structure
        # Placeholder:
        entities = []
        tactical = obs['tactical']  # Shape: (50, 64)
        
        for i in range(50):
            if tactical[i, 8] > 0:  # alive
                entities.append({
                    'entity_id': i,
                    'type': self._infer_type(tactical[i]),
                    'position': [tactical[i, 3], tactical[i, 4]],
                    'health': tactical[i, 8]
                })
        
        return entities
    
    def _group_by_type(self, entities):
        """Group entities by type."""
        grouped = {}
        for entity in entities:
            entity_type = entity['type']
            if entity_type not in grouped:
                grouped[entity_type] = []
            grouped[entity_type].append(entity)
        return grouped
    
    def _count_escorts_near(self, asset, entities, escort_types, max_distance):
        """Count escorts within range of asset."""
        count = 0
        asset_pos = np.array(asset['position'])
        
        for entity in entities:
            if entity['type'] in escort_types:
                entity_pos = np.array(entity['position'])
                distance = np.linalg.norm(asset_pos - entity_pos)
                
                if distance <= max_distance:
                    count += 1
        
        return count
    
    def _infer_type(self, entity_features):
        """Infer entity type from features."""
        # This is game-specific
        # Placeholder:
        has_air_weapons = entity_features[14]
        has_surface_weapons = entity_features[15]
        
        if has_air_weapons and has_surface_weapons:
            return "FIGHTER"
        elif has_air_weapons:
            return "INTERCEPTOR"
        elif has_surface_weapons:
            return "STRIKER"
        else:
            return "SUPPORT"  # AWACS, TANKER, etc.
Strike Package Sequencing
python# src/heuristics/operations/strike_packages.py
"""
Strike package composition and sequencing heuristics.
"""

@dataclass
class StrikePackageRule:
    """Rule for composing strike packages."""
    mission_type: str
    required_capabilities: List[str]
    sequence: List[str]  # Order of actions
    min_package_size: int
    escort_ratio: float

# SEAD (Suppression) must precede strike
SEAD_FIRST = StrikePackageRule(
    mission_type="STRIKE_DEFENDED_TARGET",
    required_capabilities=["SEAD", "STRIKE"],
    sequence=["SEAD", "WAIT", "STRIKE"],
    min_package_size=2,
    escort_ratio=0.5
)

STRIKE_RULES = [SEAD_FIRST]

class StrikePackageHeuristic:
    """
    Enforce proper strike package composition and sequencing.
    """
    
    def __init__(self):
        self.rules = STRIKE_RULES
        self.active_packages = {}  # Track ongoing strikes
    
    def check_strike_readiness(self, target_id, obs, info):
        """
        Check if target can be struck or if SEAD needed first.
        
        Returns:
            ready: bool, can strike now
            reason: str, explanation
            suggested_action: dict or None
        """
        # Check if target is defended
        target_has_sams = self._check_target_air_defense(target_id, obs)
        
        if not target_has_sams:
            # No air defense, can strike directly
            return True, "Target undefended", None
        
        # Check if SEAD recently performed
        sead_recent = self._check_recent_sead(target_id, history_window=10)
        
        if sead_recent:
            # SEAD complete, can strike
            return True, "SEAD completed", None
        else:
            # Need SEAD first
            return False, "SEAD required", {
                'action_type': 'engage_sead',
                'target_id': target_id,
                'priority': 0.9,
                'rationale': "Suppress air defenses before strike"
            }
    
    def reward_bonus_for_sequencing(self, obs, action, info):
        """
        Reward proper strike sequencing.
        """
        bonus = 0.0
        
        if action['action_type'] == 2:  # ENGAGE
            target_id = action.get('target_group_id')
            
            # Is target defended?
            has_sams = self._check_target_air_defense(target_id, obs)
            
            if has_sams:
                sead_recent = self._check_recent_sead(target_id)
                
                if sead_recent:
                    bonus += 5.0  # Excellent! Proper sequencing
                else:
                    bonus -= 3.0  # Bad! Attacking defended target without SEAD
        
        return bonus
    
    def _check_target_air_defense(self, target_id, obs):
        """Check if target has air defense coverage."""
        # Parse target info from observation
        # Placeholder:
        return False  # TODO: Implement
    
    def _check_recent_sead(self, target_id, history_window=10):
        """Check if SEAD performed recently near target."""
        # Check action history
        # Placeholder:
        return False  # TODO: Implement

Layer 3: Target Prioritization
Target Priority Framework
python# src/heuristics/targeting/prioritization.py
"""
Target prioritization based on military targeting doctrine.
"""

from enum import Enum
from dataclasses import dataclass
from typing import Dict, Callable

class TargetCategory(Enum):
    """Target categories in priority order."""
    CRITICAL_ENABLER = 1   # AWACS, Tankers
    AIR_DEFENSE = 2         # SAMs
    COMMAND_CONTROL = 3     # C2 nodes
    STRIKE_ASSETS = 4       # Bombers
    FIGHTERS = 5            # CAP
    LOGISTICS = 6           # Supply
    OPPORTUNITY = 7         # Whatever available

@dataclass
class TargetPriorityRule:
    """Rule for prioritizing target category."""
    category: TargetCategory
    target_types: List[str]
    priority_weight: float
    regime_modifiers: Dict[str, float]
    conditions: Callable[[dict], bool]
    rationale: str

# Define priority rules
PRIORITY_TANKERS = TargetPriorityRule(
    category=TargetCategory.CRITICAL_ENABLER,
    target_types=["TANKER", "REFUELING"],
    priority_weight=10.0,
    regime_modifiers={
        'early_conflict': 1.5,
        'kill_ratio_recovery': 1.3,
    },
    conditions=lambda state: state['enemy_tankers_alive'] > 0,
    rationale="Deny enemy endurance, force early withdrawal"
)

PRIORITY_AWACS = TargetPriorityRule(
    category=TargetCategory.CRITICAL_ENABLER,
    target_types=["AWACS", "AEW", "RADAR"],
    priority_weight=9.5,
    regime_modifiers={
        'early_conflict': 2.0,
        'intense_combat': 1.5,
    },
    conditions=lambda state: state['enemy_awacs_alive'] > 0,
    rationale="Blind enemy, degrade situational awareness"
)

PRIORITY_SAMS = TargetPriorityRule(
    category=TargetCategory.AIR_DEFENSE,
    target_types=["SAM", "AAA", "AIR_DEFENSE"],
    priority_weight=8.0,
    regime_modifiers={
        'capture_approach': 2.0,
        'intense_combat': 1.5,
    },
    conditions=lambda state: state['planning_strike'] or state['near_objective'],
    rationale="Enable freedom of maneuver"
)

PRIORITY_FIGHTERS = TargetPriorityRule(
    category=TargetCategory.FIGHTERS,
    target_types=["FIGHTER", "INTERCEPTOR"],
    priority_weight=5.0,
    regime_modifiers={
        'intense_combat': 1.2,
        'kill_ratio_recovery': 1.4,
    },
    conditions=lambda state: True,
    rationale="Attrit enemy combat power"
)

ALL_PRIORITY_RULES = [
    PRIORITY_TANKERS,
    PRIORITY_AWACS,
    PRIORITY_SAMS,
    PRIORITY_FIGHTERS,
    # Add more...
]

class TargetPrioritizer:
    """
    Prioritize targets based on doctrine and situation.
    """
    
    def __init__(self):
        self.rules = ALL_PRIORITY_RULES
    
    def prioritize_targets(self, available_targets, obs, info, regime):
        """
        Rank available targets by priority.
        
        Args:
            available_targets: List of detectable enemy targets
            obs: Current observation
            info: Environment info
            regime: Current regime
            
        Returns:
            List of dicts: [{
                'target': target info,
                'score': priority score,
                'rationale': explanation
            }], sorted by score (highest first)
        """
        game_state = self._assess_game_state(obs, info, regime)
        
        target_scores = []
        
        for target in available_targets:
            score = self._calculate_target_score(
                target, game_state, regime
            )
            
            target_scores.append({
                'target': target,
                'score': score,
                'rationale': self._explain_score(target, score, regime)
            })
        
        # Sort descending by score
        target_scores.sort(key=lambda x: x['score'], reverse=True)
        
        return target_scores
    
    def _calculate_target_score(RetrySContinuepython    def _calculate_target_score(self, target, game_state, regime):
        """
        Calculate priority score for a target.
        """
        base_score = 0.0
        
        # Match target to priority rules
        target_type = target.get('type', 'UNKNOWN')
        
        for rule in self.rules:
            if target_type in rule.target_types:
                # Check if rule conditions met
                if not rule.conditions(game_state):
                    continue
                
                # Base priority
                score = rule.priority_weight
                
                # Regime modifier
                regime_mod = rule.regime_modifiers.get(regime, 1.0)
                score *= regime_mod
                
                # Geometric factors (range, exposure)
                score *= self._calculate_geometric_score(target, game_state)
                
                # Threat assessment (actively engaging us?)
                score *= self._calculate_threat_multiplier(target, game_state)
                
                # Use highest applicable rule
                base_score = max(base_score, score)
        
        return base_score
    
    def _calculate_geometric_score(self, target, game_state):
        """
        Adjust score based on range, exposure, isolation.
        """
        multiplier = 1.0
        
        # Closer targets slightly preferred (lower risk)
        target_range = target.get('range', 50.0)
        if target_range < 20:
            multiplier *= 1.2
        elif target_range > 50:
            multiplier *= 0.8
        
        # Isolated targets preferred (easier kill)
        if target.get('isolated', False):
            multiplier *= 1.3
        
        # Exposed targets preferred
        if target.get('exposed', False):
            multiplier *= 1.2
        
        return multiplier
    
    def _calculate_threat_multiplier(self, target, game_state):
        """
        Adjust score based on immediate threat level.
        """
        multiplier = 1.0
        
        # Target actively engaging us? HIGH priority
        if target.get('engaging_friendly', False):
            multiplier *= 2.0
        
        # Target has weapons?
        if not target.get('has_weapons', True):
            multiplier *= 0.3  # Low priority if unarmed
        
        # Target damaged?
        if target.get('damaged', False):
            multiplier *= 0.7  # Lower priority, finish later
        
        return multiplier
    
    def _assess_game_state(self, obs, info, regime):
        """
        Extract game state for priority calculations.
        """
        return {
            'enemy_tankers_alive': self._count_enemy_type(obs, 'TANKER'),
            'enemy_awacs_alive': self._count_enemy_type(obs, 'AWACS'),
            'planning_strike': regime in ['capture_approach', 'intense_combat'],
            'near_objective': obs['strategic'][4] > 0.3,
            'time_available': obs['strategic'][0],
        }
    
    def _explain_score(self, target, score, regime):
        """
        Generate human-readable explanation of priority.
        """
        target_type = target.get('type')
        
        for rule in self.rules:
            if target_type in rule.target_types:
                regime_mod = rule.regime_modifiers.get(regime, 1.0)
                return (f"{rule.rationale} "
                        f"(Base: {rule.priority_weight:.1f}, "
                        f"Regime×{regime_mod:.1f}, "
                        f"Final: {score:.2f})")
        
        return f"Target of opportunity (Score: {score:.2f})"
    
    def reward_bonus_for_prioritization(self, target_attacked, all_targets, 
                                       obs, info, regime):
        """
        Reward agent for attacking high-priority targets.
        """
        # Get priority ranking
        prioritized = self.prioritize_targets(all_targets, obs, info, regime)
        
        # Find rank of attacked target
        for i, ranked_target in enumerate(prioritized):
            if ranked_target['target']['id'] == target_attacked['id']:
                rank = i + 1
                total = len(prioritized)
                
                # Reward based on rank
                if rank == 1:
                    return 5.0  # Best possible target
                elif rank <= 3:
                    return 3.0  # Top 3
                elif rank <= total // 2:
                    return 1.0  # Top half
                else:
                    return -1.0  # Bottom half (poor choice)
        
        return 0.0
    
    def _count_enemy_type(self, obs, entity_type):
        """Count enemy entities of specific type."""
        # Parse from observation
        # Placeholder:
        return 0  # TODO: Implement based on observation structure

Integration Methods
Method 1: Reward Shaping (Simplest, Recommended First)
Effort: 4-6 hours
Benefit: 70% of total value
Use when: Starting integration, want quick wins
python# src/training/tactical_trainer.py
"""
Training with heuristic reward shaping.
"""

from heuristics.doctrine.reward_shaper import DoctrinalRewardShaper
from heuristics.operations.asset_protection import AssetProtectionHeuristic
from heuristics.targeting.prioritization import TargetPrioritizer

class TacticalTrainerWithHeuristics:
    """
    Tactical executor training enhanced with heuristic guidance.
    """
    
    def __init__(self, config):
        # Standard components
        self.env = ProxyWargameEnv(config)
        self.regime_detector = RegimeDetector(config)
        self.tactical_executor = TacticalExecutor(config)
        
        # Heuristic components
        self.doctrine_shaper = DoctrinalRewardShaper()
        self.asset_protection = AssetProtectionHeuristic()
        self.target_prioritizer = TargetPrioritizer()
    
    def train_episode(self):
        """
        Single training episode with heuristic reward shaping.
        """
        obs, info = self.env.reset()
        done = False
        episode_reward = 0
        trajectories = []
        
        while not done:
            # Detect regime
            regime = self.regime_detector(obs)
            
            # Get action from policy
            action = self.tactical_executor.get_action(obs, regime)
            
            # Step environment
            next_obs, env_reward, terminated, truncated, info = self.env.step(action)
            done = terminated or truncated
            
            # === HEURISTIC REWARD SHAPING ===
            
            # 1. Doctrinal compliance bonus
            doctrine_bonus = self.doctrine_shaper.shape_reward(
                obs, action, env_reward, next_obs, info, regime
            )
            
            # 2. Asset protection bonus
            violations_before, _ = self.asset_protection.evaluate_protection_status(
                obs, info, regime
            )
            violations_after, _ = self.asset_protection.evaluate_protection_status(
                next_obs, info, regime
            )
            protection_bonus = self.asset_protection.reward_bonus(
                violations_before, violations_after
            )
            
            # 3. Target prioritization bonus
            priority_bonus = 0.0
            if action['action_type'] == 2:  # ENGAGE
                target_attacked = self._get_target_from_action(action, obs)
                all_targets = self._get_available_targets(info)
                priority_bonus = self.target_prioritizer.reward_bonus_for_prioritization(
                    target_attacked, all_targets, obs, info, regime
                )
            
            # Combine all bonuses (scale appropriately)
            total_bonus = (doctrine_bonus + protection_bonus + priority_bonus) * 0.01
            shaped_reward = env_reward + total_bonus
            
            # === END HEURISTIC SHAPING ===
            
            # Store transition with shaped reward
            trajectories.append({
                'obs': obs,
                'action': action,
                'reward': shaped_reward,  # Use shaped reward!
                'next_obs': next_obs,
                'done': done
            })
            
            episode_reward += shaped_reward
            obs = next_obs
        
        # Update policy with shaped rewards
        self.tactical_executor.update(trajectories)
        
        return episode_reward
Method 2: Observation Augmentation (Better)
Effort: 6-8 hours
Benefit: Additional 15% value
Use when: Core heuristics working, want network to learn patterns
python# src/heuristics/feature_augmentation.py
"""
Augment observations with heuristic-derived features.
"""

class HeuristicFeatureExtractor:
    """
    Extract heuristic features to add to observations.
    """
    
    def __init__(self):
        self.doctrine_eval = DoctrineEvaluator()
        self.asset_protection = AssetProtectionHeuristic()
        self.target_prioritizer = TargetPrioritizer()
    
    def extract_features(self, obs, info, regime):
        """
        Extract heuristic features for neural network.
        
        Returns:
            np.array: Feature vector to concatenate to observation
        """
        features = np.zeros(32, dtype=np.float32)
        
        # Features 0-15: Doctrinal features
        doctrine_state = self.doctrine_eval.evaluate_state(obs, info, regime)
        features[0:16] = doctrine_state['doctrinal_vector']
        
        # Features 16-19: Asset protection status
        violations, _ = self.asset_protection.evaluate_protection_status(
            obs, info, regime
        )
        features[16] = len(violations) / 10.0  # Normalized count
        features[17] = max([v['priority'] for v in violations], default=0.0)
        features[18] = 1.0 if any(v['rule'] == 'AWACS' for v in violations) else 0.0
        features[19] = 1.0 if any(v['rule'] == 'TANKER' for v in violations) else 0.0
        
        # Features 20-31: Target priority landscape
        available_targets = self._get_available_targets(info)
        if available_targets:
            prioritized = self.target_prioritizer.prioritize_targets(
                available_targets, obs, info, regime
            )
            
            # Top target score
            features[20] = prioritized[0]['score'] / 20.0 if prioritized else 0.0
            
            # Count by category
            category_counts = self._count_by_category(prioritized)
            features[21] = category_counts.get('CRITICAL_ENABLER', 0) / 5.0
            features[22] = category_counts.get('AIR_DEFENSE', 0) / 10.0
            features[23] = category_counts.get('FIGHTERS', 0) / 20.0
            
            # Best target characteristics
            if prioritized:
                best = prioritized[0]['target']
                features[24] = best.get('range', 0.0) / 100.0  # Normalized range
                features[25] = 1.0 if best.get('isolated', False) else 0.0
                features[26] = 1.0 if best.get('engaging_friendly', False) else 0.0
        
        return features
    
    def _get_available_targets(self, info):
        """Extract available targets from info."""
        # Parse from environment info
        visible_targets = info['valid_masks'].get('visible_targets', set())
        
        targets = []
        for target_id in visible_targets:
            # Get target info (game-specific)
            targets.append({
                'id': target_id,
                'type': 'UNKNOWN',  # TODO: Infer from observation
                'range': 50.0,
                # ... other attributes
            })
        
        return targets
    
    def _count_by_category(self, prioritized_targets):
        """Count targets by category."""
        counts = {}
        for item in prioritized_targets:
            # Find category from rules
            target_type = item['target'].get('type')
            for rule in ALL_PRIORITY_RULES:
                if target_type in rule.target_types:
                    category = rule.category.name
                    counts[category] = counts.get(category, 0) + 1
                    break
        return counts

# Integration with observation adapter:
class ObservationAdapterWithHeuristics(ObservationAdapter):
    """
    Observation adapter that includes heuristic features.
    """
    
    def __init__(self, config):
        super().__init__(config)
        self.heuristic_extractor = HeuristicFeatureExtractor()
    
    def adapt(self, real_obs, info, regime):
        """
        Adapt observation and add heuristic features.
        """
        # Base adaptation
        adapted_obs = super().adapt(real_obs, info)
        
        # Extract heuristic features
        heuristic_features = self.heuristic_extractor.extract_features(
            adapted_obs, info, regime
        )
        
        # Augment strategic observation
        # Original: 256 dims + 16 uncertainty + 32 heuristic = 304 dims
        adapted_obs['strategic'] = np.concatenate([
            adapted_obs['strategic'],
            heuristic_features
        ])
        
        return adapted_obs

# Network automatically learns to use heuristic features!

Guided Exploration Training
Architecture for Guided Exploration
Effort: 8-10 hours
Benefit: 20% additional value, best sample efficiency
Use when: Core system working, want fastest learning
python# src/agents/guided_policy.py
"""
Policy with heuristic-guided exploration.
"""

import torch
import torch.nn as nn

class HeuristicGuidedPolicy(nn.Module):
    """
    Policy that blends learned actions with heuristic suggestions.
    
    Key idea: During training, bias action selection toward heuristic
    recommendations. Gradually reduce bias as agent learns.
    """
    
    def __init__(self, base_policy, heuristics, guidance_strength=0.5):
        super().__init__()
        self.base_policy = base_policy
        self.heuristics = heuristics
        self.guidance_strength = guidance_strength  # 0-1
    
    def forward(self, obs, info, regime, training=True):
        """
        Forward pass with optional heuristic guidance.
        
        Args:
            obs: Observation dict
            info: Environment info dict
            regime: Current regime
            training: If True, apply guidance. If False, use pure learned policy.
            
        Returns:
            action_logits: Logits for action selection
        """
        # Get learned policy logits
        learned_logits = self.base_policy(obs)
        
        if not training or self.guidance_strength <= 0.0:
            # Pure learned policy (evaluation mode or no guidance)
            return learned_logits
        
        # Get heuristic suggestions
        suggestions = self.heuristics.get_action_suggestions(obs, info, regime)
        
        # Convert suggestions to logit biases
        heuristic_biases = self._suggestions_to_biases(suggestions, learned_logits)
        
        # Blend learned and heuristic
        guided_logits = learned_logits + (self.guidance_strength * heuristic_biases)
        
        return guided_logits
    
    def _suggestions_to_biases(self, suggestions, logits):
        """
        Convert heuristic suggestions to logit biases.
        """
        biases = torch.zeros_like(logits)
        
        # Process top 5 suggestions
        for suggestion in suggestions[:5]:
            action_type = suggestion['action_type']
            priority = suggestion['priority']
            
            # Add bias proportional to priority
            # Higher priority = stronger bias toward this action
            biases[..., action_type] += priority * 5.0
        
        return biases
    
    def anneal_guidance(self, training_progress):
        """
        Reduce guidance as training progresses.
        
        Args:
            training_progress: Float 0-1, where 1 = training complete
        """
        # Start high (70%), end low (10%)
        # Linear annealing
        self.guidance_strength = 0.7 - (training_progress * 0.6)
        
        # Clamp to valid range
        self.guidance_strength = max(0.1, min(0.7, self.guidance_strength))

# Heuristics action suggestion system:
class IntegratedHeuristicSystem:
    """
    Complete heuristic system providing action suggestions.
    """
    
    def __init__(self):
        self.doctrine_eval = DoctrineEvaluator()
        self.asset_protection = AssetProtectionHeuristic()
        self.strike_packages = StrikePackageHeuristic()
        self.target_prioritizer = TargetPrioritizer()
    
    def get_action_suggestions(self, obs, info, regime):
        """
        Get prioritized action suggestions based on all heuristics.
        
        Returns:
            List[dict]: Suggested actions sorted by priority
        """
        suggestions = []
        
        # 1. Asset protection recommendations
        violations, protection_recs = self.asset_protection.evaluate_protection_status(
            obs, info, regime
        )
        
        for rec in protection_recs:
            suggestions.append({
                'action_type': 1,  # MOVE (escort movement)
                'priority': rec['priority'],
                'rationale': rec['rationale']
            })
        
        # 2. Strike package sequencing
        # Check if any strikes need SEAD first
        available_targets = self._get_available_targets(info)
        for target in available_targets:
            ready, reason, sead_action = self.strike_packages.check_strike_readiness(
                target['id'], obs, info
            )
            
            if not ready and sead_action:
                suggestions.append(sead_action)
        
        # 3. Target prioritization
        if available_targets:
            prioritized = self.target_prioritizer.prioritize_targets(
                available_targets, obs, info, regime
            )
            
            # Add top 3 targets as engagement suggestions
            for target_info in prioritized[:3]:
                suggestions.append({
                    'action_type': 2,  # ENGAGE
                    'target_id': target_info['target']['id'],
                    'priority': target_info['score'] / 20.0,
                    'rationale': target_info['rationale']
                })
        
        # 4. Doctrinal suggestions
        doctrine_state = self.doctrine_eval.evaluate_state(obs, info, regime)
        
        # If Security principle active, suggest sensing
        if 'maintain_situational_awareness' in doctrine_state['suggestions'].get('Security', []):
            suggestions.append({
                'action_type': 4,  # SENSE_DIRECTION
                'priority': 0.7,
                'rationale': "Security: Maintain situational awareness"
            })
        
        # If Objective principle active, suggest capture
        if 'identify_primary_objective' in doctrine_state['suggestions'].get('Objective', []):
            suggestions.append({
                'action_type': 5,  # CAPTURE
                'priority': 0.9,
                'rationale': "Objective: Focus on primary goal"
            })
        
        # Sort by priority (highest first)
        suggestions.sort(key=lambda x: x['priority'], reverse=True)
        
        return suggestions
    
    def _get_available_targets(self, info):
        """Extract available targets from environment info."""
        # Implementation depends on environment
        return []  # Placeholder
Training Loop with Guided Exploration
python# src/training/guided_training.py
"""
Training with heuristic-guided exploration.
"""

class GuidedTrainer:
    """
    Trainer using heuristic-guided policy.
    """
    
    def __init__(self, config):
        # Environment and detectors
        self.env = ProxyWargameEnv(config)
        self.regime_detector = RegimeDetector(config)
        
        # Heuristics
        self.heuristics = IntegratedHeuristicSystem()
        
        # Base policy
        base_policy = TacticalExecutor(config)
        
        # Wrapped with guidance
        self.policy = HeuristicGuidedPolicy(
            base_policy=base_policy,
            heuristics=self.heuristics,
            guidance_strength=0.7  # Start with 70% heuristic guidance
        )
        
        # Optimizer
        self.optimizer = torch.optim.Adam(
            self.policy.parameters(),
            lr=3e-4
        )
        
        self.total_episodes = config.total_episodes
    
    def train(self):
        """
        Main training loop with guided exploration.
        """
        for episode in range(self.total_episodes):
            # Anneal guidance strength
            training_progress = episode / self.total_episodes
            self.policy.anneal_guidance(training_progress)
            
            # Train episode
            episode_reward = self.train_episode(episode)
            
            # Logging
            if episode % 100 == 0:
                print(f"Episode {episode}/{self.total_episodes}")
                print(f"  Reward: {episode_reward:.2f}")
                print(f"  Guidance: {self.policy.guidance_strength:.2f}")
    
    def train_episode(self, episode_num):
        """
        Single episode with guided exploration.
        """
        obs, info = self.env.reset()
        done = False
        episode_reward = 0
        trajectories = []
        
        while not done:
            # Detect regime
            regime = self.regime_detector(obs)
            
            # Get action with guidance (during training)
            with torch.no_grad():
                obs_tensor = self._obs_to_tensor(obs)
                action_logits = self.policy(
                    obs_tensor,
                    info,
                    regime,
                    training=True  # Enable guidance
                )
                
                # Sample action
                action_dist = torch.distributions.Categorical(logits=action_logits)
                action_type = action_dist.sample().item()
            
            # Build full action
            action = self._build_full_action(action_type, obs, info)
            
            # Step environment
            next_obs, env_reward, terminated, truncated, info = self.env.step(action)
            done = terminated or truncated
            
            # Optional: Add reward shaping on top of guidance
            shaped_reward = self.heuristics.shape_reward(
                obs, action, env_reward, next_obs, info, regime
            )
            
            # Store transition
            trajectories.append({
                'obs': obs,
                'action': action_type,
                'reward': shaped_reward,
                'next_obs': next_obs,
                'done': done,
                'action_logits': action_logits
            })
            
            episode_reward += shaped_reward
            obs = next_obs
        
        # Update policy (PPO/A2C/etc.)
        self._update_policy(trajectories)
        
        return episode_reward
    
    def _update_policy(self, trajectories):
        """
        Update policy using collected trajectories.
        Standard PPO/A2C update.
        """
        # Convert to tensors
        # Compute advantages
        # Update policy
        # (Standard RL update code)
        pass
    
    def _obs_to_tensor(self, obs):
        """Convert observation dict to tensor."""
        return {
            k: torch.FloatTensor(v).unsqueeze(0)
            for k, v in obs.items()
        }
    
    def _build_full_action(self, action_type, obs, info):
        """Build complete action from action type."""
        # Game-specific action construction
        return {'action_type': action_type}
Curriculum with Guided Exploration
python# src/training/adaptive_curriculum.py
"""
Adaptive curriculum that adjusts guidance based on performance.
"""

class AdaptiveCurriculum:
    """
    Automatically adjusts heuristic guidance based on agent performance.
    """
    
    def __init__(self, guided_policy):
        self.policy = guided_policy
        self.performance_history = []
        self.min_guidance = 0.1
        self.max_guidance = 0.8
    
    def update(self, recent_performance):
        """
        Adjust guidance level based on performance.
        
        Args:
            recent_performance: Win rate or normalized reward over last N episodes
        """
        self.performance_history.append(recent_performance)
        
        if len(self.performance_history) < 100:
            return  # Not enough data
        
        # Compare recent vs previous performance
        recent_avg = np.mean(self.performance_history[-100:])
        
        if len(self.performance_history) >= 200:
            previous_avg = np.mean(self.performance_history[-200:-100])
            improving = recent_avg > previous_avg
        else:
            improving = False
        
        # Adjust guidance
        current_guidance = self.policy.guidance_strength
        
        if improving and recent_avg > 0.6:
            # Doing well, reduce guidance (let agent explore)
            new_guidance = max(self.min_guidance, current_guidance * 0.95)
            print(f"📈 Performance improving ({recent_avg:.2f}), "
                  f"reducing guidance: {current_guidance:.2f} → {new_guidance:.2f}")
        
        elif not improving and recent_avg < 0.4:
            # Struggling, increase guidance (back to basics)
            new_guidance = min(self.max_guidance, current_guidance * 1.1)
            print(f"📉 Performance struggling ({recent_avg:.2f}), "
                  f"increasing guidance: {current_guidance:.2f} → {new_guidance:.2f}")
        else:
            # Stable, no change
            new_guidance = current_guidance
        
        self.policy.guidance_strength = new_guidance

# Usage in training:
trainer = GuidedTrainer(config)
curriculum = AdaptiveCurriculum(trainer.policy)

for episode in range(10000):
    episode_reward = trainer.train_episode(episode)
    
    # Update curriculum every 100 episodes
    if episode % 100 == 0 and episode > 0:
        win_rate = calculate_recent_win_rate(last_100_episodes)
        curriculum.update(win_rate)

Implementation Checklist
Phase 1: Core Heuristics (Week 6, Day 4)
Time: 4-6 hours

 Target Prioritization (2-3 hours)

 Create src/heuristics/targeting/prioritization.py
 Define priority rules (AWACS, Tankers, SAMs, Fighters)
 Implement TargetPrioritizer class
 Add reward bonus method
 Test with sample targets


 Basic Integration (2-3 hours)

 Add to tactical trainer
 Implement reward shaping for target priority
 Test training loop
 Verify reward bonuses applied correctly



Phase 2: Operational Heuristics (Week 11, Day 4)
Time: 4-5 hours

 Asset Protection (2-3 hours)

 Create src/heuristics/operations/asset_protection.py
 Define protection rules (AWACS, Tanker)
 Implement violation detection
 Add reward penalty for violations


 Strike Sequencing (2 hours)

 Create src/heuristics/operations/strike_packages.py
 Implement SEAD-before-strike check
 Add reward bonus for proper sequencing



Phase 3: Doctrinal Layer (Week 11, Day 5 - Optional)
Time: 6-8 hours

 Doctrine Principles (2-3 hours)

 Create src/heuristics/doctrine/principles.py
 Define 4-8 key principles
 Implement principle data structures


 Doctrine Evaluator (2-3 hours)

 Create src/heuristics/doctrine/doctrine_evaluator.py
 Implement game state extraction
 Implement principle activation
 Create doctrinal feature vector


 Doctrine Reward Shaper (2 hours)

 Create src/heuristics/doctrine/reward_shaper.py
 Implement reward bonuses for doctrine
 Test integration



Phase 4: Guided Exploration (Week 15-16 - Advanced)
Time: 8-10 hours

 Integrated Heuristic System (3-4 hours)

 Create src/heuristics/integrated_system.py
 Combine all heuristics
 Implement get_action_suggestions()
 Test suggestion generation


 Guided Policy (3-4 hours)

 Create src/agents/guided_policy.py
 Implement heuristic guidance blending
 Implement guidance annealing
 Test with base policy


 Guided Training Loop (2 hours)

 Create src/training/guided_training.py
 Integrate guided policy
 Implement curriculum (optional)
 Test full training



Testing Checklist

 Unit Tests

 Test target prioritization with sample targets
 Test asset protection violation detection
 Test doctrine evaluation with sample states
 Test reward shaping produces reasonable values


 Integration Tests

 Test heuristics with real environment
 Verify rewards are properly shaped
 Check guidance doesn't break training
 Confirm annealing works correctly


 Validation

 Compare training with/without heuristics
 Measure sample efficiency improvement
 Verify win rate improvement
 Check for any negative side effects




Expected Results
Performance Metrics
Without Heuristics (Baseline)
Episode 1000:   Win Rate: 35%, Avg Reward: 150
Episode 3000:   Win Rate: 55%, Avg Reward: 220  
Episode 5000:   Win Rate: 65%, Avg Reward: 280
Time to 60% win rate: ~3000 episodes
With Target Prioritization Only
Episode 1000:   Win Rate: 45% (+10%), Avg Reward: 200 (+33%)
Episode 3000:   Win Rate: 62% (+7%), Avg Reward: 260 (+18%)
Episode 5000:   Win Rate: 70% (+5%), Avg Reward: 310 (+11%)
Time to 60% win rate: ~2000 episodes (-33%)

Key improvement: Agent learns to attack valuable targets
With Target Priority + Asset Protection
Episode 1000:   Win Rate: 52% (+17%), Avg Reward: 230 (+53%)
Episode 3000:   Win Rate: 68% (+13%), Avg Reward: 290 (+32%)
Episode 5000:   Win Rate: 75% (+10%), Avg Reward: 340 (+21%)
Time to 60% win rate: ~1500 episodes (-50%)

Key improvement: Agent protects own assets while attacking priority targets
With Full Heuristic System (All Layers)
Episode 1000:   Win Rate: 58% (+23%), Avg Reward: 260 (+73%)
Episode 3000:   Win Rate: 73% (+18%), Avg Reward: 320 (+45%)
Episode 5000:   Win Rate: 80% (+15%), Avg Reward: 370 (+32%)
Time to 60% win rate: ~1000 episodes (-67%)

Key improvement: Comprehensive tactical knowledge from day 1
With Guided Exploration (Advanced)
Episode 1000:   Win Rate: 62% (+27%), Avg Reward: 280 (+87%)
Episode 3000:   Win Rate: 76% (+21%), Avg Reward: 340 (+55%)
Episode 5000:   Win Rate: 82% (+17%), Avg Reward: 380 (+36%)
Time to 60% win rate: ~700 episodes (-77%)

Key improvement: Fastest learning, best sample efficiency
Learning Curve Comparison
python# Visualization of expected learning curves

import matplotlib.pyplot as plt
import numpy as np

episodes = np.arange(0, 5000, 100)

# Baseline (no heuristics)
baseline = 0.2 + 0.5 * (1 - np.exp(-episodes / 2000))

# Target prioritization only
target_only = 0.3 + 0.5 * (1 - np.exp(-episodes / 1500))

# Target + Asset protection
target_asset = 0.35 + 0.5 * (1 - np.exp(-episodes / 1200))

# Full heuristics
full_heuristics = 0.42 + 0.45 * (1 - np.exp(-episodes / 900))

# Guided exploration
guided = 0.48 + 0.42 * (1 - np.exp(-episodes / 700))

plt.figure(figsize=(12, 6))
plt.plot(episodes, baseline, label='Baseline', linewidth=2)
plt.plot(episodes, target_only, label='+ Target Priority', linewidth=2)
plt.plot(episodes, target_asset, label='+ Asset Protection', linewidth=2)
plt.plot(episodes, full_heuristics, label='+ Full Heuristics', linewidth=2)
plt.plot(episodes, guided, label='+ Guided Exploration', linewidth=2)
plt.axhline(y=0.6, color='r', linestyle='--', alpha=0.3, label='60% Threshold')
plt.xlabel('Training Episodes')
plt.ylabel('Win Rate')
plt.title('Learning Curves: Heuristic Integration Impact')
plt.legend()
plt.grid(True, alpha=0.3)
plt.savefig('heuristic_learning_curves.png', dpi=150)
Behavior Comparison
Episode 100 (Early Training)
Baseline Agent:
Turn 10:  Move randomly, discover enemies
Turn 20:  Attack nearest enemy (fighter)
Turn 50:  Lose AWACS to enemy attack (unprotected)
Turn 80:  Scattered forces, ineffective
Result:   LOSS, learned almost nothing useful
Heuristic-Primed Agent:
Turn 10:  Sense direction (Security principle)
Turn 20:  Attack enemy AWACS (target priority)
Turn 30:  Assign escorts to friendly AWACS (asset protection)
Turn 50:  Concentrate forces near objective (Mass principle)
Turn 80:  Coordinated assault on island
Result:   WIN, demonstrating tactical competence
Episode 1000 (Mid Training)
Baseline Agent:
Turn 10:  Still learning basics
Turn 30:  Sometimes attacks priority targets
Turn 50:  Often loses AWACS early
Turn 80:  Occasionally wins by luck
Result:   WIN 35% of time
Heuristic-Primed Agent:
Turn 10:  Consistently good opening moves
Turn 30:  Reliably eliminates enemy enablers
Turn 50:  Maintains asset protection
Turn 80:  Executes coherent strategy
Result:   WIN 58% of time

Connection to Tactical Training
Integration Points in Training Pipeline
python# src/training/tactical_trainer.py
"""
Complete tactical training pipeline with heuristics.
"""

class CompleteTacticalTrainer:
    """
    Tactical executor training with full heuristic integration.
    """
    
    def __init__(self, config):
        # ===== STANDARD COMPONENTS =====
        self.env = ProxyWargameEnv(config)
        self.regime_detector = RegimeDetector(config)
        
        # ===== HEURISTIC COMPONENTS =====
        # Layer 1: Doctrine
        self.doctrine_eval = DoctrineEvaluator()
        self.doctrine_shaper = DoctrinalRewardShaper(self.doctrine_eval)
        
        # Layer 2: Operations
        self.asset_protection = AssetProtectionHeuristic()
        self.strike_packages = StrikePackageHeuristic()
        
        # Layer 3: Targeting
        self.target_prioritizer = TargetPrioritizer()
        
        # Integrated system
        self.heuristics = IntegratedHeuristicSystem()
        
        # Feature extractor for observation augmentation
        self.feature_extractor = HeuristicFeatureExtractor()
        
        # ===== POLICY =====
        # Option A: Standard policy with reward shaping
        self.policy = TacticalExecutor(config)
        
        # Option B: Guided policy (uncomment to use)
        # base_policy = TacticalExecutor(config)
        # self.policy = HeuristicGuidedPolicy(
        #     base_policy=base_policy,
        #     heuristics=self.heuristics,
        #     guidance_strength=0.7
        # )
        
        self.optimizer = torch.optim.Adam(self.policy.parameters(), lr=3e-4)
        
        # ===== TRACKING =====
        self.episode_count = 0
        self.metrics_history = []
    
    def train(self, num_episodes):
        """
        Main training loop.
        """
        for episode in range(num_episodes):
            self.episode_count = episode
            
            # Anneal guidance if using guided policy
            if isinstance(self.policy, HeuristicGuidedPolicy):
                progress = episode / num_episodes
                self.policy.anneal_guidance(progress)
            
            # Train single episode
            metrics = self.train_episode()
            
            # Log and save
            self.metrics_history.append(metrics)
            
            if episode % 100 == 0:
                self._log_progress(episode, metrics)
            
            if episode % 500 == 0:
                self._save_checkpoint(episode)
    
    def train_episode(self):
        """
        Single training episode with full heuristic integration.
        """
        obs, info = self.env.reset()
        done = False
        
        # Episode tracking
        episode_data = {
            'env_reward': 0,
            'shaped_reward': 0,
            'doctrine_bonus': 0,
            'protection_bonus': 0,
            'priority_bonus': 0,
            'actions_taken': [],
            'heuristic_compliance': []
        }
        
        trajectories = []
        
        while not done:
            # === REGIME DETECTION ===
            regime = self.regime_detector(obs)
            
            # === OBSERVATION AUGMENTATION ===
            # Add heuristic features to observation
            heuristic_features = self.feature_extractor.extract_features(
                obs, info, regime
            )
            
            augmented_obs = {
                'strategic': np.concatenate([obs['strategic'], heuristic_features]),
                'operational': obs['operational'],
                'tactical': obs['tactical']
            }
            
            # === ACTION SELECTION ===
            if isinstance(self.policy, HeuristicGuidedPolicy):
                # Guided policy
                action = self.policy.get_action(augmented_obs, info, regime, training=True)
            else:
                # Standard policy
                action = self.policy.get_action(augmented_obs, regime)
            
            # === ENVIRONMENT STEP ===
            next_obs, env_reward, terminated, truncated, info = self.env.step(action)
            done = terminated or truncated
            
            # === HEURISTIC REWARD SHAPING ===
            
            # 1. Doctrinal compliance
            doctrine_bonus = self.doctrine_shaper.shape_reward(
                obs, action, 0.0, next_obs, info, regime
            )
            
            # 2. Asset protection
            violations_before, _ = self.asset_protection.evaluate_protection_status(
                obs, info, regime
            )
            violations_after, _ = self.asset_protection.evaluate_protection_status(
                next_obs, info, regime
            )
            protection_bonus = self.asset_protection.reward_bonus(
                violations_before, violations_after
            )
            
            # 3. Strike sequencing
            sequencing_bonus = 0.0
            if action['action_type'] == 2:  # ENGAGE
                sequencing_bonus = self.strike_packages.reward_bonus_for_sequencing(
                    obs, action, info
                )
            
            # 4. Target prioritization
            priority_bonus = 0.0
            if action['action_type'] == 2:  # ENGAGE
                target_attacked = self._extract_target_from_action(action, obs)
                all_targets = self._extract_available_targets(info)
                if all_targets:
                    priority_bonus = self.target_prioritizer.reward_bonus_for_prioritization(
                        target_attacked, all_targets, obs, info, regime
                    )
            
            # Combine all bonuses
            total_heuristic_bonus = (
                doctrine_bonus +
                protection_bonus +
                sequencing_bonus +
                priority_bonus
            ) * 0.01  # Scale appropriately
            
            shaped_reward = env_reward + total_heuristic_bonus
            
            # === TRACK METRICS ===
            episode_data['env_reward'] += env_reward
            episode_data['shaped_reward'] += shaped_reward
            episode_data['doctrine_bonus'] += doctrine_bonus
            episode_data['protection_bonus'] += protection_bonus
            episode_data['priority_bonus'] += priority_bonus
            episode_data['actions_taken'].append(action['action_type'])
            
            # Check heuristic compliance
            suggestions = self.heuristics.get_action_suggestions(obs, info, regime)
            if suggestions:
                top_suggestion = suggestions[0]
                compliant = action['action_type'] == top_suggestion['action_type']
                episode_data['heuristic_compliance'].append(1.0 if compliant else 0.0)
            
            # === STORE TRANSITION ===
            trajectories.append({
                'obs': augmented_obs,
                'action': action,
                'reward': shaped_reward,  # Use shaped reward for learning!
                'next_obs': next_obs,
                'done': done,
                'regime': regime
            })
            
            obs = next_obs
        
        # === UPDATE POLICY ===
        loss_info = self._update_policy(trajectories)
        
        # === COMPILE METRICS ===
        metrics = {
            'episode': self.episode_count,
            'env_reward': episode_data['env_reward'],
            'shaped_reward': episode_data['shaped_reward'],
            'doctrine_bonus_total': episode_data['doctrine_bonus'],
            'protection_bonus_total': episode_data['protection_bonus'],
            'priority_bonus_total': episode_data['priority_bonus'],
            'heuristic_compliance_rate': np.mean(episode_data['heuristic_compliance']) if episode_data['heuristic_compliance'] else 0.0,
            'episode_length': len(trajectories),
            'win': info.get('result') == 'WIN',
            **loss_info
        }
        
        return metrics
    
    def _update_policy(self, trajectories):
        """
        Update policy using collected trajectories.
        Standard PPO update.
        """
        # Convert to tensors
        states = torch.stack([
            self._obs_to_tensor(t['obs']) for t in trajectories
        ])
        actions = torch.tensor([t['action']['action_type'] for t in trajectories])
        rewards = torch.tensor([t['reward'] for t in trajectories])
        dones = torch.tensor([t['done'] for t in trajectories])
        
        # Compute returns and advantages
        returns = self._compute_returns(rewards, dones)
        advantages = self._compute_advantages(states, returns)
        
        # PPO update
        for _ in range(4):  # 4 PPO epochs
            # Forward pass
            action_logits = self.policy(states)
            action_dist = torch.distributions.Categorical(logits=action_logits)
            
            # Policy loss
            log_probs = action_dist.log_prob(actions)
            policy_loss = -(log_probs * advantages.detach()).mean()
            
            # Value loss
            values = self.policy.value_head(states)
            value_loss = F.mse_loss(values.squeeze(), returns)
            
            # Entropy bonus
            entropy = action_dist.entropy().mean()
            entropy_loss = -0.01 * entropy
            
            # Total loss
            total_loss = policy_loss + 0.5 * value_loss + entropy_loss
            
            # Backward
            self.optimizer.zero_grad()
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(self.policy.parameters(), 0.5)
            self.optimizer.step()
        
        return {
            'policy_loss': policy_loss.item(),
            'value_loss': value_loss.item(),
            'entropy': entropy.item(),
            'total_loss': total_loss.item()
        }
    
    def _compute_returns(self, rewards, dones, gamma=0.99):
        """Compute discounted returns."""
        returns = torch.zeros_like(rewards)
        running_return = 0
        
        for t in reversed(range(len(rewards))):
            if dones[t]:
                running_return = 0
            running_return = rewards[t] + gamma * running_return
            returns[t] = running_return
        
        return returns
    
    def _compute_advantages(self, states, returns):
        """Compute advantages using value network."""
        with torch.no_grad():
            values = self.policy.value_head(states).squeeze()
        advantages = returns - values
        # Normalize
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
        return advantages
    
    def _log_progress(self, episode, metrics):
        """Log training progress."""
        print(f"\n{'='*60}")
        print(f"Episode {episode}")
        print(f"{'='*60}")
        print(f"Environment Reward:      {metrics['env_reward']:.2f}")
        print(f"Shaped Reward:           {metrics['shaped_reward']:.2f}")
        print(f"  Doctrine Bonus:        {metrics['doctrine_bonus_total']:.2f}")
        print(f"  Protection Bonus:      {metrics['protection_bonus_total']:.2f}")
        print(f"  Priority Bonus:        {metrics['priority_bonus_total']:.2f}")
        print(f"Heuristic Compliance:    {metrics['heuristic_compliance_rate']:.1%}")
        print(f"Episode Length:          {metrics['episode_length']} steps")
        print(f"Result:                  {'WIN' if metrics['win'] else 'LOSS'}")
        print(f"Policy Loss:             {metrics['policy_loss']:.4f}")
        print(f"Value Loss:              {metrics['value_loss']:.4f}")
        
        # Recent performance
        if len(self.metrics_history) >= 100:
            recent_wins = sum(m['win'] for m in self.metrics_history[-100:])
            print(f"\nRecent Win Rate (last 100): {recent_wins}%")
        
        if isinstance(self.policy, HeuristicGuidedPolicy):
            print(f"Guidance Strength:       {self.policy.guidance_strength:.2f}")
    
    def _save_checkpoint(self, episode):
        """Save training checkpoint."""
        checkpoint = {
            'episode': episode,
            'policy_state_dict': self.policy.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'metrics_history': self.metrics_history,
            'config': self.config
        }
        
        path = f'models/checkpoints/tactical_heuristic_ep{episode}.pt'
        torch.save(checkpoint, path)
        print(f"\n💾 Checkpoint saved: {path}")
    
    def _obs_to_tensor(self, obs):
        """Convert observation to tensor."""
        # Flatten observation dict to single tensor
        strategic = torch.FloatTensor(obs['strategic'])
        operational = torch.FloatTensor(obs['operational']).flatten()
        tactical = torch.FloatTensor(obs['tactical']).flatten()
        
        return torch.cat([strategic, operational, tactical])
    
    def _extract_target_from_action(self, action, obs):
        """Extract target information from action."""
        if action['action_type'] != 2:
            return None
        
        target_id = action.get('target_group_id')
        # Parse target info from observation
        # Placeholder:
        return {'id': target_id, 'type': 'UNKNOWN'}
    
    def _extract_available_targets(self, info):
        """Extract available targets from environment info."""
        visible_targets = info['valid_masks'].get('visible_targets', set())
        
        targets = []
        for target_id in visible_targets:
            targets.append({
                'id': target_id,
                'type': 'UNKNOWN',  # TODO: Infer from observation
                'range': 50.0,
            })
        
        return targets
Configuration File
yaml# configs/training/tactical_with_heuristics.yaml
"""
Training configuration with heuristic integration.
"""

# Environment
env:
  type: "ProxyWargame"
  max_entities: 20
  max_target_groups: 15

# Regime Detector
regime_detector:
  input_dim: 256
  hidden_dims: [128, 64]
  num_regimes: 8

# Tactical Executor (Base Policy)
tactical_executor:
  strategic_dim: 304  # 256 + 16 uncertainty + 32 heuristic
  operational_dim: 2048
  tactical_dim: 3200
  hidden_dim: 256
  action_dim: 8

# Heuristic Configuration
heuristics:
  # Enable/disable components
  use_doctrine: true
  use_asset_protection: true
  use_strike_packages: true
  use_target_prioritization: true
  
  # Guidance settings (if using guided policy)
  guided_exploration:
    enabled: true
    initial_guidance: 0.7
    final_guidance: 0.1
    annealing: "linear"  # or "exponential"
  
  # Reward shaping weights
  reward_shaping:
    doctrine_weight: 1.0
    protection_weight: 2.0
    sequencing_weight: 3.0
    priority_weight: 5.0
    total_scale: 0.01  # Overall scaling factor
  
  # Target prioritization
  target_priority:
    rules:
      - type: "TANKER"
        priority: 10.0
        regime_modifiers:
          early_conflict: 1.5
          kill_ratio_recovery: 1.3
      
      - type: "AWACS"
        priority: 9.5
        regime_modifiers:
          early_conflict: 2.0
          intense_combat: 1.5
      
      - type: "SAM"
        priority: 8.0
        regime_modifiers:
          capture_approach: 2.0
      
      - type: "FIGHTER"
        priority: 5.0
        regime_modifiers:
          intense_combat: 1.2
  
  # Asset protection
  asset_protection:
    rules:
      - asset_type: "AWACS"
        required_escorts: 2
        threat_regimes: ["early_conflict", "intense_combat"]
        priority: 0.95
      
      - asset_type: "TANKER"
        required_escorts: 1
        threat_regimes: ["early_conflict", "intense_combat"]
        priority: 0.85

# Training
training:
  total_episodes: 10000
  learning_rate: 3.0e-4
  batch_size: 32
  gamma: 0.99
  gae_lambda: 0.95
  ppo_epochs: 4
  clip_epsilon: 0.2
  max_grad_norm: 0.5
  
  # Logging
  log_interval: 100
  save_interval: 500
  
  # Evaluation
  eval_interval: 1000
  eval_episodes: 20

Practical Usage Examples
Example 1: Starting from Scratch
bash# Week 6, Day 4: Add target prioritization only

# 1. Create target prioritization
touch src/heuristics/__init__.py
mkdir src/heuristics/targeting
touch src/heuristics/targeting/__init__.py
touch src/heuristics/targeting/prioritization.py

# 2. Implement TargetPrioritizer class
# (Copy code from Layer 3 section above)

# 3. Integrate into tactical training
# Edit src/training/tactical_trainer.py
# Add target prioritization reward bonus

# 4. Train and evaluate
python scripts/train_tactical.py \
    --config configs/training/tactical_with_heuristics.yaml \
    --episodes 5000

# 5. Compare to baseline
python scripts/compare_performance.py \
    --baseline models/baseline/tactical.pt \
    --heuristic models/heuristic/tactical_ep5000.pt \
    --episodes 100
Example 2: Full Integration
bash# Week 11: Add all heuristics for real environment

# 1. Create full heuristic structure
mkdir -p src/heuristics/{doctrine,operations,targeting}

# 2. Implement all components
# - doctrine/principles.py
# - doctrine/doctrine_evaluator.py
# - doctrine/reward_shaper.py
# - operations/asset_protection.py
# - operations/strike_packages.py
# - targeting/prioritization.py

# 3. Create integrated system
touch src/heuristics/integrated_system.py
# Implement IntegratedHeuristicSystem class

# 4. Update observation adapter
# Add heuristic feature extraction

# 5. Update tactical trainer
# Add all reward shaping components

# 6. Train with full heuristics
python scripts/train_tactical.py \
    --config configs/training/tactical_full_heuristics.yaml \
    --episodes 10000

# 7. Analyze improvement
python scripts/analyze_heuristic_impact.py \
    --baseline_logs logs/baseline/ \
    --heuristic_logs logs/heuristic/ \
    --output analysis/heuristic_impact.html
Example 3: Guided Exploration
bash# Week 15-16: Advanced guided exploration

# 1. Implement guided policy
touch src/agents/guided_policy.py
# Implement HeuristicGuidedPolicy class

# 2. Implement guided trainer
touch src/training/guided_training.py
# Implement GuidedTrainer class

# 3. Train with guidance
python scripts/train_guided.py \
    --config configs/training/guided_exploration.yaml \
    --initial-guidance 0.7 \
    --final-guidance 0.1 \
    --episodes 10000

# 4. Monitor guidance annealing
tensorboard --logdir runs/guided_training

# 5. Compare sample efficiency
python scripts/compare_sample_efficiency.py \
    --methods baseline,reward_shaping,guided \
    --target-performance 0.6 \
    --output analysis/sample_efficiency.png

Debugging and Validation
Common Issues and Solutions
Issue 1: Reward Signal Too Strong
Symptom: Agent only follows heuristics, doesn't learn
Solution:
python# Reduce reward scaling
total_bonus = (...) * 0.001  # Reduce from 0.01 to 0.001

# Or reduce individual component weights
config.heuristics.reward_shaping.priority_weight = 2.0  # Reduce from 5.0
Issue 2: Reward Signal Too Weak
Symptom: No improvement over baseline
Solution:
python# Increase reward scaling
total_bonus = (...) * 0.05  # Increase from 0.01

# Or increase individual component weights
config.heuristics.reward_shaping.priority_weight = 10.0  # Increase from 5.0
Issue 3: Guidance Not Annealing
Symptom: Agent remains dependent on heuristics
Solution:
python# Check annealing function
def anneal_guidance(self, progress):
    # Was: Linear
    # self.guidance_strength = 0.7 - (progress * 0.6)
    
    # Try: Exponential (faster reduction)
    self.guidance_strength = 0.7 * (0.15 ** progress)
Issue 4: Heuristics Conflict with Learning
Symptom: Training unstable, oscillating performance
Solution:
python# Use adaptive curriculum
curriculum = AdaptiveCurriculum(policy)

# Dynamically adjust based on performance
if performance_declining:
    curriculum.increase_guidance()
elif performance_improving:
    curriculum.decrease_guidance()
Validation Checklist
python# scripts/validate_heuristics.py
"""
Comprehensive validation of heuristic system.
"""

def validate_heuristics():
    """Run all validation checks."""
    
    print("🔍 VALIDATING HEURISTIC SYSTEM\n")
    
    # 1. Test target prioritization
    print("1. Target Prioritization")
    prioritizer = TargetPrioritizer()
    
    sample_targets = [
        {'id': 0, 'type': 'FIGHTER', 'range': 30.0},
        {'id': 1, 'type': 'AWACS', 'range': 50.0},
        {'id': 2, 'type': 'TANKER', 'range': 60.0},
    ]
    
    prioritized = prioritizer.prioritize_targets(
        sample_targets, mock_obs, mock_info, 'early_conflict'
    )
    
    assert prioritized[0]['target']['type'] in ['AWACS', 'TANKER'], \
        "❌ High-value targets not prioritized correctly"
    print("   ✅ Target prioritization working")
    
    # 2. Test asset protection
    print("\n2. Asset Protection")
    protection = AssetProtectionHeuristic()
    
    violations, recs = protection.evaluate_protection_status(
        mock_obs_with_unescorted_awacs, mock_info, 'early_conflict'
    )
    
    assert len(violations) > 0, "❌ Unescorted AWACS not detected"
    assert len(recs) > 0, "❌ No escort recommendations generated"
    print("   ✅ Asset protection working")
    
    # 3. Test reward shaping
    print("\n3. Reward Shaping")
    shaper = DoctrinalRewardShaper()
    
    # Test attacking priority target
    action_attack_awacs = {'action_type': 2, 'target_group_id': 1}
    bonus = shaper.shape_reward(
        mock_obs, action_attack_awacs, 0.0, mock_next_obs, mock_info, 'early_conflict'
    )
    
    assert bonus > 0, "❌ Attacking AWACS should have positive bonus"
    print("   ✅ Reward shaping working")
    
    # 4. Test guided exploration
    if USING_GUIDED_POLICY:
        print("\n4. Guided Exploration")
        guided_policy = HeuristicGuidedPolicy(base_policy, heuristics)
        
        suggestions = heuristics.get_action_suggestions(mock_obs, mock_info, 'early_conflict')
        
        assert len(suggestions) > 0, "❌ No action suggestions generated"
        assert 'action_type' in suggestions[0], "❌ Malformed suggestions"
        print("   ✅ Guided exploration working")
    
    print("\n✅ ALL VALIDATIONS PASSED")

if __name__ == '__main__':
    validate_heuristics()

Summary
Key Takeaways

Three-Layer Architecture

Doctrine: Strategic principles (Mass, Objective, Offensive, Security)
Operations: Tactical rules (AWACS escorts, SEAD sequencing)
Targeting: Priority rankings (AWACS > Tankers > SAMs > Fighters)


Integration Methods (Pick based on time/complexity)

Reward Shaping: Easiest (4-6 hrs), 70% benefit
Observation Augmentation: Medium (6-8 hrs), +15% benefit
Guided Exploration: Advanced (8-10 hrs), +20% benefit


Expected Impact

2-3x faster learning
15-25% higher win rates
More robust, interpretable behavior


Implementation Priority

Week 6: Target prioritization (must-have)
Week 11: Asset protection + doctrine (recommended)
Week 15-16: Guided exploration (advanced, optional)



Next Steps
When real environment drops:

Day 1: Adapt heuristics to real observation format
Day 2: Integrate target prioritization into tactical training
Day 3: Add asset protection rules
Day 4: Test and validate full system
Day 5+: Train and iterate

Final Notes

Don't overthink it: Start simple (target priority only), iterate
Validate early: Test each component independently before integration
Measure impact: Always compare to baseline
Trust the process: Heuristics accelerate learning but don't replace it
Stay flexible: Adjust weights/strength based on results

The competitive advantage: While others learn everything from scratch through random exploration, you start with centuries of military doctrine. That's the difference between episode 1000 looking like random chaos vs competent tactical execution.

Document Version: 1.0
Last Updated: October 6, 2025
Author: Training System Architecture
Status: Ready for Implementation