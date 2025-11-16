# Heuristic-Primed RL Implementation Guide

## Overview
This guide provides technical implementation details for integrating the doctrine knowledge base with the Trident Island RL system. It covers reward shaping, observation augmentation, and guided exploration mechanisms.

---

## 1. Reward Shaping Implementation

### 1.1 Doctrine Compliance Reward Shaper

```python
class DoctrineRewardShaper:
    """
    Implements reward shaping based on military doctrine principles.
    """
    
    def __init__(self, config):
        self.principle_weights = {
            'mass': config.get('mass_weight', 0.8),
            'objective': config.get('objective_weight', 1.0),
            'offensive': config.get('offensive_weight', 0.9),
            'security': config.get('security_weight', 1.0),
            'economy_of_force': config.get('economy_weight', 0.6),
            'maneuver': config.get('maneuver_weight', 0.8),
            'unity_of_command': config.get('unity_weight', 1.0),
            'surprise': config.get('surprise_weight', 0.7)
        }
        
        self.doctrine_thresholds = {
            'mass': 0.7,  # Minimum force concentration ratio
            'objective': 0.8,  # Minimum objective progress
            'offensive': 0.6,  # Minimum initiative maintenance
            'security': 0.9,  # Minimum asset protection
        }
    
    def calculate_reward(self, action, state, previous_state):
        """Calculate doctrine compliance reward."""
        reward = 0.0
        
        # Mass principle
        if self._evaluates_mass_principle(action, state):
            reward += self.principle_weights['mass'] * self._get_mass_score(action, state)
        
        # Objective principle
        if self._evaluates_objective_principle(action, state):
            reward += self.principle_weights['objective'] * self._get_objective_score(action, state)
        
        # Offensive principle
        if self._evaluates_offensive_principle(action, state):
            reward += self.principle_weights['offensive'] * self._get_offensive_score(action, state)
        
        # Security principle
        if self._evaluates_security_principle(action, state):
            reward += self.principle_weights['security'] * self._get_security_score(action, state)
        
        return reward
    
    def _evaluates_mass_principle(self, action, state):
        """Check if action follows mass principle."""
        # Check if action concentrates forces
        force_concentration = self._calculate_force_concentration(action, state)
        return force_concentration >= self.doctrine_thresholds['mass']
    
    def _evaluates_objective_principle(self, action, state):
        """Check if action advances toward objective."""
        objective_progress = self._calculate_objective_progress(action, state)
        return objective_progress >= self.doctrine_thresholds['objective']
    
    def _evaluates_offensive_principle(self, action, state):
        """Check if action maintains initiative."""
        initiative_score = self._calculate_initiative_score(action, state)
        return initiative_score >= self.doctrine_thresholds['offensive']
    
    def _evaluates_security_principle(self, action, state):
        """Check if action protects critical assets."""
        asset_protection = self._calculate_asset_protection(action, state)
        return asset_protection >= self.doctrine_thresholds['security']
```

### 1.2 Operational Heuristic Reward Shaper

```python
class OperationalRewardShaper:
    """
    Implements reward shaping based on operational heuristics.
    """
    
    def __init__(self, config):
        self.asset_priorities = {
            'awacs': {'priority': 10, 'protection_reward': 100, 'loss_penalty': -1000},
            'tanker': {'priority': 9, 'protection_reward': 80, 'loss_penalty': -800},
            'command_center': {'priority': 8, 'protection_reward': 60, 'loss_penalty': -600},
            'strike_asset': {'priority': 7, 'protection_reward': 40, 'loss_penalty': -400},
            'fighter': {'priority': 6, 'protection_reward': 20, 'loss_penalty': -200},
            'support': {'priority': 5, 'protection_reward': 10, 'loss_penalty': -100}
        }
        
        self.sequence_rewards = {
            'sead_success': 200,
            'sead_violation': -300,
            'cap_coverage': 50,
            'cap_gap': -100,
            'strike_coordination': 150,
            'strike_uncoordinated': -200
        }
    
    def calculate_reward(self, action, state, previous_state):
        """Calculate operational heuristic reward."""
        reward = 0.0
        
        # Asset protection rewards
        reward += self._calculate_asset_protection_reward(action, state)
        
        # Sequence compliance rewards
        reward += self._calculate_sequence_reward(action, state)
        
        # Coordination rewards
        reward += self._calculate_coordination_reward(action, state)
        
        return reward
    
    def _calculate_asset_protection_reward(self, action, state):
        """Calculate reward for protecting critical assets."""
        reward = 0.0
        
        for asset_type, config in self.asset_priorities.items():
            if self._protects_asset(action, state, asset_type):
                reward += config['protection_reward']
            elif self._endangers_asset(action, state, asset_type):
                reward += config['loss_penalty']
        
        return reward
    
    def _calculate_sequence_reward(self, action, state):
        """Calculate reward for following operational sequences."""
        reward = 0.0
        
        # SEAD sequence compliance
        if self._follows_sead_sequence(action, state):
            reward += self.sequence_rewards['sead_success']
        elif self._violates_sead_sequence(action, state):
            reward += self.sequence_rewards['sead_violation']
        
        # CAP coverage
        if self._maintains_cap_coverage(action, state):
            reward += self.sequence_rewards['cap_coverage']
        elif self._creates_cap_gap(action, state):
            reward += self.sequence_rewards['cap_gap']
        
        return reward
```

### 1.3 Tactical Prioritization Reward Shaper

```python
class TacticalRewardShaper:
    """
    Implements reward shaping based on tactical prioritization.
    """
    
    def __init__(self, config):
        self.target_priorities = {
            'critical_enablers': 100,
            'air_defense': 80,
            'strike_assets': 60,
            'fighters': 40,
            'support': 20
        }
        
        self.engagement_rules = {
            'weapon_selection': 50,
            'range_management': 30,
            'energy_management': 40,
            'coordination': 60
        }
    
    def calculate_reward(self, action, state, previous_state):
        """Calculate tactical prioritization reward."""
        reward = 0.0
        
        # Target prioritization
        reward += self._calculate_target_priority_reward(action, state)
        
        # Engagement rules
        reward += self._calculate_engagement_reward(action, state)
        
        return reward
    
    def _calculate_target_priority_reward(self, action, state):
        """Calculate reward for targeting high-priority targets."""
        target = self._get_target(action, state)
        if target:
            target_type = self._classify_target(target)
            priority = self.target_priorities.get(target_type, 0)
            return priority * 0.1  # Scale factor
        
        return 0.0
    
    def _calculate_engagement_reward(self, action, state):
        """Calculate reward for following engagement rules."""
        reward = 0.0
        
        # Weapon selection
        if self._uses_appropriate_weapon(action, state):
            reward += self.engagement_rules['weapon_selection']
        
        # Range management
        if self._maintains_optimal_range(action, state):
            reward += self.engagement_rules['range_management']
        
        # Energy management
        if self._maintains_energy_advantage(action, state):
            reward += self.engagement_rules['energy_management']
        
        return reward
```

---

## 2. Observation Augmentation

### 2.1 Doctrine Feature Augmentation

```python
class DoctrineFeatureAugmenter:
    """
    Augments observations with doctrine compliance features.
    """
    
    def __init__(self, config):
        self.feature_dimensions = {
            'principle_scores': 8,  # One for each principle
            'objective_progress': 1,
            'asset_protection': 1,
            'coordination_quality': 1
        }
    
    def augment_observation(self, observation, state):
        """Augment observation with doctrine features."""
        augmented_features = []
        
        # Principle compliance scores
        principle_scores = self._calculate_principle_scores(state)
        augmented_features.extend(principle_scores)
        
        # Objective progress
        objective_progress = self._calculate_objective_progress(state)
        augmented_features.append(objective_progress)
        
        # Asset protection status
        asset_protection = self._calculate_asset_protection_status(state)
        augmented_features.append(asset_protection)
        
        # Coordination quality
        coordination_quality = self._calculate_coordination_quality(state)
        augmented_features.append(coordination_quality)
        
        return np.concatenate([observation, augmented_features])
    
    def _calculate_principle_scores(self, state):
        """Calculate compliance scores for each principle."""
        scores = []
        
        # Mass principle
        mass_score = self._calculate_mass_score(state)
        scores.append(mass_score)
        
        # Objective principle
        objective_score = self._calculate_objective_score(state)
        scores.append(objective_score)
        
        # Offensive principle
        offensive_score = self._calculate_offensive_score(state)
        scores.append(offensive_score)
        
        # Security principle
        security_score = self._calculate_security_score(state)
        scores.append(security_score)
        
        # Economy of force
        economy_score = self._calculate_economy_score(state)
        scores.append(economy_score)
        
        # Maneuver
        maneuver_score = self._calculate_maneuver_score(state)
        scores.append(maneuver_score)
        
        # Unity of command
        unity_score = self._calculate_unity_score(state)
        scores.append(unity_score)
        
        # Surprise
        surprise_score = self._calculate_surprise_score(state)
        scores.append(surprise_score)
        
        return scores
```

### 2.2 Operational Feature Augmentation

```python
class OperationalFeatureAugmenter:
    """
    Augments observations with operational heuristic features.
    """
    
    def __init__(self, config):
        self.feature_dimensions = {
            'asset_status': 6,  # One for each asset type
            'sead_status': 1,
            'cap_coverage': 1,
            'strike_coordination': 1,
            'sequence_compliance': 1
        }
    
    def augment_observation(self, observation, state):
        """Augment observation with operational features."""
        augmented_features = []
        
        # Asset status
        asset_status = self._calculate_asset_status(state)
        augmented_features.extend(asset_status)
        
        # SEAD status
        sead_status = self._calculate_sead_status(state)
        augmented_features.append(sead_status)
        
        # CAP coverage
        cap_coverage = self._calculate_cap_coverage(state)
        augmented_features.append(cap_coverage)
        
        # Strike coordination
        strike_coordination = self._calculate_strike_coordination(state)
        augmented_features.append(strike_coordination)
        
        # Sequence compliance
        sequence_compliance = self._calculate_sequence_compliance(state)
        augmented_features.append(sequence_compliance)
        
        return np.concatenate([observation, augmented_features])
```

### 2.3 Tactical Feature Augmentation

```python
class TacticalFeatureAugmenter:
    """
    Augments observations with tactical prioritization features.
    """
    
    def __init__(self, config):
        self.feature_dimensions = {
            'target_priorities': 5,  # One for each priority level
            'engagement_opportunities': 1,
            'weapon_availability': 1,
            'range_status': 1,
            'energy_status': 1
        }
    
    def augment_observation(self, observation, state):
        """Augment observation with tactical features."""
        augmented_features = []
        
        # Target priorities
        target_priorities = self._calculate_target_priorities(state)
        augmented_features.extend(target_priorities)
        
        # Engagement opportunities
        engagement_opportunities = self._calculate_engagement_opportunities(state)
        augmented_features.append(engagement_opportunities)
        
        # Weapon availability
        weapon_availability = self._calculate_weapon_availability(state)
        augmented_features.append(weapon_availability)
        
        # Range status
        range_status = self._calculate_range_status(state)
        augmented_features.append(range_status)
        
        # Energy status
        energy_status = self._calculate_energy_status(state)
        augmented_features.append(energy_status)
        
        return np.concatenate([observation, augmented_features])
```

---

## 3. Guided Exploration

### 3.1 Action Guidance System

```python
class ActionGuidanceSystem:
    """
    Provides action guidance based on doctrine and heuristics.
    """
    
    def __init__(self, config):
        self.guidance_strength = config.get('initial_guidance', 0.8)
        self.min_guidance = config.get('min_guidance', 0.1)
        self.guidance_decay = config.get('guidance_decay', 0.95)
        self.performance_threshold = config.get('performance_threshold', 0.7)
    
    def get_guided_action(self, state, available_actions, episode):
        """Get action with heuristic guidance."""
        # Calculate current guidance strength
        current_guidance = self._calculate_guidance_strength(episode)
        
        # Get heuristic suggestions
        heuristic_actions = self._get_heuristic_actions(state, available_actions)
        
        # Blend heuristic and random actions
        if np.random.random() < current_guidance:
            return self._select_heuristic_action(heuristic_actions, state)
        else:
            return np.random.choice(available_actions)
    
    def _calculate_guidance_strength(self, episode):
        """Calculate current guidance strength."""
        # Anneal guidance over time
        annealed_guidance = self.guidance_strength * (self.guidance_decay ** episode)
        return max(annealed_guidance, self.min_guidance)
    
    def _get_heuristic_actions(self, state, available_actions):
        """Get actions suggested by heuristics."""
        suggested_actions = []
        
        # Doctrine-based suggestions
        doctrine_actions = self._get_doctrine_actions(state, available_actions)
        suggested_actions.extend(doctrine_actions)
        
        # Operational suggestions
        operational_actions = self._get_operational_actions(state, available_actions)
        suggested_actions.extend(operational_actions)
        
        # Tactical suggestions
        tactical_actions = self._get_tactical_actions(state, available_actions)
        suggested_actions.extend(tactical_actions)
        
        return suggested_actions
    
    def _get_doctrine_actions(self, state, available_actions):
        """Get actions suggested by doctrine principles."""
        suggestions = []
        
        # Mass principle: concentrate forces
        if self._should_concentrate_forces(state):
            suggestions.extend(self._get_concentration_actions(available_actions))
        
        # Objective principle: advance toward objective
        if self._should_advance_objective(state):
            suggestions.extend(self._get_objective_actions(available_actions))
        
        # Offensive principle: maintain initiative
        if self._should_maintain_initiative(state):
            suggestions.extend(self._get_offensive_actions(available_actions))
        
        # Security principle: protect assets
        if self._should_protect_assets(state):
            suggestions.extend(self._get_protection_actions(available_actions))
        
        return suggestions
```

### 3.2 Heuristic Action Selection

```python
class HeuristicActionSelector:
    """
    Selects actions based on heuristic recommendations.
    """
    
    def __init__(self, config):
        self.selection_strategy = config.get('selection_strategy', 'weighted_random')
        self.heuristic_weights = {
            'doctrine': config.get('doctrine_weight', 0.4),
            'operational': config.get('operational_weight', 0.3),
            'tactical': config.get('tactical_weight', 0.3)
        }
    
    def select_action(self, heuristic_actions, state):
        """Select action from heuristic recommendations."""
        if not heuristic_actions:
            return None
        
        if self.selection_strategy == 'weighted_random':
            return self._weighted_random_selection(heuristic_actions, state)
        elif self.selection_strategy == 'best_heuristic':
            return self._best_heuristic_selection(heuristic_actions, state)
        elif self.selection_strategy == 'top_k':
            return self._top_k_selection(heuristic_actions, state)
        else:
            return np.random.choice(heuristic_actions)
    
    def _weighted_random_selection(self, heuristic_actions, state):
        """Select action using weighted random selection."""
        weights = []
        for action in heuristic_actions:
            weight = self._calculate_action_weight(action, state)
            weights.append(weight)
        
        # Normalize weights
        weights = np.array(weights)
        weights = weights / np.sum(weights)
        
        # Select action based on weights
        return np.random.choice(heuristic_actions, p=weights)
    
    def _calculate_action_weight(self, action, state):
        """Calculate weight for action based on heuristics."""
        weight = 0.0
        
        # Doctrine weight
        doctrine_score = self._evaluate_doctrine_compliance(action, state)
        weight += self.heuristic_weights['doctrine'] * doctrine_score
        
        # Operational weight
        operational_score = self._evaluate_operational_compliance(action, state)
        weight += self.heuristic_weights['operational'] * operational_score
        
        # Tactical weight
        tactical_score = self._evaluate_tactical_compliance(action, state)
        weight += self.heuristic_weights['tactical'] * tactical_score
        
        return weight
```

---

## 4. Integration with Training Framework

### 4.1 Heuristic-Primed Trainer

```python
class HeuristicPrimedTrainer(GenericRLTrainer):
    """
    Extends GenericRLTrainer with heuristic priming capabilities.
    """
    
    def __init__(self, config, agent, environment):
        super().__init__(config, agent, environment)
        
        # Initialize heuristic components
        self.doctrine_shaper = DoctrineRewardShaper(config['doctrine'])
        self.operational_shaper = OperationalRewardShaper(config['operational'])
        self.tactical_shaper = TacticalRewardShaper(config['tactical'])
        
        self.doctrine_augmenter = DoctrineFeatureAugmenter(config['doctrine'])
        self.operational_augmenter = OperationalFeatureAugmenter(config['operational'])
        self.tactical_augmenter = TacticalFeatureAugmenter(config['tactical'])
        
        self.guidance_system = ActionGuidanceSystem(config['guidance'])
        
        # Heuristic configuration
        self.heuristic_config = config.get('heuristic', {})
        self.use_guidance = self.heuristic_config.get('use_guidance', True)
        self.use_reward_shaping = self.heuristic_config.get('use_reward_shaping', True)
        self.use_observation_augmentation = self.heuristic_config.get('use_observation_augmentation', True)
    
    def run_episode(self, episode):
        """Run episode with heuristic priming."""
        state = self.environment.reset()
        episode_reward = 0.0
        episode_length = 0
        
        while not self.environment.done:
            # Augment observation with heuristic features
            if self.use_observation_augmentation:
                augmented_state = self._augment_observation(state)
            else:
                augmented_state = state
            
            # Get action with heuristic guidance
            if self.use_guidance:
                action = self._get_guided_action(augmented_state, episode)
            else:
                action = self.agent.get_action(augmented_state)
            
            # Execute action
            next_state, reward, done, info = self.environment.step(action)
            
            # Apply reward shaping
            if self.use_reward_shaping:
                shaped_reward = self._apply_reward_shaping(
                    action, state, next_state, reward
                )
            else:
                shaped_reward = reward
            
            # Store experience
            self.agent.store_experience(
                state, action, shaped_reward, next_state, done
            )
            
            # Update state
            state = next_state
            episode_reward += shaped_reward
            episode_length += 1
        
        return episode_reward, episode_length
    
    def _augment_observation(self, state):
        """Augment observation with heuristic features."""
        augmented_state = state
        
        # Apply doctrine augmentation
        augmented_state = self.doctrine_augmenter.augment_observation(
            augmented_state, state
        )
        
        # Apply operational augmentation
        augmented_state = self.operational_augmenter.augment_observation(
            augmented_state, state
        )
        
        # Apply tactical augmentation
        augmented_state = self.tactical_augmenter.augment_observation(
            augmented_state, state
        )
        
        return augmented_state
    
    def _apply_reward_shaping(self, action, state, next_state, original_reward):
        """Apply reward shaping based on heuristics."""
        shaped_reward = original_reward
        
        # Add doctrine compliance reward
        doctrine_reward = self.doctrine_shaper.calculate_reward(
            action, next_state, state
        )
        shaped_reward += doctrine_reward
        
        # Add operational heuristic reward
        operational_reward = self.operational_shaper.calculate_reward(
            action, next_state, state
        )
        shaped_reward += operational_reward
        
        # Add tactical prioritization reward
        tactical_reward = self.tactical_shaper.calculate_reward(
            action, next_state, state
        )
        shaped_reward += tactical_reward
        
        return shaped_reward
    
    def _get_guided_action(self, state, episode):
        """Get action with heuristic guidance."""
        available_actions = self.environment.get_available_actions()
        return self.guidance_system.get_guided_action(
            state, available_actions, episode
        )
```

---

## 5. Configuration and Setup

### 5.1 Heuristic Configuration

```yaml
# configs/heuristic_config.yaml
heuristic:
  use_guidance: true
  use_reward_shaping: true
  use_observation_augmentation: true

doctrine:
  mass_weight: 0.8
  objective_weight: 1.0
  offensive_weight: 0.9
  security_weight: 1.0
  economy_weight: 0.6
  maneuver_weight: 0.8
  unity_weight: 1.0
  surprise_weight: 0.7

operational:
  asset_priorities:
    awacs: {priority: 10, protection_reward: 100, loss_penalty: -1000}
    tanker: {priority: 9, protection_reward: 80, loss_penalty: -800}
    command_center: {priority: 8, protection_reward: 60, loss_penalty: -600}
    strike_asset: {priority: 7, protection_reward: 40, loss_penalty: -400}
    fighter: {priority: 6, protection_reward: 20, loss_penalty: -200}
    support: {priority: 5, protection_reward: 10, loss_penalty: -100}
  
  sequence_rewards:
    sead_success: 200
    sead_violation: -300
    cap_coverage: 50
    cap_gap: -100
    strike_coordination: 150
    strike_uncoordinated: -200

tactical:
  target_priorities:
    critical_enablers: 100
    air_defense: 80
    strike_assets: 60
    fighters: 40
    support: 20
  
  engagement_rules:
    weapon_selection: 50
    range_management: 30
    energy_management: 40
    coordination: 60

guidance:
  initial_guidance: 0.8
  min_guidance: 0.1
  guidance_decay: 0.95
  performance_threshold: 0.7
  selection_strategy: 'weighted_random'
  
  heuristic_weights:
    doctrine: 0.4
    operational: 0.3
    tactical: 0.3
```

### 5.2 Usage Example

```python
# Example usage of heuristic-primed training
from src.training.heuristic_primed_trainer import HeuristicPrimedTrainer
from src.agents.mappo_agent import MAPPOAgent
from src.utils.config_loader import ConfigLoader

# Load configuration
config = ConfigLoader.load_config('configs/heuristic_config.yaml')

# Initialize agent
agent = MAPPOAgent(config['agent'])

# Initialize environment
environment = TridentIslandEnvironment(config['environment'])

# Initialize heuristic-primed trainer
trainer = HeuristicPrimedTrainer(config, agent, environment)

# Run training
trainer.train(
    total_episodes=1000,
    eval_frequency=100,
    save_frequency=200
)
```

---

## 6. Performance Monitoring

### 6.1 Heuristic Compliance Metrics

```python
class HeuristicComplianceMonitor:
    """
    Monitors compliance with heuristic rules during training.
    """
    
    def __init__(self, config):
        self.compliance_metrics = {
            'doctrine_compliance': [],
            'operational_compliance': [],
            'tactical_compliance': [],
            'overall_compliance': []
        }
    
    def update_metrics(self, action, state, reward):
        """Update compliance metrics."""
        # Calculate doctrine compliance
        doctrine_score = self._calculate_doctrine_compliance(action, state)
        self.compliance_metrics['doctrine_compliance'].append(doctrine_score)
        
        # Calculate operational compliance
        operational_score = self._calculate_operational_compliance(action, state)
        self.compliance_metrics['operational_compliance'].append(operational_score)
        
        # Calculate tactical compliance
        tactical_score = self._calculate_tactical_compliance(action, state)
        self.compliance_metrics['tactical_compliance'].append(tactical_score)
        
        # Calculate overall compliance
        overall_score = np.mean([doctrine_score, operational_score, tactical_score])
        self.compliance_metrics['overall_compliance'].append(overall_score)
    
    def get_compliance_report(self):
        """Get comprehensive compliance report."""
        report = {}
        
        for metric_name, scores in self.compliance_metrics.items():
            report[metric_name] = {
                'mean': np.mean(scores),
                'std': np.std(scores),
                'min': np.min(scores),
                'max': np.max(scores),
                'trend': self._calculate_trend(scores)
            }
        
        return report
```

---

## Conclusion

This implementation guide provides the technical framework for integrating the doctrine knowledge base with the Trident Island RL system. The modular design allows for flexible configuration and easy adaptation to specific operational requirements.

**Key Benefits**:
- **Structured Knowledge Integration**: Systematic approach to encoding military knowledge
- **Flexible Configuration**: Easy to adjust weights and parameters
- **Performance Monitoring**: Comprehensive tracking of heuristic compliance
- **Scalable Architecture**: Ready for complex multi-agent scenarios

**Next Steps**:
1. Implement the reward shaping functions
2. Create the observation augmentation modules
3. Develop the guided exploration system
4. Test with the Trident Island environment
5. Optimize parameters based on performance

---

*This guide will be updated as the Trident Island environment becomes available and specific operational requirements are identified.*





