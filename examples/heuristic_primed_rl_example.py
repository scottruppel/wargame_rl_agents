"""
Heuristic-Primed RL Example

This example demonstrates how to use the doctrine knowledge base
to implement heuristic-primed RL for the Trident Island wargame.

Author: Trident Island RL Team
Version: 1.0
Status: Phase 0 - Generic Infrastructure
"""

import sys
import os
import numpy as np
import torch
from pathlib import Path

# Add src to path
sys.path.append(str(Path(__file__).parent.parent / 'src'))

from utils.config_loader import ConfigLoader
from training.generic_trainer import GenericRLTrainer
from agents.random_agent import RandomAgent


class MockTridentIslandEnvironment:
    """
    Mock environment that simulates Trident Island wargame scenarios.
    This will be replaced with the actual environment when available.
    """
    
    def __init__(self, config):
        self.config = config
        self.max_episode_steps = config.get('max_episode_steps', 100)
        self.current_step = 0
        self.done = False
        
        # Simulate game state
        self.assets = {
            'awacs': {'health': 100, 'position': [0, 0], 'protected': True},
            'tanker': {'health': 100, 'position': [10, 10], 'protected': True},
            'command_center': {'health': 100, 'position': [20, 20], 'protected': True},
            'strike_assets': [{'health': 100, 'position': [i*5, i*5], 'protected': True} for i in range(3)],
            'fighters': [{'health': 100, 'position': [i*3, i*3], 'protected': True} for i in range(4)]
        }
        
        self.enemy_assets = {
            'air_defense': [{'position': [50, 50], 'active': True} for _ in range(2)],
            'fighters': [{'position': [60, 60], 'active': True} for _ in range(3)],
            'command_center': {'position': [70, 70], 'active': True}
        }
        
        self.mission_objectives = {
            'primary': 'destroy_enemy_command_center',
            'secondary': 'protect_friendly_assets',
            'tertiary': 'maintain_air_superiority'
        }
        
        self.current_objective_progress = 0.0
    
    def reset(self):
        """Reset environment to initial state."""
        self.current_step = 0
        self.done = False
        self.current_objective_progress = 0.0
        
        # Reset asset health
        for asset_type, assets in self.assets.items():
            if isinstance(assets, list):
                for asset in assets:
                    asset['health'] = 100
                    asset['protected'] = True
            else:
                assets['health'] = 100
                assets['protected'] = True
        
        return self._get_observation()
    
    def step(self, action):
        """Execute action and return next state, reward, done, info."""
        self.current_step += 1
        
        # Simulate action execution
        reward = self._execute_action(action)
        
        # Update game state
        self._update_game_state()
        
        # Check termination conditions
        self.done = self._check_termination()
        
        # Get next observation
        next_obs = self._get_observation()
        
        # Create info dictionary
        info = {
            'step': self.current_step,
            'assets_status': self._get_assets_status(),
            'objective_progress': self.current_objective_progress,
            'enemy_status': self._get_enemy_status()
        }
        
        return next_obs, reward, self.done, info
    
    def _execute_action(self, action):
        """Execute action and return reward."""
        reward = 0.0
        
        # Simulate different action types
        if action == 0:  # Protect assets
            reward += self._protect_assets()
        elif action == 1:  # Attack enemy
            reward += self._attack_enemy()
        elif action == 2:  # Advance objective
            reward += self._advance_objective()
        elif action == 3:  # Coordinate with team
            reward += self._coordinate_team()
        elif action == 4:  # Maintain position
            reward += self._maintain_position()
        
        return reward
    
    def _protect_assets(self):
        """Protect friendly assets."""
        reward = 0.0
        
        # Check if assets are being protected
        for asset_type, assets in self.assets.items():
            if isinstance(assets, list):
                for asset in assets:
                    if asset['protected']:
                        reward += 10  # Base protection reward
                        if asset_type == 'awacs':
                            reward += 50  # Extra reward for protecting AWACS
                        elif asset_type == 'tanker':
                            reward += 40  # Extra reward for protecting tanker
            else:
                if assets['protected']:
                    reward += 10
                    if asset_type == 'awacs':
                        reward += 50
                    elif asset_type == 'tanker':
                        reward += 40
        
        return reward
    
    def _attack_enemy(self):
        """Attack enemy assets."""
        reward = 0.0
        
        # Simulate attack on enemy assets
        for asset_type, assets in self.enemy_assets.items():
            if isinstance(assets, list):
                for asset in assets:
                    if asset['active']:
                        # Simulate damage
                        asset['active'] = False
                        reward += 20  # Base attack reward
                        if asset_type == 'air_defense':
                            reward += 30  # Extra reward for SEAD
                        elif asset_type == 'fighters':
                            reward += 25  # Extra reward for air superiority
            else:
                if assets['active']:
                    assets['active'] = False
                    reward += 30  # High reward for destroying command center
        
        return reward
    
    def _advance_objective(self):
        """Advance toward mission objective."""
        reward = 0.0
        
        # Simulate objective advancement
        self.current_objective_progress += np.random.uniform(0.1, 0.3)
        reward += self.current_objective_progress * 100
        
        return reward
    
    def _coordinate_team(self):
        """Coordinate with team members."""
        reward = 0.0
        
        # Simulate coordination benefits
        coordination_bonus = np.random.uniform(0.1, 0.5)
        reward += coordination_bonus * 50
        
        return reward
    
    def _maintain_position(self):
        """Maintain current position."""
        reward = 0.0
        
        # Small reward for maintaining position
        reward += 5
        
        return reward
    
    def _update_game_state(self):
        """Update game state based on current conditions."""
        # Simulate enemy actions
        if np.random.random() < 0.1:  # 10% chance of enemy attack
            self._simulate_enemy_attack()
        
        # Simulate asset degradation
        if np.random.random() < 0.05:  # 5% chance of asset damage
            self._simulate_asset_damage()
    
    def _simulate_enemy_attack(self):
        """Simulate enemy attack on friendly assets."""
        # Randomly damage an asset
        asset_types = list(self.assets.keys())
        asset_type = np.random.choice(asset_types)
        
        if isinstance(self.assets[asset_type], list):
            if self.assets[asset_type]:
                asset = np.random.choice(self.assets[asset_type])
                asset['health'] -= np.random.randint(10, 30)
                if asset['health'] <= 0:
                    asset['protected'] = False
        else:
            self.assets[asset_type]['health'] -= np.random.randint(10, 30)
            if self.assets[asset_type]['health'] <= 0:
                self.assets[asset_type]['protected'] = False
    
    def _simulate_asset_damage(self):
        """Simulate random asset damage."""
        # Randomly damage an asset
        asset_types = list(self.assets.keys())
        asset_type = np.random.choice(asset_types)
        
        if isinstance(self.assets[asset_type], list):
            if self.assets[asset_type]:
                asset = np.random.choice(self.assets[asset_type])
                asset['health'] -= np.random.randint(5, 15)
        else:
            self.assets[asset_type]['health'] -= np.random.randint(5, 15)
    
    def _check_termination(self):
        """Check if episode should terminate."""
        # Terminate if max steps reached
        if self.current_step >= self.max_episode_steps:
            return True
        
        # Terminate if all critical assets are destroyed
        critical_assets_destroyed = 0
        for asset_type in ['awacs', 'tanker', 'command_center']:
            if self.assets[asset_type]['health'] <= 0:
                critical_assets_destroyed += 1
        
        if critical_assets_destroyed >= 2:
            return True
        
        # Terminate if objective is completed
        if self.current_objective_progress >= 1.0:
            return True
        
        return False
    
    def _get_observation(self):
        """Get current observation."""
        # Create observation vector
        obs = []
        
        # Asset health
        for asset_type, assets in self.assets.items():
            if isinstance(assets, list):
                for asset in assets:
                    obs.extend([asset['health'], 1.0 if asset['protected'] else 0.0])
            else:
                obs.extend([assets['health'], 1.0 if assets['protected'] else 0.0])
        
        # Enemy status
        for asset_type, assets in self.enemy_assets.items():
            if isinstance(assets, list):
                for asset in assets:
                    obs.append(1.0 if asset['active'] else 0.0)
            else:
                obs.append(1.0 if assets['active'] else 0.0)
        
        # Objective progress
        obs.append(self.current_objective_progress)
        
        # Step information
        obs.append(self.current_step / self.max_episode_steps)
        
        return np.array(obs, dtype=np.float32)
    
    def _get_assets_status(self):
        """Get current assets status."""
        status = {}
        for asset_type, assets in self.assets.items():
            if isinstance(assets, list):
                status[asset_type] = [{'health': asset['health'], 'protected': asset['protected']} for asset in assets]
            else:
                status[asset_type] = {'health': assets['health'], 'protected': assets['protected']}
        return status
    
    def _get_enemy_status(self):
        """Get current enemy status."""
        status = {}
        for asset_type, assets in self.enemy_assets.items():
            if isinstance(assets, list):
                status[asset_type] = [{'active': asset['active']} for asset in assets]
            else:
                status[asset_type] = {'active': assets['active']}
        return status


class HeuristicRewardShaper:
    """
    Implements reward shaping based on doctrine knowledge base.
    """
    
    def __init__(self, config):
        self.config = config
        self.asset_priorities = {
            'awacs': {'priority': 10, 'protection_reward': 100, 'loss_penalty': -1000},
            'tanker': {'priority': 9, 'protection_reward': 80, 'loss_penalty': -800},
            'command_center': {'priority': 8, 'protection_reward': 60, 'loss_penalty': -600},
            'strike_assets': {'priority': 7, 'protection_reward': 40, 'loss_penalty': -400},
            'fighters': {'priority': 6, 'protection_reward': 20, 'loss_penalty': -200}
        }
        
        self.doctrine_weights = {
            'mass': 0.8,
            'objective': 1.0,
            'offensive': 0.9,
            'security': 1.0,
            'economy_of_force': 0.6,
            'maneuver': 0.8,
            'unity_of_command': 1.0,
            'surprise': 0.7
        }
    
    def calculate_reward(self, action, state, next_state, original_reward):
        """Calculate shaped reward based on heuristics."""
        shaped_reward = original_reward
        
        # Add doctrine compliance reward
        doctrine_reward = self._calculate_doctrine_reward(action, state, next_state)
        shaped_reward += doctrine_reward
        
        # Add asset protection reward
        asset_reward = self._calculate_asset_protection_reward(action, state, next_state)
        shaped_reward += asset_reward
        
        # Add objective advancement reward
        objective_reward = self._calculate_objective_reward(action, state, next_state)
        shaped_reward += objective_reward
        
        return shaped_reward
    
    def _calculate_doctrine_reward(self, action, state, next_state):
        """Calculate reward based on doctrine principles."""
        reward = 0.0
        
        # Mass principle: concentrate forces
        if self._evaluates_mass_principle(action, state):
            reward += self.doctrine_weights['mass'] * 50
        
        # Objective principle: advance toward objective
        if self._evaluates_objective_principle(action, state):
            reward += self.doctrine_weights['objective'] * 100
        
        # Offensive principle: maintain initiative
        if self._evaluates_offensive_principle(action, state):
            reward += self.doctrine_weights['offensive'] * 75
        
        # Security principle: protect assets
        if self._evaluates_security_principle(action, state):
            reward += self.doctrine_weights['security'] * 80
        
        return reward
    
    def _calculate_asset_protection_reward(self, action, state, next_state):
        """Calculate reward for asset protection."""
        reward = 0.0
        
        # Check if action protects critical assets
        if action == 0:  # Protect assets action
            for asset_type, config in self.asset_priorities.items():
                if self._protects_asset_type(action, state, asset_type):
                    reward += config['protection_reward']
        
        return reward
    
    def _calculate_objective_reward(self, action, state, next_state):
        """Calculate reward for objective advancement."""
        reward = 0.0
        
        # Check if action advances objective
        if action == 2:  # Advance objective action
            reward += 150  # High reward for objective advancement
        
        return reward
    
    def _evaluates_mass_principle(self, action, state):
        """Check if action follows mass principle."""
        # Simulate force concentration check
        return action in [0, 3]  # Protect assets or coordinate team
    
    def _evaluates_objective_principle(self, action, state):
        """Check if action advances objective."""
        return action == 2  # Advance objective action
    
    def _evaluates_offensive_principle(self, action, state):
        """Check if action maintains initiative."""
        return action == 1  # Attack enemy action
    
    def _evaluates_security_principle(self, action, state):
        """Check if action protects assets."""
        return action == 0  # Protect assets action
    
    def _protects_asset_type(self, action, state, asset_type):
        """Check if action protects specific asset type."""
        return action == 0  # Protect assets action


class HeuristicPrimedTrainer(GenericRLTrainer):
    """
    Extends GenericRLTrainer with heuristic priming capabilities.
    """
    
    def __init__(self, config, agent, environment):
        super().__init__(environment, agent, config)
        
        # Initialize heuristic components
        self.reward_shaper = HeuristicRewardShaper(config.get('heuristic', {}))
        self.use_heuristic_priming = config.get('heuristic', {}).get('enabled', True)
        
        # Heuristic statistics
        self.heuristic_stats = {
            'doctrine_compliance': [],
            'asset_protection': [],
            'objective_advancement': []
        }
    
    def run_episode(self, episode):
        """Run episode with heuristic priming."""
        state = self.env.reset()
        episode_reward = 0.0
        episode_length = 0
        
        while not self.env.done:
            # Get action from agent
            action = self.agent.act(state, {})
            
            # Execute action
            next_state, reward, done, info = self.env.step(action)
            
            # Apply heuristic reward shaping
            if self.use_heuristic_priming:
                shaped_reward = self.reward_shaper.calculate_reward(
                    action, state, next_state, reward
                )
                
                # Update heuristic statistics
                self._update_heuristic_stats(action, state, next_state)
            else:
                shaped_reward = reward
            
            # Store experience
            self.agent.collect_experience(state, action, shaped_reward, next_state, done, info)
            
            # Update state
            state = next_state
            episode_reward += shaped_reward
            episode_length += 1
        
        return episode_reward, episode_length
    
    def _update_heuristic_stats(self, action, state, next_state):
        """Update heuristic compliance statistics."""
        # Doctrine compliance
        doctrine_score = self._calculate_doctrine_compliance(action, state)
        self.heuristic_stats['doctrine_compliance'].append(doctrine_score)
        
        # Asset protection
        asset_protection = self._calculate_asset_protection(action, state)
        self.heuristic_stats['asset_protection'].append(asset_protection)
        
        # Objective advancement
        objective_advancement = self._calculate_objective_advancement(action, state)
        self.heuristic_stats['objective_advancement'].append(objective_advancement)
    
    def _calculate_doctrine_compliance(self, action, state):
        """Calculate doctrine compliance score."""
        # Simulate doctrine compliance calculation
        compliance_score = 0.0
        
        if action == 0:  # Protect assets
            compliance_score += 0.8  # Security principle
        if action == 1:  # Attack enemy
            compliance_score += 0.9  # Offensive principle
        if action == 2:  # Advance objective
            compliance_score += 1.0  # Objective principle
        if action == 3:  # Coordinate team
            compliance_score += 0.7  # Unity of command principle
        
        return compliance_score
    
    def _calculate_asset_protection(self, action, state):
        """Calculate asset protection score."""
        if action == 0:  # Protect assets action
            return 1.0
        return 0.0
    
    def _calculate_objective_advancement(self, action, state):
        """Calculate objective advancement score."""
        if action == 2:  # Advance objective action
            return 1.0
        return 0.0
    
    def get_heuristic_report(self):
        """Get heuristic compliance report."""
        report = {}
        
        for metric_name, scores in self.heuristic_stats.items():
            if scores:
                report[metric_name] = {
                    'mean': np.mean(scores),
                    'std': np.std(scores),
                    'min': np.min(scores),
                    'max': np.max(scores),
                    'count': len(scores)
                }
            else:
                report[metric_name] = {
                    'mean': 0.0,
                    'std': 0.0,
                    'min': 0.0,
                    'max': 0.0,
                    'count': 0
                }
        
        return report


def run_heuristic_primed_example():
    """Run heuristic-primed RL example."""
    print("=" * 80)
    print("TRIDENT ISLAND RL AGENT - HEURISTIC-PRIMED RL EXAMPLE")
    print("=" * 80)
    
    # Configuration
    config = {
        'environment': {
            'name': 'MockTridentIsland',
            'max_episode_steps': 50
        },
        'agent': {
            'type': 'random',
            'action_space_size': 5
        },
        'training': {
            'total_episodes': 10,
            'eval_frequency': 5
        },
        'heuristic': {
            'enabled': True,
            'doctrine_weights': {
                'mass': 0.8,
                'objective': 1.0,
                'offensive': 0.9,
                'security': 1.0
            },
            'asset_priorities': {
                'awacs': {'priority': 10, 'protection_reward': 100, 'loss_penalty': -1000},
                'tanker': {'priority': 9, 'protection_reward': 80, 'loss_penalty': -800},
                'command_center': {'priority': 8, 'protection_reward': 60, 'loss_penalty': -600}
            }
        }
    }
    
    # Initialize environment
    environment = MockTridentIslandEnvironment(config['environment'])
    print("✓ Mock Trident Island environment initialized")
    
    # Initialize agent
    import gymnasium as gym
    observation_space = environment.reset().shape[0]  # Get observation space size
    action_space_size = config['agent']['action_space_size']
    action_space = gym.spaces.Discrete(action_space_size)
    agent = RandomAgent(action_space, observation_space)
    print("✓ Random agent initialized")
    
    # Initialize heuristic-primed trainer
    trainer = HeuristicPrimedTrainer(config, agent, environment)
    print("✓ Heuristic-primed trainer initialized")
    
    # Run training episodes
    print("\n🚀 Starting heuristic-primed training...")
    
    for episode in range(config['training']['total_episodes']):
        episode_reward, episode_length = trainer.run_episode(episode)
        
        print(f"Episode {episode + 1}: Reward = {episode_reward:.2f}, Length = {episode_length}")
        
        # Show heuristic compliance every 5 episodes
        if (episode + 1) % 5 == 0:
            heuristic_report = trainer.get_heuristic_report()
            print(f"  Heuristic Compliance:")
            for metric, stats in heuristic_report.items():
                print(f"    {metric}: {stats['mean']:.3f} ± {stats['std']:.3f}")
    
    # Final heuristic report
    print("\n📊 Final Heuristic Compliance Report:")
    final_report = trainer.get_heuristic_report()
    
    for metric, stats in final_report.items():
        print(f"  {metric}:")
        print(f"    Mean: {stats['mean']:.3f}")
        print(f"    Std:  {stats['std']:.3f}")
        print(f"    Min:  {stats['min']:.3f}")
        print(f"    Max:  {stats['max']:.3f}")
        print(f"    Count: {stats['count']}")
        print()
    
    print("=" * 80)
    print("✓ HEURISTIC-PRIMED RL EXAMPLE COMPLETED!")
    print("The system successfully demonstrated:")
    print("  - Doctrine compliance monitoring")
    print("  - Asset protection prioritization")
    print("  - Objective advancement tracking")
    print("  - Heuristic reward shaping")
    print("=" * 80)


if __name__ == "__main__":
    try:
        run_heuristic_primed_example()
    except Exception as e:
        print(f"\n❌ Example failed with error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
