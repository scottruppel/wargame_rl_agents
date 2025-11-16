#!/usr/bin/env python3
"""
Test Dict Action Space Support

This script tests the generic trainer with complex action spaces
to ensure it works with hierarchical actions for Trident Island.

Author: Trident Island RL Team
Version: 1.0
Status: Phase 0 - Generic Infrastructure
"""

import sys
import gymnasium as gym
import numpy as np
from pathlib import Path

# Add src to path
sys.path.append(str(Path(__file__).parent / 'src'))

from src.agents.random_agent import RandomAgent
from src.training.generic_trainer import GenericRLTrainer
from src.utils.config_loader import create_base_config


class DictActionAgent(RandomAgent):
    """
    Agent that works with Dict action spaces.
    """
    
    def __init__(self, action_space, observation_space):
        super().__init__(action_space, observation_space)
        self.action_space = action_space
        self.observation_space = observation_space
        print(f"DictActionAgent initialized with action space: {self.action_space}")
    
    def act(self, observation, info):
        """
        Sample action from Dict action space.
        """
        if isinstance(self.action_space, gym.spaces.Dict):
            action = {}
            for key, space in self.action_space.spaces.items():
                action[key] = space.sample()
            return action
        else:
            return self.action_space.sample()


def create_dict_action_env():
    """
    Create a simple environment with Dict action space.
    """
    class DictActionEnv(gym.Env):
        def __init__(self):
            # Observation space: 4D vector
            self.observation_space = gym.spaces.Box(
                low=-np.inf, high=np.inf, shape=(4,), dtype=np.float32
            )
            
            # Action space: Dict with multiple action components
            self.action_space = gym.spaces.Dict({
                'movement': gym.spaces.Discrete(4),  # 4 movement directions
                'attack': gym.spaces.Discrete(3),    # 3 attack types
                'defense': gym.spaces.Discrete(2),   # 2 defense modes
                'communication': gym.spaces.Box(
                    low=0, high=1, shape=(2,), dtype=np.float32
                )  # 2D communication vector
            })
            
            self.step_count = 0
            self.max_steps = 50
        
        def reset(self, seed=None, options=None):
            self.step_count = 0
            obs = self.observation_space.sample()
            return obs, {}
        
        def step(self, action):
            self.step_count += 1
            
            # Validate action structure
            assert isinstance(action, dict)
            assert 'movement' in action
            assert 'attack' in action
            assert 'defense' in action
            assert 'communication' in action
            
            # Simple reward based on action diversity
            reward = 0.0
            if action['movement'] > 0:
                reward += 0.1
            if action['attack'] > 0:
                reward += 0.1
            if action['defense'] > 0:
                reward += 0.1
            if np.sum(action['communication']) > 0:
                reward += 0.1
            
            # Add some randomness
            reward += np.random.normal(0, 0.05)
            
            # Terminate after max steps
            done = self.step_count >= self.max_steps
            
            obs = self.observation_space.sample()
            info = {'step': self.step_count}
            
            return obs, reward, done, False, info
        
        def render(self, mode='human'):
            pass
        
        def close(self):
            pass
    
    return DictActionEnv()


def test_dict_action_training():
    """Test training with Dict action space."""
    print("Testing Dict Action Space Support...")
    
    # Create environment with Dict action space
    env = create_dict_action_env()
    print(f"Environment created with action space: {env.action_space}")
    
    # Create agent for Dict actions
    agent = DictActionAgent(env.action_space, env.observation_space)
    
    # Create configuration
    config = create_base_config()
    config['training']['total_timesteps'] = 200
    config['training']['update_frequency'] = 20
    config['logging']['log_interval'] = 5
    config['logging']['save_interval'] = 10
    config['logging']['eval_interval'] = 5
    config['logging']['log_dir'] = 'test_dict_logs'
    config['device']['use_gpu'] = False
    
    # Create trainer
    trainer = GenericRLTrainer(env, agent, config)
    
    # Test single episode
    print("\nTesting single episode...")
    episode_reward, episode_length = trainer.run_episode()
    print(f"Episode reward: {episode_reward:.2f}, Length: {episode_length}")
    
    # Test evaluation
    print("\nTesting evaluation...")
    eval_reward = trainer.evaluate(num_episodes=3)
    print(f"Evaluation reward: {eval_reward:.2f}")
    
    # Test short training
    print("\nTesting short training...")
    results = trainer.train()
    print(f"Training results: {results}")
    
    # Test training stats
    stats = trainer.get_training_stats()
    print(f"Training stats: {stats}")
    
    # Cleanup
    trainer.close()
    env.close()
    
    print("\n✓ Dict Action Space test completed successfully!")
    return True


def test_hierarchical_actions():
    """Test hierarchical action structure similar to Trident Island."""
    print("\nTesting Hierarchical Action Structure...")
    
    class HierarchicalActionEnv(gym.Env):
        def __init__(self):
            # Observation space: Global state + agent observations
            self.observation_space = gym.spaces.Box(
                low=-np.inf, high=np.inf, shape=(10,), dtype=np.float32
            )
            
            # Hierarchical action space (similar to Trident Island)
            self.action_space = gym.spaces.Dict({
                'regime_detection': gym.spaces.Discrete(5),  # 5 possible regimes
                'tactical_commands': gym.spaces.Dict({
                    'unit_1': gym.spaces.Dict({
                        'movement': gym.spaces.Discrete(8),  # 8 movement directions
                        'weapon': gym.spaces.Discrete(4),   # 4 weapon types
                        'target': gym.spaces.Discrete(10)   # 10 possible targets
                    }),
                    'unit_2': gym.spaces.Dict({
                        'movement': gym.spaces.Discrete(8),
                        'weapon': gym.spaces.Discrete(4),
                        'target': gym.spaces.Discrete(10)
                    })
                }),
                'strategic_decision': gym.spaces.Box(
                    low=0, high=1, shape=(3,), dtype=np.float32
                )  # 3D strategic vector
            })
            
            self.step_count = 0
            self.max_steps = 30
        
        def reset(self, seed=None, options=None):
            self.step_count = 0
            obs = self.observation_space.sample()
            return obs, {}
        
        def step(self, action):
            self.step_count += 1
            
            # Validate hierarchical action structure
            assert isinstance(action, dict)
            assert 'regime_detection' in action
            assert 'tactical_commands' in action
            assert 'strategic_decision' in action
            
            # Validate tactical commands
            tactical = action['tactical_commands']
            assert 'unit_1' in tactical
            assert 'unit_2' in tactical
            
            for unit in ['unit_1', 'unit_2']:
                unit_actions = tactical[unit]
                assert 'movement' in unit_actions
                assert 'weapon' in unit_actions
                assert 'target' in unit_actions
            
            # Calculate reward based on action complexity
            reward = 0.0
            
            # Regime detection reward
            if action['regime_detection'] > 0:
                reward += 0.2
            
            # Tactical coordination reward
            unit1_movement = tactical['unit_1']['movement']
            unit2_movement = tactical['unit_2']['movement']
            if unit1_movement != unit2_movement:  # Different movements = coordination
                reward += 0.3
            
            # Strategic decision reward
            if np.sum(action['strategic_decision']) > 0:
                reward += 0.1
            
            # Add randomness
            reward += np.random.normal(0, 0.1)
            
            # Terminate after max steps
            done = self.step_count >= self.max_steps
            
            obs = self.observation_space.sample()
            info = {
                'step': self.step_count,
                'regime': action['regime_detection'],
                'coordination': abs(unit1_movement - unit2_movement)
            }
            
            return obs, reward, done, False, info
        
        def render(self, mode='human'):
            pass
        
        def close(self):
            pass
    
    # Create environment
    env = HierarchicalActionEnv()
    print(f"Hierarchical environment created with action space: {env.action_space}")
    
    # Create agent
    agent = DictActionAgent(env.action_space, env.observation_space)
    
    # Test single episode
    print("\nTesting hierarchical episode...")
    obs, info = env.reset()
    action = agent.act(obs, info)
    print(f"Action structure: {action}")
    print(f"Regime detection: {action['regime_detection']}")
    print(f"Tactical commands: {action['tactical_commands']}")
    print(f"Strategic decision: {action['strategic_decision']}")
    
    # Run episode
    episode_reward = 0.0
    step_count = 0
    done = False
    
    while not done:
        action = agent.act(obs, info)
        obs, reward, done, truncated, info = env.step(action)
        episode_reward += reward
        step_count += 1
    
    print(f"Hierarchical episode completed: reward={episode_reward:.2f}, steps={step_count}")
    
    # Cleanup
    env.close()
    
    print("✓ Hierarchical Action Structure test completed successfully!")
    return True


def main():
    """Run Dict action space tests."""
    print("="*80)
    print("TRIDENT ISLAND RL AGENT - DICT ACTION SPACE TEST")
    print("="*80)
    
    try:
        # Test basic Dict action space
        test_dict_action_training()
        
        # Test hierarchical actions
        test_hierarchical_actions()
        
        print("\n" + "="*80)
        print("✓ ALL DICT ACTION SPACE TESTS PASSED!")
        print("Generic trainer works with complex action spaces.")
        print("Ready for Trident Island environment integration!")
        print("="*80)
        
        return 0
        
    except Exception as e:
        print(f"❌ Dict Action Space test failed: {e}")
        import traceback
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    sys.exit(main())
