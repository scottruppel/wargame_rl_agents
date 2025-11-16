#!/usr/bin/env python3
"""
Environment Exploration Script for Trident Island

This script explores the w4a environment to understand its structure,
observation/action spaces, and game mechanics.

Author: Trident Island RL Team
Version: 1.0
Status: Environment Integration
"""

import sys
import os
import traceback
import numpy as np
from pathlib import Path

# Add src to path
sys.path.append(str(Path(__file__).parent.parent / 'src'))

def explore_environment():
    """Explore the w4a environment structure."""
    print("="*80)
    print("TRIDENT ISLAND ENVIRONMENT EXPLORATION")
    print("="*80)
    
    try:
        # Try to import w4a
        print("Attempting to import w4a...")
        import w4a
        print("✅ w4a imported successfully!")
        
        # Explore available modules
        print(f"\nAvailable w4a modules: {dir(w4a)}")
        
        # Try to create environment
        print("\nAttempting to create environment...")
        try:
            env = w4a.make()
            print("✅ Environment created successfully!")
            
            # Explore environment properties
            print(f"\nEnvironment type: {type(env)}")
            print(f"Environment observation space: {env.observation_space}")
            print(f"Environment action space: {env.action_space}")
            
            # Test reset
            print("\nTesting environment reset...")
            obs, info = env.reset()
            print(f"Initial observation shape: {obs.shape if hasattr(obs, 'shape') else type(obs)}")
            print(f"Initial info keys: {list(info.keys()) if isinstance(info, dict) else 'Not a dict'}")
            
            # Test step
            print("\nTesting environment step...")
            action = env.action_space.sample()
            print(f"Sample action: {action}")
            
            obs, reward, terminated, truncated, info = env.step(action)
            print(f"Step result - Reward: {reward}, Terminated: {terminated}, Truncated: {truncated}")
            print(f"Next observation shape: {obs.shape if hasattr(obs, 'shape') else type(obs)}")
            
            env.close()
            print("✅ Environment exploration completed successfully!")
            
        except Exception as e:
            print(f"❌ Environment creation failed: {e}")
            traceback.print_exc()
            
    except ImportError as e:
        print(f"❌ Failed to import w4a: {e}")
        print("\nTrying alternative import methods...")
        
        # Try importing specific modules
        try:
            import w4a.envs
            print("✅ w4a.envs imported successfully!")
        except Exception as e2:
            print(f"❌ w4a.envs import failed: {e2}")
        
        try:
            import w4a.actions
            print("✅ w4a.actions imported successfully!")
        except Exception as e2:
            print(f"❌ w4a.actions import failed: {e2}")
        
        try:
            import w4a.constants
            print("✅ w4a.constants imported successfully!")
        except Exception as e2:
            print(f"❌ w4a.constants import failed: {e2}")

def explore_environment_structure():
    """Explore the environment file structure."""
    print("\n" + "="*80)
    print("ENVIRONMENT FILE STRUCTURE EXPLORATION")
    print("="*80)
    
    try:
        import w4a
        w4a_path = Path(w4a.__file__).parent
        print(f"w4a package location: {w4a_path}")
        
        # List all files in the package
        print("\nPackage contents:")
        for item in w4a_path.rglob("*"):
            if item.is_file():
                rel_path = item.relative_to(w4a_path)
                print(f"  {rel_path}")
        
        # Check for specific important files
        important_files = [
            "envs/trident_multiagent_env.py",
            "envs/actions.py", 
            "envs/constants.py",
            "envs/__init__.py",
            "__init__.py"
        ]
        
        print(f"\nChecking for important files:")
        for file_path in important_files:
            full_path = w4a_path / file_path
            if full_path.exists():
                print(f"  ✅ {file_path}")
                # Try to read and analyze the file
                try:
                    with open(full_path, 'r') as f:
                        content = f.read()
                        lines = content.split('\n')
                        print(f"    Lines: {len(lines)}")
                        
                        # Look for key classes and functions
                        key_terms = ['class', 'def', 'observation_space', 'action_space', 'reset', 'step']
                        for term in key_terms:
                            count = content.count(term)
                            if count > 0:
                                print(f"    {term}: {count} occurrences")
                except Exception as e:
                    print(f"    ❌ Error reading file: {e}")
                                
            else:
                print(f"  ❌ {file_path}")
                
    except Exception as e:
        print(f"❌ Structure exploration failed: {e}")
        traceback.print_exc()

def create_environment_adapter():
    """Create an environment adapter for our training framework."""
    print("\n" + "="*80)
    print("CREATING ENVIRONMENT ADAPTER")
    print("="*80)
    
    adapter_code = '''
"""
Trident Island Environment Adapter

This adapter wraps the w4a environment to work with our training framework.
"""

import gymnasium as gym
import numpy as np
from typing import Dict, Any, Tuple, Optional
import logging

class TridentIslandAdapter(gym.Wrapper):
    """
    Adapter for Trident Island environment.
    
    This wrapper:
    1. Handles environment creation and configuration
    2. Processes observations into our expected format
    3. Applies reward shaping based on victory conditions
    4. Enforces action masking
    5. Provides additional monitoring info
    """
    
    def __init__(self, config: Dict[str, Any]):
        """
        Initialize the adapter.
        
        Args:
            config: Configuration dictionary
        """
        # Try to create the environment
        try:
            import w4a
            self.base_env = w4a.make()
        except Exception as e:
            raise RuntimeError(f"Failed to create w4a environment: {e}")
        
        super().__init__(self.base_env)
        
        self.config = config
        self.logger = logging.getLogger(__name__)
        
        # Environment properties
        self.episode_count = 0
        self.timestep_count = 0
        self.episode_reward = 0.0
        
        # Reward shaping
        self.reward_shaping = config.get('reward_shaping', {})
        self.enabled = self.reward_shaping.get('enabled', True)
        
        self.logger.info("TridentIslandAdapter initialized")
    
    def reset(self, **kwargs) -> Tuple[np.ndarray, Dict[str, Any]]:
        """Reset the environment and return initial observation."""
        obs, info = self.env.reset(**kwargs)
        
        # Process observation
        processed_obs = self._process_observation(obs)
        
        # Reset episode tracking
        self.episode_count += 1
        self.timestep_count = 0
        self.episode_reward = 0.0
        
        # Add processed observation to info
        info['processed_obs'] = processed_obs
        info['episode_count'] = self.episode_count
        
        return obs, info
    
    def step(self, action) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        """Take a step in the environment."""
        # Validate action if needed
        action = self._validate_action(action)
        
        # Take step
        obs, reward, terminated, truncated, info = self.env.step(action)
        
        # Process observation
        processed_obs = self._process_observation(obs)
        info['processed_obs'] = processed_obs
        
        # Apply reward shaping
        if self.enabled:
            shaped_reward = self._shape_reward(reward, obs, info)
            info['raw_reward'] = reward
            info['shaped_reward'] = shaped_reward
            total_reward = reward + shaped_reward
        else:
            total_reward = reward
        
        # Update tracking
        self.timestep_count += 1
        self.episode_reward += total_reward
        
        # Add episode info
        info['episode_reward'] = self.episode_reward
        info['timestep_count'] = self.timestep_count
        
        return obs, total_reward, terminated, truncated, info
    
    def _process_observation(self, obs: np.ndarray) -> Dict[str, np.ndarray]:
        """Process raw observation into structured format."""
        # This will be implemented based on actual environment structure
        return {
            'raw_obs': obs,
            'processed': True
        }
    
    def _validate_action(self, action) -> Any:
        """Validate and potentially fix action."""
        # This will be implemented based on actual action space
        return action
    
    def _shape_reward(self, reward: float, obs: np.ndarray, info: Dict[str, Any]) -> float:
        """Apply reward shaping based on victory conditions."""
        # This will be implemented based on game mechanics
        return 0.0
    
    def get_environment_info(self) -> Dict[str, Any]:
        """Get information about the environment."""
        return {
            'env_type': 'TridentIsland',
            'episode_count': self.episode_count,
            'timestep_count': self.timestep_count,
            'observation_space': str(self.observation_space),
            'action_space': str(self.action_space)
        }
'''
    
    # Save the adapter
    adapter_path = Path(__file__).parent.parent / 'src' / 'envs' / 'trident_adapter.py'
    adapter_path.parent.mkdir(exist_ok=True)
    
    with open(adapter_path, 'w') as f:
        f.write(adapter_code)
    
    print(f"✅ Environment adapter created at: {adapter_path}")

def main():
    """Main exploration function."""
    print("Starting Trident Island Environment Exploration...")
    
    # Explore environment
    explore_environment()
    
    # Explore structure
    explore_environment_structure()
    
    # Create adapter
    create_environment_adapter()
    
    print("\n" + "="*80)
    print("EXPLORATION COMPLETE")
    print("="*80)
    print("Next steps:")
    print("1. Fix any import issues with w4a")
    print("2. Understand the environment structure")
    print("3. Create proper environment adapter")
    print("4. Test integration with training framework")
    print("5. Begin agent adaptation")

if __name__ == "__main__":
    main()
