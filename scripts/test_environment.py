#!/usr/bin/env python3
"""
Test Trident Island Environment

This script tests the w4a environment with proper path setup.
"""

import sys
import os
from pathlib import Path

# Add the w4a directory to Python path
w4a_path = Path(__file__).parent.parent / 'w4a'
sys.path.insert(0, str(w4a_path))

# Add SimulationInterface to path
simulation_interface_path = w4a_path / 'SimulationInterface'
sys.path.insert(0, str(simulation_interface_path))

def main():
    """Test the environment."""
    print("="*80)
    print("TRIDENT ISLAND ENVIRONMENT TEST")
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
            print("✅ Environment test completed successfully!")
            
        except Exception as e:
            print(f"❌ Environment creation failed: {e}")
            import traceback
            traceback.print_exc()
            
    except ImportError as e:
        print(f"❌ Failed to import w4a: {e}")
        import traceback
        traceback.print_exc()
    
    print("\n" + "="*80)
    print("TEST COMPLETE")
    print("="*80)

if __name__ == "__main__":
    main()
