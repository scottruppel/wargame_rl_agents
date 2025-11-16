#!/usr/bin/env python3
"""
Simple Environment Exploration Script

This script explores the w4a environment to understand its structure.
"""

import sys
import traceback
from pathlib import Path

def main():
    """Main exploration function."""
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
    
    print("\n" + "="*80)
    print("EXPLORATION COMPLETE")
    print("="*80)

if __name__ == "__main__":
    main()
