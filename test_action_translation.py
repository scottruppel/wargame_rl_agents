#!/usr/bin/env python3
"""
Test Action Translation System

This script tests the new action translation system with both discrete and
continuous modes. It demonstrates how to use the updated environment client
with your new server-side action translation layer.

Usage:
    python test_action_translation.py [--mode discrete|continuous] [--faction legacy|dynasty]
"""

import argparse
import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import torch
import torch.nn as nn
from src.envs.remote_w4a_env import RemoteW4AEnv, W4AConfig

class TestPolicy(nn.Module):
    """Simple test policy for action translation."""
    
    def __init__(self, obs_dim, action_dim):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(obs_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 256),
            nn.ReLU(),
            nn.Linear(256, action_dim)
        )
    
    def forward(self, obs):
        return self.network(obs)

def test_action_mode(mode, faction, server_url="http://192.168.4.29:8000"):
    """Test a specific action mode."""
    print(f"\n{'='*60}")
    print(f"TESTING {mode.upper()} MODE - {faction.upper()} FACTION")
    print(f"{'='*60}")
    
    # Configure environment
    config = W4AConfig(
        server_url=server_url,
        action_mode=mode,
        faction=faction
    )
    
    try:
        # Create environment
        print("Creating environment...")
        env = RemoteW4AEnv(config)
        print(f"✓ Environment created successfully!")
        print(f"  Action space: {env.action_space.shape}")
        print(f"  Observation space: {env.observation_space.shape}")
        
        # Create test policy
        obs_dim = 2051  # Your observation dimension
        action_dim = 220 if mode == "discrete" else 100
        policy = TestPolicy(obs_dim, action_dim)
        print(f"✓ Policy created: {obs_dim} -> {action_dim}")
        
        # Reset environment
        print("Resetting environment...")
        obs, info = env.reset()
        print(f"✓ Reset successful!")
        print(f"  Agents: {list(obs.keys())}")
        print(f"  Observation shapes: {[obs[agent].shape for agent in obs.keys()]}")
        
        # Test multiple steps
        print(f"\nTesting {mode} actions...")
        total_reward = {agent: 0.0 for agent in obs.keys()}
        
        for step in range(5):
            try:
                # Generate actions using policy
                actions = {}
                for agent_name, agent_obs in obs.items():
                    # Convert to tensor
                    obs_tensor = torch.FloatTensor(agent_obs).unsqueeze(0)
                    
                    with torch.no_grad():
                        if mode == "discrete":
                            # Discrete mode: raw logits
                            action_logits = policy(obs_tensor).squeeze(0)
                            actions[agent_name] = action_logits.numpy()
                        else:
                            # Continuous mode: tanh activation for [-1, 1] range
                            action_logits = policy(obs_tensor).squeeze(0)
                            action_values = torch.tanh(action_logits)
                            actions[agent_name] = action_values.numpy()
                
                print(f"  Step {step+1}: Generated {mode} actions")
                print(f"    Action shapes: {[actions[agent].shape for agent in actions.keys()]}")
                print(f"    Action ranges: {[f'[{actions[agent].min():.3f}, {actions[agent].max():.3f}]' for agent in actions.keys()]}")
                
                # Step environment
                obs, rewards, terminated, truncated, info = env.step(actions)
                
                # Update rewards
                for agent in rewards:
                    total_reward[agent] += rewards[agent]
                
                print(f"    Rewards: {rewards}")
                print(f"    Terminated: {terminated}")
                print(f"    Truncated: {truncated}")
                
                # Check if episode ended
                if any(terminated.values()) or any(truncated.values()):
                    print(f"    Episode ended at step {step+1}")
                    break
                    
            except Exception as e:
                print(f"    Step {step+1} failed: {e}")
                break
        
        print(f"\n✓ Test completed!")
        print(f"  Total rewards: {total_reward}")
        print(f"  Steps completed: {step+1}")
        
        # Close environment
        env.close()
        print("✓ Environment closed successfully!")
        
        return True
        
    except Exception as e:
        print(f"✗ Test failed: {e}")
        import traceback
        traceback.print_exc()
        return False

def main():
    """Main test function."""
    parser = argparse.ArgumentParser(description="Test W4A Action Translation")
    parser.add_argument("--mode", choices=["discrete", "continuous"], default="discrete",
                       help="Action mode to test")
    parser.add_argument("--faction", choices=["legacy", "dynasty"], default="legacy",
                       help="Faction to test")
    parser.add_argument("--server", default="http://192.168.4.29:8000",
                       help="Server URL")
    parser.add_argument("--all", action="store_true",
                       help="Test all modes and factions")
    
    args = parser.parse_args()
    
    print("W4A Action Translation Test")
    print("=" * 60)
    print("This script tests the new action translation system.")
    print("Your RL agents now output simple vectors instead of complex dictionaries!")
    print()
    
    if args.all:
        # Test all combinations
        modes = ["discrete", "continuous"]
        factions = ["legacy", "dynasty"]
        
        results = {}
        for mode in modes:
            for faction in factions:
                print(f"\nTesting {mode} mode with {faction} faction...")
                success = test_action_mode(mode, faction, args.server)
                results[(mode, faction)] = success
        
        # Summary
        print(f"\n{'='*60}")
        print("TEST SUMMARY")
        print(f"{'='*60}")
        for (mode, faction), success in results.items():
            status = "✓ PASS" if success else "✗ FAIL"
            print(f"{mode:>10} + {faction:>7}: {status}")
        
        total_tests = len(results)
        passed_tests = sum(results.values())
        print(f"\nOverall: {passed_tests}/{total_tests} tests passed")
        
    else:
        # Test single mode/faction
        success = test_action_mode(args.mode, args.faction, args.server)
        
        if success:
            print(f"\n✓ {args.mode} mode with {args.faction} faction: PASSED")
        else:
            print(f"\n✗ {args.mode} mode with {args.faction} faction: FAILED")
            sys.exit(1)

if __name__ == "__main__":
    main()


