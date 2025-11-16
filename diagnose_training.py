#!/usr/bin/env python3
"""
Diagnostic script to investigate training issues:
1. Episode length (why 500 steps instead of 1500)
2. Reward system (why 0.00 rewards)
3. Regime detection (what regime 3 means)
4. Server configuration
"""

import sys
import numpy as np
import requests
import json
from pathlib import Path

# Add src to path
sys.path.append(str(Path(__file__).parent / "src"))

from src.envs.hierarchical_w4a_env import HierarchicalW4AEnv
from src.envs.http_w4a_env import W4AConfig
from src.agents.trident_hierarchical_agent import TridentHierarchicalAgent
import gymnasium as gym

def check_server_info(server_url: str):
    """Check server configuration and limits."""
    print("🔍 Checking Server Configuration...")
    print("=" * 50)
    
    try:
        # Check server health
        response = requests.get(f"{server_url}/health", timeout=5)
        print(f"✅ Server health: {response.status_code}")
        
        # Check server info
        response = requests.get(f"{server_url}/info", timeout=5)
        if response.status_code == 200:
            info = response.json()
            print(f"✅ Server info: {json.dumps(info, indent=2)}")
        else:
            print(f"❌ Server info failed: {response.status_code}")
            
    except Exception as e:
        print(f"❌ Server check failed: {e}")

def test_episode_length(server_url: str):
    """Test episode length and termination conditions."""
    print("\n🎯 Testing Episode Length...")
    print("=" * 50)
    
    try:
        # Create environment
        env_config = W4AConfig(
            server_url=server_url,
            timeout=30.0,
            max_retries=3,
            retry_delay=1.0,
            faction="legacy",
            action_mode="rl"
        )
        
        env = HierarchicalW4AEnv(env_config)
        
        if not env.create():
            print("❌ Failed to create environment")
            return
        
        print("✅ Environment created successfully")
        
        # Reset environment
        obs, info = env.reset()
        print(f"✅ Environment reset - obs shape: {obs.shape}")
        print(f"✅ Initial info: {info}")
        
        # Run steps until termination
        step_count = 0
        total_reward = 0.0
        
        while step_count < 2000:  # Try up to 2000 steps
            # Create random action
            action = np.random.randn(13).astype(np.float32)
            
            # Step environment
            next_obs, reward, terminated, truncated, next_info = env.step(action)
            
            step_count += 1
            total_reward += reward
            
            # Log every 100 steps
            if step_count % 100 == 0:
                print(f"   Step {step_count}: reward={reward:.4f}, total={total_reward:.4f}, terminated={terminated}, truncated={truncated}")
            
            # Check for termination
            if terminated or truncated:
                print(f"✅ Episode ended at step {step_count}")
                print(f"   Final reward: {total_reward:.4f}")
                print(f"   Termination reason: {'terminated' if terminated else 'truncated'}")
                print(f"   Final info: {next_info}")
                break
            
            obs = next_obs
            info = next_info
        
        if step_count >= 2000:
            print(f"⚠️  Episode reached maximum steps ({step_count}) without termination")
        
        env.close()
        
    except Exception as e:
        print(f"❌ Episode length test failed: {e}")

def test_reward_system(server_url: str):
    """Test reward system with different actions."""
    print("\n💰 Testing Reward System...")
    print("=" * 50)
    
    try:
        # Create environment
        env_config = W4AConfig(
            server_url=server_url,
            timeout=30.0,
            max_retries=3,
            retry_delay=1.0,
            faction="legacy",
            action_mode="rl"
        )
        
        env = HierarchicalW4AEnv(env_config)
        
        if not env.create():
            print("❌ Failed to create environment")
            return
        
        # Reset environment
        obs, info = env.reset()
        print(f"✅ Environment reset - obs shape: {obs.shape}")
        
        # Test different action types
        action_types = [
            ("Random", np.random.randn(13).astype(np.float32)),
            ("Zeros", np.zeros(13, dtype=np.float32)),
            ("Ones", np.ones(13, dtype=np.float32)),
            ("Normalized", np.random.rand(13).astype(np.float32)),
        ]
        
        for action_name, action in action_types:
            print(f"\n   Testing {action_name} action: {action[:5]}...")
            
            # Run 10 steps with this action type
            total_reward = 0.0
            for step in range(10):
                next_obs, reward, terminated, truncated, next_info = env.step(action)
                total_reward += reward
                
                if terminated or truncated:
                    print(f"     Episode ended at step {step + 1}")
                    break
            
            print(f"   {action_name} total reward after 10 steps: {total_reward:.4f}")
        
        env.close()
        
    except Exception as e:
        print(f"❌ Reward system test failed: {e}")

def test_regime_detection():
    """Test regime detection system."""
    print("\n🧠 Testing Regime Detection...")
    print("=" * 50)
    
    try:
        # Create agent
        obs_space = gym.spaces.Box(low=-np.inf, high=np.inf, shape=(2051,), dtype=np.float32)
        action_space = gym.spaces.Box(low=-np.inf, high=np.inf, shape=(13,), dtype=np.float32)
        
        agent_config = {
            'obs_dim': 2051,
            'max_entities': 20,
            'max_target_groups': 10,
            'device': 'cpu',
            'regime_detector': {
                'num_regimes': 10,
                'hidden_dim': 128,
                'use_liquid_cells': True,
                'learning_rate': 3e-4
            },
            'tactical_executor': {
                'action_dim': 13,
                'hidden_dim': 128,
                'learning_rate': 3e-4
            },
            'mappo': {
                'num_agents': 20,
                'global_state_dim': 2051,
                'agent_obs_dim': 36,
                'agent_action_dim': 13,
                'learning_rate': 3e-4,
                'gamma': 0.99,
                'gae_lambda': 0.95,
                'clip_ratio': 0.2,
                'value_loss_coef': 0.5,
                'entropy_coef': 0.01,
                'max_grad_norm': 0.5,
                'n_epochs': 10,
                'batch_size': 64
            }
        }
        
        agent = TridentHierarchicalAgent(
            action_space=action_space,
            observation_space=obs_space,
            config=agent_config
        )
        
        print("✅ Agent created successfully")
        
        # Test regime detection with different observations
        for i in range(5):
            # Create random observation
            obs = np.random.randn(2051).astype(np.float32)
            info = {'step': i, 'episode': 0}
            
            # Get action and regime info
            action = agent.act(obs, info)
            agent_info = agent.get_agent_info()
            
            print(f"   Test {i+1}: Regime {agent_info['current_regime']} = {agent_info['regime_name']} (confidence: {agent_info['regime_confidence']:.3f})")
            print(f"   Action shape: {action.shape}, Action sample: {action[:5]}")
        
        print("\n📋 Regime Names:")
        for i, name in enumerate(agent.regime_names):
            print(f"   {i}: {name}")
        
    except Exception as e:
        print(f"❌ Regime detection test failed: {e}")

def main():
    """Main diagnostic function."""
    print("🔍 Training Diagnostic Tool")
    print("=" * 60)
    
    server_url = "http://192.168.4.29:8000"
    
    # Run all diagnostics
    check_server_info(server_url)
    test_episode_length(server_url)
    test_reward_system(server_url)
    test_regime_detection()
    
    print("\n🎯 Summary:")
    print("=" * 50)
    print("1. Check server configuration for episode length limits")
    print("2. Investigate reward calculation in server")
    print("3. Regime 3 = 'capture_approach' phase")
    print("4. W&B is now enabled for performance tracking")
    print("\nRun this script to get detailed diagnostics!")

if __name__ == "__main__":
    main()


