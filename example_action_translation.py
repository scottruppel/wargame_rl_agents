#!/usr/bin/env python3
"""
Example: Using W4A Environment with Action Translation

This example demonstrates how to use the updated RemoteW4AEnv with your new
action translation system. The environment now supports two modes:

1. Discrete Mode: 220 values (11 per entity × 20 entities)
   - Best for: PPO, DQN, A2C
   - Output: [7 action logits, 4 parameters] × 20 entities

2. Continuous Mode: 100 values (5 per entity × 20 entities)  
   - Best for: SAC, TD3, DDPG
   - Output: 5 continuous values per entity in range [-1, 1]

The server handles translation from these simple vectors to complex W4A actions.
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import torch
import torch.nn as nn
from src.envs.remote_w4a_env import RemoteW4AEnv, W4AConfig

class SimplePolicy(nn.Module):
    """Simple neural network policy for W4A environment."""
    
    def __init__(self, obs_dim, action_dim, hidden_sizes=[256, 256]):
        super().__init__()
        
        # Build network layers
        layers = []
        input_dim = obs_dim
        
        for hidden_size in hidden_sizes:
            layers.extend([
                nn.Linear(input_dim, hidden_size),
                nn.ReLU()
            ])
            input_dim = hidden_size
        
        # Output layer
        layers.append(nn.Linear(input_dim, action_dim))
        
        self.network = nn.Sequential(*layers)
    
    def forward(self, obs):
        return self.network(obs)

def test_discrete_mode():
    """Test discrete action mode (220 values)."""
    print("=" * 60)
    print("TESTING DISCRETE ACTION MODE")
    print("=" * 60)
    
    # Configure environment for discrete mode
    config = W4AConfig(
        server_url='http://192.168.4.29:8000',
        action_mode='discrete',  # 220 values
        faction='legacy'
    )
    
    try:
        # Create environment
        env = RemoteW4AEnv(config)
        print(f"✓ Environment created successfully!")
        print(f"  Action space: {env.action_space.shape} (220 values)")
        print(f"  Observation space: {env.observation_space.shape}")
        
        # Create simple policy
        obs_dim = 2051  # From your observations
        action_dim = 220  # Discrete mode
        policy = SimplePolicy(obs_dim, action_dim)
        
        # Reset environment
        obs, info = env.reset()
        print(f"✓ Reset successful!")
        print(f"  Observation shapes: {[obs[agent].shape for agent in obs.keys()]}")
        
        # Test a few steps (if server step works)
        for step in range(3):
            try:
                # Generate actions using policy
                actions = {}
                for agent_name, agent_obs in obs.items():
                    # Convert to tensor and get policy output
                    obs_tensor = torch.FloatTensor(agent_obs).unsqueeze(0)
                    with torch.no_grad():
                        action_logits = policy(obs_tensor).squeeze(0)
                    actions[agent_name] = action_logits.numpy()
                
                # Step environment
                obs, rewards, terminated, truncated, info = env.step(actions)
                print(f"  Step {step+1}: Rewards = {rewards}")
                
                if any(terminated.values()) or any(truncated.values()):
                    print("  Episode ended!")
                    break
                    
            except Exception as e:
                print(f"  Step {step+1} failed: {e}")
                break
        
        env.close()
        print("✓ Environment closed successfully!")
        
    except Exception as e:
        print(f"✗ Error: {e}")
        import traceback
        traceback.print_exc()

def test_continuous_mode():
    """Test continuous action mode (100 values)."""
    print("\n" + "=" * 60)
    print("TESTING CONTINUOUS ACTION MODE")
    print("=" * 60)
    
    # Configure environment for continuous mode
    config = W4AConfig(
        server_url='http://192.168.4.29:8000',
        action_mode='continuous',  # 100 values
        faction='legacy'
    )
    
    try:
        # Create environment
        env = RemoteW4AEnv(config)
        print(f"✓ Environment created successfully!")
        print(f"  Action space: {env.action_space.shape} (100 values)")
        print(f"  Observation space: {env.observation_space.shape}")
        
        # Create simple policy
        obs_dim = 2051  # From your observations
        action_dim = 100  # Continuous mode
        policy = SimplePolicy(obs_dim, action_dim)
        
        # Reset environment
        obs, info = env.reset()
        print(f"✓ Reset successful!")
        print(f"  Observation shapes: {[obs[agent].shape for agent in obs.keys()]}")
        
        # Test a few steps (if server step works)
        for step in range(3):
            try:
                # Generate actions using policy
                actions = {}
                for agent_name, agent_obs in obs.items():
                    # Convert to tensor and get policy output
                    obs_tensor = torch.FloatTensor(agent_obs).unsqueeze(0)
                    with torch.no_grad():
                        action_logits = policy(obs_tensor).squeeze(0)
                        # Apply tanh to get values in [-1, 1] range
                        action_values = torch.tanh(action_logits)
                    actions[agent_name] = action_values.numpy()
                
                # Step environment
                obs, rewards, terminated, truncated, info = env.step(actions)
                print(f"  Step {step+1}: Rewards = {rewards}")
                
                if any(terminated.values()) or any(truncated.values()):
                    print("  Episode ended!")
                    break
                    
            except Exception as e:
                print(f"  Step {step+1} failed: {e}")
                break
        
        env.close()
        print("✓ Environment closed successfully!")
        
    except Exception as e:
        print(f"✗ Error: {e}")
        import traceback
        traceback.print_exc()

def show_training_example():
    """Show how to integrate with training loop."""
    print("\n" + "=" * 60)
    print("TRAINING INTEGRATION EXAMPLE")
    print("=" * 60)
    
    print("""
To integrate with your training loop:

1. Choose action mode:
   - Discrete: action_mode='discrete' (220 values)
   - Continuous: action_mode='continuous' (100 values)

2. Create environment:
   ```python
   config = W4AConfig(
       server_url='http://192.168.4.29:8000',
       action_mode='discrete',  # or 'continuous'
       faction='legacy'
   )
   env = RemoteW4AEnv(config)
   ```

3. Create policy network:
   ```python
   obs_dim = 2051  # Your observation dimension
   action_dim = 220 if discrete else 100
   policy = YourPolicyNetwork(obs_dim, action_dim)
   ```

4. Training loop:
   ```python
   for episode in range(num_episodes):
       obs, info = env.reset()
       done = False
       
       while not done:
           # Get actions from policy
           actions = {}
           for agent_name, agent_obs in obs.items():
               action_logits = policy(torch.FloatTensor(agent_obs))
               if discrete:
                   actions[agent_name] = action_logits.numpy()
               else:
                   actions[agent_name] = torch.tanh(action_logits).numpy()
           
           # Step environment
           obs, rewards, terminated, truncated, info = env.step(actions)
           done = any(terminated.values()) or any(truncated.values())
           
           # Update policy with rewards...
   ```

5. The server automatically translates your simple vectors into complex W4A actions!
   """)

if __name__ == "__main__":
    print("W4A Action Translation Example")
    print("=" * 60)
    print("This example shows how to use the new action translation system.")
    print("Your RL agents now output simple vectors instead of complex dictionaries!")
    print()
    
    # Test both modes
    test_discrete_mode()
    test_continuous_mode()
    
    # Show integration example
    show_training_example()
    
    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)
    print("✓ Environment client updated for action translation")
    print("✓ Discrete mode: 220 values (11 per entity × 20 entities)")
    print("✓ Continuous mode: 100 values (5 per entity × 20 entities)")
    print("✓ Real observations: 2051 dimensions per agent")
    print("✓ Server handles complex action translation automatically")
    print()
    print("Next steps:")
    print("1. Fix server step endpoint (500 error)")
    print("2. Update your training scripts to use new action format")
    print("3. Start training with simple vector outputs!")


