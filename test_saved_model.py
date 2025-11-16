#!/usr/bin/env python3
"""
Test the saved model from checkpoint
"""

import torch
import numpy as np
import requests
import time

class SimplePolicy(torch.nn.Module):
    """Simple neural network policy"""
    def __init__(self, obs_dim=2051, action_dim=13, hidden_dim=128):
        super().__init__()
        self.network = torch.nn.Sequential(
            torch.nn.Linear(obs_dim, hidden_dim),
            torch.nn.Tanh(),
            torch.nn.Linear(hidden_dim, hidden_dim),
            torch.nn.Tanh(),
            torch.nn.Linear(hidden_dim, action_dim)
        )
    
    def forward(self, obs):
        return self.network(obs)

def load_saved_model(checkpoint_path):
    """Load the saved model"""
    checkpoint = torch.load(checkpoint_path, map_location='cpu')
    
    policies = {}
    for agent in ['legacy', 'dynasty']:
        policy = SimplePolicy()
        policy.load_state_dict(checkpoint['policies'][agent])
        policies[agent] = policy
        print(f"Loaded {agent} policy from episode {checkpoint['episode']}")
    
    return policies, checkpoint

def test_model_on_server(policies, server_url="http://192.168.4.29:8000"):
    """Test the model on the server"""
    print("Testing saved model on server...")
    
    # Create environment
    try:
        create_data = {
            'faction': 'legacy',
            'action_mode': 'rl',
            'config': {}
        }
        
        response = requests.post(f"{server_url}/env/create", json=create_data, timeout=10)
        if response.status_code != 200:
            print(f"Failed to create environment: {response.status_code}")
            return
        
        env_id = response.json()['env_id']
        print(f"Environment created: {env_id}")
        
        # Reset environment
        reset_data = {'env_id': env_id}
        response = requests.post(f"{server_url}/env/reset", json=reset_data, timeout=10)
        if response.status_code != 200:
            print(f"Failed to reset environment: {response.status_code}")
            return
        
        reset_response = response.json()
        observations = {}
        for agent, obs in reset_response.get('observations', {}).items():
            observations[agent] = np.array(obs, dtype=np.float32)
        
        print(f"Initial observations shape: {[f'{k}: {v.shape}' for k, v in observations.items()]}")
        
        # Run a few steps
        total_rewards = {'legacy': 0.0, 'dynasty': 0.0}
        
        for step in range(10):
            # Get actions from policies
            actions = {}
            for agent, obs in observations.items():
                if agent in policies:
                    obs_tensor = torch.FloatTensor(obs).unsqueeze(0)
                    with torch.no_grad():
                        action_logits = policies[agent](obs_tensor)
                        action = torch.tanh(action_logits)  # Continuous actions in [-1, 1]
                        actions[agent] = action.squeeze(0).numpy().tolist()
            
            # Step environment
            step_data = {
                'env_id': env_id,
                'actions': actions
            }
            
            response = requests.post(f"{server_url}/env/step", json=step_data, timeout=10)
            if response.status_code != 200:
                print(f"Step {step} failed: {response.status_code}")
                break
            
            step_response = response.json()
            
            # Process response
            next_observations = {}
            rewards = {}
            
            for agent, obs in step_response.get('observations', {}).items():
                next_observations[agent] = np.array(obs, dtype=np.float32)
            
            for agent, reward in step_response.get('rewards', {}).items():
                rewards[agent] = reward
                total_rewards[agent] += reward
            
            observations = next_observations
            
            print(f"Step {step}: Rewards = {rewards}, Total = {total_rewards}")
            time.sleep(0.1)  # Small delay
        
        print(f"Final total rewards: {total_rewards}")
        
        # Close environment
        try:
            close_data = {'env_id': env_id}
            requests.post(f"{server_url}/env/close", json=close_data, timeout=5)
            print("Environment closed")
        except:
            pass
            
    except Exception as e:
        print(f"Error testing model: {e}")

def main():
    """Main function"""
    checkpoint_path = "logs/simple_http_training/checkpoint_episode_70.pt"
    
    print("Loading saved model...")
    policies, checkpoint = load_saved_model(checkpoint_path)
    
    print(f"\\nCheckpoint info:")
    print(f"Episode: {checkpoint['episode']}")
    print(f"Steps: {checkpoint['step_count']}")
    print(f"Timestamp: {checkpoint['timestamp']}")
    
    # Test the model
    test_model_on_server(policies)

if __name__ == "__main__":
    main()


