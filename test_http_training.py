#!/usr/bin/env python3
"""
Direct HTTP Training Test Script
Tests the server stability with 100+ steps using direct HTTP requests
"""

import requests
import json
import numpy as np
import time
import sys
from typing import Dict, List, Tuple

class HTTPTrainer:
    """Direct HTTP trainer that bypasses the environment client"""
    
    def __init__(self, server_url: str = "http://192.168.4.29:8000"):
        self.server_url = server_url
        self.env_id = None
        self.step_count = 0
        self.episode_count = 0
        
    def create_environment(self) -> bool:
        """Create a new environment"""
        print("Creating environment...")
        create_data = {
            'faction': 'legacy', 
            'action_mode': 'rl', 
            'config': {}
        }
        
        try:
            response = requests.post(f"{self.server_url}/env/create", json=create_data, timeout=10)
            if response.status_code == 200:
                data = response.json()
                self.env_id = data['env_id']
                print(f"✅ Environment created: {self.env_id}")
                return True
            else:
                print(f"❌ Create failed: {response.status_code} - {response.text}")
                return False
        except Exception as e:
            print(f"❌ Create error: {e}")
            return False
    
    def reset_environment(self) -> bool:
        """Reset the environment"""
        print("Resetting environment...")
        reset_data = {'env_id': self.env_id}
        
        try:
            response = requests.post(f"{self.server_url}/env/reset", json=reset_data, timeout=10)
            if response.status_code == 200:
                print("✅ Environment reset")
                return True
            else:
                print(f"❌ Reset failed: {response.status_code} - {response.text}")
                return False
        except Exception as e:
            print(f"❌ Reset error: {e}")
            return False
    
    def step_environment(self, actions: Dict[str, List[float]]) -> Tuple[bool, Dict]:
        """Step the environment with actions"""
        step_data = {
            'env_id': self.env_id,
            'actions': actions
        }
        
        try:
            response = requests.post(f"{self.server_url}/env/step", json=step_data, timeout=10)
            if response.status_code == 200:
                data = response.json()
                self.step_count += 1
                return True, data
            else:
                print(f"❌ Step {self.step_count + 1} failed: {response.status_code} - {response.text}")
                return False, {}
        except Exception as e:
            print(f"❌ Step {self.step_count + 1} error: {e}")
            return False, {}
    
    def close_environment(self):
        """Close the environment"""
        if self.env_id:
            try:
                close_data = {'env_id': self.env_id}
                response = requests.post(f"{self.server_url}/env/close", json=close_data, timeout=10)
                print(f"Environment closed: {response.status_code}")
            except Exception as e:
                print(f"Close error: {e}")
    
    def run_training_test(self, max_steps: int = 100, delay: float = 0.1):
        """Run a comprehensive training test"""
        print(f"🚀 Starting HTTP training test - {max_steps} steps")
        print(f"Server: {self.server_url}")
        print(f"Delay between steps: {delay}s")
        print("-" * 50)
        
        # Create environment
        if not self.create_environment():
            return False
        
        # Reset environment
        if not self.reset_environment():
            return False
        
        # Training loop
        episode_rewards = {'legacy': 0.0, 'dynasty': 0.0}
        episode_length = 0
        success_count = 0
        failure_count = 0
        
        print(f"\n📊 Starting {max_steps} steps...")
        start_time = time.time()
        
        for step in range(max_steps):
            # Generate random actions
            actions = {
                'legacy': np.random.randn(13).tolist(),
                'dynasty': np.random.randn(13).tolist()
            }
            
            # Step environment
            success, data = self.step_environment(actions)
            
            if success:
                success_count += 1
                episode_length += 1
                
                # Update rewards
                if 'rewards' in data:
                    for agent, reward in data['rewards'].items():
                        episode_rewards[agent] += reward
                
                # Check for episode end
                terminated = data.get('terminations', {})
                truncated = data.get('truncations', {})
                
                if any(terminated.values()) or any(truncated.values()):
                    print(f"  Episode ended at step {step + 1}")
                    break
                
                # Progress reporting
                if (step + 1) % 10 == 0:
                    elapsed = time.time() - start_time
                    rate = (step + 1) / elapsed
                    print(f"  Step {step + 1:3d}: Success ✅ | Rate: {rate:.1f} steps/s | Rewards: {episode_rewards}")
                
                # Small delay to prevent overwhelming server
                if delay > 0:
                    time.sleep(delay)
                    
            else:
                failure_count += 1
                print(f"  Step {step + 1:3d}: Failed ❌ | Failures: {failure_count}")
                
                # If too many failures, stop
                if failure_count >= 5:
                    print(f"❌ Too many failures ({failure_count}), stopping")
                    break
        
        # Results
        total_time = time.time() - start_time
        success_rate = success_count / max_steps * 100
        
        print("\n" + "=" * 50)
        print("📈 TRAINING TEST RESULTS")
        print("=" * 50)
        print(f"Total steps attempted: {max_steps}")
        print(f"Successful steps: {success_count}")
        print(f"Failed steps: {failure_count}")
        print(f"Success rate: {success_rate:.1f}%")
        print(f"Episode length: {episode_length}")
        print(f"Total time: {total_time:.1f}s")
        print(f"Average rate: {success_count/total_time:.1f} steps/s")
        print(f"Final rewards: {episode_rewards}")
        
        if success_rate >= 95:
            print("🎉 EXCELLENT! Server is stable for long training runs!")
        elif success_rate >= 80:
            print("✅ GOOD! Server is mostly stable with minor issues")
        elif success_rate >= 50:
            print("⚠️  MODERATE: Server has stability issues")
        else:
            print("❌ POOR: Server is not stable for training")
        
        # Close environment
        self.close_environment()
        
        return success_rate >= 80

def main():
    """Main test function"""
    print("🧪 HTTP Training Stability Test")
    print("=" * 50)
    
    # Test parameters
    server_url = "http://192.168.4.29:8000"
    max_steps = 100
    delay = 0.1  # 100ms delay between steps
    
    # Create trainer
    trainer = HTTPTrainer(server_url)
    
    try:
        # Run test
        success = trainer.run_training_test(max_steps, delay)
        
        if success:
            print("\n🎯 RECOMMENDATION: Server is ready for RL training!")
            print("   You can proceed with confidence to full training.")
        else:
            print("\n⚠️  RECOMMENDATION: Server needs more stability fixes")
            print("   Consider additional server-side improvements before training.")
            
    except KeyboardInterrupt:
        print("\n⏹️  Test interrupted by user")
        trainer.close_environment()
    except Exception as e:
        print(f"\n💥 Unexpected error: {e}")
        trainer.close_environment()

if __name__ == "__main__":
    main()
