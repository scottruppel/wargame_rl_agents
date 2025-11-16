"""
Debug script to capture exact error when environment fails.
"""

import sys
import traceback
import logging
import numpy as np

# Setup detailed logging
logging.basicConfig(
    level=logging.DEBUG,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)

# Import the environment
sys.path.insert(0, '/home/jetson/wargame/src')  # Adjust path as needed
from src.envs.remote_w4a_env import RemoteW4AEnv, W4AConfig

def test_environment_detailed():
    """Test environment with detailed error reporting."""
    
    config = W4AConfig(
        server_url="http://192.168.4.29:8000",
        timeout=30.0,
        max_retries=3,
        retry_delay=1.0,
        faction="legacy",
        action_mode="rl"
    )
    
    print("=" * 80)
    print("DETAILED ENVIRONMENT TEST")
    print("=" * 80)
    
    env = None
    
    try:
        print("\n1. Creating environment...")
        env = RemoteW4AEnv(config)
        print(f"   ✓ Environment created: {env.environment_id}")
        
        print("\n2. Resetting environment...")
        obs, info = env.reset()
        print(f"   ✓ Reset successful")
        print(f"   Observation keys: {obs.keys()}")
        print(f"   Observation shapes: {[(k, v.shape) for k, v in obs.items()]}")
        
        print("\n3. Running steps...")
        for step in range(20):  # Try 20 steps
            print(f"\n   Step {step + 1}:")
            
            # Random actions
            actions = {
                "legacy": np.random.randn(13),
                "dynasty": np.random.randn(13)
            }
            
            print(f"      - Sending actions...")
            try:
                obs, rewards, terms, truncs, infos = env.step(actions)
                print(f"      ✓ Step successful")
                print(f"      - Rewards: {rewards}")
                print(f"      - Done: {terms['legacy'] or truncs['legacy']}")
                
                if terms["legacy"] or truncs["legacy"]:
                    print(f"      Episode ended, resetting...")
                    obs, info = env.reset()
                    print(f"      ✓ Reset successful")
                    
            except Exception as e:
                print(f"\n" + "=" * 80)
                print(f"ERROR AT STEP {step + 1}")
                print("=" * 80)
                print(f"\nError type: {type(e).__name__}")
                print(f"Error message: {e}")
                print(f"\nFull traceback:")
                traceback.print_exc()
                print("\n" + "=" * 80)
                
                # Try to get more info about the error
                if hasattr(e, 'response'):
                    print(f"\nHTTP Response Status: {e.response.status_code}")
                    print(f"HTTP Response Text: {e.response.text}")
                
                raise
        
        print("\n" + "=" * 80)
        print("✓ ALL 20 STEPS COMPLETED SUCCESSFULLY!")
        print("=" * 80)
        
    except Exception as e:
        print(f"\nFinal error summary:")
        print(f"  Type: {type(e).__name__}")
        print(f"  Message: {e}")
        return False
        
    finally:
        if env is not None:
            print("\nClosing environment...")
            env.close()
            print("✓ Environment closed")
    
    return True


if __name__ == "__main__":
    success = test_environment_detailed()
    sys.exit(0 if success else 1)
