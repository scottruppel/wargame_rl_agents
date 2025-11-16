#!/usr/bin/env python3
"""
Test script for the Remote W4A Training System

This script tests the system components without requiring a running server.
"""

import sys
import logging
from pathlib import Path

# Add src to path
sys.path.append(str(Path(__file__).parent / "src"))

def test_imports():
    """Test that all modules can be imported."""
    print("Testing imports...")
    
    try:
        from src.envs.remote_w4a_env import RemoteW4AEnv, W4AConfig
        print("✓ RemoteW4AEnv imported successfully")
    except Exception as e:
        print(f"✗ Failed to import RemoteW4AEnv: {e}")
        return False
    
    try:
        from src.agents.ppo_agent import PPOAgent
        print("✓ PPOAgent imported successfully")
    except Exception as e:
        print(f"✗ Failed to import PPOAgent: {e}")
        return False
    
    try:
        from src.training.multi_agent_trainer import MultiAgentTrainer
        print("✓ MultiAgentTrainer imported successfully")
    except Exception as e:
        print(f"✗ Failed to import MultiAgentTrainer: {e}")
        return False
    
    try:
        from src.utils.remote_training_utils import RemoteTrainingLogger, RemoteTrainingCheckpointer
        print("✓ Remote training utilities imported successfully")
    except Exception as e:
        print(f"✗ Failed to import remote training utilities: {e}")
        return False
    
    try:
        from agent import create_agent
        print("✓ Simple agent interface imported successfully")
    except Exception as e:
        print(f"✗ Failed to import simple agent: {e}")
        return False
    
    try:
        from utils import setup_logging, load_config, get_device_info
        print("✓ Utility functions imported successfully")
    except Exception as e:
        print(f"✗ Failed to import utility functions: {e}")
        return False
    
    return True

def test_config_loading():
    """Test configuration loading."""
    print("\nTesting configuration loading...")
    
    try:
        from utils import load_config
        config = load_config("configs/remote_w4a_config.yaml")
        print("✓ Configuration loaded successfully")
        
        # Check required sections
        required_sections = ["environment", "training", "agent"]
        for section in required_sections:
            if section in config:
                print(f"  ✓ {section} section present")
            else:
                print(f"  ✗ {section} section missing")
                return False
        
        return True
    except Exception as e:
        print(f"✗ Failed to load configuration: {e}")
        return False

def test_device_info():
    """Test device information gathering."""
    print("\nTesting device information...")
    
    try:
        from utils import get_device_info
        device_info = get_device_info()
        print("✓ Device info gathered successfully")
        print(f"  CUDA available: {device_info['cuda_available']}")
        print(f"  CUDA device count: {device_info['cuda_device_count']}")
        if device_info['cuda_available']:
            print(f"  Device name: {device_info['device_name']}")
        return True
    except Exception as e:
        print(f"✗ Failed to get device info: {e}")
        return False

def test_logging():
    """Test logging system."""
    print("\nTesting logging system...")
    
    try:
        from utils import setup_logging
        logger = setup_logging()
        logger.info("Test log message")
        print("✓ Logging system working")
        return True
    except Exception as e:
        print(f"✗ Failed to setup logging: {e}")
        return False

def test_ppo_agent_creation():
    """Test PPO agent creation with mock spaces."""
    print("\nTesting PPO agent creation...")
    
    try:
        import gymnasium as gym
        from src.agents.ppo_agent import PPOAgent
        
        # Create mock spaces
        obs_space = gym.spaces.Box(low=0, high=1, shape=(10,), dtype=float)
        action_space = gym.spaces.Discrete(5)
        
        # Create agent
        config = {
            "hidden_sizes": [64, 64],
            "activation": "tanh",
            "learning_rate": 3e-4,
            "use_action_masking": True
        }
        
        agent = PPOAgent(obs_space, action_space, config)
        print("✓ PPO agent created successfully")
        
        # Test agent info
        info = agent.get_info()
        print(f"  Agent type: {info['agent_type']}")
        print(f"  Total parameters: {info['total_parameters']}")
        
        return True
    except Exception as e:
        print(f"✗ Failed to create PPO agent: {e}")
        return False

def test_training_script():
    """Test that the training script can be imported and parsed."""
    print("\nTesting training script...")
    
    try:
        import subprocess
        result = subprocess.run([
            sys.executable, "train_remote_w4a.py", "--help"
        ], capture_output=True, text=True, timeout=10)
        
        if result.returncode == 0:
            print("✓ Training script help command works")
            return True
        else:
            print(f"✗ Training script failed: {result.stderr}")
            return False
    except Exception as e:
        print(f"✗ Failed to test training script: {e}")
        return False

def main():
    """Run all tests."""
    print("Remote W4A Training System - Component Tests")
    print("=" * 50)
    
    tests = [
        test_imports,
        test_config_loading,
        test_device_info,
        test_logging,
        test_ppo_agent_creation,
        test_training_script
    ]
    
    passed = 0
    total = len(tests)
    
    for test in tests:
        if test():
            passed += 1
        print()
    
    print("=" * 50)
    print(f"Tests passed: {passed}/{total}")
    
    if passed == total:
        print("🎉 All tests passed! The system is ready to use.")
        print("\nTo start training:")
        print("1. Start your W4A server on http://172.30.231.157:8000")
        print("2. Run: python train_remote_w4a.py --episodes 100 --learning-rate 3e-4")
    else:
        print("❌ Some tests failed. Please check the errors above.")
    
    return passed == total

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)


