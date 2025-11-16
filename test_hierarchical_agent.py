#!/usr/bin/env python3
"""
Test the Trident Hierarchical Agent

This script tests the hierarchical agent components without requiring
the W4A server to be running.
"""

import sys
import numpy as np
import torch
import logging
from pathlib import Path

# Add src to path
sys.path.append(str(Path(__file__).parent / "src"))

from src.agents.trident_hierarchical_agent import TridentHierarchicalAgent
import gymnasium as gym

def test_hierarchical_agent():
    """Test the hierarchical agent components."""
    print("🧪 Testing Trident Hierarchical Agent")
    print("=" * 50)
    
    # Setup logging
    logging.basicConfig(level=logging.INFO)
    logger = logging.getLogger(__name__)
    
    try:
        # Create mock observation and action spaces
        obs_space = gym.spaces.Box(
            low=-np.inf, 
            high=np.inf, 
            shape=(2051,), 
            dtype=np.float32
        )
        
        action_space = gym.spaces.Box(
            low=-np.inf, 
            high=np.inf, 
            shape=(13,), 
            dtype=np.float32
        )
        
        # Create agent configuration
        config = {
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
        
        print("✅ Creating TridentHierarchicalAgent...")
        agent = TridentHierarchicalAgent(
            action_space=action_space,
            observation_space=obs_space,
            config=config
        )
        
        print("✅ Agent created successfully!")
        print(f"   Agent info: {agent.get_agent_info()}")
        
        # Test regime detection
        print("\n🔍 Testing Regime Detection...")
        mock_obs = np.random.randn(2051).astype(np.float32)
        mock_info = {'step': 0, 'episode': 0}
        
        regime_info = agent.regime_detector.detect_regime(mock_obs, mock_info)
        print(f"   Predicted regime: {regime_info['predicted_regime']}")
        print(f"   Regime name: {regime_info['regime_name']}")
        print(f"   Confidence: {regime_info['confidence']:.3f}")
        print(f"   Regime probabilities: {regime_info['regime_probs'].shape}")
        
        # Test tactical execution
        print("\n⚔️ Testing Tactical Execution...")
        action = agent.tactical_executor.execute_tactics(
            mock_obs, mock_info, regime_info
        )
        print(f"   Action type: {type(action)}")
        print(f"   Action keys: {list(action.keys()) if isinstance(action, dict) else 'Not a dict'}")
        
        # Test full agent act method
        print("\n🎯 Testing Full Agent Act...")
        full_action = agent.act(mock_obs, mock_info)
        print(f"   Full action type: {type(full_action)}")
        print(f"   Full action keys: {list(full_action.keys()) if isinstance(full_action, dict) else 'Not a dict'}")
        
        # Test experience collection
        print("\n📚 Testing Experience Collection...")
        next_obs = np.random.randn(2051).astype(np.float32)
        reward = 1.0
        done = False
        next_info = {'step': 1, 'episode': 0}
        
        agent.collect_experience(mock_obs, full_action, reward, next_obs, done, next_info)
        print("   Experience collected successfully!")
        
        # Test agent update
        print("\n🔄 Testing Agent Update...")
        update_metrics = agent.update()
        print(f"   Update metrics: {list(update_metrics.keys())}")
        print(f"   Number of metrics: {len(update_metrics)}")
        
        # Test agent reset
        print("\n🔄 Testing Agent Reset...")
        agent.reset()
        print("   Agent reset successfully!")
        
        # Test agent info
        print("\n📊 Final Agent Info...")
        final_info = agent.get_agent_info()
        for key, value in final_info.items():
            print(f"   {key}: {value}")
        
        print("\n🎉 All tests passed! Hierarchical agent is working correctly.")
        return True
        
    except Exception as e:
        print(f"\n❌ Test failed: {e}")
        import traceback
        traceback.print_exc()
        return False

def test_agent_components():
    """Test individual agent components."""
    print("\n🔧 Testing Individual Components...")
    print("=" * 50)
    
    try:
        # Test regime detector
        print("Testing TridentRegimeDetector...")
        from src.agents.trident_hierarchical_agent import TridentRegimeDetector
        
        regime_config = {
            'obs_dim': 2051,
            'num_regimes': 10,
            'hidden_dim': 128,
            'use_liquid_cells': True
        }
        
        regime_detector = TridentRegimeDetector(regime_config)
        print("   ✅ TridentRegimeDetector created")
        
        # Test tactical executor
        print("Testing TridentTacticalExecutor...")
        from src.agents.trident_hierarchical_agent import TridentTacticalExecutor
        
        tactical_config = {
            'action_dim': 13,
            'hidden_dim': 128,
            'learning_rate': 3e-4
        }
        
        tactical_executor = TridentTacticalExecutor(tactical_config)
        print("   ✅ TridentTacticalExecutor created")
        
        print("✅ All components created successfully!")
        return True
        
    except Exception as e:
        print(f"❌ Component test failed: {e}")
        import traceback
        traceback.print_exc()
        return False

def main():
    """Main test function."""
    print("🚀 Starting Trident Hierarchical Agent Tests")
    print("=" * 60)
    
    # Test individual components first
    component_success = test_agent_components()
    
    if not component_success:
        print("❌ Component tests failed, skipping full agent test")
        return False
    
    # Test full agent
    agent_success = test_hierarchical_agent()
    
    if agent_success:
        print("\n🎉 All tests passed! The hierarchical agent is ready for training.")
        print("\nNext steps:")
        print("1. Start the W4A server on your laptop")
        print("2. Run: python train_hierarchical_w4a.py --episodes 35")
        print("3. Monitor the training progress")
    else:
        print("\n❌ Some tests failed. Please check the errors above.")
    
    return agent_success

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)


