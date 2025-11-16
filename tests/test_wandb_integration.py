"""
Test script for WandB integration and monitoring system.

This script validates the comprehensive WandB integration and monitoring
capabilities for the Trident Island RL Agent.

Author: Trident Island RL Team
Version: 1.0
Status: Phase 0 - Generic Infrastructure
"""

import sys
import os
import numpy as np
import torch
import time
from pathlib import Path

# Add src to path
sys.path.append(str(Path(__file__).parent.parent / 'src'))

from utils.wandb_logger import WandBLogger, WandBExperimentManager
from utils.monitoring_system import (
    PerformanceMonitor, 
    RegimeMonitor, 
    TacticalMonitor, 
    ComprehensiveMonitor
)
from utils.data_collection import DataManager
from utils.config_loader import ConfigLoader


def test_wandb_logger():
    """Test WandB logger functionality."""
    print("Testing WandB Logger...")
    
    # Test configuration
    config = {
        'project_name': 'trident-island-rl-test',
        'device': {'use_gpu': False},
        'monitoring': {'window_size': 50}
    }
    
    # Initialize logger (offline mode for testing)
    logger = WandBLogger(
        project_name='trident-island-rl-test',
        config=config,
        offline=True
    )
    
    # Test basic logging
    logger.log_training_metrics(
        episode=1,
        timestep=100,
        episode_reward=15.5,
        episode_length=50,
        training_metrics={
            'loss_policy': 0.1,
            'loss_value': 0.05,
            'entropy': 1.2
        }
    )
    
    # Test regime logging
    logger.log_regime_detection(
        episode=1,
        timestep=100,
        regime_prediction=np.array([0.1, 0.8, 0.1, 0.0, 0.0]),
        regime_confidence=0.8,
        regime_ground_truth=1,
        regime_features={'feature_1': 0.5, 'feature_2': 0.3}
    )
    
    # Test tactical logging
    logger.log_tactical_execution(
        episode=1,
        timestep=100,
        agent_actions={'agent_0': {'action': 1}, 'agent_1': {'action': 2}},
        agent_rewards={'agent_0': 5.0, 'agent_1': 3.0},
        coordination_metrics={'coordination_score': 0.7}
    )
    
    # Test heuristic compliance logging
    logger.log_heuristic_compliance(
        episode=1,
        timestep=100,
        heuristic_scores={'doctrine': 0.8, 'operational': 0.7, 'tactical': 0.9},
        guidance_strength=0.5,
        compliance_metrics={'overall_compliance': 0.8}
    )
    
    # Test risk metrics logging
    logger.log_risk_metrics(
        episode=1,
        timestep=100,
        risk_measures={'var': 0.1, 'cvar': 0.15},
        regime_risk_profile={'regime_0': 0.1, 'regime_1': 0.2},
        cvar_metrics={'cvar_95': 0.15, 'cvar_99': 0.2}
    )
    
    # Test evaluation results
    logger.log_evaluation_results(
        eval_episodes=10,
        eval_rewards=[12.0, 15.0, 18.0, 14.0, 16.0],
        eval_lengths=[45, 50, 55, 48, 52],
        eval_metrics={'mean_reward': 15.0, 'std_reward': 2.0}
    )
    
    # Finish logger
    logger.finish()
    
    print("✓ WandB Logger test completed successfully")


def test_performance_monitor():
    """Test performance monitoring."""
    print("Testing Performance Monitor...")
    
    monitor = PerformanceMonitor(
        window_size=10,
        alert_thresholds={
            'reward_drop': -0.1,
            'training_time': 5.0
        }
    )
    
    # Simulate episodes
    for episode in range(20):
        monitor.start_episode()
        
        # Simulate episode metrics
        episode_metrics = {
            'episode_reward': 10.0 + np.random.normal(0, 2),
            'episode_length': 50 + np.random.randint(-10, 10),
            'training_time': 2.0 + np.random.normal(0, 0.5)
        }
        
        # Simulate episode time
        time.sleep(0.01)
        monitor.end_episode(episode_metrics)
    
    # Get performance summary
    summary = monitor.get_performance_summary()
    print(f"Performance Summary: {summary}")
    
    # Get alerts
    alerts = monitor.get_alerts()
    print(f"Alerts: {len(alerts)}")
    
    print("✓ Performance Monitor test completed successfully")


def test_regime_monitor():
    """Test regime monitoring."""
    print("Testing Regime Monitor...")
    
    monitor = RegimeMonitor(num_regimes=5)
    
    # Simulate regime predictions
    for i in range(100):
        prediction = np.random.randint(0, 5)
        confidence = np.random.uniform(0.5, 1.0)
        ground_truth = np.random.randint(0, 5)
        previous_regime = np.random.randint(0, 5) if i > 0 else None
        
        monitor.log_regime_prediction(
            prediction=prediction,
            confidence=confidence,
            ground_truth=ground_truth,
            previous_regime=previous_regime
        )
    
    # Get regime metrics
    metrics = monitor.get_regime_metrics()
    print(f"Regime Metrics: {metrics}")
    
    print("✓ Regime Monitor test completed successfully")


def test_tactical_monitor():
    """Test tactical monitoring."""
    print("Testing Tactical Monitor...")
    
    monitor = TacticalMonitor(num_agents=4)
    
    # Simulate tactical steps
    for i in range(100):
        agent_rewards = {f'agent_{j}': np.random.uniform(0, 10) for j in range(4)}
        agent_actions = {f'agent_{j}': {'action': np.random.randint(0, 5)} for j in range(4)}
        coordination_score = np.random.uniform(0, 1)
        
        monitor.log_tactical_step(
            agent_rewards=agent_rewards,
            agent_actions=agent_actions,
            coordination_score=coordination_score
        )
    
    # Get tactical metrics
    metrics = monitor.get_tactical_metrics()
    print(f"Tactical Metrics: {metrics}")
    
    print("✓ Tactical Monitor test completed successfully")


def test_comprehensive_monitor():
    """Test comprehensive monitoring system."""
    print("Testing Comprehensive Monitor...")
    
    config = {
        'monitoring': {'window_size': 50},
        'regime_detection': {'num_regimes': 5},
        'tactical_execution': {'num_agents': 4}
    }
    
    monitor = ComprehensiveMonitor(config)
    monitor.start_monitoring()
    
    # Simulate training steps
    for episode in range(10):
        for timestep in range(50):
            episode_metrics = {
                'episode_reward': 10.0 + np.random.normal(0, 2),
                'episode_length': 50,
                'loss_policy': 0.1 + np.random.normal(0, 0.02)
            }
            
            regime_info = {
                'prediction': np.random.randint(0, 5),
                'confidence': np.random.uniform(0.5, 1.0),
                'ground_truth': np.random.randint(0, 5)
            }
            
            tactical_info = {
                'agent_rewards': {f'agent_{j}': np.random.uniform(0, 10) for j in range(4)},
                'agent_actions': {f'agent_{j}': {'action': np.random.randint(0, 5)} for j in range(4)},
                'coordination_score': np.random.uniform(0, 1)
            }
            
            monitor.log_training_step(
                episode=episode,
                timestep=timestep,
                episode_metrics=episode_metrics,
                regime_info=regime_info,
                tactical_info=tactical_info
            )
    
    # Get comprehensive metrics
    metrics = monitor.get_comprehensive_metrics()
    print(f"Comprehensive Metrics: {len(metrics)} categories")
    
    # Get alerts
    alerts = monitor.get_alerts()
    print(f"Alerts: {len(alerts)}")
    
    monitor.stop_monitoring()
    
    print("✓ Comprehensive Monitor test completed successfully")


def test_data_manager():
    """Test data management system."""
    print("Testing Data Manager...")
    
    # Create temporary storage path
    storage_path = Path("temp_data_test")
    storage_path.mkdir(exist_ok=True)
    
    config = {
        'data_collection': {
            'buffer_size': 100,
            'save_frequency': 50
        }
    }
    
    data_manager = DataManager(
        storage_path=str(storage_path),
        config=config
    )
    
    data_manager.start_data_collection()
    
    # Simulate data collection
    for episode in range(5):
        # Log episode data
        episode_data = {
            'episode_reward': 10.0 + np.random.normal(0, 2),
            'episode_length': 50,
            'training_time': 2.0
        }
        data_manager.log_episode(episode, episode_data)
        
        # Log timestep data
        for timestep in range(10):
            timestep_data = {
                'reward': np.random.uniform(0, 5),
                'action': np.random.randint(0, 5),
                'observation': np.random.randn(10)
            }
            data_manager.log_timestep(episode, timestep, timestep_data)
        
        # Log regime data
        regime_data = {
            'prediction': np.random.randint(0, 5),
            'confidence': np.random.uniform(0.5, 1.0)
        }
        data_manager.log_regime(episode, 0, regime_data)
        
        # Log tactical data
        tactical_data = {
            'agent_rewards': {f'agent_{j}': np.random.uniform(0, 10) for j in range(4)},
            'coordination_score': np.random.uniform(0, 1)
        }
        data_manager.log_tactical(episode, 0, tactical_data)
    
    # Stop data collection
    data_manager.stop_data_collection()
    
    # Get collection stats
    stats = data_manager.get_collection_stats()
    print(f"Collection Stats: {stats}")
    
    # Run analysis
    analysis_results = data_manager.run_analysis()
    print(f"Analysis Results: {len(analysis_results)} categories")
    
    # Clean up
    import shutil
    shutil.rmtree(storage_path)
    
    print("✓ Data Manager test completed successfully")


def test_experiment_manager():
    """Test experiment management."""
    print("Testing Experiment Manager...")
    
    manager = WandBExperimentManager("trident-island-rl-test")
    
    # Create experiments
    config1 = {'learning_rate': 0.001, 'batch_size': 32}
    config2 = {'learning_rate': 0.01, 'batch_size': 64}
    
    logger1 = manager.create_experiment(
        name="experiment_1",
        config=config1,
        tags=["baseline", "low_lr"]
    )
    
    logger2 = manager.create_experiment(
        name="experiment_2", 
        config=config2,
        tags=["high_lr", "large_batch"]
    )
    
    # Log some data to each experiment
    for i in range(5):
        logger1.log_training_metrics(
            episode=i,
            timestep=i*100,
            episode_reward=10.0 + i,
            episode_length=50,
            training_metrics={'loss': 0.1 - i*0.01}
        )
        
        logger2.log_training_metrics(
            episode=i,
            timestep=i*100,
            episode_reward=12.0 + i,
            episode_length=50,
            training_metrics={'loss': 0.08 - i*0.01}
        )
    
    # Finish experiments
    logger1.finish()
    logger2.finish()
    
    print("✓ Experiment Manager test completed successfully")


def main():
    """Run all WandB integration tests."""
    print("=" * 80)
    print("TRIDENT ISLAND RL AGENT - WANDB INTEGRATION TEST SUITE")
    print("=" * 80)
    
    try:
        # Test individual components
        test_wandb_logger()
        test_performance_monitor()
        test_regime_monitor()
        test_tactical_monitor()
        test_comprehensive_monitor()
        test_data_manager()
        test_experiment_manager()
        
        print("\n" + "=" * 80)
        print("✓ ALL WANDB INTEGRATION TESTS PASSED!")
        print("Comprehensive monitoring and data collection system is ready.")
        print("=" * 80)
        
    except Exception as e:
        print(f"\n❌ Test failed with error: {e}")
        import traceback
        traceback.print_exc()
        return False
    
    return True


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)





