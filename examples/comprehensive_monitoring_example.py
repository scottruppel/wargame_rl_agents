"""
Comprehensive Monitoring and Data Collection Example

This example demonstrates how to integrate all monitoring and data collection
components for the Trident Island RL Agent.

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
from utils.monitoring_system import ComprehensiveMonitor
from utils.data_collection import DataManager
from utils.config_loader import ConfigLoader
from utils.gpu_monitor import GPUMonitor
from training.generic_trainer import GenericRLTrainer
from agents.random_agent import RandomAgent


def create_comprehensive_config():
    """Create comprehensive configuration for monitoring."""
    config = {
        'environment': {
            'name': 'CartPole-v1',
            'max_episode_steps': 500
        },
        'training': {
            'total_episodes': 100,
            'eval_frequency': 10,
            'save_frequency': 50
        },
        'monitoring': {
            'window_size': 50,
            'alert_thresholds': {
                'reward_drop': -0.1,
                'training_time': 5.0,
                'gpu_utilization': 95.0,
                'memory_usage': 90.0
            }
        },
        'regime_detection': {
            'num_regimes': 5,
            'accuracy_threshold': 0.8
        },
        'tactical_execution': {
            'num_agents': 4,
            'coordination_threshold': 0.6
        },
        'data_collection': {
            'buffer_size': 1000,
            'save_frequency': 100,
            'storage_path': 'data/experiments'
        },
        'device': {
            'use_gpu': False,
            'gpu_id': 0
        },
        'wandb': {
            'project_name': 'trident-island-rl-demo',
            'offline': True,
            'tags': ['demo', 'comprehensive-monitoring']
        }
    }
    return config


def simulate_regime_detection(episode: int, timestep: int) -> dict:
    """Simulate regime detection for demonstration."""
    # Simulate regime prediction
    regime_probs = np.random.dirichlet([1, 1, 1, 1, 1])
    predicted_regime = np.argmax(regime_probs)
    confidence = np.max(regime_probs)
    
    # Simulate ground truth (for demonstration)
    ground_truth = np.random.randint(0, 5)
    
    # Simulate regime features
    regime_features = {
        'threat_level': np.random.uniform(0, 1),
        'resource_availability': np.random.uniform(0, 1),
        'mission_priority': np.random.uniform(0, 1)
    }
    
    return {
        'prediction': predicted_regime,
        'confidence': confidence,
        'ground_truth': ground_truth,
        'regime_probs': regime_probs,
        'features': regime_features
    }


def simulate_tactical_execution(episode: int, timestep: int) -> dict:
    """Simulate tactical execution for demonstration."""
    num_agents = 4
    
    # Simulate agent actions
    agent_actions = {}
    agent_rewards = {}
    
    for i in range(num_agents):
        agent_id = f'agent_{i}'
        # Simulate hierarchical action
        agent_actions[agent_id] = {
            'movement': np.random.randint(0, 8),
            'target': np.random.randint(0, 10),
            'weapon': np.random.randint(0, 4)
        }
        agent_rewards[agent_id] = np.random.uniform(0, 10)
    
    # Simulate coordination metrics
    coordination_metrics = {
        'coordination_score': np.random.uniform(0, 1),
        'action_diversity': np.random.uniform(0, 1),
        'communication_efficiency': np.random.uniform(0, 1)
    }
    
    return {
        'agent_actions': agent_actions,
        'agent_rewards': agent_rewards,
        'coordination_metrics': coordination_metrics
    }


def simulate_heuristic_compliance(episode: int) -> dict:
    """Simulate heuristic compliance for demonstration."""
    # Simulate three-layer heuristic scores
    heuristic_scores = {
        'doctrine': np.random.uniform(0.6, 1.0),  # Strategic doctrine
        'operational': np.random.uniform(0.5, 0.9),  # Operational heuristics
        'tactical': np.random.uniform(0.7, 1.0)  # Tactical prioritization
    }
    
    # Simulate guidance strength (annealing over time)
    guidance_strength = max(0.1, 1.0 - episode * 0.01)
    
    # Simulate compliance metrics
    compliance_metrics = {
        'overall_compliance': np.mean(list(heuristic_scores.values())),
        'doctrine_violations': np.random.randint(0, 3),
        'operational_efficiency': np.random.uniform(0.6, 1.0),
        'tactical_effectiveness': np.random.uniform(0.7, 1.0)
    }
    
    return {
        'heuristic_scores': heuristic_scores,
        'guidance_strength': guidance_strength,
        'compliance_metrics': compliance_metrics
    }


def simulate_risk_metrics(episode: int) -> dict:
    """Simulate risk-sensitive metrics for demonstration."""
    # Simulate risk measures
    risk_measures = {
        'value_at_risk_95': np.random.uniform(0.05, 0.2),
        'value_at_risk_99': np.random.uniform(0.1, 0.3),
        'expected_shortfall': np.random.uniform(0.1, 0.25)
    }
    
    # Simulate regime-dependent risk profile
    regime_risk_profile = {
        f'regime_{i}': np.random.uniform(0.1, 0.5) for i in range(5)
    }
    
    # Simulate CVaR metrics
    cvar_metrics = {
        'cvar_95': np.random.uniform(0.1, 0.3),
        'cvar_99': np.random.uniform(0.15, 0.4),
        'conditional_expectation': np.random.uniform(0.2, 0.5)
    }
    
    return {
        'risk_measures': risk_measures,
        'regime_risk_profile': regime_risk_profile,
        'cvar_metrics': cvar_metrics
    }


def run_comprehensive_monitoring_demo():
    """Run comprehensive monitoring demonstration."""
    print("=" * 80)
    print("TRIDENT ISLAND RL AGENT - COMPREHENSIVE MONITORING DEMO")
    print("=" * 80)
    
    # Load configuration
    config = create_comprehensive_config()
    
    # Initialize WandB logger
    wandb_logger = WandBLogger(
        project_name=config['wandb']['project_name'],
        config=config,
        offline=config['wandb']['offline'],
        tags=config['wandb']['tags']
    )
    
    # Initialize GPU monitor
    gpu_monitor = None
    if config['device']['use_gpu']:
        gpu_monitor = GPUMonitor(gpu_id=config['device']['gpu_id'])
    
    # Initialize comprehensive monitor
    comprehensive_monitor = ComprehensiveMonitor(
        config=config,
        wandb_logger=wandb_logger,
        gpu_monitor=gpu_monitor
    )
    
    # Initialize data manager
    data_manager = DataManager(
        storage_path=config['data_collection']['storage_path'],
        config=config,
        wandb_logger=wandb_logger
    )
    
    # Start monitoring and data collection
    comprehensive_monitor.start_monitoring()
    data_manager.start_data_collection()
    
    print("✓ Monitoring and data collection started")
    
    # Simulate training episodes
    total_episodes = config['training']['total_episodes']
    
    for episode in range(total_episodes):
        episode_start_time = time.time()
        
        # Simulate episode metrics
        episode_reward = np.random.uniform(5, 20)
        episode_length = np.random.randint(40, 60)
        training_time = np.random.uniform(1, 3)
        
        episode_metrics = {
            'episode_reward': episode_reward,
            'episode_length': episode_length,
            'training_time': training_time,
            'loss_policy': np.random.uniform(0.01, 0.1),
            'loss_value': np.random.uniform(0.005, 0.05),
            'entropy': np.random.uniform(0.8, 1.5)
        }
        
        # Log episode data
        data_manager.log_episode(episode, episode_metrics)
        
        # Simulate timesteps within episode
        for timestep in range(episode_length):
            # Simulate regime detection
            regime_info = simulate_regime_detection(episode, timestep)
            
            # Simulate tactical execution
            tactical_info = simulate_tactical_execution(episode, timestep)
            
            # Log timestep data
            timestep_data = {
                'reward': np.random.uniform(0, 5),
                'action': np.random.randint(0, 5),
                'observation': np.random.randn(10)
            }
            data_manager.log_timestep(episode, timestep, timestep_data)
            
            # Log regime data
            data_manager.log_regime(episode, timestep, regime_info)
            
            # Log tactical data
            data_manager.log_tactical(episode, timestep, tactical_info)
            
            # Log to comprehensive monitor
            comprehensive_monitor.log_training_step(
                episode=episode,
                timestep=timestep,
                episode_metrics=episode_metrics,
                regime_info=regime_info,
                tactical_info=tactical_info
            )
        
        # Simulate heuristic compliance (episode-level)
        if episode % 5 == 0:  # Every 5 episodes
            heuristic_info = simulate_heuristic_compliance(episode)
            
            # Log heuristic compliance
            wandb_logger.log_heuristic_compliance(
                episode=episode,
                timestep=episode_length,
                heuristic_scores=heuristic_info['heuristic_scores'],
                guidance_strength=heuristic_info['guidance_strength'],
                compliance_metrics=heuristic_info['compliance_metrics']
            )
        
        # Simulate risk metrics (episode-level)
        if episode % 10 == 0:  # Every 10 episodes
            risk_info = simulate_risk_metrics(episode)
            
            # Log risk metrics
            wandb_logger.log_risk_metrics(
                episode=episode,
                timestep=episode_length,
                risk_measures=risk_info['risk_measures'],
                regime_risk_profile=risk_info['regime_risk_profile'],
                cvar_metrics=risk_info['cvar_metrics']
            )
        
        # Log training metrics
        wandb_logger.log_training_metrics(
            episode=episode,
            timestep=episode_length,
            episode_reward=episode_reward,
            episode_length=episode_length,
            training_metrics=episode_metrics
        )
        
        # Evaluation
        if episode % config['training']['eval_frequency'] == 0:
            eval_rewards = [np.random.uniform(10, 20) for _ in range(5)]
            eval_lengths = [np.random.randint(45, 55) for _ in range(5)]
            
            wandb_logger.log_evaluation_results(
                eval_episodes=5,
                eval_rewards=eval_rewards,
                eval_lengths=eval_lengths,
                eval_metrics={
                    'mean_reward': np.mean(eval_rewards),
                    'std_reward': np.std(eval_rewards)
                }
            )
        
        # Print progress
        if episode % 10 == 0:
            print(f"Episode {episode}/{total_episodes} - Reward: {episode_reward:.2f}")
            
            # Get monitoring metrics
            metrics = comprehensive_monitor.get_comprehensive_metrics()
            print(f"  Performance: {len(metrics.get('performance', {}))} metrics")
            print(f"  Regime: {len(metrics.get('regime', {}))} metrics")
            print(f"  Tactical: {len(metrics.get('tactical', {}))} metrics")
            
            # Check for alerts
            alerts = comprehensive_monitor.get_alerts()
            if alerts:
                print(f"  ⚠️  {len(alerts)} alerts detected")
    
    # Stop monitoring and data collection
    comprehensive_monitor.stop_monitoring()
    data_manager.stop_data_collection()
    
    # Get final statistics
    collection_stats = data_manager.get_collection_stats()
    print(f"\n📊 Data Collection Statistics:")
    print(f"  Episodes collected: {collection_stats['episodes_collected']}")
    print(f"  Timesteps collected: {collection_stats['timesteps_collected']}")
    print(f"  Regime samples: {collection_stats['regime_samples_collected']}")
    print(f"  Tactical samples: {collection_stats['tactical_samples_collected']}")
    
    # Run analysis
    print("\n🔍 Running data analysis...")
    analysis_results = data_manager.run_analysis()
    print(f"  Analysis categories: {len(analysis_results)}")
    
    # Create analysis report
    report_path = "data/experiments/analysis_report.md"
    data_manager.create_analysis_report(report_path)
    print(f"  Analysis report saved to: {report_path}")
    
    # Save monitoring report
    monitoring_report_path = "data/experiments/monitoring_report.json"
    comprehensive_monitor.save_monitoring_report(monitoring_report_path)
    print(f"  Monitoring report saved to: {monitoring_report_path}")
    
    # Finish WandB
    wandb_logger.finish()
    
    print("\n" + "=" * 80)
    print("✓ COMPREHENSIVE MONITORING DEMO COMPLETED!")
    print("All components working together successfully.")
    print("=" * 80)


def demonstrate_experiment_comparison():
    """Demonstrate experiment comparison capabilities."""
    print("\n" + "=" * 60)
    print("EXPERIMENT COMPARISON DEMONSTRATION")
    print("=" * 60)
    
    # Initialize experiment manager
    manager = WandBExperimentManager("trident-island-rl-comparison")
    
    # Create multiple experiments with different configurations
    configs = [
        {
            'name': 'baseline',
            'config': {'learning_rate': 0.001, 'batch_size': 32},
            'tags': ['baseline', 'low_lr']
        },
        {
            'name': 'high_lr',
            'config': {'learning_rate': 0.01, 'batch_size': 32},
            'tags': ['high_lr', 'experimental']
        },
        {
            'name': 'large_batch',
            'config': {'learning_rate': 0.001, 'batch_size': 128},
            'tags': ['large_batch', 'efficient']
        }
    ]
    
    # Run experiments
    for exp_config in configs:
        print(f"\n🧪 Running experiment: {exp_config['name']}")
        
        logger = manager.create_experiment(
            name=exp_config['name'],
            config=exp_config['config'],
            tags=exp_config['tags']
        )
        
        # Simulate training data
        for episode in range(20):
            reward = 10 + np.random.normal(0, 2) + (0.1 if exp_config['name'] == 'high_lr' else 0)
            
            logger.log_training_metrics(
                episode=episode,
                timestep=episode * 50,
                episode_reward=reward,
                episode_length=50,
                training_metrics={
                    'loss': 0.1 - episode * 0.001,
                    'entropy': 1.2 - episode * 0.01
                }
            )
        
        logger.finish()
        print(f"  ✓ Experiment {exp_config['name']} completed")
    
    print("\n📈 All experiments completed - ready for comparison in WandB!")


if __name__ == "__main__":
    try:
        # Run comprehensive monitoring demo
        run_comprehensive_monitoring_demo()
        
        # Demonstrate experiment comparison
        demonstrate_experiment_comparison()
        
        print("\n🎉 ALL DEMONSTRATIONS COMPLETED SUCCESSFULLY!")
        print("The comprehensive monitoring and data collection system is ready")
        print("for integration with the Trident Island RL Agent.")
        
    except Exception as e:
        print(f"\n❌ Demo failed with error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)





