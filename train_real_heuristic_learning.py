#!/usr/bin/env python3
"""
Real Heuristic Learning Training Script

This script trains the heuristic-primed hierarchical agent with actual neural networks
and real learning, not just placeholder functions.

Author: Trident Island RL Team
Version: 1.0
Status: Real Learning Ready
"""

import argparse
import logging
import sys
import time
import json
from pathlib import Path
from typing import Dict, Any, List, Optional

# Add src to path
sys.path.append(str(Path(__file__).parent / "src"))

from src.envs.hierarchical_w4a_env import HierarchicalW4AEnv
from src.envs.http_w4a_env import W4AConfig
from src.agents.heuristic_primed_hierarchical_agent import HeuristicPrimedHierarchicalAgent
from src.utils.remote_training_utils import (
    load_config, save_config, setup_logging, get_device_info,
    RemoteTrainingLogger, RemoteTrainingCheckpointer, RemoteTrainingMonitor
)

def create_real_heuristic_config(args) -> Dict[str, Any]:
    """Create configuration for real heuristic learning."""
    return {
        'experiment': {
            'name': args.experiment_name,
            'seed': 42,
            'description': 'Real Heuristic Learning - Neural Networks + Military Doctrine'
        },
        'environment': {
            'type': 'HierarchicalW4AEnv',
            'server_url': args.server_url,
            'faction': args.faction,
            'action_mode': 'rl',
            'timeout': 30.0,
            'max_retries': 3,
            'retry_delay': 1.0,
            'max_episode_steps': args.max_steps
        },
        'agent': {
            'type': 'HeuristicPrimedHierarchicalAgent',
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
                'batch_size': 64,
                'update_frequency': 2048
            },
            # Heuristic learning parameters
            'heuristic_learning_rate': 0.01,
            'doctrine_weight': 0.3,
            'heuristic_weight': 0.2
        },
        'training': {
            'total_episodes': args.episodes,
            'total_timesteps': args.episodes * args.max_steps,
            'max_episode_steps': args.max_steps,
            'checkpoint_interval': 5,
            'eval_interval': 5,
            'eval_episodes': 2
        },
        'logging': {
            'log_dir': args.log_dir,
            'experiment_name': args.experiment_name,
            'tensorboard': True,
            'wandb': True,
            'wandb_mode': 'offline',
            'gpu_monitoring': True,
            'log_interval': 10
        }
    }

def check_server_health(server_url: str, logger: logging.Logger) -> bool:
    """Check if the W4A server is healthy and responsive."""
    try:
        import requests
        response = requests.get(f"{server_url}/health", timeout=10)
        if response.status_code == 200:
            logger.info("Server health check passed")
            return True
        else:
            logger.warning(f"Server health check failed: {response.status_code}")
            return False
    except Exception as e:
        logger.warning(f"Server health check failed: {e}")
        return False

def run_real_heuristic_episode(env, agent, max_steps: int, logger: logging.Logger) -> Dict[str, Any]:
    """
    Run a single episode with real heuristic-guided learning.
    
    Args:
        env: Environment instance
        agent: Heuristic-primed hierarchical agent
        max_steps: Maximum steps for the episode
        logger: Logger instance
    
    Returns:
        episode_metrics: Dictionary with episode results
    """
    try:
        # Reset environment
        obs, info = env.reset()
        episode_reward = 0.0
        episode_length = 0
        step_count = 0
        consecutive_failures = 0
        max_consecutive_failures = 10
        
        # Episode tracking
        regime_transitions = []
        action_patterns = []
        reward_history = []
        
        logger.info(f"Starting real heuristic learning episode with {max_steps} steps...")
        start_time = time.time()
        
        # Episode loop
        while step_count < max_steps:
            try:
                # Get action from heuristic-primed hierarchical agent
                action = agent.act(obs, info)
                
                # Get agent info for logging
                agent_info = agent.get_agent_info()
                regime_id = agent_info.get('current_regime', 0)
                regime_confidence = agent_info.get('regime_confidence', 0.0)
                
                # Convert regime ID to name for logging
                regime_names = [
                    'early_recon', 'intel_gathering', 'positioning', 'capture_approach',
                    'capture_defense', 'capture_contest', 'kill_ratio_recovery',
                    'kill_ratio_defense', 'endgame_capture', 'endgame_attrition'
                ]
                regime_name = regime_names[regime_id] if regime_id < len(regime_names) else 'unknown'
                
                # Step environment
                next_obs, reward, terminated, truncated, next_info = env.step(action)
                done = terminated or truncated
                
                # Store experience for learning
                agent.collect_experience(obs, action, reward, next_obs, done, next_info)
                
                # Track episode data
                regime_transitions.append({
                    'step': step_count,
                    'regime_id': regime_id,
                    'regime_name': regime_name,
                    'confidence': regime_confidence
                })
                
                action_patterns.append({
                    'step': step_count,
                    'action_type': action[0],
                    'entity_id': action[1],
                    'target_id': action[6],
                    'heuristic_guidance': agent_info.get('heuristic_metrics', {})
                })
                
                reward_history.append(reward)
                
                # Update episode metrics
                episode_reward += reward
                episode_length += 1
                step_count += 1
                consecutive_failures = 0  # Reset on success
                
                # Update observation
                obs = next_obs
                info = next_info
                
                # Detailed logging every 50 steps
                if step_count % 50 == 0:
                    elapsed = time.time() - start_time
                    rate = step_count / elapsed if elapsed > 0 else 0
                    
                    # Get heuristic metrics
                    heuristic_metrics = agent_info.get('heuristic_metrics', {})
                    
                    logger.info(
                        f"Step {step_count:4d}/{max_steps} | "
                        f"Reward: {episode_reward:8.2f} | "
                        f"Regime: {regime_name:15s} | "
                        f"Confidence: {regime_confidence:.3f} | "
                        f"Doctrine: {heuristic_metrics.get('doctrine_guidance', 0.0):.2f} | "
                        f"Rate: {rate:.1f} steps/s | "
                        f"Elapsed: {elapsed/60:.1f}m"
                    )
                
                # Check for episode termination
                if done:
                    logger.info(f"Episode terminated at step {step_count}: {'terminated' if terminated else 'truncated'}")
                    break
                    
            except Exception as e:
                consecutive_failures += 1
                logger.warning(f"Step {step_count} failed (failure {consecutive_failures}): {e}")
                
                # If too many consecutive failures, break the episode
                if consecutive_failures >= max_consecutive_failures:
                    logger.error(f"Too many consecutive failures ({consecutive_failures}), ending episode early")
                    break
                
                # Wait before retrying (exponential backoff)
                wait_time = min(2 ** consecutive_failures, 30)  # Max 30 seconds
                logger.info(f"Waiting {wait_time}s before retry...")
                time.sleep(wait_time)
                
                # Try to continue with next step
                step_count += 1
                if step_count >= max_steps:
                    break
                continue
        
        # Episode completed
        total_time = time.time() - start_time
        logger.info(f"Episode completed: {step_count} steps in {total_time/60:.1f} minutes")
        logger.info(f"Final reward: {episode_reward:.2f}")
        
        # Perform real heuristic-guided learning update
        learning_metrics = {}
        try:
            # Update agent with collected experience
            update_metrics = agent.update()
            learning_metrics = update_metrics
            
            logger.info(f"Real heuristic learning completed:")
            logger.info(f"  Regime Accuracy: {learning_metrics.get('regime_accuracy', 0.0):.3f}")
            logger.info(f"  Tactical Loss: {learning_metrics.get('tactical_loss', 0.0):.4f}")
            logger.info(f"  Heuristic Loss: {learning_metrics.get('heuristic_loss', 0.0):.4f}")
            logger.info(f"  Doctrine Weight: {learning_metrics.get('doctrine_weight', 0.0):.3f}")
            logger.info(f"  Heuristic Weight: {learning_metrics.get('heuristic_weight', 0.0):.3f}")
            
        except Exception as e:
            logger.warning(f"Real heuristic learning failed: {e}")
            learning_metrics = {}
        
        return {
            'total_reward': episode_reward,
            'episode_length': episode_length,
            'rewards': {'legacy': episode_reward},
            'lengths': {'legacy': episode_length},
            'regime_transitions': regime_transitions,
            'action_patterns': action_patterns,
            'reward_history': reward_history,
            'update_metrics': learning_metrics,
            'total_time': total_time
        }
        
    except Exception as e:
        logger.error(f"Episode failed: {e}")
        return {
            'total_reward': 0.0,
            'episode_length': 0,
            'rewards': {'legacy': 0.0},
            'lengths': {'legacy': 0},
            'regime_transitions': [],
            'action_patterns': [],
            'reward_history': [],
            'update_metrics': {},
            'total_time': 0
        }

def main():
    """Main training function."""
    parser = argparse.ArgumentParser(description="Real Heuristic Learning Training")
    parser.add_argument("--server-url", default="http://192.168.4.29:8000", help="W4A server URL")
    parser.add_argument("--faction", default="legacy", choices=["legacy", "dynasty"], help="Faction to train")
    parser.add_argument("--episodes", type=int, default=20, help="Number of episodes to train")
    parser.add_argument("--max-steps", type=int, default=1500, help="Maximum steps per episode")
    parser.add_argument("--log-dir", default="logs", help="Directory for logs")
    parser.add_argument("--experiment-name", default="trident-real-heuristic", help="Experiment name")
    parser.add_argument("--log-level", default="INFO", help="Logging level")
    
    args = parser.parse_args()
    
    # Setup logging
    logger = setup_logging(args.log_level)
    logger.info("Starting Real Heuristic Learning Training")
    logger.info(f"Arguments: {args}")
    
    # Create experiment directory
    experiment_dir = Path(args.log_dir) / args.experiment_name
    experiment_dir.mkdir(parents=True, exist_ok=True)
    
    # Create configuration
    config = create_real_heuristic_config(args)
    
    # Save configuration
    config_path = experiment_dir / "config.yaml"
    with open(config_path, 'w') as f:
        import yaml
        yaml.dump(config, f, default_flow_style=False)
    logger.info(f"Saved configuration to: {config_path}")
    
    # Setup logging
    training_logger = RemoteTrainingLogger(
        log_dir=str(experiment_dir),
        experiment_name=args.experiment_name,
        use_tensorboard=config.get("logging", {}).get("tensorboard", True),
        use_wandb=config.get("logging", {}).get("wandb", True),
        wandb_project=config.get("logging", {}).get("wandb_project", "trident-real-heuristic"),
        wandb_entity=config.get("logging", {}).get("wandb_entity", None),
        wandb_mode=config.get("logging", {}).get("wandb_mode", "offline")
    )
    
    # Setup monitor
    monitor = RemoteTrainingMonitor(
        log_interval=config.get("logging", {}).get("log_interval", 10),
        gpu_monitoring=config.get("monitoring", {}).get("gpu_monitoring", True),
        memory_monitoring=config.get("monitoring", {}).get("memory_monitoring", True)
    )
    
    try:
        # Check server health
        if not check_server_health(args.server_url, logger):
            logger.error("Server health check failed, aborting")
            return 1
        
        # Create environment
        env_config = W4AConfig(
            server_url=args.server_url,
            timeout=config.get("environment", {}).get("timeout", 30.0),
            max_retries=config.get("environment", {}).get("max_retries", 3),
            retry_delay=config.get("environment", {}).get("retry_delay", 1.0),
            faction=args.faction,
            action_mode=config.get("environment", {}).get("action_mode", "rl")
        )
        
        env = HierarchicalW4AEnv(env_config)
        
        # Create environment on server
        if not env.create():
            logger.error("Failed to create environment on server")
            return 1
        
        # Create real heuristic-primed hierarchical agent
        agent_config = config['agent']
        agent = HeuristicPrimedHierarchicalAgent(
            action_space=env.action_space,
            observation_space=env.observation_space,
            config=agent_config
        )
        
        logger.info("Real Heuristic-Primed Hierarchical Agent created")
        logger.info(f"Agent info: {agent.get_agent_info()}")
        
        # Training loop
        episode_count = 0
        total_timesteps = 0
        successful_episodes = 0
        
        logger.info("Starting real heuristic learning training...")
        overall_start_time = time.time()
        
        while episode_count < args.episodes:
            try:
                # Run real heuristic episode
                episode_metrics = run_real_heuristic_episode(env, agent, args.max_steps, logger)
                episode_count += 1
                total_timesteps += episode_metrics['episode_length']
                
                if episode_metrics['episode_length'] > 0:
                    successful_episodes += 1
                
                # Log episode
                training_logger.log_episode(
                    episode=episode_count,
                    rewards=episode_metrics['rewards'],
                    lengths=episode_metrics['lengths']
                )
                
                # Log learning metrics
                training_logger.log_metrics({
                    'regime_accuracy': episode_metrics['update_metrics'].get('regime_accuracy', 0.0),
                    'tactical_loss': episode_metrics['update_metrics'].get('tactical_loss', 0.0),
                    'heuristic_loss': episode_metrics['update_metrics'].get('heuristic_loss', 0.0),
                    'doctrine_weight': episode_metrics['update_metrics'].get('doctrine_weight', 0.0),
                    'heuristic_weight': episode_metrics['update_metrics'].get('heuristic_weight', 0.0)
                }, episode_count, "learning")
                
                # Log progress
                elapsed = time.time() - overall_start_time
                hours = elapsed / 3600
                
                logger.info(f"Episode {episode_count:2d} completed:")
                logger.info(f"  Steps: {episode_metrics['episode_length']:4d}")
                logger.info(f"  Reward: {episode_metrics['total_reward']:8.2f}")
                logger.info(f"  Time: {episode_metrics['total_time']/60:.1f} minutes")
                logger.info(f"  Regime Accuracy: {episode_metrics['update_metrics'].get('regime_accuracy', 0.0):.3f}")
                logger.info(f"  Heuristic Loss: {episode_metrics['update_metrics'].get('heuristic_loss', 0.0):.4f}")
                logger.info(f"  Total time: {hours:.1f}h, Total steps: {total_timesteps}")
                
                # Save checkpoint
                if episode_count % 5 == 0:
                    checkpoint_path = experiment_dir / "checkpoints" / f"checkpoint_episode_{episode_count}.pt"
                    checkpoint_path.parent.mkdir(exist_ok=True)
                    try:
                        # Save agent state
                        agent_state = {
                            'episode': episode_count,
                            'total_timesteps': total_timesteps,
                            'agent_info': agent.get_agent_info(),
                            'heuristic_metrics': agent.heuristic_metrics
                        }
                        with open(checkpoint_path, 'w') as f:
                            json.dump(agent_state, f, indent=2)
                        logger.info(f"Saved checkpoint: {checkpoint_path}")
                    except Exception as e:
                        logger.warning(f"Failed to save checkpoint: {e}")
                
                # Wait between episodes
                if episode_count < args.episodes:
                    logger.info("Waiting 10 seconds before next episode...")
                    time.sleep(10)
                
            except Exception as e:
                logger.error(f"Episode {episode_count} failed: {e}")
                time.sleep(5)  # Wait before retrying
                continue
        
        # Training completed
        total_time = time.time() - overall_start_time
        logger.info(f"Training completed in {total_time/3600:.2f} hours")
        logger.info(f"Total episodes: {episode_count}")
        logger.info(f"Successful episodes: {successful_episodes}")
        logger.info(f"Success rate: {successful_episodes/episode_count:.2f}")
        logger.info(f"Total timesteps: {total_timesteps}")
        
        # Save final checkpoint
        final_checkpoint_path = experiment_dir / "checkpoints" / "final_checkpoint.json"
        final_checkpoint_path.parent.mkdir(exist_ok=True)
        try:
            final_state = {
                'episode': episode_count,
                'total_timesteps': total_timesteps,
                'agent_info': agent.get_agent_info(),
                'heuristic_metrics': agent.heuristic_metrics,
                'training_time': total_time
            }
            with open(final_checkpoint_path, 'w') as f:
                json.dump(final_state, f, indent=2)
            logger.info(f"Saved final checkpoint: {final_checkpoint_path}")
        except Exception as e:
            logger.warning(f"Failed to save final checkpoint: {e}")
        
        # Save metrics
        training_logger.save_metrics()
        
        return 0
        
    except KeyboardInterrupt:
        logger.info("Training interrupted by user")
        return 1
    except Exception as e:
        logger.error(f"Training failed: {e}")
        logger.exception("Full traceback:")
        return 1
    finally:
        # Cleanup
        if 'env' in locals():
            env.close()
        training_logger.close()
        monitor.close()
        logger.info("Cleanup completed")

if __name__ == "__main__":
    sys.exit(main())


