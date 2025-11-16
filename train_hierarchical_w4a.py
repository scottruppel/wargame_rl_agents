#!/usr/bin/env python3
"""
Hierarchical W4A Training Script

Uses the TridentHierarchicalAgent with regime detection and tactical execution
for the W4A wargame environment. This is the core innovation of the system.

Author: Trident Island RL Team
Version: 1.0
Status: Competition Ready
"""

import argparse
import logging
import sys
import time
import os
from pathlib import Path
from typing import Dict, Any, Optional
import json

import torch
import numpy as np
import yaml

# Add src to path
sys.path.append(str(Path(__file__).parent / "src"))

from src.envs.hierarchical_w4a_env import HierarchicalW4AEnv
from src.envs.http_w4a_env import W4AConfig
from src.agents.trident_hierarchical_agent import TridentHierarchicalAgent
from src.training.generic_trainer import GenericRLTrainer
from src.utils.remote_training_utils import (
    load_config, save_config, setup_logging, get_device_info,
    RemoteTrainingLogger, RemoteTrainingCheckpointer, RemoteTrainingMonitor
)

def parse_args() -> argparse.Namespace:
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Train Trident Hierarchical Agent on W4A environment",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    
    # Configuration
    parser.add_argument(
        "--config", "-c",
        type=str,
        default="configs/trident_hierarchical_config.yaml",
        help="Path to configuration file"
    )
    
    # Environment
    parser.add_argument(
        "--server-url",
        type=str,
        default="http://192.168.4.29:8000",
        help="W4A server URL"
    )
    
    parser.add_argument(
        "--faction",
        type=str,
        choices=["legacy", "dynasty"],
        default="legacy",
        help="Faction to train"
    )
    
    # Training
    parser.add_argument(
        "--episodes",
        type=int,
        default=35,
        help="Number of episodes to train"
    )
    
    parser.add_argument(
        "--timesteps",
        type=int,
        default=1000000,
        help="Number of timesteps to train"
    )
    
    # Logging
    parser.add_argument(
        "--log-dir",
        type=str,
        default="logs",
        help="Directory for logs"
    )
    
    parser.add_argument(
        "--experiment-name",
        type=str,
        default="trident-hierarchical-w4a",
        help="Experiment name"
    )
    
    parser.add_argument(
        "--log-level",
        type=str,
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        default="INFO",
        help="Logging level"
    )
    
    # Checkpointing
    parser.add_argument(
        "--resume",
        type=str,
        default=None,
        help="Path to checkpoint to resume from"
    )
    
    parser.add_argument(
        "--save-interval",
        type=int,
        default=10,
        help="Save checkpoint every N episodes"
    )
    
    # Device
    parser.add_argument(
        "--device",
        type=str,
        choices=["auto", "cpu", "cuda"],
        default="auto",
        help="Device to use for training"
    )
    
    return parser.parse_args()

def setup_device(device_arg: str) -> torch.device:
    """Setup training device."""
    if device_arg == "auto":
        if torch.cuda.is_available():
            device = torch.device("cuda:0")
        else:
            device = torch.device("cpu")
    elif device_arg == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA not available but requested")
        device = torch.device("cuda:0")
    else:
        device = torch.device("cpu")
    
    return device

def create_hierarchical_config(args: argparse.Namespace) -> Dict[str, Any]:
    """Create configuration for hierarchical agent."""
    config = {
        'experiment': {
            'name': args.experiment_name,
            'seed': 42,
            'description': 'Trident Hierarchical Agent for W4A'
        },
        'environment': {
            'type': 'HTTPW4AEnv',
            'server_url': args.server_url,
            'faction': args.faction,
            'action_mode': 'rl',
            'timeout': 30.0,
            'max_retries': 3,
            'retry_delay': 1.0
        },
        'agent': {
            'type': 'TridentHierarchicalAgent',
            'obs_dim': 2051,
            'max_entities': 20,
            'max_target_groups': 10,
            'device': str(args.device),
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
        },
        'training': {
            'total_episodes': args.episodes,
            'total_timesteps': args.timesteps,
            'max_episode_steps': 1500,
            'checkpoint_interval': args.save_interval,
            'eval_interval': 5,
            'eval_episodes': 3
        },
        'logging': {
            'log_dir': args.log_dir,
            'experiment_name': args.experiment_name,
            'tensorboard': True,
            'wandb': False,
            'gpu_monitoring': True,
            'log_interval': 1
        }
    }
    
    return config

def main():
    """Main training function."""
    # Parse arguments
    args = parse_args()
    
    # Setup logging
    logger = setup_logging(args.log_level)
    logger.info("Starting Trident Hierarchical Agent training")
    logger.info(f"Arguments: {args}")
    
    # Setup device
    try:
        device = setup_device(args.device)
        logger.info(f"Using device: {device}")
        
        # Log device info
        device_info = get_device_info()
        logger.info(f"Device info: {device_info}")
        
    except Exception as e:
        logger.error(f"Failed to setup device: {e}")
        return 1
    
    # Create experiment directory
    experiment_dir = Path(args.log_dir) / args.experiment_name
    experiment_dir.mkdir(parents=True, exist_ok=True)
    
    # Create configuration
    config = create_hierarchical_config(args)
    
    # Save configuration
    config_path = experiment_dir / "config.yaml"
    with open(config_path, 'w') as f:
        yaml.dump(config, f, default_flow_style=False)
    logger.info(f"Saved configuration to: {config_path}")
    
    # Setup logging
    training_logger = RemoteTrainingLogger(
        log_dir=str(experiment_dir),
        experiment_name=args.experiment_name,
        use_tensorboard=config.get("logging", {}).get("tensorboard", True),
        use_wandb=config.get("logging", {}).get("wandb", False),
        wandb_project=config.get("logging", {}).get("wandb_project", "trident-hierarchical-w4a"),
        wandb_entity=config.get("logging", {}).get("wandb_entity", None)
    )
    
    # Setup checkpointer
    checkpointer = RemoteTrainingCheckpointer(
        checkpoint_dir=str(experiment_dir / "checkpoints"),
        max_checkpoints=config.get("checkpointing", {}).get("max_checkpoints", 10),
        save_best=config.get("checkpointing", {}).get("save_best", True),
        save_last=config.get("checkpointing", {}).get("save_last", True)
    )
    
    # Setup monitor
    monitor = RemoteTrainingMonitor(
        log_interval=config.get("logging", {}).get("log_interval", 1),
        gpu_monitoring=config.get("monitoring", {}).get("gpu_monitoring", True),
        memory_monitoring=config.get("monitoring", {}).get("memory_monitoring", True)
    )
    
    try:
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
        
        # Create hierarchical agent
        agent_config = config['agent']
        agent_config['device'] = str(device)
        
        # Get observation and action spaces from the wrapper
        obs_space = env.observation_space
        action_space = env.action_space
        
        agent = TridentHierarchicalAgent(
            action_space=action_space,
            observation_space=obs_space,
            config=agent_config
        )
        
        logger.info("Trident Hierarchical Agent created")
        logger.info(f"Agent info: {agent.get_agent_info()}")
        
        # Create trainer
        trainer_config = {
            'checkpoint_dir': str(experiment_dir / "checkpoints"),
            'log_dir': str(experiment_dir),
            'checkpoint_interval': config['training']['checkpoint_interval'],
            'eval_interval': config['training']['eval_interval'],
            'logging': {
                'log_interval': config['logging'].get('log_interval', 1),
                'save_interval': config['logging'].get('save_interval', 10)
            },
            'training': {
                'total_timesteps': config['training']['total_timesteps'],
                'update_frequency': config['agent']['mappo'].get('update_frequency', 2048)
            }
        }
        
        trainer = GenericRLTrainer(
            env=env,
            agent=agent,
            config=trainer_config,
            logger=logger
        )
        
        # Resume from checkpoint if specified
        if args.resume:
            logger.info(f"Resuming from checkpoint: {args.resume}")
            trainer.load_checkpoint(args.resume)
        
        # Start training
        logger.info("Starting hierarchical training...")
        start_time = time.time()
        
        # Training loop
        episode_count = 0
        timestep_count = 0
        consecutive_failures = 0
        max_consecutive_failures = 5
        
        while episode_count < args.episodes and timestep_count < args.timesteps:
            try:
                # Run episode
                episode_reward, episode_length = trainer.run_episode()
                episode_metrics = {
                    'total_reward': episode_reward,
                    'episode_length': episode_length,
                    'rewards': {'legacy': episode_reward, 'dynasty': 0.0}  # Single agent for now
                }
                episode_count += 1
                timestep_count += episode_metrics.get('episode_length', 0)
                consecutive_failures = 0
                
                # Log episode
                training_logger.log_episode(
                    episode=episode_count,
                    rewards=episode_metrics.get('rewards', {}),
                    lengths={'legacy': episode_metrics.get('episode_length', 0)}
                )
                
                # Update monitor
                monitor.end_episode(episode_metrics.get('total_reward', 0))
                
                # Log progress
                if episode_count % 5 == 0:
                    elapsed = time.time() - start_time
                    hours = elapsed / 3600
                    rate = timestep_count / elapsed if elapsed > 0 else 0
                    
                    logger.info(
                        f"Episode {episode_count:4d} | "
                        f"Steps: {timestep_count:6d} | "
                        f"Time: {hours:.1f}h | "
                        f"Rate: {rate:.1f} steps/s | "
                        f"Reward: {episode_metrics.get('total_reward', 0):.2f} | "
                        f"Regime: {agent.current_regime} | "
                        f"Confidence: {agent.regime_confidence:.2f}"
                    )
                
                # Save checkpoint
                if episode_count % args.save_interval == 0:
                    checkpoint_path = trainer.save_checkpoint()
                    logger.info(f"Saved checkpoint: {checkpoint_path}")
                
                # Evaluate
                if episode_count % config['training']['eval_interval'] == 0:
                    logger.info("Running evaluation...")
                    eval_metrics = trainer.evaluate(num_episodes=config['training']['eval_episodes'])
                    training_logger.log_metrics(eval_metrics, episode_count, "evaluation")
                    
                    # Log system info
                    training_logger.log_system_info()
            
            except Exception as e:
                consecutive_failures += 1
                logger.error(f"Episode {episode_count} failed: {e}")
                
                if consecutive_failures >= max_consecutive_failures:
                    logger.error(f"Too many consecutive failures ({consecutive_failures}), stopping training")
                    break
                
                time.sleep(2)  # Wait before retrying
                continue
        
        # Final evaluation
        logger.info("Running final evaluation...")
        final_eval_metrics = trainer.evaluate(num_episodes=config['training']['eval_episodes'])
        training_logger.log_metrics(final_eval_metrics, episode_count, "final_evaluation")
        
        # Save final checkpoint
        final_checkpoint_path = trainer.save_checkpoint()
        logger.info(f"Saved final checkpoint: {final_checkpoint_path}")
        
        # Training completed
        training_time = time.time() - start_time
        logger.info(f"Training completed in {training_time:.2f} seconds")
        logger.info(f"Total episodes: {episode_count}")
        logger.info(f"Total timesteps: {timestep_count}")
        logger.info(f"Final evaluation metrics: {final_eval_metrics}")
        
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
        if 'trainer' in locals():
            trainer.close()
        if 'env' in locals():
            env.close()
        training_logger.close()
        monitor.close()
        logger.info("Cleanup completed")

if __name__ == "__main__":
    sys.exit(main())
