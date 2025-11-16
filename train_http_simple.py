#!/usr/bin/env python3
"""
Simple HTTP-based RL Training Script

Uses the existing training infrastructure but with HTTP environment
for maximum stability during long training runs.
"""

import argparse
import logging
import sys
import time
from pathlib import Path
from typing import Dict, Any, Optional

import torch
import numpy as np
import yaml

# Add src to path
sys.path.append(str(Path(__file__).parent / "src"))

from src.envs.http_w4a_env import HTTPW4AEnv, W4AConfig
from src.training.multi_agent_trainer import MultiAgentTrainer
from src.utils.remote_training_utils import (
    load_config, save_config, setup_logging, get_device_info,
    RemoteTrainingLogger, RemoteTrainingCheckpointer, RemoteTrainingMonitor
)

def parse_args() -> argparse.Namespace:
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Train RL agents on HTTP W4A environment",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    
    # Configuration
    parser.add_argument(
        "--config", "-c",
        type=str,
        default="configs/remote_w4a_config.yaml",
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
        default=1000,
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
        default="http-w4a-training",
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
        "--save-interval",
        type=int,
        default=50,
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

def create_agent_configs(config: Dict[str, Any], args: argparse.Namespace) -> Dict[str, Dict[str, Any]]:
    """Create agent configurations from config and args."""
    # Get default agent config
    default_config = config.get("agent", {}).get("default", {})
    
    # Create agent configs for each agent
    agent_configs = {}
    agent_configs["default"] = default_config
    
    return agent_configs

def main():
    """Main training function."""
    # Parse arguments
    args = parse_args()
    
    # Setup logging
    logger = setup_logging(args.log_level)
    logger.info("Starting HTTP W4A training")
    logger.info(f"Arguments: {args}")
    
    # Load configuration
    try:
        config = load_config(args.config)
        logger.info(f"Loaded configuration from: {args.config}")
    except Exception as e:
        logger.error(f"Failed to load configuration: {e}")
        return 1
    
    # Override config with command line arguments
    config["environment"]["server_url"] = args.server_url
    config["environment"]["faction"] = args.faction
    config["training"]["total_timesteps"] = args.timesteps
    config["logging"]["log_dir"] = args.log_dir
    config["logging"]["save_interval"] = args.save_interval
    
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
    
    # Save configuration
    config_path = experiment_dir / "config.yaml"
    save_config(config, str(config_path))
    logger.info(f"Saved configuration to: {config_path}")
    
    # Setup logging
    training_logger = RemoteTrainingLogger(
        log_dir=str(experiment_dir),
        experiment_name=args.experiment_name,
        use_tensorboard=config.get("logging", {}).get("tensorboard", True),
        use_wandb=config.get("logging", {}).get("wandb", False),
        wandb_project=config.get("logging", {}).get("wandb_project", "http-w4a-training"),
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
        log_interval=config.get("logging", {}).get("log_interval", 100),
        gpu_monitoring=config.get("monitoring", {}).get("gpu_monitoring", True),
        memory_monitoring=config.get("monitoring", {}).get("memory_monitoring", True)
    )
    
    try:
        # Create environment configuration
        env_config = W4AConfig(
            server_url=args.server_url,
            timeout=config.get("environment", {}).get("timeout", 30.0),
            max_retries=config.get("environment", {}).get("max_retries", 3),
            retry_delay=config.get("environment", {}).get("retry_delay", 1.0),
            faction=args.faction,
            action_mode=config.get("environment", {}).get("action_mode", "rl")
        )
        
        # Create agent configurations
        agent_configs = create_agent_configs(config, args)
        
        # Create trainer with HTTP environment
        trainer = MultiAgentTrainer(
            env_config=env_config,
            agent_configs=agent_configs,
            training_config=config["training"],
            logger=logger,
            env_class=HTTPW4AEnv  # Use HTTP environment instead of RemoteW4AEnv
        )
        
        # Start training
        logger.info("Starting training...")
        start_time = time.time()
        
        # Training loop
        while trainer.timestep_count < args.timesteps and trainer.episode_count < args.episodes:
            # Run episode
            episode_rewards, episode_lengths = trainer.run_episode()
            
            # Log episode
            training_logger.log_episode(
                episode=trainer.episode_count,
                rewards=episode_rewards,
                lengths=episode_lengths
            )
            
            # Update monitor
            monitor.end_episode(sum(episode_rewards.values()))
            
            # Save checkpoint
            if trainer.episode_count % args.save_interval == 0:
                checkpoint_path = trainer.save_checkpoint()
                logger.info(f"Saved checkpoint: {checkpoint_path}")
            
            # Log progress
            if trainer.episode_count % 10 == 0:
                elapsed = time.time() - start_time
                hours = elapsed / 3600
                rate = trainer.timestep_count / elapsed if elapsed > 0 else 0
                
                logger.info(
                    f"Episode {trainer.episode_count:4d} | "
                    f"Steps: {trainer.timestep_count:6d} | "
                    f"Time: {hours:.1f}h | "
                    f"Rate: {rate:.1f} steps/s | "
                    f"Rewards: {episode_rewards}"
                )
        
        # Final evaluation
        logger.info("Running final evaluation...")
        final_eval_rewards = trainer.evaluate(num_episodes=5)
        training_logger.log_metrics(final_eval_rewards, trainer.episode_count, "final_evaluation")
        
        # Save final checkpoint
        final_checkpoint_path = trainer.save_checkpoint()
        logger.info(f"Saved final checkpoint: {final_checkpoint_path}")
        
        # Training completed
        training_time = time.time() - start_time
        logger.info(f"Training completed in {training_time:.2f} seconds")
        logger.info(f"Total episodes: {trainer.episode_count}")
        logger.info(f"Total timesteps: {trainer.timestep_count}")
        logger.info(f"Final evaluation rewards: {final_eval_rewards}")
        
        # Save metrics
        training_logger.save_metrics()
        
        # Get final stats
        stats = trainer.get_training_stats()
        logger.info(f"Final training stats: {stats}")
        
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
        training_logger.close()
        monitor.close()
        logger.info("Cleanup completed")

if __name__ == "__main__":
    sys.exit(main())


