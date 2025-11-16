#!/usr/bin/env python3
"""
Simple W4A Training Script

This script uses the simplified W4A environment that works with your actual server API.

Author: Trident Island RL Team
Version: 1.0
Status: Phase 0 - Generic Infrastructure
"""

import argparse
import logging
import sys
import time
from pathlib import Path
from typing import Dict, Any, Optional

import torch
import numpy as np

# Add src to path
sys.path.append(str(Path(__file__).parent / "src"))

from src.envs.simple_w4a_env import SimpleW4AEnv, SimpleW4AConfig
from src.agents.ppo_agent import PPOAgent
from src.utils.remote_training_utils import (
    setup_logging, get_device_info, RemoteTrainingLogger, RemoteTrainingCheckpointer
)


def parse_args() -> argparse.Namespace:
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Train RL agents on simplified W4A environment",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    
    # Configuration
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
        default=100,
        help="Number of episodes to train"
    )
    
    parser.add_argument(
        "--learning-rate",
        type=float,
        default=3e-4,
        help="Learning rate"
    )
    
    parser.add_argument(
        "--batch-size",
        type=int,
        default=64,
        help="Batch size"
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
        default="simple-w4a-training",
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
    
    # Debug
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Enable debug mode"
    )
    
    return parser.parse_args()


def setup_device(device_arg: str) -> torch.device:
    """Setup training device."""
    if device_arg == "auto":
        if torch.cuda.is_available():
            device = torch.device("cuda")
        else:
            device = torch.device("cpu")
    elif device_arg == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA not available but requested")
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")
    
    return device


def main():
    """Main training function."""
    # Parse arguments
    args = parse_args()
    
    # Setup logging
    logger = setup_logging(args.log_level)
    logger.info("Starting simple W4A training")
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
    
    # Setup logging
    training_logger = RemoteTrainingLogger(
        log_dir=str(experiment_dir),
        experiment_name=args.experiment_name,
        use_tensorboard=True,
        use_wandb=False
    )
    
    # Setup checkpointer
    checkpointer = RemoteTrainingCheckpointer(
        checkpoint_dir=str(experiment_dir / "checkpoints"),
        max_checkpoints=5,
        save_best=True,
        save_last=True
    )
    
    try:
        # Create environment
        env_config = SimpleW4AConfig(
            server_url=args.server_url,
            faction=args.faction
        )
        
        env = SimpleW4AEnv(env_config, logger)
        logger.info(f"Environment created with agents: {env.get_agent_names()}")
        
        # Create agents
        agents = {}
        agent_config = {
            "hidden_sizes": [64, 64],
            "activation": "tanh",
            "learning_rate": args.learning_rate,
            "batch_size": args.batch_size,
            "use_action_masking": True
        }
        
        for agent_name in env.get_agent_names():
            action_space = env.get_action_space(agent_name)
            observation_space = env.get_observation_space(agent_name)
            
            agents[agent_name] = PPOAgent(
                action_space=action_space,
                observation_space=observation_space,
                config=agent_config,
                logger=logger
            )
            
            logger.info(f"Created agent for {agent_name}")
        
        # Training loop
        logger.info("Starting training...")
        start_time = time.time()
        
        episode_rewards = {agent_name: [] for agent_name in env.get_agent_names()}
        
        for episode in range(args.episodes):
            # Reset environment
            obs, info = env.reset()
            episode_reward = {agent_name: 0.0 for agent_name in env.get_agent_names()}
            step_count = 0
            
            # Run episode
            done = {agent_name: False for agent_name in env.get_agent_names()}
            
            while not all(done.values()) and step_count < 100:  # Max 100 steps per episode
                # Get actions from all agents
                actions = {}
                for agent_name in env.get_agent_names():
                    if not done[agent_name]:
                        agent_obs = obs[agent_name]
                        agent_info = info.get(agent_name, {})
                        actions[agent_name] = agents[agent_name].act(agent_obs, agent_info)
                    else:
                        actions[agent_name] = 0  # No-op action
                
                # Take step
                next_obs, rewards, terminated, truncated, info = env.step(actions)
                
                # Update done status
                for agent_name in env.get_agent_names():
                    done[agent_name] = terminated[agent_name] or truncated[agent_name]
                
                # Collect experience for each agent
                for agent_name in env.get_agent_names():
                    if not done[agent_name] or step_count == 0:  # Store final step
                        agents[agent_name].collect_experience(
                            obs=obs[agent_name],
                            action=actions[agent_name],
                            reward=rewards[agent_name],
                            next_obs=next_obs[agent_name],
                            done=done[agent_name],
                            info=info.get(agent_name, {})
                        )
                        
                        episode_reward[agent_name] += rewards[agent_name]
                
                # Update state
                obs = next_obs
                step_count += 1
            
            # Update agents
            training_metrics = {}
            for agent_name, agent in agents.items():
                metrics = agent.update()
                if metrics:
                    for key, value in metrics.items():
                        training_metrics[f"{agent_name}_{key}"] = value
                
                # Reset agent
                agent.reset()
            
            # Store episode rewards
            for agent_name in env.get_agent_names():
                episode_rewards[agent_name].append(episode_reward[agent_name])
            
            # Log episode
            training_logger.log_episode(
                episode=episode,
                rewards=episode_reward,
                lengths={agent_name: step_count for agent_name in env.get_agent_names()},
                metrics=training_metrics
            )
            
            # Save checkpoint
            if episode % args.save_interval == 0:
                checkpoint_data = {
                    "episode": episode,
                    "episode_rewards": episode_rewards,
                    "agent_states": {
                        agent_name: {
                            "policy_net_state_dict": agent.policy_net.state_dict(),
                            "value_net_state_dict": agent.value_net.state_dict(),
                            "policy_optimizer_state_dict": agent.policy_optimizer.state_dict(),
                            "value_optimizer_state_dict": agent.value_optimizer.state_dict()
                        } for agent_name, agent in agents.items()
                    }
                }
                
                checkpoint_path = checkpointer.save_checkpoint(
                    checkpoint_data, episode, is_best=False
                )
                logger.info(f"Saved checkpoint: {checkpoint_path}")
            
            # Log progress
            if episode % 10 == 0:
                total_reward = sum(episode_reward.values())
                avg_rewards = {agent_name: np.mean(rewards[-10:]) for agent_name, rewards in episode_rewards.items()}
                
                logger.info(f"Episode {episode}: Total reward: {total_reward:.2f}")
                for agent_name, avg_reward in avg_rewards.items():
                    logger.info(f"  {agent_name}: {avg_reward:.2f}")
        
        # Training completed
        training_time = time.time() - start_time
        logger.info(f"Training completed in {training_time:.2f} seconds")
        
        # Final statistics
        final_stats = {}
        for agent_name, rewards in episode_rewards.items():
            final_stats[f"{agent_name}_avg_reward"] = np.mean(rewards)
            final_stats[f"{agent_name}_final_reward"] = rewards[-1] if rewards else 0.0
        
        training_logger.log_metrics(final_stats, args.episodes, "final")
        
        # Save final checkpoint
        final_checkpoint_data = {
            "episode": args.episodes,
            "episode_rewards": episode_rewards,
            "agent_states": {
                agent_name: {
                    "policy_net_state_dict": agent.policy_net.state_dict(),
                    "value_net_state_dict": agent.value_net.state_dict(),
                    "policy_optimizer_state_dict": agent.policy_optimizer.state_dict(),
                    "value_optimizer_state_dict": agent.value_optimizer.state_dict()
                } for agent_name, agent in agents.items()
            }
        }
        
        final_checkpoint_path = checkpointer.save_checkpoint(
            final_checkpoint_data, args.episodes, is_best=True
        )
        logger.info(f"Saved final checkpoint: {final_checkpoint_path}")
        
        logger.info("🎉 Training completed successfully!")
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
        logger.info("Cleanup completed")


if __name__ == "__main__":
    sys.exit(main())


