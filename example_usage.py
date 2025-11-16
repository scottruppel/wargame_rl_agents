#!/usr/bin/env python3
"""
Example Usage of Remote W4A Training System

This script demonstrates how to use the remote W4A training system
for both single-agent and multi-agent scenarios.

Author: Trident Island RL Team
Version: 1.0
Status: Phase 0 - Generic Infrastructure
"""

import sys
import logging
from pathlib import Path

# Add src to path
sys.path.append(str(Path(__file__).parent / "src"))

from src.envs.remote_w4a_env import RemoteW4AEnv, W4AConfig
from src.agents.ppo_agent import PPOAgent
from src.training.multi_agent_trainer import MultiAgentTrainer
from utils import setup_logging, load_config, create_experiment_dir


def example_single_agent():
    """Example of single-agent training."""
    print("=== Single Agent Example ===")
    
    # Setup logging
    logger = setup_logging()
    
    # Create environment
    env_config = W4AConfig(
        server_url="http://172.30.231.157:8000",
        faction="legacy"
    )
    
    try:
        env = RemoteW4AEnv(env_config, logger)
        logger.info(f"Environment created with agents: {env.get_agent_names()}")
        
        # Get first agent's spaces
        agent_name = env.get_agent_names()[0]
        action_space = env.get_action_space(agent_name)
        observation_space = env.get_observation_space(agent_name)
        
        # Create agent
        agent_config = {
            "hidden_sizes": [64, 64],
            "activation": "tanh",
            "learning_rate": 3e-4,
            "use_action_masking": True
        }
        
        agent = PPOAgent(
            action_space=action_space,
            observation_space=observation_space,
            config=agent_config,
            logger=logger
        )
        
        logger.info(f"Agent created: {agent.get_info()}")
        
        # Run a few episodes
        for episode in range(3):
            obs, info = env.reset()
            episode_reward = 0.0
            step_count = 0
            
            while step_count < 10:  # Limit steps for example
                # Get action
                action = agent.act(obs[agent_name], info.get(agent_name, {}))
                
                # Take step
                next_obs, rewards, terminated, truncated, info = env.step({agent_name: action})
                
                # Collect experience
                agent.collect_experience(
                    obs=obs[agent_name],
                    action=action,
                    reward=rewards[agent_name],
                    next_obs=next_obs[agent_name],
                    done=terminated[agent_name] or truncated[agent_name],
                    info=info.get(agent_name, {})
                )
                
                # Update state
                obs = next_obs
                episode_reward += rewards[agent_name]
                step_count += 1
                
                if terminated[agent_name] or truncated[agent_name]:
                    break
            
            # Update agent
            metrics = agent.update()
            if metrics:
                logger.info(f"Episode {episode}: Reward: {episode_reward:.2f}, Metrics: {metrics}")
            
            # Reset agent
            agent.reset()
        
        logger.info("Single agent example completed")
        
    except Exception as e:
        logger.error(f"Single agent example failed: {e}")
    finally:
        if 'env' in locals():
            env.close()


def example_multi_agent():
    """Example of multi-agent training."""
    print("=== Multi-Agent Example ===")
    
    # Setup logging
    logger = setup_logging()
    
    # Load configuration
    try:
        config = load_config("configs/remote_w4a_config.yaml")
        logger.info("Configuration loaded")
    except Exception as e:
        logger.error(f"Failed to load configuration: {e}")
        return
    
    # Create environment configuration
    env_config = W4AConfig(
        server_url="http://172.30.231.157:8000",
        faction="legacy"
    )
    
    # Create agent configurations
    agent_configs = {
        "default": {
            "hidden_sizes": [64, 64],
            "activation": "tanh",
            "learning_rate": 3e-4,
            "use_action_masking": True
        }
    }
    
    # Create trainer
    try:
        trainer = MultiAgentTrainer(
            env_config=env_config,
            agent_configs=agent_configs,
            training_config=config["training"],
            logger=logger
        )
        
        logger.info("Multi-agent trainer created")
        
        # Run a few episodes
        for episode in range(3):
            episode_rewards, episode_lengths = trainer.run_episode()
            
            logger.info(f"Episode {episode}: Rewards: {episode_rewards}, Lengths: {episode_lengths}")
            
            # Update agents
            trainer.update_agents()
        
        logger.info("Multi-agent example completed")
        
    except Exception as e:
        logger.error(f"Multi-agent example failed: {e}")
    finally:
        if 'trainer' in locals():
            trainer.close()


def example_training_script():
    """Example of using the training script."""
    print("=== Training Script Example ===")
    
    # This would be run from command line:
    # python train_remote_w4a.py --episodes 100 --learning-rate 1e-4
    
    print("To run the training script, use:")
    print("python train_remote_w4a.py --episodes 100 --learning-rate 1e-4")
    print("python train_remote_w4a.py --config configs/remote_w4a_config.yaml --faction legacy")
    print("python train_remote_w4a.py --help  # for all options")


def example_simple_agent():
    """Example of using the simple agent interface."""
    print("=== Simple Agent Example ===")
    
    # Setup logging
    logger = setup_logging()
    
    try:
        # Import simple agent
        from agent import create_agent
        
        # Create agent
        agent = create_agent(
            server_url="http://172.30.231.157:8000",
            faction="legacy"
        )
        
        logger.info(f"Simple agent created: {agent.get_info()}")
        
        # Run a few episodes
        for episode in range(3):
            obs, info = agent.env.reset()
            episode_reward = 0.0
            step_count = 0
            
            while step_count < 10:  # Limit steps for example
                # Get actions for all agents
                actions = agent.act(obs, info)
                
                # Take step
                next_obs, rewards, terminated, truncated, info = agent.env.step(actions)
                
                # Collect experience
                agent.collect_experience(obs, actions, rewards, next_obs, terminated, info)
                
                # Update state
                obs = next_obs
                episode_reward += sum(rewards.values())
                step_count += 1
                
                if all(terminated.values()) or all(truncated.values()):
                    break
            
            # Update agents
            metrics = agent.update()
            if metrics:
                logger.info(f"Episode {episode}: Reward: {episode_reward:.2f}, Metrics: {metrics}")
            
            # Reset agents
            agent.reset()
        
        logger.info("Simple agent example completed")
        
    except Exception as e:
        logger.error(f"Simple agent example failed: {e}")
    finally:
        if 'agent' in locals():
            agent.close()


def main():
    """Run all examples."""
    print("Remote W4A Training System Examples")
    print("=" * 50)
    
    # Check if server is available
    try:
        import requests
        response = requests.get("http://172.30.231.157:8000", timeout=5)
        print("✓ W4A server is accessible")
    except Exception as e:
        print(f"✗ W4A server is not accessible: {e}")
        print("Please ensure the server is running on http://172.30.231.157:8000")
        return
    
    # Run examples
    try:
        example_single_agent()
        print()
        
        example_multi_agent()
        print()
        
        example_training_script()
        print()
        
        example_simple_agent()
        print()
        
        print("All examples completed successfully!")
        
    except KeyboardInterrupt:
        print("\nExamples interrupted by user")
    except Exception as e:
        print(f"Examples failed: {e}")


if __name__ == "__main__":
    main()


