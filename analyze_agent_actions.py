#!/usr/bin/env python3
"""
Agent Action Analysis Tool

This tool analyzes what the hierarchical agents are doing during training:
1. Logs detailed action information for each step
2. Tracks regime transitions and decision patterns
3. Provides action statistics and visualizations
4. Saves action logs for later analysis

Author: Trident Island RL Team
Version: 1.0
Status: Action Analysis Ready
"""

import argparse
import logging
import sys
import time
import json
import numpy as np
from pathlib import Path
from typing import Dict, Any, List, Optional
from collections import defaultdict, Counter
import matplotlib.pyplot as plt
import pandas as pd

# Add src to path
sys.path.append(str(Path(__file__).parent / "src"))

from src.envs.hierarchical_w4a_env import HierarchicalW4AEnv
from src.envs.http_w4a_env import W4AConfig
from src.agents.trident_hierarchical_agent import TridentHierarchicalAgent

class ActionAnalyzer:
    """
    Analyzes agent actions and provides detailed insights.
    """
    
    def __init__(self, log_dir: str = "logs/action_analysis"):
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        
        # Action tracking
        self.action_log = []
        self.regime_log = []
        self.step_log = []
        
        # Statistics
        self.action_stats = defaultdict(list)
        self.regime_stats = defaultdict(int)
        self.step_stats = defaultdict(list)
        
        # Setup logging
        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
            handlers=[
                logging.FileHandler(self.log_dir / "action_analysis.log"),
                logging.StreamHandler()
            ]
        )
        self.logger = logging.getLogger("ActionAnalyzer")
    
    def log_action(self, step: int, obs: np.ndarray, action: np.ndarray, 
                   reward: float, regime_info: Dict[str, Any], info: Dict[str, Any]):
        """
        Log detailed action information for analysis.
        
        Args:
            step: Current step number
            obs: Observation array
            action: Action array (13 dimensions)
            reward: Reward received
            regime_info: Regime detection information
            info: Environment info
        """
        # Parse action components
        action_parsed = self._parse_action(action)
        
        # Create action log entry
        action_entry = {
            'step': step,
            'timestamp': time.time(),
            'regime_id': regime_info.get('predicted_regime', 0),
            'regime_name': regime_info.get('regime_name', 'unknown'),
            'regime_confidence': regime_info.get('confidence', 0.0),
            'action_raw': action.tolist(),
            'action_parsed': action_parsed,
            'reward': reward,
            'obs_summary': self._summarize_observation(obs),
            'info': info
        }
        
        # Store logs
        self.action_log.append(action_entry)
        self.regime_log.append({
            'step': step,
            'regime_id': regime_info.get('predicted_regime', 0),
            'regime_name': regime_info.get('regime_name', 'unknown'),
            'confidence': regime_info.get('confidence', 0.0)
        })
        
        # Update statistics
        self.action_stats['rewards'].append(reward)
        self.action_stats['regime_confidences'].append(regime_info.get('confidence', 0.0))
        self.regime_stats[regime_info.get('regime_name', 'unknown')] += 1
        
        # Log to console every 50 steps
        if step % 50 == 0:
            self.logger.info(
                f"Step {step:4d} | "
                f"Regime: {regime_info.get('regime_name', 'unknown'):15s} | "
                f"Confidence: {regime_info.get('confidence', 0.0):.3f} | "
                f"Reward: {reward:6.2f} | "
                f"Action: {action_parsed['action_type']:8s} | "
                f"Entity: {action_parsed['entity_id']:2d} | "
                f"Target: {action_parsed['target_group_id']:2d}"
            )
    
    def _parse_action(self, action: np.ndarray) -> Dict[str, Any]:
        """
        Parse the 13-dimensional action array into meaningful components.
        
        Args:
            action: 13-dimensional action array
        
        Returns:
            parsed_action: Dictionary with parsed action components
        """
        # Action type mapping (based on your architecture)
        action_types = [
            'noop', 'move', 'engage', 'patrol', 'defend', 
            'stealth', 'sensing', 'refuel', 'evade'
        ]
        
        # Parse action components
        action_type_idx = int(action[0] * 8)  # 0-7
        entity_id = int(action[1] * 19)       # 0-19
        move_center_grid = int(action[2] * 99)  # 0-99
        move_short_axis = int(action[3] * 19)   # 0-19
        move_long_axis = int(action[4] * 19)    # 0-19
        move_angle = int(action[5] * 359)       # 0-359
        target_group_id = int(action[6] * 49)   # 0-49
        weapon_selection = int(action[7] * 14)  # 0-14
        weapon_usage = int(action[8] * 2)       # 0-2
        weapon_engagement = int(action[9] * 3)  # 0-3
        stealth_enabled = int(action[10] * 1)   # 0-1
        sensing_position = int(action[11] * 100) # 0-100
        refuel_target = int(action[12] * 99)    # 0-99
        
        return {
            'action_type': action_types[action_type_idx] if action_type_idx < len(action_types) else 'unknown',
            'entity_id': entity_id,
            'move_center_grid': move_center_grid,
            'move_short_axis_km': move_short_axis,
            'move_long_axis_km': move_long_axis,
            'move_axis_angle': move_angle,
            'target_group_id': target_group_id,
            'weapon_selection': weapon_selection,
            'weapon_usage': weapon_usage,
            'weapon_engagement': weapon_engagement,
            'stealth_enabled': bool(stealth_enabled),
            'sensing_position_grid': sensing_position,
            'refuel_target_id': refuel_target
        }
    
    def _summarize_observation(self, obs: np.ndarray) -> Dict[str, Any]:
        """
        Summarize observation for logging.
        
        Args:
            obs: Observation array
        
        Returns:
            summary: Dictionary with observation summary
        """
        return {
            'obs_shape': obs.shape,
            'obs_mean': float(np.mean(obs)),
            'obs_std': float(np.std(obs)),
            'obs_min': float(np.min(obs)),
            'obs_max': float(np.max(obs)),
            'non_zero_count': int(np.count_nonzero(obs))
        }
    
    def analyze_episode(self, episode_num: int) -> Dict[str, Any]:
        """
        Analyze a complete episode and generate insights.
        
        Args:
            episode_num: Episode number
        
        Returns:
            analysis: Dictionary with episode analysis
        """
        if not self.action_log:
            return {}
        
        # Episode statistics
        total_steps = len(self.action_log)
        total_reward = sum(entry['reward'] for entry in self.action_log)
        avg_reward = total_reward / total_steps if total_steps > 0 else 0
        
        # Regime analysis
        regime_transitions = self._analyze_regime_transitions()
        regime_distribution = dict(Counter(entry['regime_name'] for entry in self.regime_log))
        
        # Action analysis
        action_distribution = dict(Counter(entry['action_parsed']['action_type'] for entry in self.action_log))
        entity_usage = dict(Counter(entry['action_parsed']['entity_id'] for entry in self.action_log))
        target_usage = dict(Counter(entry['action_parsed']['target_group_id'] for entry in self.action_log))
        
        # Create analysis
        analysis = {
            'episode': episode_num,
            'total_steps': total_steps,
            'total_reward': total_reward,
            'avg_reward': avg_reward,
            'regime_transitions': regime_transitions,
            'regime_distribution': regime_distribution,
            'action_distribution': action_distribution,
            'entity_usage': entity_usage,
            'target_usage': target_usage,
            'regime_confidence_stats': {
                'mean': np.mean(self.action_stats['regime_confidences']),
                'std': np.std(self.action_stats['regime_confidences']),
                'min': np.min(self.action_stats['regime_confidences']),
                'max': np.max(self.action_stats['regime_confidences'])
            }
        }
        
        # Log analysis
        self.logger.info(f"Episode {episode_num} Analysis:")
        self.logger.info(f"  Steps: {total_steps}, Reward: {total_reward:.2f}, Avg: {avg_reward:.3f}")
        self.logger.info(f"  Regimes: {regime_distribution}")
        self.logger.info(f"  Actions: {action_distribution}")
        self.logger.info(f"  Regime Confidence: {analysis['regime_confidence_stats']['mean']:.3f} ± {analysis['regime_confidence_stats']['std']:.3f}")
        
        return analysis
    
    def _analyze_regime_transitions(self) -> List[Dict[str, Any]]:
        """
        Analyze regime transitions during the episode.
        
        Returns:
            transitions: List of regime transitions
        """
        transitions = []
        prev_regime = None
        
        for entry in self.regime_log:
            current_regime = entry['regime_name']
            if prev_regime is not None and current_regime != prev_regime:
                transitions.append({
                    'step': entry['step'],
                    'from_regime': prev_regime,
                    'to_regime': current_regime,
                    'confidence': entry['confidence']
                })
            prev_regime = current_regime
        
        return transitions
    
    def save_analysis(self, episode_num: int):
        """
        Save detailed analysis to files.
        
        Args:
            episode_num: Episode number
        """
        # Save action log
        action_log_path = self.log_dir / f"episode_{episode_num}_actions.json"
        with open(action_log_path, 'w') as f:
            json.dump(self.action_log, f, indent=2)
        
        # Save regime log
        regime_log_path = self.log_dir / f"episode_{episode_num}_regimes.json"
        with open(regime_log_path, 'w') as f:
            json.dump(self.regime_log, f, indent=2)
        
        # Save analysis
        analysis = self.analyze_episode(episode_num)
        analysis_path = self.log_dir / f"episode_{episode_num}_analysis.json"
        with open(analysis_path, 'w') as f:
            json.dump(analysis, f, indent=2)
        
        # Create visualizations
        self._create_visualizations(episode_num, analysis)
        
        self.logger.info(f"Analysis saved for episode {episode_num}")
    
    def _create_visualizations(self, episode_num: int, analysis: Dict[str, Any]):
        """
        Create visualizations for the episode analysis.
        
        Args:
            episode_num: Episode number
            analysis: Episode analysis data
        """
        try:
            # Create figure with subplots
            fig, axes = plt.subplots(2, 2, figsize=(15, 10))
            fig.suptitle(f'Episode {episode_num} Analysis', fontsize=16)
            
            # 1. Reward over time
            rewards = [entry['reward'] for entry in self.action_log]
            axes[0, 0].plot(rewards)
            axes[0, 0].set_title('Reward Over Time')
            axes[0, 0].set_xlabel('Step')
            axes[0, 0].set_ylabel('Reward')
            axes[0, 0].grid(True)
            
            # 2. Regime distribution
            regime_names = list(analysis['regime_distribution'].keys())
            regime_counts = list(analysis['regime_distribution'].values())
            axes[0, 1].bar(regime_names, regime_counts)
            axes[0, 1].set_title('Regime Distribution')
            axes[0, 1].set_xlabel('Regime')
            axes[0, 1].set_ylabel('Count')
            axes[0, 1].tick_params(axis='x', rotation=45)
            
            # 3. Action distribution
            action_names = list(analysis['action_distribution'].keys())
            action_counts = list(analysis['action_distribution'].values())
            axes[1, 0].bar(action_names, action_counts)
            axes[1, 0].set_title('Action Distribution')
            axes[1, 0].set_xlabel('Action Type')
            axes[1, 0].set_ylabel('Count')
            axes[1, 0].tick_params(axis='x', rotation=45)
            
            # 4. Regime confidence over time
            confidences = [entry['regime_confidence'] for entry in self.action_log]
            axes[1, 1].plot(confidences)
            axes[1, 1].set_title('Regime Confidence Over Time')
            axes[1, 1].set_xlabel('Step')
            axes[1, 1].set_ylabel('Confidence')
            axes[1, 1].grid(True)
            
            plt.tight_layout()
            
            # Save plot
            plot_path = self.log_dir / f"episode_{episode_num}_analysis.png"
            plt.savefig(plot_path, dpi=150, bbox_inches='tight')
            plt.close()
            
            self.logger.info(f"Visualizations saved: {plot_path}")
            
        except Exception as e:
            self.logger.warning(f"Failed to create visualizations: {e}")
    
    def reset(self):
        """Reset analyzer for new episode."""
        self.action_log = []
        self.regime_log = []
        self.step_log = []
        self.action_stats = defaultdict(list)
        self.regime_stats = defaultdict(int)
        self.step_stats = defaultdict(list)

def run_action_analysis(server_url: str, faction: str, max_steps: int, episodes: int):
    """
    Run action analysis on the hierarchical agent.
    
    Args:
        server_url: W4A server URL
        faction: Faction to analyze
        max_steps: Maximum steps per episode
        episodes: Number of episodes to analyze
    """
    # Create analyzer
    analyzer = ActionAnalyzer()
    
    # Create environment
    env_config = W4AConfig(
        server_url=server_url,
        timeout=30.0,
        max_retries=3,
        retry_delay=1.0,
        faction=faction,
        action_mode="rl"
    )
    
    env = HierarchicalW4AEnv(env_config)
    
    # Create agent
    agent_config = {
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
        }
    }
    
    agent = TridentHierarchicalAgent(
        action_space=env.action_space,
        observation_space=env.observation_space,
        config=agent_config
    )
    
    analyzer.logger.info("Starting action analysis...")
    
    try:
        # Create environment on server
        if not env.create():
            analyzer.logger.error("Failed to create environment on server")
            return
        
        # Run episodes
        for episode in range(episodes):
            analyzer.logger.info(f"Starting episode {episode + 1}/{episodes}")
            analyzer.reset()
            
            # Reset environment
            obs, info = env.reset()
            episode_reward = 0.0
            step_count = 0
            
            # Episode loop
            while step_count < max_steps:
                try:
                    # Get action from agent
                    action = agent.act(obs, info)
                    
                    # Get regime information
                    regime_info = agent.regime_detector.detect_regime(obs, info)
                    
                    # Step environment
                    next_obs, reward, terminated, truncated, next_info = env.step(action)
                    done = terminated or truncated
                    
                    # Log action
                    analyzer.log_action(
                        step=step_count,
                        obs=obs,
                        action=action,
                        reward=reward,
                        regime_info=regime_info,
                        info=info
                    )
                    
                    # Update metrics
                    episode_reward += reward
                    step_count += 1
                    
                    # Update observation
                    obs = next_obs
                    info = next_info
                    
                    # Check for episode termination
                    if done:
                        break
                        
                except Exception as e:
                    analyzer.logger.warning(f"Step {step_count} failed: {e}")
                    break
            
            # Analyze and save episode
            analyzer.save_analysis(episode + 1)
            analyzer.logger.info(f"Episode {episode + 1} completed: {step_count} steps, {episode_reward:.2f} reward")
            
            # Wait between episodes
            time.sleep(2)
    
    except Exception as e:
        analyzer.logger.error(f"Analysis failed: {e}")
    finally:
        env.close()

def main():
    """Main function."""
    parser = argparse.ArgumentParser(description="Analyze hierarchical agent actions")
    parser.add_argument("--server-url", default="http://192.168.4.29:8000", help="W4A server URL")
    parser.add_argument("--faction", default="legacy", choices=["legacy", "dynasty"], help="Faction to analyze")
    parser.add_argument("--max-steps", type=int, default=1500, help="Maximum steps per episode")
    parser.add_argument("--episodes", type=int, default=2, help="Number of episodes to analyze")
    parser.add_argument("--log-dir", default="logs/action_analysis", help="Directory for analysis logs")
    
    args = parser.parse_args()
    
    run_action_analysis(
        server_url=args.server_url,
        faction=args.faction,
        max_steps=args.max_steps,
        episodes=args.episodes
    )

if __name__ == "__main__":
    main()


