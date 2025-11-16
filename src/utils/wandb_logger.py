"""
WandB Integration for Trident Island RL Agent

This module provides comprehensive WandB integration for robust data collection,
monitoring, and analysis of the hierarchical RL system.

Author: Trident Island RL Team
Version: 1.0
Status: Phase 0 - Generic Infrastructure
"""

import wandb
import numpy as np
import torch
import os
import json
from typing import Dict, Any, List, Optional, Union
from pathlib import Path
import logging
from datetime import datetime

from src.utils.gpu_monitor import GPUMonitor


class WandBLogger:
    """
    Comprehensive WandB logger for hierarchical RL training.
    
    Features:
    - Multi-level logging (regime detection, tactical execution, system metrics)
    - GPU monitoring integration
    - Model artifact management
    - Experiment comparison
    - Real-time monitoring dashboard
    """
    
    def __init__(self, 
                 project_name: str = "trident-island-rl",
                 config: Optional[Dict[str, Any]] = None,
                 entity: Optional[str] = None,
                 tags: Optional[List[str]] = None,
                 offline: bool = False):
        """
        Initialize WandB logger.
        
        Args:
            project_name: WandB project name
            config: Configuration dictionary to log
            entity: WandB entity (username/team)
            tags: List of tags for experiment organization
            offline: Whether to run in offline mode
        """
        self.project_name = project_name
        self.config = config or {}
        self.entity = entity
        self.tags = tags or []
        self.offline = offline
        self.logger = logging.getLogger(__name__)
        
        # Initialize WandB
        self._init_wandb()
        
        # GPU monitoring
        self.gpu_monitor = None
        if self.config.get('device', {}).get('use_gpu', False):
            self.gpu_monitor = GPUMonitor(
                gpu_id=self.config.get('device', {}).get('gpu_id', 0)
            )
        
        # Metrics storage
        self.metrics_buffer = {}
        self.episode_metrics = {}
        self.regime_metrics = {}
        self.tactical_metrics = {}
        
        # Model artifacts
        self.model_artifacts = []
        
    def _init_wandb(self):
        """Initialize WandB run."""
        try:
            # Set offline mode if specified
            if self.offline:
                os.environ['WANDB_MODE'] = 'offline'
            
            # Initialize run
            self.run = wandb.init(
                project=self.project_name,
                config=self.config,
                entity=self.entity,
                tags=self.tags,
                name=f"trident-rl-{datetime.now().strftime('%Y%m%d-%H%M%S')}",
                reinit=True
            )
            
            self.logger.info(f"WandB initialized: {self.run.url}")
            
        except Exception as e:
            self.logger.error(f"Failed to initialize WandB: {e}")
            self.run = None
    
    def log_training_metrics(self, 
                           episode: int,
                           timestep: int,
                           episode_reward: float,
                           episode_length: int,
                           training_metrics: Dict[str, float],
                           regime_info: Optional[Dict[str, Any]] = None,
                           tactical_info: Optional[Dict[str, Any]] = None):
        """
        Log comprehensive training metrics.
        
        Args:
            episode: Current episode number
            timestep: Current timestep
            episode_reward: Episode reward
            episode_length: Episode length
            training_metrics: Training metrics (losses, etc.)
            regime_info: Regime detection information
            tactical_info: Tactical execution information
        """
        if not self.run or not wandb.run:
            return
        
        # Base training metrics
        metrics = {
            'episode': episode,
            'timestep': timestep,
            'episode_reward': episode_reward,
            'episode_length': episode_length,
            **training_metrics
        }
        
        # Add regime information
        if regime_info:
            metrics.update({
                f'regime_{k}': v for k, v in regime_info.items()
            })
        
        # Add tactical information
        if tactical_info:
            metrics.update({
                f'tactical_{k}': v for k, v in tactical_info.items()
            })
        
        # Add GPU metrics
        if self.gpu_monitor:
            gpu_info = self.gpu_monitor.get_gpu_info()
            if gpu_info:
                metrics.update({
                    'gpu_utilization': gpu_info.get('gpu_utilization_percent', 0),
                    'gpu_temperature': gpu_info.get('gpu_temperature_c', 0),
                    'gpu_memory_used': gpu_info.get('memory_used_mb', 0),
                    'gpu_power_draw': gpu_info.get('power_draw_w', 0)
                })
        
        # Log to WandB
        wandb.log(metrics, step=timestep)
        
        # Store in buffer for analysis
        self.metrics_buffer[episode] = metrics
    
    def log_regime_detection(self,
                           episode: int,
                           timestep: int,
                           regime_prediction: np.ndarray,
                           regime_confidence: float,
                           regime_ground_truth: Optional[int] = None,
                           regime_features: Optional[Dict[str, float]] = None):
        """
        Log regime detection metrics.
        
        Args:
            episode: Current episode
            timestep: Current timestep
            regime_prediction: Predicted regime probabilities
            regime_confidence: Confidence in prediction
            regime_ground_truth: Ground truth regime (if available)
            regime_features: Regime detection features
        """
        if not self.run or not wandb.run:
            return
        
        metrics = {
            'episode': episode,
            'timestep': timestep,
            'regime_confidence': regime_confidence,
            'regime_prediction': np.argmax(regime_prediction),
        }
        
        # Add individual regime probabilities
        for i, prob in enumerate(regime_prediction):
            metrics[f'regime_prob_{i}'] = float(prob)
        
        # Add ground truth if available
        if regime_ground_truth is not None:
            metrics['regime_ground_truth'] = regime_ground_truth
            metrics['regime_accuracy'] = float(regime_prediction[regime_ground_truth])
        
        # Add regime features
        if regime_features:
            metrics.update({
                f'regime_feature_{k}': v for k, v in regime_features.items()
            })
        
        wandb.log(metrics, step=timestep)
        
        # Store regime metrics
        self.regime_metrics[episode] = metrics
    
    def log_tactical_execution(self,
                             episode: int,
                             timestep: int,
                             agent_actions: Dict[str, Any],
                             agent_rewards: Dict[str, float],
                             coordination_metrics: Dict[str, float],
                             action_masks: Optional[Dict[str, np.ndarray]] = None):
        """
        Log tactical execution metrics.
        
        Args:
            episode: Current episode
            timestep: Current timestep
            agent_actions: Actions taken by each agent
            agent_rewards: Rewards received by each agent
            coordination_metrics: Multi-agent coordination metrics
            action_masks: Action masks for each agent
        """
        if not self.run or not wandb.run:
            return
        
        metrics = {
            'episode': episode,
            'timestep': timestep,
        }
        
        # Log agent-specific metrics
        for agent_id, reward in agent_rewards.items():
            metrics[f'agent_{agent_id}_reward'] = reward
        
        # Log coordination metrics
        metrics.update({
            f'coordination_{k}': v for k, v in coordination_metrics.items()
        })
        
        # Log action diversity
        if agent_actions:
            action_diversity = self._calculate_action_diversity(agent_actions)
            metrics['action_diversity'] = action_diversity
        
        # Log action mask statistics
        if action_masks:
            mask_stats = self._calculate_mask_statistics(action_masks)
            metrics.update({
                f'mask_{k}': v for k, v in mask_stats.items()
            })
        
        wandb.log(metrics, step=timestep)
        
        # Store tactical metrics
        self.tactical_metrics[episode] = metrics
    
    def log_heuristic_compliance(self,
                               episode: int,
                               timestep: int,
                               heuristic_scores: Dict[str, float],
                               guidance_strength: float,
                               compliance_metrics: Dict[str, float]):
        """
        Log heuristic compliance metrics.
        
        Args:
            episode: Current episode
            timestep: Current timestep
            heuristic_scores: Scores for each heuristic layer
            guidance_strength: Current guidance strength
            compliance_metrics: Compliance metrics
        """
        if not self.run or not wandb.run:
            return
        
        metrics = {
            'episode': episode,
            'timestep': timestep,
            'guidance_strength': guidance_strength,
        }
        
        # Add heuristic scores
        metrics.update({
            f'heuristic_{k}': v for k, v in heuristic_scores.items()
        })
        
        # Add compliance metrics
        metrics.update({
            f'compliance_{k}': v for k, v in compliance_metrics.items()
        })
        
        wandb.log(metrics, step=timestep)
    
    def log_risk_metrics(self,
                        episode: int,
                        timestep: int,
                        risk_measures: Dict[str, float],
                        regime_risk_profile: Dict[str, float],
                        cvar_metrics: Dict[str, float]):
        """
        Log risk-sensitive critic metrics.
        
        Args:
            episode: Current episode
            timestep: Current timestep
            risk_measures: Various risk measures
            regime_risk_profile: Risk profile for current regime
            cvar_metrics: Conditional Value at Risk metrics
        """
        if not self.run or not wandb.run:
            return
        
        metrics = {
            'episode': episode,
            'timestep': timestep,
        }
        
        # Add risk measures
        metrics.update({
            f'risk_{k}': v for k, v in risk_measures.items()
        })
        
        # Add regime risk profile
        metrics.update({
            f'regime_risk_{k}': v for k, v in regime_risk_profile.items()
        })
        
        # Add CVaR metrics
        metrics.update({
            f'cvar_{k}': v for k, v in cvar_metrics.items()
        })
        
        wandb.log(metrics, step=timestep)
    
    def log_model_artifacts(self,
                          model_path: str,
                          model_type: str,
                          metadata: Dict[str, Any],
                          aliases: Optional[List[str]] = None):
        """
        Log model artifacts to WandB.
        
        Args:
            model_path: Path to model file
            model_type: Type of model (regime_detector, tactical_executor, etc.)
            metadata: Model metadata
            aliases: Model aliases for versioning
        """
        if not self.run or not wandb.run:
            return
        
        try:
            artifact = wandb.Artifact(
                name=f"{model_type}_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
                type=model_type,
                metadata=metadata
            )
            
            artifact.add_file(model_path)
            
            if aliases:
                wandb.log_artifact(artifact, aliases=aliases)
            else:
                wandb.log_artifact(artifact)
            
            self.model_artifacts.append({
                'path': model_path,
                'type': model_type,
                'metadata': metadata,
                'aliases': aliases
            })
            
            self.logger.info(f"Logged model artifact: {model_type}")
            
        except Exception as e:
            self.logger.error(f"Failed to log model artifact: {e}")
    
    def log_hyperparameters(self, hyperparams: Dict[str, Any]):
        """Log hyperparameters to WandB."""
        if not self.run or not wandb.run:
            return
        
        wandb.config.update(hyperparams)
    
    def log_evaluation_results(self,
                             eval_episodes: int,
                             eval_rewards: List[float],
                             eval_lengths: List[int],
                             eval_metrics: Dict[str, float]):
        """
        Log evaluation results.
        
        Args:
            eval_episodes: Number of evaluation episodes
            eval_rewards: List of evaluation rewards
            eval_lengths: List of evaluation lengths
            eval_metrics: Additional evaluation metrics
        """
        if not self.run or not wandb.run:
            return
        
        metrics = {
            'eval_episodes': eval_episodes,
            'eval_mean_reward': np.mean(eval_rewards),
            'eval_std_reward': np.std(eval_rewards),
            'eval_mean_length': np.mean(eval_lengths),
            'eval_std_length': np.std(eval_lengths),
            **eval_metrics
        }
        
        wandb.log(metrics)
    
    def log_system_metrics(self, system_info: Dict[str, Any]):
        """Log system-level metrics."""
        if not self.run or not wandb.run:
            return
        
        wandb.log(system_info)
    
    def create_summary_plots(self):
        """Create summary plots for the experiment."""
        if not self.run or not wandb.run:
            return
        
        # Episode reward plot
        if self.metrics_buffer:
            episodes = list(self.metrics_buffer.keys())
            rewards = [self.metrics_buffer[ep]['episode_reward'] for ep in episodes]
            
            # Create data table for plotting
            data = [[ep, reward] for ep, reward in zip(episodes, rewards)]
            table = wandb.Table(data=data, columns=["episode", "reward"])
            
            wandb.log({
                "episode_rewards": wandb.plot.line(
                    table, "episode", "reward", title="Episode Rewards"
                )
            })
        
        # Regime detection accuracy plot
        if self.regime_metrics:
            episodes = list(self.regime_metrics.keys())
            accuracies = [self.regime_metrics[ep].get('regime_accuracy', 0) for ep in episodes]
            
            # Create data table for plotting
            data = [[ep, acc] for ep, acc in zip(episodes, accuracies)]
            table = wandb.Table(data=data, columns=["episode", "accuracy"])
            
            wandb.log({
                "regime_accuracy": wandb.plot.line(
                    table, "episode", "accuracy", title="Regime Detection Accuracy"
                )
            })
    
    def _calculate_action_diversity(self, agent_actions: Dict[str, Any]) -> float:
        """Calculate action diversity across agents."""
        if not agent_actions:
            return 0.0
        
        # Convert actions to hashable format for diversity calculation
        action_hashes = []
        for agent_id, action in agent_actions.items():
            if isinstance(action, dict):
                action_hash = hash(str(sorted(action.items())))
            else:
                action_hash = hash(str(action))
            action_hashes.append(action_hash)
        
        # Calculate diversity as unique actions / total actions
        unique_actions = len(set(action_hashes))
        total_actions = len(action_hashes)
        
        return unique_actions / total_actions if total_actions > 0 else 0.0
    
    def _calculate_mask_statistics(self, action_masks: Dict[str, np.ndarray]) -> Dict[str, float]:
        """Calculate action mask statistics."""
        stats = {}
        
        for agent_id, mask in action_masks.items():
            valid_actions = np.sum(mask)
            total_actions = len(mask)
            stats[f'agent_{agent_id}_valid_ratio'] = valid_actions / total_actions
            stats[f'agent_{agent_id}_invalid_ratio'] = 1 - (valid_actions / total_actions)
        
        return stats
    
    def save_experiment_summary(self, save_path: str):
        """Save experiment summary to file."""
        summary = {
            'project_name': self.project_name,
            'config': self.config,
            'metrics_summary': {
                'total_episodes': len(self.metrics_buffer),
                'regime_episodes': len(self.regime_metrics),
                'tactical_episodes': len(self.tactical_metrics),
            },
            'model_artifacts': self.model_artifacts,
            'wandb_url': self.run.url if self.run else None
        }
        
        with open(save_path, 'w') as f:
            json.dump(summary, f, indent=2)
        
        self.logger.info(f"Experiment summary saved to {save_path}")
    
    def finish(self):
        """Finish WandB run and cleanup."""
        if self.run:
            self.create_summary_plots()
            wandb.finish()
            self.logger.info("WandB run finished")
        
        if self.gpu_monitor:
            self.gpu_monitor.stop_monitoring()


class WandBExperimentManager:
    """
    Manager for organizing and comparing multiple experiments.
    """
    
    def __init__(self, project_name: str = "trident-island-rl"):
        self.project_name = project_name
        self.experiments = []
    
    def create_experiment(self,
                         name: str,
                         config: Dict[str, Any],
                         tags: Optional[List[str]] = None) -> WandBLogger:
        """Create a new experiment."""
        logger = WandBLogger(
            project_name=self.project_name,
            config=config,
            tags=tags
        )
        
        self.experiments.append({
            'name': name,
            'logger': logger,
            'config': config,
            'tags': tags
        })
        
        return logger
    
    def compare_experiments(self, metric: str = 'episode_reward'):
        """Compare experiments using WandB's built-in comparison tools."""
        # This would integrate with WandB's experiment comparison features
        pass
    
    def get_best_experiment(self, metric: str = 'episode_reward') -> Optional[Dict[str, Any]]:
        """Get the best performing experiment."""
        # This would analyze experiment results and return the best one
        pass
