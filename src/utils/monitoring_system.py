"""
Comprehensive Monitoring System for Trident Island RL Agent

This module provides real-time monitoring, visualization, and alerting
for the hierarchical RL system.

Author: Trident Island RL Team
Version: 1.0
Status: Phase 0 - Generic Infrastructure
"""

import numpy as np
import torch
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, Any, List, Optional, Tuple
import logging
from collections import deque, defaultdict
import json
from pathlib import Path
import time
from datetime import datetime, timedelta

from src.utils.wandb_logger import WandBLogger
from src.utils.gpu_monitor import GPUMonitor


class PerformanceMonitor:
    """
    Real-time performance monitoring for RL training.
    """
    
    def __init__(self, 
                 window_size: int = 100,
                 alert_thresholds: Optional[Dict[str, float]] = None):
        """
        Initialize performance monitor.
        
        Args:
            window_size: Size of sliding window for metrics
            alert_thresholds: Thresholds for performance alerts
        """
        self.window_size = window_size
        self.alert_thresholds = alert_thresholds or {
            'reward_drop': -0.1,
            'training_time': 10.0,  # seconds per episode
            'gpu_utilization': 95.0,
            'memory_usage': 90.0
        }
        
        self.logger = logging.getLogger(__name__)
        
        # Metrics storage
        self.metrics_history = defaultdict(lambda: deque(maxlen=window_size))
        self.episode_times = deque(maxlen=window_size)
        self.alerts = []
        
        # Performance tracking
        self.start_time = time.time()
        self.episode_start_time = None
        
    def start_episode(self):
        """Start timing an episode."""
        self.episode_start_time = time.time()
    
    def end_episode(self, episode_metrics: Dict[str, float]):
        """End episode timing and record metrics."""
        if self.episode_start_time is None:
            return
        
        episode_time = time.time() - self.episode_start_time
        self.episode_times.append(episode_time)
        
        # Record metrics
        for key, value in episode_metrics.items():
            self.metrics_history[key].append(value)
        
        # Check for alerts
        self._check_alerts(episode_metrics, episode_time)
        
        self.episode_start_time = None
    
    def _check_alerts(self, metrics: Dict[str, float], episode_time: float):
        """Check for performance alerts."""
        current_time = datetime.now()
        
        # Training time alert
        if episode_time > self.alert_thresholds['training_time']:
            self.alerts.append({
                'timestamp': current_time,
                'type': 'slow_training',
                'message': f'Episode took {episode_time:.2f}s (threshold: {self.alert_thresholds["training_time"]}s)',
                'severity': 'warning'
            })
        
        # Reward drop alert
        if 'episode_reward' in metrics:
            recent_rewards = list(self.metrics_history['episode_reward'])
            if len(recent_rewards) >= 10:
                recent_avg = np.mean(recent_rewards[-10:])
                older_avg = np.mean(recent_rewards[-20:-10]) if len(recent_rewards) >= 20 else recent_avg
                
                if recent_avg < older_avg * (1 + self.alert_thresholds['reward_drop']):
                    self.alerts.append({
                        'timestamp': current_time,
                        'type': 'reward_drop',
                        'message': f'Reward dropped from {older_avg:.2f} to {recent_avg:.2f}',
                        'severity': 'warning'
                    })
    
    def get_performance_summary(self) -> Dict[str, Any]:
        """Get current performance summary."""
        if not self.metrics_history:
            return {}
        
        summary = {}
        
        # Calculate statistics for each metric
        for metric, values in self.metrics_history.items():
            if values:
                summary[metric] = {
                    'current': values[-1],
                    'mean': np.mean(values),
                    'std': np.std(values),
                    'min': np.min(values),
                    'max': np.max(values),
                    'trend': self._calculate_trend(values)
                }
        
        # Episode timing
        if self.episode_times:
            summary['episode_timing'] = {
                'mean_time': np.mean(self.episode_times),
                'std_time': np.std(self.episode_times),
                'total_episodes': len(self.episode_times)
            }
        
        # Training efficiency
        total_time = time.time() - self.start_time
        if self.episode_times:
            summary['efficiency'] = {
                'episodes_per_hour': 3600 / np.mean(self.episode_times),
                'total_training_time': total_time,
                'episodes_completed': len(self.episode_times)
            }
        
        return summary
    
    def _calculate_trend(self, values: List[float]) -> str:
        """Calculate trend direction."""
        if len(values) < 5:
            return 'insufficient_data'
        
        # Convert to numpy array for proper slicing
        values_array = np.array(values)
        recent = np.mean(values_array[-5:])
        older = np.mean(values_array[-10:-5]) if len(values_array) >= 10 else np.mean(values_array[:-5])
        
        if recent > older * 1.05:
            return 'increasing'
        elif recent < older * 0.95:
            return 'decreasing'
        else:
            return 'stable'
    
    def get_alerts(self, severity: Optional[str] = None) -> List[Dict[str, Any]]:
        """Get alerts, optionally filtered by severity."""
        if severity:
            return [alert for alert in self.alerts if alert['severity'] == severity]
        return self.alerts
    
    def clear_alerts(self):
        """Clear all alerts."""
        self.alerts.clear()


class RegimeMonitor:
    """
    Specialized monitoring for regime detection performance.
    """
    
    def __init__(self, num_regimes: int = 5):
        """
        Initialize regime monitor.
        
        Args:
            num_regimes: Number of regimes to monitor
        """
        self.num_regimes = num_regimes
        self.logger = logging.getLogger(__name__)
        
        # Regime tracking
        self.regime_predictions = deque(maxlen=1000)
        self.regime_ground_truth = deque(maxlen=1000)
        self.regime_confidence = deque(maxlen=1000)
        self.regime_transitions = []
        
        # Performance metrics
        self.regime_accuracy_history = deque(maxlen=100)
        self.confusion_matrix = np.zeros((num_regimes, num_regimes))
        
    def log_regime_prediction(self,
                            prediction: int,
                            confidence: float,
                            ground_truth: Optional[int] = None,
                            previous_regime: Optional[int] = None):
        """
        Log regime prediction.
        
        Args:
            prediction: Predicted regime
            confidence: Prediction confidence
            ground_truth: Ground truth regime (if available)
            previous_regime: Previous regime for transition tracking
        """
        self.regime_predictions.append(prediction)
        self.regime_confidence.append(confidence)
        
        if ground_truth is not None:
            self.regime_ground_truth.append(ground_truth)
            
            # Update confusion matrix
            self.confusion_matrix[ground_truth, prediction] += 1
            
            # Calculate accuracy
            accuracy = 1.0 if prediction == ground_truth else 0.0
            self.regime_accuracy_history.append(accuracy)
        
        # Track regime transitions
        if previous_regime is not None and previous_regime != prediction:
            self.regime_transitions.append({
                'from': previous_regime,
                'to': prediction,
                'confidence': confidence,
                'timestamp': datetime.now()
            })
    
    def get_regime_metrics(self) -> Dict[str, Any]:
        """Get regime detection metrics."""
        metrics = {}
        
        # Accuracy metrics
        if self.regime_accuracy_history:
            metrics['accuracy'] = {
                'current': self.regime_accuracy_history[-1],
                'mean': np.mean(self.regime_accuracy_history),
                'std': np.std(self.regime_accuracy_history),
                'trend': self._calculate_trend(list(self.regime_accuracy_history))
            }
        
        # Confidence metrics
        if self.regime_confidence:
            metrics['confidence'] = {
                'mean': np.mean(self.regime_confidence),
                'std': np.std(self.regime_confidence),
                'min': np.min(self.regime_confidence),
                'max': np.max(self.regime_confidence)
            }
        
        # Regime distribution
        if self.regime_predictions:
            regime_counts = np.bincount(list(self.regime_predictions), minlength=self.num_regimes)
            regime_distribution = regime_counts / np.sum(regime_counts)
            metrics['regime_distribution'] = regime_distribution.tolist()
        
        # Transition analysis
        if self.regime_transitions:
            transition_matrix = np.zeros((self.num_regimes, self.num_regimes))
            for transition in self.regime_transitions[-100:]:  # Last 100 transitions
                transition_matrix[transition['from'], transition['to']] += 1
            
            metrics['transition_matrix'] = transition_matrix.tolist()
            metrics['transition_rate'] = len(self.regime_transitions) / len(self.regime_predictions) if self.regime_predictions else 0
        
        # Confusion matrix
        if np.sum(self.confusion_matrix) > 0:
            metrics['confusion_matrix'] = self.confusion_matrix.tolist()
            metrics['precision'] = self._calculate_precision()
            metrics['recall'] = self._calculate_recall()
            metrics['f1_score'] = self._calculate_f1_score()
        
        return metrics
    
    def _calculate_trend(self, values: List[float]) -> str:
        """Calculate trend direction."""
        if len(values) < 5:
            return 'insufficient_data'
        
        # Convert to numpy array for proper slicing
        values_array = np.array(values)
        recent = np.mean(values_array[-5:])
        older = np.mean(values_array[-10:-5]) if len(values_array) >= 10 else np.mean(values_array[:-5])
        
        if recent > older * 1.05:
            return 'increasing'
        elif recent < older * 0.95:
            return 'decreasing'
        else:
            return 'stable'
    
    def _calculate_precision(self) -> np.ndarray:
        """Calculate precision for each regime."""
        precision = np.zeros(self.num_regimes)
        for i in range(self.num_regimes):
            if np.sum(self.confusion_matrix[:, i]) > 0:
                precision[i] = self.confusion_matrix[i, i] / np.sum(self.confusion_matrix[:, i])
        return precision
    
    def _calculate_recall(self) -> np.ndarray:
        """Calculate recall for each regime."""
        recall = np.zeros(self.num_regimes)
        for i in range(self.num_regimes):
            if np.sum(self.confusion_matrix[i, :]) > 0:
                recall[i] = self.confusion_matrix[i, i] / np.sum(self.confusion_matrix[i, :])
        return recall
    
    def _calculate_f1_score(self) -> np.ndarray:
        """Calculate F1 score for each regime."""
        precision = self._calculate_precision()
        recall = self._calculate_recall()
        
        f1 = np.zeros(self.num_regimes)
        for i in range(self.num_regimes):
            if precision[i] + recall[i] > 0:
                f1[i] = 2 * precision[i] * recall[i] / (precision[i] + recall[i])
        return f1


class TacticalMonitor:
    """
    Specialized monitoring for tactical execution performance.
    """
    
    def __init__(self, num_agents: int = 4):
        """
        Initialize tactical monitor.
        
        Args:
            num_agents: Number of agents to monitor
        """
        self.num_agents = num_agents
        self.logger = logging.getLogger(__name__)
        
        # Agent tracking
        self.agent_rewards = defaultdict(lambda: deque(maxlen=100))
        self.agent_actions = defaultdict(lambda: deque(maxlen=100))
        self.coordination_metrics = deque(maxlen=100)
        
        # Action analysis
        self.action_diversity = deque(maxlen=100)
        self.action_consistency = deque(maxlen=100)
        
    def log_tactical_step(self,
                         agent_rewards: Dict[str, float],
                         agent_actions: Dict[str, Any],
                         coordination_score: float):
        """
        Log tactical execution step.
        
        Args:
            agent_rewards: Rewards for each agent
            agent_actions: Actions for each agent
            coordination_score: Multi-agent coordination score
        """
        # Log agent rewards
        for agent_id, reward in agent_rewards.items():
            self.agent_rewards[agent_id].append(reward)
        
        # Log agent actions
        for agent_id, action in agent_actions.items():
            self.agent_actions[agent_id].append(action)
        
        # Log coordination
        self.coordination_metrics.append(coordination_score)
        
        # Calculate action diversity
        action_hashes = [hash(str(action)) for action in agent_actions.values()]
        diversity = len(set(action_hashes)) / len(action_hashes) if action_hashes else 0
        self.action_diversity.append(diversity)
        
        # Calculate action consistency (how often agents take similar actions)
        if len(self.agent_actions[list(agent_actions.keys())[0]]) >= 2:
            consistency = self._calculate_action_consistency(agent_actions)
            self.action_consistency.append(consistency)
    
    def _calculate_action_consistency(self, current_actions: Dict[str, Any]) -> float:
        """Calculate action consistency across agents."""
        if len(current_actions) < 2:
            return 1.0
        
        # Convert actions to comparable format
        action_vectors = []
        for agent_id, action in current_actions.items():
            if isinstance(action, dict):
                # Flatten dict action
                vector = []
                for key, value in sorted(action.items()):
                    if isinstance(value, (int, float)):
                        vector.append(float(value))
                    elif isinstance(value, np.ndarray):
                        vector.extend(value.flatten().tolist())
                action_vectors.append(vector)
            else:
                action_vectors.append([float(action)])
        
        # Calculate pairwise similarities
        similarities = []
        for i in range(len(action_vectors)):
            for j in range(i + 1, len(action_vectors)):
                sim = self._cosine_similarity(action_vectors[i], action_vectors[j])
                similarities.append(sim)
        
        return np.mean(similarities) if similarities else 0.0
    
    def _cosine_similarity(self, vec1: List[float], vec2: List[float]) -> float:
        """Calculate cosine similarity between two vectors."""
        if not vec1 or not vec2:
            return 0.0
        
        # Pad vectors to same length
        max_len = max(len(vec1), len(vec2))
        vec1_padded = vec1 + [0.0] * (max_len - len(vec1))
        vec2_padded = vec2 + [0.0] * (max_len - len(vec2))
        
        # Calculate cosine similarity
        dot_product = sum(a * b for a, b in zip(vec1_padded, vec2_padded))
        norm1 = sum(a * a for a in vec1_padded) ** 0.5
        norm2 = sum(b * b for b in vec2_padded) ** 0.5
        
        if norm1 == 0 or norm2 == 0:
            return 0.0
        
        return dot_product / (norm1 * norm2)
    
    def get_tactical_metrics(self) -> Dict[str, Any]:
        """Get tactical execution metrics."""
        metrics = {}
        
        # Agent performance
        agent_metrics = {}
        for agent_id in range(self.num_agents):
            agent_key = f'agent_{agent_id}'
            if agent_key in self.agent_rewards:
                rewards = list(self.agent_rewards[agent_key])
                agent_metrics[agent_key] = {
                    'mean_reward': np.mean(rewards),
                    'std_reward': np.std(rewards),
                    'min_reward': np.min(rewards),
                    'max_reward': np.max(rewards),
                    'trend': self._calculate_trend(rewards)
                }
        metrics['agent_performance'] = agent_metrics
        
        # Coordination metrics
        if self.coordination_metrics:
            metrics['coordination'] = {
                'mean_score': np.mean(self.coordination_metrics),
                'std_score': np.std(self.coordination_metrics),
                'trend': self._calculate_trend(list(self.coordination_metrics))
            }
        
        # Action analysis
        if self.action_diversity:
            metrics['action_diversity'] = {
                'mean': np.mean(self.action_diversity),
                'std': np.std(self.action_diversity),
                'trend': self._calculate_trend(list(self.action_diversity))
            }
        
        if self.action_consistency:
            metrics['action_consistency'] = {
                'mean': np.mean(self.action_consistency),
                'std': np.std(self.action_consistency),
                'trend': self._calculate_trend(list(self.action_consistency))
            }
        
        return metrics
    
    def _calculate_trend(self, values: List[float]) -> str:
        """Calculate trend direction."""
        if len(values) < 5:
            return 'insufficient_data'
        
        # Convert to numpy array for proper slicing
        values_array = np.array(values)
        recent = np.mean(values_array[-5:])
        older = np.mean(values_array[-10:-5]) if len(values_array) >= 10 else np.mean(values_array[:-5])
        
        if recent > older * 1.05:
            return 'increasing'
        elif recent < older * 0.95:
            return 'decreasing'
        else:
            return 'stable'


class ComprehensiveMonitor:
    """
    Comprehensive monitoring system that integrates all monitoring components.
    """
    
    def __init__(self,
                 config: Dict[str, Any],
                 wandb_logger: Optional[WandBLogger] = None,
                 gpu_monitor: Optional[GPUMonitor] = None):
        """
        Initialize comprehensive monitor.
        
        Args:
            config: Configuration dictionary
            wandb_logger: WandB logger instance
            gpu_monitor: GPU monitor instance
        """
        self.config = config
        self.wandb_logger = wandb_logger
        self.gpu_monitor = gpu_monitor
        
        # Initialize monitoring components
        self.performance_monitor = PerformanceMonitor(
            window_size=config.get('monitoring', {}).get('window_size', 100),
            alert_thresholds=config.get('monitoring', {}).get('alert_thresholds')
        )
        
        self.regime_monitor = RegimeMonitor(
            num_regimes=config.get('regime_detection', {}).get('num_regimes', 5)
        )
        
        self.tactical_monitor = TacticalMonitor(
            num_agents=config.get('tactical_execution', {}).get('num_agents', 4)
        )
        
        self.logger = logging.getLogger(__name__)
        
        # Monitoring state
        self.monitoring_active = False
        self.monitoring_thread = None
        
    def start_monitoring(self):
        """Start comprehensive monitoring."""
        self.monitoring_active = True
        self.logger.info("Comprehensive monitoring started")
    
    def stop_monitoring(self):
        """Stop comprehensive monitoring."""
        self.monitoring_active = False
        self.logger.info("Comprehensive monitoring stopped")
    
    def log_training_step(self,
                         episode: int,
                         timestep: int,
                         episode_metrics: Dict[str, float],
                         regime_info: Optional[Dict[str, Any]] = None,
                         tactical_info: Optional[Dict[str, Any]] = None):
        """
        Log comprehensive training step.
        
        Args:
            episode: Current episode
            timestep: Current timestep
            episode_metrics: Episode metrics
            regime_info: Regime detection information
            tactical_info: Tactical execution information
        """
        # Performance monitoring
        self.performance_monitor.end_episode(episode_metrics)
        
        # Regime monitoring
        if regime_info:
            self.regime_monitor.log_regime_prediction(
                prediction=regime_info.get('prediction'),
                confidence=regime_info.get('confidence', 0.0),
                ground_truth=regime_info.get('ground_truth'),
                previous_regime=regime_info.get('previous_regime')
            )
        
        # Tactical monitoring
        if tactical_info:
            self.tactical_monitor.log_tactical_step(
                agent_rewards=tactical_info.get('agent_rewards', {}),
                agent_actions=tactical_info.get('agent_actions', {}),
                coordination_score=tactical_info.get('coordination_score', 0.0)
            )
        
        # Log to WandB
        if self.wandb_logger:
            self.wandb_logger.log_training_metrics(
                episode=episode,
                timestep=timestep,
                episode_reward=episode_metrics.get('episode_reward', 0.0),
                episode_length=episode_metrics.get('episode_length', 0),
                training_metrics=episode_metrics,
                regime_info=regime_info,
                tactical_info=tactical_info
            )
    
    def get_comprehensive_metrics(self) -> Dict[str, Any]:
        """Get comprehensive monitoring metrics."""
        metrics = {
            'performance': self.performance_monitor.get_performance_summary(),
            'regime': self.regime_monitor.get_regime_metrics(),
            'tactical': self.tactical_monitor.get_tactical_metrics(),
            'system': self._get_system_metrics()
        }
        
        return metrics
    
    def _get_system_metrics(self) -> Dict[str, Any]:
        """Get system-level metrics."""
        metrics = {}
        
        # GPU metrics
        if self.gpu_monitor:
            gpu_info = self.gpu_monitor.get_gpu_info()
            if gpu_info:
                metrics['gpu'] = gpu_info
        
        # Memory usage
        import psutil
        process = psutil.Process()
        metrics['memory'] = {
            'rss_mb': process.memory_info().rss / 1024 / 1024,
            'vms_mb': process.memory_info().vms / 1024 / 1024,
            'percent': process.memory_percent()
        }
        
        # CPU usage
        metrics['cpu'] = {
            'percent': process.cpu_percent(),
            'num_threads': process.num_threads()
        }
        
        return metrics
    
    def get_alerts(self) -> List[Dict[str, Any]]:
        """Get all monitoring alerts."""
        alerts = []
        
        # Performance alerts
        alerts.extend(self.performance_monitor.get_alerts())
        
        # Add system alerts
        system_metrics = self._get_system_metrics()
        if 'gpu' in system_metrics:
            gpu_util = system_metrics['gpu'].get('gpu_utilization_percent', 0)
            if gpu_util > 95:
                alerts.append({
                    'timestamp': datetime.now(),
                    'type': 'high_gpu_usage',
                    'message': f'GPU utilization at {gpu_util:.1f}%',
                    'severity': 'warning'
                })
        
        return alerts
    
    def save_monitoring_report(self, save_path: str):
        """Save comprehensive monitoring report."""
        report = {
            'timestamp': datetime.now().isoformat(),
            'config': self.config,
            'metrics': self.get_comprehensive_metrics(),
            'alerts': self.get_alerts(),
            'performance_summary': self.performance_monitor.get_performance_summary()
        }
        
        with open(save_path, 'w') as f:
            json.dump(report, f, indent=2)
        
        self.logger.info(f"Monitoring report saved to {save_path}")
    
    def create_visualization_dashboard(self, save_path: str):
        """Create visualization dashboard."""
        # This would create comprehensive plots and dashboards
        # For now, we'll create a simple summary
        metrics = self.get_comprehensive_metrics()
        
        # Create plots (this would be expanded with actual plotting)
        dashboard_data = {
            'timestamp': datetime.now().isoformat(),
            'metrics': metrics,
            'summary': self._create_summary_report()
        }
        
        with open(save_path, 'w') as f:
            json.dump(dashboard_data, f, indent=2)
        
        self.logger.info(f"Visualization dashboard saved to {save_path}")
    
    def _create_summary_report(self) -> Dict[str, Any]:
        """Create summary report."""
        metrics = self.get_comprehensive_metrics()
        
        summary = {
            'training_status': 'active' if self.monitoring_active else 'inactive',
            'total_episodes': len(self.performance_monitor.metrics_history.get('episode_reward', [])),
            'current_performance': metrics.get('performance', {}).get('episode_reward', {}).get('current', 0),
            'regime_accuracy': metrics.get('regime', {}).get('accuracy', {}).get('mean', 0),
            'coordination_score': metrics.get('tactical', {}).get('coordination', {}).get('mean_score', 0),
            'alerts_count': len(self.get_alerts())
        }
        
        return summary
