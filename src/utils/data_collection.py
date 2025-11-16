"""
Data Collection and Analysis System for Trident Island RL Agent

This module provides comprehensive data collection, storage, and analysis
capabilities for the hierarchical RL system.

Author: Trident Island RL Team
Version: 1.0
Status: Phase 0 - Generic Infrastructure
"""

import numpy as np
import torch
import pandas as pd
import h5py
import json
import pickle
from typing import Dict, Any, List, Optional, Tuple, Union
import logging
from pathlib import Path
from datetime import datetime
import sqlite3
from collections import defaultdict, deque
import threading
import queue

from src.utils.wandb_logger import WandBLogger


class DataCollector:
    """
    Comprehensive data collector for RL training data.
    """
    
    def __init__(self,
                 storage_path: str,
                 buffer_size: int = 10000,
                 save_frequency: int = 1000,
                 compression: str = 'gzip'):
        """
        Initialize data collector.
        
        Args:
            storage_path: Path to store collected data
            buffer_size: Size of in-memory buffer
            save_frequency: Frequency of saving to disk
            compression: Compression method for storage
        """
        self.storage_path = Path(storage_path)
        self.storage_path.mkdir(parents=True, exist_ok=True)
        
        self.buffer_size = buffer_size
        self.save_frequency = save_frequency
        self.compression = compression
        
        self.logger = logging.getLogger(__name__)
        
        # Data buffers
        self.episode_buffer = deque(maxlen=buffer_size)
        self.timestep_buffer = deque(maxlen=buffer_size)
        self.regime_buffer = deque(maxlen=buffer_size)
        self.tactical_buffer = deque(maxlen=buffer_size)
        self.system_buffer = deque(maxlen=buffer_size)
        
        # Threading for async data collection
        self.data_queue = queue.Queue(maxsize=10000)
        self.collection_thread = None
        self.running = False
        
        # Statistics
        self.collection_stats = {
            'episodes_collected': 0,
            'timesteps_collected': 0,
            'regime_samples_collected': 0,
            'tactical_samples_collected': 0,
            'system_samples_collected': 0,
            'last_save_time': None,
            'total_storage_size': 0
        }
        
    def start_collection(self):
        """Start data collection."""
        self.running = True
        self.collection_thread = threading.Thread(target=self._collection_worker)
        self.collection_thread.start()
        self.logger.info("Data collection started")
    
    def stop_collection(self):
        """Stop data collection."""
        self.running = False
        if self.collection_thread:
            self.collection_thread.join()
        self.logger.info("Data collection stopped")
    
    def collect_episode_data(self,
                           episode: int,
                           episode_data: Dict[str, Any],
                           metadata: Optional[Dict[str, Any]] = None):
        """
        Collect episode-level data.
        
        Args:
            episode: Episode number
            episode_data: Episode data dictionary
            metadata: Additional metadata
        """
        data_entry = {
            'episode': episode,
            'timestamp': datetime.now().isoformat(),
            'data': episode_data,
            'metadata': metadata or {}
        }
        
        if self.running:
            self.data_queue.put(('episode', data_entry))
        else:
            self.episode_buffer.append(data_entry)
            self.collection_stats['episodes_collected'] += 1
    
    def collect_timestep_data(self,
                            episode: int,
                            timestep: int,
                            timestep_data: Dict[str, Any],
                            metadata: Optional[Dict[str, Any]] = None):
        """
        Collect timestep-level data.
        
        Args:
            episode: Episode number
            timestep: Timestep number
            timestep_data: Timestep data dictionary
            metadata: Additional metadata
        """
        data_entry = {
            'episode': episode,
            'timestep': timestep,
            'timestamp': datetime.now().isoformat(),
            'data': timestep_data,
            'metadata': metadata or {}
        }
        
        if self.running:
            self.data_queue.put(('timestep', data_entry))
        else:
            self.timestep_buffer.append(data_entry)
            self.collection_stats['timesteps_collected'] += 1
    
    def collect_regime_data(self,
                           episode: int,
                           timestep: int,
                           regime_data: Dict[str, Any],
                           metadata: Optional[Dict[str, Any]] = None):
        """
        Collect regime detection data.
        
        Args:
            episode: Episode number
            timestep: Timestep number
            regime_data: Regime detection data
            metadata: Additional metadata
        """
        data_entry = {
            'episode': episode,
            'timestep': timestep,
            'timestamp': datetime.now().isoformat(),
            'data': regime_data,
            'metadata': metadata or {}
        }
        
        if self.running:
            self.data_queue.put(('regime', data_entry))
        else:
            self.regime_buffer.append(data_entry)
            self.collection_stats['regime_samples_collected'] += 1
    
    def collect_tactical_data(self,
                            episode: int,
                            timestep: int,
                            tactical_data: Dict[str, Any],
                            metadata: Optional[Dict[str, Any]] = None):
        """
        Collect tactical execution data.
        
        Args:
            episode: Episode number
            timestep: Timestep number
            tactical_data: Tactical execution data
            metadata: Additional metadata
        """
        data_entry = {
            'episode': episode,
            'timestep': timestep,
            'timestamp': datetime.now().isoformat(),
            'data': tactical_data,
            'metadata': metadata or {}
        }
        
        if self.running:
            self.data_queue.put(('tactical', data_entry))
        else:
            self.tactical_buffer.append(data_entry)
            self.collection_stats['tactical_samples_collected'] += 1
    
    def collect_system_data(self,
                           system_data: Dict[str, Any],
                           metadata: Optional[Dict[str, Any]] = None):
        """
        Collect system-level data.
        
        Args:
            system_data: System data dictionary
            metadata: Additional metadata
        """
        data_entry = {
            'timestamp': datetime.now().isoformat(),
            'data': system_data,
            'metadata': metadata or {}
        }
        
        if self.running:
            self.data_queue.put(('system', data_entry))
        else:
            self.system_buffer.append(data_entry)
            self.collection_stats['system_samples_collected'] += 1
    
    def _collection_worker(self):
        """Worker thread for data collection."""
        while self.running:
            try:
                data_type, data_entry = self.data_queue.get(timeout=1.0)
                
                if data_type == 'episode':
                    self.episode_buffer.append(data_entry)
                    self.collection_stats['episodes_collected'] += 1
                elif data_type == 'timestep':
                    self.timestep_buffer.append(data_entry)
                    self.collection_stats['timesteps_collected'] += 1
                elif data_type == 'regime':
                    self.regime_buffer.append(data_entry)
                    self.collection_stats['regime_samples_collected'] += 1
                elif data_type == 'tactical':
                    self.tactical_buffer.append(data_entry)
                    self.collection_stats['tactical_samples_collected'] += 1
                elif data_type == 'system':
                    self.system_buffer.append(data_entry)
                    self.collection_stats['system_samples_collected'] += 1
                
                # Check if we need to save
                total_samples = sum([
                    len(self.episode_buffer),
                    len(self.timestep_buffer),
                    len(self.regime_buffer),
                    len(self.tactical_buffer),
                    len(self.system_buffer)
                ])
                
                if total_samples >= self.save_frequency:
                    self._save_buffers()
                
            except queue.Empty:
                continue
            except Exception as e:
                self.logger.error(f"Error in collection worker: {e}")
    
    def _save_buffers(self):
        """Save all buffers to disk."""
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        
        # Save episode data
        if self.episode_buffer:
            self._save_buffer_to_hdf5(
                self.episode_buffer,
                self.storage_path / f'episodes_{timestamp}.h5'
            )
            self.episode_buffer.clear()
        
        # Save timestep data
        if self.timestep_buffer:
            self._save_buffer_to_hdf5(
                self.timestep_buffer,
                self.storage_path / f'timesteps_{timestamp}.h5'
            )
            self.timestep_buffer.clear()
        
        # Save regime data
        if self.regime_buffer:
            self._save_buffer_to_hdf5(
                self.regime_buffer,
                self.storage_path / f'regime_{timestamp}.h5'
            )
            self.regime_buffer.clear()
        
        # Save tactical data
        if self.tactical_buffer:
            self._save_buffer_to_hdf5(
                self.tactical_buffer,
                self.storage_path / f'tactical_{timestamp}.h5'
            )
            self.tactical_buffer.clear()
        
        # Save system data
        if self.system_buffer:
            self._save_buffer_to_hdf5(
                self.system_buffer,
                self.storage_path / f'system_{timestamp}.h5'
            )
            self.system_buffer.clear()
        
        self.collection_stats['last_save_time'] = datetime.now().isoformat()
        self.logger.info(f"Buffers saved at {timestamp}")
    
    def _save_buffer_to_hdf5(self, buffer: deque, file_path: Path):
        """Save buffer to HDF5 file."""
        with h5py.File(file_path, 'w') as f:
            # Create datasets
            episodes = [item['episode'] for item in buffer]
            timestamps = [item['timestamp'] for item in buffer]
            data_items = [item['data'] for item in buffer]
            metadata_items = [item['metadata'] for item in buffer]
            
            # Store arrays
            f.create_dataset('episodes', data=episodes, compression=self.compression)
            f.create_dataset('timestamps', data=[s.encode() for s in timestamps], compression=self.compression)
            
            # Store data as JSON strings
            data_json = [json.dumps(item) for item in data_items]
            f.create_dataset('data', data=[s.encode() for s in data_json], compression=self.compression)
            
            # Store metadata as JSON strings
            metadata_json = [json.dumps(item) for item in metadata_items]
            f.create_dataset('metadata', data=[s.encode() for s in metadata_json], compression=self.compression)
    
    def get_collection_stats(self) -> Dict[str, Any]:
        """Get data collection statistics."""
        return self.collection_stats.copy()
    
    def save_final_data(self):
        """Save all remaining data."""
        self._save_buffers()
        self.logger.info("Final data save completed")


class DataAnalyzer:
    """
    Data analysis and visualization tools.
    """
    
    def __init__(self, storage_path: str):
        """
        Initialize data analyzer.
        
        Args:
            storage_path: Path to stored data
        """
        self.storage_path = Path(storage_path)
        self.logger = logging.getLogger(__name__)
    
    def load_episode_data(self, file_path: str) -> pd.DataFrame:
        """Load episode data from HDF5 file."""
        with h5py.File(file_path, 'r') as f:
            episodes = f['episodes'][:]
            timestamps = [s.decode() for s in f['timestamps'][:]]
            data_json = [s.decode() for s in f['data'][:]]
            metadata_json = [s.decode() for s in f['metadata'][:]]
            
            # Parse JSON data
            data_items = [json.loads(item) for item in data_json]
            metadata_items = [json.loads(item) for item in metadata_json]
            
            # Create DataFrame
            df_data = []
            for i, (episode, timestamp, data, metadata) in enumerate(zip(episodes, timestamps, data_items, metadata_items)):
                row = {
                    'episode': episode,
                    'timestamp': timestamp,
                    **data,
                    **metadata
                }
                df_data.append(row)
            
            return pd.DataFrame(df_data)
    
    def analyze_training_progress(self, episode_data: pd.DataFrame) -> Dict[str, Any]:
        """Analyze training progress."""
        analysis = {}
        
        if 'episode_reward' in episode_data.columns:
            rewards = episode_data['episode_reward']
            analysis['reward_analysis'] = {
                'mean': rewards.mean(),
                'std': rewards.std(),
                'min': rewards.min(),
                'max': rewards.max(),
                'trend': self._calculate_trend(rewards),
                'convergence': self._check_convergence(rewards)
            }
        
        if 'episode_length' in episode_data.columns:
            lengths = episode_data['episode_length']
            analysis['length_analysis'] = {
                'mean': lengths.mean(),
                'std': lengths.std(),
                'min': lengths.min(),
                'max': lengths.max(),
                'trend': self._calculate_trend(lengths)
            }
        
        return analysis
    
    def analyze_regime_detection(self, regime_data: pd.DataFrame) -> Dict[str, Any]:
        """Analyze regime detection performance."""
        analysis = {}
        
        if 'regime_prediction' in regime_data.columns and 'regime_ground_truth' in regime_data.columns:
            predictions = regime_data['regime_prediction']
            ground_truth = regime_data['regime_ground_truth']
            
            # Calculate accuracy
            accuracy = (predictions == ground_truth).mean()
            analysis['accuracy'] = accuracy
            
            # Confusion matrix
            from sklearn.metrics import confusion_matrix
            cm = confusion_matrix(ground_truth, predictions)
            analysis['confusion_matrix'] = cm.tolist()
            
            # Per-regime metrics
            unique_regimes = sorted(ground_truth.unique())
            regime_metrics = {}
            for regime in unique_regimes:
                regime_mask = ground_truth == regime
                regime_accuracy = (predictions[regime_mask] == regime).mean()
                regime_metrics[f'regime_{regime}'] = {
                    'accuracy': regime_accuracy,
                    'count': regime_mask.sum()
                }
            analysis['regime_metrics'] = regime_metrics
        
        if 'regime_confidence' in regime_data.columns:
            confidence = regime_data['regime_confidence']
            analysis['confidence_analysis'] = {
                'mean': confidence.mean(),
                'std': confidence.std(),
                'min': confidence.min(),
                'max': confidence.max()
            }
        
        return analysis
    
    def analyze_tactical_execution(self, tactical_data: pd.DataFrame) -> Dict[str, Any]:
        """Analyze tactical execution performance."""
        analysis = {}
        
        # Agent performance
        agent_columns = [col for col in tactical_data.columns if col.startswith('agent_') and col.endswith('_reward')]
        if agent_columns:
            agent_metrics = {}
            for col in agent_columns:
                agent_id = col.replace('agent_', '').replace('_reward', '')
                rewards = tactical_data[col]
                agent_metrics[f'agent_{agent_id}'] = {
                    'mean_reward': rewards.mean(),
                    'std_reward': rewards.std(),
                    'trend': self._calculate_trend(rewards)
                }
            analysis['agent_performance'] = agent_metrics
        
        # Coordination analysis
        if 'coordination_score' in tactical_data.columns:
            coordination = tactical_data['coordination_score']
            analysis['coordination_analysis'] = {
                'mean': coordination.mean(),
                'std': coordination.std(),
                'trend': self._calculate_trend(coordination)
            }
        
        return analysis
    
    def _calculate_trend(self, series: pd.Series) -> str:
        """Calculate trend direction."""
        if len(series) < 5:
            return 'insufficient_data'
        
        recent = series.tail(5).mean()
        older = series.tail(10).head(5).mean() if len(series) >= 10 else series.head(5).mean()
        
        if recent > older * 1.05:
            return 'increasing'
        elif recent < older * 0.95:
            return 'decreasing'
        else:
            return 'stable'
    
    def _check_convergence(self, series: pd.Series, window_size: int = 100) -> bool:
        """Check if series has converged."""
        if len(series) < window_size:
            return False
        
        recent_window = series.tail(window_size)
        return recent_window.std() < recent_window.mean() * 0.1
    
    def create_analysis_report(self, analysis_results: Dict[str, Any]) -> str:
        """Create comprehensive analysis report."""
        report = []
        report.append("# Trident Island RL Agent - Data Analysis Report")
        report.append(f"Generated: {datetime.now().isoformat()}")
        report.append("")
        
        # Training progress
        if 'training_progress' in analysis_results:
            tp = analysis_results['training_progress']
            report.append("## Training Progress")
            if 'reward_analysis' in tp:
                ra = tp['reward_analysis']
                report.append(f"- Mean Reward: {ra['mean']:.3f} ± {ra['std']:.3f}")
                report.append(f"- Reward Range: [{ra['min']:.3f}, {ra['max']:.3f}]")
                report.append(f"- Trend: {ra['trend']}")
                report.append(f"- Converged: {ra['convergence']}")
            report.append("")
        
        # Regime detection
        if 'regime_detection' in analysis_results:
            rd = analysis_results['regime_detection']
            report.append("## Regime Detection")
            if 'accuracy' in rd:
                report.append(f"- Overall Accuracy: {rd['accuracy']:.3f}")
            if 'confidence_analysis' in rd:
                ca = rd['confidence_analysis']
                report.append(f"- Mean Confidence: {ca['mean']:.3f} ± {ca['std']:.3f}")
            report.append("")
        
        # Tactical execution
        if 'tactical_execution' in analysis_results:
            te = analysis_results['tactical_execution']
            report.append("## Tactical Execution")
            if 'agent_performance' in te:
                report.append("### Agent Performance")
                for agent_id, metrics in te['agent_performance'].items():
                    report.append(f"- {agent_id}: {metrics['mean_reward']:.3f} ± {metrics['std_reward']:.3f} ({metrics['trend']})")
            report.append("")
        
        return "\n".join(report)


class DataManager:
    """
    Comprehensive data management system.
    """
    
    def __init__(self,
                 storage_path: str,
                 config: Dict[str, Any],
                 wandb_logger: Optional[WandBLogger] = None):
        """
        Initialize data manager.
        
        Args:
            storage_path: Path to store data
            config: Configuration dictionary
            wandb_logger: WandB logger instance
        """
        self.storage_path = Path(storage_path)
        self.config = config
        self.wandb_logger = wandb_logger
        
        # Initialize components
        self.collector = DataCollector(
            storage_path=str(self.storage_path),
            buffer_size=config.get('data_collection', {}).get('buffer_size', 10000),
            save_frequency=config.get('data_collection', {}).get('save_frequency', 1000)
        )
        
        self.analyzer = DataAnalyzer(str(self.storage_path))
        
        self.logger = logging.getLogger(__name__)
    
    def start_data_collection(self):
        """Start data collection."""
        self.collector.start_collection()
        self.logger.info("Data collection started")
    
    def stop_data_collection(self):
        """Stop data collection."""
        self.collector.stop_collection()
        self.collector.save_final_data()
        self.logger.info("Data collection stopped")
    
    def log_episode(self, episode: int, episode_data: Dict[str, Any], metadata: Optional[Dict[str, Any]] = None):
        """Log episode data."""
        self.collector.collect_episode_data(episode, episode_data, metadata)
    
    def log_timestep(self, episode: int, timestep: int, timestep_data: Dict[str, Any], metadata: Optional[Dict[str, Any]] = None):
        """Log timestep data."""
        self.collector.collect_timestep_data(episode, timestep, timestep_data, metadata)
    
    def log_regime(self, episode: int, timestep: int, regime_data: Dict[str, Any], metadata: Optional[Dict[str, Any]] = None):
        """Log regime data."""
        self.collector.collect_regime_data(episode, timestep, regime_data, metadata)
    
    def log_tactical(self, episode: int, timestep: int, tactical_data: Dict[str, Any], metadata: Optional[Dict[str, Any]] = None):
        """Log tactical data."""
        self.collector.collect_tactical_data(episode, timestep, tactical_data, metadata)
    
    def log_system(self, system_data: Dict[str, Any], metadata: Optional[Dict[str, Any]] = None):
        """Log system data."""
        self.collector.collect_system_data(system_data, metadata)
    
    def get_collection_stats(self) -> Dict[str, Any]:
        """Get data collection statistics."""
        return self.collector.get_collection_stats()
    
    def run_analysis(self) -> Dict[str, Any]:
        """Run comprehensive data analysis."""
        analysis_results = {}
        
        # Find data files
        episode_files = list(self.storage_path.glob('episodes_*.h5'))
        regime_files = list(self.storage_path.glob('regime_*.h5'))
        tactical_files = list(self.storage_path.glob('tactical_*.h5'))
        
        # Analyze training progress
        if episode_files:
            episode_data = self.analyzer.load_episode_data(str(episode_files[-1]))
            analysis_results['training_progress'] = self.analyzer.analyze_training_progress(episode_data)
        
        # Analyze regime detection
        if regime_files:
            regime_data = self.analyzer.load_episode_data(str(regime_files[-1]))
            analysis_results['regime_detection'] = self.analyzer.analyze_regime_detection(regime_data)
        
        # Analyze tactical execution
        if tactical_files:
            tactical_data = self.analyzer.load_episode_data(str(tactical_files[-1]))
            analysis_results['tactical_execution'] = self.analyzer.analyze_tactical_execution(tactical_data)
        
        return analysis_results
    
    def create_analysis_report(self, save_path: str):
        """Create and save analysis report."""
        analysis_results = self.run_analysis()
        report = self.analyzer.create_analysis_report(analysis_results)
        
        with open(save_path, 'w') as f:
            f.write(report)
        
        self.logger.info(f"Analysis report saved to {save_path}")
        
        return analysis_results





