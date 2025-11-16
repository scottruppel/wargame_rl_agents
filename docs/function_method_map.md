# Trident Island RL Agent - Function/Method/Attribute Map

## Overview
This document serves as the "Rosetta Stone" for the Trident Island RL Agent codebase, providing a comprehensive map of all functions, methods, and attributes across the project. Use this as a reference when adding new code to avoid integration issues.

**Last Updated**: 2025-10-10  
**Version**: 1.0  
**Status**: Phase 0 - Generic Infrastructure

---

## Table of Contents
1. [Core Training Framework](#core-training-framework)
2. [Agent Interfaces](#agent-interfaces)
3. [RL Components](#rl-components)
4. [Configuration System](#configuration-system)
5. [Monitoring & Data Collection](#monitoring--data-collection)
6. [WandB Integration](#wandb-integration)
7. [GPU Monitoring](#gpu-monitoring)
8. [Heuristic-Primed RL](#heuristic-primed-rl)
9. [Testing Framework](#testing-framework)
10. [Common Patterns](#common-patterns)

---

## Core Training Framework

### GenericRLTrainer (`src/training/generic_trainer.py`)

#### Constructor
```python
def __init__(self, env: gym.Env, agent: BaseRLAgent, config: Dict[str, Any], logger: Optional[logging.Logger] = None)
```

#### Key Methods
- `run_episode(episode: int) -> Tuple[float, int]` - Run single episode
- `train(total_episodes: int, eval_frequency: int = 100, save_frequency: int = 500) -> Dict[str, Any]` - Main training loop
- `evaluate(num_episodes: int = 10) -> Dict[str, float]` - Evaluation
- `save_checkpoint(path: str) -> None` - Save training state
- `load_checkpoint(path: str) -> None` - Load training state

#### Key Attributes
- `self.env: gym.Env` - Environment instance
- `self.agent: BaseRLAgent` - Agent instance
- `self.config: Dict[str, Any]` - Configuration
- `self.episode_count: int` - Current episode number
- `self.timestep_count: int` - Total timesteps
- `self.best_reward: float` - Best episode reward
- `self.episode_rewards: List[float]` - Episode reward history
- `self.episode_lengths: List[int]` - Episode length history

---

## Agent Interfaces

### BaseRLAgent (`src/agents/base_agent.py`)

#### Abstract Methods (Must Implement)
```python
def act(self, observation: np.ndarray, info: Dict[str, Any]) -> Any
def collect_experience(self, obs: np.ndarray, action: Any, reward: float, next_obs: np.ndarray, done: bool, info: Dict[str, Any]) -> None
def update(self) -> Dict[str, float]
def save(self, path: str) -> None
def load(self, path: str) -> None
```

#### Key Attributes
- `self.action_space: gym.Space` - Action space
- `self.observation_space: gym.Space` - Observation space

### RandomAgent (`src/agents/random_agent.py`)

#### Constructor
```python
def __init__(self, action_space: gym.Space, observation_space: gym.Space)
```

#### Methods
- `act(observation: np.ndarray, info: Dict[str, Any]) -> Any` - Sample random action
- `collect_experience(...) -> None` - No-op (random agent doesn't learn)
- `update() -> Dict[str, float]` - Returns empty metrics
- `save(path: str) -> None` - No-op
- `load(path: str) -> None` - No-op

---

## RL Components

### RL Components (`src/utils/rl_components.py`)

#### Key Functions
- `calculate_gae(rewards: List[float], values: List[float], dones: List[bool], gamma: float, lam: float) -> List[float]`
- `normalize_advantages(advantages: np.ndarray) -> np.ndarray`
- `apply_action_mask(logits: torch.Tensor, mask: torch.Tensor) -> torch.Tensor`
- `flatten_dict_actions(actions: Dict[str, Any]) -> np.ndarray`
- `unflatten_dict_actions(flattened_actions: np.ndarray, action_space: gym.Space) -> Dict[str, Any]`

#### Classes
- `ExperienceBuffer(max_size: int)` - Experience storage
- `TrajectoryBuffer(max_size: int)` - Trajectory storage

---

## Configuration System

### ConfigLoader (`src/utils/config_loader.py`)

#### Static Methods
- `load_config(config_path: str) -> Dict[str, Any]` - Load YAML config
- `merge_configs(base_config: Dict, override_config: Dict) -> Dict` - Merge configurations
- `get_nested_value(config: Dict, key_path: str, default: Any = None) -> Any` - Get nested values

#### Key Attributes
- `self.config: Dict[str, Any]` - Loaded configuration
- `self.config_path: str` - Path to config file

---

## Monitoring & Data Collection

### PerformanceMonitor (`src/utils/monitoring_system.py`)

#### Constructor
```python
def __init__(self, window_size: int = 100, alert_thresholds: Optional[Dict[str, float]] = None)
```

#### Key Methods
- `start_episode() -> None` - Start timing episode
- `end_episode(episode_metrics: Dict[str, float]) -> None` - End episode timing
- `get_performance_summary() -> Dict[str, Any]` - Get performance metrics
- `get_alerts(severity: Optional[str] = None) -> List[Dict[str, Any]]` - Get alerts
- `clear_alerts() -> None` - Clear all alerts

#### Key Attributes
- `self.metrics_history: Dict[str, deque]` - Metrics history
- `self.episode_times: deque` - Episode timing data
- `self.alerts: List[Dict[str, Any]]` - Performance alerts

### RegimeMonitor (`src/utils/monitoring_system.py`)

#### Constructor
```python
def __init__(self, num_regimes: int = 5)
```

#### Key Methods
- `log_regime_prediction(prediction: int, confidence: float, ground_truth: Optional[int] = None, previous_regime: Optional[int] = None) -> None`
- `get_regime_metrics() -> Dict[str, Any]` - Get regime detection metrics

#### Key Attributes
- `self.regime_predictions: deque` - Prediction history
- `self.regime_confidence: deque` - Confidence history
- `self.confusion_matrix: np.ndarray` - Confusion matrix

### TacticalMonitor (`src/utils/monitoring_system.py`)

#### Constructor
```python
def __init__(self, num_agents: int = 4)
```

#### Key Methods
- `log_tactical_step(agent_rewards: Dict[str, float], agent_actions: Dict[str, Any], coordination_score: float) -> None`
- `get_tactical_metrics() -> Dict[str, Any]` - Get tactical execution metrics

#### Key Attributes
- `self.agent_rewards: Dict[str, deque]` - Agent reward history
- `self.agent_actions: Dict[str, deque]` - Agent action history
- `self.coordination_metrics: deque` - Coordination scores

### ComprehensiveMonitor (`src/utils/monitoring_system.py`)

#### Constructor
```python
def __init__(self, config: Dict[str, Any], wandb_logger: Optional[WandBLogger] = None, gpu_monitor: Optional[GPUMonitor] = None)
```

#### Key Methods
- `start_monitoring() -> None` - Start comprehensive monitoring
- `stop_monitoring() -> None` - Stop monitoring
- `log_training_step(episode: int, timestep: int, episode_metrics: Dict[str, float], regime_info: Optional[Dict[str, Any]] = None, tactical_info: Optional[Dict[str, Any]] = None) -> None`
- `get_comprehensive_metrics() -> Dict[str, Any]` - Get all metrics
- `get_alerts() -> List[Dict[str, Any]]` - Get all alerts

---

## WandB Integration

### WandBLogger (`src/utils/wandb_logger.py`)

#### Constructor
```python
def __init__(self, project_name: str = "trident-island-rl", config: Optional[Dict[str, Any]] = None, entity: Optional[str] = None, tags: Optional[List[str]] = None, offline: bool = False)
```

#### Key Methods
- `log_training_metrics(episode: int, timestep: int, episode_reward: float, episode_length: int, training_metrics: Dict[str, float], regime_info: Optional[Dict[str, Any]] = None, tactical_info: Optional[Dict[str, Any]] = None) -> None`
- `log_regime_detection(episode: int, timestep: int, regime_prediction: np.ndarray, regime_confidence: float, regime_ground_truth: Optional[int] = None, regime_features: Optional[Dict[str, float]] = None) -> None`
- `log_tactical_execution(episode: int, timestep: int, agent_actions: Dict[str, Any], agent_rewards: Dict[str, float], coordination_metrics: Dict[str, float], action_masks: Optional[Dict[str, np.ndarray]] = None) -> None`
- `log_heuristic_compliance(episode: int, timestep: int, heuristic_scores: Dict[str, float], guidance_strength: float, compliance_metrics: Dict[str, float]) -> None`
- `log_risk_metrics(episode: int, timestep: int, risk_measures: Dict[str, float], regime_risk_profile: Dict[str, float], cvar_metrics: Dict[str, float]) -> None`
- `log_model_artifacts(model_path: str, model_type: str, metadata: Dict[str, Any], aliases: Optional[List[str]] = None) -> None`
- `log_evaluation_results(eval_episodes: int, eval_rewards: List[float], eval_lengths: List[int], eval_metrics: Dict[str, float]) -> None`
- `create_summary_plots() -> None` - Create summary plots
- `finish() -> None` - Finish WandB run

#### Key Attributes
- `self.run: wandb.Run` - WandB run instance
- `self.metrics_buffer: Dict[int, Dict[str, Any]]` - Metrics buffer
- `self.regime_metrics: Dict[int, Dict[str, Any]]` - Regime metrics
- `self.tactical_metrics: Dict[int, Dict[str, Any]]` - Tactical metrics
- `self.model_artifacts: List[Dict[str, Any]]` - Model artifacts

### WandBExperimentManager (`src/utils/wandb_logger.py`)

#### Constructor
```python
def __init__(self, project_name: str = "trident-island-rl")
```

#### Key Methods
- `create_experiment(name: str, config: Dict[str, Any], tags: Optional[List[str]] = None) -> WandBLogger`
- `compare_experiments(metric: str = 'episode_reward') -> None`
- `get_best_experiment(metric: str = 'episode_reward') -> Optional[Dict[str, Any]]`

---

## GPU Monitoring

### GPUMonitor (`src/utils/gpu_monitor.py`)

#### Constructor
```python
def __init__(self, gpu_id: int = 0)
```

#### Key Methods
- `get_gpu_info() -> Optional[Dict[str, Any]]` - Get GPU information
- `get_memory_info() -> Optional[Dict[str, Any]]` - Get memory information
- `get_processes() -> List[Dict[str, Any]]` - Get GPU processes
- `log_gpu_status() -> None` - Log GPU status
- `get_power_efficiency() -> Optional[float]` - Get power efficiency
- `start_monitoring(interval: float = 1.0) -> None` - Start monitoring
- `stop_monitoring() -> None` - Stop monitoring

#### Key Attributes
- `self.gpu_id: int` - GPU ID
- `self.monitoring_active: bool` - Monitoring status
- `self.monitoring_thread: Optional[threading.Thread]` - Monitoring thread

---

## Heuristic-Primed RL

### HeuristicRewardShaper (`examples/heuristic_primed_rl_example.py`)

#### Constructor
```python
def __init__(self, config: Dict[str, Any])
```

#### Key Methods
- `calculate_reward(action, state, next_state, original_reward) -> float` - Calculate shaped reward
- `_calculate_doctrine_reward(action, state, next_state) -> float` - Doctrine compliance reward
- `_calculate_asset_protection_reward(action, state, next_state) -> float` - Asset protection reward
- `_calculate_objective_reward(action, state, next_state) -> float` - Objective advancement reward

#### Key Attributes
- `self.asset_priorities: Dict[str, Dict[str, Any]]` - Asset priority configuration
- `self.doctrine_weights: Dict[str, float]` - Doctrine principle weights

### HeuristicPrimedTrainer (`examples/heuristic_primed_rl_example.py`)

#### Constructor
```python
def __init__(self, config: Dict[str, Any], agent: BaseRLAgent, environment: gym.Env)
```

#### Key Methods
- `run_episode(episode: int) -> Tuple[float, int]` - Run episode with heuristic priming
- `_update_heuristic_stats(action, state, next_state) -> None` - Update heuristic statistics
- `get_heuristic_report() -> Dict[str, Any]` - Get heuristic compliance report

#### Key Attributes
- `self.reward_shaper: HeuristicRewardShaper` - Reward shaping component
- `self.use_heuristic_priming: bool` - Heuristic priming flag
- `self.heuristic_stats: Dict[str, List[float]]` - Heuristic statistics

---

## Data Collection

### DataCollector (`src/utils/data_collection.py`)

#### Constructor
```python
def __init__(self, storage_path: str, buffer_size: int = 10000, save_frequency: int = 1000, compression: str = 'gzip')
```

#### Key Methods
- `start_collection() -> None` - Start data collection
- `stop_collection() -> None` - Stop data collection
- `collect_episode_data(episode: int, episode_data: Dict[str, Any], metadata: Optional[Dict[str, Any]] = None) -> None`
- `collect_timestep_data(episode: int, timestep: int, timestep_data: Dict[str, Any], metadata: Optional[Dict[str, Any]] = None) -> None`
- `collect_regime_data(episode: int, timestep: int, regime_data: Dict[str, Any], metadata: Optional[Dict[str, Any]] = None) -> None`
- `collect_tactical_data(episode: int, timestep: int, tactical_data: Dict[str, Any], metadata: Optional[Dict[str, Any]] = None) -> None`
- `collect_system_data(system_data: Dict[str, Any], metadata: Optional[Dict[str, Any]] = None) -> None`
- `get_collection_stats() -> Dict[str, Any]` - Get collection statistics
- `save_final_data() -> None` - Save remaining data

#### Key Attributes
- `self.episode_buffer: deque` - Episode data buffer
- `self.timestep_buffer: deque` - Timestep data buffer
- `self.regime_buffer: deque` - Regime data buffer
- `self.tactical_buffer: deque` - Tactical data buffer
- `self.system_buffer: deque` - System data buffer
- `self.collection_stats: Dict[str, Any]` - Collection statistics

### DataManager (`src/utils/data_collection.py`)

#### Constructor
```python
def __init__(self, storage_path: str, config: Dict[str, Any], wandb_logger: Optional[WandBLogger] = None)
```

#### Key Methods
- `start_data_collection() -> None` - Start data collection
- `stop_data_collection() -> None` - Stop data collection
- `log_episode(episode: int, episode_data: Dict[str, Any], metadata: Optional[Dict[str, Any]] = None) -> None`
- `log_timestep(episode: int, timestep: int, timestep_data: Dict[str, Any], metadata: Optional[Dict[str, Any]] = None) -> None`
- `log_regime(episode: int, timestep: int, regime_data: Dict[str, Any], metadata: Optional[Dict[str, Any]] = None) -> None`
- `log_tactical(episode: int, timestep: int, tactical_data: Dict[str, Any], metadata: Optional[Dict[str, Any]] = None) -> None`
- `log_system(system_data: Dict[str, Any], metadata: Optional[Dict[str, Any]] = None) -> None`
- `get_collection_stats() -> Dict[str, Any]` - Get collection statistics
- `run_analysis() -> Dict[str, Any]` - Run data analysis
- `create_analysis_report(save_path: str) -> Dict[str, Any]` - Create analysis report

---

## Testing Framework

### Test Runner (`tests/run_tests.py`)

#### Key Functions
- `run_test_suite() -> Dict[str, Any]` - Run all tests
- `run_component_tests() -> Dict[str, Any]` - Run component tests
- `run_integration_tests() -> Dict[str, Any]` - Run integration tests

### Test Files
- `tests/test_rl_components.py` - RL components tests
- `tests/test_config_loader.py` - Configuration tests
- `tests/test_mappo_algorithm.py` - MAPPO algorithm tests
- `tests/test_generic_trainer.py` - Generic trainer tests
- `tests/test_wandb_integration.py` - WandB integration tests

---

## Common Patterns

### Constructor Patterns
```python
# Standard constructor pattern
def __init__(self, config: Dict[str, Any], **kwargs):
    self.config = config
    self.logger = logging.getLogger(__name__)
    # Initialize components
```

### Method Naming Conventions
- `get_*()` - Getter methods
- `set_*()` - Setter methods
- `calculate_*()` - Calculation methods
- `log_*()` - Logging methods
- `update_*()` - Update methods
- `create_*()` - Creation methods
- `save_*()` - Save methods
- `load_*()` - Load methods

### Error Handling Patterns
```python
try:
    # Operation
    result = operation()
except Exception as e:
    self.logger.error(f"Operation failed: {e}")
    return None
```

### Configuration Access Patterns
```python
# Nested configuration access
value = self.config.get('section', {}).get('key', default_value)

# With type checking
value = self.config.get('section', {}).get('key', 0)
if not isinstance(value, int):
    value = 0
```

### Logging Patterns
```python
# Standard logging
self.logger.info(f"Operation completed: {result}")
self.logger.warning(f"Warning: {message}")
self.logger.error(f"Error: {error}")

# Performance logging
self.logger.info(f"Performance: {metric}={value:.3f}")
```

---

## Integration Guidelines

### When Adding New Components

1. **Follow Constructor Pattern**: Use `(config, **kwargs)` signature
2. **Implement Required Methods**: Check base classes for required methods
3. **Add Logging**: Include comprehensive logging
4. **Handle Errors**: Implement proper error handling
5. **Add Tests**: Create corresponding test files
6. **Update Documentation**: Update this map when adding new methods

### When Extending Existing Components

1. **Check Method Signatures**: Ensure compatibility with existing code
2. **Maintain Backward Compatibility**: Don't break existing interfaces
3. **Add Configuration Options**: Use nested configuration structure
4. **Update Tests**: Extend existing tests
5. **Document Changes**: Update this map

### Common Integration Issues

1. **Method Name Mismatches**: Check exact method names in this map
2. **Parameter Order**: Verify constructor parameter order
3. **Return Types**: Ensure return types match expected interfaces
4. **Attribute Names**: Use consistent attribute naming
5. **Configuration Keys**: Use standard configuration key names

---

## Quick Reference

### Most Common Methods
- `act(observation, info) -> action` - Agent action selection
- `collect_experience(obs, action, reward, next_obs, done, info) -> None` - Experience storage
- `update() -> Dict[str, float]` - Agent update
- `run_episode(episode) -> (reward, length)` - Episode execution
- `log_training_metrics(...)` - WandB logging
- `get_*_metrics() -> Dict[str, Any]` - Get metrics

### Most Common Attributes
- `self.config: Dict[str, Any]` - Configuration
- `self.logger: logging.Logger` - Logger instance
- `self.env: gym.Env` - Environment
- `self.agent: BaseRLAgent` - Agent
- `self.metrics: Dict[str, Any]` - Metrics storage

### Most Common Configuration Keys
- `config['environment']` - Environment settings
- `config['agent']` - Agent settings
- `config['training']` - Training settings
- `config['monitoring']` - Monitoring settings
- `config['heuristic']` - Heuristic settings

---

*This map will be updated as the codebase evolves. Always check this document before adding new code to ensure compatibility.*





