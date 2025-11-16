# Remote W4A Training System

A comprehensive reinforcement learning training system for the remote W4A wargame environment, optimized for Jetson Orin Nano deployment.

## Overview

This system provides a complete RL training framework that connects to a remote W4A wargame server and trains multi-agent RL policies using PPO (Proximal Policy Optimization). It's designed to work efficiently on Jetson Orin Nano hardware while providing comprehensive logging, monitoring, and checkpointing capabilities.

## Features

- **Remote Environment Integration**: Connects to W4A server via HTTP API
- **Multi-Agent Support**: Handles both single-agent and multi-agent scenarios
- **PPO Implementation**: State-of-the-art policy gradient algorithm
- **Jetson Optimized**: Memory and compute optimizations for Jetson Orin Nano
- **Comprehensive Logging**: TensorBoard, Weights & Biases, and file logging
- **Checkpointing**: Automatic model saving and resuming
- **Monitoring**: GPU, memory, and performance monitoring
- **Modular Design**: Easy to extend and customize

## Architecture

The system follows a modular architecture with clear separation of concerns:

```
├── src/
│   ├── envs/
│   │   └── remote_w4a_env.py          # Remote environment client
│   ├── agents/
│   │   ├── base_agent.py              # Base agent interface
│   │   └── ppo_agent.py               # PPO agent implementation
│   ├── training/
│   │   ├── generic_trainer.py         # Generic training framework
│   │   └── multi_agent_trainer.py     # Multi-agent training
│   └── utils/
│       ├── rl_components.py           # RL utilities
│       ├── gpu_monitor.py             # GPU monitoring
│       └── remote_training_utils.py   # Training utilities
├── configs/
│   └── remote_w4a_config.yaml         # Training configuration
├── train_remote_w4a.py                # Main training script
├── agent.py                           # Simple agent interface
├── utils.py                           # Utility functions
└── example_usage.py                   # Usage examples
```

## Quick Start

### 1. Installation

```bash
# Install dependencies
pip install -r requirements.txt

# For Jetson Orin Nano, you may need to install PyTorch via JetPack
# or use the pre-built wheels from NVIDIA
```

### 2. Basic Usage

```python
from agent import create_agent

# Create agent
agent = create_agent(
    server_url="http://172.30.231.157:8000",
    faction="legacy"
)

# Run training
for episode in range(100):
    obs, info = agent.env.reset()
    done = False
    
    while not done:
        actions = agent.act(obs, info)
        obs, rewards, terminated, truncated, info = agent.env.step(actions)
        agent.collect_experience(obs, actions, rewards, obs, terminated, info)
        done = all(terminated.values()) or all(truncated.values())
    
    agent.update()
    agent.reset()
```

### 3. Command Line Training

```bash
# Basic training
python train_remote_w4a.py --episodes 1000 --learning-rate 3e-4

# With custom configuration
python train_remote_w4a.py --config configs/remote_w4a_config.yaml --faction legacy

# Resume from checkpoint
python train_remote_w4a.py --resume logs/checkpoints/checkpoint_episode_100.pt

# See all options
python train_remote_w4a.py --help
```

## Configuration

The system uses YAML configuration files for easy customization. Key configuration sections:

### Environment Configuration
```yaml
environment:
  server_url: "http://172.30.231.157:8000"
  faction: "legacy"  # or "dynasty"
  timeout: 30.0
  max_retries: 3
```

### Training Configuration
```yaml
training:
  mode: "decentralized"  # or "centralized"
  total_timesteps: 1000000
  learning_rate: 3e-4
  batch_size: 64
  n_epochs: 10
  gamma: 0.99
  gae_lambda: 0.95
```

### Agent Configuration
```yaml
agent:
  default:
    hidden_sizes: [128, 128]
    activation: "tanh"
    use_action_masking: true
    learning_rate: 3e-4
```

## API Reference

### RemoteW4AEnv

The main environment client that connects to the W4A server.

```python
from src.envs.remote_w4a_env import RemoteW4AEnv, W4AConfig

# Create environment
env_config = W4AConfig(
    server_url="http://172.30.231.157:8000",
    faction="legacy"
)
env = RemoteW4AEnv(env_config)

# Use like any Gymnasium environment
obs, info = env.reset()
actions = {"agent_1": 0, "agent_2": 1}  # Multi-agent actions
obs, rewards, terminated, truncated, info = env.step(actions)
```

### PPOAgent

The PPO agent implementation with policy and value networks.

```python
from src.agents.ppo_agent import PPOAgent

# Create agent
agent = PPOAgent(
    action_space=env.action_space,
    observation_space=env.observation_space,
    config={
        "hidden_sizes": [128, 128],
        "learning_rate": 3e-4,
        "use_action_masking": True
    }
)

# Use agent
action = agent.act(observation, info)
agent.collect_experience(obs, action, reward, next_obs, done, info)
metrics = agent.update()
```

### MultiAgentTrainer

The main training class for multi-agent scenarios.

```python
from src.training.multi_agent_trainer import MultiAgentTrainer

# Create trainer
trainer = MultiAgentTrainer(
    env_config=env_config,
    agent_configs=agent_configs,
    training_config=training_config
)

# Run training
results = trainer.train()
```

## Monitoring and Logging

The system provides comprehensive monitoring and logging:

### TensorBoard
```bash
tensorboard --logdir logs/tensorboard
```

### Weights & Biases
```python
# Enable in configuration
logging:
  wandb: true
  wandb_project: "w4a-remote-training"
```

### File Logging
- Training logs: `logs/training.log`
- Metrics: `logs/metrics_*.json`
- Checkpoints: `logs/checkpoints/`

## Jetson Orin Nano Optimization

The system is optimized for Jetson Orin Nano:

### Memory Optimization
- Reduced batch sizes
- Efficient memory management
- Mixed precision support (optional)

### Compute Optimization
- GPU utilization monitoring
- Efficient data loading
- Optimized network architectures

### Configuration
```yaml
device:
  use_gpu: true
  gpu_id: 0
  mixed_precision: false  # Disabled for stability
  memory_fraction: 0.8

performance:
  memory:
    pin_memory: false
    non_blocking: false
  computation:
    compile_model: false  # Not available on Jetson
    jit_script: false
```

## Troubleshooting

### Common Issues

1. **Connection Errors**
   - Check server URL and port
   - Verify network connectivity
   - Check firewall settings

2. **Memory Issues**
   - Reduce batch size
   - Enable mixed precision
   - Monitor GPU memory usage

3. **Training Instability**
   - Adjust learning rate
   - Check reward scaling
   - Verify action masking

### Debug Mode

```bash
python train_remote_w4a.py --debug --log-level DEBUG
```

## Examples

See `example_usage.py` for comprehensive examples of:
- Single-agent training
- Multi-agent training
- Using the simple agent interface
- Command-line training

## Performance

### Expected Performance on Jetson Orin Nano
- **Inference Time**: <20ms per step
- **Training Speed**: ~100-200 episodes/hour
- **Memory Usage**: <6GB during training
- **Model Size**: <20MB (FP16)

### Scaling
- Supports multiple parallel environments
- Efficient multi-agent coordination
- Scalable to larger agent counts

## Contributing

1. Follow the existing code structure
2. Add comprehensive tests
3. Update documentation
4. Ensure Jetson compatibility

## License

This project is part of the Trident Island RL Team's wargame training system.

## Support

For issues and questions:
1. Check the troubleshooting section
2. Review the example usage
3. Check the logs for error messages
4. Verify server connectivity

---

**Note**: This system is designed for the Trident Island wargame environment and requires a compatible W4A server running on the specified URL.


