# Trident Island RL Agent - Development Guide

## Document Control
**Version**: 1.0
**Date**: 2025-10-10
**Status**: Phase 0 - Development Ready

---

## 1. Development Environment Setup

### 1.1 Prerequisites

**Required Software**:
- Python 3.10+
- Git
- CUDA 11.8+ (for GPU training)
- Jetson SDK (for Jetson Orin Nano development)

**Recommended Tools**:
- VS Code with Python extension
- Jupyter Notebook (for experimentation)
- Docker (for containerized development)

### 1.2 Installation

**Clone Repository**:
```bash
git clone [repo-url]
cd warfare-rl-agent
```

**Create Virtual Environment**:
```bash
# Windows
python -m venv venv
venv\Scripts\activate

# Linux/Mac
python3 -m venv venv
source venv/bin/activate
```

**Install Dependencies**:
```bash
pip install -r requirements.txt
```

**Verify Installation**:
```bash
python -c "import torch; print(f'PyTorch: {torch.__version__}')"
python -c "import gymnasium; print(f'Gymnasium: {gymnasium.__version__}')"
```

### 1.3 Jetson Orin Nano Setup

**Install Jetson SDK**:
```bash
# Follow NVIDIA Jetson SDK installation guide
# https://developer.nvidia.com/embedded/jetson-sdk
```

**Verify Jetson Setup**:
```bash
# Check GPU availability
python -c "import torch; print(f'CUDA available: {torch.cuda.is_available()}')"

# Check GPU monitoring
python -c "from src.utils.gpu_monitor import GPUMonitor; monitor = GPUMonitor('jetson'); print(monitor.get_stats())"
```

---

## 2. Development Workflow

### 2.1 Code Organization

**Project Structure**:
```
warfare-rl-agent/
├── src/                    # Source code
│   ├── agents/            # RL agents
│   ├── training/          # Training algorithms
│   ├── networks/          # Neural network components
│   ├── utils/             # Utility functions
│   └── envs/              # Environment adapters
├── tests/                 # Test modules
├── scripts/               # Utility scripts
├── configs/               # Configuration files
├── docs/                  # Documentation
└── models/                # Saved models
```

**Module Responsibilities**:
- **agents/**: RL agent implementations
- **training/**: Training algorithms and trainers
- **networks/**: Neural network architectures
- **utils/**: Reusable utility functions
- **envs/**: Environment wrappers and adapters

### 2.2 Development Standards

**Code Style**:
- Follow PEP 8 Python style guide
- Use type hints for all function signatures
- Document all public methods and classes
- Use meaningful variable and function names

**Testing Standards**:
- Write unit tests for all new functions
- Maintain >80% test coverage
- Test edge cases and error conditions
- Use descriptive test names

**Documentation Standards**:
- Document all public APIs
- Include usage examples
- Update documentation with code changes
- Use clear, concise language

### 2.3 Git Workflow

**Branch Strategy**:
- **main**: Production-ready code
- **develop**: Integration branch
- **feature/**: Feature development branches
- **hotfix/**: Critical bug fixes

**Commit Messages**:
```
type(scope): description

Examples:
feat(agents): add hierarchical agent implementation
fix(training): resolve checkpoint loading issue
docs(architecture): update network diagrams
test(utils): add GAE calculation tests
```

**Pull Request Process**:
1. Create feature branch from develop
2. Implement feature with tests
3. Update documentation if needed
4. Create pull request with description
5. Request code review
6. Merge after approval

---

## 3. Testing Framework

### 3.1 Test Structure

**Test Organization**:
```
tests/
├── test_generic_infrastructure.py    # Infrastructure tests
├── test_trident_integration.py       # Integration tests
├── test_rl_components.py             # Component tests
├── test_agents.py                    # Agent tests
├── test_training.py                  # Training tests
└── toy_hierarchical_env.py           # Test environment
```

**Test Categories**:
- **Unit Tests**: Individual component testing
- **Integration Tests**: End-to-end pipeline testing
- **Performance Tests**: Benchmarking and profiling
- **Regression Tests**: Prevent breaking changes

### 3.2 Running Tests

**Run All Tests**:
```bash
pytest tests/ -v
```

**Run with Coverage**:
```bash
pytest tests/ --cov=src --cov-report=html
```

**Run Specific Tests**:
```bash
pytest tests/test_generic_infrastructure.py -v
pytest tests/test_rl_components.py::test_calculate_gae -v
```

**Run Performance Tests**:
```bash
pytest tests/ -m performance -v
```

### 3.3 Test Data Management

**Test Fixtures**:
- Use pytest fixtures for common test data
- Create reusable test environments
- Mock external dependencies
- Use temporary directories for file tests

**Test Environment**:
- Isolated test environment
- No external dependencies
- Deterministic random seeds
- Cleanup after each test

---

## 4. Configuration Management

### 4.1 Configuration Structure

**Base Configuration**:
```yaml
experiment:
  name: "trident_baseline"
  seed: 42
  description: "Baseline hierarchical MAPPO agent"

environment:
  type: "TridentIslandEnv"
  config:
    max_entities: 50
    max_target_groups: 20

agent:
  type: "HierarchicalMAPPOAgent"
  regime_detector:
    num_regimes: 10
    network:
      hidden_dim: 256
      use_liquid_cells: true

training:
  total_episodes: 100000
  checkpoint_interval: 100
  eval_interval: 500

logging:
  wandb:
    enabled: true
    project: "trident-island-rl"
    mode: "offline"
```

### 4.2 Configuration Usage

**Loading Configurations**:
```python
from src.utils.config_loader import ConfigLoader

# Load base configuration
config_loader = ConfigLoader()
config = config_loader.load_config('base_config.yaml')

# Load with overrides
overrides = {'experiment': {'name': 'my_experiment'}}
config = config_loader.load_config('base_config.yaml', overrides)
```

**Environment Variables**:
```yaml
# Use environment variables in config
experiment:
  name: "${EXPERIMENT_NAME}"
  seed: "${SEED:-42}"  # Default value
```

### 4.3 Configuration Validation

**Required Fields**:
- Experiment name and seed
- Environment type and config
- Agent type and architecture
- Training parameters

**Validation Rules**:
- Check required fields exist
- Validate data types
- Check value ranges
- Verify dependencies

---

## 5. Training Framework

### 5.1 Generic Training

**Basic Training**:
```python
from src.training.generic_trainer import GenericRLTrainer
from src.agents.random_agent import RandomAgent
import gymnasium as gym

# Create environment and agent
env = gym.make('CartPole-v1')
agent = RandomAgent(env.action_space, env.observation_space)

# Configure training
config = {
    'checkpoint_dir': 'checkpoints',
    'log_dir': 'logs',
    'checkpoint_interval': 100,
    'eval_interval': 500,
    'logging': {
        'wandb': {'enabled': False},
        'gpu_monitoring': {'enabled': False}
    }
}

# Train agent
trainer = GenericRLTrainer(env, agent, config)
metrics = trainer.train(num_episodes=1000)
```

**Advanced Training**:
```python
# Load configuration
config_loader = ConfigLoader()
config = config_loader.load_config('base_config.yaml')

# Create trainer with config
trainer = GenericRLTrainer(env, agent, config)

# Custom training loop
for episode in range(1000):
    episode_metrics = trainer.train_episode()
    
    if episode % 100 == 0:
        eval_metrics = trainer.evaluate(num_episodes=10)
        print(f"Episode {episode}: Reward={episode_metrics['reward']:.2f}")
```

### 5.2 Monitoring and Logging

**WandB Integration**:
```python
# Enable WandB logging
config = {
    'logging': {
        'wandb': {
            'enabled': True,
            'project': 'trident-island-rl',
            'entity': 'your-username',
            'mode': 'online'  # or 'offline'
        }
    }
}
```

**Local Logging**:
```python
# Enable local logging
config = {
    'logging': {
        'local': {
            'enabled': True,
            'log_dir': 'logs',
            'save_interval': 10
        }
    }
}
```

**GPU Monitoring**:
```python
# Enable GPU monitoring
config = {
    'logging': {
        'gpu_monitoring': {
            'enabled': True,
            'platform': 'jetson'  # or 'cuda'
        }
    }
}
```

### 5.3 Checkpoint Management

**Saving Checkpoints**:
```python
# Automatic checkpointing
trainer = GenericRLTrainer(env, agent, config)
trainer.train(num_episodes=1000)  # Saves every 100 episodes

# Manual checkpointing
trainer.save_checkpoint(episode=500)
```

**Loading Checkpoints**:
```python
# Load from checkpoint
trainer = GenericRLTrainer(env, agent, config)
trainer.load_checkpoint('checkpoints/checkpoint_episode_500.pkl')

# Continue training
trainer.train(num_episodes=500)
```

---

## 6. Agent Development

### 6.1 Agent Interface

**Implementing Custom Agents**:
```python
from src.agents.base_agent import BaseRLAgent
import numpy as np
from typing import Dict, Any

class MyCustomAgent(BaseRLAgent):
    def __init__(self, action_space, observation_space):
        self.action_space = action_space
        self.observation_space = observation_space
        # Initialize your agent
    
    def act(self, observation: np.ndarray, info: Dict[str, Any]) -> Any:
        # Implement action selection
        return self.action_space.sample()
    
    def collect_experience(self, obs, action, reward, next_obs, done, info):
        # Store experience for training
        pass
    
    def update(self) -> Dict[str, float]:
        # Update agent parameters
        return {'loss': 0.0}
    
    def save(self, path: str):
        # Save agent state
        pass
    
    def load(self, path: str):
        # Load agent state
        pass
    
    def reset(self):
        # Reset agent state
        pass
```

### 6.2 Network Development

**Creating Custom Networks**:
```python
import torch
import torch.nn as nn

class MyCustomNetwork(nn.Module):
    def __init__(self, input_dim, output_dim, hidden_dim=256):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, output_dim)
        )
    
    def forward(self, x):
        return self.network(x)
```

### 6.3 Training Algorithms

**Implementing Custom Training**:
```python
class MyCustomTrainer:
    def __init__(self, agent, config):
        self.agent = agent
        self.config = config
    
    def train_episode(self):
        # Implement training logic
        pass
    
    def update_agent(self):
        # Implement update logic
        pass
```

---

## 7. Environment Integration

### 7.1 Environment Adapters

**Creating Environment Adapters**:
```python
import gymnasium as gym
import numpy as np
from typing import Dict, Any

class MyEnvironmentAdapter(gym.Wrapper):
    def __init__(self, env, config: Dict[str, Any]):
        super().__init__(env)
        self.config = config
    
    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        # Process observation
        processed_obs = self._process_observation(obs)
        return processed_obs, info
    
    def step(self, action):
        # Process action
        processed_action = self._process_action(action)
        
        # Environment step
        obs, reward, terminated, truncated, info = self.env.step(processed_action)
        
        # Process observation and reward
        processed_obs = self._process_observation(obs)
        shaped_reward = self._shape_reward(reward, info)
        
        return processed_obs, shaped_reward, terminated, truncated, info
    
    def _process_observation(self, obs):
        # Implement observation processing
        return obs
    
    def _process_action(self, action):
        # Implement action processing
        return action
    
    def _shape_reward(self, reward, info):
        # Implement reward shaping
        return reward
```

### 7.2 Observation Processing

**Structured Observation Processing**:
```python
def process_trident_observation(obs: np.ndarray, config: Dict[str, Any]) -> Dict[str, np.ndarray]:
    """Split flat observation into structured components"""
    max_entities = config['max_entities']
    max_target_groups = config['max_target_groups']
    
    # Split observation
    global_features = obs[:7]
    entity_features = obs[7:7+max_entities*24].reshape(-1, 24)
    target_features = obs[7+max_entities*24:].reshape(-1, 15)
    
    return {
        'global': global_features,
        'entities': entity_features,
        'targets': target_features
    }
```

### 7.3 Action Processing

**Hierarchical Action Processing**:
```python
def process_trident_action(action: Dict[str, Any], info: Dict[str, Any]) -> Dict[str, Any]:
    """Process and validate hierarchical action"""
    # Apply action masks
    if 'valid_masks' in info:
        action = apply_action_masks(action, info['valid_masks'])
    
    # Validate action
    action = validate_action(action, info)
    
    return action

def apply_action_masks(action: Dict[str, Any], masks: Dict[str, Any]) -> Dict[str, Any]:
    """Apply action masks to ensure valid actions"""
    # Implement masking logic
    return action
```

---

## 8. Performance Optimization

### 8.1 GPU Optimization

**Mixed Precision Training**:
```python
# Enable mixed precision
config = {
    'hardware': {
        'mixed_precision': True,
        'device': 'cuda'
    }
}

# Use autocast for forward passes
from torch.cuda.amp import autocast

with autocast():
    output = model(input)
```

**Model Compilation**:
```python
# Compile model for PyTorch 2.0+
if torch.__version__ >= "2.0":
    model = torch.compile(model)
```

### 8.2 Memory Optimization

**Gradient Accumulation**:
```python
# Accumulate gradients for large batches
optimizer.zero_grad()
for i in range(accumulation_steps):
    loss = compute_loss(batch[i])
    loss = loss / accumulation_steps
    loss.backward()
optimizer.step()
```

**Memory Management**:
```python
# Clear cache periodically
if episode % 100 == 0:
    torch.cuda.empty_cache()
```

### 8.3 Training Optimization

**Parallel Data Collection**:
```python
# Use multiple environment instances
from multiprocessing import Pool

def collect_episode(env_config):
    env = create_environment(env_config)
    # Collect episode data
    return episode_data

# Parallel collection
with Pool(processes=4) as pool:
    episodes = pool.map(collect_episode, env_configs)
```

---

## 9. Debugging and Troubleshooting

### 9.1 Common Issues

**GPU Memory Issues**:
```python
# Check GPU memory
import torch
print(f"GPU memory allocated: {torch.cuda.memory_allocated() / 1024**2:.2f} MB")
print(f"GPU memory reserved: {torch.cuda.memory_reserved() / 1024**2:.2f} MB")

# Clear cache
torch.cuda.empty_cache()
```

**Training Instability**:
```python
# Check for NaN values
if torch.isnan(loss):
    print("NaN loss detected!")
    # Debug further

# Check gradients
for name, param in model.named_parameters():
    if param.grad is not None:
        if torch.isnan(param.grad).any():
            print(f"NaN gradient in {name}")
```

**Environment Issues**:
```python
# Test environment
env = gym.make('CartPole-v1')
obs, info = env.reset()
print(f"Observation shape: {obs.shape}")
print(f"Action space: {env.action_space}")

# Test action
action = env.action_space.sample()
obs, reward, terminated, truncated, info = env.step(action)
print(f"Reward: {reward}, Done: {terminated or truncated}")
```

### 9.2 Debugging Tools

**Logging Debug Information**:
```python
import logging

# Set up debug logging
logging.basicConfig(level=logging.DEBUG)
logger = logging.getLogger(__name__)

# Debug logging
logger.debug(f"Action: {action}")
logger.debug(f"Reward: {reward}")
logger.debug(f"Observation shape: {obs.shape}")
```

**Visualization**:
```python
import matplotlib.pyplot as plt

# Plot training curves
plt.plot(episode_rewards)
plt.xlabel('Episode')
plt.ylabel('Reward')
plt.title('Training Progress')
plt.show()
```

### 9.3 Performance Profiling

**Profile Training Loop**:
```python
import cProfile
import pstats

# Profile training
profiler = cProfile.Profile()
profiler.enable()

# Run training
trainer.train(num_episodes=100)

profiler.disable()
stats = pstats.Stats(profiler)
stats.sort_stats('cumulative')
stats.print_stats(10)
```

**Memory Profiling**:
```python
from memory_profiler import profile

@profile
def train_episode(self):
    # Training code
    pass
```

---

## 10. Deployment

### 10.1 Model Export

**Export Trained Model**:
```python
# Save model state
torch.save({
    'model_state_dict': model.state_dict(),
    'optimizer_state_dict': optimizer.state_dict(),
    'config': config,
    'metrics': metrics
}, 'model.pth')

# Load model
checkpoint = torch.load('model.pth')
model.load_state_dict(checkpoint['model_state_dict'])
```

**Export for Inference**:
```python
# Export to ONNX
dummy_input = torch.randn(1, input_dim)
torch.onnx.export(model, dummy_input, 'model.onnx')
```

### 10.2 Jetson Deployment

**Optimize for Jetson**:
```python
# Use TensorRT for optimization
import tensorrt as trt

# Convert model to TensorRT
# (Implementation depends on TensorRT version)
```

**Deploy to Jetson**:
```bash
# Copy model to Jetson
scp model.pth user@jetson:/path/to/models/

# Run inference on Jetson
python inference.py --model model.pth --input input.npy
```

### 10.3 Production Monitoring

**Monitor Inference Performance**:
```python
import time

# Measure inference time
start_time = time.time()
action = agent.act(observation, info)
inference_time = time.time() - start_time

print(f"Inference time: {inference_time*1000:.2f} ms")
```

**Monitor Model Performance**:
```python
# Track performance metrics
metrics = {
    'inference_time': inference_time,
    'action_validity': check_action_validity(action),
    'regime_confidence': regime_detector.get_confidence(),
    'win_rate': calculate_win_rate()
}
```

---

## 11. Best Practices

### 11.1 Code Quality

**Write Clean Code**:
- Use meaningful variable names
- Write small, focused functions
- Add type hints
- Document complex logic
- Handle errors gracefully

**Test-Driven Development**:
- Write tests before implementation
- Test edge cases
- Maintain high test coverage
- Refactor with confidence

### 11.2 Performance

**Optimize for Speed**:
- Profile before optimizing
- Use vectorized operations
- Minimize Python loops
- Use appropriate data structures
- Cache expensive computations

**Optimize for Memory**:
- Use efficient data types
- Clear unused variables
- Use generators for large datasets
- Monitor memory usage

### 11.3 Collaboration

**Code Reviews**:
- Review all changes
- Provide constructive feedback
- Test changes locally
- Document decisions

**Documentation**:
- Keep documentation up to date
- Write clear commit messages
- Document API changes
- Share knowledge with team

---

## 12. Resources and References

### 12.1 Documentation

**Project Documentation**:
- `docs/ARCHITECTURE.md`: System architecture
- `docs/REQUIREMENTS_TRACEABILITY.md`: Requirements tracking
- `README.md`: Project overview

**External Documentation**:
- [PyTorch Documentation](https://pytorch.org/docs/)
- [Gymnasium Documentation](https://gymnasium.farama.org/)
- [Jetson Developer Guide](https://developer.nvidia.com/embedded/jetson-sdk)

### 12.2 Tools and Libraries

**Development Tools**:
- VS Code with Python extension
- Jupyter Notebook for experimentation
- Git for version control
- Docker for containerization

**Testing Tools**:
- pytest for testing framework
- pytest-cov for coverage
- memory_profiler for memory profiling
- cProfile for performance profiling

**Monitoring Tools**:
- WandB for experiment tracking
- TensorBoard for visualization
- tegrastats for Jetson monitoring

### 12.3 Community Resources

**Forums and Communities**:
- PyTorch Forums
- Reinforcement Learning Discord
- Jetson Developer Forums
- Competition Discord (when available)

**Learning Resources**:
- Deep RL Course
- Multi-Agent RL Papers
- Jetson AI Courses
- Competition Tutorials

---

## 13. Conclusion

This development guide provides comprehensive instructions for:
- Setting up the development environment
- Following coding standards and best practices
- Testing and debugging the system
- Optimizing performance
- Deploying to production

**Key Takeaways**:
- Follow the established project structure
- Write comprehensive tests
- Use configuration management
- Monitor performance and debug issues
- Collaborate effectively with the team

**Next Steps**:
1. Set up your development environment
2. Run the test suite to verify everything works
3. Start implementing new features
4. Follow the development workflow
5. Contribute to the project

---

**Document Version**: 1.0
**Last Updated**: 2025-01-08
**Status**: Development Ready
**Next Review**: Day 7 (Environment Integration)
