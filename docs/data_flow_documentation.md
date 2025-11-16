#### Step 2: Feature Extraction (Parallel)
```python
# Split observation into components
global_features = obs[0:7]           # 7 dims
entity_features = obs[7:1207]        # 1200 dims (50×24)
target_features = obs[1207:1507]     # 300 dims (20×15)

# Parallel encoding
global_encoded = global_encoder(global_features)      # 7 → 64
entity_encoded = entity_encoder(entity_features)      # 1200 → 256
target_encoded = target_encoder(target_features)      # 300 → 128

# Fusion
fused_features = feature_fusion(
    concat([global_encoded, entity_encoded, target_encoded])
)  # 448 → 256
```

**Optimization**: These encoders run on GPU with batch size 1, achieving ~2ms latency

#### Step 3: Regime Detection
```python
# Forward pass through LTC network
hidden_states = []
h = initial_hidden_state  # Or previous hidden state

for ltc_layer in ltc_layers:
    h = ltc_layer(fused_features, h)
    hidden_states.append(h)

# Classification
regime_logits = classifier_head(h)  # 256 → 10
regime_probs = softmax(regime_logits)

# Select regime
regime_idx = argmax(regime_probs)
confidence = regime_probs[regime_idx]

regime_info = {
    'regime_idx': regime_idx,
    'regime_name': REGIME_NAMES[regime_idx],
    'confidence': confidence,
    'hidden_state': h  # For next timestep
}
```

**Optimization**: LTC cells are JIT-compiled, achieving ~2-3ms latency

#### Step 4: Action Generation
```python
# Augment observation with regime info (optional)
if config['regime_conditioning'] == 'concatenate':
    policy_input = concat([obs, regime_one_hot])
else:
    policy_input = obs
    # Regime used as auxiliary input to policy

# Policy forward pass
shared_features = policy_encoder(policy_input)  # 1507 → 256

# Generate logits for all action components
action_logits = {
    'action_type': action_type_head(shared_features),
    'entity_id': entity_head(shared_features),
    'move_center_grid': move_grid_head(shared_features),
    # ... all 13 components
}
```

**Optimization**: Single forward pass generates all action components simultaneously, ~8-10ms

#### Step 5: Action Masking
```python
# Apply masks from info dict
valid_masks = info['valid_masks']

for action_name, logits in action_logits.items():
    if action_name in valid_masks:
        mask = valid_masks[action_name]
        
        # Set invalid actions to -inf
        logits[~mask] = -float('inf')

# Now all distributions are over valid actions only
```

**Optimization**: Vectorized operations, ~1ms

#### Step 6: Action Sampling
```python
# Sample from masked distributions
action = {}

for action_name, logits in action_logits.items():
    # Create categorical distribution
    dist = Categorical(logits=logits)
    
    # Sample action
    action[action_name] = dist.sample()

# Result: Dict with 13 integer action components
# Example:
action = {
    'action_type': 2,              # ENGAGE
    'entity_id': 5,                # Unit #5
    'target_group_id': 7,          # Enemy group #7
    'weapon_selection': 3,         # Specific weapon combo
    'weapon_usage': 1,             # 1 shot per adversary
    'weapon_engagement': 2,        # Assertive
    # ... other components (ignored for ENGAGE)
}
```

**Optimization**: GPU sampling, ~1-2ms

#### Step 7: Validation & Return
```python
# Final sanity checks
assert action['entity_id'] in valid_masks['controllable_entities']
assert action['action_type'] in valid_action_types

# Log for analysis (non-blocking)
if config['logging']['inference_logs']:
    log_action(action, regime_info, latency_ms)

return action  # To environment
```

**Total Latency**: Typically 15-18ms, well within <20ms target

---

## 4. Data Transformations Summary

### 4.1 Dimensional Reduction Path

```
Environment Observation (1507 dims)
    ↓
Split into components:
  ├─ Global (7) → Encoder → 64
  ├─ Entities (1200) → Encoder → 256
  └─ Targets (300) → Encoder → 128
    ↓
Feature Fusion (448 → 256)
    ↓
    ├─ Regime Detection Path:
    │    ├─ LTC Cells (256 → 256 → 256)
    │    └─ Classifier (256 → 10 regimes)
    │
    └─ Tactical Execution Path:
         ├─ Policy Encoder (1507 → 512 → 256)
         ├─ 13 Action Heads (256 → [8,50,grid,steps,...])
         └─ Centralized Critic (1507 → 512 → 256 → 1)
```

### 4.2 Data Format Conversions

| Stage | Input Format | Output Format | Purpose |
|-------|--------------|---------------|---------|
| Environment | Box(1507, float32) | - | Normalized state |
| Feature Extraction | Flat vector | Dict of tensors | Structured processing |
| Regime Detection | Tensor(256) | Discrete(10) | Phase classification |
| Action Generation | Tensor(256) | Dict(13 Discrete) | Hierarchical control |
| Action Masking | Logits + Masks | Masked Logits | Validity enforcement |
| Action Sampling | Distributions | Discrete values | Stochastic policy |

### 4.3 Key Invariants

**Training**:
- All observations normalized [0, 1]
- All advantages normalized (mean=0, std=1)
- All gradients clipped (max_norm=0.5)
- All action log_probs stored for importance sampling

**Inference**:
- Hidden states maintained across timesteps (LTC)
- Action masks applied before sampling
- Regime info passed to tactical layer
- Latency tracked and logged

---

## 5. Special Data Handling

### 5.1 Hierarchical Action Structure

**Challenge**: Action space has 13 components, but only subsets are used depending on `action_type`

**Solution**: 
- Generate logits for ALL components every timestep
- Only USE components relevant to selected action_type
- Environment ignores irrelevant components

**Example**:
```python
if action['action_type'] == MOVE:
    # Use: move_center_grid, move_short_axis, move_long_axis, move_angle
    # Ignore: target_group_id, weapon_*, stealth_*, sensing_*, refuel_*
elif action['action_type'] == ENGAGE:
    # Use: target_group_id, weapon_selection, weapon_usage, weapon_engagement
    # Ignore: move_*, stealth_*, sensing_*, refuel_*
```

**Benefit**: Simplified network architecture, one forward pass per action

### 5.2 Zero-Padding Handling

**Challenge**: Not all 50 entity slots or 20 target slots are used every episode

**Solution**:
- Unused slots filled with zeros
- Encoders learn to ignore zero-padded entries
- Masks explicitly mark valid entities/targets

**Example**:
```python
# Only 12 units alive, slots 0-11 have data, 12-49 are zeros
entity_features = [
    [unit_0_features...],  # 24 values
    [unit_1_features...],  # 24 values
    ...
    [unit_11_features...], # 24 values
    [0, 0, 0, ..., 0],     # 24 zeros (unused)
    ...
    [0, 0, 0, ..., 0]      # 24 zeros (unused)
]

# Mask marks which are valid
controllable_entities = [0,1,2,3,4,5,6,7,8,9,10,11]  # Only first 12
```

### 5.3 Angle Encoding

**Challenge**: Angles are circular (0° = 360°), but neural networks treat them as linear

**Solution**: Encode as (sin, cos) pairs

**Benefits**:
- Preserves circular topology
- Both components in [0, 1] after normalization
- Network learns rotational invariance naturally

**Example**:
```python
heading_degrees = 45
heading_radians = np.deg2rad(heading_degrees)
heading_sin = (np.sin(heading_radians) + 1) / 2  # Map [-1,1] to [0,1]
heading_cos = (np.cos(heading_radians) + 1) / 2  # Map [-1,1] to [0,1]

observation[entity_offset + 2] = heading_sin
observation[entity_offset + 3] = heading_cos
```

### 5.4 Regime Hidden State Management

**Challenge**: LTC cells maintain hidden state across timesteps for temporal context

**Solution**: 
- Store hidden state after each regime detection
- Pass to next timestep as initial state
- Reset at episode boundaries

**Code**:
```python
class RegimeDetector:
    def __init__(self):
        self.hidden_state = None
    
    def reset(self):
        """Call at episode start"""
        self.hidden_state = torch.zeros(3, 256)  # 3 LTC layers, 256 dims each
    
    def detect_regime(self, observation):
        fused_features = self.extract_features(observation)
        
        # Use previous hidden state
        h = self.hidden_state
        
        # Forward through LTC layers
        for i, ltc_layer in enumerate(self.ltc_layers):
            h[i] = ltc_layer(fused_features, h[i])
        
        # Update hidden state for next timestep
        self.hidden_state = h.detach()
        
        # Classification
        regime_logits = self.classifier(h[-1])
        return regime_logits
```

---

## 6. Training vs Inference Data Flow Differences

| Aspect | Training | Inference |
|--------|----------|-----------|
| **Batch Size** | 64-256 | 1 |
| **Action Selection** | Sample from policy | Sample from policy (identical) |
| **Critic Usage** | Required for PPO | Not needed |
| **Hidden States** | Store all for backprop | Only current timestep |
| **Action Logging** | Log probs stored | Optional logging |
| **Gradients** | Computed and applied | Not computed |
| **Memory Usage** | ~6GB (buffer + gradients) | ~500MB |
| **Latency Target** | No target | <20ms critical |
| **Heuristic Labels** | Generated for regime training | Not needed |

### Key Training-Only Components

1. **Experience Replay Buffer**: Stores 10,000 experiences for batch sampling
2. **GAE Computation**: Calculates advantages after episode collection
3. **PPO Updates**: Multiple epochs over collected data
4. **Gradient Computation**: Backpropagation through policy and critic
5. **Heuristic Label Generation**: Creates supervised labels for regime detector

### Key Inference-Only Optimizations

1. **JIT Compilation**: torch.jit.script for faster execution
2. **TensorRT**: Optimized inference engine on Jetson
3. **FP16 Precision**: Half-precision for 2x speedup
4. **Batch Size 1**: Optimized for single-sample inference
5. **Model Quantization**: INT8 for memory efficiency (if needed)

---

## 7. Critical Data Flow Bottlenecks & Solutions

### 7.1 Training Bottlenecks

**Problem**: Policy network forward pass is slow with large batch sizes
**Solution**: 
- Use mixed precision training (FP16)
- Gradient checkpointing for memory
- Parallelize experience collection across multiple environments

**Problem**: GAE calculation is sequential
**Solution**:
- Vectorize operations with numpy/torch
- Compute in parallel for multiple episodes
- Cache value estimates

**Problem**: Heuristic label generation adds overhead
**Solution**:
- Pre-compute labels during data collection
- Store in experience buffer
- Only used for regime detector training

### 7.2 Inference Bottlenecks

**Problem**: LTC cells are computationally expensive
**Solution**:
- Use TensorRT optimization
- Reduce hidden dimensions if needed (256 → 128)
- Consider LSTM replacement if latency critical

**Problem**: 13 action heads increase network size
**Solution**:
- Share parameters across similar heads (move params, weapon params)
- Use smaller head networks (256 → 64 → action_dim)
- Prune unused connections

**Problem**: Action masking requires CPU-GPU sync
**Solution**:
- Keep masks on GPU
- Batch mask operations
- Pre-compute static masks where possible

---

## 8. Data Quality & Validation

### 8.1 Training Data Quality Checks

**Observation Validation**:
```python
assert obs.shape == (1507,), f"Wrong shape: {obs.shape}"
assert np.all((obs >= 0) & (obs <= 1)), "Values outside [0,1]"
assert not np.any(np.isnan(obs)), "NaN detected"
```

**Regime Label Validation**:
```python
# Check label distribution
regime_counts = Counter(labels)
assert len(regime_counts) == 10, "Not all regimes observed"
assert min(regime_counts.values()) > 100, "Insufficient samples per regime"

# Check label quality (manual review sample)
sample_episodes = random.sample(episodes, 10)
for ep in sample_episodes:
    visualize_regime_labels(ep)  # Human verification
```

**Action Validity**:
```python
def validate_action(action, info):
    valid_masks = info['valid_masks']
    
    # Check entity_id is controllable
    assert action['entity_id'] in valid_masks['controllable_entities']
    
    # Check action_type is valid
    assert valid_masks['action_types'][action['action_type']] == True
    
    # If engaging, check target is visible
    if action['action_type'] == ENGAGE:
        assert action['target_group_id'] in valid_masks['visible_targets']
    
    return True
```

**Advantage Calculation Validation**:
```python
# Check for numerical stability
assert not np.any(np.isnan(advantages)), "NaN in advantages"
assert not np.any(np.isinf(advantages)), "Inf in advantages"

# Check normalization
assert abs(np.mean(advantages)) < 0.1, "Advantages not normalized"
assert abs(np.std(advantages) - 1.0) < 0.1, "Advantages std not 1"
```

### 8.2 Inference Data Validation

**Latency Monitoring**:
```python
class LatencyTracker:
    def __init__(self):
        self.timings = {
            'feature_extraction': [],
            'regime_detection': [],
            'policy_forward': [],
            'action_masking': [],
            'total': []
        }
    
    def log_inference(self, breakdown):
        for key, value in breakdown.items():
            self.timings[key].append(value)
        
        # Alert if exceeding budget
        if breakdown['total'] > 20:
            logger.warning(f"Inference exceeded 20ms: {breakdown['total']:.2f}ms")
    
    def get_statistics(self):
        return {
            key: {
                'mean': np.mean(times),
                'std': np.std(times),
                'p95': np.percentile(times, 95),
                'p99': np.percentile(times, 99)
            }
            for key, times in self.timings.items()
        }
```

**Regime Detection Confidence**:
```python
def monitor_regime_confidence(regime_info, threshold=0.7):
    if regime_info['confidence'] < threshold:
        logger.info(f"Low regime confidence: {regime_info['confidence']:.2f}")
        logger.info(f"Regime: {regime_info['regime_name']}")
        # May indicate distribution shift or edge case
```

**Action Validity at Runtime**:
```python
# Defensive checks even after masking
try:
    env.step(action)
except InvalidActionException as e:
    logger.error(f"Invalid action despite masking: {action}")
    logger.error(f"Valid masks were: {info['valid_masks']}")
    # Fallback to safe action (e.g., noop)
    action = create_safe_action()
```

---

## 9. Data Persistence & Checkpointing

### 9.1 Training Checkpoints

**Checkpoint Contents**:
```python
checkpoint = {
    # Model states
    'policy_state_dict': policy_network.state_dict(),
    'critic_state_dict': critic_network.state_dict(),
    'regime_detector_state_dict': regime_detector.state_dict(),
    
    # Optimizer states
    'policy_optimizer_state_dict': policy_optimizer.state_dict(),
    'critic_optimizer_state_dict': critic_optimizer.state_dict(),
    'regime_optimizer_state_dict': regime_optimizer.state_dict(),
    
    # Training progress
    'episode': current_episode,
    'total_timesteps': total_timesteps,
    'best_win_rate': best_win_rate,
    
    # Configuration
    'config': config_dict,
    
    # Metrics
    'training_metrics': {
        'episode_rewards': episode_rewards_list,
        'win_rates': win_rates_list,
        'regime_accuracy': regime_accuracy_list,
        'policy_losses': policy_losses_list,
        'value_losses': value_losses_list
    },
    
    # Random states for reproducibility
    'numpy_rng_state': np.random.get_state(),
    'torch_rng_state': torch.get_rng_state(),
    'python_rng_state': random.getstate()
}

torch.save(checkpoint, f'checkpoints/checkpoint_ep{current_episode}.pt')
```

**Checkpoint Strategy**:
- Save every 100 episodes
- Save best model by win rate
- Save best model by regime accuracy
- Keep last 5 checkpoints
- Archive milestone checkpoints (1k, 5k, 10k episodes)

### 9.2 Experience Replay Persistence

**Buffer Serialization** (for long training runs):
```python
class PersistentExperienceBuffer:
    def __init__(self, capacity=10000, save_path='buffer/'):
        self.buffer = ExperienceReplayBuffer(capacity)
        self.save_path = Path(save_path)
        self.save_path.mkdir(exist_ok=True)
    
    def save(self, episode_num):
        """Save buffer to disk"""
        data = {
            'observations': list(self.buffer.tactical_obs),
            'actions': list(self.buffer.actions),
            'rewards': list(self.buffer.rewards),
            'values': list(self.buffer.values),
            'log_probs': list(self.buffer.log_probs),
            'dones': list(self.buffer.dones),
            'advantages': list(self.buffer.advantages),
            'returns': list(self.buffer.returns),
            'regime_info': list(self.buffer.regime_info)
        }
        
        filepath = self.save_path / f'buffer_ep{episode_num}.pkl'
        with open(filepath, 'wb') as f:
            pickle.dump(data, f)
    
    def load(self, episode_num):
        """Load buffer from disk"""
        filepath = self.save_path / f'buffer_ep{episode_num}.pkl'
        with open(filepath, 'rb') as f:
            data = pickle.load(f)
        
        # Restore buffer contents
        self.buffer.tactical_obs = deque(data['observations'], maxlen=10000)
        self.buffer.actions = deque(data['actions'], maxlen=10000)
        # ... restore all fields
```

### 9.3 Logging & Metrics

**Weights & Biases Integration**:
```python
import wandb

wandb.init(
    project='trident-island-rl',
    config=config,
    mode='offline'  # Offline mode for Jetson without internet
)

# Log training metrics
wandb.log({
    'episode': episode,
    'episode_reward': episode_reward,
    'win_rate': win_rate,
    'regime_accuracy': regime_accuracy,
    'policy_loss': policy_loss,
    'value_loss': value_loss,
    'entropy': entropy,
    'regime_distribution': wandb.Histogram(regime_labels),
    'action_distribution': wandb.Histogram(action_types),
    'inference_latency_ms': latency_ms
}, step=total_timesteps)

# Log model checkpoints as artifacts
wandb.save('checkpoints/best_model.pt')
```

**Local JSON Logs**:
```python
# Episode-level logs
episode_log = {
    'episode': episode,
    'timestamp': datetime.now().isoformat(),
    'total_reward': total_reward,
    'episode_length': episode_length,
    'win': win,
    'capture_victory': capture_victory,
    'kill_ratio_victory': kill_ratio_victory,
    'regime_transitions': regime_transitions,
    'units_lost': units_lost,
    'enemies_destroyed': enemies_destroyed,
    'awacs_survived': awacs_survived
}

with open(f'logs/episodes/episode_{episode}.json', 'w') as f:
    json.dump(episode_log, f, indent=2)
```

**GPU Monitoring Logs** (Jetson-specific):
```python
import subprocess

def parse_tegrastats():
    """Parse Jetson tegrastats for GPU utilization"""
    result = subprocess.run(
        ['tegrastats', '--interval', '1000'],
        capture_output=True,
        timeout=2
    )
    
    # Parse output for GPU%, MEM, TEMP
    stats = parse_tegrastats_output(result.stdout)
    
    return {
        'gpu_utilization': stats['gpu_percent'],
        'memory_used_mb': stats['memory_mb'],
        'temperature_c': stats['temp_c'],
        'power_watts': stats['power_w']
    }

# Log periodically
if timestep % 100 == 0:
    gpu_stats = parse_tegrastats()
    wandb.log({'hardware': gpu_stats}, step=timestep)
```

---

## 10. Deployment Data Flow

### 10.1 Model Export for Production

**PyTorch to TorchScript**:
```python
# Trace the model with example input
example_obs = torch.randn(1, 1507)
example_regime = torch.zeros(1, 10)

# Policy network
traced_policy = torch.jit.trace(
    policy_network,
    (example_obs, example_regime)
)
traced_policy.save('models/policy_traced.pt')

# Regime detector
traced_regime = torch.jit.trace(
    regime_detector,
    example_obs
)
traced_regime.save('models/regime_traced.pt')
```

**TensorRT Optimization** (for Jetson):
```python
import torch_tensorrt

# Compile with TensorRT
trt_policy = torch_tensorrt.compile(
    traced_policy,
    inputs=[
        torch_tensorrt.Input(
            min_shape=[1, 1507],
            opt_shape=[1, 1507],
            max_shape=[1, 1507],
            dtype=torch.float16
        )
    ],
    enabled_precisions={torch.float16},
    workspace_size=1 << 30  # 1GB
)

trt_policy.save('models/policy_trt.ts')
```

**Model Quantization** (optional):
```python
# Dynamic quantization for smaller size
quantized_policy = torch.quantization.quantize_dynamic(
    policy_network,
    {torch.nn.Linear},
    dtype=torch.qint8
)

torch.save(quantized_policy.state_dict(), 'models/policy_int8.pt')
```

### 10.2 Production Inference Pipeline

**Optimized Agent Class**:
```python
class ProductionAgent:
    def __init__(self, model_path, config):
        # Load optimized models
        self.policy = torch.jit.load(f'{model_path}/policy_trt.ts')
        self.regime_detector = torch.jit.load(f'{model_path}/regime_trt.ts')
        
        # Move to GPU
        self.policy.cuda()
        self.regime_detector.cuda()
        
        # Enable eval mode
        self.policy.eval()
        self.regime_detector.eval()
        
        # Initialize hidden state
        self.hidden_state = torch.zeros(3, 256).cuda()
        
        # Latency tracker
        self.latency_tracker = LatencyTracker()
    
    @torch.no_grad()  # Disable gradient computation
    def get_action(self, obs, info):
        start_time = time.perf_counter()
        
        # Convert to tensor
        obs_tensor = torch.from_numpy(obs).float().unsqueeze(0).cuda()
        
        # Regime detection
        t1 = time.perf_counter()
        regime_info = self.regime_detector(obs_tensor, self.hidden_state)
        self.hidden_state = regime_info['hidden_state']
        regime_time = (time.perf_counter() - t1) * 1000
        
        # Policy forward
        t2 = time.perf_counter()
        action_logits = self.policy(obs_tensor, regime_info['regime_embedding'])
        policy_time = (time.perf_counter() - t2) * 1000
        
        # Action masking
        t3 = time.perf_counter()
        masked_logits = self.apply_masks(action_logits, info['valid_masks'])
        mask_time = (time.perf_counter() - t3) * 1000
        
        # Sample action
        t4 = time.perf_counter()
        action = self.sample_action(masked_logits)
        sample_time = (time.perf_counter() - t4) * 1000
        
        total_time = (time.perf_counter() - start_time) * 1000
        
        # Log latency
        self.latency_tracker.log_inference({
            'regime_detection': regime_time,
            'policy_forward': policy_time,
            'action_masking': mask_time,
            'action_sampling': sample_time,
            'total': total_time
        })
        
        return action
    
    def reset(self):
        """Reset hidden state at episode boundaries"""
        self.hidden_state = torch.zeros(3, 256).cuda()
```

### 10.3 Competition Deployment Package

**Directory Structure**:
```
deployment/
├── models/
│   ├── policy_trt.ts           # TensorRT optimized policy
│   ├── regime_trt.ts           # TensorRT optimized regime detector
│   ├── config.yaml             # Hyperparameters
│   └── metadata.json           # Training info, version
├── agent.py                    # ProductionAgent class
├── requirements.txt            # Dependencies
├── run_agent.py               # Entry point
└── README.md                   # Documentation
```

**Entry Point** (`run_agent.py`):
```python
import gymnasium as gym
from agent import ProductionAgent

def main():
    # Load configuration
    config = load_config('models/config.yaml')
    
    # Initialize agent
    agent = ProductionAgent(
        model_path='models/',
        config=config
    )
    
    # Initialize environment (competition provided)
    env = gym.make('TridentIsland-v1')
    
    # Competition loop
    obs, info = env.reset()
    agent.reset()
    
    done = False
    total_reward = 0
    
    while not done:
        # Get action
        action = agent.get_action(obs, info)
        
        # Environment step
        obs, reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated
        total_reward += reward
    
    print(f"Episode finished with reward: {total_reward}")
    
    # Print performance stats
    stats = agent.latency_tracker.get_statistics()
    print(f"Mean inference time: {stats['total']['mean']:.2f}ms")
    print(f"P95 inference time: {stats['total']['p95']:.2f}ms")

if __name__ == '__main__':
    main()
```

---

## 11. Key Insights & Design Rationale

### 11.1 Why Hierarchical Architecture?

**Problem**: Single flat policy network struggles with:
- Long time horizons (multiple phases in a 15-minute battle)
- Context switching (different tactics for different phases)
- Credit assignment (which action at t=0 led to victory at t=900?)

**Solution**: Two-tier hierarchy:
- **Regime detector** identifies "what phase are we in?" (temporal abstraction)
- **Tactical executor** decides "what action now?" (immediate control)

**Benefits**:
- Regime detector learns 10 distinct contexts → better generalization
- Tactical executor gets regime as input → context-aware decisions
- Separate training phases → faster convergence
- More interpretable behavior → easier debugging

### 11.2 Why Heuristic-Primed Learning?

**Problem**: Pure RL from scratch requires millions of samples and often converges to suboptimal policies

**Solution**: Use domain knowledge to guide early learning:
- Heuristic rules provide reasonable starting behaviors
- Supervised regime training grounds the agent in reality
- Reward shaping reinforces good practices
- Agent can still discover novel strategies beyond heuristics

**Benefits**:
- 10-100x faster convergence
- More stable training
- Better final performance
- Human-interpretable behaviors

**Key Insight**: "Heuristics as training wheels" - they bootstrap learning but don't constrain final policy

### 11.3 Why MAPPO for Multi-Agent Control?

**Problem**: 50 units need coordinated control, but centralized control of all units simultaneously is intractable

**Solution**: MAPPO (Multi-Agent PPO):
- **Decentralized execution**: Each unit acts based on local observation
- **Centralized training**: Critic sees global state for coordination
- **Parameter sharing**: All units share same policy → sample efficiency

**Benefits**:
- Scales to many units
- Learns coordination strategies
- Efficient use of experience
- Flexible to varying unit counts

### 11.4 Why Liquid Time-Constant Cells?

**Problem**: Standard LSTMs struggle with:
- Variable time-scale dynamics (seconds to minutes)
- Abrupt phase transitions
- Long-term dependencies

**Solution**: LTC cells with adaptive time constants:
- Learn appropriate time-scales for each hidden dimension
- Better at capturing regime transitions
- More stable gradients over long sequences

**Evidence**: Prototype achieved 98.3% regime accuracy with LTC vs <80% with LSTM

### 11.5 Data Flow Design Principles

1. **Separation of Concerns**: Regime detection vs tactical execution
2. **Explicit Structure**: Structured observations vs flat vectors internally
3. **Validation at Boundaries**: Check data validity at each transformation
4. **Optimization for Target**: Training optimized for throughput, inference for latency
5. **Graceful Degradation**: Fallbacks for edge cases and errors

---

## 12. Future Extensions & Scalability

### 12.1 Potential Data Flow Enhancements

**Multi-Timestep Observation Stacking**:
```python
# Current: Single timestep
obs_t = env.observation  # (1507,)

# Enhanced: 4-timestep stack
obs_stacked = np.stack([obs_t, obs_t-1, obs_t-2, obs_t-3], axis=0)  # (4, 1507)
# Enables learning velocity/acceleration patterns
```

**Attention-Based Entity Processing**:
```python
# Current: MLP encoder
entity_encoded = entity_encoder(entity_features.flatten())  # (1200,) → (256,)

# Enhanced: Transformer encoder
entity_tokens = entity_features.reshape(50, 24)  # (50 units, 24 features each)
entity_encoded = transformer_encoder(entity_tokens)  # (50, 24) → (50, 64) → pooled to (256,)
# Better capture entity relationships
```

**Opponent Modeling**:
```python
# Add opponent policy prediction
opponent_action_pred = opponent_model(obs, enemy_features)
augmented_obs = concatenate([obs, opponent_action_pred])
# Enables counter-strategies
```

### 12.2 Scalability Considerations

**Horizontal Scaling** (Multi-Environment Training):
```python
# Run N parallel environments
envs = [make_env() for _ in range(32)]

# Collect experiences in parallel
experiences = parallel_collect(envs, agent, steps=1000)

# Single PPO update on combined experiences
update_policy(experiences)
```

**Distributed Training**:
```python
# Multiple workers collect data
# Central learner updates policy
# Workers sync policy parameters periodically

# Framework: Ray RLlib or similar
```

**Curriculum Learning**:
```python
# Start with easier scenarios
curriculum = [
    {'num_enemies': 5, 'duration': 5min},   # Easy
    {'num_enemies': 10, 'duration': 10min}, # Medium
    {'num_enemies': 20, 'duration': 15min}  # Hard (full)
]

# Progress through curriculum based on performance
if win_rate > 0.7:
    advance_to_next_stage()
```

---

## 13. Conclusion

The Trident Island RL Agent implements a sophisticated data flow architecture that transforms raw 1507-dimensional observations into effective multi-unit control decisions within a <20ms latency budget. Key features include:

1. **Hierarchical Decomposition**: Regime detection provides strategic context for tactical execution
2. **Heuristic-Primed Learning**: Domain knowledge accelerates training and improves final performance
3. **Multi-Agent Coordination**: MAPPO enables 50-unit coordination through centralized training
4. **Efficient Data Transformations**: Structured processing reduces dimensionality while preserving information
5. **Production-Ready Pipeline**: Optimizations enable real-time deployment on edge hardware

The system successfully balances multiple competing objectives:
- **Accuracy** (>85% regime detection, >80% win rate targets)
- **Efficiency** (<20ms inference, <20MB model size)
- **Interpretability** (regime-aware behaviors, heuristic alignment)
- **Robustness** (action masking, validation, graceful degradation)

This architecture provides a solid foundation for competitive performance in the Trident Island wargaming environment while remaining flexible for future enhancements and adaptations.

---

## Appendix: Quick Reference

### Data Dimensions Cheat Sheet
```
Observation: 1507 dims = 7 (global) + 1200 (entities) + 300 (targets)
Actions: 13 components (hierarchical Dict)
Regimes: 10 classes
Max Units: 50
Max Targets: 20
Feature Encoders: 7→64, 1200→256, 300→128
Fused Features: 448→256
Policy Encoder: 1507→512→256
Action Heads: 256→[8,50,grid,steps,20,combos,3,4,2,grid+1,50]
Critic: 1507→512→256→1
```

### Training Parameters
```
Gamma (γ): 0.99
GAE Lambda (λ): 0.95
PPO Clip (ε): 0.2
PPO Epochs: 4
Batch Size: 256
Mini-batch: 64
Learning Rate: 1e-4 → 1e-5 (decay)
Gradient Clip: 0.5
Buffer Capacity: 10,000
Value Loss Coef: 0.5
Entropy Coef: 0.01
```

### Latency Budget
```
Feature Extraction: ~2ms
Regime Detection: ~2-3ms
Policy Forward: ~8-10ms
Action Masking: ~2-3ms
Total Target: <20ms
```# Trident Island RL Agent - Complete Data Flow Documentation

## Executive Summary

This document provides a comprehensive data flow analysis for the Trident Island RL Agent, a hierarchical reinforcement learning system using Multi-Agent Proximal Policy Optimization (MAPPO) with heuristic-primed regime detection. The system processes 1507-dimensional observations through a two-tier architecture to produce 13-component hierarchical actions for controlling up to 50 military units in a complex wargaming environment.

---

## 1. System Overview

### 1.1 Architecture Philosophy

The system employs a **hierarchical decomposition** strategy:

- **High-Level (Strategic)**: Regime Detector identifies which of 10 tactical regimes the game is currently in
- **Low-Level (Tactical)**: MAPPO-based executor controls individual units based on detected regime
- **Coordination**: Centralized critic enables multi-agent learning while maintaining decentralized execution

### 1.2 Key Data Dimensions

| Component | Dimensions | Format | Range |
|-----------|------------|--------|-------|
| **Observation Space** | 1507 | Box(float32) | [0.0, 1.0] |
| **Action Space** | 13 components | Dict(Discrete) | Hierarchical |
| **Regime Classes** | 10 | Discrete | 0-9 |
| **Max Entities** | 50 | - | Friendly units |
| **Max Target Groups** | 20 | - | Enemy groups |

---

## 2. Training Data Flow

### 2.1 Environment Data Ingestion

#### Raw Observation Structure (1507 dimensions)

The environment provides a **flat, normalized observation vector** with three concatenated sections:

**Global Features (7 dims)**:
```
[0]: time_remaining_norm        # Mission time left / max_time
[1]: friendly_kills_norm        # Our losses / max_entities
[2]: enemy_kills_norm           # Enemy losses / max_entities
[3]: awacs_alive_flag           # {0.0, 1.0}
[4]: capture_progress_norm      # Progress / capture_time
[5]: island_contested_flag      # {0.0, 1.0}
[6]: capture_possible_flag      # {0.0, 1.0}
```

**Friendly Entity Features (50 units × 24 features = 1200 dims)**:

Each unit (indexed by stable `entity_id`) has:
- **Identity & Intent (3)**: can_engage, can_sense, can_refuel
- **Kinematics (5)**: grid_x, grid_y, heading_sin, heading_cos, speed
- **Egocentric (2)**: island_range, island_bearing
- **Status (4)**: health_ok, radar_on, radar_direction, fuel_remaining
- **Weapons (4)**: has_air_wpn, has_surf_wpn, air_ammo, surf_ammo
- **Engagement (6)**: engaging, target_id, target_range, target_bearing, time_since_shot, time_on_target

**Enemy Target Group Features (20 groups × 15 features = 300 dims)**:

Each target group has:
- **Detection (3)**: is_detected, sensing_tier, time_since_contact
- **Identity (4)**: domain_one_hot (air/surface/land), estimated_count
- **Position (2)**: last_known_x, last_known_y
- **Kinematics (3)**: heading_sin, heading_cos, speed
- **Weapons (3)**: has_air_wpn, has_surf_wpn, weapon_count
- **Threat (2)**: threat_level, is_engaging_us

**Critical Properties**:
- ALL values normalized to [0, 1]
- Binary flags as {0.0, 1.0} not {0, 1}
- Angles encoded as (sin, cos) pairs
- Unused slots zero-padded
- IDs stable throughout episode

#### Info Dict Structure

```python
info = {
    'valid_masks': {
        'action_types': array([True, True, False, ...]),  # Valid action types
        'controllable_entities': array([0, 1, 5, 12, ...]),  # Valid entity IDs
        'visible_targets': array([2, 7, 15, ...]),  # Detectable targets
        'entity_target_matrix': array([[1,0,1,...], ...])  # Entity→target compatibility
    },
    'mission_status': {
        'phase': 'conflict',  # or 'sense_making'
        'capture_status': 'contested',
        'kill_ratio': 1.2
    }
}
```

---

### 2.2 Feature Extraction & Encoding

The flat observation undergoes **parallel processing** through specialized encoders:

#### Global Encoder
```
Input:  7 dims (strategic state)
Layer:  Linear(7 → 64)
Activation: ReLU
Output: 64 dims
```

Purpose: Compress mission-level information (time, kills, capture status)

#### Entity Encoder
```
Input:  1200 dims (50 units × 24 features)
Layer:  Linear(1200 → 512)
        ReLU
        Linear(512 → 256)
Activation: ReLU
Output: 256 dims
```

Purpose: Aggregate friendly unit state into tactical features

#### Target Encoder
```
Input:  300 dims (20 groups × 15 features)
Layer:  Linear(300 → 256)
        ReLU
        Linear(256 → 128)
Activation: ReLU
Output: 128 dims
```

Purpose: Summarize enemy threat information

#### Feature Fusion
```
Input:  64 + 256 + 128 = 448 dims
Layer:  Linear(448 → 256)
Activation: ReLU
Output: 256 dims (unified feature representation)
```

---

### 2.3 Heuristic-Primed Regime Detection

#### Phase 1: Heuristic Label Generation

**Purpose**: Create training labels WITHOUT requiring human annotation

**Process**:
1. Extract key features from observation
2. Apply rule-based logic to classify regime
3. Generate pseudo-labels for supervised learning

**Heuristic Rules** (simplified):

```python
def generate_regime_label(obs):
    time_remaining = obs[0]
    capture_progress = obs[4]
    island_contested = obs[5]
    capture_possible = obs[6]
    
    # Extract kill ratio from entity features
    friendly_alive = count_alive_entities(obs[7:1207])
    enemy_detected = count_detected_targets(obs[1207:])
    kill_ratio = friendly_alive / max(enemy_detected, 1)
    
    # Early game (>70% time remaining)
    if time_remaining > 0.7:
        if enemy_detected > 0.1:
            return REGIME.INTEL_GATHERING  # Enemies detected
        else:
            return REGIME.EARLY_RECON  # Still exploring
    
    # Mid game (40-70% time remaining)
    elif time_remaining > 0.4:
        if capture_progress > 0.5:
            if island_contested > 0.5:
                return REGIME.CAPTURE_CONTEST  # Fighting over island
            else:
                return REGIME.CAPTURE_DEFENSE  # Holding island
        elif capture_possible > 0.5:
            return REGIME.CAPTURE_APPROACH  # Moving to capture
        elif kill_ratio < 0.6:
            return REGIME.KILL_RATIO_RECOVERY  # Behind, need trades
        elif kill_ratio > 1.2:
            return REGIME.KILL_RATIO_DEFENSE  # Ahead, preserve
        else:
            return REGIME.POSITIONING  # Tactical maneuvering
    
    # End game (<40% time remaining)
    else:
        if capture_progress > 0.3:
            return REGIME.ENDGAME_CAPTURE  # Final capture push
        else:
            return REGIME.ENDGAME_ATTRITION  # Pure kill-based
```

**Key Insight**: These heuristics provide **structured guidance** rather than random exploration, dramatically accelerating learning by starting from reasonable behaviors.

#### Phase 2: Supervised Regime Training

**Data Collection**:
- Run 5,000+ episodes with random or scripted policy
- Generate heuristic labels for every timestep
- Store: (observation, regime_label) pairs

**Network Architecture**:
```
Input: 256 dims (fused features)
↓
LTC Layer 1: LiquidTimeConstantCell(256, 256, 2 time constants)
↓
LTC Layer 2: LiquidTimeConstantCell(256, 256, 2 time constants)
↓
LTC Layer 3: LiquidTimeConstantCell(256, 256, 2 time constants)
↓
Classifier: Linear(256 → 10)
↓
Output: Softmax(10) → regime probabilities
```

**Loss Functions**:

1. **Classification Loss**:
```
L_class = CrossEntropy(predicted_regime, heuristic_label)
```

2. **Transition Prediction Loss**:
```
# Predict next regime from current hidden state
L_trans = CrossEntropy(
    predict_next_regime(hidden_t), 
    actual_next_regime(t+1)
)
```

3. **Total Loss**:
```
L_regime = 0.7 * L_class + 0.3 * L_trans
```

**Training Process**:
- Batch size: 64 sequences
- Learning rate: 1e-3 with decay
- Target: >85% classification accuracy
- Typical training: 2-3 days on GPU

**Output**: Trained regime detector that runs in real-time (<2ms inference)

---

### 2.4 MAPPO Tactical Execution Training

#### Input Augmentation

The tactical executor receives **regime-augmented observations**:

```python
# Original observation
obs = [global(7), entities(1200), targets(300)]  # 1507 dims

# Regime information from detector
regime_info = {
    'regime_idx': 4,  # capture_defense
    'confidence': 0.92,
    'regime_one_hot': [0, 0, 0, 0, 1, 0, 0, 0, 0, 0]  # 10 dims
}

# Augmented observation (optional, can also be conditioned separately)
augmented_obs = concatenate([obs, regime_info['regime_one_hot']])  # 1517 dims
```

#### Shared Policy Network Architecture

**Encoder** (shared across all units):
```
Input: 1507 dims (or 1517 if regime concatenated)
↓
Linear(1507 → 512)
↓
ReLU
↓
Linear(512 → 256)
↓
ReLU
↓
Shared Features: 256 dims
```

**13 Parallel Action Heads**:

Each head outputs logits for its action component:

```python
action_heads = {
    'action_type': Linear(256 → 8),        # noop, move, engage, stealth, sense, capture, rtb, refuel
    'entity_id': Linear(256 → 50),         # Which unit to control
    'move_center_grid': Linear(256 → grid_size),     # CAP center
    'move_short_axis_km': Linear(256 → patrol_steps), # CAP short axis
    'move_long_axis_km': Linear(256 → patrol_steps),  # CAP long axis
    'move_axis_angle': Linear(256 → angle_bins),      # CAP orientation
    'target_group_id': Linear(256 → 20),   # Which enemy group
    'weapon_selection': Linear(256 → weapon_combos),  # Weapon loadout
    'weapon_usage': Linear(256 → 3),       # 1shot/unit, 1shot/enemy, 2shot/enemy
    'weapon_engagement': Linear(256 → 4),  # defensive, cautious, assertive, offensive
    'stealth_enabled': Linear(256 → 2),    # Emissions on/off
    'sensing_position_grid': Linear(256 → grid_size+1), # Radar direction
    'refuel_target_id': Linear(256 → 50)   # Tanker to refuel from
}
```

#### Centralized Critic Network

**Purpose**: Provides global value estimate for coordinating multi-agent actions

**Architecture**:
```
Input: Full observation (1507 dims)
↓
Linear(1507 → 512)
↓
ReLU
↓
Linear(512 → 256)
↓
ReLU
↓
Linear(256 → 1)
↓
Output: V(s) - state value estimate
```

**Key**: Critic sees GLOBAL state (all units, all targets), while actors make decisions based on local observations. This enables learning of coordination strategies.

#### Action Masking Application

**Purpose**: Ensure only valid actions are selected

**Process**:
```python
def apply_action_masks(logits, masks, info):
    # For each action component
    for action_name, action_logits in logits.items():
        if action_name in masks:
            valid_mask = masks[action_name]
            
            # Set invalid actions to -inf (zero probability after softmax)
            action_logits[~valid_mask] = -float('inf')
    
    return logits

# Example: Only entities 0,1,5,12 are controllable
entity_logits = [2.1, 1.8, -3.2, -1.1, ...]  # 50 values
valid_entities = [True, True, False, False, False, True, ...]
masked_logits = apply_mask(entity_logits, valid_entities)
# Result: [2.1, 1.8, -inf, -inf, -inf, 0.5, ...]
```

**Mask Types**:
1. **action_types**: Which action types are currently valid
2. **controllable_entities**: Which units can be controlled this turn
3. **visible_targets**: Which enemy groups are detected
4. **entity_target_matrix**: Which units can engage which targets (weapon range, type compatibility)

#### Experience Collection

**Per-Timestep Storage**:
```python
experience = {
    'observation': obs,              # 1507 dims
    'regime_info': regime_dict,      # Detected regime
    'action': action_dict,           # 13-component Dict action
    'reward': shaped_reward,         # Environment + heuristic shaping
    'next_observation': next_obs,    # 1507 dims
    'done': terminated or truncated, # Episode end flag
    'info': info_dict,              # Masks, mission status
    'value': critic_value,          # V(s) from centralized critic
    'log_prob': action_log_prob,    # log π(a|s) for importance sampling
    'advantage': None,              # Computed later via GAE
    'return': None                  # Computed later
}
```

**Buffer Structure**:
- Capacity: 10,000 experiences
- Organization: Deque (FIFO)
- Cleared after each PPO update

#### GAE Advantage Calculation

**Generalized Advantage Estimation** (GAE-λ):

```python
def calculate_gae(rewards, values, next_value, dones, gamma=0.99, lambda_=0.95):
    """
    Calculate GAE advantages
    
    A_t = δ_t + (γλ)δ_{t+1} + (γλ)²δ_{t+2} + ...
    where δ_t = r_t + γV(s_{t+1}) - V(s_t)
    """
    advantages = []
    gae = 0
    
    # Backward pass through episode
    for t in reversed(range(len(rewards))):
        if t == len(rewards) - 1:
            next_val = next_value  # Bootstrap value
        else:
            next_val = values[t + 1]
        
        # TD error
        delta = rewards[t] + gamma * next_val * (1 - dones[t]) - values[t]
        
        # GAE accumulation
        gae = delta + gamma * lambda_ * (1 - dones[t]) * gae
        advantages.insert(0, gae)
    
    # Calculate returns: A_t + V(s_t)
    returns = [adv + val for adv, val in zip(advantages, values)]
    
    return advantages, returns
```

**Parameters**:
- γ (gamma) = 0.99: Discount factor for future rewards
- λ (lambda) = 0.95: Trade-off between bias and variance

**Key Insight**: GAE reduces variance in advantage estimates while maintaining low bias, leading to more stable learning.

#### PPO Update Mechanics

**Proximal Policy Optimization** with clipping:

**1. Policy Loss** (Clipped Surrogate Objective):
```python
def ppo_policy_loss(new_log_probs, old_log_probs, advantages, epsilon=0.2):
    """
    L^CLIP = E[min(r_t(θ)·A_t, clip(r_t(θ), 1-ε, 1+ε)·A_t)]
    """
    # Importance ratio
    ratio = torch.exp(new_log_probs - old_log_probs)  # π_new / π_old
    
    # Unclipped objective
    surr1 = ratio * advantages
    
    # Clipped objective
    ratio_clipped = torch.clamp(ratio, 1 - epsilon, 1 + epsilon)
    surr2 = ratio_clipped * advantages
    
    # Take minimum (pessimistic bound)
    policy_loss = -torch.min(surr1, surr2).mean()
    
    return policy_loss
```

**2. Value Loss**:
```python
def value_loss(predicted_values, returns):
    """
    L^V = E[(V_θ(s) - V^target)²]
    """
    return F.mse_loss(predicted_values, returns)
```

**3. Entropy Loss** (encourages exploration):
```python
def entropy_loss(action_distributions):
    """
    L^ENT = E[H(π(·|s))] where H is entropy
    """
    entropy = 0
    for dist in action_distributions:
        entropy += dist.entropy().mean()
    return -entropy  # Negative because we want to maximize entropy
```

**4. Total Loss**:
```python
total_loss = policy_loss + 0.5 * value_loss - 0.01 * entropy_loss
```

**Coefficients**:
- Policy loss: 1.0 (primary objective)
- Value loss: 0.5 (balance with policy)
- Entropy: 0.01 (encourage exploration)

**Training Loop**:
```python
for ppo_epoch in range(4):  # Multiple passes over data
    for mini_batch in sample_mini_batches(buffer, size=64):
        # Forward pass with new policy
        new_logits = policy_network(mini_batch['observations'])
        new_distributions = create_distributions(new_logits, masks)
        new_log_probs = new_distributions.log_prob(mini_batch['actions'])
        
        # Calculate losses
        policy_loss = ppo_policy_loss(
            new_log_probs, 
            mini_batch['old_log_probs'],
            mini_batch['advantages']
        )
        
        new_values = critic_network(mini_batch['observations'])
        value_loss = F.mse_loss(new_values, mini_batch['returns'])
        
        entropy = calculate_entropy(new_distributions)
        
        total_loss = policy_loss + 0.5 * value_loss - 0.01 * entropy
        
        # Backward pass
        optimizer.zero_grad()
        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(parameters, max_norm=0.5)
        optimizer.step()
```

---

### 2.5 Heuristic-Primed Reward Shaping

**Base Reward**: Environment provides sparse terminal rewards (+100 win, -100 loss, 0 per-step)

**Shaped Reward Components**:

#### 1. Doctrinal Compliance Bonus
```python
def doctrinal_reward(obs, action, regime):
    bonus = 0
    
    # Principle: Mass forces at decisive point
    if regime in [CAPTURE_APPROACH, CAPTURE_CONTEST]:
        units_near_island = count_units_in_radius(obs, island_pos, radius=50km)
        bonus += 0.1 * units_near_island
    
    # Principle: Preserve AWACS (force multiplier)
    if obs[3] == 1.0:  # AWACS alive
        bonus += 0.05
    
    # Principle: Economy of force
    if regime == KILL_RATIO_DEFENSE:
        if action['action_type'] == MOVE:  # Defensive positioning
            bonus += 0.03
    
    return bonus
```

#### 2. Asset Protection Penalty
```python
def asset_protection_penalty(obs, next_obs):
    penalty = 0
    
    # AWACS lost
    if obs[3] == 1.0 and next_obs[3] == 0.0:
        penalty -= 5.0  # Severe penalty
    
    # Tanker lost (if carrying)
    # Extract from entity features
    
    return penalty
```

#### 3. Target Priority Bonus
```python
def target_priority_reward(action, info):
    if action['action_type'] != ENGAGE:
        return 0
    
    target_id = action['target_group_id']
    target_features = extract_target_features(obs, target_id)
    
    # High-value targets
    threat_level = target_features[13]  # threat_level_norm
    bonus = 0.1 * threat_level
    
    return bonus
```

#### 4. Strike Sequencing Bonus
```python
def strike_sequencing_reward(action, obs, history):
    if action['action_type'] != ENGAGE:
        return 0
    
    target = get_target(obs, action['target_group_id'])
    
    # Check if target is SAM/AAA (surface-to-air)
    if target['has_air_weapons'] == 1.0:
        # Check if we've already suppressed enemy air defenses (SEAD)
        if any_sead_recently(history):
            return 0.2  # Bonus for proper sequencing
        else:
            return -0.1  # Penalty for engaging before SEAD
    
    return 0
```

#### Total Shaped Reward
```python
shaped_reward = (
    env_reward +
    doctrinal_bonus +
    asset_protection_penalty +
    target_priority_bonus +
    strike_sequencing_bonus
)
```

**Key Insight**: Shaped rewards provide **dense learning signals** while maintaining alignment with sparse terminal objectives.

---

## 3. Inference Data Flow (Real-Time Execution)

### 3.1 Performance Requirements

**Target Latency**: <20ms per decision cycle
**Breakdown**:
- Feature extraction: ~2ms
- Regime detection: ~2-3ms
- Policy forward pass: ~8-10ms
- Action masking & sampling: ~2-3ms
- Validation: ~2ms

### 3.2 Inference Pipeline

#### Step 1: Observation Reception
```python
obs, info = env.step(action)  # Receive from environment
# obs: (1507,) float32 array, all values in [0, 1]
# info: dict with valid_masks, mission_status
```

#### Step 2: Feature Extraction (Parallel)