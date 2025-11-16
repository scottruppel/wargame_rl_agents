# Data Management and Shape Debugging Guide

## Overview

This document serves as the central reference for data flow management and tensor shape debugging in our MARL (Multi-Agent Reinforcement Learning) system. As our hierarchical agent architecture becomes more complex, maintaining data integrity through multiple transformation layers is critical.

## Table of Contents

1. [Shape Debugging Tools](#shape-debugging-tools)
2. [Data Flow Architecture](#data-flow-architecture)
3. [Common Shape Transformations](#common-shape-transformations)
4. [Debugging Procedures](#debugging-procedures)
5. [Best Practices](#best-practices)
6. [Troubleshooting Guide](#troubleshooting-guide)
7. [Shape Cheat Sheet](#shape-cheat-sheet)

## Shape Debugging Tools

### Core Utilities

Our shape debugging system is built around the `src/utils/shape_debugger.py` module, which provides:

#### 1. Enhanced Debug Shape Wrapper
```python
from src.utils.shape_debugger import debug_shape, debug_shapes

# Basic usage
x = debug_shape(some_function(x), "after some_function")

# Multiple tensors
x, y, z = debug_shapes(x, y, z, labels=["x", "y", "z"])

# With memory tracking
x = debug_shape(x, "input", show_memory=True, show_grad=True)
```

#### 2. Shape Validation
```python
from src.utils.shape_debugger import validate_shape, shape_assertion

# Validate shape
is_valid = validate_shape(tensor, expected_shape=(batch_size, features))

# Assert shape (raises error if invalid)
shape_assertion(tensor, expected_shape=(batch_size, features), tensor_name="state")
```

#### 3. Model Analysis
```python
from src.utils.shape_debugger import debug_model_shapes, analyze_model_with_torchinfo

# Debug shapes through a model
outputs = debug_model_shapes(model, input_tensor, "policy_network")

# Analyze model architecture
summary = analyze_model_with_torchinfo(model, input_size=(batch_size, state_dim))
```

### Advanced Features

#### Shape Tracking
```python
from src.utils.shape_debugger import shape_tracker

# Enable/disable tracking
shape_tracker.enabled = True

# Track specific tensors
x = shape_tracker.track(x, "state_encoding")

# Save tracking history
shape_tracker.save_history()
```

#### Context Managers
```python
from src.utils.shape_debugger import shape_debug_context

with shape_debug_context("policy_forward", expected_shapes={"state": (batch_size, state_dim)}):
    action = policy_network(state)
```

#### Decorators
```python
from src.utils.shape_debugger import debug_shapes_decorator

@debug_shapes_decorator("state_encoding")
def encode_state(state):
    return state_encoder(state)
```

## Data Flow Architecture

### Hierarchical Agent Data Flow

```
Raw Observations (env)
    ↓
State Preprocessing (batch_size, obs_dim)
    ↓
Strategic Planner Input (batch_size, state_dim)
    ↓
Strategic Action (batch_size, strategic_dim)
    ↓
Tactical Executor Input (batch_size, strategic_dim + state_dim)
    ↓
Tactical Action (batch_size, action_dim)
    ↓
Environment Execution
```

### Key Data Transformations

#### 1. Observation Processing
- **Input**: Raw environment observations `(batch_size, obs_dim)`
- **Processing**: Normalization, feature extraction, encoding
- **Output**: Processed state `(batch_size, state_dim)`

#### 2. Strategic Planning
- **Input**: Processed state `(batch_size, state_dim)`
- **Processing**: Strategic policy network
- **Output**: Strategic action `(batch_size, strategic_dim)`

#### 3. Tactical Execution
- **Input**: Strategic action + state `(batch_size, strategic_dim + state_dim)`
- **Processing**: Tactical policy network
- **Output**: Tactical action `(batch_size, action_dim)`

#### 4. Value Function Estimation
- **Input**: State-action pairs `(batch_size, state_dim + action_dim)`
- **Processing**: Value network
- **Output**: Value estimates `(batch_size, 1)`

## Common Shape Transformations

### Neural Network Layers

#### Convolutional Layers
```python
# Conv2d transformation
# Input: (batch_size, channels_in, height, width)
# Output: (batch_size, channels_out, height_out, width_out)
# Formula: H_out = (H_in + 2*padding - kernel_size) / stride + 1
```

#### Linear Layers
```python
# Linear transformation
# Input: (batch_size, input_features)
# Output: (batch_size, output_features)
# Preserves batch dimension, changes last dimension
```

#### Attention Mechanisms
```python
# Multi-head attention
# Query: (batch_size, seq_len, d_model)
# Key: (batch_size, seq_len, d_model)
# Value: (batch_size, seq_len, d_model)
# Output: (batch_size, seq_len, d_model)
```

### RL-Specific Transformations

#### Experience Replay
```python
# Experience buffer shapes
states: (buffer_size, state_dim)
actions: (buffer_size, action_dim)
rewards: (buffer_size, 1)
next_states: (buffer_size, state_dim)
dones: (buffer_size, 1)
```

#### Batch Processing
```python
# Training batch shapes
batch_states: (batch_size, state_dim)
batch_actions: (batch_size, action_dim)
batch_rewards: (batch_size, 1)
batch_next_states: (batch_size, state_dim)
```

## Debugging Procedures

### 1. Pre-Training Validation

Before starting training, validate all data shapes:

```python
def validate_training_setup():
    """Validate all tensor shapes before training begins"""
    
    # Test observation processing
    dummy_obs = torch.randn(batch_size, obs_dim)
    processed_state = debug_shape(process_observations(dummy_obs), "processed_state")
    
    # Test strategic planner
    strategic_action = debug_shape(
        strategic_planner(processed_state), 
        "strategic_action"
    )
    
    # Test tactical executor
    tactical_input = torch.cat([processed_state, strategic_action], dim=-1)
    tactical_action = debug_shape(
        tactical_executor(tactical_input), 
        "tactical_action"
    )
    
    # Validate all shapes match expectations
    shape_assertion(processed_state, (batch_size, state_dim), "processed_state")
    shape_assertion(strategic_action, (batch_size, strategic_dim), "strategic_action")
    shape_assertion(tactical_action, (batch_size, action_dim), "tactical_action")
```

### 2. Runtime Shape Monitoring

During training, monitor critical data transformations:

```python
def monitor_training_shapes(experience_batch):
    """Monitor shapes during training"""
    
    with shape_debug_context("training_step"):
        states = debug_shape(experience_batch.states, "batch_states")
        actions = debug_shape(experience_batch.actions, "batch_actions")
        
        # Policy forward pass
        with shape_debug_context("policy_forward"):
            strategic_actions = debug_shape(
                strategic_planner(states), 
                "strategic_actions"
            )
            tactical_actions = debug_shape(
                tactical_executor(torch.cat([states, strategic_actions], dim=-1)), 
                "tactical_actions"
            )
        
        # Value function forward pass
        with shape_debug_context("value_forward"):
            values = debug_shape(
                value_network(torch.cat([states, tactical_actions], dim=-1)), 
                "values"
            )
```

### 3. Model Architecture Validation

```python
def validate_model_architectures():
    """Validate all model architectures"""
    
    # Strategic planner
    strategic_input = torch.randn(batch_size, state_dim)
    strategic_summary = analyze_model_with_torchinfo(
        strategic_planner, 
        input_size=(batch_size, state_dim),
        model_name="strategic_planner"
    )
    
    # Tactical executor
    tactical_input = torch.randn(batch_size, state_dim + strategic_dim)
    tactical_summary = analyze_model_with_torchinfo(
        tactical_executor,
        input_size=(batch_size, state_dim + strategic_dim),
        model_name="tactical_executor"
    )
```

## Best Practices

### 1. Shape Assertions in Critical Functions

```python
def process_observations(observations):
    """Process raw observations with shape validation"""
    # Input validation
    shape_assertion(observations, (batch_size, obs_dim), "raw_observations")
    
    # Processing
    processed = normalize(observations)
    processed = debug_shape(processed, "normalized_observations")
    
    # Feature extraction
    features = extract_features(processed)
    features = debug_shape(features, "extracted_features")
    
    # Output validation
    shape_assertion(features, (batch_size, state_dim), "processed_state")
    
    return features
```

### 2. Unit Tests for Shape Validation

```python
def test_shape_transformations():
    """Unit tests for critical shape transformations"""
    
    # Test observation processing
    dummy_obs = torch.randn(32, 84, 84, 3)  # Typical image observation
    processed = process_observations(dummy_obs)
    assert processed.shape == (32, 512), f"Expected (32, 512), got {processed.shape}"
    
    # Test strategic planning
    strategic_action = strategic_planner(processed)
    assert strategic_action.shape == (32, 8), f"Expected (32, 8), got {strategic_action.shape}"
    
    # Test tactical execution
    tactical_input = torch.cat([processed, strategic_action], dim=-1)
    tactical_action = tactical_executor(tactical_input)
    assert tactical_action.shape == (32, 4), f"Expected (32, 4), got {tactical_action.shape}"
```

### 3. Safe Reshaping Operations

```python
from src.utils.shape_debugger import safe_reshape, safe_permute

# Safe reshaping with validation
reshaped = safe_reshape(tensor, new_shape, "attention_reshape")

# Safe dimension permutation
permuted = safe_permute(tensor, (0, 2, 1), "attention_permute")
```

### 4. Memory-Aware Shape Debugging

```python
def debug_with_memory_tracking(tensor, label):
    """Debug tensor with memory usage tracking"""
    return debug_shape(
        tensor, 
        label, 
        show_memory=True, 
        show_grad=True,
        track=True
    )
```

## Troubleshooting Guide

### Common Shape Mismatch Errors

#### 1. Batch Dimension Mismatch
```
Error: RuntimeError: The size of tensor a (32) must match the size of tensor b (16)
```
**Solution**: Check batch sizes are consistent across operations.

#### 2. Feature Dimension Mismatch
```
Error: RuntimeError: mat1 and mat2 shapes cannot be multiplied (32x512 and 256x128)
```
**Solution**: Verify input/output dimensions of linear layers.

#### 3. Sequence Length Mismatch
```
Error: RuntimeError: The size of tensor a (10) must match the size of tensor b (8)
```
**Solution**: Check sequence lengths in attention mechanisms.

### Debugging Workflow

1. **Identify the Error Location**
   ```python
   # Add debug_shape calls at every transformation
   x = debug_shape(input_tensor, "input")
   x = debug_shape(transform1(x), "after_transform1")
   x = debug_shape(transform2(x), "after_transform2")
   ```

2. **Check Expected vs Actual Shapes**
   ```python
   # Compare with expected shapes
   expected_shape = (batch_size, features)
   actual_shape = tensor.shape
   print(f"Expected: {expected_shape}, Actual: {actual_shape}")
   ```

3. **Trace Back Through Transformations**
   ```python
   # Use shape tracking history
   shape_tracker.save_history()
   # Check shape_tracking.json for full transformation history
   ```

4. **Validate Model Architecture**
   ```python
   # Use torchinfo to analyze model
   summary = analyze_model_with_torchinfo(model, input_size)
   ```

## Shape Cheat Sheet

### PyTorch Operations

| Operation | Input Shape | Output Shape | Notes |
|-----------|-------------|--------------|-------|
| `Conv2d` | `(N, C_in, H, W)` | `(N, C_out, H_out, W_out)` | Spatial dimensions change |
| `Linear` | `(*, in_features)` | `(*, out_features)` | Last dim changes |
| `Flatten` | `(N, C, H, W)` | `(N, C*H*W)` | Preserves batch |
| `view/reshape` | `(a, b, c)` | `(d, e, f)` | `a*b*c = d*e*f` |
| `unsqueeze(dim)` | `(a, b)` | `(a, 1, b)` if dim=1 | Adds size-1 dim |
| `squeeze(dim)` | `(a, 1, b)` | `(a, b)` if dim=1 | Removes size-1 dim |
| `transpose(d1, d2)` | `(a, b, c)` | `(a, c, b)` if d1=1,d2=2 | Swaps dimensions |
| `cat(tensors, dim)` | `(a, b), (a, c)` | `(a, b+c)` if dim=1 | Concatenates along dim |
| `stack(tensors, dim)` | `(a, b), (a, b)` | `(2, a, b)` if dim=0 | Creates new dim |

### RL-Specific Shapes

| Component | Input Shape | Output Shape | Purpose |
|-----------|-------------|--------------|---------|
| State Encoder | `(batch, obs_dim)` | `(batch, state_dim)` | Encode observations |
| Strategic Planner | `(batch, state_dim)` | `(batch, strategic_dim)` | High-level planning |
| Tactical Executor | `(batch, state_dim + strategic_dim)` | `(batch, action_dim)` | Action execution |
| Value Network | `(batch, state_dim + action_dim)` | `(batch, 1)` | Value estimation |
| Experience Buffer | `(buffer_size, feature_dim)` | `(buffer_size, feature_dim)` | Store experiences |

### Attention Mechanisms

| Component | Query Shape | Key Shape | Value Shape | Output Shape |
|-----------|-------------|-----------|-------------|--------------|
| Self-Attention | `(batch, seq_len, d_model)` | `(batch, seq_len, d_model)` | `(batch, seq_len, d_model)` | `(batch, seq_len, d_model)` |
| Cross-Attention | `(batch, seq_len_q, d_model)` | `(batch, seq_len_k, d_model)` | `(batch, seq_len_v, d_model)` | `(batch, seq_len_q, d_model)` |

## Integration with Existing Code

### Adding Shape Debugging to Agents

```python
# In src/agents/hierarchical_agent.py
from src.utils.shape_debugger import debug_shape, shape_assertion

class HierarchicalAgent:
    def forward(self, state):
        # Debug input
        state = debug_shape(state, "agent_input_state")
        
        # Strategic planning
        strategic_action = self.strategic_planner(state)
        strategic_action = debug_shape(strategic_action, "strategic_action")
        
        # Tactical execution
        tactical_input = torch.cat([state, strategic_action], dim=-1)
        tactical_input = debug_shape(tactical_input, "tactical_input")
        
        tactical_action = self.tactical_executor(tactical_input)
        tactical_action = debug_shape(tactical_action, "tactical_action")
        
        return tactical_action
```

### Adding Shape Debugging to Networks

```python
# In src/networks/liquid_cell.py
from src.utils.shape_debugger import debug_shape, safe_reshape

class LiquidCell(nn.Module):
    def forward(self, x):
        x = debug_shape(x, "liquid_cell_input")
        
        # Liquid state processing
        x = self.liquid_state(x)
        x = debug_shape(x, "after_liquid_state")
        
        # Safe reshaping
        x = safe_reshape(x, (x.size(0), -1), "flatten_for_output")
        
        return x
```

## Performance Considerations

### Conditional Shape Debugging
```python
# Only debug in development mode
if DEBUG_MODE:
    x = debug_shape(x, "debug_label")
```

### Batch Shape Debugging
```python
# Debug only first batch in training
if batch_idx == 0:
    x = debug_shape(x, "first_batch_debug")
```

### Memory-Efficient Tracking
```python
# Track shapes without storing full tensors
shape_tracker.track(tensor, "label")  # Only stores metadata
```

## Conclusion

This comprehensive shape debugging system provides the tools and procedures necessary to maintain data integrity in complex MARL architectures. By following these practices and using the provided utilities, you can catch shape mismatches early and maintain robust data flow throughout your training pipeline.

Remember: **The 30 seconds you spend adding a shape assertion can save you 30 minutes of debugging later!**
