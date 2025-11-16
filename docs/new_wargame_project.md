# Trident Island RL Agent - Project Reboot Plan

## 🎯 Executive Summary

**Mission**: Develop a hierarchical reinforcement learning agent for the Trident Island wargaming competition.

**Timeline**: 6-month development cycle
- **Phase 0 (Days 1-6)**: Generic infrastructure & requirements (CURRENT)
- **Phase 1 (Days 7-14)**: Environment integration & validation
- **Phase 2 (Weeks 3-8)**: Regime detector training
- **Phase 3 (Weeks 9-14)**: Tactical executor training
- **Phase 4 (Weeks 15-20)**: Full system integration
- **Phase 5 (Weeks 21-24)**: Competition optimization

**Status**: Phase 0 in progress - building environment-agnostic infrastructure

---

## ✅ What We're Keeping from Prototype

### Proven Concepts
1. **Hierarchical Architecture** ✅
   - Regime detector for phase/context detection
   - Tactical executor for unit-level control
   - Separation of concerns across time scales

2. **10-Regime Taxonomy** ✅ (EXCELLENT for Trident Island)
   - Early game: `early_recon`, `intel_gathering`, `positioning`
   - Capture focus: `capture_approach`, `capture_defense`, `capture_contest`
   - Kill ratio focus: `kill_ratio_recovery`, `kill_ratio_defense`
   - Endgame: `endgame_capture`, `endgame_attrition`
   - **Maps perfectly to Trident Island victory conditions**

3. **Neural Network Components** ✅
   - Liquid Time-Constant (LTC) cells for regime detection
   - Multi-Agent PPO (MAPPO) for tactical control
   - Centralized critic for coordination
   - GAE advantage calculation

4. **Training Infrastructure** ✅
   - WandB + local logging system
   - GPU monitoring (Jetson Orin Nano optimized)
   - Checkpoint management
   - Metadata tracking
   - Visualization tools

5. **Configuration System** ✅
   - YAML-based configs
   - Environment-specific settings
   - Modular architecture

### Technical Achievements to Port
- **98.3% regime detection accuracy** on proxy environment (concept validated)
- **GPU monitoring fix** for Jetson (`tegrastats` parsing)
- **Robust logging** with multiple fallback options
- **Comprehensive testing** patterns

---

## ❌ What We're Discarding

### Environment-Specific Code (Proxy)
- `src/envs/proxy_wargame_env.py` - Wrong action/observation spaces
- Proxy-specific observation processing pipelines
- Simplistic combat mechanics (doesn't match real environment)
- Generic unit types (scout/attacker/defender vs. F-22/AWACS/KC-46)

### Rationale
The proxy environment served its purpose (concept validation), but wrapping it to match Trident Island specifications would be more complex than building correctly from the start.

---

## 📋 Critical Requirements from Trident Island Specifications

### Environment Interface Requirements

#### Observation Space (MUST MATCH EXACTLY)
```python
# From: Base Trident Island Environment Specifications (Page 1-2)

spaces.Box(low=0.0, high=1.0, shape=(obs_size,), dtype=float32)

Structure:
1. Global features (7 dims):
   - time_remaining_norm: [0,1]
   - friendly_kills_norm: [0,1]
   - enemy_kills_norm: [0,1]
   - awacs_alive_flag: {0.0, 1.0}
   - capture_progress_norm: [0,1]
   - island_contested_flag: {0.0, 1.0}
   - capture_possible_flag: {0.0, 1.0}

2. Friendly entity features (max_entities × 24 dims):
   - Identity & intent (3): can_engage_now, can_sense_now, can_refuel
   - Kinematics (5): grid_x_norm, grid_y_norm, heading_sin, heading_cos, speed_norm
   - Egocentric (2): island_range_norm, island_bearing_norm
   - Status (4): health_ok, radar_on, radar_direction_norm, fuel_remaining_norm
   - Weapons (4): has_air_weapons, has_surface_weapons, air_ammo_norm, surface_ammo_norm
   - Engagement (6): currently_engaging, target_group_id_norm, target_range_norm, 
                      target_bearing_norm, time_since_shot_norm, time_on_target_norm
   - Indexed by stable entity_id throughout episode

3. Enemy target-group features (max_target_groups × 15 dims):
   - Detection (3): is_detected, sensing_tier_norm (tier/3), time_since_contact_norm
   - Identity (4): domain_one_hot (3 dims: air/surface/land), estimated_count_norm
   - Position (2): last_known_x_norm, last_known_y_norm
   - Kinematics (3): heading_sin, heading_cos, speed_norm
   - Weapons (3): has_air_weapons, has_surface_weapons, weapon_count_norm
   - Threat (2): threat_level_norm, is_engaging_us
   - Indexed by stable target_group_id throughout episode

Total: 7 + (max_entities × 24) + (max_target_groups × 15) dimensions
```

**Critical Notes:**
- ⚠️ ALL values normalized to [0, 1]
- ⚠️ Binary indicators are {0.0, 1.0} not {0, 1}
- ⚠️ Stable IDs: entity_id and target_group_id remain constant during episode
- ⚠️ Zero-padded: Unused entity slots are all zeros
- ⚠️ Angles encoded as sin/cos pairs (heading_sin, heading_cos)

#### Action Space (MUST MATCH EXACTLY)
```python
# From: Base Trident Island Environment Specifications (Page 2-3)

spaces.Dict({
    'action_type': Discrete(8),
        # 0=noop, 1=move, 2=engage, 3=stealth, 4=sense_direction, 
        # 5=capture, 6=rtb, 7=refuel
    
    'entity_id': Discrete(max_entities),
    
    # Move parameters (used when action_type=1)
    'move_center_grid': Discrete(max_grid_positions),
    'move_short_axis_km': Discrete(patrol_steps),
    'move_long_axis_km': Discrete(patrol_steps),
    'move_axis_angle': Discrete(360 // angle_resolution_degrees),
    
    # Engage parameters (used when action_type=2)
    'target_group_id': Discrete(max_target_groups),
    'weapon_selection': Discrete(max_weapon_combinations),
        # Combinatorial mapping: 2^n - 1 over available weapons
    'weapon_usage': Discrete(3),
        # 0=1 shot/unit, 1=1 shot/adversary, 2=2 shots/adversary
    'weapon_engagement': Discrete(4),
        # 0=defensive, 1=cautious, 2=assertive, 3=offensive
    
    # Stealth parameter (used when action_type=3)
    'stealth_enabled': Discrete(2),  # 0=off, 1=on
    
    # Sensing parameter (used when action_type=4)
    'sensing_position_grid': Discrete(max_grid_positions + 1),
        # Last index = "default sensing (forward)"
    
    # Refuel parameter (used when action_type=7)
    'refuel_target_id': Discrete(max_entities)
})
```

**Critical Notes:**
- ⚠️ Hierarchical: Most parameters only used for specific action_types
- ⚠️ Validation: Environment validates entity capabilities, target existence, weapon compatibility
- ⚠️ Invalid actions: Environment handles gracefully (implementation TBD - need actual env)
- ⚠️ Grid-based movement: CAP patrols defined by center + axis dimensions + angle

#### Reward Structure
```python
# From: Base Trident Island Environment Specifications (Page 3-4)

Per-step reward: 0.0 (sparse terminal only, but open to shaping via wrapper)

Terminal reward:
- Win: +100.0
- Loss: -100.0

Termination conditions:
1. Win if EITHER:
   - Capture: capture_timer_progress >= 120 seconds AND capture_possible == True
   - Kill ratio: enemy_kills / max(1, friendly_kills) >= kill_ratio_threshold

2. Loss if BOTH:
   - No capture path: capture_possible == False
   - Inverse kill ratio: enemy_kills / max(1, friendly_kills) <= 1/kill_ratio_threshold

3. Truncation: time_elapsed >= max_game_time (900 seconds = 15 min battle phase)
```

**Critical Notes:**
- ⚠️ Two paths to victory: Capture OR kill ratio
- ⚠️ Capture requires 2 minutes on island (120 seconds)
- ⚠️ Kill ratio threshold (typically 2.0) - need to verify in actual env
- ⚠️ Environment provides sparse reward; we'll add shaping in wrapper

#### Info Dictionary
```python
# From: Base Trident Island Environment Specifications (Page 4)

info = {
    # Core fields
    'step': int,
    'time_elapsed': int,
    'time_remaining': int,
    'total_entities': int,
    'controllable_entities_count': int,
    'detected_targets_count': int,
    
    # Mission status
    'mission': {
        'friendly_kills': int,
        'enemy_kills': int,
        'kill_ratio': float,
        'capture_progress': float,
        'capture_possible': bool,
        'island_contested': bool
    },
    
    # Action logging
    'last_action_intent_by_entity': dict,  # Pre-validation
    'last_action_applied_by_entity': dict,  # Post-validation
    
    # CRITICAL: Action masks (advisory, can enforce via wrapper)
    'valid_masks': {
        'action_types': set[int],  # Valid action types
        'controllable_entities': set[int],  # Valid entity IDs
        'visible_targets': set[int],  # Detected target group IDs
        'entity_target_matrix': dict[int -> set[int]],  # Entity → engageable targets
        'refuel': {
            'receivers': set[int],  # Can receive fuel
            'providers': set[int]   # Can provide fuel
        }
    }
}
```

**Critical Notes:**
- ⚠️ Masks are ADVISORY but should be enforced in our wrapper
- ⚠️ Entity-target compatibility via entity_target_matrix (weapon pairing)
- ⚠️ Masks are deterministic with fixed seed (useful for testing)

### Game Mechanics Requirements (From Game Rules PDFs)

#### Victory Conditions
```
# From: The Art of Code - Season 1 (Page 1)

Match-Ending Conditions:
1. Either player loses all "Garrison" units (C-130 transports)
2. Either player captures designated neutral zone:
   - Outer zones: 6 minutes hold time
   - Trident Island (center): 2 minutes hold time
3. Meta Score threshold exceeded
4. Match timer expires (15 minutes) → higher Meta Score wins (50/50 draw)
```

#### Entity Types and Capabilities
```
# From: The Art of Code - Season 1 (Page 3)

Available Packages:
- Leviathan: 1× CVN-70 carrier, 2× DDG-104 destroyers, 1× CG cruiser
- Maddog: 1× F-22 (4-ship), 1× F-15EX (4-ship)
- Wildcat: 3× F-16CM (12 total), 1× EA-18G (4-ship)
- Ironclad: 1× B-1B bomber (2-ship), 1× EA-18G (4-ship)
- Mojo: 2× KC-46 tankers (4-ship each)
- Overlord: 1× E-7 AWACS
- Pioneer: 2× C-130 garrison units (4-ship each)

CVN-70 contains embedded:
- 2× F-35C [Air Superiority] (8-ship)
- 1× EA-18G
- 1× E-2D [AWACS]
```

**Critical Notes:**
- ⚠️ AWACS (E-7, E-2D) are HIGH VALUE targets - critical for ISR
- ⚠️ Garrison units (C-130) are WIN CONDITION units - must protect
- ⚠️ Tankers (KC-46) enable extended operations - refuel dependency
- ⚠️ Electronic Attack (EA-18G) for radar disruption (upcoming feature)
- ⚠️ Multi-ship formations: Fighters=4-ship, Bombers/Tankers/SMA=2-ship

#### Critical ISR Mechanics
```
# From: Tips, Strategies, and Common Mistakes (Page 4)

ISR Guidelines:
- "AWACS units are the most effective tool for reconnaissance"
- "Without them, getting situational awareness is really difficult"
- "You won't be notified that the enemy is trying to capture the center island"
- "Keep your packages well positioned and don't lose track of the center island"

Stealth Mechanics:
- "Turning on and off the radars makes a big difference on the detectability 
   of stealth fighters like the F-22 and the F-35C"
- "Even without their radars they can still strike entities spotted by other 
   platforms in your team" (sensor fusion)

Integration:
- "A single air unit can't do much on their own"
- "A well integrated package, however, is extremely powerful"
- "Send your stealth units upfront, followed by SEAD and lastly your high 
   value Bombers and AWACS units"
```

**Critical Notes:**
- ⚠️ Tiered sensing model: Quality improves with multiple sensors
- ⚠️ AWACS loss is catastrophic for situational awareness
- ⚠️ Stealth vs. Detection trade-off: Radar on = detected, radar off = blind
- ⚠️ Sensor fusion: Can engage targets detected by teammates
- ⚠️ Package coordination is essential (not individual unit optimization)

---

## 🚀 Phase 0: Generic Infrastructure (Days 1-6) - CURRENT PHASE

### Objectives
1. Build environment-agnostic training infrastructure
2. Create reusable RL components that work with ANY Gymnasium environment
3. Develop comprehensive requirements traceability document
4. Design final architecture on paper
5. Test infrastructure on simple environments (CartPole, etc.)

### Deliverables

#### 1. Generic Training Framework
**File**: `src/training/generic_trainer.py`

```python
"""
Environment-agnostic RL training framework.
Works with any Gymnasium environment.
"""

class GenericRLTrainer:
    """
    Universal RL trainer that accepts any Gymnasium-compatible environment
    and any agent implementing the BaseRLAgent interface.
    """
    
    def __init__(self, env, agent, config):
        """
        Args:
            env: Gymnasium environment
            agent: Agent implementing BaseRLAgent interface
            config: Training configuration dict
        """
        self.env = env
        self.agent = agent
        self.config = config
        
        # Logging
        self.setup_logging()
        self.setup_wandb()
        
        # Checkpointing
        self.checkpoint_dir = Path(config['checkpoint_dir'])
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        
        # Monitoring
        self.setup_monitoring()
        
        # Metrics tracking
        self.metrics = {
            'episode_rewards': [],
            'episode_lengths': [],
            'win_rate': [],
            'loss_history': []
        }
    
    def train(self, num_episodes: int):
        """Main training loop"""
        for episode in range(num_episodes):
            episode_metrics = self.train_episode()
            
            # Log
            self.log_episode(episode, episode_metrics)
            
            # Checkpoint
            if episode % self.config['checkpoint_interval'] == 0:
                self.save_checkpoint(episode)
            
            # Evaluate
            if episode % self.config['eval_interval'] == 0:
                eval_metrics = self.evaluate(self.config['eval_episodes'])
                self.log_evaluation(episode, eval_metrics)
        
        return self.metrics
    
    def train_episode(self):
        """Single episode training"""
        obs, info = self.env.reset()
        done = False
        episode_reward = 0
        episode_length = 0
        
        while not done:
            # Agent acts
            action = self.agent.act(obs, info)
            
            # Environment steps
            next_obs, reward, terminated, truncated, next_info = self.env.step(action)
            done = terminated or truncated
            
            # Agent learns
            self.agent.collect_experience(
                obs=obs,
                action=action,
                reward=reward,
                next_obs=next_obs,
                done=done,
                info=info
            )
            
            episode_reward += reward
            episode_length += 1
            obs = next_obs
            info = next_info
        
        # Update agent
        update_metrics = self.agent.update()
        
        return {
            'reward': episode_reward,
            'length': episode_length,
            'update_metrics': update_metrics,
            'final_info': info
        }
```

**Requirements Traceability:**
- REQ-TRAIN-001: Support any Gymnasium environment
- REQ-TRAIN-002: Modular agent interface
- REQ-TRAIN-003: Comprehensive logging (WandB + local)
- REQ-TRAIN-004: Checkpoint management
- REQ-TRAIN-005: Periodic evaluation
- REQ-TRAIN-006: GPU monitoring

#### 2. Agent Interface Standard
**File**: `src/agents/base_agent.py`

```python
"""
Standard interface for RL agents.
All agents must implement this interface to work with GenericRLTrainer.
"""

from abc import ABC, abstractmethod
from typing import Any, Dict
import numpy as np

class BaseRLAgent(ABC):
    """Abstract base class for RL agents"""
    
    @abstractmethod
    def act(self, observation: np.ndarray, info: Dict[str, Any]) -> Any:
        """
        Select action given observation and info.
        
        Args:
            observation: Environment observation
            info: Environment info dict (may contain valid action masks)
        
        Returns:
            action: Action in environment's action space format
        """
        pass
    
    @abstractmethod
    def collect_experience(self, 
                          obs: np.ndarray,
                          action: Any,
                          reward: float,
                          next_obs: np.ndarray,
                          done: bool,
                          info: Dict[str, Any]):
        """
        Store experience for training.
        
        Args:
            obs: Current observation
            action: Action taken
            reward: Reward received
            next_obs: Next observation
            done: Episode termination flag
            info: Environment info dict
        """
        pass
    
    @abstractmethod
    def update(self) -> Dict[str, float]:
        """
        Update agent parameters using collected experiences.
        
        Returns:
            metrics: Dictionary of training metrics (loss, etc.)
        """
        pass
    
    @abstractmethod
    def save(self, path: str):
        """Save agent state to disk"""
        pass
    
    @abstractmethod
    def load(self, path: str):
        """Load agent state from disk"""
        pass
    
    @abstractmethod
    def reset(self):
        """Reset agent state between episodes (if needed)"""
        pass
```

**Requirements Traceability:**
- REQ-AGENT-001: Standardized action selection interface
- REQ-AGENT-002: Experience collection for replay buffers
- REQ-AGENT-003: Update mechanism returning metrics
- REQ-AGENT-004: Save/load for checkpointing
- REQ-AGENT-005: Episode reset capability

#### 3. Configuration Management
**File**: `configs/base_config.yaml`

```yaml
# Base configuration template
# Environment-specific configs will inherit from this

experiment:
  name: "trident_baseline"
  seed: 42
  description: "Baseline hierarchical MAPPO agent for Trident Island"

environment:
  type: "TridentIslandEnv"  # Will be actual env class name
  config:
    max_entities: 50
    max_target_groups: 20
    max_game_time: 900
    kill_ratio_threshold: 2.0
    # Other env-specific params TBD when env drops

agent:
  type: "HierarchicalMAPPOAgent"
  
  regime_detector:
    obs_dim: null  # Will be set based on actual env
    num_regimes: 10
    regime_names:
      - "early_recon"
      - "intel_gathering"
      - "positioning"
      - "capture_approach"
      - "capture_defense"
      - "capture_contest"
      - "kill_ratio_recovery"
      - "kill_ratio_defense"
      - "endgame_capture"
      - "endgame_attrition"
    
    network:
      hidden_dim: 256
      num_layers: 2
      use_liquid_cells: true
  
  tactical_executor:
    obs_dim: null  # Will be set based on actual env
    action_dim: null  # Will be set based on actual env
    
    network:
      shared_encoder_dims: [512, 256]
      policy_head_dims: [128, 64]
      critic_dims: [512, 256]
      use_action_masking: true
    
    training:
      learning_rate: 3.0e-4
      gamma: 0.99
      gae_lambda: 0.95
      clip_epsilon: 0.2
      entropy_coef: 0.01
      value_loss_coef: 0.5
      max_grad_norm: 0.5
      ppo_epochs: 4
      batch_size: 256
      mini_batch_size: 64

training:
  total_episodes: 100000
  checkpoint_interval: 100
  eval_interval: 500
  eval_episodes: 10
  
  reward_shaping:
    enabled: true
    capture_weight: 50.0
    kill_ratio_weight: 30.0
    survival_weight: 15.0
    positioning_weight: 5.0

logging:
  wandb:
    enabled: true
    project: "trident-island-rl"
    entity: null  # Set to your wandb username
    mode: "offline"  # Switch to "online" when ready
  
  local:
    enabled: true
    log_dir: "logs"
    save_interval: 10
  
  gpu_monitoring:
    enabled: true
    platform: "jetson"  # or "cuda" for desktop GPUs

hardware:
  device: "cuda"  # or "cpu"
  mixed_precision: true  # FP16 training
  compile_model: false  # torch.compile (for PyTorch 2.0+)
```

**Requirements Traceability:**
- REQ-CONFIG-001: Hierarchical YAML structure
- REQ-CONFIG-002: Environment swappability
- REQ-CONFIG-003: Agent modularity
- REQ-CONFIG-004: Training hyperparameters
- REQ-CONFIG-005: Logging configuration
- REQ-CONFIG-006: Hardware optimization settings

#### 4. Requirements Traceability Document
**File**: `docs/REQUIREMENTS_TRACEABILITY.md`

This is a comprehensive document mapping every feature to its source requirement and implementation. See full artifact below.

#### 5. Reusable Components Library
**File**: `src/utils/rl_components.py`

```python
"""
Reusable RL components that work across different environments.
"""

import numpy as np
import torch
import torch.nn as nn
from typing import List, Tuple, Dict

def calculate_gae(
    rewards: List[float],
    values: List[float],
    dones: List[bool],
    next_value: float,
    gamma: float = 0.99,
    gae_lambda: float = 0.95
) -> Tuple[List[float], List[float]]:
    """
    Calculate Generalized Advantage Estimation.
    
    This is environment-agnostic and works with any reward structure.
    
    Args:
        rewards: List of rewards for each timestep
        values: List of value estimates for each timestep
        dones: List of done flags for each timestep
        next_value: Value estimate for the next state (for bootstrap)
        gamma: Discount factor
        gae_lambda: GAE lambda parameter
    
    Returns:
        advantages: List of advantage estimates
        returns: List of return estimates
    """
    advantages = []
    returns = []
    gae = 0
    
    # Calculate advantages backward through time
    for t in reversed(range(len(rewards))):
        if t == len(rewards) - 1:
            next_value_t = next_value
        else:
            next_value_t = values[t + 1]
        
        # TD error
        delta = rewards[t] + gamma * next_value_t * (1 - dones[t]) - values[t]
        
        # GAE
        gae = delta + gamma * gae_lambda * (1 - dones[t]) * gae
        advantages.insert(0, gae)
    
    # Calculate returns
    for t in range(len(advantages)):
        returns.append(advantages[t] + values[t])
    
    return advantages, returns


def normalize_advantages(advantages: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    """Normalize advantages for stable training"""
    return (advantages - advantages.mean()) / (advantages.std() + eps)


def apply_action_mask(logits: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """
    Apply action mask to logits (set invalid actions to -inf).
    
    Args:
        logits: Action logits [batch_size, num_actions]
        mask: Binary mask [batch_size, num_actions] (1=valid, 0=invalid)
    
    Returns:
        Masked logits
    """
    return torch.where(
        mask.bool(),
        logits,
        torch.tensor(float('-inf'), device=logits.device)
    )


class ExperienceBuffer:
    """Generic experience replay buffer"""
    
    def __init__(self, capacity: int):
        self.capacity = capacity
        self.buffer = []
        self.position = 0
    
    def push(self, experience: Dict):
        """Add experience to buffer"""
        if len(self.buffer) < self.capacity:
            self.buffer.append(experience)
        else:
            self.buffer[self.position] = experience
        self.position = (self.position + 1) % self.capacity
    
    def sample(self, batch_size: int) -> List[Dict]:
        """Sample random batch"""
        indices = np.random.choice(len(self.buffer), batch_size, replace=False)
        return [self.buffer[i] for i in indices]
    
    def __len__(self):
        return len(self.buffer)
```

**Requirements Traceability:**
- REQ-UTIL-001: GAE calculation
- REQ-UTIL-002: Advantage normalization
- REQ-UTIL-003: Action masking
- REQ-UTIL-004: Experience replay buffer

#### 6. Architecture Design Document
**File**: `docs/ARCHITECTURE.md`

Detailed design of the final system architecture (see separate artifact).

### Testing Phase 0 Infrastructure

**Test on Simple Environments:**

```python
# tests/test_generic_infrastructure.py

import gymnasium as gym
from src.training.generic_trainer import GenericRLTrainer
from src.agents.random_agent import RandomAgent  # Simple test agent

def test_cartpole():
    """Test infrastructure on CartPole-v1"""
    env = gym.make('CartPole-v1')
    agent = RandomAgent(env.action_space, env.observation_space)
    
    config = {
        'checkpoint_dir': 'tests/checkpoints',
        'checkpoint_interval': 100,
        'eval_interval': 50,
        'eval_episodes': 5
    }
    
    trainer = GenericRLTrainer(env, agent, config)
    metrics = trainer.train(num_episodes=200)
    
    assert len(metrics['episode_rewards']) == 200
    assert trainer.checkpoint_dir.exists()
    print("✅ Generic infrastructure works on CartPole")

def test_hierarchical_action_space():
    """Test infrastructure on environment with Dict action space"""
    from tests.toy_hierarchical_env import ToyHierarchicalEnv
    
    env = ToyHierarchicalEnv()
    agent = RandomAgent(env.action_space, env.observation_space)
    
    config = {
        'checkpoint_dir': 'tests/checkpoints',
        'checkpoint_interval': 50,
        'eval_interval': 25,
        'eval_episodes': 5
    }
    
    trainer = GenericRLTrainer(env, agent, config)
    metrics = trainer.train(num_episodes=100)
    
    assert len(metrics['episode_rewards']) == 100
    print("✅ Generic infrastructure works with Dict action spaces")
```

### Phase 0 Success Criteria

- [ ] Generic trainer works with CartPole
- [ ] Generic trainer works with Dict action space
- [ ] Agent interface tested with dummy agent
- [ ] Configuration system loads and validates configs
- [ ] Logging system writes to WandB (offline) and local files
- [ ] GPU monitoring works on Jetson
- [ ] Checkpoint save/load works
- [ ] Requirements traceability document complete
- [ ] Architecture design document complete
- [ ] All tests pass

---

## 📅 Phase 1: Environment Integration (Days 7-14)

### Day 7: Environment Arrival & Exploration

**Hour 1: Installation**
```bash
# Assuming environment distributed as package
pip install trident-island-env  # Or provided wheel/source

# Verify installation
python -c "import trident_island_env; print('✅ Environment installed')"
```

**Hours 2-4: Exploration & Documentation**

Create: `docs/ENVIRONMENT_FINDINGS.md`

```python
# exploration_script.py

import trident_island_env
import numpy as np

env = trident_island_env.make()  # Or however it's instantiated

# Document observation space
print("=== OBSERVATION SPACE ===")
print(f"Type: {env.observation_space}")
print(f"Shape: {env.observation_space.shape}")
print(f"Dtype: {env.observation_space.dtype}")

# Get initial observation
obs, info = env.reset(seed=42)

print("\n=== INITIAL OBSERVATION ===")
print(f"Observation shape: {obs.shape}")
print(f"Global features (first 7): {obs[:7]}")
print(f"Min value: {obs.min()}, Max value: {obs.max()}")
print(f"Non-zero elements: {np.count_nonzero(obs)} / {len(obs)}")

# Document action space
print("\n=== ACTION SPACE ===")
print(f"Type: {env.action_space}")
if hasattr(env.action_space, 'spaces'):
    for key, space in env.action_space.spaces.items():
        print(f"  {key}: {space}")

# Sample random action
action = env.action_space.sample()
print(f"\nSample action: {action}")

# Document info dict structure
print("\n=== INFO DICT ===")
print(f"Keys: {info.keys()}")
print(f"Mission info: {info.get('mission')}")
print(f"Valid masks: {info.get('valid_masks', {}).keys()}")

# Run a few steps to understand dynamics
print("\n=== DYNAMICS TEST (10 random steps) ===")
for step in range(10):
    action = env.action_space.sample()
    obs, reward, terminated, truncated, info = env.step(action)
    
    print(f"Step {step}: reward={reward:.2f}, term={terminated}, trunc={truncated}")
    
    if terminated or truncated:
        print(f"  Episode ended. Final info: {info.get('mission')}")
        obs, info = env.reset()

# Test specific action types
print("\n=== ACTION TYPE TESTING ===")
for action_type in range(8):
    action = env.action_space.sample()
    action['action_type'] = action_type
    
    obs, reward, term, trunc, info = env.step(action)
    applied = info.get('last_action_applied_by_entity', {})
    
    print(f"Action type {action_type}: Applied={len(applied)} actions")
    
    if term or trunc:
        obs, info = env.reset()

# Document actual parameter ranges
print("\n=== PARAMETER RANGES (from actual env) ===")
print(f"max_entities: {env.max_entities if hasattr(env, 'max_entities') else 'UNKNOWN'}")
print(f"max_target_groups: {env.max_target_groups if hasattr(env, 'max_target_groups') else 'UNKNOWN'}")
print(f"max_grid_positions: {env.action_space['move_center_grid'].n}")
print(f"patrol_steps: {env.action_space['move_short_axis_km'].n}")
print(f"weapon_combinations: {env.action_space['weapon_selection'].n}")

# Save findings
with open('docs/ENVIRONMENT_FINDINGS.md', 'w') as f:
    f.write("# Trident Island Environment - Actual Implementation Details\n\n")
    f.write(f"**Exploration Date**: {datetime.now().strftime('%Y-%m-%d %H:%M')}\n\n")
    f.write("## Observation Space\n")
    f.write(f"- Shape: {env.observation_space.shape}\n")
    f.write(f"- Dtype: {env.observation_space.dtype}\n")
    # ... document everything discovered
```

**Hours 5-8: Build Environment Adapter**

Create: `src/envs/trident_adapter.py`

```python
"""
Adapter for Trident Island environment.
Provides observation processing and reward shaping.
"""

import gymnasium as gym
import numpy as np
from typing import Dict, Any, Tuple

class TridentIslandAdapter(gym.Wrapper):
    """
    Wrapper for Trident Island environment that:
    1. Processes observations into structured format
    2. Applies reward shaping
    3. Enforces action masking
    4. Provides additional info
    """
    
    def __init__(self, env, config: Dict[str, Any]):
        super().__init__(env)
        self.config = config
        
        # Parse observation structure (from actual env)
        self.obs_dim = env.observation_space.shape[0]
        self.global_slice = slice(0, 7)
        self.entity_slice = slice(7, 7 + config['max_entities'] * 24)
        self.target_slice = slice(7 + config['max_entities'] * 24, self.obs_dim)
        
        # Reward shaping
        self.reward_shaper = RewardShaper(config) if config.get('reward_shaping', {}).get('enabled') else None
        
        # Track episode stats
        self.episode_stats = {}
    
    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        
        # Process observation
        processed_obs = self._process_observation(obs)
        
        # Reset reward shaper
        if self.reward_shaper:
            self.reward_shaper.reset()
        
        # Reset episode stats
        self.episode_stats = {
            'step': 0,
            'total_reward': 0.0,
            'shaped_reward': 0.0
        }
        
        # Add processed obs to info
        info['processed_obs'] = processed_obs
        
        return obs, info
    
    def step(self, action):
        # Validate action against masks (if enforcing)
        if self.config.get('enforce_action_masking', True):
            action = self._validate_action(action)
        
        # Environment step
        obs, reward, terminated, truncated, info = self.env.step(action)
        
        # Process observation
        processed_obs = self._process_observation(obs)
        info['processed_obs'] = processed_obs
        
        # Apply reward shaping
        if self.reward_shaper:
            shaped_reward = self.reward_shaper.calculate_reward(obs, info)
            info['raw_reward'] = reward
            info['shaped_reward'] = shaped_reward
            total_reward = reward + shaped_reward
        else:
            total_reward = reward
        
        # Update episode stats
        self.episode_stats['step'] += 1
        self.episode_stats['total_reward'] += reward
        self.episode_stats['shaped_reward'] += shaped_reward if self.reward_shaper else 0.0
        
        if terminated or truncated:
            info['episode_stats'] = self.episode_stats.copy()
        
        return obs, total_reward, terminated, truncated, info
    
    def _process_observation(self, obs: np.ndarray) -> Dict[str, np.ndarray]:
        """Split flat observation into structured components"""
        return {
            'global': obs[self.global_slice],
            'entities': obs[self.entity_slice].reshape(-1, 24),  # [max_entities, 24]
            'targets': obs[self.target_slice].reshape(-1, 15)    # [max_target_groups, 15]
        }
    
    def _validate_action(self, action: Dict) -> Dict:
        """Validate and potentially fix invalid actions"""
        # This will use the masks from the last info dict
        # Implementation depends on how you want to handle invalid actions
        return action


class RewardShaper:
    """
    Reward shaping for Trident Island aligned with victory conditions.
    """
    
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        shaping_config = config.get('reward_shaping', {})
        
        self.capture_weight = shaping_config.get('capture_weight', 50.0)
        self.kill_ratio_weight = shaping_config.get('kill_ratio_weight', 30.0)
        self.survival_weight = shaping_config.get('survival_weight', 15.0)
        self.positioning_weight = shaping_config.get('positioning_weight', 5.0)
        
        # Previous state tracking
        self.prev_capture_progress = 0.0
        self.prev_kill_ratio = 1.0
        self.prev_awacs_alive = True
    
    def calculate_reward(self, obs: np.ndarray, info: Dict[str, Any]) -> float:
        """Calculate shaped reward"""
        # Extract global features
        time_remaining_norm = obs[0]
        friendly_kills_norm = obs[1]
        enemy_kills_norm = obs[2]
        awacs_alive = obs[3] > 0.5
        capture_progress_norm = obs[4]
        island_contested = obs[5] > 0.5
        capture_possible = obs[6] > 0.5
        
        # Get actual values from info if available
        mission_info = info.get('mission', {})
        capture_progress = mission_info.get('capture_progress', capture_progress_norm * 120)
        kill_ratio = mission_info.get('kill_ratio', 1.0)
        
        # === CAPTURE REWARDS ===
        capture_reward = 0.0
        capture_delta = capture_progress - self.prev_capture_progress
        if capture_delta > 0:
            progress_factor = (capture_progress / 120.0) ** 2
            capture_reward += 10.0 * capture_delta * (1.0 + progress_factor)
        
        if capture_possible:
            capture_reward += 2.0
            if not island_contested:
                capture_reward += 3.0
        
        # === KILL RATIO REWARDS ===
        kill_ratio_reward = 0.0
        kill_ratio_delta = kill_ratio - self.prev_kill_ratio
        if kill_ratio_delta > 0:
            threshold = self.config['environment']['config'].get('kill_ratio_threshold', 2.0)
            threshold_factor = min(kill_ratio / threshold, 1.0) ** 2
            kill_ratio_reward += 5.0 * kill_ratio_delta * (1.0 + threshold_factor)
        
        # === SURVIVAL REWARDS ===
        survival_reward = 0.0
        if not awacs_alive and self.prev_awacs_alive:
            survival_reward -= 15.0
        if awacs_alive:
            survival_reward += 0.5
        
        # === TOTAL ===
        total_reward = (
            self.capture_weight * capture_reward +
            self.kill_ratio_weight * kill_ratio_reward +
            self.survival_weight * survival_reward
        ) - 0.1  # Small time penalty
        
        # Update state
        self.prev_capture_progress = capture_progress
        self.prev_kill_ratio = kill_ratio
        self.prev_awacs_alive = awacs_alive
        
        return total_reward
    
    def reset(self):
        """Reset state tracking"""
        self.prev_capture_progress = 0.0
        self.prev_kill_ratio = 1.0
        self.prev_awacs_alive = True
```

### Days 8-10: Agent Adaptation

**Update Regime Detector for Real Observations**

Create: `src/agents/trident_regime_detector.py`

```python
"""
Regime detector adapted for Trident Island observations.
Reuses LTC cells from prototype, new input processing.
"""

import torch
import torch.nn as nn
from src.networks.liquid_cell import LiquidTimeConstantCell

class TridentRegimeDetector(nn.Module):
    """
    Regime detector for Trident Island.
    
    Input: Flat [0,1] normalized observation (1507 dims)
    Output: Regime classification (10 classes)
    """
    
    def __init__(self, config):
        super().__init__()
        
        # Observation structure
        self.global_dim = 7
        self.entity_dim = config['max_entities'] * 24
        self.target_dim = config['max_target_groups'] * 15
        self.total_dim = self.global_dim + self.entity_dim + self.target_dim
        
        # Encoders for each component
        self.global_encoder = nn.Linear(self.global_dim, 64)
        self.entity_encoder = nn.Sequential(
            nn.Linear(self.entity_dim, 512),
            nn.ReLU(),
            nn.Linear(512, 256)
        )
        self.target_encoder = nn.Sequential(
            nn.Linear(self.target_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 128)
        )
        
        # Feature fusion
        combined_dim = 64 + 256 + 128  # 448
        self.feature_fusion = nn.Linear(combined_dim, 256)
        
        # Reuse LTC cells from prototype! ✅
        self.liquid_cells = nn.ModuleList([
            LiquidTimeConstantCell(
                input_size=256,
                hidden_size=256,
                num_layers=2
            ) for _ in range(3)
        ])
        
        # Regime classification head
        self.regime_classifier = nn.Linear(256, 10)
        
        # Regime names (from prototype) ✅
        self.regime_names = [
            "early_recon", "intel_gathering", "positioning",
            "capture_approach", "capture_defense", "capture_contest",
            "kill_ratio_recovery", "kill_ratio_defense",
            "endgame_capture", "endgame_attrition"
        ]
    
    def forward(self, obs: torch.Tensor, hidden_states=None):
        """
        Forward pass.
        
        Args:
            obs: Flat observation [batch, total_dim]
            hidden_states: Previous hidden states (optional)
        
        Returns:
            Dict with regime predictions
        """
        batch_size = obs.shape[0]
        
        # Split observation
        global_obs = obs[:, :self.global_dim]
        entity_obs = obs[:, self.global_dim:self.global_dim+self.entity_dim]
        target_obs = obs[:, self.global_dim+self.entity_dim:]
        
        # Encode components
        global_features = self.global_encoder(global_obs)
        entity_features = self.entity_encoder(entity_obs)
        target_features = self.target_encoder(target_obs)
        
        # Fuse features
        combined = torch.cat([global_features, entity_features, target_features], dim=-1)
        fused = self.feature_fusion(combined)
        
        # Process through liquid cells
        liquid_outputs = []
        new_hidden_states = []
        
        for i, cell in enumerate(self.liquid_cells):
            cell_hidden = hidden_states[i] if hidden_states is not None else None
            output, new_hidden = cell(fused, cell_hidden)
            liquid_outputs.append(output)
            new_hidden_states.append(new_hidden)
        
        # Combine liquid outputs
        combined_output = torch.stack(liquid_outputs, dim=1).mean(dim=1)
        
        # Classify regime
        regime_logits = self.regime_classifier(combined_output)
        regime_probs = torch.softmax(regime_logits, dim=-1)
        predicted_regime = torch.argmax(regime_probs, dim=-1)
        
        return {
            'regime_logits': regime_logits,
            'regime_probs': regime_probs,
            'predicted_regime': predicted_regime,
            'regime_names': [self.regime_names[idx] for idx in predicted_regime.cpu().numpy()],
            'hidden_states': new_hidden_states
        }
```

**Update Tactical Executor for Real Actions**

Create: `src/agents/trident_tactical_executor.py`

```python
"""
Tactical executor adapted for Trident Island hierarchical action space.
Reuses MAPPO core from prototype, new action heads.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Any

class TridentTacticalExecutor(nn.Module):
    """
    Tactical executor for Trident Island.
    
    Input: Flat observation + regime info
    Output: Hierarchical Dict action
    """
    
    def __init__(self, config):
        super().__init__()
        
        obs_dim = config['obs_dim']
        
        # Shared feature encoder
        self.encoder = nn.Sequential(
            nn.Linear(obs_dim, 512),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(512, 256),
            nn.ReLU()
        )
        
        # === ACTION HEADS ===
        
        # Action type (8 types)
        self.action_type_head = nn.Linear(256, 8)
        
        # Entity selection (max_entities)
        self.entity_head = nn.Linear(256, config['max_entities'])
        
        # Move heads
        self.move_grid_head = nn.Linear(256, config['max_grid_positions'])
        self.move_short_axis_head = nn.Linear(256, config['patrol_steps'])
        self.move_long_axis_head = nn.Linear(256, config['patrol_steps'])
        self.move_angle_head = nn.Linear(256, config['angle_steps'])
        
        # Engage heads
        self.target_head = nn.Linear(256, config['max_target_groups'])
        self.weapon_selection_head = nn.Linear(256, config['max_weapon_combinations'])
        self.weapon_usage_head = nn.Linear(256, 3)
        self.engagement_mode_head = nn.Linear(256, 4)
        
        # Stealth head
        self.stealth_head = nn.Linear(256, 2)
        
        # Sensing head
        self.sensing_grid_head = nn.Linear(256, config['max_grid_positions'] + 1)
        
        # Refuel head
        self.refuel_target_head = nn.Linear(256, config['max_entities'])
        
        # === CENTRALIZED CRITIC ===
        self.critic = nn.Sequential(
            nn.Linear(obs_dim, 512),
            nn.ReLU(),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Linear(256, 1)
        )
    
    def forward(self, obs: torch.Tensor, info: Dict = None):
        """
        Forward pass.
        
        Args:
            obs: Observation [batch, obs_dim]
            info: Info dict with masks (optional)
        
        Returns:
            Dict with action distributions
        """
        # Encode observation
        features = self.encoder(obs)
        
        # Get all action logits
        action_type_logits = self.action_type_head(features)
        entity_logits = self.entity_head(features)
        
        # Move
        move_grid_logits = self.move_grid_head(features)
        move_short_logits = self.move_short_axis_head(features)
        move_long_logits = self.move_long_axis_head(features)
        move_angle_logits = self.move_angle_head(features)
        
        # Engage
        target_logits = self.target_head(features)
        weapon_logits = self.weapon_selection_head(features)
        weapon_usage_logits = self.weapon_usage_head(features)
        engagement_logits = self.engagement_mode_head(features)
        
        # Stealth
        stealth_logits = self.stealth_head(features)
        
        # Sensing
        sensing_logits = self.sensing_grid_head(features)
        
        # Refuel
        refuel_logits = self.refuel_target_head(features)
        
        # Apply masks if provided
        if info and 'valid_masks' in info:
            action_type_logits = self._apply_mask(action_type_logits, info['valid_masks'].get('action_types'))
            entity_logits = self._apply_mask(entity_logits, info['valid_masks'].get('controllable_entities'))
            target_logits = self._apply_mask(target_logits, info['valid_masks'].get('visible_targets'))
            # ... apply other masks
        
        # Get value estimate
        value = self.critic(obs)
        
        return {
            'action_type_logits': action_type_logits,
            'entity_logits': entity_logits,
            'move_grid_logits': move_grid_logits,
            'move_short_logits': move_short_logits,
            'move_long_logits': move_long_logits,
            'move_angle_logits': move_angle_logits,
            'target_logits': target_logits,
            'weapon_logits': weapon_logits,
            'weapon_usage_logits': weapon_usage_logits,
            'engagement_logits': engagement_logits,
            'stealth_logits': stealth_logits,
            'sensing_logits': sensing_logits,
            'refuel_logits': refuel_logits,
            'value': value
        }
    
    def sample_action(self, obs: torch.Tensor, info: Dict = None) -> Dict:
        """Sample action from policy"""
        with torch.no_grad():
            outputs = self.forward(obs, info)
            
            # Sample from each distribution
            action = {
                'action_type': self._sample_categorical(outputs['action_type_logits']),
                'entity_id': self._sample_categorical(outputs['entity_logits']),
                'move_center_grid': self._sample_categorical(outputs['move_grid_logits']),
                'move_short_axis_km': self._sample_categorical(outputs['move_short_logits']),
                'move_long_axis_km': self._sample_categorical(outputs['move_long_logits']),
                'move_axis_angle': self._sample_categorical(outputs['move_angle_logits']),
                'target_group_id': self._sample_categorical(outputs['target_logits']),
                'weapon_selection': self._sample_categorical(outputs['weapon_logits']),
                'weapon_usage': self._sample_categorical(outputs['weapon_usage_logits']),
                'weapon_engagement': self._sample_categorical(outputs['engagement_logits']),
                'stealth_enabled': self._sample_categorical(outputs['stealth_logits']),
                'sensing_position_grid': self._sample_categorical(outputs['sensing_logits']),
                'refuel_target_id': self._sample_categorical(outputs['refuel_logits'])
            }
            
            return action
    
    def _sample_categorical(self, logits: torch.Tensor) -> int:
        """Sample from categorical distribution"""
        probs = F.softmax(logits, dim=-1)
        dist = torch.distributions.Categorical(probs)
        return dist.sample().item()
    
    def _apply_mask(self, logits: torch.Tensor, mask) -> torch.Tensor:
        """Apply action mask"""
        if mask is None:
            return logits
        
        # Convert set mask to tensor mask
        mask_tensor = torch.zeros_like(logits)
        if isinstance(mask, set):
            for idx in mask:
                mask_tensor[:, idx] = 1.0
        
        return torch.where(
            mask_tensor.bool(),
            logits,
            torch.tensor(float('-inf'), device=logits.device)
        )
```

### Days 11-14: Integration Testing

**Test Full Pipeline**

```python
# tests/test_trident_integration.py

def test_full_pipeline():
    """Test complete training pipeline on Trident Island"""
    
    # Load environment
    env = trident_island_env.make()
    env = TridentIslandAdapter(env, config)
    
    # Create agent
    regime_detector = TridentRegimeDetector(config)
    tactical_executor = TridentTacticalExecutor(config)
    agent = HierarchicalMAPPOAgent(regime_detector, tactical_executor, config)
    
    # Create trainer
    trainer = GenericRLTrainer(env, agent, config)
    
    # Run short training
    metrics = trainer.train(num_episodes=100)
    
    # Verify it works
    assert len(metrics['episode_rewards']) == 100
    assert not np.isnan(metrics['episode_rewards']).any()
    
    print("✅ Full pipeline works on Trident Island")
```

### Phase 1 Success Criteria

- [ ] Environment successfully installed and explored
- [ ] Environment findings documented
- [ ] Observation processor correctly splits flat obs
- [ ] Reward shaper implements victory-condition logic
- [ ] Regime detector adapted for real observations
- [ ] Tactical executor outputs correct action format
- [ ] Full pipeline trains for 100 episodes without errors
- [ ] Metrics logging works end-to-end
- [ ] Checkpoints save/load correctly

---

## 📅 Phase 2: Regime Detector Training (Weeks 3-8)

### Objectives
- Train regime detector to 85%+ accuracy on real environment
- Validate 10-regime taxonomy on actual game dynamics
- Integrate with tactical executor

### Training Approach

**Heuristic Label Generation (Weeks 3-4)**

```python
def generate_regime_labels_trident(obs: np.ndarray) -> int:
    """
    Generate regime labels from Trident Island observations.
    Based on game state features.
    """
    # Extract global features
    time_remaining = obs[0]
    capture_progress = obs[4]
    island_contested = obs[5] > 0.5
    capture_possible = obs[6] > 0.5
    
    # Extract kill ratio from observation or calculate
    friendly_kills = obs[1]
    enemy_kills = obs[2]
    
    # Calculate approximate kill ratio
    # (denormalize if needed based on max_entities)
    if friendly_kills > 0:
        kill_ratio = enemy_kills / friendly_kills
    else:
        kill_ratio = enemy_kills * 10  # Very good if no losses
    
    # Early game (>70% time remaining)
    if time_remaining > 0.7:
        if enemy_kills < 0.1:  # Few enemies detected
            return 0  # early_recon
        else:
            return 1  # intel_gathering
    
    # Mid game (40-70% time remaining)
    elif time_remaining > 0.4:
        if capture_progress > 0.5:
            if island_contested:
                return 5  # capture_contest
            else:
                return 4  # capture_defense
        elif capture_possible:
            return 3  # capture_approach
        elif kill_ratio < 0.8:
            return 6  # kill_ratio_recovery
        elif kill_ratio > 1.5:
            return 7  # kill_ratio_defense
        else:
            return 2  # positioning
    
    # End game (<40% time remaining)
    else:
        if capture_progress > 0.3:
            return 8  # endgame_capture
        else:
            return 9  # endgame_attrition
```

**Training Loop (Weeks 5-6)**

- Collect 5,000 episodes with random/scripted policy
- Generate heuristic labels
- Train regime detector supervised
- Validate on held-out episodes
- Target: >85% accuracy

**Integration Testing (Weeks 7-8)**

- Test regime detector in live environment
- Verify regime transitions make sense
- Measure detection latency (<5ms target)
- Integrate with tactical executor

### Phase 2 Success Criteria

- [ ] Regime detector achieves >85% accuracy
- [ ] All 10 regimes observed in practice
- [ ] Regime transitions are sensible
- [ ] Detection latency <5ms
- [ ] Integrated with tactical executor

---

## 📅 Phase 3: Tactical Executor Training (Weeks 9-14)

### Objectives
- Train MAPPO tactical executor to >60% win rate
- Achieve >70% unit survival rate
- Demonstrate regime-aware behavior

### Training Approach

**Stage 1: Basic Policy (Weeks 9-10)**
- Train on random regime labels
- Focus on valid action generation
- Target: >30% win rate

**Stage 2: Regime-Aware Policy (Weeks 11-12)**
- Integrate trained regime detector
- Train with regime-specific action filtering
- Target: >50% win rate

**Stage 3: Coordination (Weeks 13-14)**
- Train centralized critic for coordination
- Optimize for objective capture
- Target: >60% win rate, >70% survival

### Phase 3 Success Criteria

- [ ] Win rate >60%
- [ ] Unit survival >70%
- [ ] Captures island in >40% of wins
- [ ] Kill ratio >1.5 average
- [ ] Regime-aware behavior observable

---

## 📅 Phase 4: Full System Integration (Weeks 15-20)

### Objectives
- End-to-end hierarchical agent
- >80% win rate
- <20ms inference time

### Phase 4 Success Criteria

- [ ] Win rate >80%
- [ ] Inference time <20ms
- [ ] Model size <20MB
- [ ] Both victory paths demonstrated (capture + kill ratio)

---

## 📅 Phase 5: Competition Optimization (Weeks 21-24)

### Objectives
- Hyperparameter tuning
- Adversarial training
- Final performance validation

### Phase 5 Success Criteria

- [ ] Win rate >85% vs. scripted opponents
- [ ] Robust to different opponent strategies
- [ ] Competition-ready submission

---

## 📊 Success Metrics Tracking

### Model Performance
| Metric | Week 8 Target | Week 14 Target | Week 24 Target |
|--------|--------------|----------------|----------------|
| Regime Accuracy | 85% | 90% | 92% |
| Win Rate | N/A | 60% | 85% |
| Unit Survival | N/A | 70% | 80% |
| Capture Rate | N/A | 40% | 60% |
| Kill Ratio | N/A | 1.5 | 2.0 |
| Inference Time | <10ms | <15ms | <20ms |
| Model Size | <10MB | <15MB | <20MB |

### Training Efficiency
| Metric | Target |
|--------|--------|
| Episodes to 60% Win Rate | <50,000 |
| Training Time (Jetson) | <100 hours |
| GPU Utilization | >70% |
| Memory Usage | <6GB |

---

## 🔧 Technical Stack

### Core Dependencies
```
python>=3.10
torch>=2.0.0
gymnasium>=0.29.0
numpy>=1.24.0
pyyaml>=6.0
wandb>=0.15.0
```

### Development Tools
```
pytest>=7.4.0
black>=23.0.0
mypy>=1.5.0
```

### Hardware
- **Primary**: Jetson Orin Nano (8GB) for development
- **Training**: Jetson + potential cloud GPU (Lambda Labs) for acceleration

---

## 📁 Project Structure (Updated)

```
warfare-rl-agent/
├── README.md
├── new_wargame_project.md          # This file
├── docs/
│   ├── REQUIREMENTS_TRACEABILITY.md # Detailed requirements
│   ├── ARCHITECTURE.md              # System architecture
│   ├── ENVIRONMENT_FINDINGS.md      # Actual env documentation (Day 7)
│   └── LESSONS_LEARNED.md           # Running notes
│
├── configs/
│   ├── base_config.yaml
│   ├── envs/
│   │   └── trident_island.yaml
│   └── agents/
│       ├── regime_detector.yaml
│       └── tactical_executor.yaml
│
├── src/
│   ├── envs/
│   │   └── trident_adapter.py       # Environment wrapper
│   │
│   ├── agents/
│   │   ├── base_agent.py            # Abstract agent interface ✅
│   │   ├── trident_regime_detector.py
│   │   ├── trident_tactical_executor.py
│   │   └── hierarchical_agent.py    # Combined agent
│   │
│   ├── networks/
│   │   └── liquid_cell.py           # LTC cells (from prototype) ✅
│   │
│   ├── training/
│   │   ├── generic_trainer.py       # Environment-agnostic trainer ✅
│   │   ├── mappo_algorithm.py       # MAPPO implementation ✅
│   │   └── reward_shaping.py        # Victory-condition rewards
│   │
│   └── utils/
│       ├── rl_components.py         # Reusable components ✅
│       ├── metadata_tracker.py      # From prototype ✅
│       ├── gpu_monitor.py           # Jetson GPU monitoring ✅
│       └── config_loader.py         # Config management
│
├── tests/
│   ├── test_generic_infrastructure.py
│   ├── test_trident_integration.py
│   └── toy_hierarchical_env.py      # For testing Dict actions
│
├── scripts/
│   ├── explore_environment.py       # Day 7 exploration script
│   ├── train_regime_detector.py
│   ├── train_tactical_executor.py
│   ├── train_full_system.py
│   └── evaluate_agent.py
│
├── prototype/                       # Archived prototype work
│   ├── proxy_wargame_env.py
│   ├── regime_detector.py
│   └── tactical_executor.py
│
└── models/
    ├── regime_detector/
    ├── tactical_executor/
    └── full_system/
```

---

## 📋 Phase 0 Detailed Task List (Days 1-6)

### Day 1: Generic Training Infrastructure

**Morning (4 hours)**
- [ ] Create `src/training/generic_trainer.py`
- [ ] Implement `GenericRLTrainer` class
  - [ ] `__init__`: Environment, agent, config setup
  - [ ] `train()`: Main training loop
  - [ ] `train_episode()`: Single episode execution
  - [ ] `evaluate()`: Evaluation loop
  - [ ] `setup_logging()`: WandB + local logging
  - [ ] `setup_monitoring()`: GPU monitoring
  - [ ] `save_checkpoint()`: Model persistence
  - [ ] `load_checkpoint()`: Model loading

**Afternoon (4 hours)**
- [ ] Create `src/agents/base_agent.py`
- [ ] Define `BaseRLAgent` abstract class
  - [ ] `act()`: Action selection interface
  - [ ] `collect_experience()`: Experience storage
  - [ ] `update()`: Parameter update
  - [ ] `save()` / `load()`: Persistence
  - [ ] `reset()`: Episode reset

- [ ] Create simple test agent: `src/agents/random_agent.py`
- [ ] Implement `RandomAgent(BaseRLAgent)` for testing

**Evening (2 hours)**
- [ ] Create `tests/test_generic_infrastructure.py`
- [ ] Test `GenericRLTrainer` with CartPole-v1
- [ ] Test `GenericRLTrainer` with toy Dict action space
- [ ] Verify logging works (WandB offline + local files)
- [ ] Verify GPU monitoring works on Jetson

**Success Criteria:**
- ✅ GenericRLTrainer trains for 100 episodes on CartPole
- ✅ Logs written to WandB (offline) and local files
- ✅ GPU monitoring displays correct utilization
- ✅ Checkpoints save and load correctly

---

### Day 2: Configuration System & Reusable Components

**Morning (4 hours)**
- [ ] Create `configs/base_config.yaml`
- [ ] Define hierarchical config structure
  - [ ] Experiment metadata
  - [ ] Environment config (swappable)
  - [ ] Agent config (modular)
  - [ ] Training hyperparameters
  - [ ] Logging config
  - [ ] Hardware config

- [ ] Create `src/utils/config_loader.py`
- [ ] Implement config loading with validation
- [ ] Add environment variable substitution
- [ ] Add config inheritance (base + overrides)

**Afternoon (4 hours)**
- [ ] Create `src/utils/rl_components.py`
- [ ] Implement `calculate_gae()` function
- [ ] Implement `normalize_advantages()` function
- [ ] Implement `apply_action_mask()` function
- [ ] Implement `ExperienceBuffer` class

- [ ] Create `tests/test_rl_components.py`
- [ ] Test GAE calculation with synthetic data
- [ ] Test advantage normalization
- [ ] Test action masking
- [ ] Test experience buffer

**Evening (2 hours)**
- [ ] Port GPU monitoring from prototype
- [ ] Update `src/utils/gpu_monitor.py` for generic use
- [ ] Test on Jetson Orin Nano
- [ ] Document `tegrastats` parsing solution

**Success Criteria:**
- ✅ Config system loads and validates YAML files
- ✅ GAE calculation matches reference implementation
- ✅ Action masking correctly filters invalid actions
- ✅ Experience buffer stores and samples correctly
- ✅ GPU monitor works on Jetson

---

### Day 3: Requirements Traceability Document

**Full Day (8 hours)**
- [ ] Create `docs/REQUIREMENTS_TRACEABILITY.md`
- [ ] Document all requirements with sources
  - [ ] Environment interface requirements (from PDF specs)
  - [ ] Observation space requirements (exact structure)
  - [ ] Action space requirements (hierarchical Dict)
  - [ ] Reward structure requirements (victory conditions)
  - [ ] Info dict requirements (masks, mission status)
  - [ ] Game mechanics requirements (ISR, capture, kill ratio)
  - [ ] Entity types requirements (AWACS, garrison, etc.)
  - [ ] Performance requirements (inference time, model size)

- [ ] Map requirements to implementation
  - [ ] Requirement ID → Source (PDF page/section)
  - [ ] Requirement ID → Implementation file
  - [ ] Requirement ID → Test case
  - [ ] Requirement ID → Validation method

- [ ] Create traceability matrix
  - [ ] Requirements vs. Components grid
  - [ ] Coverage analysis
  - [ ] Gap identification

**Success Criteria:**
- ✅ Every requirement has source citation
- ✅ Every requirement has implementation plan
- ✅ Every requirement has test strategy
- ✅ Traceability matrix complete
- ✅ Gaps identified and documented

---

### Day 4: Architecture Design Document

**Morning (4 hours)**
- [ ] Create `docs/ARCHITECTURE.md`
- [ ] Document system architecture
  - [ ] High-level diagram (hierarchical structure)
  - [ ] Component diagram (agents, networks, training)
  - [ ] Data flow diagram (obs → action pipeline)
  - [ ] Network architecture diagrams

- [ ] Calculate network dimensions
  - [ ] Observation processing (1507 → encoders)
  - [ ] Regime detector (encoders → LTC → classification)
  - [ ] Tactical executor (encoders → action heads)
  - [ ] Centralized critic (obs → value)

- [ ] Estimate parameters and compute
  - [ ] Parameter count per component
  - [ ] Memory requirements (training + inference)
  - [ ] FLOPs per forward pass
  - [ ] Expected training time on Jetson

**Afternoon (4 hours)**
- [ ] Design action selection pipeline
  - [ ] Observation → Feature extraction
  - [ ] Feature → Regime detection
  - [ ] Regime + Features → Action heads
  - [ ] Action masking application
  - [ ] Action sampling strategy

- [ ] Design training pipeline
  - [ ] Experience collection
  - [ ] Advantage calculation (GAE)
  - [ ] PPO update mechanics
  - [ ] Regime-aware reward shaping
  - [ ] Checkpoint strategy

- [ ] Design regime taxonomy integration
  - [ ] Heuristic label generation
  - [ ] Supervised regime training
  - [ ] Regime-conditioned action selection
  - [ ] Regime transition handling

**Success Criteria:**
- ✅ Complete architecture documented
- ✅ All dimensions calculated and verified
- ✅ Parameter count: ~3-5M (fits in memory)
- ✅ Model size estimate: <20MB
- ✅ Training time estimate: <100 hours on Jetson

---

### Day 5: Mathematical Foundations & Algorithm Testing

**Morning (4 hours)**
- [ ] Implement MAPPO algorithm core
- [ ] Create `src/training/mappo_algorithm.py`
  - [ ] PPO loss calculation
  - [ ] Clipped surrogate objective
  - [ ] Value function loss
  - [ ] Entropy regularization
  - [ ] Combined loss

- [ ] Test MAPPO on toy problem
- [ ] Create toy multi-agent environment
- [ ] Verify PPO converges
- [ ] Verify clipping works correctly
- [ ] Measure training stability

**Afternoon (4 hours)**
- [ ] Implement hierarchical action sampling
- [ ] Create utilities for Dict action spaces
  - [ ] Sample from hierarchical distribution
  - [ ] Calculate log probabilities
  - [ ] Handle masked actions
  - [ ] Validate action structure

- [ ] Test on toy hierarchical environment
- [ ] Create `tests/toy_hierarchical_env.py`
- [ ] Simple task with Dict actions
- [ ] Verify agent can learn
- [ ] Measure sample efficiency

**Evening (2 hours)**
- [ ] Document mathematical foundations
- [ ] Create `docs/MATH_FOUNDATIONS.md`
  - [ ] PPO objective derivation
  - [ ] GAE advantage estimation
  - [ ] Hierarchical action probability calculation
  - [ ] Action masking mathematics
  - [ ] Regime-aware training adjustments

**Success Criteria:**
- ✅ MAPPO implementation matches paper
- ✅ Toy problem converges reliably
- ✅ Hierarchical action sampling works
- ✅ Math foundations documented
- ✅ All algorithms tested in isolation

---

### Day 6: Integration Testing & Documentation

**Morning (4 hours)**
- [ ] End-to-end integration test
- [ ] Create complete pipeline test
  - [ ] GenericRLTrainer
  - [ ] Toy hierarchical environment
  - [ ] MAPPO agent with Dict actions
  - [ ] Config-driven setup
  - [ ] Full training loop (100 episodes)

- [ ] Verify all components work together
- [ ] Check logging output
- [ ] Check checkpoint creation
- [ ] Check metrics tracking
- [ ] Check GPU monitoring

**Afternoon (3 hours)**
- [ ] Create `README.md` for new project
- [ ] Installation instructions
- [ ] Quick start guide
- [ ] Project structure overview
- [ ] Development workflow
- [ ] Testing instructions

- [ ] Create `docs/DEVELOPMENT_GUIDE.md`
- [ ] Setup instructions (Jetson + cloud)
- [ ] Coding standards
- [ ] Testing guidelines
- [ ] Contribution workflow
- [ ] Troubleshooting guide

**Evening (1 hour)**
- [ ] Final review and cleanup
- [ ] Review all Phase 0 deliverables
- [ ] Check all tests pass
- [ ] Verify documentation is complete
- [ ] Prepare for Day 7 (environment arrival)

**Success Criteria:**
- ✅ Complete pipeline works end-to-end
- ✅ All tests pass
- ✅ All documentation complete
- ✅ Ready for environment integration (Day 7)
- ✅ Team member could onboard from docs alone

---

## 📝 Requirements Traceability Template

Create this as a separate artifact/file:

**File**: `docs/REQUIREMENTS_TRACEABILITY.md`

```markdown
# Requirements Traceability Matrix

## Document Control
**Version**: 1.0
**Date**: [Current Date]
**Status**: Phase 0 - Pre-Environment

---

## 1. Environment Interface Requirements

### REQ-ENV-001: Observation Space Compliance
**Source**: Base Trident Island Environment Specifications, Page 1-2
**Priority**: CRITICAL
**Description**: Agent must accept Box observation space with exact structure:
- Shape: (7 + max_entities*24 + max_target_groups*15,)
- Dtype: float32
- Range: [0.0, 1.0]
- Components:
  - Global features (7 dims)
  - Friendly entities (max_entities × 24 dims)
  - Enemy target groups (max_target_groups × 15 dims)

**Implementation**:
- File: `src/agents/trident_tactical_executor.py`
- Class: `TridentTacticalExecutor.__init__()`
- Status: PLANNED (Day 8)

**Validation**:
- Test: `tests/test_observation_processing.py`
- Method: Assert obs.shape matches, assert all values in [0,1]
- Status: PENDING

**Dependencies**: REQ-ENV-002 (actual environment)

---

### REQ-ENV-002: Action Space Compliance
**Source**: Base Trident Island Environment Specifications, Page 2-3
**Priority**: CRITICAL
**Description**: Agent must output hierarchical Dict action with exact structure:
```python
{
    'action_type': Discrete(8),
    'entity_id': Discrete(max_entities),
    'move_center_grid': Discrete(max_grid_positions),
    # ... (all 13 action components)
}
```

**Implementation**:
- File: `src/agents/trident_tactical_executor.py`
- Method: `TridentTacticalExecutor.sample_action()`
- Status: PLANNED (Day 9)

**Validation**:
- Test: `tests/test_action_generation.py`
- Method: Sample 1000 actions, verify all are valid Dict format
- Status: PENDING

**Dependencies**: REQ-ENV-002

---

### REQ-ENV-003: Action Masking
**Source**: Base Trident Island Environment Specifications, Page 4
**Priority**: HIGH
**Description**: Agent must respect action masks from info dict:
- `valid_masks.action_types`: Valid action type indices
- `valid_masks.controllable_entities`: Valid entity IDs
- `valid_masks.visible_targets`: Detectable target group IDs
- `valid_masks.entity_target_matrix`: Entity→target compatibility

**Implementation**:
- File: `src/agents/trident_tactical_executor.py`
- Method: `TridentTacticalExecutor._apply_mask()`
- Status: PLANNED (Day 9)

**Validation**:
- Test: `tests/test_action_masking.py`
- Method: Verify masked actions never selected
- Status: PENDING

**Dependencies**: REQ-UTIL-003 (action masking utility)

---

## 2. Victory Condition Requirements

### REQ-VICTORY-001: Capture Win Condition
**Source**: Base Trident Island Environment Specifications, Page 4
**Priority**: CRITICAL
**Description**: Agent must optimize for capture victory:
- Capture progress ≥ 120 seconds
- capture_possible == True
- Reward: +100.0

**Implementation**:
- File: `src/training/reward_shaping.py`
- Class: `RewardShaper.calculate_reward()`
- Weight: 50.0 (highest)
- Status: PLANNED (Day 10)

**Validation**:
- Test: Measure % of wins via capture
- Target: >40% of wins via capture path
- Status: PENDING

---

### REQ-VICTORY-002: Kill Ratio Win Condition
**Source**: Base Trident Island Environment Specifications, Page 4
**Priority**: CRITICAL
**Description**: Agent must optimize for kill ratio victory:
- enemy_kills / max(1, friendly_kills) ≥ threshold (typically 2.0)
- Reward: +100.0

**Implementation**:
- File: `src/training/reward_shaping.py`
- Class: `RewardShaper.calculate_reward()`
- Weight: 30.0
- Status: PLANNED (Day 10)

**Validation**:
- Test: Measure kill ratio in winning episodes
- Target: Average kill ratio ≥ 1.5
- Status: PENDING

---

### REQ-VICTORY-003: Loss Avoidance
**Source**: Base Trident Island Environment Specifications, Page 4
**Priority**: CRITICAL
**Description**: Agent must avoid loss condition:
- capture_possible == False AND
- enemy_kills / friendly_kills ≤ 1/threshold
- Penalty: -100.0

**Implementation**:
- File: `src/training/reward_shaping.py`
- Method: Penalize capture impossibility and poor kill ratio
- Status: PLANNED (Day 10)

**Validation**:
- Test: Measure loss rate
- Target: <15% loss rate
- Status: PENDING

---

## 3. ISR & Information Warfare Requirements

### REQ-ISR-001: AWACS Importance
**Source**: The Art of Code Season 1, Page 4 (Tips & Strategies)
**Priority**: HIGH
**Description**: Agent must recognize AWACS criticality:
- "AWACS units are the most effective tool for reconnaissance"
- "Without them, getting situational awareness is really difficult"
- High penalty for AWACS loss

**Implementation**:
- File: `src/training/reward_shaping.py`
- Penalty: -15.0 for AWACS loss
- Status: PLANNED (Day 10)

**Validation**:
- Test: Measure AWACS survival rate
- Target: >80% AWACS survival
- Status: PENDING

---

### REQ-ISR-002: Tiered Sensing Model
**Source**: Base Trident Island Environment Specifications, Page 2
**Priority**: MEDIUM
**Description**: Agent should leverage tiered sensing:
- Detection quality improves with multiple sensors
- `sensing_tier_norm` (0-3 normalized to [0,1])
- Better targeting with higher tier

**Implementation**:
- File: `src/agents/trident_tactical_executor.py`
- Feature: Use sensing_tier in target selection
- Status: PLANNED (Day 11)

**Validation**:
- Test: Analyze sensor coordination patterns
- Method: Measure multi-sensor coverage
- Status: PENDING

---

### REQ-ISR-003: Stealth vs Detection Trade-off
**Source**: The Art of Code Season 1, Page 4
**Priority**: MEDIUM
**Description**: Agent must balance radar emissions:
- Radar on: Can detect enemies, but highly visible
- Radar off: Stealthy, but blind (rely on teammate sensors)
- "Turning on and off radars makes a big difference on detectability"

**Implementation**:
- File: `src/agents/trident_tactical_executor.py`
- Action: Stealth action head
- Regime: Different radar strategies per regime
- Status: PLANNED (Day 11)

**Validation**:
- Test: Measure radar on/off patterns by unit type
- Method: Stealth units (F-22) should use radar less
- Status: PENDING

---

## 4. Regime Detection Requirements

### REQ-REGIME-001: 10-Regime Taxonomy
**Source**: Prototype validation + Trident victory conditions
**Priority**: HIGH
**Description**: Agent must detect 10 distinct game regimes:
1. early_recon: Early game reconnaissance
2. intel_gathering: Enemy detection phase
3. positioning: Tactical positioning
4. capture_approach: Moving to capture island
5. capture_defense: Defending captured island
6. capture_contest: Contested island battle
7. kill_ratio_recovery: Behind on kills, must trade better
8. kill_ratio_defense: Ahead on kills, preserve advantage
9. endgame_capture: Final capture push
10. endgame_attrition: Pure kill-based endgame

**Implementation**:
- File: `src/agents/trident_regime_detector.py`
- Architecture: LTC cells + classification head
- Status: PLANNED (Day 8-9)

**Validation**:
- Test: Supervised classification accuracy
- Target: >85% on test set
- Status: PENDING

**Dependencies**: REQ-REGIME-002 (heuristic labels)

---

### REQ-REGIME-002: Heuristic Label Generation
**Source**: Prototype approach adapted for Trident
**Priority**: HIGH
**Description**: Generate regime labels from observations for supervised training:
- Use time_remaining, capture_progress, kill_ratio features
- Rules-based classification
- Cover all 10 regimes in training data

**Implementation**:
- File: `src/training/regime_trainer.py`
- Function: `generate_regime_labels_trident()`
- Status: PLANNED (Week 3)

**Validation**:
- Test: Manual review of labeled episodes
- Method: Verify labels make sense
- Status: PENDING

---

### REQ-REGIME-003: Regime-Aware Action Selection
**Source**: Prototype regime-aware training
**Priority**: MEDIUM
**Description**: Tactical executor should adapt actions based on regime:
- Different action probabilities per regime
- Example: early_recon → more movement, less engagement
- Example: capture_defense → more defensive positioning

**Implementation**:
- File: `src/agents/trident_tactical_executor.py`
- Method: Regime-conditioned action filtering
- Status: PLANNED (Week 12)

**Validation**:
- Test: Measure action distribution by regime
- Method: Verify regime-specific behaviors emerge
- Status: PENDING

---

## 5. Performance Requirements

### REQ-PERF-001: Inference Time
**Source**: Project goals
**Priority**: HIGH
**Description**: Agent must make decisions in real-time:
- Target: <20ms per step (50 Hz)
- Measured on Jetson Orin Nano

**Implementation**:
- Optimization: FP16 mixed precision
- Optimization: Model pruning if needed
- Status: PLANNED (Week 20)

**Validation**:
- Test: Benchmark with 1000 random observations
- Method: Measure mean and 95th percentile latency
- Status: PENDING

---

### REQ-PERF-002: Model Size
**Source**: Project goals (deployment constraint)
**Priority**: MEDIUM
**Description**: Model must fit in memory budget:
- Target: <20MB (FP16)
- Total parameters: ~3-5M

**Implementation**:
- Architecture: Efficient network design
- File: `src/agents/trident_tactical_executor.py`
- Status: PLANNED (Day 4 - architecture design)

**Validation**:
- Test: Measure saved model file size
- Method: torch.save() and check disk size
- Status: PENDING

---

### REQ-PERF-003: Training Efficiency
**Source**: Project timeline (6 months)
**Priority**: MEDIUM
**Description**: Agent must train within time budget:
- Target: <100 hours on Jetson for 60% win rate
- Or scale to cloud GPU if needed

**Implementation**:
- Strategy: Efficient training loop
- Strategy: GPU utilization >70%
- File: `src/training/generic_trainer.py`
- Status: PLANNED (Day 1)

**Validation**:
- Test: Measure training time to milestone
- Method: Track episodes/hour, hours to 60% win rate
- Status: PENDING

---

## 6. Agent Architecture Requirements

### REQ-ARCH-001: Hierarchical Structure
**Source**: Project design (validated in prototype)
**Priority**: HIGH
**Description**: Agent must use hierarchical architecture:
- High-level: Regime detector (phase identification)
- Low-level: Tactical executor (unit control)
- Coordination: Regime informs tactical decisions

**Implementation**:
- File: `src/agents/hierarchical_agent.py`
- Status: PLANNED (Week 15)

**Validation**:
- Test: Verify regime detection runs before action selection
- Method: Trace execution flow
- Status: PENDING

---

### REQ-ARCH-002: MAPPO for Multi-Agent Control
**Source**: Multi-agent RL best practices
**Priority**: HIGH
**Description**: Use MAPPO for coordinated unit control:
- Decentralized execution (each unit acts independently)
- Centralized training (shared critic sees global state)
- Shared policy parameters across unit types

**Implementation**:
- File: `src/training/mappo_algorithm.py`
- Status: PLANNED (Day 5)

**Validation**:
- Test: Verify centralized critic uses global observation
- Test: Verify policy networks share parameters
- Status: PENDING

---

### REQ-ARCH-003: Liquid Time-Constant Cells
**Source**: Prototype validation (98.3% accuracy)
**Priority**: MEDIUM
**Description**: Use LTC cells for regime detection:
- Adaptive time constants for temporal modeling
- Better than standard LSTM for regime transitions

**Implementation**:
- File: `src/networks/liquid_cell.py` (ported from prototype) ✅
- Status: COMPLETE (from prototype)

**Validation**:
- Test: Compare LTC vs LSTM on regime classification
- Target: LTC achieves >85% (LSTM baseline <80%)
- Status: VALIDATED IN PROTOTYPE

---

## 7. Training Infrastructure Requirements

### REQ-TRAIN-001: Environment Agnostic
**Source**: Phase 0 design goal
**Priority**: HIGH
**Description**: Training system must work with any Gymnasium env:
- Generic trainer accepts env + agent
- No environment-specific code in trainer
- Easy to swap environments for testing

**Implementation**:
- File: `src/training/generic_trainer.py`
- Status: IN PROGRESS (Day 1)

**Validation**:
- Test: Train on CartPole, LunarLander, Trident Island
- Method: Same trainer code for all three
- Status: PENDING

---

### REQ-TRAIN-002: Comprehensive Logging
**Source**: Prototype success (WandB + local + GPU)
**Priority**: MEDIUM
**Description**: Log all training metrics:
- WandB (offline/online mode)
- Local files (JSON + text logs)
- GPU monitoring (Jetson-specific)
- Checkpoint management

**Implementation**:
- File: `src/training/generic_trainer.py`
- File: `src/utils/gpu_monitor.py` (ported from prototype) ✅
- Status: IN PROGRESS (Day 1-2)

**Validation**:
- Test: Verify all log files created
- Test: Verify WandB dashboard populates
- Status: PENDING

---

### REQ-TRAIN-003: Checkpoint Management
**Source**: Long training runs (100+ hours)
**Priority**: HIGH
**Description**: Save/load training state reliably:
- Periodic checkpoints (every 100 episodes)
- Best model tracking (by win rate)
- Resume from checkpoint without data loss

**Implementation**:
- File: `src/training/generic_trainer.py`
- Method: `save_checkpoint()`, `load_checkpoint()`
- Status: IN PROGRESS (Day 1)

**Validation**:
- Test: Save checkpoint, load, continue training
- Method: Verify metrics continuous across restart
- Status: PENDING

---

## 8. Testing Requirements

### REQ-TEST-001: Unit Tests
**Source**: Software best practices
**Priority**: MEDIUM
**Description**: Unit test all components:
- All neural network modules
- All utility functions (GAE, masking, etc.)
- All agent methods
- Configuration loading

**Implementation**:
- Directory: `tests/`
- Framework: pytest
- Coverage target: >80%
- Status: ONGOING

**Validation**:
- Command: `pytest tests/ --cov=src`
- Target: All tests pass, >80% coverage
- Status: PARTIAL (infrastructure tests exist)

---

### REQ-TEST-002: Integration Tests
**Source**: System reliability requirement
**Priority**: HIGH
**Description**: Test full pipeline end-to-end:
- Environment → Agent → Training → Evaluation
- Works on toy environment (CartPole)
- Works on target environment (Trident Island)

**Implementation**:
- File: `tests/test_trident_integration.py`
- Status: PLANNED (Day 11)

**Validation**:
- Test: 100-episode training run completes without error
- Method: No exceptions, all metrics logged
- Status: PENDING

---

### REQ-TEST-003: Performance Benchmarking
**Source**: Competition requirements
**Priority**: HIGH
**Description**: Regular performance benchmarking:
- Win rate vs scripted opponents
- Inference latency
- Training throughput (episodes/hour)
- Model size

**Implementation**:
- Script: `scripts/benchmark_agent.py`
- Status: PLANNED (Week 14)

**Validation**:
- Frequency: Weekly after Week 8
- Report: Performance dashboard
- Status: PENDING

---

## Traceability Matrix

| Requirement | Source | Priority | Implementation | Test | Status |
|-------------|--------|----------|----------------|------|--------|
| REQ-ENV-001 | PDF p1-2 | CRITICAL | `trident_tactical_executor.py` | `test_observation_processing.py` | PLANNED |
| REQ-ENV-002 | PDF p2-3 | CRITICAL | `trident_tactical_executor.py` | `test_action_generation.py` | PLANNED |
| REQ-ENV-003 | PDF p4 | HIGH | `trident_tactical_executor.py` | `test_action_masking.py` | PLANNED |
| REQ-VICTORY-001 | PDF p4 | CRITICAL | `reward_shaping.py` | Measure capture win % | PLANNED |
| REQ-VICTORY-002 | PDF p4 | CRITICAL | `reward_shaping.py` | Measure kill ratio | PLANNED |
| REQ-VICTORY-003 | PDF p4 | CRITICAL | `reward_shaping.py` | Measure loss rate | PLANNED |
| REQ-ISR-001 | Game PDF p4 | HIGH | `reward_shaping.py` | AWACS survival % | PLANNED |
| REQ-ISR-002 | PDF p2 | MEDIUM | `trident_tactical_executor.py` | Sensor coordination | PLANNED |
| REQ-ISR-003 | Game PDF p4 | MEDIUM | `trident_tactical_executor.py` | Radar usage patterns | PLANNED |
| REQ-REGIME-001 | Prototype | HIGH | `trident_regime_detector.py` | Classification accuracy | PLANNED |
| REQ-REGIME-002 | Prototype | HIGH | `regime_trainer.py` | Label quality review | PLANNED |
| REQ-REGIME-003 | Prototype | MEDIUM | `trident_tactical_executor.py` | Action distribution | PLANNED |
| REQ-PERF-001 | Project goals | HIGH | Optimization | Latency benchmark | PLANNED |
| REQ-PERF-002 | Project goals | MEDIUM | Architecture | Model size check | PLANNED |
| REQ-PERF-003 | Timeline | MEDIUM | `generic_trainer.py` | Training time | PLANNED |
| REQ-ARCH-001 | Design | HIGH | `hierarchical_agent.py` | Execution trace | PLANNED |
| REQ-ARCH-002 | MAPPO paper | HIGH | `mappo_algorithm.py` | Algorithm test | IN PROGRESS |
| REQ-ARCH-003 | Prototype | MEDIUM | `liquid_cell.py` | Accuracy comparison | ✅ COMPLETE |
| REQ-TRAIN-001 | Phase 0 | HIGH | `generic_trainer.py` | Multi-env test | IN PROGRESS |
| REQ-TRAIN-002 | Prototype | MEDIUM | `generic_trainer.py` | Log verification | IN PROGRESS |
| REQ-TRAIN-003 | Long training | HIGH | `generic_trainer.py` | Checkpoint test | IN PROGRESS |
| REQ-TEST-001 | Best practices | MEDIUM | `tests/` | Coverage report | ONGOING |
| REQ-TEST-002 | Reliability | HIGH | `test_trident_integration.py` | Integration pass | PLANNED |
| REQ-TEST-003 | Competition | HIGH | `benchmark_agent.py` | Performance dashboard | PLANNED |

---

## Coverage Analysis

**Total Requirements**: 23
- ✅ **Complete**: 1 (4%)
- 🔄 **In Progress**: 5 (22%)
- 📋 **Planned**: 17 (74%)

**By Priority**:
- CRITICAL: 6 requirements
- HIGH: 13 requirements
- MEDIUM: 4 requirements

**By Component**:
- Environment Interface: 3 requirements
- Victory Conditions: 3 requirements
- ISR & Information Warfare: 3 requirements
- Regime Detection: 3 requirements
- Performance: 3 requirements
- Architecture: 3 requirements
- Training Infrastructure: 3 requirements
- Testing: 3 requirements

**Gap Analysis**:
- ❌ No requirements yet for opponent modeling
- ❌ No requirements yet for adversarial training
- ❌ No requirements yet for hyperparameter optimization
- ✅ All critical environment interface requirements identified
- ✅ All victory condition requirements identified
- ✅ Core architecture requirements identified

---

## Next Actions

### Immediate (Phase 0, Days 1-6)
1. Implement all REQ-TRAIN-* requirements (generic infrastructure)
2. Implement all REQ-ARCH-002 (MAPPO algorithm)
3. Complete all REQ-TEST-001 unit tests
4. Validate all "IN PROGRESS" requirements

### After Environment Arrival (Day 7+)
1. Implement all REQ-ENV-* requirements (observation/action processing)
2. Implement all REQ-VICTORY-* requirements (reward shaping)
3. Implement all REQ-ISR-* requirements (sensor fusion)
4. Begin REQ-REGIME-* implementation (regime detection)

### Long-term (Weeks 8+)
1. Optimize for all REQ-PERF-* requirements
2. Complete all REQ-TEST-002 and REQ-TEST-003 validation
3. Add opponent modeling requirements (TBD)
4. Add adversarial training requirements (TBD)

---

## Version History

| Version | Date | Changes | Author |
|---------|------|---------|--------|
| 1.0 | [Current] | Initial requirements document | [Your name] |
| 1.1 | Day 7 | Add actual environment findings | TBD |
| 2.0 | Week 8 | Update after regime detector training | TBD |
| 3.0 | Week 14 | Update after tactical executor training | TBD |
| 4.0 | Week 24 | Final competition version | TBD |
```

---

## 🎓 Key Lessons from Prototype

### What Worked Well ✅

1. **Hierarchical Thinking**
   - Separating regime detection from tactical control was correct
   - Different time scales need different networks
   - Regime awareness improves performance

2. **Liquid Neural Networks**
   - LTC cells achieved 98.3% accuracy on regime detection
   - Better than standard LSTM for phase transitions
   - Adaptive time constants help with temporal dynamics

3. **10-Regime Taxonomy**
   - Comprehensive coverage of game phases
   - Maps well to Trident Island victory conditions
   - Provides clear decision context for tactical layer

4. **Training Infrastructure**
   - WandB + local logging redundancy prevented data loss
   - GPU monitoring helped optimize training
   - Checkpoint management saved time during crashes
   - Metadata tracking helped analyze emergent behaviors

5. **MAPPO Approach**
   - Centralized critic improves coordination
   - Shared parameters improve sample efficiency
   - Decentralized execution scales to many units

### What Didn't Work ❌

1. **Proxy Environment**
   - Too simplistic compared to real competition
   - Wrong action space (12 discrete vs hierarchical Dict)
   - Wrong observation space (multi-scale vs flat Box)
   - Wasted training time on wrong problem

2. **Not Waiting for Specs**
   - Built on assumptions that turned out wrong
   - Should have focused on reusable components
   - Should have studied similar environments (PettingZoo, Neural MMO)

3. **Missing Critical Mechanics**
   - No ISR/AWACS modeling
   - No refuel dependencies
   - No weapon combinations
   - No tiered sensing
   - All critical to real competition

### Key Takeaways 💡

1. **Build for Reality, Not Prototypes**
   - Generic infrastructure > Specific implementations
   - Reusable components > Full systems
   - Abstractions > Concrete code

2. **Requirements First**
   - Detailed requirements save rework
   - Traceability catches gaps early
   - Source citations prevent misunderstandings

3. **Test Early, Test Often**
   - Unit tests catch bugs before integration
   - Toy problems validate algorithms
   - End-to-end tests verify the full pipeline

4. **Document Everything**
   - Future you will thank present you
   - Architecture diagrams clarify thinking
   - Requirements trace back to sources

---

## 📚 References & Resources

### Competition Documentation
- **Base Trident Island Environment Specifications** (PDF) - Official environment specs
- **The Art of Code - Season 1** (PDF) - Game rules and mechanics
- **Wargaming 4 All Competition Page** - [URL when available]

### Technical Papers
- **MAPPO**: "The Surprising Effectiveness of PPO in Cooperative Multi-Agent Games"
- **Liquid Neural Networks**: "Liquid Time-constant Networks" (Hasani et al., 2021)
- **GAE**: "High-Dimensional Continuous Control Using Generalized Advantage Estimation"
- **PPO**: "Proximal Policy Optimization Algorithms" (Schulman et al., 2017)

### Similar Environments
- **PettingZoo**: Multi-agent RL environments
- **Neural MMO**: Multi-agent survival environment
- **Lux AI**: Resource management + combat competition
- **StarCraft II Learning Environment**: Multi-agent RTS

### Development Tools
- **Gymnasium**: https://gymnasium.farama.org/
- **PyTorch**: https://pytorch.org/
- **Weights & Biases**: https://wandb.ai/
- **Jetson Orin Nano**: https://developer.nvidia.com/embedded/jetson-orin-nano-devkit

---

## 🔄 Change Log

### Version 1.0 - Initial Plan (Current)
- Defined Phase 0 (Days 1-6): Generic infrastructure
- Defined Phase 1 (Days 7-14): Environment integration
- Defined Phase 2 (Weeks 3-8): Regime detector training
- Defined Phase 3 (Weeks 9-14): Tactical executor training
- Defined Phase 4 (Weeks 15-20): Full system integration
- Defined Phase 5 (Weeks 21-24): Competition optimization
- Created requirements traceability framework
- Identified what to keep/discard from prototype

### Future Updates
- **Day 7**: Add actual environment findings
- **Week 8**: Update based on regime detector results
- **Week 14**: Update based on tactical executor results
- **Week 20**: Update based on full system integration
- **Week 24**: Final competition-ready version

---

## 🎯 Success Criteria Summary

### Phase 0 (Days 1-6) - CURRENT
- [ ] Generic trainer works with CartPole and Dict action spaces
- [ ] MAPPO algorithm tested on toy problems
- [ ] All reusable components (GAE, masking, buffer) tested
- [ ] Configuration system loads and validates configs
- [ ] Requirements traceability document complete
- [ ] Architecture design document complete
- [ ] All unit tests pass
- [ ] Ready for Day 7 environment integration

### Phase 1 (Days 7-14)
- [ ] Environment successfully installed and explored
- [ ] Observation/action adapters working
- [ ] Reward shaper implements victory-condition logic
- [ ] Agents adapted for real observations/actions
- [ ] Full pipeline trains without errors

### Phase 2 (Weeks 3-8)
- [ ] Regime detector >85% accuracy
- [ ] All 10 regimes observed in practice
- [ ] Integrated with tactical executor

### Phase 3 (Weeks 9-14)
- [ ] Tactical executor >60% win rate
- [ ] Unit survival >70%
- [ ] Regime-aware behavior demonstrated

### Phase 4 (Weeks 15-20)
- [ ] Full hierarchical system >80% win rate
- [ ] Inference time <20ms
- [ ] Model size <20MB

### Phase 5 (Weeks 21-24)
- [ ] >85% win rate vs scripted opponents
- [ ] Robust to different strategies
- [ ] Competition-ready submission

---

## 💪 Team Responsibilities (If Applicable)

If working with a team, assign responsibilities:

### Lead Architect
- Overall system design
- Requirements management
- Integration coordination

### Environment Specialist
- Environment integration (Phase 1)
- Observation/action processing
- Reward shaping

### Regime Detection Specialist
- Regime detector training (Phase 2)
- Heuristic label generation
- Regime taxonomy refinement

### Tactical Control Specialist
- Tactical executor training (Phase 3)
- MAPPO algorithm optimization
- Action masking implementation

### Infrastructure Specialist
- Training pipeline (Phase 0)
- Logging and monitoring
- GPU optimization
- Deployment pipeline

### Testing & Validation
- Unit test development
- Integration testing
- Performance benchmarking
- Competition validation

---

## 🚀 Quick Start (After Phase 0 Complete)

### Installation
```bash
# Clone repository
git clone [repo-url]
cd warfare-rl-agent

# Create virtual environment
python3.10 -m venv venv
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt

# Verify installation
python -c "import torch; print(f'PyTorch: {torch.__version__}')"
python -c "import gymnasium; print(f'Gymnasium: {gymnasium.__version__}')"
```

### Run Tests
```bash
# Run all tests
pytest tests/ -v

# Run with coverage
pytest tests/ --cov=src --cov-report=html

# Run specific test
pytest tests/test_generic_infrastructure.py -v
```

### Train on Toy Environment
```bash
# Test infrastructure on CartPole
python scripts/test_infrastructure.py --env CartPole-v1 --episodes 100

# Test on toy hierarchical environment
python scripts/test_infrastructure.py --env ToyHierarchical --episodes 100
```

### After Day 7 (Environment Available)
```bash
# Explore environment
python scripts/explore_environment.py

# Train regime detector
python scripts/train_regime_detector.py --config configs/agents/regime_detector.yaml

# Train tactical executor
python scripts/train_tactical_executor.py --config configs/agents/tactical_executor.yaml

# Train full system
python scripts/train_full_system.py --config configs/base_config.yaml
```

### Monitor Training
```bash
# Local logs
tail -f logs/training.log

# GPU monitoring (Jetson)
watch -n 1 "python -c 'from src.utils.gpu_monitor import get_gpu_stats; print(get_gpu_stats())'"

# WandB dashboard
wandb sync wandb/offline-run-*  # Sync to cloud
# Then visit https://wandb.ai/[your-username]/trident-island-rl
```

---

## 📞 Support & Questions

### Documentation
- **Architecture**: `docs/ARCHITECTURE.md`
- **Requirements**: `docs/REQUIREMENTS_TRACEABILITY.md`
- **Development**: `docs/DEVELOPMENT_GUIDE.md`
- **Math Foundations**: `docs/MATH_FOUNDATIONS.md`

### Troubleshooting
- **Jetson GPU Issues**: See `docs/JETSON_TROUBLESHOOTING.md`
- **Training Issues**: See `docs/TRAINING_TROUBLESHOOTING.md`
- **Environment Issues**: See `docs/ENVIRONMENT_FINDINGS.md` (after Day 7)

### Community
- **Competition Discord**: [Link when available]
- **GitHub Issues**: [Link when available]
- **Competition Forum**: [Link when available]

---

## 🎉 Conclusion

This project plan balances:
- ✅ **Learning from prototype** (keep what worked: hierarchical architecture, LTC cells, 10-regime taxonomy, training infrastructure)
- ✅ **Avoiding prototype mistakes** (discard wrong environment, build for real specs)
- ✅ **Phase 0 preparation** (generic infrastructure, requirements, architecture)
- ✅ **Day 7 readiness** (clear plan for environment integration)
- ✅ **Long-term success** (phases 2-5 for competition readiness)

**Current Focus**: Phase 0 (Days 1-6)
**Next Milestone**: Day 7 environment integration
**Ultimate Goal**: >85% win rate in competition (Week 24)

**Let's build a competition-winning agent! 🚀**

---

**Document Version**: 1.0
**Last Updated**: [Current Date]
**Status**: Phase 0 - In Progress
**Next Review**: Day 7 (Environment Arrival)