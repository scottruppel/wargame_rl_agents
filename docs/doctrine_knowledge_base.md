# Trident Island Wargame - Doctrine & Operational Knowledge Base

## Overview
This document serves as the comprehensive knowledge base for the heuristic-primed RL system in the Trident Island wargame. It contains military doctrine, operational heuristics, and tactical prioritization rules that will guide the RL agent's decision-making process.

**Purpose**: To provide structured knowledge that can be encoded into the RL system through reward shaping, observation augmentation, and guided exploration.

**Target Audience**: RL system developers, military doctrine experts, and AI researchers working on the Trident Island project.

---

## Table of Contents
1. [Strategic Doctrine](#strategic-doctrine)
2. [Operational Heuristics](#operational-heuristics)
3. [Tactical Prioritization](#tactical-prioritization)
4. [Asset Protection Rules](#asset-protection-rules)
5. [Engagement Sequences](#engagement-sequences)
6. [Risk Management](#risk-management)
7. [Coordination Principles](#coordination-principles)
8. [Implementation Guidelines](#implementation-guidelines)

---

## Strategic Doctrine

### Principles of War
The following principles form the foundation of all military operations and must be encoded into the RL system:

#### 1. **Mass**
- **Definition**: Concentrate combat power at the decisive place and time
- **RL Implementation**: Reward actions that concentrate forces for maximum effect
- **Penalty**: Penalize dispersion of forces without clear tactical advantage
- **Weight**: High (0.8-1.0)

#### 2. **Objective**
- **Definition**: Direct every military operation toward a clearly defined, decisive, and attainable objective
- **RL Implementation**: Reward progress toward mission objectives
- **Penalty**: Penalize actions that deviate from primary objectives
- **Weight**: Critical (1.0)

#### 3. **Offensive**
- **Definition**: Seize, retain, and exploit the initiative
- **RL Implementation**: Reward proactive, aggressive actions that maintain initiative
- **Penalty**: Penalize purely reactive or defensive postures
- **Weight**: High (0.7-0.9)

#### 4. **Security**
- **Definition**: Never permit the enemy to acquire unexpected advantage
- **RL Implementation**: Reward defensive actions that protect critical assets
- **Penalty**: Penalize exposure of critical assets to enemy fire
- **Weight**: High (0.8-1.0)

#### 5. **Economy of Force**
- **Definition**: Allocate minimum essential combat power to secondary efforts
- **RL Implementation**: Reward efficient use of resources
- **Penalty**: Penalize wasteful or inefficient resource allocation
- **Weight**: Medium (0.5-0.7)

#### 6. **Maneuver**
- **Definition**: Place the enemy in a position of disadvantage through the flexible application of combat power
- **RL Implementation**: Reward tactical positioning and movement
- **Penalty**: Penalize static or predictable positioning
- **Weight**: High (0.7-0.9)

#### 7. **Unity of Command**
- **Definition**: For every objective, ensure unity of effort under one responsible commander
- **RL Implementation**: Reward coordinated actions across all agents
- **Penalty**: Penalize uncoordinated or conflicting actions
- **Weight**: Critical (1.0)

#### 8. **Surprise**
- **Definition**: Strike the enemy at a time, place, or in a manner for which they are unprepared
- **RL Implementation**: Reward unexpected tactical approaches
- **Penalty**: Penalize predictable or telegraphed actions
- **Weight**: Medium (0.6-0.8)

---

## Operational Heuristics

### Asset Protection Hierarchy
Critical assets must be protected in the following priority order:

#### **Tier 1: Critical Enablers** (Priority: 10/10)
- **AWACS (Airborne Warning and Control System)**
  - Protection Rules:
    - Maintain minimum 2 fighter escorts at all times
    - Keep at safe distance from enemy air defenses
    - Immediate retreat if enemy fighters approach within 50km
  - Penalty for Loss: -1000 points
  - Reward for Protection: +100 points per minute

- **Tanker Aircraft**
  - Protection Rules:
    - Maintain 1 fighter escort minimum
    - Stay in designated safe zones
    - Immediate retreat if enemy fighters approach within 30km
  - Penalty for Loss: -800 points
  - Reward for Protection: +80 points per minute

#### **Tier 2: Command and Control** (Priority: 9/10)
- **Command Centers**
  - Protection Rules:
    - Maintain defensive perimeter
    - Keep communication links active
    - Immediate response to threats
  - Penalty for Loss: -600 points
  - Reward for Protection: +60 points per minute

#### **Tier 3: Strike Assets** (Priority: 8/10)
- **Bombers and Attack Aircraft**
  - Protection Rules:
    - Escort with fighters during ingress/egress
    - Use terrain masking when possible
    - Maintain formation integrity
  - Penalty for Loss: -400 points
  - Reward for Protection: +40 points per minute

#### **Tier 4: Fighter Aircraft** (Priority: 7/10)
- **Air Superiority Fighters**
  - Protection Rules:
    - Maintain tactical advantage
    - Use energy management
    - Coordinate with other fighters
  - Penalty for Loss: -200 points
  - Reward for Protection: +20 points per minute

#### **Tier 5: Support Assets** (Priority: 6/10)
- **Logistics and Support**
  - Protection Rules:
    - Keep in rear areas
    - Maintain supply lines
    - Minimize exposure
  - Penalty for Loss: -100 points
  - Reward for Protection: +10 points per minute

### Engagement Sequence Rules

#### **SEAD (Suppression of Enemy Air Defenses) First**
- **Rule**: Always suppress enemy air defenses before conducting strike operations
- **Implementation**:
  - Reward: +200 points for successful SEAD operations
  - Penalty: -300 points for strike operations without prior SEAD
  - Priority: Execute SEAD 5-10 minutes before strike operations

#### **CAP (Combat Air Patrol) Positioning**
- **Rule**: Maintain continuous air superiority over critical areas
- **Implementation**:
  - Reward: +50 points per minute of effective CAP coverage
  - Penalty: -100 points for gaps in CAP coverage
  - Positioning: High-altitude CAP at 30,000+ feet, low-altitude CAP at 10,000 feet

#### **Strike Package Coordination**
- **Rule**: Coordinate all strike elements for maximum effectiveness
- **Implementation**:
  - Reward: +150 points for coordinated strike packages
  - Penalty: -200 points for uncoordinated strikes
  - Timing: All elements must arrive within 2-minute window

---

## Tactical Prioritization

### Target Prioritization Matrix

#### **Priority 1: Critical Enablers** (Score: 100)
- Enemy AWACS
- Enemy Command Centers
- Enemy Communication Nodes
- Enemy Early Warning Systems

#### **Priority 2: Air Defense Systems** (Score: 80)
- Surface-to-Air Missile (SAM) sites
- Anti-Aircraft Artillery (AAA)
- Radar installations
- Command and Control for air defense

#### **Priority 3: Strike Assets** (Score: 60)
- Enemy bombers
- Enemy attack aircraft
- Enemy strike fighters
- Enemy cruise missile launchers

#### **Priority 4: Fighter Aircraft** (Score: 40)
- Enemy air superiority fighters
- Enemy multi-role fighters
- Enemy interceptors
- Enemy reconnaissance aircraft

#### **Priority 5: Support Assets** (Score: 20)
- Enemy tankers
- Enemy transport aircraft
- Enemy logistics centers
- Enemy maintenance facilities

### Engagement Rules

#### **Weapon Selection**
- **Air-to-Air**: Use appropriate missiles for target type and range
- **Air-to-Ground**: Use precision-guided munitions for high-value targets
- **Defensive**: Use countermeasures and evasive maneuvers

#### **Range Management**
- **Maximum Engagement Range**: 100km for air-to-air, 50km for air-to-ground
- **Minimum Safe Distance**: 5km from friendly forces
- **Optimal Engagement Range**: 20-40km for air-to-air, 10-30km for air-to-ground

#### **Energy Management**
- **High Energy**: Maintain altitude and speed for tactical advantage
- **Energy Conservation**: Use efficient flight profiles
- **Energy Expenditure**: Use energy for critical maneuvers only

---

## Risk Management

### Risk Assessment Matrix

#### **High Risk Operations** (Risk Score: 8-10)
- Operations in heavily defended areas
- Operations without proper SEAD
- Operations with insufficient escort
- Operations in adverse weather

#### **Medium Risk Operations** (Risk Score: 5-7)
- Operations with partial SEAD coverage
- Operations with adequate escort
- Operations in moderate threat areas
- Operations in good weather

#### **Low Risk Operations** (Risk Score: 1-4)
- Operations in cleared areas
- Operations with full SEAD coverage
- Operations with strong escort
- Operations in optimal conditions

### Risk Mitigation Strategies

#### **Diversion and Deception**
- Use decoy operations to confuse enemy
- Employ electronic warfare
- Use terrain masking
- Implement timing deception

#### **Redundancy and Backup**
- Maintain backup plans
- Keep reserve forces
- Use multiple attack vectors
- Maintain communication redundancy

#### **Intelligence and Reconnaissance**
- Gather real-time intelligence
- Use reconnaissance assets
- Monitor enemy movements
- Update threat assessments

---

## Coordination Principles

### Multi-Agent Coordination

#### **Communication Protocols**
- **Primary**: Secure radio communications
- **Secondary**: Data link communications
- **Backup**: Visual signals and hand signals
- **Emergency**: Emergency frequency protocols

#### **Command Structure**
- **Mission Commander**: Overall mission control
- **Flight Leaders**: Individual flight control
- **Weapon Systems Officers**: Target engagement control
- **Support Elements**: Logistics and maintenance

#### **Information Sharing**
- **Real-time**: Share critical information immediately
- **Periodic**: Regular status updates
- **On-demand**: Request specific information
- **Emergency**: Immediate threat warnings

### Synchronization Requirements

#### **Time Synchronization**
- All agents must maintain synchronized clocks
- Mission timing must be coordinated
- Engagement windows must be synchronized
- Communication schedules must be aligned

#### **Space Synchronization**
- Maintain proper formation spacing
- Coordinate movement patterns
- Synchronize attack vectors
- Align defensive positions

---

## Implementation Guidelines

### Reward Shaping Implementation

#### **Doctrine Compliance Rewards**
```python
def calculate_doctrine_reward(action, state, previous_state):
    reward = 0.0
    
    # Mass principle
    if concentrates_forces(action, state):
        reward += 0.8 * MASS_WEIGHT
    
    # Objective principle
    if advances_objective(action, state):
        reward += 1.0 * OBJECTIVE_WEIGHT
    
    # Offensive principle
    if maintains_initiative(action, state):
        reward += 0.9 * OFFENSIVE_WEIGHT
    
    # Security principle
    if protects_assets(action, state):
        reward += 1.0 * SECURITY_WEIGHT
    
    return reward
```

#### **Operational Heuristic Rewards**
```python
def calculate_operational_reward(action, state):
    reward = 0.0
    
    # Asset protection
    for asset in critical_assets:
        if protects_asset(action, state, asset):
            reward += asset.protection_reward
    
    # SEAD compliance
    if follows_sead_sequence(action, state):
        reward += 200.0
    
    # CAP positioning
    if maintains_cap_coverage(action, state):
        reward += 50.0
    
    return reward
```

#### **Tactical Prioritization Rewards**
```python
def calculate_tactical_reward(action, state):
    reward = 0.0
    
    # Target prioritization
    target = get_target(action)
    if target:
        priority_score = get_target_priority(target)
        reward += priority_score * 10.0
    
    # Engagement rules
    if follows_engagement_rules(action, state):
        reward += 100.0
    
    return reward
```

### Observation Augmentation

#### **Doctrine Features**
- Current principle compliance scores
- Asset protection status
- Mission objective progress
- Risk assessment levels

#### **Operational Features**
- SEAD status
- CAP coverage
- Strike package coordination
- Asset health levels

#### **Tactical Features**
- Target priorities
- Engagement opportunities
- Weapon availability
- Range and energy status

### Guided Exploration

#### **Action Guidance**
- Suggest actions that comply with doctrine
- Recommend operational sequences
- Propose tactical approaches
- Guide risk management decisions

#### **Exploration Annealing**
- Start with high guidance (0.8-1.0)
- Gradually reduce guidance (0.1-0.2)
- Maintain minimum guidance (0.1)
- Use adaptive guidance based on performance

---

## Performance Metrics

### Doctrine Compliance Metrics
- **Principle Adherence**: Percentage of actions following each principle
- **Objective Progress**: Rate of progress toward mission objectives
- **Asset Protection**: Percentage of critical assets protected
- **Coordination Effectiveness**: Quality of multi-agent coordination

### Operational Effectiveness Metrics
- **SEAD Success Rate**: Percentage of successful SEAD operations
- **CAP Coverage**: Percentage of time with effective CAP
- **Strike Coordination**: Quality of strike package coordination
- **Asset Utilization**: Efficiency of asset usage

### Tactical Performance Metrics
- **Target Engagement**: Success rate of target engagements
- **Weapon Effectiveness**: Efficiency of weapon usage
- **Range Management**: Quality of range and energy management
- **Risk Management**: Effectiveness of risk mitigation

---

## Conclusion

This knowledge base provides the foundation for implementing heuristic-primed RL in the Trident Island wargame. The structured approach ensures that military doctrine, operational heuristics, and tactical prioritization are properly encoded into the RL system, leading to more effective and realistic agent behavior.

The implementation guidelines provide specific technical approaches for integrating this knowledge into the RL system through reward shaping, observation augmentation, and guided exploration.

**Next Steps**:
1. Implement the reward shaping functions
2. Create observation augmentation modules
3. Develop guided exploration mechanisms
4. Test and validate the heuristic-primed RL system
5. Integrate with the overall hierarchical RL architecture

---

*This document will be continuously updated as the Trident Island environment becomes available and more specific operational requirements are identified.*





