# Regime-Aware Risk-Sensitive Critic for MAPPO

## Mathematical Foundation

### 1. Standard Value Function (Risk-Neutral)

In traditional reinforcement learning, the value function estimates expected discounted returns:

```
V(s) = E[G_t | s_t = s]
     = E[∑_{k=0}^∞ γ^k r_{t+k} | s_t = s]
```

Where:
- `s` = state
- `G_t` = discounted return from time t
- `γ` ∈ [0,1] = discount factor
- `r_t` = reward at time t
- `E[·]` = expectation operator

**Problem**: This only captures the **mean** of the return distribution. It treats these two scenarios identically:

- **Scenario A**: Guaranteed reward of +50
- **Scenario B**: 50% chance of +100, 50% chance of 0

Both have `E[G] = 50`, but **Scenario A has zero risk** while **Scenario B is highly uncertain**.

### 2. Risk-Sensitive Value Function

We extend the value function to incorporate risk:

```
V_ρ(s) = E[G_t | s] - ρ · Risk(G_t | s)
```

Where:
- `ρ` ≥ 0 = risk aversion parameter
  - `ρ = 0` → risk-neutral (standard RL)
  - `ρ → ∞` → maximally risk-averse
- `Risk(G_t | s)` = risk measure (e.g., variance, CVaR)

**Financial Analogy**: This is equivalent to the **Sharpe Ratio** in portfolio theory:

```
Sharpe Ratio = (E[Return] - Risk_Free_Rate) / σ[Return]

Risk-Adjusted Value = E[Return] - λ · σ[Return]
```

### 3. Risk Measures

We consider two primary risk measures:

#### Option A: Variance-Based Risk

```
Risk(G_t | s) = Var(G_t | s) = E[(G_t - E[G_t])^2 | s]
```

**Pros**: 
- Symmetric penalty for upside and downside
- Computationally simple
- Well-studied in portfolio theory

**Cons**: 
- Penalizes positive surprises equally

#### Option B: Conditional Value at Risk (CVaR)

```
CVaR_α(G_t | s) = E[G_t | G_t ≤ VaR_α(G_t)]
```

Where `VaR_α` is the α-quantile of the return distribution.

**Pros**: 
- Focuses on downside risk only
- Used in financial risk management
- Aligns with "worst-case" planning in warfare

**Cons**: 
- Requires distributional estimates

**Recommended for wargaming**: CVaR (Option B) because warfare focuses on **avoiding catastrophic outcomes**.

### 4. Regime-Dependent Risk Aversion

The key innovation: **risk aversion varies by tactical regime**.

```
V(s, z) = E[G_t | s, z] - ρ(z) · CVaR_α(G_t | s, z)
```

Where:
- `z` ∈ Z = regime (detected by your Liquid Neural Network)
- `ρ(z)` = regime-specific risk aversion parameter
- `CVaR_α(G_t | s, z)` = conditional value at risk given state and regime

**Intuition**: Different tactical situations require different risk profiles:
- **Early reconnaissance** (`z = early_recon`): Low risk aversion, gather information
- **Capture contest** (`z = capture_contest`): High risk aversion, protect high-value assets
- **Endgame** (`z = endgame_capture`): Moderate risk aversion, calculated risks needed to win

### 5. Distributional Value Estimation

To compute CVaR, we estimate the **full distribution** of returns using quantile regression:

```
Q_θ(s, τ) = τ-quantile of return distribution from state s
```

Where:
- `θ` = neural network parameters
- `τ` ∈ [0, 1] = quantile level
- `Q_θ(s, τ)` ≈ value such that P(G_t ≤ Q_θ(s, τ) | s) = τ

The network outputs `K` quantiles: `{Q_θ(s, τ_1), ..., Q_θ(s, τ_K)}`

For `K = 51` quantiles: `τ_i = {0.02, 0.04, ..., 1.00}`

**CVaR Calculation**:
```
CVaR_α(s) = (1/α) ∫_0^α Q_θ(s, τ) dτ
          ≈ (1/|I_α|) ∑_{i ∈ I_α} Q_θ(s, τ_i)
```

Where `I_α = {i : τ_i ≤ α}` (e.g., for α = 0.2, use worst 20% of quantiles)

**Expected Value**:
```
E[G_t | s] ≈ (1/K) ∑_{i=1}^K Q_θ(s, τ_i)
```

### 6. Quantile Huber Loss

To train the distributional critic, we use **quantile regression loss**:

```
L_QR(θ) = E_s,g [ ∑_{i=1}^K ρ_τi(g - Q_θ(s, τ_i)) ]
```

Where:
- `g` = actual observed return (target)
- `ρ_τ(u)` = quantile Huber loss:

```
ρ_τ(u) = |τ - 𝟙{u < 0}| · L_δ(u)

L_δ(u) = { 0.5 u^2           if |u| ≤ δ
         { δ(|u| - 0.5δ)     otherwise
```

The term `|τ - 𝟙{u < 0}|` provides **asymmetric weighting**:
- Overestimation (u > 0) penalized by τ
- Underestimation (u < 0) penalized by (1 - τ)

This ensures the network learns the correct quantile, not just the mean.

---

## Connection to MAPPO

### 1. Standard MAPPO Architecture

Your current MAPPO implementation has:

```
Actor (Decentralized):
  π_θ(a_i | o_i, z) → action distribution for unit i

Critic (Centralized):
  V_φ(s) → scalar value estimate
  
  where s = global state = aggregate(o_1, ..., o_n, unit_types)
```

**Training**:
1. Collect trajectories: `{(o_t, a_t, r_t, o_{t+1})}`
2. Compute advantages using GAE (Generalized Advantage Estimation):

```
A_t = ∑_{k=0}^∞ (γλ)^k δ_{t+k}

where δ_t = r_t + γ V(s_{t+1}) - V(s_t)  (TD error)
```

3. Update actor using PPO objective:

```
L_actor = E[ min(ratio_t · A_t, clip(ratio_t, 1-ε, 1+ε) · A_t) ]

where ratio_t = π_θ(a_t | o_t) / π_θ_old(a_t | o_t)
```

4. Update critic using MSE:

```
L_critic = E[ (V_φ(s_t) - G_t)^2 ]

where G_t = ∑_{k=0}^T γ^k r_{t+k}  (actual return)
```

### 2. Risk-Aware MAPPO Extension

We modify only the **critic** to incorporate risk:

```
Actor (Unchanged):
  π_θ(a_i | o_i, z) → action distribution for unit i

Distributional Critic (New):
  Q_φ(s, z, τ) → quantile estimates of return distribution
  
  Risk-Adjusted Value:
  V_ρ(s, z) = E[G | s, z] - ρ(z) · CVaR_α(G | s, z)
            = mean(Q_φ(s,z,·)) - ρ(z) · mean(Q_φ(s,z,τ≤α))
```

**Key Innovation**: The critic provides **two signals**:

1. **Expected value** `E[G | s, z]` → standard value estimate
2. **Risk estimate** `CVaR_α(G | s, z)` → downside risk

### 3. Modified Training Algorithm

**Step 1: Collect Trajectories**

Same as standard MAPPO, but store regime information:

```
τ = {(o_t, a_t, r_t, o_{t+1}, z_t)}  where z_t = regime at time t
```

**Step 2: Compute Risk-Adjusted Advantages**

```python
for t in trajectory:
    # Get quantile estimates
    quantiles_t = Q_φ(s_t, z_t, τ_1:K)
    quantiles_{t+1} = Q_φ(s_{t+1}, z_{t+1}, τ_1:K)
    
    # Compute expected values
    V_t = mean(quantiles_t)
    V_{t+1} = mean(quantiles_{t+1})
    
    # Compute risk estimates (CVaR)
    risk_t = mean(quantiles_t[τ ≤ α])
    risk_{t+1} = mean(quantiles_{t+1}[τ ≤ α])
    
    # Risk-adjusted values
    V_ρ,t = V_t - ρ(z_t) · (V_t - risk_t)
    V_ρ,{t+1} = V_{t+1} - ρ(z_{t+1}) · (V_{t+1} - risk_{t+1})
    
    # TD error with risk adjustment
    δ_t = r_t + γ V_ρ,{t+1} - V_ρ,t
    
    # GAE advantage (unchanged)
    A_t = ∑_{k=0}^∞ (γλ)^k δ_{t+k}
```

**Step 3: Update Actor (Unchanged)**

```
L_actor = E[ min(ratio_t · A_t, clip(ratio_t, 1-ε, 1+ε) · A_t) ]
```

The actor receives **risk-adjusted advantages**, but the PPO update is identical.

**Step 4: Update Critic (Distributional)**

```
L_critic = E_s,z,g [ ∑_{i=1}^K ρ_τi(g - Q_φ(s, z, τ_i)) ]

where g = actual observed return from state s
```

---

## Application to Trident Island Wargame

### 1. Regime Definitions and Risk Profiles

Based on your 10-regime system:

| Regime | Risk Profile | ρ(z) | Rationale |
|--------|-------------|------|-----------|
| **early_recon** | Low Risk | 0.1 | Exploration phase, low stakes |
| **intel_gathering** | Low-Moderate | 0.2 | Information gathering, some enemy contact |
| **positioning** | Moderate | 0.3 | Maneuvering, moderate coordination |
| **capture_approach** | Moderate-High | 0.5 | Approaching objective, garrison exposed |
| **capture_defense** | High | 0.7 | **CRITICAL**: Protecting garrison on island |
| **capture_contest** | Very High | 0.8 | **CRITICAL**: AWACS + garrison both vulnerable |
| **kill_ratio_recovery** | Moderate | 0.4 | Behind on kills, must take risks |
| **kill_ratio_defense** | High | 0.7 | Ahead on kills, preserve advantage |
| **endgame_capture** | Moderate | 0.5 | Must win via capture, calculated risks |
| **endgame_attrition** | Very High | 0.9 | Preserve units, avoid catastrophic loss |

### 2. Critical Wargame Scenarios

#### Scenario A: AWACS Protection

**Situation**: 
- Regime: `capture_contest`
- AWACS forward for targeting data
- Enemy stealth fighters detected nearby

**Standard Critic**:
```
Option 1: Keep AWACS forward
  E[G] = 0.6 * 100 + 0.4 * (-100) = +20

Option 2: Pull AWACS back
  E[G] = 0.4 * 100 + 0.6 * 0 = +16

→ Choose Option 1 (higher expected value)
```

**Risk-Aware Critic** (ρ = 0.8 for `capture_contest`):
```
Option 1: Keep AWACS forward
  E[G] = +20
  CVaR_0.2 = -100 (worst 20% outcome)
  V_ρ = 20 - 0.8 * (20 - (-100)) = 20 - 96 = -76

Option 2: Pull AWACS back  
  E[G] = +16
  CVaR_0.2 = 0 (worst 20% outcome)
  V_ρ = 16 - 0.8 * (16 - 0) = 16 - 12.8 = +3.2

→ Choose Option 2 (better risk-adjusted value)
```

**Result**: Agent learns to **protect AWACS** in high-stakes regimes.

#### Scenario B: Capture Timing

**Situation**:
- Regime: `capture_approach`
- Garrison ready to land on island
- Enemy fighters still active

**Standard Critic**:
```
Option 1: Land garrison now
  E[G] = 0.5 * 100 + 0.5 * (-100) = 0

Option 2: Wait for air superiority
  E[G] = 0.7 * 100 + 0.3 * (-50) = +55

→ Choose Option 2 (higher expected value) ✓
```

**Risk-Aware Critic** (ρ = 0.5 for `capture_approach`):
```
Option 1: Land garrison now
  E[G] = 0
  CVaR_0.2 = -100
  V_ρ = 0 - 0.5 * (0 - (-100)) = -50

Option 2: Wait for air superiority
  E[G] = +55
  CVaR_0.2 = -50
  V_ρ = 55 - 0.5 * (55 - (-50)) = 55 - 52.5 = +2.5

→ Choose Option 2 (even stronger preference)
```

**Result**: Risk awareness **amplifies** the correct decision, making learning faster and more robust.

#### Scenario C: Engagement Decisions

**Situation**:
- Regime: `kill_ratio_defense` (ahead on kills)
- Opportunity to engage enemy bomber
- Risk of losing friendly fighter

**Standard Critic**:
```
Option 1: Engage bomber
  E[G] = 0.7 * 30 + 0.3 * (-20) = +15

Option 2: Disengage, preserve forces
  E[G] = 1.0 * 10 = +10

→ Choose Option 1 (higher expected value)
```

**Risk-Aware Critic** (ρ = 0.7 for `kill_ratio_defense`):
```
Option 1: Engage bomber
  E[G] = +15
  CVaR_0.2 = -20
  V_ρ = 15 - 0.7 * (15 - (-20)) = 15 - 24.5 = -9.5

Option 2: Disengage, preserve forces
  E[G] = +10  
  CVaR_0.2 = +10 (no risk)
  V_ρ = 10 - 0.7 * (10 - 10) = +10

→ Choose Option 2 (preserve advantage)
```

**Result**: When ahead, agent learns **conservative play** to protect lead.

### 3. Regime Transitions and Risk Adaptation

The regime detector enables **dynamic risk adjustment** within a single episode:

```
Episode Timeline:

t=0-50:   early_recon (ρ=0.1)
          → Aggressive exploration, gather intel

t=50-120: intel_gathering (ρ=0.2)  
          → AWACS forward, map enemy positions

t=120-180: capture_approach (ρ=0.5)
           → Move garrison toward island
           → Increased caution

t=180-250: capture_contest (ρ=0.8)
           → CRITICAL PHASE
           → Protect garrison + AWACS
           → Very risk-averse

t=250-300: endgame_capture (ρ=0.5) OR endgame_attrition (ρ=0.9)
           → If can still capture: moderate risk (ρ=0.5)
           → If must preserve: very high risk aversion (ρ=0.9)
```

This creates **strategic depth**: the agent learns different behaviors for each phase, automatically adjusting risk tolerance.

### 4. Competitive Advantage

Most MAPPO implementations use **risk-neutral** value functions. Your regime-aware risk-sensitive critic provides:

1. **Better AWACS survival**: High-value assets protected in critical regimes
2. **Smarter capture timing**: Won't rush garrison into danger
3. **Force preservation**: When ahead, plays conservatively to protect lead
4. **Calculated aggression**: When behind, takes appropriate risks

**Expected outcome**: Higher win rate through:
- Fewer catastrophic losses (AWACS/garrison deaths)
- Better tactical patience (wait for advantageous engagements)
- Adaptive strategy (aggressive when needed, conservative when ahead)

---

## Implementation Checklist

### Phase 1: Replace Scalar Critic with Distributional Critic

```python
# In tactical_executor.py
class DistributionalCentralizedCritic(nn.Module):
    def __init__(self, global_state_dim, num_quantiles=51):
        # ... network that outputs num_quantiles values
    
    def get_risk_adjusted_value(self, global_state, regime_name, risk_aversion):
        quantiles = self.forward(global_state)
        expected_value = quantiles.mean(dim=-1)
        cvar = quantiles[:, :int(num_quantiles*0.2)].mean(dim=-1)
        return expected_value - risk_aversion * (expected_value - cvar)
```

### Phase 2: Define Regime Risk Profiles

```python
# In tactical_executor.py or config
REGIME_RISK_AVERSION = {
    'early_recon': 0.1,
    'intel_gathering': 0.2,
    'positioning': 0.3,
    'capture_approach': 0.5,
    'capture_defense': 0.7,
    'capture_contest': 0.8,
    'kill_ratio_recovery': 0.4,
    'kill_ratio_defense': 0.7,
    'endgame_capture': 0.5,
    'endgame_attrition': 0.9
}
```

### Phase 3: Modify GAE to Use Risk-Adjusted Values

```python
# In mappo_algorithm.py
def _calculate_gae(self, rewards, values, risk_adjusted_values, gamma, gae_lambda):
    # Use risk_adjusted_values for TD errors
    for t in range(len(rewards)):
        delta = reward + gamma * risk_adjusted_values[t+1] - risk_adjusted_values[t]
        advantage += (gamma * gae_lambda) ** k * delta
```

### Phase 4: Train with Quantile Loss

```python
# In tactical_trainer.py
def _train_critic(self, batch):
    # Get quantile predictions
    quantiles = self.critic(global_states)
    
    # Compute quantile Huber loss
    loss = self.critic.quantile_huber_loss(quantiles, target_returns)
    
    loss.backward()
    optimizer.step()
```

### Phase 5: Log Risk Metrics

```python
# Track regime-specific risk awareness
metrics = {
    'expected_value_by_regime': {...},
    'cvar_by_regime': {...},
    'risk_adjusted_value_by_regime': {...},
    'quantile_calibration': {...}  # How well quantiles match actual distribution
}
```

---

## Expected Performance Improvements

### Quantitative Metrics

- **AWACS Survival Rate**: +15-25% (fewer reckless forward deployments)
- **Garrison Loss Rate**: -20-30% (better capture timing)
- **Win Rate (when ahead)**: +10-15% (conservative play preserves lead)
- **Win Rate (when behind)**: +5-10% (calculated aggression when needed)

### Qualitative Behaviors

- **Phase-appropriate tactics**: Conservative in `capture_contest`, aggressive in `kill_ratio_recovery`
- **Asset valuation**: Implicitly learns AWACS >> fighters >> garrison
- **Robustness**: Less susceptible to adversarial exploitation of risk-seeking behavior

---

## References

### Theoretical Foundations

1. **Risk-Sensitive RL**: 
   - Mihatsch & Neuneier (2002). "Risk-Sensitive Reinforcement Learning"
   - Borkar & Meyn (2002). "Risk-Sensitive Optimal Control"

2. **Distributional RL**:
   - Bellemare et al. (2017). "A Distributional Perspective on Reinforcement Learning" (C51)
   - Dabney et al. (2018). "Distributional Reinforcement Learning with Quantile Regression" (QR-DQN)

3. **CVaR Optimization**:
   - Rockafellar & Uryasev (2000). "Optimization of Conditional Value-at-Risk"
   - Chow et al. (2015). "Risk-Sensitive and Robust Decision-Making"

4. **Multi-Agent Extensions**:
   - Yu et al. (2022). "The Surprising Effectiveness of PPO in Cooperative Multi-Agent Games"
   - Rashid et al. (2020). "Weighted QMIX: Expanding Monotonic Value Function Factorisation"

### Financial Theory Connection

5. **Modern Portfolio Theory**:
   - Markowitz (1952). "Portfolio Selection" (mean-variance optimization)
   - Sharpe (1964). "Capital Asset Pricing Model" (risk-adjusted returns)

6. **Risk Management**:
   - Artzner et al. (1999). "Coherent Measures of Risk"
   - Acerbi & Tasche (2002). "Expected Shortfall: A Natural Coherent Alternative to Value at Risk"
