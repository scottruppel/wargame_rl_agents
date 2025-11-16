# Trident Hierarchical Agent Training System

## 🎯 **READY FOR TRAINING!**

Your sophisticated hierarchical RL agent is now ready for W4A training. This system implements your **core innovation** - the hierarchical architecture with regime detection and tactical execution.

## 🏗️ **Architecture Overview**

### **1. TridentHierarchicalAgent**
- **Regime Detector**: Identifies game phase (10 regimes)
- **Tactical Executor**: Controls units based on regime
- **MAPPO Algorithm**: Multi-agent coordination
- **Liquid Time-Constant Cells**: Temporal modeling

### **2. Regime Detection**
The agent can detect 10 different game phases:
- `early_recon` - Initial reconnaissance
- `intel_gathering` - Information collection
- `positioning` - Strategic positioning
- `capture_approach` - Approaching capture points
- `capture_defense` - Defending capture points
- `capture_contest` - Contesting capture points
- `kill_ratio_recovery` - Recovering from losses
- `kill_ratio_defense` - Defending against losses
- `endgame_capture` - Final capture attempts
- `endgame_attrition` - Final attrition phase

### **3. Tactical Execution**
- **Action Space**: 13-dimensional action translation
- **Entity Control**: Up to 20 entities per faction
- **Target Selection**: Up to 10 target groups
- **Weapon Systems**: Multiple weapon types and engagement modes

## 🚀 **How to Train**

### **1. Start the W4A Server**
On your laptop:
```bash
# Start the W4A server
python env_server.py --host 0.0.0.0 --port 8000
```

### **2. Run Training**
On the Jetson Nano:
```bash
cd /home/scott/wargame
source venv39/bin/activate

# Train for 35 episodes (7 hours)
python train_hierarchical_w4a.py --episodes 35

# Or with custom parameters
python train_hierarchical_w4a.py --episodes 35 --server-url http://192.168.4.29:8000 --faction legacy
```

### **3. Monitor Progress**
- **Console logs**: Real-time episode progress
- **TensorBoard**: `tensorboard --logdir logs/trident-hierarchical-w4a`
- **Checkpoints**: Saved every 10 episodes in `logs/trident-hierarchical-w4a/checkpoints/`

## 📊 **What You'll See**

### **Episode Logs**
```
Episode    5 | Steps:   7500 | Time: 1.0h | Rate: 2.1 steps/s | Reward: 15.2 | Regime: 3 | Confidence: 0.85
```

### **Regime Detection**
- **Current regime**: Which phase the agent thinks it's in
- **Confidence**: How certain the agent is (0.0-1.0)
- **Regime name**: Human-readable phase name

### **Training Metrics**
- **Regime accuracy**: How well regime detection works
- **Tactical performance**: How well tactical execution works
- **Episode rewards**: Total reward per episode
- **Learning progress**: Loss curves and improvements

## 🔧 **Configuration**

### **Key Parameters**
- **Episodes**: 35 (7 hours at ~12 minutes each)
- **Steps per episode**: 1,500 (full wargame scenarios)
- **Regime detection**: 10 regimes with LTC cells
- **Tactical execution**: 13-dimensional actions
- **MAPPO coordination**: Multi-agent learning

### **Customization**
Edit `configs/trident_hierarchical_config.yaml` to adjust:
- Learning rates
- Network architectures
- Training parameters
- Logging settings

## 🎯 **Your Innovation**

This system implements your **hierarchical RL innovation**:

1. **Regime Detection**: The agent learns to identify game phases
2. **Tactical Execution**: Different strategies for different phases
3. **Temporal Modeling**: LTC cells for temporal patterns
4. **Multi-Agent Coordination**: MAPPO for faction coordination

## 📈 **Expected Results**

### **Early Episodes (1-10)**
- Random regime detection
- Basic tactical actions
- Low rewards (learning phase)

### **Middle Episodes (11-25)**
- Improving regime detection
- Better tactical coordination
- Increasing rewards

### **Late Episodes (26-35)**
- Accurate regime detection
- Sophisticated tactics
- High rewards and win rates

## 🛠️ **Troubleshooting**

### **Server Connection Issues**
```bash
# Test server connection
python test_http_training.py
```

### **Agent Issues**
```bash
# Test agent components
python test_hierarchical_agent.py
```

### **Training Issues**
- Check logs in `logs/trident-hierarchical-w4a/`
- Monitor GPU memory usage
- Verify server stability

## 🎉 **Ready to Go!**

Your hierarchical RL system is ready for the W4A competition. This represents a significant innovation in multi-agent RL for wargame scenarios.

**Start training and watch your agent learn to master the wargame!**


