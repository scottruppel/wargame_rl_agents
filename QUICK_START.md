# Quick Start Guide - Remote W4A Training System

## 🚀 Getting Started

Your remote W4A training system is now ready! Here's how to use it:

### 1. **System Status** ✅
- All components tested and working
- Dependencies installed in `venv39`
- Configuration files ready
- Training scripts functional

### 2. **Start Training** (When Server is Running)

```bash
# Activate environment
source venv39/bin/activate

# Basic training
python train_remote_w4a.py --episodes 100 --learning-rate 3e-4

# With custom settings
python train_remote_w4a.py --faction legacy --episodes 1000 --batch-size 32

# Debug mode
python train_remote_w4a.py --debug --log-level DEBUG --episodes 10
```

### 3. **Available Commands**

```bash
# See all options
python train_remote_w4a.py --help

# Dry run (test without training)
python train_remote_w4a.py --dry-run --episodes 5

# Resume from checkpoint
python train_remote_w4a.py --resume logs/checkpoints/checkpoint_episode_100.pt

# Custom configuration
python train_remote_w4a.py --config configs/remote_w4a_config.yaml
```

### 4. **Simple Agent Interface**

```python
from agent import create_agent

# Create agent
agent = create_agent(server_url="http://172.30.231.157:8000", faction="legacy")

# Use agent
actions = agent.act(observation, info)
agent.collect_experience(obs, actions, rewards, next_obs, dones, info)
agent.update()
```

### 5. **Monitoring & Logs**

- **Training logs**: `logs/w4a-remote-training/training.log`
- **TensorBoard**: `tensorboard --logdir logs/tensorboard`
- **Checkpoints**: `logs/checkpoints/`
- **Metrics**: `logs/metrics_*.json`

### 6. **System Requirements**

- **Server**: W4A server running on `http://172.30.231.157:8000`
- **Environment**: Python 3.9 with `venv39` activated
- **Hardware**: Jetson Orin Nano (optimized for this platform)

### 7. **Troubleshooting**

**If you get import errors:**
```bash
source venv39/bin/activate
pip install pyyaml torch torchvision requests psutil gymnasium tensorboard tqdm
```

**If server connection fails:**
- Check server is running on correct IP/port
- Verify network connectivity
- Check firewall settings

**If training is slow:**
- Reduce batch size: `--batch-size 32`
- Use CPU: `--device cpu`
- Enable debug mode to see bottlenecks

### 8. **Example Workflow**

```bash
# 1. Start your W4A server on laptop
# 2. On Jetson, activate environment
source venv39/bin/activate

# 3. Test connection
python example_usage.py

# 4. Start training
python train_remote_w4a.py --episodes 1000 --learning-rate 3e-4

# 5. Monitor progress
tensorboard --logdir logs/tensorboard

# 6. Resume if needed
python train_remote_w4a.py --resume logs/checkpoints/best_checkpoint_episode_500.pt
```

### 9. **Configuration Files**

- **Main config**: `configs/remote_w4a_config.yaml`
- **Jetson optimized**: Memory and compute settings tuned for Orin Nano
- **Customizable**: All hyperparameters can be adjusted

### 10. **Key Features**

- ✅ **Multi-agent support** (legacy/dynasty factions)
- ✅ **PPO algorithm** with policy and value networks
- ✅ **Jetson optimized** for Orin Nano
- ✅ **Comprehensive logging** (TensorBoard, files, console)
- ✅ **Checkpointing** (automatic save/load)
- ✅ **Error recovery** (connection retries, graceful failures)
- ✅ **Monitoring** (GPU, memory, performance)

---

## 🎯 Ready to Train!

Your system is fully configured and tested. When your W4A server is running, simply execute:

```bash
source venv39/bin/activate
python train_remote_w4a.py --episodes 100 --learning-rate 3e-4
```

The system will automatically:
- Connect to your W4A server
- Create appropriate agents for your faction
- Begin training with full monitoring
- Save checkpoints and logs
- Handle errors gracefully

**Happy training!** 🚀


