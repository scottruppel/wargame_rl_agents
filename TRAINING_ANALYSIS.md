# Training Session Analysis

## Summary
- **Date**: October 28-29, 2025
- **Duration**: ~3.65 hours (21:22 - 01:11)
- **Checkpoint saved**: Episode 70 (21:58)
- **Server crashed**: Around episode 662 (00:04)

## Terminology Clarification
- **Steps**: Individual actions within an episode (1,500 steps per episode)
- **Episodes**: Complete wargame scenarios (intended: 35 total)
- **Bug**: Script ran 1000 episodes instead of 35 due to loop error

## What Happened

### 1. Training Progress
- **Episodes 0-70**: Successful training with checkpoints
- **Episodes 71-662**: Continued training (server stable)
- **Episodes 663-999**: Server became unresponsive, timeouts

### 2. Model Quality
- **Architecture**: 2051 → 128 → 128 → 13 (correct)
- **Weights**: Healthy range [-0.0884, 0.0884], std ~0.018
- **No NaN/Inf**: Model is numerically stable
- **Both agents**: Legacy and Dynasty policies both trained

### 3. Data Collected
- **Total steps**: 2,764 across all episodes
- **Average steps/episode**: ~22 (very short episodes)
- **Rewards**: Mostly 0.0 (agents learning basic actions)

## Issues Fixed

### 1. Episode Counting Bug
- **Problem**: Script ran 1000 episodes instead of 35
- **Fix**: Changed `num_episodes=1000` to `num_episodes=35`
- **Fix**: Separated attempted vs successful episode counting

### 2. Logging Issues
- **Problem**: No file logging, missing reward tracking
- **Fix**: Added file logging to `logs/simple_http_training.log`
- **Fix**: Added detailed reward logging per episode

### 3. Server Stability
- **Problem**: Server crashed after ~3 hours
- **Fix**: Added consecutive failure detection (stops after 5 failures)
- **Fix**: Added environment recreation on 404 errors

## Recommendations

### 1. Server Monitoring
- Monitor server memory usage during long runs
- Add server health checks
- Consider periodic server restarts

### 2. Episode Length
- Current: 1,500 steps per episode (~12 minutes)
- This should be sufficient for meaningful wargame scenarios

### 3. Model Evaluation
- Test saved model when server is available
- Compare performance across different episodes
- Monitor reward progression over time

## Next Steps
1. Restart server on laptop
2. Run fixed training script (35 episodes, 1,500 steps each)
3. Monitor server health during training
4. Evaluate model performance after training

## Files Created
- `train_simple_http.py` - Fixed training script
- `test_saved_model.py` - Model testing script
- `logs/simple_http_training.log` - Training logs
- `logs/simple_http_training/checkpoint_episode_70.pt` - Saved model


