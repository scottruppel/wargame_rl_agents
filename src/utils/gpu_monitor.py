"""
GPU Monitoring Utility

This module provides GPU monitoring capabilities specifically optimized
for Jetson Orin Nano and other NVIDIA GPUs.

Author: Trident Island RL Team
Version: 1.0
Status: Phase 0 - Generic Infrastructure
"""

import subprocess
import time
import threading
from typing import Dict, List, Optional, Callable
import logging


class GPUMonitor:
    """
    GPU monitoring utility for Jetson Orin Nano and other NVIDIA GPUs.
    
    Provides real-time monitoring of:
    - GPU utilization
    - Memory usage
    - Temperature
    - Power consumption
    - Clock speeds
    """
    
    def __init__(self, gpu_id: int = 0, update_interval: float = 1.0):
        """
        Initialize GPU monitor.
        
        Args:
            gpu_id: GPU device ID to monitor
            update_interval: Update interval in seconds
        """
        self.gpu_id = gpu_id
        self.update_interval = update_interval
        self.monitoring = False
        self.monitor_thread = None
        self.callbacks = []
        self.logger = logging.getLogger(__name__)
        
        # Check if tegrastats is available
        self._check_tegrastats()
    
    def _check_tegrastats(self) -> bool:
        """
        Check if tegrastats is available (Jetson Orin Nano).
        
        Returns:
            available: Whether tegrastats is available
        """
        try:
            subprocess.run(['tegrastats', '--version'], 
                         capture_output=True, check=True, timeout=5)
            return True
        except (subprocess.CalledProcessError, FileNotFoundError, subprocess.TimeoutExpired):
            self.logger.warning("tegrastats not available. GPU monitoring disabled.")
            return False
    
    def get_gpu_info(self) -> Dict[str, any]:
        """
        Get current GPU information using tegrastats (Jetson Orin Nano).
        
        Returns:
            gpu_info: Dictionary containing GPU metrics
        """
        try:
            # Get tegrastats output with timeout
            result = subprocess.run([
                'timeout', '2', 'tegrastats', '--interval', '1000'
            ], capture_output=True, text=True, timeout=5)
            
            # timeout returns exit code 124, but we still get output
            if result.returncode not in [0, 124]:
                raise subprocess.CalledProcessError(result.returncode, 'tegrastats')
            
            # Parse tegrastats output
            # Format: RAM 4053/7620MB (lfb 3x4MB) SWAP 5/3810MB (cached 0MB) CPU [38%@1344,37%@1344,60%@1344,37%@1344,21%@729,26%@729] GR3D_FREQ 71% cpu@52.093C soc2@51.781C soc0@51.781C gpu@52.25C tj@52.656C soc1@52.656C VDD_IN 6802mW/6802mW VDD_CPU_GPU_CV 1697mW/1697mW VDD_SOC 1740mW/1740mW
            line = result.stdout.strip().split('\n')[0]
            parts = line.split()
            
            gpu_stats = {
                'gpu_id': self.gpu_id,
                'name': 'Jetson Orin Nano GPU',
                'gpu_utilization_percent': 0.0,
                'gpu_temperature_c': 0.0,
                'memory_used_mb': 0,
                'memory_total_mb': 0,
                'memory_free_mb': 0,
                'power_draw_w': 0.0
            }
            
            # Parse each part of the output
            for i, part in enumerate(parts):
                if 'RAM' in part and i + 1 < len(parts):
                    # RAM 4053/7620MB format
                    ram_part = parts[i + 1]
                    if '/' in ram_part:
                        used_total = ram_part.replace('MB', '').split('/')
                        if len(used_total) == 2:
                            gpu_stats['memory_used_mb'] = int(used_total[0])
                            gpu_stats['memory_total_mb'] = int(used_total[1])
                            gpu_stats['memory_free_mb'] = gpu_stats['memory_total_mb'] - gpu_stats['memory_used_mb']
                
                elif 'GR3D_FREQ' in part:
                    # GR3D_FREQ 71% format (space between GR3D_FREQ and percentage)
                    if i + 1 < len(parts):
                        freq = parts[i + 1].replace('%', '')
                        gpu_stats['gpu_utilization_percent'] = float(freq)
                
                elif 'gpu@' in part.lower():
                    # gpu@52.25C format
                    temp = part.split('@')[1].replace('C', '')
                    gpu_stats['gpu_temperature_c'] = float(temp)
                
                elif 'VDD_CPU_GPU_CV' in part and i + 1 < len(parts):
                    # VDD_CPU_GPU_CV 1697mW/1697mW format
                    power_part = parts[i + 1].replace('mW', '').split('/')[0]
                    gpu_stats['power_draw_w'] = float(power_part) / 1000.0  # Convert mW to W
            
            return gpu_stats
            
        except (subprocess.CalledProcessError, ValueError, IndexError, subprocess.TimeoutExpired) as e:
            self.logger.error(f"Failed to get GPU info from tegrastats: {e}")
            return {}
    
    def get_memory_info(self) -> Dict[str, int]:
        """
        Get detailed memory information using tegrastats.
        
        Returns:
            memory_info: Dictionary containing memory metrics
        """
        gpu_info = self.get_gpu_info()
        if not gpu_info:
            return {}
        
        return {
            'total_mb': gpu_info.get('memory_total_mb', 0),
            'used_mb': gpu_info.get('memory_used_mb', 0),
            'free_mb': gpu_info.get('memory_free_mb', 0),
            'reserved_mb': 0  # Not available in tegrastats
        }
    
    def get_processes(self) -> List[Dict[str, any]]:
        """
        Get list of processes using GPU.
        Note: tegrastats doesn't provide process information.
        
        Returns:
            processes: List of process information (empty for tegrastats)
        """
        # tegrastats doesn't provide process information
        return []
    
    def start_monitoring(self) -> None:
        """Start continuous GPU monitoring."""
        if self.monitoring:
            return
        
        self.monitoring = True
        self.monitor_thread = threading.Thread(target=self._monitor_loop)
        self.monitor_thread.daemon = True
        self.monitor_thread.start()
        self.logger.info("GPU monitoring started")
    
    def stop_monitoring(self) -> None:
        """Stop continuous GPU monitoring."""
        self.monitoring = False
        if self.monitor_thread:
            self.monitor_thread.join()
        self.logger.info("GPU monitoring stopped")
    
    def _monitor_loop(self) -> None:
        """Main monitoring loop."""
        while self.monitoring:
            try:
                gpu_info = self.get_gpu_info()
                if gpu_info:
                    # Call all registered callbacks
                    for callback in self.callbacks:
                        try:
                            callback(gpu_info)
                        except Exception as e:
                            self.logger.error(f"Callback error: {e}")
                
                time.sleep(self.update_interval)
            except Exception as e:
                self.logger.error(f"Monitoring error: {e}")
                time.sleep(self.update_interval)
    
    def add_callback(self, callback: Callable[[Dict[str, any]], None]) -> None:
        """
        Add callback function for GPU updates.
        
        Args:
            callback: Function to call with GPU info
        """
        self.callbacks.append(callback)
    
    def remove_callback(self, callback: Callable[[Dict[str, any]], None]) -> None:
        """
        Remove callback function.
        
        Args:
            callback: Function to remove
        """
        if callback in self.callbacks:
            self.callbacks.remove(callback)
    
    def get_utilization_history(self, duration: int = 60) -> List[Dict[str, any]]:
        """
        Get GPU utilization history.
        
        Args:
            duration: Duration in seconds to look back
        
        Returns:
            history: List of historical GPU metrics
        """
        # This would require storing historical data
        # For now, return current info
        return [self.get_gpu_info()]
    
    def check_thermal_throttling(self) -> bool:
        """
        Check if GPU is thermal throttling.
        
        Returns:
            is_throttling: Whether GPU is thermal throttling
        """
        gpu_info = self.get_gpu_info()
        if not gpu_info:
            return False
        
        # Check temperature threshold (adjust for Jetson Orin Nano)
        temp_threshold = 80  # Celsius
        return gpu_info.get('temperature_c', 0) > temp_threshold
    
    def get_power_efficiency(self) -> float:
        """
        Calculate power efficiency (utilization per watt).
        
        Returns:
            efficiency: Power efficiency metric
        """
        gpu_info = self.get_gpu_info()
        if not gpu_info:
            return 0.0
        
        utilization = gpu_info.get('gpu_utilization_percent', 0)
        power_draw = gpu_info.get('power_draw_w', 1.0)
        
        if power_draw > 0:
            return utilization / power_draw
        return 0.0
    
    def log_gpu_status(self) -> None:
        """Log current GPU status."""
        gpu_info = self.get_gpu_info()
        if gpu_info:
            self.logger.info(f"GPU {self.gpu_id}: {gpu_info['gpu_utilization_percent']}% util, "
                           f"{gpu_info['memory_used_mb']}/{gpu_info['memory_total_mb']} MB, "
                           f"{gpu_info['gpu_temperature_c']}°C, {gpu_info['power_draw_w']}W")


class GPUProfiler:
    """
    GPU profiling utility for performance analysis.
    """
    
    def __init__(self, gpu_id: int = 0):
        """
        Initialize GPU profiler.
        
        Args:
            gpu_id: GPU device ID to profile
        """
        self.gpu_id = gpu_id
        self.profiling = False
        self.profile_data = []
        self.logger = logging.getLogger(__name__)
    
    def start_profiling(self) -> None:
        """Start GPU profiling."""
        self.profiling = True
        self.profile_data.clear()
        self.logger.info("GPU profiling started")
    
    def stop_profiling(self) -> None:
        """Stop GPU profiling."""
        self.profiling = False
        self.logger.info("GPU profiling stopped")
    
    def get_profile_summary(self) -> Dict[str, float]:
        """
        Get profiling summary statistics.
        
        Returns:
            summary: Dictionary containing profile statistics
        """
        if not self.profile_data:
            return {}
        
        utilizations = [data['gpu_utilization_percent'] for data in self.profile_data]
        temperatures = [data['temperature_c'] for data in self.profile_data]
        power_draws = [data['power_draw_w'] for data in self.profile_data]
        
        return {
            'avg_utilization': sum(utilizations) / len(utilizations),
            'max_utilization': max(utilizations),
            'avg_temperature': sum(temperatures) / len(temperatures),
            'max_temperature': max(temperatures),
            'avg_power_draw': sum(power_draws) / len(power_draws),
            'max_power_draw': max(power_draws)
        }
