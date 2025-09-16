#!/usr/bin/env python3
"""
简单的GPU内存监控脚本
在视频生成过程中实时监控GPU内存使用

使用方法：
# 在一个终端运行内存监控
python scripts/tests/simple_memory_monitor.py

# 在另一个终端运行视频生成
PYTHONPATH=/root/autodl-tmp/generative-models:$PYTHONPATH \
python scripts/tests/quick_test.py --attention flash --frames 16 --decoding 3
"""

import time
import torch
import psutil
import subprocess
import signal
import sys
from datetime import datetime

class GPUMemoryMonitor:
    def __init__(self):
        self.monitoring = False
        self.max_memory = 0
        self.memory_history = []
        
    def get_gpu_memory(self):
        """获取GPU内存使用 (GB)"""
        if torch.cuda.is_available():
            return torch.cuda.memory_allocated() / 1024**3
        return 0
    
    def get_gpu_memory_nvidia_smi(self):
        """通过nvidia-smi获取GPU内存"""
        try:
            result = subprocess.run(['nvidia-smi', '--query-gpu=memory.used', '--format=csv,noheader,nounits'], 
                                  capture_output=True, text=True)
            if result.returncode == 0:
                memory_mb = float(result.stdout.strip())
                return memory_mb / 1024  # 转换为GB
        except:
            pass
        return 0
    
    def monitor_memory(self, duration=300, interval=1):
        """监控内存使用"""
        print("🔍 开始GPU内存监控...")
        print(f"⏱️  监控时长: {duration}秒, 采样间隔: {interval}秒")
        print("📊 实时内存使用:")
        print("-" * 60)
        
        start_time = time.time()
        self.monitoring = True
        self.max_memory = 0
        
        try:
            while self.monitoring and (time.time() - start_time) < duration:
                # 获取GPU内存
                gpu_memory = self.get_gpu_memory_nvidia_smi()
                
                # 记录历史
                current_time = time.time() - start_time
                self.memory_history.append((current_time, gpu_memory))
                
                # 更新最大值
                if gpu_memory > self.max_memory:
                    self.max_memory = gpu_memory
                
                # 显示当前状态
                timestamp = datetime.now().strftime("%H:%M:%S")
                print(f"[{timestamp}] GPU内存: {gpu_memory:.2f} GB (峰值: {self.max_memory:.2f} GB)")
                
                time.sleep(interval)
                
        except KeyboardInterrupt:
            print("\n⏹️  监控已停止")
        
        self.monitoring = False
        print(f"\n📊 监控总结:")
        print(f"🔥 峰值内存: {self.max_memory:.2f} GB")
        print(f"📈 监控时长: {time.time() - start_time:.1f} 秒")
        print(f"📋 采样点数: {len(self.memory_history)}")
        
        return self.max_memory, self.memory_history
    
    def stop_monitoring(self):
        """停止监控"""
        self.monitoring = False

def signal_handler(sig, frame):
    """处理Ctrl+C信号"""
    print('\n⏹️  收到停止信号，正在退出...')
    sys.exit(0)

def main():
    print("🎬 GPU内存监控工具")
    print("=" * 40)
    
    # 检查GPU
    if not torch.cuda.is_available():
        print("❌ 未检测到CUDA GPU")
        return
    
    print(f"✅ GPU: {torch.cuda.get_device_name()}")
    print(f"✅ GPU总内存: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")
    
    # 设置信号处理
    signal.signal(signal.SIGINT, signal_handler)
    
    monitor = GPUMemoryMonitor()
    
    print("\n💡 使用提示:")
    print("1. 让此窗口保持运行")
    print("2. 在另一个终端运行视频生成测试")
    print("3. 按 Ctrl+C 停止监控")
    print("\n🚀 开始监控...")
    
    # 开始监控 (5分钟)
    max_memory, history = monitor.monitor_memory(duration=300, interval=2)
    
    print(f"\n🎯 最终结果: 峰值GPU内存使用 {max_memory:.2f} GB")

if __name__ == "__main__":
    main() 