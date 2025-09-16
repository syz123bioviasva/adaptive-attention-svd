#!/usr/bin/env python3
"""
精确的GPU内存监控基准测试

使用多种方法监控GPU内存，获得更准确的内存使用数据
"""

import os
import sys
import time
import torch
import gc
import subprocess
import threading
from pathlib import Path
from typing import Dict
import json

# 添加项目路径
sys.path.append(os.path.realpath(os.path.join(os.path.dirname(__file__), "../../")))

class PreciseGPUMemoryTracker:
    def __init__(self):
        self.monitoring = False
        self.start_nvidia_smi = 0
        self.max_nvidia_smi = 0
        self.samples = []
        
    def get_nvidia_smi_memory(self):
        """获取nvidia-smi显示的内存使用(MB)"""
        try:
            result = subprocess.run(['nvidia-smi', '--query-gpu=memory.used', '--format=csv,noheader,nounits'], 
                                  capture_output=True, text=True, timeout=3)
            if result.returncode == 0:
                return float(result.stdout.strip())
        except:
            pass
        return 0
    
    def get_torch_memory(self):
        """获取PyTorch记录的内存使用(MB)"""
        if torch.cuda.is_available():
            allocated = torch.cuda.memory_allocated() / 1024**2  # MB
            reserved = torch.cuda.memory_reserved() / 1024**2    # MB
            max_allocated = torch.cuda.max_memory_allocated() / 1024**2  # MB
            return allocated, reserved, max_allocated
        return 0, 0, 0
    
    def start_monitoring(self):
        """开始监控"""
        # 清理并重置PyTorch内存统计
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            time.sleep(1)  # 等待清理完成
        
        self.monitoring = True
        self.start_nvidia_smi = self.get_nvidia_smi_memory()
        self.max_nvidia_smi = self.start_nvidia_smi
        self.samples = []
        
        def monitor_loop():
            while self.monitoring:
                try:
                    nvidia_mem = self.get_nvidia_smi_memory()
                    torch_alloc, torch_reserved, torch_max = self.get_torch_memory()
                    
                    if nvidia_mem > self.max_nvidia_smi:
                        self.max_nvidia_smi = nvidia_mem
                    
                    sample = {
                        'time': time.time(),
                        'nvidia_smi': nvidia_mem,
                        'torch_allocated': torch_alloc,
                        'torch_reserved': torch_reserved,
                        'torch_max': torch_max
                    }
                    self.samples.append(sample)
                    
                    time.sleep(0.5)
                except:
                    break
        
        self.monitor_thread = threading.Thread(target=monitor_loop, daemon=True)
        self.monitor_thread.start()
        
        return self.start_nvidia_smi
    
    def stop_monitoring(self):
        """停止监控并返回结果"""
        self.monitoring = False
        if hasattr(self, 'monitor_thread'):
            self.monitor_thread.join(timeout=2)
        
        # 获取最终的PyTorch内存统计
        final_torch_alloc, final_torch_reserved, final_torch_max = self.get_torch_memory()
        final_nvidia_smi = self.get_nvidia_smi_memory()
        
        return {
            'start_nvidia_smi_mb': self.start_nvidia_smi,
            'max_nvidia_smi_mb': self.max_nvidia_smi,
            'final_nvidia_smi_mb': final_nvidia_smi,
            'nvidia_smi_increase_mb': self.max_nvidia_smi - self.start_nvidia_smi,
            'final_torch_allocated_mb': final_torch_alloc,
            'final_torch_reserved_mb': final_torch_reserved,
            'peak_torch_allocated_mb': final_torch_max,
            'samples_count': len(self.samples),
            'monitoring_duration': self.samples[-1]['time'] - self.samples[0]['time'] if self.samples else 0
        }

def run_single_test(attention_name: str, config_path: str, output_dir: str):
    """运行单个测试"""
    
    print(f"\n🔍 测试 {attention_name}")
    print(f"📝 配置: {config_path}")
    
    # 确保输出目录存在
    os.makedirs(output_dir, exist_ok=True)
    
    # 清理GPU内存
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        gc.collect()
        time.sleep(2)
    
    # 启动内存监控
    tracker = PreciseGPUMemoryTracker()
    baseline_memory = tracker.start_monitoring()
    
    print(f"   🔍 开始监控，基线内存: {baseline_memory:.1f} MB")
    
    # 记录开始时间
    start_time = time.time()
    
    # 构建命令
    cmd = [
        "python", "scripts/sampling/simple_video_sample.py",
        "--input_path", "input/apple.png",
        "--version", "svd_xt",
        "--config_path", config_path,
        "--output_folder", output_dir,
        "--num_frames", "14",
        "--decoding_t", "4"
    ]
    
    # 设置环境变量
    env = os.environ.copy()
    env["PYTHONPATH"] = "/root/autodl-tmp/generative-models:" + env.get("PYTHONPATH", "")
    
    try:
        # 运行视频生成
        result = subprocess.run(cmd, capture_output=True, text=True, env=env)
        
        # 记录结束时间
        end_time = time.time()
        total_time = end_time - start_time
        
        # 停止监控
        memory_stats = tracker.stop_monitoring()
        
        # 检查是否成功
        success = result.returncode == 0
        video_files = list(Path(output_dir).glob("*.mp4"))
        video_generated = len(video_files) > 0
        
        # 显示结果
        if success and video_generated:
            print(f"   ✅ 成功生成视频")
            print(f"   ⏱️  总耗时: {total_time:.2f} 秒")
            print(f"   💾 基线内存: {memory_stats['start_nvidia_smi_mb']:.1f} MB")
            print(f"   📊 峰值内存: {memory_stats['max_nvidia_smi_mb']:.1f} MB") 
            print(f"   🔺 内存增量: {memory_stats['nvidia_smi_increase_mb']:.1f} MB")
            print(f"   🧠 PyTorch峰值: {memory_stats['peak_torch_allocated_mb']:.1f} MB")
            print(f"   📈 监控采样: {memory_stats['samples_count']} 次")
        else:
            print(f"   ❌ 生成失败")
            if result.stderr:
                print(f"   🔍 错误: {result.stderr[:150]}...")
        
        return {
            'success': success,
            'video_generated': video_generated,
            'total_time': total_time,
            'memory_stats': memory_stats,
            'error': result.stderr if not success else None
        }
        
    except Exception as e:
        tracker.stop_monitoring()
        print(f"   ❌ 执行异常: {e}")
        return {
            'success': False,
            'video_generated': False,
            'total_time': 0,
            'memory_stats': {},
            'error': str(e)
        }

def main():
    """主函数"""
    print("🎬 精确GPU内存监控基准测试")
    print("=" * 50)
    
    # 检查环境
    if not torch.cuda.is_available():
        print("❌ 未检测到CUDA GPU")
        return
    
    print(f"✅ GPU: {torch.cuda.get_device_name()}")
    print(f"✅ GPU总内存: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")
    
    if not os.path.exists("input/apple.png"):
        print("❌ 找不到测试图片")
        return
    
    print("✅ 测试图片已找到")
    
    # 测试配置
    tests = [
        ("Softmax (原始)", "scripts/sampling/configs/svd_xt.yaml", "outputs/precise_test/softmax"),
        ("Flash Attention", "scripts/sampling/configs/svd_xt_flash.yaml", "outputs/precise_test/flash")
    ]
    
    results = {}
    
    for name, config, output_dir in tests:
        result = run_single_test(name, config, output_dir)
        results[name] = result
        
        # 等待GPU内存完全释放
        print("   ⏳ 等待GPU内存释放...")
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            gc.collect()
        time.sleep(3)
    
    # 打印汇总
    print("\n" + "=" * 80)
    print("📊 精确内存使用对比汇总")
    print("=" * 80)
    
    header = f"{'方法':<18} {'状态':<8} {'时间(秒)':<10} {'基线(MB)':<10} {'峰值(MB)':<10} {'增量(MB)':<10}"
    print(header)
    print("-" * 80)
    
    for name, result in results.items():
        if result['success']:
            stats = result['memory_stats']
            status = "✅成功"
            time_str = f"{result['total_time']:.1f}"
            baseline_str = f"{stats['start_nvidia_smi_mb']:.0f}"
            peak_str = f"{stats['max_nvidia_smi_mb']:.0f}"
            increase_str = f"{stats['nvidia_smi_increase_mb']:.0f}"
        else:
            status = "❌失败"
            time_str = baseline_str = peak_str = increase_str = "N/A"
        
        row = f"{name:<18} {status:<8} {time_str:<10} {baseline_str:<10} {peak_str:<10} {increase_str:<10}"
        print(row)
    
    # 性能对比
    successful = {name: result for name, result in results.items() if result['success']}
    
    if len(successful) == 2:
        softmax = successful.get("Softmax (原始)")
        flash = successful.get("Flash Attention")
        
        if softmax and flash:
            time_diff = softmax['total_time'] - flash['total_time']
            time_percent = (time_diff / softmax['total_time']) * 100
            
            memory_diff = flash['memory_stats']['nvidia_smi_increase_mb'] - softmax['memory_stats']['nvidia_smi_increase_mb']
            
            print(f"\n🔍 Flash Attention vs Softmax:")
            print(f"⏱️  时间差异: {time_diff:+.2f}秒 ({time_percent:+.1f}%)")
            print(f"💾 内存差异: {memory_diff:+.1f}MB")
            
            if time_diff > 0:
                print(f"🏆 Flash Attention 快 {time_percent:.1f}%")
            else:
                print(f"🐌 Flash Attention 慢 {abs(time_percent):.1f}%")
    
    # 保存详细结果
    with open("precise_benchmark_results.json", 'w') as f:
        json.dump(results, f, indent=2)
    
    print(f"\n💾 详细结果已保存到: precise_benchmark_results.json")

if __name__ == "__main__":
    main() 