#!/usr/bin/env python3
"""
集成内存监控的注意力机制性能对比脚本

通过在测试过程中启动独立的内存监控进程来获取真实的GPU内存使用情况

使用方法：
PYTHONPATH=/root/autodl-tmp/generative-models:$PYTHONPATH python scripts/tests/memory_aware_benchmark.py
"""

import os
import sys
import time
import torch
import gc
import subprocess
import threading
import signal
from pathlib import Path
from typing import Dict, List, Tuple
import json

# 添加项目路径
sys.path.append(os.path.realpath(os.path.join(os.path.dirname(__file__), "../../")))

class GPUMemoryTracker:
    def __init__(self):
        self.monitoring = False
        self.max_memory = 0
        self.baseline_memory = 0
        self.memory_history = []
        
    def get_gpu_memory_nvidia_smi(self):
        """通过nvidia-smi获取GPU内存使用 (GB)"""
        try:
            result = subprocess.run(['nvidia-smi', '--query-gpu=memory.used', '--format=csv,noheader,nounits'], 
                                  capture_output=True, text=True, timeout=5)
            if result.returncode == 0:
                memory_mb = float(result.stdout.strip())
                return memory_mb / 1024  # 转换为GB
        except:
            pass
        return 0
    
    def start_monitoring(self):
        """开始监控"""
        self.monitoring = True
        self.max_memory = 0
        self.baseline_memory = self.get_gpu_memory_nvidia_smi()
        self.memory_history = []
        
        def monitor_loop():
            while self.monitoring:
                try:
                    current_memory = self.get_gpu_memory_nvidia_smi()
                    if current_memory > self.max_memory:
                        self.max_memory = current_memory
                    self.memory_history.append(current_memory)
                    time.sleep(0.5)  # 每0.5秒采样一次
                except:
                    break
        
        self.monitor_thread = threading.Thread(target=monitor_loop, daemon=True)
        self.monitor_thread.start()
    
    def stop_monitoring(self):
        """停止监控并返回结果"""
        self.monitoring = False
        if hasattr(self, 'monitor_thread'):
            self.monitor_thread.join(timeout=1)
        
        memory_used = self.max_memory - self.baseline_memory
        return {
            'baseline_memory': self.baseline_memory,
            'peak_memory': self.max_memory,
            'memory_used': memory_used,
            'samples': len(self.memory_history)
        }

def run_video_generation_with_memory_tracking(config_path: str, input_path: str, output_dir: str, 
                                             num_frames: int = 14, decoding_t: int = 4) -> Dict:
    """运行视频生成并跟踪内存使用"""
    
    # 准备输出目录
    os.makedirs(output_dir, exist_ok=True)
    
    # 启动内存监控
    memory_tracker = GPUMemoryTracker()
    memory_tracker.start_monitoring()
    
    print(f"   🔍 基线内存: {memory_tracker.baseline_memory:.2f} GB")
    
    # 记录开始时间
    start_time = time.time()
    
    # 构建命令
    cmd = [
        "python", "scripts/sampling/simple_video_sample.py",
        "--input_path", input_path,
        "--version", "svd_xt", 
        "--config_path", config_path,
        "--output_folder", output_dir,
        "--num_frames", str(num_frames),
        "--decoding_t", str(decoding_t),
        "--verbose", "False"
    ]
    
    # 设置环境变量
    env = os.environ.copy()
    env["PYTHONPATH"] = "/root/autodl-tmp/generative-models:" + env.get("PYTHONPATH", "")
    
    try:
        # 运行视频生成
        result = subprocess.run(
            cmd, 
            capture_output=True, 
            text=True, 
            env=env,
            cwd="/root/autodl-tmp/generative-models"
        )
        
        # 记录结束时间
        end_time = time.time()
        total_time = end_time - start_time
        
        # 停止内存监控并获取结果
        memory_result = memory_tracker.stop_monitoring()
        
        # 检查是否成功
        success = result.returncode == 0
        error_message = result.stderr if not success else None
        
        # 检查输出文件
        output_files = list(Path(output_dir).glob("*.mp4"))
        video_generated = len(output_files) > 0
        
        return {
            "success": success,
            "video_generated": video_generated,
            "total_time": total_time,
            "baseline_memory_gb": memory_result['baseline_memory'],
            "peak_memory_gb": memory_result['peak_memory'],
            "memory_used_gb": memory_result['memory_used'],
            "memory_samples": memory_result['samples'],
            "error_message": error_message,
            "stdout": result.stdout[:500] if success else "",  # 限制输出长度
            "stderr": result.stderr[:500] if not success else ""
        }
        
    except Exception as e:
        # 确保停止内存监控
        memory_tracker.stop_monitoring()
        
        return {
            "success": False,
            "video_generated": False,
            "total_time": 0,
            "baseline_memory_gb": memory_tracker.baseline_memory,
            "peak_memory_gb": 0,
            "memory_used_gb": 0,
            "memory_samples": 0,
            "error_message": str(e),
            "stdout": "",
            "stderr": ""
        }

def benchmark_with_memory_tracking():
    """带内存跟踪的基准测试"""
    
    # 测试配置 - 只测试已知能工作的
    test_configs = {
        "Softmax (原始)": "scripts/sampling/configs/svd_xt.yaml",
        "Flash Attention": "scripts/sampling/configs/svd_xt_flash.yaml", 
    }
    
    # 测试参数
    test_params = {
        "input_path": "input/apple.png",
        "num_frames": 14,
        "decoding_t": 4
    }
    
    results = {}
    
    print("🎬 SVD-XT 注意力机制性能对比测试 (带内存监控)")
    print("=" * 65)
    
    # 检查GPU
    if not torch.cuda.is_available():
        print("❌ 未检测到CUDA GPU")
        return
    
    print(f"✅ GPU: {torch.cuda.get_device_name()}")
    print(f"✅ GPU内存: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")
    
    # 检查输入文件
    if not os.path.exists(test_params["input_path"]):
        print(f"❌ 找不到测试图片: {test_params['input_path']}")
        return
    
    print("✅ 测试图片已找到")
    print(f"🎬 测试参数: {test_params['num_frames']}帧, 解码批次{test_params['decoding_t']}")
    
    for name, config_path in test_configs.items():
        print(f"\n🔍 测试 {name}...")
        
        # 输出目录
        safe_name = name.replace(" ", "_").replace("(", "").replace(")", "")
        output_dir = f"outputs/memory_benchmark/{safe_name}"
        
        # 运行测试
        result = run_video_generation_with_memory_tracking(
            config_path=config_path,
            input_path=test_params["input_path"],
            output_dir=output_dir,
            num_frames=test_params["num_frames"],
            decoding_t=test_params["decoding_t"]
        )
        
        # 存储结果
        results[name] = result
        
        # 实时显示结果
        if result["success"] and result["video_generated"]:
            print(f"   ✅ 成功生成视频")
            print(f"   ⏱️  总耗时: {result['total_time']:.2f} 秒")
            print(f"   💾 基线内存: {result['baseline_memory_gb']:.2f} GB")
            print(f"   📊 峰值内存: {result['peak_memory_gb']:.2f} GB")
            print(f"   🔺 内存增量: {result['memory_used_gb']:.2f} GB")
            print(f"   📈 监控采样: {result['memory_samples']} 次")
        else:
            print(f"   ❌ 生成失败")
            if result["error_message"]:
                print(f"   🔍 错误信息: {result['error_message'][:100]}...")
        
        # 等待GPU内存释放
        print("   ⏳ 等待GPU内存释放...")
        time.sleep(5)
    
    # 显示汇总结果
    print_detailed_summary_table(results)
    
    # 保存结果
    with open("memory_benchmark_results.json", 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    
    print(f"\n💾 详细结果已保存到: memory_benchmark_results.json")
    
    return results

def print_detailed_summary_table(results: Dict):
    """打印详细的结果汇总表"""
    print("\n" + "=" * 95)
    print("📊 性能对比汇总表 (带内存监控)")
    print("=" * 95)
    
    # 表头
    header = f"{'注意力机制':<20} {'状态':<8} {'耗时(秒)':<10} {'基线(GB)':<10} {'峰值(GB)':<10} {'增量(GB)':<10}"
    print(header)
    print("-" * 95)
    
    # 数据行
    for name, result in results.items():
        status = "✅成功" if result["success"] and result["video_generated"] else "❌失败"
        time_str = f"{result['total_time']:.2f}" if result["success"] else "N/A"
        baseline_str = f"{result['baseline_memory_gb']:.2f}" if result["success"] else "N/A"
        peak_str = f"{result['peak_memory_gb']:.2f}" if result["success"] else "N/A"
        used_str = f"{result['memory_used_gb']:.2f}" if result["success"] else "N/A"
        
        row = f"{name:<20} {status:<8} {time_str:<10} {baseline_str:<10} {peak_str:<10} {used_str:<10}"
        print(row)
    
    # 性能分析
    successful_results = {name: result for name, result in results.items() 
                         if result["success"] and result["video_generated"]}
    
    if len(successful_results) > 1:
        print("\n🔍 性能分析:")
        
        # 时间对比
        times = {name: result["total_time"] for name, result in successful_results.items()}
        fastest = min(times, key=times.get)
        slowest = max(times, key=times.get)
        
        print(f"🏆 最快: {fastest} ({times[fastest]:.2f}秒)")
        print(f"🐌 最慢: {slowest} ({times[slowest]:.2f}秒)")
        
        # 内存对比
        memories = {name: result["peak_memory_gb"] for name, result in successful_results.items()}
        lowest_memory = min(memories, key=memories.get)
        highest_memory = max(memories, key=memories.get)
        
        print(f"💾 最省内存: {lowest_memory} ({memories[lowest_memory]:.2f}GB)")
        print(f"🔥 最耗内存: {highest_memory} ({memories[highest_memory]:.2f}GB)")
        
        # 相对性能计算
        if "Softmax (原始)" in successful_results:
            baseline = successful_results["Softmax (原始)"]
            baseline_time = baseline["total_time"]
            baseline_memory = baseline["peak_memory_gb"]
            
            print(f"\n📈 相对于原始Softmax的性能:")
            for name, result in successful_results.items():
                if name != "Softmax (原始)":
                    time_ratio = baseline_time / result["total_time"]
                    memory_ratio = baseline_memory / result["peak_memory_gb"] if result["peak_memory_gb"] > 0 else 0
                    
                    time_change = "快" if time_ratio > 1 else "慢"
                    memory_change = "省" if memory_ratio > 1 else "耗"
                    
                    print(f"  {name}: 速度{time_change}{abs(time_ratio-1)*100:.1f}%, "
                          f"内存{memory_change}{abs(memory_ratio-1)*100:.1f}%")

if __name__ == "__main__":
    benchmark_with_memory_tracking() 