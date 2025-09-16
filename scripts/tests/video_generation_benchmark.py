#!/usr/bin/env python3
"""
视频生成注意力机制性能对比脚本

测试不同注意力机制在实际视频生成中的：
- 总生成时间
- GPU内存使用
- 峰值内存
- 生成质量（可选）

使用方法：
PYTHONPATH=/root/autodl-tmp/generative-models:$PYTHONPATH python scripts/tests/video_generation_benchmark.py
"""

import os
import sys
import time
import torch
import gc
import psutil
import subprocess
from pathlib import Path
from typing import Dict, List, Tuple
import json

# 添加项目路径
sys.path.append(os.path.realpath(os.path.join(os.path.dirname(__file__), "../../")))

def get_gpu_memory_info():
    """获取GPU内存信息"""
    if not torch.cuda.is_available():
        return 0, 0, 0
    
    device = torch.cuda.current_device()
    allocated = torch.cuda.memory_allocated(device) / 1024**3  # GB
    cached = torch.cuda.memory_reserved(device) / 1024**3     # GB
    max_allocated = torch.cuda.max_memory_allocated(device) / 1024**3  # GB
    
    return allocated, cached, max_allocated

def reset_gpu_memory():
    """重置GPU内存统计"""
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        gc.collect()

def run_video_generation(config_path: str, input_path: str, output_dir: str, 
                        num_frames: int = 14, decoding_t: int = 4) -> Dict:
    """运行单次视频生成并记录性能指标"""
    
    # 准备输出目录
    os.makedirs(output_dir, exist_ok=True)
    
    # 重置内存统计
    reset_gpu_memory()
    
    # 记录开始状态
    start_allocated, start_cached, _ = get_gpu_memory_info()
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
        
        # 记录结束状态
        end_time = time.time()
        end_allocated, end_cached, peak_allocated = get_gpu_memory_info()
        
        # 计算指标
        total_time = end_time - start_time
        memory_used = end_allocated - start_allocated
        peak_memory = peak_allocated
        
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
            "memory_used_gb": memory_used,
            "peak_memory_gb": peak_memory,
            "start_memory_gb": start_allocated,
            "end_memory_gb": end_allocated,
            "error_message": error_message,
            "stdout": result.stdout,
            "stderr": result.stderr
        }
        
    except Exception as e:
        return {
            "success": False,
            "video_generated": False,
            "total_time": 0,
            "memory_used_gb": 0,
            "peak_memory_gb": 0,
            "start_memory_gb": 0,
            "end_memory_gb": 0,
            "error_message": str(e),
            "stdout": "",
            "stderr": ""
        }

def benchmark_attention_mechanisms():
    """对比测试所有注意力机制"""
    
    # 测试配置
    test_configs = {
        "Softmax (原始)": "scripts/sampling/configs/svd_xt.yaml",
        "Flash Attention": "scripts/sampling/configs/svd_xt_flash.yaml", 
        "Temporal Attention": "scripts/sampling/configs/svd_xt_temporal.yaml",
        "MultiScale Attention": "scripts/sampling/configs/svd_xt_multiscale.yaml"
    }
    
    # 测试参数
    test_params = {
        "input_path": "input/apple.png",
        "num_frames": 14,
        "decoding_t": 4
    }
    
    # 结果存储
    results = {}
    
    print("🚀 开始视频生成注意力机制性能对比测试")
    print("=" * 60)
    
    for name, config_path in test_configs.items():
        print(f"\n🔍 测试 {name}...")
        
        # 输出目录
        safe_name = name.replace(" ", "_").replace("(", "").replace(")", "")
        output_dir = f"outputs/benchmark/{safe_name}"
        
        # 运行测试
        result = run_video_generation(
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
            print(f"   💾 内存使用: {result['memory_used_gb']:.2f} GB")
            print(f"   📊 峰值内存: {result['peak_memory_gb']:.2f} GB")
        else:
            print(f"   ❌ 生成失败")
            if result["error_message"]:
                print(f"   🔍 错误信息: {result['error_message'][:100]}...")
        
        # 等待GPU内存释放
        time.sleep(3)
        reset_gpu_memory()
    
    return results

def print_summary_table(results: Dict):
    """打印结果汇总表"""
    print("\n" + "=" * 80)
    print("📊 性能对比汇总表")
    print("=" * 80)
    
    # 表头
    header = f"{'注意力机制':<20} {'状态':<8} {'耗时(秒)':<10} {'内存(GB)':<12} {'峰值(GB)':<12}"
    print(header)
    print("-" * 80)
    
    # 数据行
    for name, result in results.items():
        status = "✅成功" if result["success"] and result["video_generated"] else "❌失败"
        time_str = f"{result['total_time']:.2f}" if result["success"] else "N/A"
        memory_str = f"{result['memory_used_gb']:.2f}" if result["success"] else "N/A"
        peak_str = f"{result['peak_memory_gb']:.2f}" if result["success"] else "N/A"
        
        row = f"{name:<20} {status:<8} {time_str:<10} {memory_str:<12} {peak_str:<12}"
        print(row)

def save_detailed_results(results: Dict, output_file: str = "benchmark_results.json"):
    """保存详细结果到JSON文件"""
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"\n💾 详细结果已保存到: {output_file}")

def analyze_results(results: Dict):
    """分析和总结结果"""
    print("\n" + "=" * 60)
    print("🔍 性能分析")
    print("=" * 60)
    
    # 筛选成功的结果
    successful_results = {name: result for name, result in results.items() 
                         if result["success"] and result["video_generated"]}
    
    if not successful_results:
        print("❌ 没有成功的测试结果可供分析")
        return
    
    # 找出最快和最慢的
    times = {name: result["total_time"] for name, result in successful_results.items()}
    fastest = min(times, key=times.get)
    slowest = max(times, key=times.get)
    
    print(f"🏆 最快: {fastest} ({times[fastest]:.2f}秒)")
    print(f"🐌 最慢: {slowest} ({times[slowest]:.2f}秒)")
    
    # 内存使用分析
    memories = {name: result["peak_memory_gb"] for name, result in successful_results.items()}
    lowest_memory = min(memories, key=memories.get)
    highest_memory = max(memories, key=memories.get)
    
    print(f"💾 最省内存: {lowest_memory} ({memories[lowest_memory]:.2f}GB)")
    print(f"🔥 最耗内存: {highest_memory} ({memories[highest_memory]:.2f}GB)")
    
    # 计算相对性能
    if len(successful_results) > 1:
        baseline = results.get("Softmax (原始)", {})
        if baseline.get("success"):
            print(f"\n📈 相对于原始Softmax的性能提升:")
            baseline_time = baseline["total_time"]
            baseline_memory = baseline["peak_memory_gb"]
            
            for name, result in successful_results.items():
                if name != "Softmax (原始)":
                    time_ratio = baseline_time / result["total_time"]
                    # 避免除零错误
                    if result["peak_memory_gb"] > 0:
                        memory_ratio = baseline_memory / result["peak_memory_gb"]
                        memory_change = "省" if memory_ratio > 1 else "耗"
                        memory_text = f"内存{memory_change}{abs(memory_ratio-1)*100:.1f}%"
                    else:
                        memory_text = "内存数据无效"
                    
                    time_change = "快" if time_ratio > 1 else "慢"
                    
                    print(f"  {name}: 速度{time_change}{abs(time_ratio-1)*100:.1f}%, {memory_text}")

def main():
    """主函数"""
    print("🎬 SVD-XT 注意力机制视频生成性能对比测试")
    print("🔧 正在检查环境...")
    
    # 检查GPU
    if not torch.cuda.is_available():
        print("❌ 未检测到CUDA GPU")
        return
        
    print(f"✅ GPU: {torch.cuda.get_device_name()}")
    print(f"✅ GPU内存: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")
    
    # 检查输入文件
    if not os.path.exists("input/apple.png"):
        print("❌ 找不到测试图片: input/apple.png")
        return
    
    print("✅ 测试图片已找到")
    
    # 运行基准测试
    results = benchmark_attention_mechanisms()
    
    # 显示结果
    print_summary_table(results)
    analyze_results(results)
    save_detailed_results(results)
    
    print("\n🎉 测试完成！")
    print("📁 生成的视频文件保存在 outputs/benchmark/ 目录中")

if __name__ == "__main__":
    main() 