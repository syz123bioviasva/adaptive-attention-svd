#!/usr/bin/env python3
"""
直接调用模型的注意力机制性能对比脚本
不使用subprocess，直接在当前进程中加载和运行模型，
这样可以准确测量GPU内存使用情况。

使用方法：
PYTHONPATH=/root/autodl-tmp/generative-models:$PYTHONPATH python scripts/tests/direct_benchmark.py
"""

import os
import sys
import time
import torch
import gc
from pathlib import Path
from typing import Dict
import json

# 添加项目路径
sys.path.append(os.path.realpath(os.path.join(os.path.dirname(__file__), "../../")))

def get_gpu_memory_info():
    """获取GPU内存信息 (GB)"""
    if not torch.cuda.is_available():
        return 0, 0
    
    device = torch.cuda.current_device()
    allocated = torch.cuda.memory_allocated(device) / 1024**3
    max_allocated = torch.cuda.max_memory_allocated(device) / 1024**3
    
    return allocated, max_allocated

def reset_gpu_memory():
    """重置GPU内存统计"""
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        gc.collect()

def load_model_and_test(config_path: str, attention_name: str):
    """直接加载模型并测试性能"""
    
    print(f"\n🔍 测试 {attention_name}...")
    print(f"📝 配置文件: {config_path}")
    
    # 重置内存统计
    reset_gpu_memory()
    
    # 记录基线内存
    baseline_memory, _ = get_gpu_memory_info()
    
    try:
        # 导入必要的模块
        from omegaconf import OmegaConf
        from sgm.util import instantiate_from_config
        
        # 加载配置
        start_time = time.time()
        
        config = OmegaConf.load(config_path)
        config.model.params.conditioner_config.params.emb_models[0].params.open_clip_embedding_config.params.init_device = "cuda"
        
        # 记录开始加载时的内存
        load_start_memory, _ = get_gpu_memory_info()
        
        # 实例化模型
        with torch.device("cuda"):
            model = instantiate_from_config(config.model).to("cuda").eval()
        
        # 记录模型加载后的内存
        model_loaded_memory, peak_memory = get_gpu_memory_info()
        
        load_time = time.time() - start_time
        
        # 计算内存使用
        model_size = model_loaded_memory - baseline_memory
        
        print(f"   ✅ 模型加载成功")
        print(f"   ⏱️  加载时间: {load_time:.2f} 秒")
        print(f"   💾 基线内存: {baseline_memory:.2f} GB")
        print(f"   🎯 模型大小: {model_size:.2f} GB")
        print(f"   📊 峰值内存: {peak_memory:.2f} GB")
        
        # 清理模型
        del model
        reset_gpu_memory()
        
        return {
            "success": True,
            "load_time": load_time,
            "baseline_memory": baseline_memory,
            "model_size": model_size,
            "peak_memory": peak_memory,
            "error": None
        }
        
    except Exception as e:
        print(f"   ❌ 加载失败: {str(e)}")
        reset_gpu_memory()
        
        return {
            "success": False,
            "load_time": 0,
            "baseline_memory": baseline_memory,
            "model_size": 0,
            "peak_memory": 0,
            "error": str(e)
        }

def run_direct_benchmark():
    """运行直接的模型加载基准测试"""
    
    # 测试配置
    test_configs = {
        "Softmax (原始)": "scripts/sampling/configs/svd_xt.yaml",
        "Flash Attention": "scripts/sampling/configs/svd_xt_flash.yaml",
        "Temporal Attention": "scripts/sampling/configs/svd_xt_temporal.yaml",
        "MultiScale Attention": "scripts/sampling/configs/svd_xt_multiscale.yaml"
    }
    
    results = {}
    
    print("🎬 SVD-XT 注意力机制直接模型加载测试")
    print("🔧 正在检查环境...")
    
    # 检查GPU
    if not torch.cuda.is_available():
        print("❌ 未检测到CUDA GPU")
        return
    
    print(f"✅ GPU: {torch.cuda.get_device_name()}")
    print(f"✅ GPU内存: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")
    
    print("\n🚀 开始模型加载测试")
    print("=" * 60)
    
    for name, config_path in test_configs.items():
        result = load_model_and_test(config_path, name)
        results[name] = result
        
        # 等待内存完全释放
        time.sleep(2)
    
    # 显示汇总结果
    print_summary_table(results)
    
    # 保存结果
    with open("direct_benchmark_results.json", 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    
    print(f"\n💾 详细结果已保存到: direct_benchmark_results.json")
    
    return results

def print_summary_table(results: Dict):
    """打印结果汇总表"""
    print("\n" + "=" * 90)
    print("📊 模型加载性能对比汇总表")
    print("=" * 90)
    
    # 表头
    header = f"{'注意力机制':<20} {'状态':<8} {'加载时间(秒)':<12} {'模型大小(GB)':<12} {'峰值内存(GB)':<12}"
    print(header)
    print("-" * 90)
    
    # 数据行
    for name, result in results.items():
        status = "✅成功" if result["success"] else "❌失败"
        load_time_str = f"{result['load_time']:.2f}" if result["success"] else "N/A"
        model_size_str = f"{result['model_size']:.2f}" if result["success"] else "N/A"
        peak_memory_str = f"{result['peak_memory']:.2f}" if result["success"] else "N/A"
        
        row = f"{name:<20} {status:<8} {load_time_str:<12} {model_size_str:<12} {peak_memory_str:<12}"
        print(row)
    
    # 简单分析
    successful_results = {name: result for name, result in results.items() if result["success"]}
    
    if len(successful_results) > 1:
        print("\n🔍 性能分析:")
        
        # 找最快和最慢的
        load_times = {name: result["load_time"] for name, result in successful_results.items()}
        fastest = min(load_times, key=load_times.get)
        slowest = max(load_times, key=load_times.get)
        
        print(f"🏆 加载最快: {fastest} ({load_times[fastest]:.2f}秒)")
        print(f"🐌 加载最慢: {slowest} ({load_times[slowest]:.2f}秒)")
        
        # 内存使用分析
        model_sizes = {name: result["model_size"] for name, result in successful_results.items()}
        smallest = min(model_sizes, key=model_sizes.get)
        largest = max(model_sizes, key=model_sizes.get)
        
        print(f"💾 模型最小: {smallest} ({model_sizes[smallest]:.2f}GB)")
        print(f"🔥 模型最大: {largest} ({model_sizes[largest]:.2f}GB)")

if __name__ == "__main__":
    run_direct_benchmark() 