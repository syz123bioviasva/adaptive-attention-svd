import torch
import time
from sgm.modules.video_attention import VideoTransformerBlock

def test_attention_performance(dim=512, n_heads=8, d_head=64, timesteps=8, batch_size=4):
    # 设置测试参数
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    sequence_length = 2048  # 降低序列长度以避免内存不足
    input_shape = (batch_size * timesteps, sequence_length, dim)
    x = torch.randn(input_shape).to(device)
    context = torch.randn(batch_size * sequence_length, timesteps, dim).to(device)  # 调整 context 的形状以匹配 VideoTransformerBlock 内部重塑逻辑
    
    # 测试不同注意力模式
    attn_modes = ["softmax", "performer", "linformer"]
    results = {}
    
    for mode in attn_modes:
        print(f"Attention Mode: {mode}")
        model = VideoTransformerBlock(dim=dim, n_heads=n_heads, d_head=d_head, dropout=0.0, attn_mode=mode).to(device)
        
        # 记录初始内存使用量
        torch.cuda.empty_cache()
        initial_memory = torch.cuda.memory_allocated(device) / 1024**2  # 转换为 MB
        
        # 运行多次迭代以获取平均时间
        num_iterations = 100
        start_time = time.time()
        for _ in range(num_iterations):
            _ = model(x, context=context, timesteps=timesteps)
        end_time = time.time()
        avg_time = (end_time - start_time) / num_iterations
        
        # 记录峰值内存使用量
        peak_memory = torch.cuda.max_memory_allocated(device) / 1024**2  # 转换为 MB
        memory_usage = peak_memory - initial_memory
        
        print(f"Average Time per Iteration: {avg_time:.4f} seconds")
        print(f"Memory Usage: {memory_usage:.2f} MB")
        results[mode] = {"avg_time": avg_time, "memory_usage": memory_usage}
        
        # 清理内存
        del model
        torch.cuda.empty_cache()
    return results

def test_all_attention_mechanisms(dim=512, n_heads=8, d_head=64, timesteps=8, batch_size=4):
    """全面测试所有注意力机制的性能"""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    sequence_length = 128
    input_shape = (batch_size * timesteps, sequence_length, dim)
    x = torch.randn(input_shape).to(device)
    context = torch.randn(batch_size * sequence_length, timesteps, dim).to(device)
    
    # 测试所有注意力模式
    attn_modes = ["softmax", "performer", "linformer", "flash", "temporal", "multiscale"]
    results = {}
    
    print("=" * 80)
    print("🧠 全面注意力机制性能测试")
    print("=" * 80)
    print(f"测试配置: dim={dim}, n_heads={n_heads}, d_head={d_head}")
    print(f"输入规模: batch_size={batch_size}, timesteps={timesteps}, sequence_length={sequence_length}")
    print("=" * 80)
    
    for i, mode in enumerate(attn_modes, 1):
        print(f"\n[{i}/{len(attn_modes)}] 🔍 测试 {mode.upper()} Attention")
        print("-" * 50)
        
        try:
            model = VideoTransformerBlock(dim=dim, n_heads=n_heads, d_head=d_head, dropout=0.0, attn_mode=mode).to(device)
            
            # 记录初始内存使用量
            torch.cuda.empty_cache()
            initial_memory = torch.cuda.memory_allocated(device) / 1024**2
            
            # 预热运行
            with torch.no_grad():
                _ = model(x, context=context, timesteps=timesteps)
            
            # 正式测试
            num_iterations = 50
            start_time = time.time()
            with torch.no_grad():
                for _ in range(num_iterations):
                    output = model(x, context=context, timesteps=timesteps)
            end_time = time.time()
            avg_time = (end_time - start_time) / num_iterations
            
            # 记录峰值内存使用量
            peak_memory = torch.cuda.max_memory_allocated(device) / 1024**2
            memory_usage = peak_memory - initial_memory
            
            # 检查输出形状
            output_shape = output.shape if hasattr(output, 'shape') else "N/A"
            
            print(f"✅ 平均执行时间: {avg_time:.4f} 秒")
            print(f"💾 内存使用: {memory_usage:.2f} MB")
            print(f"📐 输出形状: {output_shape}")
            
            results[mode] = {
                "avg_time": avg_time, 
                "memory_usage": memory_usage,
                "output_shape": str(output_shape),
                "status": "success"
            }
            
        except Exception as e:
            print(f"❌ 测试失败: {str(e)}")
            results[mode] = {
                "avg_time": float('inf'), 
                "memory_usage": float('inf'),
                "output_shape": "N/A",
                "status": f"failed: {str(e)}"
            }
        
        finally:
            # 清理内存
            if 'model' in locals():
                del model
            torch.cuda.empty_cache()
    
    # 打印总结
    print("\n" + "=" * 80)
    print("📊 测试结果总结")
    print("=" * 80)
    
    successful_results = {k: v for k, v in results.items() if v["status"] == "success"}
    
    if successful_results:
        # 按时间排序
        sorted_by_time = sorted(successful_results.items(), key=lambda x: x[1]["avg_time"])
        print("\n⚡ 按执行时间排序:")
        for i, (mode, result) in enumerate(sorted_by_time, 1):
            print(f"{i}. {mode.upper()}: {result['avg_time']:.4f}s")
        
        # 按内存排序
        sorted_by_memory = sorted(successful_results.items(), key=lambda x: x[1]["memory_usage"])
        print("\n💾 按内存使用排序:")
        for i, (mode, result) in enumerate(sorted_by_memory, 1):
            print(f"{i}. {mode.upper()}: {result['memory_usage']:.2f}MB")
    
    # 显示失败的测试
    failed_results = {k: v for k, v in results.items() if v["status"] != "success"}
    if failed_results:
        print(f"\n❌ 失败的测试 ({len(failed_results)}个):")
        for mode, result in failed_results.items():
            print(f"   - {mode.upper()}: {result['status']}")
    
    print("=" * 80)
    return results

if __name__ == "__main__":
    # 运行全面测试
    all_results = test_all_attention_mechanisms()
    
    # 可选：运行原始测试
    # test_attention_performance() 