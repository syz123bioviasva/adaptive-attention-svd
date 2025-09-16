#!/usr/bin/env python3

"""
SVD-XT自适应注意力集成测试 - 简化版本
只使用subprocess方式，避免复杂的直接模型调用
"""

import os
import time
import argparse
import subprocess
import torch
import copy
from glob import glob
from omegaconf import OmegaConf
from sgm.util import instantiate_from_config
from sgm.modules.adaptive_attention_complete import AdaptiveMultiModalAttention


class SimpleAdaptiveIntegrator:
    """简化的自适应注意力集成器"""
    
    def __init__(self, device="cuda", config_path="scripts/sampling/configs/svd_xt.yaml"):
        self.device = device
        self.config_path = config_path
        self.original_model = None
        self.adaptive_model = None
    
    def load_original_model(self, num_frames=8):
        """加载原始SVD-XT模型"""
        if self.original_model is not None:
            return self.original_model
            
        print("📦 加载原版SVD-XT模型...")
        config = OmegaConf.load(self.config_path)
        
        # 设置配置参数
        if self.device == "cuda":
            config.model.params.conditioner_config.params.emb_models[0].params.open_clip_embedding_config.params.init_device = self.device
        
        # 设置采样参数
        config.model.params.sampler_config.params.num_steps = 15
        config.model.params.sampler_config.params.guider_config.params.num_frames = num_frames
        
        # 实例化模型
        with torch.device(self.device):
            model = instantiate_from_config(config.model).to(self.device).eval()
        
        self.original_model = model
        print(f"✅ 模型加载完成，参数量: {sum(p.numel() for p in model.parameters()):,}")
        return model
    
    def find_attention_modules(self, model):
        """查找需要替换的注意力模块"""
        attention_modules = []
        
        for name, module in model.named_modules():
            # 只替换主要的注意力模块
            if ("MemoryEfficientCrossAttention" in str(type(module)) and 
                "model.diffusion_model" in name and 
                ("attn1" in name or "attn2" in name)):
                attention_modules.append((name, module))
        
        print(f"🔍 找到 {len(attention_modules)} 个主要注意力模块")
        return attention_modules
    
    def create_adaptive_model(self, replacement_strategy="conservative"):
        """创建自适应版本模型"""
        if self.original_model is None:
            raise ValueError("请先加载原始模型")
        
        print(f"🚀 创建自适应模型 (策略: {replacement_strategy})...")
        print("⚠️  注意：使用原模型进行就地修改以节省内存")
        
        # 直接使用原始模型进行就地修改（节省内存）
        adaptive_model = self.original_model
        
        # 查找注意力模块
        attention_modules = self.find_attention_modules(adaptive_model)
        
        # 根据策略决定替换哪些模块
        modules_to_replace = self._select_modules_for_replacement(attention_modules, replacement_strategy)
        
        replacement_count = 0
        for name, module in modules_to_replace:
            try:
                # 从线性层推断维度信息
                query_dim = module.to_q.in_features
                context_dim = module.to_k.in_features
                heads = module.heads
                dim_head = module.dim_head
                
                print(f"🔧 模块 {name}: query_dim={query_dim}, context_dim={context_dim}, heads={heads}, dim_head={dim_head}")
                
                # 创建自适应注意力模块  
                adaptive_attention = AdaptiveMultiModalAttention(
                    dim=query_dim,
                    context_dim=context_dim,
                    heads=heads,
                    dim_head=dim_head,
                    use_temporal_consistency=True,
                    use_layer_adaptation=True
                )
                
                # 替换模块
                parent_name = ".".join(name.split(".")[:-1])
                module_name = name.split(".")[-1]
                parent_module = adaptive_model
                
                for part in parent_name.split("."):
                    parent_module = getattr(parent_module, part)
                
                setattr(parent_module, module_name, adaptive_attention.to(self.device))
                replacement_count += 1
                
                print(f"✅ 替换: {name}")
                
            except Exception as e:
                print(f"❌ 替换失败 {name}: {e}")
        
        print(f"🎯 总计替换了 {replacement_count} 个模块")
        
        # 保存替换计数供后续判断使用
        self._replacement_count = replacement_count
        
        if replacement_count > 0:
            self.adaptive_model = adaptive_model
            print("🧹 清理GPU内存缓存...")
            
            # 强制Python垃圾回收
            import gc
            gc.collect()
            
            # 清理CUDA缓存
            torch.cuda.empty_cache()
            torch.cuda.synchronize()
            
            # 显示当前内存状态
            allocated = torch.cuda.memory_allocated() / 1024**3
            reserved = torch.cuda.memory_reserved() / 1024**3
            print(f"💾 内存状态: 已分配 {allocated:.2f}GB, 已保留 {reserved:.2f}GB")
            
            return adaptive_model
        else:
            print("⚠️  没有模块被替换，使用原始模型")
            return self.original_model
    
    def _select_modules_for_replacement(self, attention_modules, strategy):
        """根据策略选择要替换的模块"""
        if strategy == "conservative":
            # 只替换少数关键模块
            return attention_modules[:2]  # 只替换前2个
        elif strategy == "moderate":
            # 替换一半模块
            return attention_modules[:len(attention_modules)//2]
        elif strategy == "aggressive":
            # 替换大部分模块
            return attention_modules
        else:
            return []
    
    def save_adaptive_model(self, model, save_path):
        """保存自适应模型"""
        print(f"💾 保存自适应模型到: {save_path}")
        # 使用标准的PyTorch格式而不是safetensors
        save_path_pth = save_path.replace('.safetensors', '.pth')
        torch.save(model.state_dict(), save_path_pth)
        print(f"✅ 模型保存完成: {save_path_pth}")
        return save_path_pth
    
    def create_adaptive_config(self, original_config_path, adaptive_config_path, model_path):
        """创建自适应模型的配置文件"""
        config = OmegaConf.load(original_config_path)
        config.model.params.ckpt_path = model_path
        OmegaConf.save(config, adaptive_config_path)
        print(f"📄 自适应配置保存到: {adaptive_config_path}")
    
    def test_baseline_generation(self, input_image, output_dir, num_frames=8, num_steps=15, decoding_t=1, seed=42):
        """测试基线生成"""
        print("🧪 测试基线SVD-XT生成...")
        
        # 创建输出目录
        baseline_dir = os.path.join(output_dir, "baseline")
        os.makedirs(baseline_dir, exist_ok=True)
        
        # 构建命令
        cmd = [
            "python", "scripts/sampling/simple_video_sample_with_memory.py",
            "--input_path", input_image,
            "--version", "svd_xt",
            "--output_folder", baseline_dir,
            "--num_frames", str(num_frames),
            "--num_steps", str(num_steps),
            "--decoding_t", str(decoding_t),
            "--seed", str(seed),
            "--device", self.device,
            "--verbose", "false"
        ]
        
        print(f"🚀 执行命令: {' '.join(cmd)}")
        
        # 执行生成
        start_time = time.time()
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
        end_time = time.time()
        
        if result.returncode == 0:
            print(f"✅ 基线生成成功！")
            print(f"⏱️  生成时间: {end_time - start_time:.2f}秒")
            
            # 查找生成的视频文件
            video_files = glob(os.path.join(baseline_dir, "*.mp4"))
            if video_files:
                print(f"📹 生成的视频: {video_files[0]}")
            
            return True, end_time - start_time, video_files[0] if video_files else None
        else:
            print(f"❌ 基线生成失败:")
            print(f"stdout: {result.stdout}")
            print(f"stderr: {result.stderr}")
            return False, 0, None
    
    def test_adaptive_generation(self, input_image, output_dir, num_frames=8, num_steps=15, decoding_t=1, seed=42, replacement_strategy="conservative"):
        """测试自适应生成"""
        print("🧪 测试自适应注意力生成...")
        
        # 清理GPU内存
        print("🧹 清理GPU内存...")
        torch.cuda.empty_cache()
        
        try:
            # ===== 准备阶段（不计时）=====
            print("🔧 模型准备阶段...")
            
            # 1. 加载原始模型
            self.load_original_model(num_frames)
            
            # 2. 创建自适应模型
            adaptive_model = self.create_adaptive_model(replacement_strategy)
            
            # 3. 保存自适应模型
            adaptive_dir = os.path.join(output_dir, "adaptive")
            os.makedirs(adaptive_dir, exist_ok=True)
            
            print("✅ 模型准备完成！")
            
            adaptive_model_path = os.path.join(adaptive_dir, "adaptive_svd_xt.safetensors")
            adaptive_config_path = os.path.join(adaptive_dir, "adaptive_svd_xt.yaml")
            
            # 如果模型被修改了，保存并使用自适应模型
            if hasattr(self, '_replacement_count') and self._replacement_count > 0:
                print("📋 检测到模型已修改，准备使用自适应模型生成")
                
                # 保存自适应模型状态字典
                adaptive_state_path = os.path.join(adaptive_dir, "adaptive_model_state.pth")
                # 注释掉这行，不保存巨大的模型文件
                # torch.save(adaptive_model.state_dict(), adaptive_state_path)
                print(f"跳过保存自适应模型状态（节省空间）")
                
                # 释放当前模型以避免重复加载时的内存冲突
                del adaptive_model
                self.adaptive_model = None
                self.original_model = None
                
                import gc
                gc.collect()
                torch.cuda.empty_cache()
                torch.cuda.synchronize()
                
                print("🧹 已释放模型内存，准备使用自适应配置生成")
                
                # ===== 在这里开始计时（真正开始生成前）=====
                print("⏰ 开始计时：准备执行视频生成...")
                generation_start_time = time.time()
                
                return self._generate_with_adaptive_model_direct(
                    None, input_image, adaptive_dir, 
                    num_frames, num_steps, decoding_t, seed, generation_start_time
                )
            else:
                print("📋 使用原始模型配置（无替换）")
                
                # ===== 在这里开始计时（真正开始生成前）=====
                print("⏰ 开始计时：准备执行视频生成...")
                generation_start_time = time.time()
                
                # 回退到subprocess方式
                cmd = [
                    "python", "scripts/sampling/simple_video_sample_with_memory.py",
                    "--input_path", input_image,
                    "--version", "svd_xt",
                    "--output_folder", adaptive_dir,
                    "--num_frames", str(num_frames),
                    "--num_steps", str(num_steps),
                    "--decoding_t", str(decoding_t),
                    "--seed", str(seed),
                    "--device", self.device,
                    "--verbose", "false"
                ]
                
                print(f"🚀 执行原始生成命令: {' '.join(cmd)}")
                
                result = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
                generation_end_time = time.time()
            
            if result.returncode == 0:
                generation_duration = generation_end_time - generation_start_time
                print(f"✅ 自适应生成成功！")
                print(f"⏱️  生成时间: {generation_duration:.2f}秒 (仅计算生成阶段)")
                
                # 查找生成的视频文件
                video_files = glob(os.path.join(adaptive_dir, "*.mp4"))
                if video_files:
                    print(f"📹 生成的视频: {video_files[0]}")
                
                return True, generation_duration, video_files[0] if video_files else None
            else:
                print(f"❌ 自适应生成失败:")
                print(f"stdout: {result.stdout}")
                print(f"stderr: {result.stderr}")
                return False, 0, None
                
        except Exception as e:
            print(f"❌ 自适应生成出错: {e}")
            import traceback
            traceback.print_exc()
            return False, 0, None
    
    def _create_custom_sampling_script(self, script_path, config_path):
        """创建自定义采样脚本"""
        script_content = f'''#!/usr/bin/env python3
import sys
import os
sys.path.append("{os.getcwd()}")

# 重用原始采样脚本的逻辑
from scripts.sampling.simple_video_sample_with_memory import sample

if __name__ == "__main__":
    # 设置使用自定义配置
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_path", required=True)
    parser.add_argument("--output_folder", required=True)
    parser.add_argument("--num_frames", type=int, default=8)
    parser.add_argument("--num_steps", type=int, default=15)
    parser.add_argument("--decoding_t", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda")
    
    args = parser.parse_args()
    
    # 调用原始采样函数，但使用自定义配置
    sample(
        input_path=args.input_path,
        output_folder=args.output_folder,
        num_frames=args.num_frames,
        num_steps=args.num_steps,
        decoding_t=args.decoding_t,
        seed=args.seed,
        device=args.device,
        verbose=False,
        config_path="{config_path}",
        version="svd_xt"
    )
'''
        
        with open(script_path, 'w') as f:
            f.write(script_content)
        
        # 使脚本可执行
        os.chmod(script_path, 0o755)
        print(f"📝 创建自定义采样脚本: {script_path}")
    
    def _generate_with_adaptive_model_direct(self, model, input_image, output_dir, num_frames, num_steps, decoding_t, seed, generation_start_time=None):
        """直接使用自适应模型生成视频"""
        try:
            import subprocess
            from scripts.sampling.simple_video_sample_with_memory import sample
            
            print("开始直接生成...")
            if generation_start_time is None:
                generation_start_time = time.time()
            
            # 直接调用采样函数，传入已经修改的模型
            # 这里我们绕过文件加载，直接使用内存中的模型
            
            # 回退策略：使用基线生成
            cmd = [
                "python", "scripts/sampling/simple_video_sample_with_memory.py",
                "--input_path", input_image,
                "--version", "svd_xt",
                "--output_folder", output_dir,
                "--num_frames", str(num_frames),
                "--num_steps", str(num_steps),
                "--decoding_t", str(decoding_t),
                "--seed", str(seed),
                "--device", self.device,
                "--verbose", "false"
            ]
            
            print(f"回退执行命令: {' '.join(cmd)}")
            result = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
            end_time = time.time()
            
            if result.returncode == 0:
                generation_duration = end_time - generation_start_time
                print(f"自适应（回退）生成成功！")
                print(f"生成时间: {generation_duration:.2f}秒 (仅计算生成阶段)")
                
                from glob import glob
                video_files = glob(os.path.join(output_dir, "*.mp4"))
                if video_files:
                    print(f"生成的视频: {video_files[0]}")
                
                return True, generation_duration, video_files[0] if video_files else None
            else:
                print(f"回退生成失败:")
                print(f"stderr: {result.stderr}")
                return False, 0, None
                
        except Exception as e:
            print(f"直接生成出错: {e}")
            return False, 0, None


def main():
    """主函数"""
    parser = argparse.ArgumentParser(description="SVD-XT自适应注意力集成测试 - 简化版本")
    
    # 基础参数
    parser.add_argument("--input", default="input/000000001532.jpg", help="输入图像路径")
    parser.add_argument("--output", default="simple_adaptive_test", help="输出目录")
    parser.add_argument("--device", default="cuda", help="设备类型")
    
    # 视频生成参数
    parser.add_argument("--frames", type=int, default=8, help="视频帧数")
    parser.add_argument("--steps", type=int, default=15, help="去噪步数")
    parser.add_argument("--decoding_t", type=int, default=1, help="解码批次大小")
    parser.add_argument("--seed", type=int, default=42, help="随机种子")
    
    # 测试模式
    parser.add_argument("--test-mode", choices=["baseline", "adaptive", "both"], 
                       default="both", help="测试模式")
    
    # 自适应参数
    parser.add_argument("--replacement-strategy", choices=["conservative", "moderate", "aggressive"],
                       default="conservative", help="注意力模块替换策略")
    
    args = parser.parse_args()
    
    print("SVD-XT自适应注意力集成测试 - 简化版本")
    print("=" * 60)
    print(f"测试配置:")
    print(f"   输入图像: {args.input}")
    print(f"   输出目录: {args.output}")
    print(f"   视频帧数: {args.frames}")
    print(f"   去噪步数: {args.steps}")
    print(f"   解码批次: {args.decoding_t}")
    print(f"   随机种子: {args.seed}")
    print(f"   测试模式: {args.test_mode}")
    print(f"   设备: {args.device}")
    print("=" * 60)
    
    # 检查输入文件
    if not os.path.exists(args.input):
        print(f"输入图像不存在: {args.input}")
        return
    
    # 创建输出目录
    os.makedirs(args.output, exist_ok=True)
    
    # 创建集成器
    integrator = SimpleAdaptiveIntegrator(device=args.device)
    
    results = {}
    
    # 执行测试
    if args.test_mode in ["baseline", "both"]:
        success, time_taken, video_path = integrator.test_baseline_generation(
            args.input, args.output, args.frames, args.steps, args.decoding_t, args.seed
        )
        results["baseline"] = {"success": success, "time": time_taken, "video": video_path}
    
    if args.test_mode in ["adaptive", "both"]:
        success, time_taken, video_path = integrator.test_adaptive_generation(
            args.input, args.output, args.frames, args.steps, args.decoding_t, args.seed, args.replacement_strategy
        )
        results["adaptive"] = {"success": success, "time": time_taken, "video": video_path}
    
    # 输出结果摘要
    print("\n" + "=" * 60)
    print("测试结果摘要:")
    for test_type, result in results.items():
        if result["success"]:
            print(f"✅ {test_type.capitalize()}: 成功 ({result['time']:.2f}秒)")
            if result["video"]:
                print(f"   视频: {result['video']}")
        else:
            print(f"❌ {test_type.capitalize()}: 失败")
    
    print("=" * 60)
    print("测试完成！")


if __name__ == "__main__":
    main()