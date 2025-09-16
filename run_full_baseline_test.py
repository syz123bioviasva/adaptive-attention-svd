#!/usr/bin/env python3
"""
SVD-XT 基线模型批量测试脚本
用于批量生成视频并记录生成时间（包括模型加载）
"""

import os
import json
import time
import argparse
import logging
import sys
import math
import gc
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Any

# 添加项目根目录到路径
sys.path.append(os.path.realpath(os.path.join(os.path.dirname(__file__), ".")))

import torch
import numpy as np
import imageio
from PIL import Image
from omegaconf import OmegaConf
from einops import rearrange, repeat
from torchvision.transforms import ToTensor

# 导入 SGM 相关模块
from sgm.util import default, instantiate_from_config
from sgm.inference.helpers import embed_watermark
from scripts.util.detection.nsfw_and_watermark_dectection import DeepFloydDataFiltering

# 设置日志级别，减少不必要的输出
logging.basicConfig(
    level=logging.WARNING,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# 禁用其他库的详细日志
logging.getLogger('PIL').setLevel(logging.WARNING)
logging.getLogger('imageio').setLevel(logging.WARNING)

class SVDXTBaselineTester:
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.device_type = "cuda" if torch.cuda.is_available() else "cpu"
        
        self.results = {
            'test_info': {
                'timestamp': datetime.now().isoformat(),
                'device': str(self.device),
                'config': config
            },
            'batch_results': [],
            'summary': {}
        }
        
        # 创建结果目录
        self.results_dir = Path("baseline/results")
        self.results_dir.mkdir(parents=True, exist_ok=True)
        
        # 批次结果目录
        self.batch_results_dir = self.results_dir / "batch_results"
        self.batch_results_dir.mkdir(exist_ok=True)
        
        # 视频输出目录
        self.videos_dir = self.results_dir / "videos"
        self.videos_dir.mkdir(exist_ok=True)
        
        # 注意：不在初始化时加载模型！
        self.model = None
        self.filter = None
    
    def _get_memory_usage(self):
        """获取当前GPU内存使用情况（MB）"""
        if torch.cuda.is_available():
            return {
                'allocated': torch.cuda.memory_allocated() / 1024 / 1024,  # MB
                'reserved': torch.cuda.memory_reserved() / 1024 / 1024,    # MB
                'max_allocated': torch.cuda.max_memory_allocated() / 1024 / 1024  # MB
            }
        return {'allocated': 0, 'reserved': 0, 'max_allocated': 0}
    
    def _reset_memory_stats(self):
        """重置GPU内存统计"""
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
    
    def _load_model_for_single_generation(self):
        """为单次生成加载模型和滤波器"""
        version = self.config.get('version', 'svd_xt')
        model_config_path = self.config.get('model_config')
        
        # 根据版本选择默认配置
        if model_config_path is None:
            if version == "svd":
                model_config_path = "scripts/sampling/configs/svd.yaml"
            elif version == "svd_xt":
                model_config_path = "scripts/sampling/configs/svd_xt.yaml"
            elif version == "svd_image_decoder":
                model_config_path = "scripts/sampling/configs/svd_image_decoder.yaml"
            elif version == "svd_xt_image_decoder":
                model_config_path = "scripts/sampling/configs/svd_xt_image_decoder.yaml"
            else:
                raise ValueError(f"未支持的版本: {version}")
        
        # 获取参数
        num_frames = self.config.get('num_frames', 18)
        num_steps = self.config.get('num_steps', 25)
        
        # 临时禁用所有日志输出
        original_level = logging.root.level
        logging.root.setLevel(logging.CRITICAL)
        
        try:
            # 加载配置
            config = OmegaConf.load(model_config_path)
            
            if self.device_type == "cuda":
                config.model.params.conditioner_config.params.emb_models[
                    0
                ].params.open_clip_embedding_config.params.init_device = self.device_type

            config.model.params.sampler_config.params.verbose = False
            config.model.params.sampler_config.params.num_steps = num_steps
            config.model.params.sampler_config.params.guider_config.params.num_frames = num_frames
            
            # 加载模型
            if self.device_type == "cuda":
                with torch.device(self.device_type):
                    model = instantiate_from_config(config.model).to(self.device).eval()
            else:
                model = instantiate_from_config(config.model).to(self.device).eval()

            filter_obj = DeepFloydDataFiltering(verbose=False, device=self.device_type)
            
            return model, filter_obj
            
        finally:
            # 恢复日志级别
            logging.root.setLevel(original_level)
    
    def _release_model(self, model, filter_obj):
        """释放模型和滤波器，清理GPU内存"""
        if model is not None:
            # 将模型移到CPU
            model.cpu()
            del model
        
        if filter_obj is not None:
            del filter_obj
        
        # 强制清理GPU内存
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.synchronize()
        
        # 强制垃圾回收
        gc.collect()
    
    def load_input_images(self, input_dir: str, max_images: int = None) -> List[str]:
        """加载输入图像列表"""
        input_path = Path(input_dir)
        
        # 支持的图像格式
        image_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff'}
        
        image_files = []
        for ext in image_extensions:
            image_files.extend(input_path.glob(f"*{ext}"))
            image_files.extend(input_path.glob(f"*{ext.upper()}"))
        
        image_files = sorted(image_files)
        
        if max_images and len(image_files) > max_images:
            image_files = image_files[:max_images]
        
        print(f"找到 {len(image_files)} 张输入图像")
        return [str(f) for f in image_files]
    
    def generate_video_batch(self, image_batch: List[str], batch_id: int) -> Dict[str, Any]:
        """批量生成视频"""
        batch_start_time = time.time()
        batch_results = {
            'batch_id': batch_id,
            'batch_size': len(image_batch),
            'videos': [],
            'batch_generation_time': 0,
            'average_time_per_video': 0
        }
        
        print(f"开始处理批次 {batch_id}，包含 {len(image_batch)} 张图像")
        
        for i, image_path in enumerate(image_batch):
            print(f"  处理图像 {i+1}/{len(image_batch)}: {os.path.basename(image_path)}")
            
            try:
                # 关键：每个视频都从模型加载开始计时！
                total_start_time = time.time()
                
                # 重置内存统计
                self._reset_memory_stats()
                initial_memory = self._get_memory_usage()
                
                # 生成视频（包括模型加载和释放）
                video_result = self._generate_single_video_with_full_cycle(image_path, batch_id, i)
                
                final_memory = self._get_memory_usage()
                total_end_time = time.time()
                total_generation_time = total_end_time - total_start_time
                
                video_info = {
                    'video_id': i,
                    'input_image': image_path,
                    'output_path': video_result.get('output_path', ''),
                    'generation_time': total_generation_time,  # 包含模型加载的总时间
                    'model_loading_time': video_result.get('model_loading_time', 0),
                    'inference_time': video_result.get('inference_time', 0),
                    'memory_usage': {
                        'initial': initial_memory,
                        'peak': final_memory,
                        'peak_allocated': final_memory['max_allocated']
                    },
                    'success': video_result.get('success', False),
                    'error': video_result.get('error', None)
                }
                
                batch_results['videos'].append(video_info)
                
                if video_result.get('success', False):
                    print(f"    ✓ 图片: {os.path.basename(image_path)} -> 生成时间: {total_generation_time:.2f}s " +
                          f"(模型加载: {video_result.get('model_loading_time', 0):.2f}s, " +
                          f"推理: {video_result.get('inference_time', 0):.2f}s)")
                else:
                    print(f"    ✗ 图片: {os.path.basename(image_path)} -> 生成失败: {video_result.get('error', 'Unknown error')}")
                
            except Exception as e:
                print(f"    ✗ 图片: {os.path.basename(image_path)} -> 生成失败: {str(e)}")
                # 添加详细错误信息
                import traceback
                traceback.print_exc()
                
                video_info = {
                    'video_id': i,
                    'input_image': image_path,
                    'output_path': '',
                    'generation_time': 0,
                    'model_loading_time': 0,
                    'inference_time': 0,
                    'memory_usage': {'initial': {}, 'peak': {}, 'peak_allocated': 0},
                    'success': False,
                    'error': str(e)
                }
                batch_results['videos'].append(video_info)
                
                # 继续处理下一张图像，而不是停止整个批次
                continue
        
        batch_end_time = time.time()
        batch_results['batch_generation_time'] = batch_end_time - batch_start_time
        
        # 计算平均时间
        successful_videos = [v for v in batch_results['videos'] if v['success']]
        if successful_videos:
            total_video_time = sum(v['generation_time'] for v in successful_videos)
            batch_results['average_time_per_video'] = total_video_time / len(successful_videos)
        
        print(f"批次 {batch_id} 完成: {len(successful_videos)}/{len(image_batch)} 个视频成功生成")
        
        # 保存批次结果
        batch_file = self.batch_results_dir / f"batch_{batch_id:03d}.json"
        with open(batch_file, 'w', encoding='utf-8') as f:
            json.dump(batch_results, f, indent=2, ensure_ascii=False)
        
        return batch_results
    
    def _generate_single_video_with_full_cycle(self, image_path: str, batch_id: int, video_id: int) -> Dict[str, Any]:
        """生成单个视频的完整周期：加载模型 -> 推理 -> 释放模型"""
        try:
            # 1. 加载模型
            model_loading_start = time.time()
            model, filter_obj = self._load_model_for_single_generation()
            model_loading_end = time.time()
            model_loading_time = model_loading_end - model_loading_start
            
            # 2. 推理
            inference_start = time.time()
            result = self._generate_single_video(image_path, batch_id, video_id, model, filter_obj)
            inference_end = time.time()
            inference_time = inference_end - inference_start
            
            # 3. 释放模型
            self._release_model(model, filter_obj)
            
            # 添加时间信息到结果中
            result['model_loading_time'] = model_loading_time
            result['inference_time'] = inference_time
            
            return result
            
        except Exception as e:
            # 确保在异常情况下也释放模型
            if 'model' in locals():
                self._release_model(locals().get('model'), locals().get('filter_obj'))
            
            return {
                'success': False,
                'output_path': '',
                'error': str(e),
                'model_loading_time': 0,
                'inference_time': 0
            }
    
    def _generate_single_video(self, image_path: str, batch_id: int, video_id: int, model, filter_obj) -> Dict[str, Any]:
        """生成单个视频（使用已加载的模型）"""
        try:
            # 创建输出目录
            output_dir = self.videos_dir / f"batch_{batch_id:03d}"
            output_dir.mkdir(parents=True, exist_ok=True)
            
            # 输出文件路径
            video_output_path = output_dir / f"video_{video_id:04d}.mp4"
            
            # 获取配置参数
            num_frames = self.config.get('num_frames', 18)
            fps_id = self.config.get('fps_id', 6)
            motion_bucket_id = self.config.get('motion_bucket_id', 127)
            cond_aug = self.config.get('cond_aug', 0.02)
            seed = self.config.get('seed', 42)
            decoding_t = self.config.get('decoding_t', 2)
            
            # 设置随机种子
            torch.manual_seed(seed)
            
            # 加载和预处理图像
            input_image = self._load_and_preprocess_image(image_path)
            
            # 转换为tensor
            image = ToTensor()(input_image)
            image = image * 2.0 - 1.0
            image = image.unsqueeze(0).to(self.device)
            H, W = image.shape[2:]
            
            # 准备条件字典
            value_dict = {}
            value_dict["cond_frames_without_noise"] = image
            value_dict["motion_bucket_id"] = motion_bucket_id
            value_dict["fps_id"] = fps_id
            value_dict["cond_aug"] = cond_aug
            value_dict["cond_frames"] = image + cond_aug * torch.randn_like(image)
            
            # 生成视频
            with torch.no_grad():
                with torch.autocast(self.device_type):
                    # 获取批次数据
                    batch, batch_uc = self._get_batch(
                        self._get_unique_embedder_keys_from_conditioner(model.conditioner),
                        value_dict,
                        [1, num_frames],
                        T=num_frames,
                        device=self.device,
                    )
                    
                    # 获取条件
                    c, uc = model.conditioner.get_unconditional_conditioning(
                        batch,
                        batch_uc=batch_uc,
                        force_uc_zero_embeddings=[
                            "cond_frames",
                            "cond_frames_without_noise",
                        ],
                    )
                    
                    # 处理条件
                    for k in ["crossattn", "concat"]:
                        if k in uc:
                            uc[k] = repeat(uc[k], "b ... -> b t ...", t=num_frames)
                            uc[k] = rearrange(uc[k], "b t ... -> (b t) ...", t=num_frames)
                        if k in c:
                            c[k] = repeat(c[k], "b ... -> b t ...", t=num_frames)
                            c[k] = rearrange(c[k], "b t ... -> (b t) ...", t=num_frames)
                    
                    # 生成随机噪声
                    F = 8
                    C = 4
                    shape = (num_frames, C, H // F, W // F)
                    randn = torch.randn(shape, device=self.device)
                    
                    # 准备额外的模型输入
                    additional_model_inputs = {}
                    additional_model_inputs["image_only_indicator"] = torch.zeros(
                        2, num_frames
                    ).to(self.device)
                    additional_model_inputs["num_video_frames"] = batch["num_video_frames"]
                    
                    # 定义去噪器
                    def denoiser(input, sigma, c):
                        return model.denoiser(
                            model.model, input, sigma, c, **additional_model_inputs
                        )
                    
                    # 采样
                    samples_z = model.sampler(denoiser, randn, cond=c, uc=uc)
                    model.en_and_decode_n_samples_a_time = decoding_t
                    samples_x = model.decode_first_stage(samples_z)
                    samples = torch.clamp((samples_x + 1.0) / 2.0, min=0.0, max=1.0)
                    
                    # 添加水印和过滤
                    samples = embed_watermark(samples)
                    samples = filter_obj(samples)
                    
                    # 转换为视频格式
                    vid = (
                        (rearrange(samples, "t c h w -> t h w c") * 255)
                        .cpu()
                        .numpy()
                        .astype(np.uint8)
                    )
                    
                    # 调试信息：添加视频保存前的检查
                    print(f"准备保存视频到: {video_output_path}")
                    print(f"视频形状: {vid.shape}")
                    print(f"输出目录是否存在: {output_dir.exists()}")
                    
                    # 保存视频
                    try:
                        imageio.mimwrite(str(video_output_path), vid, fps=8, quality=8)
                        print(f"视频保存成功: {video_output_path}")
                    except Exception as save_error:
                        print(f"视频保存失败: {save_error}")
                        raise save_error
                    
                    # 验证文件是否成功保存
                    if video_output_path.exists() and video_output_path.stat().st_size > 0:
                        print(f"视频文件验证成功: {video_output_path}, 大小: {video_output_path.stat().st_size} bytes")
                        return {
                            'success': True,
                            'output_path': str(video_output_path),
                            'error': None
                        }
                    else:
                        error_msg = f"视频文件未成功保存或文件为空: {video_output_path}"
                        print(error_msg)
                        raise FileNotFoundError(error_msg)
            
        except Exception as e:
            print(f"生成视频时发生错误: {str(e)}")
            import traceback
            traceback.print_exc()
            return {
                'success': False,
                'output_path': '',
                'error': str(e)
            }
    
    def _load_and_preprocess_image(self, image_path: str) -> np.ndarray:
        """加载和预处理图像"""
        with Image.open(image_path) as image:
            if image.mode == "RGBA":
                image = image.convert("RGB")
            w, h = image.size

            if h % 64 != 0 or w % 64 != 0:
                width, height = map(lambda x: x - x % 64, (w, h))
                image = image.resize((width, height))

            return np.array(image)
    
    def _get_unique_embedder_keys_from_conditioner(self, conditioner):
        """获取条件器的唯一嵌入键"""
        return list(set([x.input_key for x in conditioner.embedders]))
    
    def _get_batch(self, keys, value_dict, N, T, device):
        """获取批次数据"""
        batch = {}
        batch_uc = {}

        for key in keys:
            if key == "fps_id":
                batch[key] = (
                    torch.tensor([value_dict["fps_id"]])
                    .to(device)
                    .repeat(int(math.prod(N)))
                )
            elif key == "motion_bucket_id":
                batch[key] = (
                    torch.tensor([value_dict["motion_bucket_id"]])
                    .to(device)
                    .repeat(int(math.prod(N)))
                )
            elif key == "cond_aug":
                batch[key] = repeat(
                    torch.tensor([value_dict["cond_aug"]]).to(device),
                    "1 -> b",
                    b=math.prod(N),
                )
            elif key == "cond_frames" or key == "cond_frames_without_noise":
                batch[key] = repeat(value_dict[key], "1 ... -> b ...", b=N[0])
            else:
                batch[key] = value_dict[key]

        if T is not None:
            batch["num_video_frames"] = T

        for key in batch.keys():
            if key not in batch_uc and isinstance(batch[key], torch.Tensor):
                batch_uc[key] = torch.clone(batch[key])
        return batch, batch_uc
    
    def run_full_test(self, input_dir: str, batch_size: int = 10, max_images: int = None):
        """运行完整测试"""
        print("开始SVD-XT基线测试")
        print("注意：每个视频都会重新加载和释放模型")
        
        # 加载输入图像
        image_files = self.load_input_images(input_dir, max_images)
        
        if not image_files:
            print("未找到输入图像")
            return
        
        print(f"总共找到 {len(image_files)} 张图像")
        print(f"批次大小: {batch_size}")
        
        # 分批处理
        total_batches = (len(image_files) + batch_size - 1) // batch_size
        print(f"将分为 {total_batches} 个批次处理")
        
        test_start_time = time.time()
        
        for batch_id in range(total_batches):
            start_idx = batch_id * batch_size
            end_idx = min(start_idx + batch_size, len(image_files))
            batch_images = image_files[start_idx:end_idx]
            
            print(f"\n=== 处理批次 {batch_id + 1}/{total_batches} ===")
            print(f"批次包含 {len(batch_images)} 张图像")
            print(f"图像范围: {start_idx} 到 {end_idx - 1}")
            
            try:
                # 处理批次
                batch_result = self.generate_video_batch(batch_images, batch_id)
                self.results['batch_results'].append(batch_result)
                
                print(f"批次 {batch_id} 完成，成功生成 {sum(1 for v in batch_result['videos'] if v['success'])} 个视频")
                
            except Exception as e:
                print(f"批次 {batch_id} 处理失败: {str(e)}")
                import traceback
                traceback.print_exc()
                # 继续处理下一个批次，而不是完全停止
                continue
        
        test_end_time = time.time()
        total_test_time = test_end_time - test_start_time
        
        print(f"\n所有批次处理完成，总耗时: {total_test_time:.2f}s")
        
        # 计算并保存基本统计
        self._calculate_summary()
        self._save_full_results()
        
        print("SVD-XT基线测试完成")
    
    def _calculate_summary(self):
        """计算测试总结"""
        total_videos = sum(len(batch['videos']) for batch in self.results['batch_results'])
        successful_videos = sum(
            sum(1 for video in batch['videos'] if video['success']) 
            for batch in self.results['batch_results']
        )
        
        total_generation_time = sum(
            sum(video['generation_time'] for video in batch['videos'] if video['success'])
            for batch in self.results['batch_results']
        )
        
        total_model_loading_time = sum(
            sum(video.get('model_loading_time', 0) for video in batch['videos'] if video['success'])
            for batch in self.results['batch_results']
        )
        
        total_inference_time = sum(
            sum(video.get('inference_time', 0) for video in batch['videos'] if video['success'])
            for batch in self.results['batch_results']
        )
        
        # 计算平均显存使用
        successful_videos_with_memory = [
            video for batch in self.results['batch_results'] 
            for video in batch['videos'] 
            if video['success'] and 'memory_usage' in video
        ]
        
        average_peak_memory = 0
        if successful_videos_with_memory:
            total_peak_memory = sum(
                video['memory_usage']['peak_allocated'] 
                for video in successful_videos_with_memory
            )
            average_peak_memory = total_peak_memory / len(successful_videos_with_memory)
        
        self.results['summary'] = {
            'total_videos': total_videos,
            'successful_videos': successful_videos,
            'failed_videos': total_videos - successful_videos,
            'success_rate': successful_videos / total_videos if total_videos > 0 else 0,
            'total_generation_time': total_generation_time,
            'average_time_per_video': total_generation_time / successful_videos if successful_videos > 0 else 0,
            'average_model_loading_time': total_model_loading_time / successful_videos if successful_videos > 0 else 0,
            'average_inference_time': total_inference_time / successful_videos if successful_videos > 0 else 0,
            'average_peak_memory_mb': average_peak_memory
        }
        
        # 详细的总结信息
        print(f"\n=== 测试总结 ===")
        print(f"总视频数: {total_videos}")
        print(f"成功生成: {successful_videos}")
        print(f"成功率: {self.results['summary']['success_rate']:.2%}")
        print(f"平均总时间: {self.results['summary']['average_time_per_video']:.2f}s")
        print(f"平均模型加载时间: {self.results['summary']['average_model_loading_time']:.2f}s")
        print(f"平均推理时间: {self.results['summary']['average_inference_time']:.2f}s")
    
    def _save_full_results(self):
        """保存完整测试结果"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        result_file = self.results_dir / f"full_baseline_test_{timestamp}.json"
        
        with open(result_file, 'w', encoding='utf-8') as f:
            json.dump(self.results, f, indent=2, ensure_ascii=False)

def main():
    parser = argparse.ArgumentParser(description="SVD-XT 基线模型批量测试")
    parser.add_argument("--input_dir", type=str, default="input", help="输入图像目录")
    parser.add_argument("--batch_size", type=int, default=10, help="批处理大小")
    parser.add_argument("--max_images", type=int, default=None, help="最大处理图像数量")
    parser.add_argument("--version", type=str, default="svd_xt", 
                       choices=["svd", "svd_xt", "svd_image_decoder", "svd_xt_image_decoder"],
                       help="模型版本")
    parser.add_argument("--model_config", type=str, default=None, help="模型配置文件路径")
    parser.add_argument("--num_frames", type=int, default=18, help="生成视频帧数 (默认: 18)")
    parser.add_argument("--num_steps", type=int, default=25, help="采样步数 (默认: 25)")
    parser.add_argument("--fps_id", type=int, default=6, help="视频帧率ID")
    parser.add_argument("--motion_bucket_id", type=int, default=127, help="运动桶ID")
    parser.add_argument("--cond_aug", type=float, default=0.02, help="条件增强强度")
    parser.add_argument("--seed", type=int, default=42, help="随机种子 (默认: 42)")
    parser.add_argument("--decoding_t", type=int, default=2, help="解码时每次处理的帧数 (默认: 2)")
    parser.add_argument("--verbose", action="store_true", help="详细输出")
    
    args = parser.parse_args()
    
    # 配置
    config = {
        'version': args.version,
        'model_config': args.model_config,
        'num_frames': args.num_frames,
        'num_steps': args.num_steps,
        'fps_id': args.fps_id,
        'motion_bucket_id': args.motion_bucket_id,
        'cond_aug': args.cond_aug,
        'seed': args.seed,
        'decoding_t': args.decoding_t,
        'verbose': args.verbose
    }
    
    # 创建测试器并运行
    tester = SVDXTBaselineTester(config)
    tester.run_full_test(
        input_dir=args.input_dir,
        batch_size=args.batch_size,
        max_images=args.max_images
    )

if __name__ == "__main__":
    main() 