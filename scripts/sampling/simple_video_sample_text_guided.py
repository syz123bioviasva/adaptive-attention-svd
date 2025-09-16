# @title <-- THIS CELL WILL BE DELETED ON EXPORT
# @markdown <br>
# @markdown The following cell is a dummy since the real one is in `scripts/demo/turbo.py`.
# @markdown <br>
# @markdown It is required to be able to have a correct license block and a button to open the demo in Colab.

# Copyright 2024 Stability AI. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import argparse
import math
import os
import sys
from glob import glob
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import torch
from einops import rearrange, repeat
from fire import Fire
from omegaconf import OmegaConf
from PIL import Image
from safetensors.torch import load_file
from torchvision.transforms import ToTensor
from tqdm import tqdm

from sgm.inference.helpers import embed_watermark
from sgm.util import default, instantiate_from_config
from scripts.demo.video_sampling import do_sample


def apply_temporal_consistency_constraint(guidance, svd_prediction, num_frames, consistency_weight=0.2):
    """
    应用时间一致性约束，确保相邻帧的引导不会产生过大的跳跃
    """
    try:
        # guidance shape: [batch*frames, channels, height, width]
        # 重新排列为 [batch, frames, channels, height, width]
        batch_size = guidance.shape[0] // num_frames
        if batch_size == 0:
            return guidance
            
        guidance_video = guidance.view(batch_size, num_frames, *guidance.shape[1:])
        svd_video = svd_prediction.view(batch_size, num_frames, *svd_prediction.shape[1:])
        
        # 计算相邻帧之间的差异
        constrained_guidance = guidance_video.clone()
        
        for t in range(1, num_frames):
            # 计算当前帧和前一帧的SVD预测差异
            svd_temporal_diff = svd_video[:, t] - svd_video[:, t-1]
            
            # 计算当前帧和前一帧的引导差异
            guidance_temporal_diff = guidance_video[:, t] - guidance_video[:, t-1]
            
            # 如果引导差异过大，进行约束
            # 修复torch.norm的dim参数问题 - 使用flatten后计算norm
            diff_norm = torch.norm(guidance_temporal_diff.flatten(start_dim=1), dim=1, keepdim=True).unsqueeze(-1).unsqueeze(-1)
            svd_diff_norm = torch.norm(svd_temporal_diff.flatten(start_dim=1), dim=1, keepdim=True).unsqueeze(-1).unsqueeze(-1)
            
            # 设置最大允许的差异（基于SVD的自然变化）
            max_allowed_diff = svd_diff_norm * 2.0  # 允许引导差异是SVD差异的2倍
            
            # 如果引导差异过大，进行缩放
            scale_factor = torch.where(
                diff_norm > max_allowed_diff,
                max_allowed_diff / (diff_norm + 1e-8),
                torch.ones_like(diff_norm)
            )
            
            # 应用约束
            constrained_diff = guidance_temporal_diff * scale_factor
            constrained_guidance[:, t] = constrained_guidance[:, t-1] + constrained_diff
            
            # 额外的平滑处理
            constrained_guidance[:, t] = (
                consistency_weight * constrained_guidance[:, t-1] + 
                (1 - consistency_weight) * constrained_guidance[:, t]
            )
        
        # 重新排列回原始格式
        return constrained_guidance.view_as(guidance)
        
    except Exception as e:
        print(f"[WARNING] 时间一致性约束失败: {e}")
        return guidance


def do_guided_sample(
    model,
    guidance_model,
    prompt,
    negative_prompt,
    guidance_scale,
    value_dict,
    num_frames,
    num_steps,
    shape,
    device="cuda",
    decoding_t=1,  # Lower this for less VRAM
    **kwargs,
):
    """
    使用SVD原生采样器，但在每个去噪步骤中注入文本引导
    """
    print(f"[INFO] 开始文本引导采样，prompt: '{prompt}'")
    
    # 1. 准备文本条件
    guidance_model.conditioner.to(device)
    with torch.autocast(device):
        batch_pos = {"txt": [prompt]}
        batch_neg = {"txt": [negative_prompt]}
        
        text_c = guidance_model.conditioner(batch_pos)
        uc_text = guidance_model.conditioner(batch_neg)
        
        # 修复形状问题
        if isinstance(text_c, dict) and 'crossattn' in text_c:
            crossattn_shape = text_c['crossattn'].shape
            if len(crossattn_shape) == 3 and crossattn_shape[0] == crossattn_shape[1] == 77:
                text_c['crossattn'] = text_c['crossattn'][0:1, :, :]
        
        if isinstance(uc_text, dict) and 'crossattn' in uc_text:
            crossattn_shape = uc_text['crossattn'].shape
            if len(crossattn_shape) == 3 and crossattn_shape[0] == crossattn_shape[1] == 77:
                uc_text['crossattn'] = uc_text['crossattn'][0:1, :, :]
        
        # 确保数据类型正确
        if isinstance(text_c, dict):
            for k, v in text_c.items():
                if isinstance(v, torch.Tensor):
                    text_c[k] = v.half()
        
        if isinstance(uc_text, dict):
            for k, v in uc_text.items():
                if isinstance(v, torch.Tensor):
                    uc_text[k] = v.half()
    
    # 卸载文本编码器
    guidance_model.conditioner.cpu()
    guidance_model.model.cpu()
    torch.cuda.empty_cache()

    # 2. 准备SVD的条件（与原始代码相同）
    model.conditioner.to(device)
    
    # 确保value_dict包含所有必要的键和条件
    if "motion_bucket_id" not in value_dict:
        value_dict["motion_bucket_id"] = 127
    if "fps_id" not in value_dict:
        value_dict["fps_id"] = 6
    if "cond_aug" not in value_dict:
        value_dict["cond_aug"] = 0.02
    
    # 添加SVD必需的图像条件
    if "cond_frames_without_noise" in value_dict:
        # 使用已有的图像
        image_tensor = value_dict["cond_frames_without_noise"]
    else:
        # 这种情况不应该发生，但作为备用
        raise ValueError("Missing 'cond_frames_without_noise' in value_dict")
    
    # 添加带噪声的条件帧
    if "cond_frames" not in value_dict:
        cond_aug = value_dict["cond_aug"]
        value_dict["cond_frames"] = image_tensor + cond_aug * torch.randn_like(image_tensor)
    
    # 使用原始SVD的条件准备流程
    from scripts.sampling.simple_video_sample import get_unique_embedder_keys_from_conditioner, get_batch
    
    batch, batch_uc = get_batch(
        get_unique_embedder_keys_from_conditioner(model.conditioner),
        value_dict,
        [1, num_frames],
        T=num_frames,
        device=device,
    )
    
    c, uc = model.conditioner.get_unconditional_conditioning(
        batch,
        batch_uc=batch_uc,
        force_uc_zero_embeddings=[
            "cond_frames",
            "cond_frames_without_noise",
        ],
    )
    
    # 按照原始SVD的方式处理条件
    for k in ["crossattn", "concat"]:
        uc[k] = repeat(uc[k], "b ... -> b t ...", t=num_frames)
        uc[k] = rearrange(uc[k], "b t ... -> (b t) ...", t=num_frames)
        c[k] = repeat(c[k], "b ... -> b t ...", t=num_frames)
        c[k] = rearrange(c[k], "b t ... -> (b t) ...", t=num_frames)
    
    model.conditioner.cpu()
    
    # 3. 准备采样
    randn = torch.randn(shape, device=device)
    
    # 重要：将randn重新排列为SVD期望的格式 [batch*frames, channels, height, width]
    randn = rearrange(randn, "b c t h w -> (b t) c h w", t=num_frames)
    
    additional_model_inputs = {}
    additional_model_inputs["image_only_indicator"] = torch.zeros(2, num_frames).to(device)
    additional_model_inputs["num_video_frames"] = batch["num_video_frames"]
    
    # 4. 创建带文本引导的denoiser
    def guided_denoiser(input, sigma, c_svd):
        """
        在SVD的去噪过程中注入文本引导
        """
        # 调试信息：打印张量形状
        print(f"[DEBUG] guided_denoiser input shape: {input.shape}")
        print(f"[DEBUG] guided_denoiser sigma shape: {sigma.shape}, dtype: {sigma.dtype}")
        print(f"[DEBUG] guided_denoiser c_svd keys: {list(c_svd.keys())}")
        for k, v in c_svd.items():
            if isinstance(v, torch.Tensor):
                print(f"[DEBUG] c_svd[{k}] shape: {v.shape}, dtype: {v.dtype}")
        
        # 重要：SVD模型使用half精度，所以我们需要确保所有输入都是half精度
        target_dtype = torch.float16  # 强制使用half精度
        print(f"[DEBUG] Target dtype: {target_dtype}")
        
        # 确保input的数据类型正确
        if input.dtype != target_dtype:
            print(f"[DEBUG] Converting input from {input.dtype} to {target_dtype}")
            input = input.to(target_dtype)
        
        # 确保sigma的数据类型正确
        if sigma.dtype != target_dtype:
            print(f"[DEBUG] Converting sigma from {sigma.dtype} to {target_dtype}")
            sigma = sigma.to(target_dtype)
        
        # 确保c_svd中所有张量的数据类型一致
        for k, v in c_svd.items():
            if isinstance(v, torch.Tensor) and v.dtype != target_dtype:
                print(f"[DEBUG] Converting c_svd[{k}] from {v.dtype} to {target_dtype}")
                c_svd[k] = v.to(target_dtype)
        
        # 确保additional_model_inputs中的张量数据类型一致
        for k, v in additional_model_inputs.items():
            if isinstance(v, torch.Tensor) and v.dtype != target_dtype:
                print(f"[DEBUG] Converting additional_model_inputs[{k}] from {v.dtype} to {target_dtype}")
                additional_model_inputs[k] = v.to(target_dtype)
        
        # SVD的预测
        model.model.to(device)
        model.denoiser.to(device)
        
        # 确保模型也使用half精度
        model.model.half()
        model.denoiser.half()

        with torch.no_grad():
            # 获取SVD的噪声预测
            # 注意：这里的c_svd是SVD采样器传递的条件，格式已经正确
            svd_prediction = model.denoiser(model.model, input, sigma, c_svd, **additional_model_inputs)
        
        # 只在前70%的步骤应用文本引导
        current_sigma = sigma[0].item() if isinstance(sigma, torch.Tensor) else sigma
        max_sigma = 700.0  # SVD的最大sigma
        sigma_ratio = current_sigma / max_sigma
        
        if sigma_ratio > 0.3:  # 只在高噪声阶段应用引导
            # 计算文本引导
            guidance_model.model.to(device)
            guidance_model.model.half()  # 确保引导模型也使用half精度
            
            try:
                # 将输入转换为适合SD2.1的格式
                # input shape: [batch*frames, channels, height, width]
                batch_size = input.shape[0] // num_frames // 2  # 考虑CFG的2倍
                
                # 处理单帧进行文本引导
                frame_guidance = torch.zeros_like(input)
                
                # 转换sigma到timestep
                from sgm.modules.diffusionmodules.sampling_utils import to_neg_log_sigma
                t = to_neg_log_sigma(sigma)
                if t.dim() == 0:
                    t = t.unsqueeze(0)
                
                # 确保时间步的数据类型正确
                t = t.to(target_dtype)
                
                # 分帧处理以节省显存
                for i in range(0, input.shape[0], 2):  # 每次处理2帧（CFG的正负条件）
                    if i + 1 < input.shape[0]:
                        frame_pair = input[i:i+2]  # [2, C, H, W]
                        
                        # 重要：确保时间步张量的维度匹配frame_pair
                        if t.shape[0] != frame_pair.shape[0]:
                            t_frame = t[:frame_pair.shape[0]]  # 截取匹配的维度
                        else:
                            t_frame = t
                        
                        t_frame = t_frame.to(frame_pair.dtype)
                        
                        try:
                            # 使用文本条件
                            noise_pred_text = guidance_model.model(frame_pair, t_frame, c=text_c)
                            noise_pred_uncond = guidance_model.model(frame_pair, t_frame, c=uc_text)
                            
                            # 计算引导
                            guidance = noise_pred_text - noise_pred_uncond
                            
                            # 智能缩放引导强度
                            svd_frame_pred = svd_prediction[i:i+2]
                            
                            # 计算相似度
                            cos_sim = torch.nn.functional.cosine_similarity(
                                guidance.flatten(), svd_frame_pred.flatten(), dim=0
                            )
                            
                            # 自适应引导强度
                            if cos_sim > 0:
                                guidance_strength = min(0.2, guidance_scale * cos_sim.item() * (1 - sigma_ratio))
                            else:
                                guidance_strength = 0.05 * guidance_scale * (1 - sigma_ratio)
                            
                            frame_guidance[i:i+2] = guidance * guidance_strength
                            
                        except Exception as e:
                            print(f"[WARNING] 帧 {i} 引导失败: {e}")
                            frame_guidance[i:i+2] = 0
                
                # 应用时间一致性约束
                print(f"[INFO] 应用时间一致性约束...")
                frame_guidance = apply_temporal_consistency_constraint(
                    frame_guidance, svd_prediction, num_frames, consistency_weight=0.3
                )
                
                # 应用引导
                guided_prediction = svd_prediction + frame_guidance
                
            except Exception as e:
                print(f"[WARNING] 文本引导失败，使用纯SVD: {e}")
                guided_prediction = svd_prediction
            
            guidance_model.model.cpu()
        else:
            # 低噪声阶段不应用引导，保持SVD的精细控制
            guided_prediction = svd_prediction
        
        model.model.cpu()
        model.denoiser.cpu()
        torch.cuda.empty_cache()

        return guided_prediction
    
    # 5. 使用SVD原生采样器进行采样
    model.model.to(device)
    samples_z = model.sampler(guided_denoiser, randn, cond=c, uc=uc)
    model.model.cpu()
    
    # 6. 解码
    model.first_stage_model.to(device)
    model.first_stage_model.half()  # 确保VAE解码器也使用half精度
    model.en_and_decode_n_samples_a_time = decoding_t
    
    # 确保samples_z是half精度
    if samples_z.dtype != torch.float16:
        samples_z = samples_z.half()
    
    samples_x = model.decode_first_stage(samples_z)
    model.first_stage_model.cpu()
    
    # 转换为正确的格式：SVD返回的是 [batch*frames, channels, height, width]
    # 需要转换为 [batch, channels, frames, height, width]
    samples = rearrange(samples_x, "(b t) c h w -> b c t h w", t=num_frames, b=1)
    
    torch.cuda.empty_cache()
    return samples


def get_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input_path",
        type=str,
        default="assets/test_image.png",
        help="Path to the input image or video",
    )
    parser.add_argument("--version", type=str, default="svd_xt", help="svd, svd_xt, sv3d_u, or sv3d_p")
    parser.add_argument("--num_frames", type=int, default=None)
    parser.add_argument("--num_steps", type=int, default=None)
    parser.add_argument("--output_folder", type=str, default="outputs/")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--fps_id", type=int, default=6)
    parser.add_argument("--motion_bucket_id", type=int, default=127)
    parser.add_argument("--cond_aug", type=float, default=0.02)
    parser.add_argument("--seed", type=int, default=23)
    parser.add_argument(
        "--decoding_t", type=int, default=2, help="Number of frames decoded at a time! Lower for less VRAM."
    )
    parser.add_argument("--resize", action="store_true")
    # New arguments for text guidance
    parser.add_argument(
        "--text_prompt",
        type=str,
        default=None,
        help="Text prompt to guide the video generation",
    )
    parser.add_argument(
        "--guidance_model_ckpt",
        type=str,
        default="checkpoints/v2-1_512-ema-pruned.safetensors",
        help="Path to the guidance text-to-image model checkpoint",
    )
    parser.add_argument(
        "--guidance_model_config",
        type=str,
        default="configs/inference/sd_2_1.yaml",
        help="Path to the guidance text-to-image model config",
    )
    parser.add_argument(
        "--guidance_scale",
        type=float,
        default=5.0,
        help="Scale of the text guidance",
    )
    parser.add_argument(
        "--img_size",
        type=int,
        default=None,
        help="Resize input image to this size (square). If None, use original size. Lower for less VRAM.",
    )
    return parser


def main():
    parser = get_parser()
    opt, unknown = parser.parse_known_args()
    torch.manual_seed(opt.seed)

    # Load SVD Model - 使用与原始代码相同的方式
    if opt.config is None:
        if opt.version == "svd":
            config_path = "scripts/sampling/configs/svd.yaml"
        elif opt.version == "svd_xt":
            # SVD-XT uses the same config as SVD
            config_path = "scripts/sampling/configs/svd.yaml"
        elif opt.version == "svd_xt_1_1":
            config_path = "scripts/sampling/configs/svd_xt_1_1.yaml"
        elif opt.version == "svd_image_decoder":
            config_path = "scripts/sampling/configs/svd_image_decoder.yaml"
        elif opt.version == "svd_xt_image_decoder":
            config_path = "scripts/sampling/configs/svd_xt_image_decoder.yaml"
        elif "sv3d" in opt.version:
            if opt.version == "sv3d_u":
                config_path = "scripts/sampling/configs/sv3d_u.yaml"
            elif opt.version == "sv3d_p":
                config_path = "scripts/sampling/configs/sv3d_p.yaml"
            else:
                raise ValueError(f"Version {opt.version} not supported.")
        else:
            raise ValueError("Not a valid version!")
    else:
        config_path = opt.config

    # 使用与原始SVD代码相同的模型加载方式
    config = OmegaConf.load(config_path)
    
    # 修复checkpoint路径
    model_path = f"checkpoints/{opt.version}.safetensors"
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Checkpoint not found at {model_path}")

    # 更新配置中的checkpoint路径
    config.model.params.ckpt_path = model_path
    
    # 设置设备相关的配置
    if opt.device == "cuda":
        config.model.params.conditioner_config.params.emb_models[
            0
        ].params.open_clip_embedding_config.params.init_device = opt.device

    # 设置采样器配置
    if "xt" in opt.version:
        default_num_frames = 25
    else:
        default_num_frames = 14
    num_frames = default(opt.num_frames, default_num_frames)
    
    default_num_steps = 25
    num_steps = default(opt.num_steps, default_num_steps)
    
    config.model.params.sampler_config.params.verbose = False
    config.model.params.sampler_config.params.num_steps = num_steps
    config.model.params.sampler_config.params.guider_config.params.num_frames = num_frames
    
    # 创建模型
    if opt.device == "cuda":
        with torch.device(opt.device):
            model = instantiate_from_config(config.model).to(opt.device).eval()
    else:
        model = instantiate_from_config(config.model).to(opt.device).eval()
    
    # 模型权重已经在instantiate_from_config中加载了，所以不需要再次加载
    model.half()

    # 现在采样器应该正确初始化了
    print(f"Model sampler: {model.sampler}")
    print(f"Sampler type: {type(model.sampler)}")

    model.conditioner.cpu()
    model.first_stage_model.cpu()
    torch.cuda.empty_cache()

    # Load Guidance Model (Text-to-Image)
    print(f"Loading guidance model from {opt.guidance_model_ckpt}")
    guidance_config = OmegaConf.load(opt.guidance_model_config)
    guidance_model = instantiate_from_config(guidance_config.model)
    guidance_state_dict = load_file(opt.guidance_model_ckpt, device="cpu")
    guidance_model.load_state_dict(
        guidance_state_dict, strict=False
    )
    guidance_model = guidance_model.to(opt.device)
    guidance_model.eval().half()  # 使用half()节省显存

    # The guidance model's VAE is not used in this script, so we can offload it immediately
    # to save a significant amount of VRAM.
    guidance_model.first_stage_model.cpu()
    torch.cuda.empty_cache()

    # Load and prepare image
    image = Image.open(opt.input_path).convert("RGB")
    if opt.img_size is not None:
        W, H = opt.img_size, opt.img_size
        # 强制调整为正方形
        image = image.resize((W, H))
        print(f"Resizing input image to {W}x{H}")
    else:
        W, H = image.size

    # 确保尺寸是64的倍数
    if H % 64 != 0 or W % 64 != 0:
        width, height = map(lambda x: x - x % 64, (W, H))
        image = image.resize((width, height))
        print(f"Adjusting image size from {W}x{H} to {width}x{height} (64 alignment)")
        W, H = width, height

    image_tensor = ToTensor()(image)
    image_tensor = image_tensor * 2.0 - 1.0
    image_tensor = image_tensor.unsqueeze(0).to(opt.device).half()
    
    # 重要：确保图像张量的尺寸是正确的
    print(f"[DEBUG] Final image_tensor shape: {image_tensor.shape}")
    print(f"[DEBUG] Target size: {W}x{H}")
    
    # 验证图像张量的形状
    assert image_tensor.shape[-2:] == (H, W), f"Image tensor shape {image_tensor.shape} doesn't match target {(H, W)}"
    
    # Use the model's conditioner to properly generate all conditioning embeddings
    # This ensures compatibility with the model's expected input format
    value_dict = {}
    value_dict["cond_frames_without_noise"] = image_tensor
    value_dict["motion_bucket_id"] = opt.motion_bucket_id
    value_dict["fps_id"] = opt.fps_id
    value_dict["cond_aug"] = opt.cond_aug
    value_dict["cond_frames"] = image_tensor + opt.cond_aug * torch.randn_like(image_tensor)
    
    print(f"[DEBUG] value_dict cond_frames_without_noise shape: {value_dict['cond_frames_without_noise'].shape}")
    print(f"[DEBUG] value_dict cond_frames shape: {value_dict['cond_frames'].shape}")
    
    # Generate proper conditioning using the model's conditioner
    model.conditioner.to(opt.device)
    with torch.no_grad():
        from scripts.sampling.simple_video_sample import get_unique_embedder_keys_from_conditioner, get_batch
        batch, batch_uc = get_batch(
            get_unique_embedder_keys_from_conditioner(model.conditioner),
            value_dict,
            [1, num_frames],
            T=num_frames,
            device=opt.device,
        )
        
        print(f"[DEBUG] batch keys: {list(batch.keys())}")
        for k, v in batch.items():
            if isinstance(v, torch.Tensor):
                print(f"[DEBUG] batch[{k}] shape: {v.shape}")
        
        c, uc = model.conditioner.get_unconditional_conditioning(
            batch,
            batch_uc=batch_uc,
            force_uc_zero_embeddings=[
                "cond_frames",
                "cond_frames_without_noise",
            ],
        )
        
        print(f"[DEBUG] c keys: {list(c.keys())}")
        for k, v in c.items():
            if isinstance(v, torch.Tensor):
                print(f"[DEBUG] c[{k}] shape: {v.shape}")
        
        # Extract the conditioning for our guided sampling
        cond = c.copy()
        
        # Manually encode the image using the SVD model's VAE for c_concat
        model.first_stage_model.to(opt.device)
        cond_image_latents = model.encode_first_stage(image_tensor)
        model.first_stage_model.cpu()
        
        # 重要：确保条件图像潜在特征的空间维度与输入噪声匹配
        print(f"[DEBUG] Original cond_image_latents shape: {cond_image_latents.shape}")
        print(f"[DEBUG] Expected noise shape: {(1, 4, num_frames, H // 8, W // 8)}")
        
        # 检查并调整空间维度
        target_h, target_w = H // 8, W // 8
        if cond_image_latents.shape[-2:] != (target_h, target_w):
            print(f"[WARNING] Resizing cond_image_latents from {cond_image_latents.shape[-2:]} to {(target_h, target_w)}")
            cond_image_latents = torch.nn.functional.interpolate(
                cond_image_latents, 
                size=(target_h, target_w), 
                mode='bilinear', 
                align_corners=False
            )
        
        print(f"[DEBUG] Final cond_image_latents shape: {cond_image_latents.shape}")
        cond["c_concat"] = cond_image_latents
    
    model.conditioner.cpu()

    # SVD uses a VAE with 8x downsampling factor, not the scale_factor
    F = 8  # VAE downsampling factor
    # For SVD, the initial noise should have 4 channels (VAE latent channels)
    # The model expects 8 total channels (4 noise + 4 concat), but we only generate 4 channels of noise
    latent_channels = 4  # VAE latent space channels
    shape = (
        1,
        latent_channels,
        num_frames,
        H // F,
        W // F,
    )

    # Now, we call our new guided sampling function
    if opt.text_prompt:
        print(f"Starting guided sampling with prompt: '{opt.text_prompt}'")
        samples = do_guided_sample(
            model,
            guidance_model,
            opt.text_prompt,
            "",  # empty negative prompt
            opt.guidance_scale,
            value_dict,  # 传递原始的value_dict，而不是处理过的cond
            num_frames,
            num_steps,
            shape,
            device=opt.device,
            decoding_t=opt.decoding_t,
        )
    else:
        # Fallback to original if no prompt is given
        print("No text prompt provided. Falling back to original sampling.")
        # The creation of "cond_frames" is now handled above for both cases.
        with torch.no_grad():
            samples = do_sample(
                model,
                cond,
                num_frames,
                opt.num_steps,
                shape,
                decoding_t=opt.decoding_t,
            )

    os.makedirs(opt.output_folder, exist_ok=True)
    base_count = len(glob(os.path.join(opt.output_folder, "*.mp4")))
    video_path = os.path.join(opt.output_folder, f"{base_count:06d}.mp4")
    gif_path = os.path.join(opt.output_folder, f"{base_count:06d}.gif")

    from scripts.demo.sv4d_helpers import save_video

    # Convert samples to the format expected by save_video
    # samples shape: [B, C, T, H, W] -> list of [B, C, H, W]
    samples_list = [samples[:, :, t, :, :] for t in range(samples.shape[2])]

    # Save as MP4 and GIF
    save_video(video_path, samples_list, fps=10)
    save_video(gif_path, samples_list, fps=10)


if __name__ == "__main__":
    main() 