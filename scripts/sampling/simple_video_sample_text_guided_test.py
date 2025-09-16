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
    # 1. PREPARE CONDITIONS
    # Image condition from SVD
    # The `cond` dict returned by SVD's conditioner is already what the U-Net needs.
    # cond["c_concat"] = [cond["c_concat"][0]]  # Use only the image conditioning

    # Text conditions from Guidance Model
    guidance_model.conditioner.to(device)

    with torch.autocast(device):
        # 简化的文本条件处理
        batch_pos = {"txt": [prompt]}
        batch_neg = {"txt": [negative_prompt]}
        
        text_c = guidance_model.conditioner(batch_pos)
        uc_text = guidance_model.conditioner(batch_neg)
        
        # 修复可能的形状问题
        if isinstance(text_c, dict) and 'crossattn' in text_c:
            crossattn_shape = text_c['crossattn'].shape
            if len(crossattn_shape) == 3 and crossattn_shape[0] == crossattn_shape[1] == 77:
                text_c['crossattn'] = text_c['crossattn'][0:1, :, :]
        
        if isinstance(uc_text, dict) and 'crossattn' in uc_text:
            crossattn_shape = uc_text['crossattn'].shape
            if len(crossattn_shape) == 3 and crossattn_shape[0] == crossattn_shape[1] == 77:
                uc_text['crossattn'] = uc_text['crossattn'][0:1, :, :]
        
        # Ensure text conditions have the correct dtype
        if isinstance(text_c, dict):
            for k, v in text_c.items():
                if isinstance(v, torch.Tensor):
                    text_c[k] = v.half()
        
        if isinstance(uc_text, dict):
            for k, v in uc_text.items():
                if isinstance(v, torch.Tensor):
                    uc_text[k] = v.half()

    # Offload text encoder after use
    guidance_model.conditioner.cpu()
    torch.cuda.empty_cache()

    # 2. SAMPLING SETUP
    # To save VRAM, explicitly move the guidance model's U-Net to CPU before allocating
    # the large initial noise tensor 'x'. It will be moved back to GPU inside the loop when needed.
    guidance_model.model.cpu()
    torch.cuda.empty_cache()

    sampler_config = {
        "target": "sgm.modules.diffusionmodules.sampling.EulerEDMSampler",
        "params": {
            "num_steps": num_steps,
            "discretization_config": {
                "target": "sgm.modules.diffusionmodules.discretizer.EDMDiscretization",
            },
        },
    }
    sampler = instantiate_from_config(OmegaConf.create(sampler_config))
    sigmas = sampler.discretization(sampler.num_steps)
    sigmas = sigmas.to(device)
    x = torch.randn(shape, device=device).half() * sigmas[0]

    # 3. THE GUIDED SAMPLING LOOP
    for i in tqdm(range(sampler.num_steps), desc="Guided Sampling"):
        sigma_hat, sigma_prev = sigmas[i], sigmas[i + 1]
        
        # Ensure sigma values have the correct batch dimension and dtype
        batch_size = x.shape[0]
        sigma_hat_batch = sigma_hat.expand(batch_size).to(device).to(x.dtype)
        sigma_prev_batch = sigma_prev.expand(batch_size).to(device).to(x.dtype)

        # --- SVD's Turn ---
        # 确保指导模型完全卸载
        guidance_model.model.cpu()
        guidance_model.conditioner.cpu()
        torch.cuda.empty_cache()
        
        model.model.to(device)
        model.conditioner.to(device)  # SVD需要conditioner来处理条件

        # Create a copy of value_dict for this iteration to avoid modifying the original
        cond_dict = value_dict.copy()
        
        # Fix vector condition batch dimension and dtype to match x
        if "vector" in cond_dict and cond_dict["vector"].shape[0] != x.shape[0]:
            # The vector condition has shape [num_frames, features], but we need [batch_size, features]
            # Take the first frame's vector or average across frames
            if cond_dict["vector"].shape[0] == num_frames:
                # Average across frames to get a single vector per batch
                cond_dict["vector"] = cond_dict["vector"].mean(dim=0, keepdim=True)
        
        # Ensure vector condition has the same dtype as x
        if "vector" in cond_dict:
            if cond_dict["vector"].dtype != x.dtype:
                cond_dict["vector"] = cond_dict["vector"].to(x.dtype)
        
        if "c_concat" in cond_dict:
            # c_concat should be rearranged to match the SVD expected format
            # Original: [B, C, T, H, W] -> Expected: [B*T, C, H, W]
            c_concat_tensor = cond_dict["c_concat"]
            print(f"[DEBUG] Processing c_concat, original shape: {c_concat_tensor.shape}")
            if c_concat_tensor.dim() == 5:  # [B, C, T, H, W]
                c_concat_rearranged = rearrange(c_concat_tensor, "b c t h w -> (b t) c h w", t=num_frames)
            else:
                # If it's already 4D, assume it needs to be repeated for frames
                c_concat_rearranged = repeat(c_concat_tensor, "b c h w -> (b t) c h w", t=num_frames)
            cond_dict["c_concat"] = c_concat_rearranged.to(device).half()
            print(f"[DEBUG] c_concat final shape: {cond_dict['c_concat'].shape}, dtype: {cond_dict['c_concat'].dtype}")
        if "concat" in cond_dict:
            concat_tensor = cond_dict["concat"]
            
            # Follow the original SVD pattern for concat tensor processing
            # Original SVD code does: repeat -> rearrange to flatten batch and time dimensions
            if concat_tensor.dim() == 4:  # [B, C, H, W] - spatial tensor from VideoPredictionEmbedderWithEncoder
                B, C, H, W = concat_tensor.shape
                target_H, target_W = x.shape[3], x.shape[4]  # Get target spatial dimensions from x
                
                # Resize concat tensor to match x's spatial dimensions if needed
                if H != target_H or W != target_W:
                    concat_tensor = torch.nn.functional.interpolate(
                        concat_tensor, size=(target_H, target_W), mode='bilinear', align_corners=False
                    )
                
                # Follow original SVD pattern: repeat then rearrange to flatten batch and time
                # [B, C, H, W] -> [B, T, C, H, W] -> [B*T, C, H, W]
                concat_expanded = repeat(concat_tensor, "b c h w -> b t c h w", t=num_frames)
                concat_final = rearrange(concat_expanded, "b t c h w -> (b t) c h w", t=num_frames)
                cond_dict["concat"] = concat_final

        # Ensure SVD model is on the correct device and precision
        model.model.to(device)
        model.model.half()
        
        with torch.no_grad():
            # For SVD model, we need to rearrange x to match the expected format
            # x is [B, C, T, H, W] but SVD expects [B*T, C, H, W]
            # However, we also need to duplicate for the 2 in image_only_indicator
            # So the final shape should be [2*B*T, C, H, W] = [2*1*14, C, H, W] = [28, C, H, W]
            x_svd = rearrange(x, "b c t h w -> (b t) c h w", t=num_frames)  # [14, C, H, W]
            x_svd = x_svd.repeat(2, 1, 1, 1)  # [28, C, H, W]
            
            # Also need to adjust sigma_hat_batch to match the new batch dimension
            sigma_hat_svd = sigma_hat_batch.repeat(num_frames * 2)  # [28]
            
            # Ensure all tensors have the correct dtype (half precision for GPU)
            x_svd = x_svd.to(device).half()
            sigma_hat_svd = sigma_hat_svd.to(device).half()
            
            # Process conditioning tensors
            # Also need to adjust vector condition to match the new batch dimension
            if "vector" in cond_dict:
                # The vector needs to match the batch dimension from image_only_indicator
                # image_only_indicator has shape [2, 14], so we need [2*14, 768] = [28, 768]
                vector_original = cond_dict["vector"]  # [1, 768]
                # First repeat for the 2 in image_only_indicator: [1, 768] -> [2, 768]
                vector_doubled = vector_original.repeat(2, 1)
                # Then repeat for each frame: [2, 768] -> [2*14, 768] = [28, 768]
                cond_dict["vector"] = vector_doubled.repeat(num_frames, 1).to(device).half()
            
            # Handle crossattn condition following the original SVD pattern
            if "crossattn" in cond_dict:
                # The crossattn needs to match the batch dimension from image_only_indicator
                # image_only_indicator has shape [2, 14], so we need [2*14, 1, 1024] = [28, 1, 1024]
                crossattn_original = cond_dict["crossattn"]  # [1, 1, 1024]
                # First repeat for the 2 in image_only_indicator: [1, 1, 1024] -> [2, 1, 1024]
                crossattn_doubled = crossattn_original.repeat(2, 1, 1)
                # Then repeat for each frame: [2, 1, 1024] -> [2*14, 1, 1024] = [28, 1, 1024]
                cond_dict["crossattn"] = crossattn_doubled.repeat(num_frames, 1, 1).to(device).half()
            
            # Ensure concat tensor is also in the correct dtype and batch dimension
            if "concat" in cond_dict:
                # concat also needs to match the batch dimension of 28
                concat_tensor = cond_dict["concat"]  # [14, 4, 72, 72]
                concat_tensor = concat_tensor.repeat(2, 1, 1, 1)  # [28, 4, 72, 72]
                cond_dict["concat"] = concat_tensor.to(device).half()
            
            # Add additional model inputs as in the original SVD code
            additional_model_inputs = {}
            additional_model_inputs["image_only_indicator"] = torch.zeros(2, num_frames).to(device)
            additional_model_inputs["num_video_frames"] = num_frames
            
            denoised_svd = model.denoiser(model.model, x_svd, sigma_hat_svd, cond_dict, **additional_model_inputs)
            # Rearrange back to [B, C, T, H, W] format
            # denoised_svd is [28, C, H, W], we need to take only the first half [14, C, H, W] and reshape to [1, C, 14, H, W]
            denoised_svd = denoised_svd[:num_frames]  # Take first 14 frames from [28, C, H, W] -> [14, C, H, W]
            denoised_svd = rearrange(denoised_svd, "(b t) c h w -> b c t h w", t=num_frames, b=x.shape[0])
            noise_pred_svd = (x - denoised_svd) / sigma_hat_batch.view(-1, 1, 1, 1, 1)

        # --- Guidance Model's Turn ---
        print(f"[显存监控] SVD推理完成后: {torch.cuda.memory_allocated()/1024**3:.2f} GB allocated, {torch.cuda.memory_reserved()/1024**3:.2f} GB reserved")
        
        # 更激进的显存清理
        model.model.cpu()
        model.conditioner.cpu()
        model.first_stage_model.cpu()
        del denoised_svd  # 删除SVD推理的结果张量，但保留noise_pred_svd用于后续计算
        torch.cuda.empty_cache()
        
        print(f"[显存监控] SVD模型卸载后: {torch.cuda.memory_allocated()/1024**3:.2f} GB allocated, {torch.cuda.memory_reserved()/1024**3:.2f} GB reserved")
        
        guidance_model.model.to(device)
        guidance_model.conditioner.cpu()  # 确保文本编码器也在CPU上
        
        print(f"[显存监控] 指导模型加载后: {torch.cuda.memory_allocated()/1024**3:.2f} GB allocated, {torch.cuda.memory_reserved()/1024**3:.2f} GB reserved")
        
        # 设置PyTorch内存分配优化
        import os
        os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'max_split_size_mb:128'
        torch.cuda.set_per_process_memory_fraction(0.95)  # 限制显存使用

        # Add error handling for SD2.1 compatibility issues
        try:
            with torch.no_grad():
                v_guidance_total = torch.zeros_like(x)
                # Convert sigma to timestep for the guidance model
                # SD models expect timesteps, not sigma values
                from sgm.modules.diffusionmodules.sampling_utils import to_neg_log_sigma
                t = to_neg_log_sigma(sigma_hat)
                # Make sure t is properly shaped for the guidance model
                if t.dim() == 0:
                    t = t.unsqueeze(0)

                # Process frames in smaller batches to save memory
                batch_size = 1  # Process 1 frame at a time to minimize memory usage
                for batch_start in range(0, x.shape[2], batch_size):
                    batch_end = min(batch_start + batch_size, x.shape[2])
                    
                    for f in range(batch_start, batch_end):
                        x_frame = x[:, :, f, :, :].half()  # Keep half precision for efficiency
                        t_frame = t.expand(x_frame.shape[0]).half()  # Ensure half precision
                        
                        # 关键修复：不要强制调整分辨率，而是使用SVD的原生分辨率
                        # SD2.1虽然训练在32x32，但可以处理其他分辨率
                        current_h, current_w = x_frame.shape[-2], x_frame.shape[-1]
                        
                        print(f"[DEBUG] Processing frame {f}, shape: {x_frame.shape}")
                        
                        # 不再强制调整到32x32，保持SVD的56x56分辨率
                        x_frame_processed = x_frame
                        
                        try:
                            # SD2.1 expects the full conditioning dict, not just the tensor
                            noise_pred_uncond = guidance_model.model(x_frame_processed, t_frame, c=uc_text)
                            noise_pred_text = guidance_model.model(x_frame_processed, t_frame, c=text_c)
                            
                            # 计算文本引导，但要控制其强度以避免数值爆炸
                            v_guidance = noise_pred_text - noise_pred_uncond
                            
                            # 关键修复：智能引导策略
                            # 1. 计算引导信号的RMS (Root Mean Square)
                            guidance_rms = torch.sqrt(torch.mean(v_guidance ** 2))
                            # 2. 计算SVD噪声预测的RMS作为参考
                            svd_rms = torch.sqrt(torch.mean(noise_pred_svd[:, :, f, :, :] ** 2))
                            
                            # 3. 语义引导策略：只保留引导信号中与SVD预测"方向一致"的部分
                            # 这样可以增强语义而不是替换图像内容
                            svd_frame = noise_pred_svd[:, :, f, :, :]
                            
                            # 计算引导信号与SVD预测的余弦相似度
                            cos_sim = torch.nn.functional.cosine_similarity(
                                v_guidance.flatten(), svd_frame.flatten(), dim=0
                            )
                            
                            # 只保留与SVD预测方向一致的引导信号（余弦相似度 > 0）
                            if cos_sim > 0:
                                # 引导信号与SVD一致，可以应用但要限制强度
                                scale_factor = min(0.3, svd_rms / guidance_rms) if guidance_rms > 0 else 0.3
                                v_guidance = v_guidance * scale_factor * cos_sim.item()
                            else:
                                # 引导信号与SVD冲突，大幅降低强度或忽略
                                scale_factor = 0.1 if guidance_rms > 0 else 0.0
                                v_guidance = v_guidance * scale_factor
                            
                            print(f"[DEBUG] Frame {f}: cos_sim={cos_sim:.3f}, scale={scale_factor:.3f}")
                            
                        except Exception as e:
                            print(f"[WARNING] Frame {f} guidance failed: {e}")
                            # 如果单帧失败，使用零引导
                            v_guidance = torch.zeros_like(x_frame_processed)
                        
                        v_guidance_total[:, :, f, :, :] = v_guidance.to(x.dtype)
                        
                        # Clear intermediate tensors to save memory
                        del x_frame, x_frame_processed, t_frame
                    
                    # Clear cache after each batch
                    torch.cuda.empty_cache()
        except Exception as e:
            print(f"[WARNING] 文本引导失败，回退到纯SVD生成: {e}")
            # If text guidance fails, just use SVD prediction without guidance
            v_guidance_total = torch.zeros_like(x)
            guidance_scale = 0.0  # Disable guidance

        # --- Combine Predictions & Step ---
        # If text guidance failed, just use SVD prediction
        if guidance_scale == 0.0:
            noise_pred_guided = noise_pred_svd
        else:
            noise_pred_guided = noise_pred_svd + guidance_scale * v_guidance_total
        denoised_final = x - noise_pred_guided * sigma_hat_batch.view(-1, 1, 1, 1, 1)
        # Manual Euler step since we're doing custom guided sampling
        from sgm.modules.diffusionmodules.sampling_utils import to_d
        from sgm.util import append_dims
        d = to_d(x, sigma_hat_batch.view(-1, 1, 1, 1, 1), denoised_final)
        dt = append_dims(sigma_prev_batch - sigma_hat_batch, x.ndim)
        x = x + dt * d

    # 4. DECODE VIDEO (Chunk-wise to save VRAM)
    model.first_stage_model.to(device)
    x = x.to(device)
    
    # Reshape for video decoding: [B, C, T, H, W] -> [B*T, C, H, W]
    b, c, t, h, w = x.shape
    x_reshaped = rearrange(x, "b c t h w -> (b t) c h w")
    
    # Decode in chunks to save memory
    model.en_and_decode_n_samples_a_time = decoding_t
    samples_reshaped = model.decode_first_stage(x_reshaped)
    
    # Reshape back to video format: [B*T, C, H, W] -> [B, C, T, H, W]
    samples = rearrange(samples_reshaped, "(b t) c h w -> b c t h w", b=b, t=t)
    
    model.first_stage_model.cpu()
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

    # Load SVD Model
    if opt.config is None:
        if opt.version == "svd":
            config_path = "configs/inference/svd.yaml"
        elif opt.version == "svd_xt":
            # SVD-XT uses the same config as SVD
            config_path = "configs/inference/svd.yaml"
        elif opt.version == "svd_xt_1_1":
            config_path = "configs/inference/svd_xt_1_1.yaml"
        elif opt.version == "svd_image_decoder":
            config_path = "configs/inference/svd_image_decoder.yaml"
        elif opt.version == "svd_xt_image_decoder":
            config_path = "configs/inference/svd_xt_image_decoder.yaml"
        elif "sv3d" in opt.version:
            if opt.version == "sv3d_u":
                config_path = "configs/inference/sv3d_u.yaml"
            elif opt.version == "sv3d_p":
                config_path = "configs/inference/sv3d_p.yaml"
            else:
                raise ValueError(f"Version {opt.version} not supported.")
        else:
            raise ValueError("Not a valid version!")
    else:
        config_path = opt.config

    config = OmegaConf.load(config_path)
    model = instantiate_from_config(config.model)
    model_path = f"checkpoints/{opt.version}.safetensors"
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Checkpoint not found at {model_path}")

    state_dict = load_file(model_path, device="cpu")
    model.load_state_dict(state_dict)
    model.to(opt.device)
    model.eval().half()

    # We set num_steps in the sampler, not directly on the model
    # if opt.num_steps is not None:
    #     model.scheduler_config.params.num_steps = opt.num_steps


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
    else:
        W, H = image.size

    if H % 64 != 0 or W % 64 != 0:
        width, height = map(lambda x: x - x % 64, (W, H))
        image = image.resize((width, height))
        print(f"Resizing input image from {W}x{H} to {width}x{height}")
        W, H = width, height

    image_tensor = ToTensor()(image)
    image_tensor = image_tensor * 2.0 - 1.0
    image_tensor = image_tensor.unsqueeze(0).to(opt.device).half()
    
    # Define latent shape first
    if "xt" in opt.version:
        default_num_frames = 25
    else:
        default_num_frames = 14
    num_frames = default(opt.num_frames, default_num_frames)
    
    # Use the model's conditioner to properly generate all conditioning embeddings
    # This ensures compatibility with the model's expected input format
    value_dict = {}
    value_dict["cond_frames_without_noise"] = image_tensor
    value_dict["motion_bucket_id"] = opt.motion_bucket_id
    value_dict["fps_id"] = opt.fps_id
    value_dict["cond_aug"] = opt.cond_aug
    value_dict["cond_frames"] = image_tensor + opt.cond_aug * torch.randn_like(image_tensor)
    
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
        c, uc = model.conditioner.get_unconditional_conditioning(
            batch,
            batch_uc=batch_uc,
            force_uc_zero_embeddings=[
                "cond_frames",
                "cond_frames_without_noise",
            ],
        )
        
        # Extract the conditioning for our guided sampling
        cond = c.copy()
        
        # Manually encode the image using the SVD model's VAE for c_concat
        model.first_stage_model.to(opt.device)
        cond_image_latents = model.encode_first_stage(image_tensor)
        model.first_stage_model.cpu()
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
            cond,
            num_frames,
            opt.num_steps if opt.num_steps is not None else 25,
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