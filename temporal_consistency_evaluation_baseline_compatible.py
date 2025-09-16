#!/usr/bin/env python3
"""
视频时间一致性评估脚本 - 与基线模型兼容版本
确保与基线模型使用相同的指标计算方法

Usage:
    python temporal_consistency_evaluation_baseline_compatible.py --num_videos 100
"""

import os
import argparse
import json
import cv2
import numpy as np
import torch
import torch.nn.functional as F
from pathlib import Path
import pandas as pd
from datetime import datetime
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')

# LPIPS import
try:
    import lpips
    from torchvision import transforms
    from PIL import Image
    LPIPS_AVAILABLE = True
except ImportError:
    print("Warning: LPIPS not available. Frame-LPIPS will be skipped.")
    LPIPS_AVAILABLE = False


class TemporalConsistencyEvaluator:
    """视频时间一致性评估器 - 与基线模型兼容版本"""
    
    def __init__(self, device='cuda' if torch.cuda.is_available() else 'cpu'):
        self.device = device
        
        # 初始化LPIPS模型
        if LPIPS_AVAILABLE:
            self.lpips_model = lpips.LPIPS(net='alex').to(device)
            self.lpips_model.eval()
            print(f"LPIPS model loaded on {device}")
        else:
            self.lpips_model = None
    
    def load_video_frames(self, video_path):
        """加载视频帧"""
        cap = cv2.VideoCapture(str(video_path))
        frames = []
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            # 转换BGR到RGB
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frames.append(frame)
        
        cap.release()
        return frames
    
    def preprocess_frame_for_lpips(self, frame):
        """为LPIPS计算预处理帧 - 与基线模型一致"""
        # 转换为PIL图像然后到tensor
        frame_pil = Image.fromarray(frame)
        frame_tensor = transforms.ToTensor()(frame_pil)
        
        # LPIPS期望输入范围为[-1, 1]
        frame_tensor = frame_tensor * 2.0 - 1.0
        
        return frame_tensor.unsqueeze(0).to(self.device)
    
    def calculate_frame_lpips(self, frames):
        """计算相邻帧之间的LPIPS距离 - 与基线模型一致"""
        if not LPIPS_AVAILABLE or self.lpips_model is None:
            return []
        
        if len(frames) < 2:
            return []
        
        lpips_scores = []
        
        with torch.no_grad():
            for i in range(len(frames) - 1):
                try:
                    # 预处理帧
                    frame1 = self.preprocess_frame_for_lpips(frames[i])
                    frame2 = self.preprocess_frame_for_lpips(frames[i + 1])
                    
                    # 计算LPIPS
                    lpips_score = self.lpips_model(frame1, frame2)
                    lpips_scores.append(float(lpips_score.item()))
                except Exception as e:
                    print(f"LPIPS计算错误: {e}")
                    continue
        
        return lpips_scores
    
    def calculate_temporal_smoothness(self, frames):
        """计算时间平滑度 - 与基线模型一致（基于像素差异的平均值）"""
        if len(frames) < 2:
            return 0.0
        
        smoothness_scores = []
        
        try:
            for i in range(len(frames) - 1):
                # 计算相邻帧的像素差异
                frame1 = frames[i].astype(np.float32)
                frame2 = frames[i + 1].astype(np.float32)
                
                # 计算帧差的L2范数 - 与基线模型一致
                frame_diff = np.sqrt(np.mean((frame1 - frame2) ** 2))
                smoothness_scores.append(float(frame_diff))
        except Exception as e:
            print(f"时间平滑度计算错误: {e}")
            return 0.0
        
        return float(np.mean(smoothness_scores)) if smoothness_scores else 0.0
    
    def calculate_pixel_variance(self, frames):
        """计算像素方差 - 与基线模型一致（相邻帧像素差异的方差）"""
        if len(frames) < 2:
            return 0.0
        
        try:
            variances = []
            for i in range(len(frames) - 1):
                frame1 = frames[i].astype(np.float32)
                frame2 = frames[i + 1].astype(np.float32)
                
                # 计算像素差异的方差 - 与基线模型一致
                diff = frame1 - frame2
                variance = float(np.var(diff))
                variances.append(variance)
            
            return float(np.mean(variances)) if variances else 0.0
        except Exception:
            return 0.0
    
    def calculate_edge_consistency(self, frames):
        """计算边缘一致性 - 与基线模型一致（边缘差异的平均值，越低越好）"""
        if len(frames) < 2:
            return 0.0
        
        try:
            edge_diffs = []
            for i in range(len(frames) - 1):
                # 转换为灰度图
                gray1 = cv2.cvtColor(frames[i], cv2.COLOR_RGB2GRAY)
                gray2 = cv2.cvtColor(frames[i + 1], cv2.COLOR_RGB2GRAY)
                
                # 计算边缘 - 与基线模型一致
                edges1 = cv2.Canny(gray1, 50, 150)
                edges2 = cv2.Canny(gray2, 50, 150)
                
                # 计算边缘差异 - 与基线模型一致
                edge_diff = float(np.mean(np.abs(edges1.astype(np.float32) - edges2.astype(np.float32))))
                edge_diffs.append(edge_diff)
            
            return float(np.mean(edge_diffs)) if edge_diffs else 0.0
        except Exception:
            return 0.0
    
    def evaluate_video(self, video_path):
        """评估单个视频的时间一致性"""
        try:
            frames = self.load_video_frames(video_path)
            
            if len(frames) < 2:
                return {
                    'video_path': str(video_path),
                    'frame_count': len(frames),
                    'frame_lpips': 0.0,
                    'temporal_smoothness': 0.0,
                    'pixel_variance': 0.0,
                    'edge_consistency': 0.0,
                    'status': 'failed_insufficient_frames'
                }
            
            results = {
                'video_path': str(video_path),
                'frame_count': len(frames),
                'frame_lpips': 0.0,
                'temporal_smoothness': 0.0,
                'pixel_variance': 0.0,
                'edge_consistency': 0.0,
                'status': 'success'
            }
            
            # 计算Frame-LPIPS
            if LPIPS_AVAILABLE:
                lpips_scores = self.calculate_frame_lpips(frames)
                results['frame_lpips'] = float(np.mean(lpips_scores)) if lpips_scores else 0.0
                results['std_frame_lpips'] = float(np.std(lpips_scores)) if lpips_scores else 0.0
            
            # 计算其他指标
            results['temporal_smoothness'] = float(self.calculate_temporal_smoothness(frames))
            results['pixel_variance'] = float(self.calculate_pixel_variance(frames))
            results['edge_consistency'] = float(self.calculate_edge_consistency(frames))
            
            return results
            
        except Exception as e:
            print(f"Error processing {video_path}: {e}")
            return {
                'video_path': str(video_path),
                'frame_count': 0,
                'frame_lpips': 0.0,
                'temporal_smoothness': 0.0,
                'pixel_variance': 0.0,
                'edge_consistency': 0.0,
                'status': f'failed_{str(e)[:50]}'
            }


def find_video_files(base_dir, num_videos=None):
    """查找视频文件"""
    video_files = []
    base_path = Path(base_dir)
    
    # 遍历video_xxxx文件夹
    video_dirs = sorted([d for d in base_path.iterdir() if d.is_dir() and d.name.startswith('video_')])
    
    for video_dir in video_dirs:
        adaptive_dir = video_dir / 'adaptive'
        if adaptive_dir.exists():
            # 查找mp4文件
            mp4_files = list(adaptive_dir.glob('*.mp4'))
            for mp4_file in mp4_files:
                video_files.append(mp4_file)
                
        # 如果达到指定数量则停止
        if num_videos and len(video_files) >= num_videos:
            video_files = video_files[:num_videos]
            break
    
    return video_files


def save_results(results, output_dir):
    """保存评估结果"""
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    # 保存详细JSON结果
    json_file = output_path / f"adaptive_temporal_consistency_baseline_compatible_{timestamp}.json"
    with open(json_file, 'w', encoding='utf-8') as f:
        json.dump({
            'evaluation_info': {
                'timestamp': timestamp,
                'total_videos': len(results),
                'successful_evaluations': len([r for r in results if r is not None and r['status'] == 'success']),
                'metrics_compatibility': '与基线模型完全一致',
                'metrics': [
                    'frame_lpips (相邻帧LPIPS距离) - 越低越好',
                    'temporal_smoothness (时间平滑度-像素差异平均值) - 越低越好',
                    'pixel_variance (像素方差-相邻帧差异方差) - 适中最好',
                    'edge_consistency (边缘一致性-边缘差异平均值) - 越低越好'
                ]
            },
            'results': results
        }, f, indent=2, ensure_ascii=False)
    
    # 创建汇总CSV
    valid_results = [r for r in results if r is not None and r['status'] == 'success']
    summary_data = []
    for result in valid_results:
        summary_row = {
            'video_path': result['video_path'],
            'frame_count': result['frame_count'],
            'temporal_smoothness': result['temporal_smoothness'],
            'pixel_variance': result['pixel_variance'],
            'edge_consistency': result['edge_consistency']
        }
        
        if 'frame_lpips' in result:
            summary_row['frame_lpips'] = result['frame_lpips']
        
        summary_data.append(summary_row)
    
    csv_file = output_path / f"adaptive_temporal_consistency_baseline_compatible_{timestamp}.csv"
    df = pd.DataFrame(summary_data)
    df.to_csv(csv_file, index=False, encoding='utf-8-sig')
    
    # 生成统计报告
    generate_statistics_report(df, output_path, timestamp)
    
    return json_file, csv_file


def generate_statistics_report(df, output_dir, timestamp):
    """生成统计报告"""
    if df.empty:
        return
    
    # 创建可视化
    plt.style.use('seaborn-v0_8')
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    fig.suptitle('自适应模型时间一致性评估结果 (与基线兼容)', fontsize=16, fontweight='bold')
    
    # 时间平滑度分布
    axes[0, 0].hist(df['temporal_smoothness'], bins=30, alpha=0.7, color='skyblue', edgecolor='black')
    axes[0, 0].set_title('时间平滑度分布 (越低越好)')
    axes[0, 0].set_xlabel('时间平滑度')
    axes[0, 0].set_ylabel('频次')
    axes[0, 0].grid(True, alpha=0.3)
    
    # 像素方差分布
    axes[0, 1].hist(df['pixel_variance'], bins=30, alpha=0.7, color='lightgreen', edgecolor='black')
    axes[0, 1].set_title('像素方差分布 (适中最好)')
    axes[0, 1].set_xlabel('像素方差')
    axes[0, 1].set_ylabel('频次')
    axes[0, 1].grid(True, alpha=0.3)
    
    # 边缘一致性分布
    axes[1, 0].hist(df['edge_consistency'], bins=30, alpha=0.7, color='salmon', edgecolor='black')
    axes[1, 0].set_title('边缘一致性分布 (越低越好)')
    axes[1, 0].set_xlabel('边缘一致性')
    axes[1, 0].set_ylabel('频次')
    axes[1, 0].grid(True, alpha=0.3)
    
    # Frame-LPIPS分布（如果可用）
    if 'frame_lpips' in df.columns:
        axes[1, 1].hist(df['frame_lpips'], bins=30, alpha=0.7, color='gold', edgecolor='black')
        axes[1, 1].set_title('Frame-LPIPS分布 (越低越好)')
        axes[1, 1].set_xlabel('Frame-LPIPS')
        axes[1, 1].set_ylabel('频次')
        axes[1, 1].grid(True, alpha=0.3)
    else:
        axes[1, 1].text(0.5, 0.5, 'Frame-LPIPS\n不可用', ha='center', va='center', 
                       transform=axes[1, 1].transAxes, fontsize=14)
        axes[1, 1].set_title('Frame-LPIPS分布')
    
    plt.tight_layout()
    
    # 保存图片
    plot_file = output_dir / f"adaptive_temporal_consistency_baseline_compatible_{timestamp}.png"
    plt.savefig(plot_file, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()
    
    # 生成文本报告
    report_file = output_dir / f"adaptive_temporal_consistency_baseline_compatible_{timestamp}.md"
    with open(report_file, 'w', encoding='utf-8') as f:
        f.write("# 自适应模型时间一致性评估报告 (与基线兼容版本)\n\n")
        f.write(f"**评估时间**: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
        f.write(f"**评估视频数量**: {len(df)}\n\n")
        
        f.write("## ⚠️ 重要说明\n\n")
        f.write("**本评估采用与基线模型完全一致的计算方法，确保结果可比较：**\n\n")
        f.write("- **Frame-LPIPS**: 相邻帧之间的感知距离（越小越好）\n")
        f.write("- **Temporal Smoothness**: 像素差异平均值（越小越好）\n")
        f.write("- **Pixel Variance**: 相邻帧差异的方差（适中最好）\n")
        f.write("- **Edge Consistency**: 边缘差异平均值（越小越好）⚠️\n\n")
        
        f.write("## 统计结果\n\n")
        f.write("| 指标 | 平均值 | 标准差 | 最小值 | 最大值 |\n")
        f.write("|------|--------|--------|--------|--------|\n")
        
        for metric in ['temporal_smoothness', 'pixel_variance', 'edge_consistency']:
            if metric in df.columns:
                f.write(f"| {metric} | {df[metric].mean():.4f} | {df[metric].std():.4f} | {df[metric].min():.4f} | {df[metric].max():.4f} |\n")
        
        if 'frame_lpips' in df.columns:
            f.write(f"| frame_lpips | {df['frame_lpips'].mean():.4f} | {df['frame_lpips'].std():.4f} | {df['frame_lpips'].min():.4f} | {df['frame_lpips'].max():.4f} |\n")

    print(f"\n评估报告已保存到: {report_file}")
    print(f"可视化图表已保存到: {plot_file}")


def main():
    parser = argparse.ArgumentParser(description='视频时间一致性评估工具 - 与基线模型兼容版本')
    parser.add_argument('--input_dir', type=str, default='/root/autodl-tmp/generative-models/batch_adaptive_results',
                        help='输入视频文件夹路径')
    parser.add_argument('--num_videos', type=int, default=None,
                        help='评估视频数量（默认评估所有视频）')
    parser.add_argument('--output_dir', type=str, default='/root/autodl-tmp/generative-models/temporal_evaluation_results_baseline_compatible',
                        help='结果输出文件夹')
    parser.add_argument('--device', type=str, default='auto',
                        choices=['auto', 'cuda', 'cpu'], help='计算设备')
    
    args = parser.parse_args()
    
    # 设备选择
    if args.device == 'auto':
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    else:
        device = args.device
    
    print(f"🔧 使用设备: {device}")
    print(f"📂 输入目录: {args.input_dir}")
    print(f"📊 评估视频数量: {args.num_videos if args.num_videos else '全部'}")
    print(f"💾 输出目录: {args.output_dir}")
    print(f"⚠️  注意: 使用与基线模型完全一致的计算方法")
    
    # 查找视频文件
    print("\n正在查找视频文件...")
    video_files = find_video_files(args.input_dir, args.num_videos)
    print(f"找到 {len(video_files)} 个视频文件")
    
    if not video_files:
        print("未找到视频文件！请检查输入目录。")
        return
    
    # 初始化评估器
    evaluator = TemporalConsistencyEvaluator(device=device)
    
    # 评估视频
    print("\n开始评估视频时间一致性...")
    results = []
    
    for video_file in tqdm(video_files, desc="评估进度"):
        result = evaluator.evaluate_video(video_file)
        results.append(result)
    
    # 过滤有效结果
    valid_results = [r for r in results if r is not None and r['status'] == 'success']
    print(f"\n成功评估 {len(valid_results)} 个视频")
    
    if not valid_results:
        print("没有成功评估的视频！")
        return
    
    # 保存结果
    print("\n正在保存结果...")
    json_file, csv_file = save_results(results, args.output_dir)
    
    print(f"\n✅ 评估完成！")
    print(f"📄 详细结果: {json_file}")
    print(f"📊 汇总结果: {csv_file}")
    
    # 显示简要统计
    df = pd.read_csv(csv_file)
    print(f"\n=== 评估结果简要统计 (与基线兼容) ===")
    print(f"评估视频数量: {len(df)}")
    print(f"TemporalSmoothness (时间平滑度): {df['temporal_smoothness'].mean():.2f} ± {df['temporal_smoothness'].std():.2f} (越低越好)")
    print(f"PixelVariance (像素方差): {df['pixel_variance'].mean():.2f} ± {df['pixel_variance'].std():.2f} (适中最好)")
    print(f"EdgeConsistency (边缘一致性): {df['edge_consistency'].mean():.2f} ± {df['edge_consistency'].std():.2f} (越低越好)")
    
    if 'frame_lpips' in df.columns:
        print(f"Frame-LPIPS (相邻帧LPIPS距离): {df['frame_lpips'].mean():.4f} ± {df['frame_lpips'].std():.4f} (越低越好)")


if __name__ == "__main__":
    main() 