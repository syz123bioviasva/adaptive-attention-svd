#!/usr/bin/env python3
"""
视频质量评测工具
评估baseline和adaptive模型生成的视频质量
"""

import json
import pandas as pd
import numpy as np
import cv2
import torch
import torchvision.transforms as transforms
from pathlib import Path
import matplotlib.pyplot as plt
from PIL import Image
import logging
from tqdm import tqdm
import os

# 设置日志
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class VideoQualityEvaluator:
    def __init__(self, output_dir="quality_evaluation_results"):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True)
        
        # 创建子目录
        (self.output_dir / "reports").mkdir(exist_ok=True)
        (self.output_dir / "visualizations").mkdir(exist_ok=True)
        
        self.results = []
        
    def find_video_pairs(self):
        """查找baseline和adaptive的视频对"""
        print("🔍 Scanning for video files...")
        
        # 扫描adaptive视频
        adaptive_dir = Path("batch_adaptive_results")
        adaptive_videos = {}
        
        for video_dir in adaptive_dir.glob("video_*"):
            if video_dir.is_dir():
                video_id = video_dir.name
                adaptive_subdir = video_dir / "adaptive"
                if adaptive_subdir.exists():
                    mp4_files = list(adaptive_subdir.glob("*.mp4"))
                    if mp4_files:
                        adaptive_videos[video_id] = mp4_files[0]
        
        print(f"   Found {len(adaptive_videos)} adaptive videos")
        
        # 扫描baseline视频（如果存在）
        baseline_dir = Path("baseline/results")
        baseline_videos = {}
        
        # 查找可能的baseline视频位置
        for subdir in baseline_dir.rglob("*"):
            if subdir.is_dir() and "video" in subdir.name.lower():
                mp4_files = list(subdir.glob("*.mp4"))
                if mp4_files:
                    video_id = subdir.name
                    baseline_videos[video_id] = mp4_files[0]
        
        print(f"   Found {len(baseline_videos)} baseline videos")
        
        return adaptive_videos, baseline_videos
    
    def extract_frames(self, video_path, max_frames=10):
        """从视频中提取帧"""
        frames = []
        cap = cv2.VideoCapture(str(video_path))
        
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if total_frames == 0:
            logger.warning(f"Could not read frames from {video_path}")
            return frames
        
        # 均匀采样帧
        frame_indices = np.linspace(0, total_frames-1, min(max_frames, total_frames), dtype=int)
        
        for frame_idx in frame_indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
            ret, frame = cap.read()
            if ret:
                # 转换BGR到RGB
                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                frames.append(frame_rgb)
        
        cap.release()
        return frames
    
    def calculate_frame_metrics(self, frames):
        """计算帧级质量指标"""
        if not frames or len(frames) < 2:
            return {}
        
        metrics = {
            'frame_count': len(frames),
            'resolution': frames[0].shape[:2],
            'brightness_mean': [],
            'brightness_std': [],
            'sharpness': [],
            'temporal_consistency': []
        }
        
        # 计算每帧的指标
        for i, frame in enumerate(frames):
            # 亮度
            gray = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
            brightness = np.mean(gray)
            metrics['brightness_mean'].append(brightness)
            metrics['brightness_std'].append(np.std(gray))
            
            # 清晰度 (Laplacian variance)
            sharpness = cv2.Laplacian(gray, cv2.CV_64F).var()
            metrics['sharpness'].append(sharpness)
            
            # 时间一致性 (与前一帧的差异)
            if i > 0:
                prev_gray = cv2.cvtColor(frames[i-1], cv2.COLOR_RGB2GRAY)
                diff = np.mean(np.abs(gray.astype(float) - prev_gray.astype(float)))
                metrics['temporal_consistency'].append(diff)
        
        # 计算统计量
        result = {
            'frame_count': metrics['frame_count'],
            'resolution_h': metrics['resolution'][0],
            'resolution_w': metrics['resolution'][1],
            'avg_brightness': np.mean(metrics['brightness_mean']),
            'brightness_stability': np.std(metrics['brightness_mean']),
            'avg_sharpness': np.mean(metrics['sharpness']),
            'sharpness_stability': np.std(metrics['sharpness']),
            'temporal_consistency': np.mean(metrics['temporal_consistency']) if metrics['temporal_consistency'] else 0,
            'temporal_stability': np.std(metrics['temporal_consistency']) if len(metrics['temporal_consistency']) > 1 else 0
        }
        
        return result
    
    def evaluate_single_video(self, video_path, video_id, model_type):
        """评估单个视频"""
        try:
            frames = self.extract_frames(video_path)
            if not frames:
                logger.warning(f"No frames extracted from {video_path}")
                return None
            
            metrics = self.calculate_frame_metrics(frames)
            
            result = {
                'video_id': video_id,
                'model_type': model_type,
                'video_path': str(video_path),
                'file_size_mb': video_path.stat().st_size / (1024*1024),
                **metrics
            }
            
            return result
            
        except Exception as e:
            logger.error(f"Error evaluating {video_path}: {e}")
            return None
    
    def run_quality_evaluation(self):
        """运行完整的质量评估"""
        print("🎬 Starting Video Quality Evaluation...")
        
        # 查找视频文件
        adaptive_videos, baseline_videos = self.find_video_pairs()
        
        all_results = []
        
        # 评估adaptive视频
        print(f"\n📊 Evaluating {len(adaptive_videos)} adaptive videos...")
        for video_id, video_path in tqdm(adaptive_videos.items(), desc="Adaptive videos"):
            result = self.evaluate_single_video(video_path, video_id, "Adaptive")
            if result:
                all_results.append(result)
        
        # 评估baseline视频（如果有）
        if baseline_videos:
            print(f"\n📊 Evaluating {len(baseline_videos)} baseline videos...")
            for video_id, video_path in tqdm(baseline_videos.items(), desc="Baseline videos"):
                result = self.evaluate_single_video(video_path, video_id, "Baseline")
                if result:
                    all_results.append(result)
        
        # 保存结果
        df = pd.DataFrame(all_results)
        if not df.empty:
            df.to_csv(self.output_dir / "video_quality_results.csv", index=False)
            print(f"\n💾 Results saved to {self.output_dir}/video_quality_results.csv")
            
            # 生成质量报告
            self.generate_quality_report(df)
            
        return df
    
    def generate_quality_report(self, df):
        """生成质量评估报告"""
        print("\n📝 Generating quality report...")
        
        # 按模型分组统计
        model_stats = df.groupby('model_type').agg({
            'avg_brightness': ['mean', 'std'],
            'avg_sharpness': ['mean', 'std'],
            'temporal_consistency': ['mean', 'std'],
            'file_size_mb': ['mean', 'std'],
            'frame_count': ['mean', 'std']
        }).round(3)
        
        # 创建可视化
        self.create_quality_visualizations(df)
        
        # 生成文本报告
        report_path = self.output_dir / "reports" / "quality_analysis_report.md"
        with open(report_path, 'w', encoding='utf-8') as f:
            f.write("# Video Quality Analysis Report\n\n")
            f.write(f"Generated: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
            
            f.write("## Overview\n\n")
            f.write(f"- Total videos analyzed: {len(df)}\n")
            for model in df['model_type'].unique():
                count = len(df[df['model_type'] == model])
                f.write(f"- {model} videos: {count}\n")
            
            f.write("\n## Quality Metrics Summary\n\n")
            f.write("| Model | Avg Brightness | Avg Sharpness | Temporal Consistency | File Size (MB) |\n")
            f.write("|-------|----------------|---------------|---------------------|----------------|\n")
            
            for model in df['model_type'].unique():
                model_data = df[df['model_type'] == model]
                f.write(f"| {model} | {model_data['avg_brightness'].mean():.1f}±{model_data['avg_brightness'].std():.1f} | ")
                f.write(f"{model_data['avg_sharpness'].mean():.0f}±{model_data['avg_sharpness'].std():.0f} | ")
                f.write(f"{model_data['temporal_consistency'].mean():.1f}±{model_data['temporal_consistency'].std():.1f} | ")
                f.write(f"{model_data['file_size_mb'].mean():.1f}±{model_data['file_size_mb'].std():.1f} |\n")
            
            # 如果有两种模型，添加对比分析
            if len(df['model_type'].unique()) >= 2:
                f.write("\n## Comparative Analysis\n\n")
                baseline_data = df[df['model_type'] == 'Baseline']
                adaptive_data = df[df['model_type'] == 'Adaptive']
                
                if not baseline_data.empty and not adaptive_data.empty:
                    metrics = ['avg_brightness', 'avg_sharpness', 'temporal_consistency']
                    for metric in metrics:
                        baseline_mean = baseline_data[metric].mean()
                        adaptive_mean = adaptive_data[metric].mean()
                        improvement = ((adaptive_mean - baseline_mean) / baseline_mean * 100) if baseline_mean != 0 else 0
                        f.write(f"- {metric}: {improvement:+.1f}% change\n")
        
        print(f"   Report saved to {report_path}")
    
    def create_quality_visualizations(self, df):
        """创建质量对比可视化"""
        if df.empty:
            return
        
        models = df['model_type'].unique()
        
        # 1. 质量指标对比
        metrics = ['avg_brightness', 'avg_sharpness', 'temporal_consistency', 'file_size_mb']
        metric_names = ['Brightness', 'Sharpness', 'Temporal Consistency', 'File Size (MB)']
        
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        axes = axes.flatten()
        
        for i, (metric, name) in enumerate(zip(metrics, metric_names)):
            for j, model in enumerate(models):
                model_data = df[df['model_type'] == model][metric].dropna()
                if not model_data.empty:
                    axes[i].hist(model_data, alpha=0.7, label=f'{model} (n={len(model_data)})', 
                                bins=20, density=True)
                    axes[i].axvline(model_data.mean(), linestyle='--', 
                                   label=f'{model} Mean: {model_data.mean():.2f}')
            
            axes[i].set_title(f'{name} Distribution')
            axes[i].set_xlabel(name)
            axes[i].set_ylabel('Density')
            axes[i].legend()
            axes[i].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(self.output_dir / "visualizations" / "quality_metrics_comparison.png", 
                   dpi=300, bbox_inches='tight')
        plt.close()
        
        # 2. 箱线图对比
        if len(models) >= 2:
            fig, axes = plt.subplots(2, 2, figsize=(15, 12))
            axes = axes.flatten()
            
            for i, (metric, name) in enumerate(zip(metrics, metric_names)):
                data_to_plot = []
                labels = []
                for model in models:
                    model_data = df[df['model_type'] == model][metric].dropna()
                    if not model_data.empty:
                        data_to_plot.append(model_data)
                        labels.append(f'{model}\n(n={len(model_data)})')
                
                if data_to_plot:
                    bp = axes[i].boxplot(data_to_plot, labels=labels, patch_artist=True)
                    colors = ['lightblue', 'lightcoral']
                    for patch, color in zip(bp['boxes'], colors):
                        patch.set_facecolor(color)
                        patch.set_alpha(0.7)
                
                axes[i].set_title(f'{name} Comparison')
                axes[i].set_ylabel(name)
                axes[i].grid(True, alpha=0.3)
            
            plt.tight_layout()
            plt.savefig(self.output_dir / "visualizations" / "quality_boxplot_comparison.png", 
                       dpi=300, bbox_inches='tight')
            plt.close()
        
        print(f"   Visualizations saved to {self.output_dir}/visualizations/")

def main():
    evaluator = VideoQualityEvaluator()
    results_df = evaluator.run_quality_evaluation()
    
    if not results_df.empty:
        print(f"\n✅ Quality evaluation complete!")
        print(f"📊 Analyzed {len(results_df)} videos")
        print(f"📁 Results saved to {evaluator.output_dir}/")
        
        # 显示简要统计
        print(f"\n📈 Quick Summary:")
        for model in results_df['model_type'].unique():
            model_data = results_df[results_df['model_type'] == model]
            print(f"   {model}: {len(model_data)} videos")
            print(f"      Avg Sharpness: {model_data['avg_sharpness'].mean():.0f}")
            print(f"      Temporal Consistency: {model_data['temporal_consistency'].mean():.1f}")
    else:
        print("❌ No videos found for evaluation!")

if __name__ == "__main__":
    main() 