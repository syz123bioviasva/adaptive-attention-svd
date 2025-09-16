import argparse
import os
import torch
import clip
import cv2
import numpy as np
from PIL import Image
from torchvision import transforms
import matplotlib.pyplot as plt
from pathlib import Path
import json


class CLIPVideoEvaluator:
    def __init__(self, device="cuda"):
        self.device = device
        # 加载CLIP模型
        self.model, self.preprocess = clip.load("ViT-B/32", device=device)
        print(f"CLIP模型已加载到 {device}")
    
    def load_video_frames(self, video_path):
        """从视频文件加载所有帧"""
        cap = cv2.VideoCapture(video_path)
        frames = []
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            # 转换BGR到RGB
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frames.append(Image.fromarray(frame_rgb))
        
        cap.release()
        print(f"从 {video_path} 加载了 {len(frames)} 帧")
        return frames
    
    def calculate_frame_text_similarity(self, frame, text_prompt):
        """计算单帧与文本的CLIP相似度"""
        # 预处理图像
        image = self.preprocess(frame).unsqueeze(0).to(self.device)
        
        # 编码文本
        text = clip.tokenize([text_prompt]).to(self.device)
        
        with torch.no_grad():
            # 获取特征
            image_features = self.model.encode_image(image)
            text_features = self.model.encode_text(text)
            
            # 归一化特征
            image_features = image_features / image_features.norm(dim=-1, keepdim=True)
            text_features = text_features / text_features.norm(dim=-1, keepdim=True)
            
            # 计算余弦相似度
            similarity = torch.cosine_similarity(image_features, text_features).item()
        
        return similarity
    
    def evaluate_video_text_alignment(self, video_path, text_prompt):
        """评估整个视频与文本的对齐程度"""
        frames = self.load_video_frames(video_path)
        
        if not frames:
            raise ValueError(f"无法从 {video_path} 加载帧")
        
        similarities = []
        print(f"正在计算 {len(frames)} 帧的CLIP相似度...")
        
        for i, frame in enumerate(frames):
            similarity = self.calculate_frame_text_similarity(frame, text_prompt)
            similarities.append(similarity)
            if (i + 1) % 5 == 0:
                print(f"已处理 {i + 1}/{len(frames)} 帧")
        
        # 计算统计指标
        mean_similarity = np.mean(similarities)
        std_similarity = np.std(similarities)
        min_similarity = np.min(similarities)
        max_similarity = np.max(similarities)
        
        # 计算时间一致性（相似度的稳定性）
        temporal_consistency = 1.0 - std_similarity  # 标准差越小，一致性越好
        
        results = {
            'video_path': video_path,
            'text_prompt': text_prompt,
            'mean_similarity': mean_similarity,
            'std_similarity': std_similarity,
            'min_similarity': min_similarity,
            'max_similarity': max_similarity,
            'temporal_consistency': temporal_consistency,
            'frame_similarities': similarities,
            'num_frames': len(frames)
        }
        
        return results
    
    def compare_videos(self, video_paths, text_prompt, labels=None):
        """比较多个视频与同一文本的相似度"""
        if labels is None:
            labels = [f"Video {i+1}" for i in range(len(video_paths))]
        
        all_results = []
        
        for video_path, label in zip(video_paths, labels):
            print(f"\n评估 {label}: {video_path}")
            try:
                results = self.evaluate_video_text_alignment(video_path, text_prompt)
                results['label'] = label
                all_results.append(results)
            except Exception as e:
                print(f"评估 {video_path} 时出错: {e}")
        
        return all_results
    
    def plot_similarity_curves(self, results_list, save_path=None):
        """绘制相似度曲线图"""
        plt.figure(figsize=(12, 8))
        
        for results in results_list:
            similarities = results['frame_similarities']
            label = results.get('label', results['video_path'])
            frames = range(1, len(similarities) + 1)
            
            plt.plot(frames, similarities, marker='o', label=f"{label} (均值: {results['mean_similarity']:.3f})")
        
        plt.xlabel('帧数')
        plt.ylabel('CLIP相似度')
        plt.title(f'视频-文本相似度对比\n文本提示: "{results_list[0]["text_prompt"]}"')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.ylim(0, 1)
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"图表已保存到: {save_path}")
        
        plt.show()
    
    def generate_report(self, results_list, save_path=None):
        """生成评估报告"""
        report = {
            'evaluation_summary': {
                'text_prompt': results_list[0]['text_prompt'],
                'num_videos': len(results_list),
                'evaluation_date': str(pd.Timestamp.now())
            },
            'results': []
        }
        
        print("\n" + "="*50)
        print("CLIP相似度评估报告")
        print("="*50)
        print(f"文本提示: {results_list[0]['text_prompt']}")
        print(f"评估视频数量: {len(results_list)}")
        print("-"*50)
        
        for results in results_list:
            label = results.get('label', os.path.basename(results['video_path']))
            
            print(f"\n{label}:")
            print(f"  平均相似度: {results['mean_similarity']:.4f}")
            print(f"  标准差: {results['std_similarity']:.4f}")
            print(f"  最小值: {results['min_similarity']:.4f}")
            print(f"  最大值: {results['max_similarity']:.4f}")
            print(f"  时间一致性: {results['temporal_consistency']:.4f}")
            print(f"  帧数: {results['num_frames']}")
            
            # 添加到报告
            report['results'].append({
                'label': label,
                'video_path': results['video_path'],
                'mean_similarity': results['mean_similarity'],
                'std_similarity': results['std_similarity'],
                'min_similarity': results['min_similarity'],
                'max_similarity': results['max_similarity'],
                'temporal_consistency': results['temporal_consistency'],
                'num_frames': results['num_frames']
            })
        
        # 找出最佳视频
        best_video = max(results_list, key=lambda x: x['mean_similarity'])
        most_consistent = max(results_list, key=lambda x: x['temporal_consistency'])
        
        print(f"\n最佳文本对齐: {best_video.get('label', 'Unknown')} (相似度: {best_video['mean_similarity']:.4f})")
        print(f"最佳时间一致性: {most_consistent.get('label', 'Unknown')} (一致性: {most_consistent['temporal_consistency']:.4f})")
        
        if save_path:
            with open(save_path, 'w', encoding='utf-8') as f:
                json.dump(report, f, ensure_ascii=False, indent=2)
            print(f"\n报告已保存到: {save_path}")
        
        return report


def main():
    parser = argparse.ArgumentParser(description="CLIP相似度评估工具")
    parser.add_argument("--video_paths", nargs='+', required=True, help="视频文件路径")
    parser.add_argument("--text_prompt", type=str, required=True, help="文本提示")
    parser.add_argument("--labels", nargs='+', help="视频标签")
    parser.add_argument("--output_dir", type=str, default="outputs/evaluation", help="输出目录")
    parser.add_argument("--device", type=str, default="cuda", help="设备")
    
    args = parser.parse_args()
    
    # 创建输出目录
    os.makedirs(args.output_dir, exist_ok=True)
    
    # 初始化评估器
    evaluator = CLIPVideoEvaluator(device=args.device)
    
    # 评估视频
    results = evaluator.compare_videos(args.video_paths, args.text_prompt, args.labels)
    
    if results:
        # 生成报告
        report_path = os.path.join(args.output_dir, "clip_evaluation_report.json")
        evaluator.generate_report(results, report_path)
        
        # 绘制相似度曲线
        plot_path = os.path.join(args.output_dir, "similarity_curves.png")
        evaluator.plot_similarity_curves(results, plot_path)
        
        print(f"\n评估完成！结果保存在: {args.output_dir}")
    else:
        print("没有成功评估任何视频")


if __name__ == "__main__":
    # 添加pandas导入（用于时间戳）
    try:
        import pandas as pd
    except ImportError:
        import datetime
        class pd:
            class Timestamp:
                @staticmethod
                def now():
                    return datetime.datetime.now()
    
    main() 