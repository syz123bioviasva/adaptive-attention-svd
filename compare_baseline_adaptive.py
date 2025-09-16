#!/usr/bin/env python3
"""
Baseline vs Adaptive 质量指标直接对比
"""

import json
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from pathlib import Path

class QualityComparison:
    def __init__(self):
        self.output_dir = Path("final_quality_comparison")
        self.output_dir.mkdir(exist_ok=True)
        
        plt.style.use('default')
        plt.rcParams['font.size'] = 12
    
    def load_data(self):
        """加载baseline和adaptive数据"""
        # 加载baseline数据
        with open("baseline/results/quality/final_quality_report.json", "r") as f:
            baseline_data = json.load(f)
        
        baseline_metrics = baseline_data["overall_metrics"]
        
        # 加载baseline aesthetic score数据
        baseline_aesthetic_df = pd.read_csv("baseline_aesthetic_results/baseline_aesthetic_scores.csv")
        baseline_metrics["aesthetic_score"] = {
            "mean": baseline_aesthetic_df['aesthetic_score'].mean(),
            "std": baseline_aesthetic_df['aesthetic_score'].std(),
            "min": baseline_aesthetic_df['aesthetic_score'].min(),
            "max": baseline_aesthetic_df['aesthetic_score'].max(),
            "median": baseline_aesthetic_df['aesthetic_score'].median(),
            "count": len(baseline_aesthetic_df)
        }
        
        # 加载adaptive数据 (从我们刚才的结果)
        adaptive_df = pd.read_csv("plan_metrics_results_40.csv")
        
        return baseline_metrics, adaptive_df
    
    def create_comparison_table(self, baseline_metrics, adaptive_df):
        """创建对比表格"""
        # 映射指标名称
        comparison_data = []
        
        # LPIPS-Video对比
        comparison_data.append({
            'Metric': 'LPIPS-Video',
            'Baseline_Mean': baseline_metrics['lpips_video']['mean'],
            'Baseline_Std': baseline_metrics['lpips_video']['std'], 
            'Baseline_Count': baseline_metrics['lpips_video']['count'],
            'Adaptive_Mean': adaptive_df['lpips_video'].mean(),
            'Adaptive_Std': adaptive_df['lpips_video'].std(),
            'Adaptive_Count': len(adaptive_df),
            'Improvement': ((baseline_metrics['lpips_video']['mean'] - adaptive_df['lpips_video'].mean()) / baseline_metrics['lpips_video']['mean']) * 100,
            'Better_When': 'Lower'
        })
        
        # SSIM对比  
        comparison_data.append({
            'Metric': 'SSIM',
            'Baseline_Mean': baseline_metrics['ssim']['mean'],
            'Baseline_Std': baseline_metrics['ssim']['std'],
            'Baseline_Count': baseline_metrics['ssim']['count'], 
            'Adaptive_Mean': adaptive_df['ssim'].mean(),
            'Adaptive_Std': adaptive_df['ssim'].std(),
            'Adaptive_Count': len(adaptive_df),
            'Improvement': ((adaptive_df['ssim'].mean() - baseline_metrics['ssim']['mean']) / baseline_metrics['ssim']['mean']) * 100,
            'Better_When': 'Higher'
        })
        
        # PSNR对比
        comparison_data.append({
            'Metric': 'PSNR', 
            'Baseline_Mean': baseline_metrics['psnr']['mean'],
            'Baseline_Std': baseline_metrics['psnr']['std'],
            'Baseline_Count': baseline_metrics['psnr']['count'],
            'Adaptive_Mean': adaptive_df['psnr'].mean(),
            'Adaptive_Std': adaptive_df['psnr'].std(), 
            'Adaptive_Count': len(adaptive_df),
            'Improvement': ((adaptive_df['psnr'].mean() - baseline_metrics['psnr']['mean']) / baseline_metrics['psnr']['mean']) * 100,
            'Better_When': 'Higher'
        })
        
        # Aesthetic Score对比
        comparison_data.append({
            'Metric': 'Aesthetic Score',
            'Baseline_Mean': baseline_metrics['aesthetic_score']['mean'],
            'Baseline_Std': baseline_metrics['aesthetic_score']['std'],
            'Baseline_Count': baseline_metrics['aesthetic_score']['count'],
            'Adaptive_Mean': adaptive_df['aesthetic_score'].mean(),
            'Adaptive_Std': adaptive_df['aesthetic_score'].std(),
            'Adaptive_Count': len(adaptive_df),
            'Improvement': ((adaptive_df['aesthetic_score'].mean() - baseline_metrics['aesthetic_score']['mean']) / baseline_metrics['aesthetic_score']['mean']) * 100,
            'Better_When': 'Higher'
        })
        
        return pd.DataFrame(comparison_data)
    
    def create_visualizations(self, baseline_metrics, adaptive_df):
        """创建可视化对比"""
        
        # 1. 指标对比柱状图 - 2x2布局显示4个主要指标
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        fig.suptitle('Baseline vs Adaptive Quality Metrics Comparison', fontsize=16, fontweight='bold')
        
        # LPIPS-Video对比 (越低越好)
        ax1 = axes[0, 0]
        metrics = ['Baseline', 'Adaptive']
        lpips_values = [baseline_metrics['lpips_video']['mean'], adaptive_df['lpips_video'].mean()]
        lpips_std = [baseline_metrics['lpips_video']['std'], adaptive_df['lpips_video'].std()]
        
        bars1 = ax1.bar(metrics, lpips_values, yerr=lpips_std, capsize=5, 
                       color=['#ff7f0e', '#2ca02c'], alpha=0.8)
        ax1.set_title('LPIPS-Video (Lower is Better)')
        ax1.set_ylabel('LPIPS Score')
        
        # 添加数值标签
        for bar, val in zip(bars1, lpips_values):
            ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01, 
                    f'{val:.3f}', ha='center', va='bottom')
        
        # SSIM对比 (越高越好)
        ax2 = axes[0, 1] 
        ssim_values = [baseline_metrics['ssim']['mean'], adaptive_df['ssim'].mean()]
        ssim_std = [baseline_metrics['ssim']['std'], adaptive_df['ssim'].std()]
        
        bars2 = ax2.bar(metrics, ssim_values, yerr=ssim_std, capsize=5,
                       color=['#ff7f0e', '#2ca02c'], alpha=0.8)
        ax2.set_title('SSIM (Higher is Better)')
        ax2.set_ylabel('SSIM Score')
        
        for bar, val in zip(bars2, ssim_values):
            ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                    f'{val:.3f}', ha='center', va='bottom')
        
        # PSNR对比 (越高越好)
        ax3 = axes[1, 0]
        psnr_values = [baseline_metrics['psnr']['mean'], adaptive_df['psnr'].mean()]
        psnr_std = [baseline_metrics['psnr']['std'], adaptive_df['psnr'].std()]
        
        bars3 = ax3.bar(metrics, psnr_values, yerr=psnr_std, capsize=5,
                       color=['#ff7f0e', '#2ca02c'], alpha=0.8)
        ax3.set_title('PSNR (Higher is Better)')
        ax3.set_ylabel('PSNR (dB)')
        
        for bar, val in zip(bars3, psnr_values):
            ax3.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                    f'{val:.1f}', ha='center', va='bottom')
        
        # Aesthetic Score对比 (现在两个模型都有数据)
        ax4 = axes[1, 1]
        aesthetic_values = [baseline_metrics['aesthetic_score']['mean'], adaptive_df['aesthetic_score'].mean()]
        aesthetic_std = [baseline_metrics['aesthetic_score']['std'], adaptive_df['aesthetic_score'].std()]
        
        bars4 = ax4.bar(metrics, aesthetic_values, yerr=aesthetic_std, capsize=5,
                       color=['#ff7f0e', '#2ca02c'], alpha=0.8)
        ax4.set_title('Aesthetic Score (Higher is Better)')
        ax4.set_ylabel('Aesthetic Score')
        
        for bar, val in zip(bars4, aesthetic_values):
            ax4.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02,
                    f'{val:.3f}', ha='center', va='bottom')
        
        plt.tight_layout()
        plt.savefig(self.output_dir / "quality_metrics_comparison.png", dpi=300, bbox_inches='tight')
        plt.close()
        
        # 2. 改进百分比图
        fig, ax = plt.subplots(figsize=(10, 6))
        
        comparison_df = self.create_comparison_table(baseline_metrics, adaptive_df)
        
        metrics_names = comparison_df['Metric'].tolist()
        improvements = comparison_df['Improvement'].tolist()
        colors = ['green' if imp > 0 else 'red' for imp in improvements]
        
        bars = ax.barh(metrics_names, improvements, color=colors, alpha=0.7)
        ax.set_xlabel('Improvement (%)')
        ax.set_title('Quality Improvement: Adaptive vs Baseline\n(Positive = Better)')
        ax.axvline(x=0, color='black', linestyle='-', alpha=0.3)
        
        # 添加数值标签
        for bar, val in zip(bars, improvements):
            ax.text(val + (1 if val > 0 else -1), bar.get_y() + bar.get_height()/2,
                   f'{val:.1f}%', va='center', ha='left' if val > 0 else 'right')
        
        plt.tight_layout()
        plt.savefig(self.output_dir / "improvement_percentage.png", dpi=300, bbox_inches='tight')
        plt.close()
    
    def generate_report(self, baseline_metrics, adaptive_df):
        """生成最终对比报告"""
        comparison_df = self.create_comparison_table(baseline_metrics, adaptive_df)
        
        report = f"""# Final Quality Comparison Report

Generated: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}

## Executive Summary

### Dataset Size
- **Baseline**: {baseline_metrics['lpips_video']['count']} videos
- **Adaptive**: {len(adaptive_df)} videos

## Detailed Quality Comparison

| Metric | Baseline Mean±Std | Adaptive Mean±Std | Improvement | Status |
|--------|------------------|------------------|-------------|---------|"""

        for _, row in comparison_df.iterrows():
            status = "✅ Better" if row['Improvement'] > 0 else "❌ Worse" if row['Improvement'] < 0 else "➖ Same"
            report += f"""
| {row['Metric']} | {row['Baseline_Mean']:.3f}±{row['Baseline_Std']:.3f} | {row['Adaptive_Mean']:.3f}±{row['Adaptive_Std']:.3f} | {row['Improvement']:.1f}% | {status} |"""

        report += f"""

## Key Findings

### 🎯 Performance vs Quality Trade-off Analysis

**Speed Improvement**: 10.5% faster (from previous analysis)

**Quality Changes**:
- **LPIPS-Video**: {comparison_df.loc[0, 'Improvement']:.1f}% {'improvement' if comparison_df.loc[0, 'Improvement'] > 0 else 'degradation'} (Lower is better)
- **SSIM**: {comparison_df.loc[1, 'Improvement']:.1f}% {'improvement' if comparison_df.loc[1, 'Improvement'] > 0 else 'degradation'} (Higher is better)  
- **PSNR**: {comparison_df.loc[2, 'Improvement']:.1f}% {'improvement' if comparison_df.loc[2, 'Improvement'] > 0 else 'degradation'} (Higher is better)

### 📊 Statistical Significance
- Sample sizes: Baseline ({baseline_metrics['lpips_video']['count']}) vs Adaptive ({len(adaptive_df)})
- Need t-test for statistical significance validation

### 🏆 Overall Assessment

"""
        
        # 计算总体评估
        positive_improvements = sum(1 for _, row in comparison_df.iterrows() if row['Improvement'] > 0)
        total_metrics = len(comparison_df)
        
        if positive_improvements >= total_metrics * 0.67:
            report += "✅ **SUCCESS**: Adaptive model shows significant quality improvements while being 10.5% faster!"
        elif positive_improvements >= total_metrics * 0.33:
            report += "✅ **BALANCED**: Adaptive model maintains acceptable quality while achieving 10.5% speed improvement!"
        else:
            report += "⚠️ **TRADE-OFF**: Speed improvement comes with quality degradation - need further optimization!"
        
        report += f"""

### 💡 Recommendations

1. **For Production**: {'Deploy adaptive model' if positive_improvements >= 2 else 'Continue optimization before deployment'}
2. **For Research**: Focus on {'fine-tuning quality' if positive_improvements >= 2 else 'fundamental architecture improvements'}
3. **Next Steps**: Run statistical significance tests and expand sample size

### 📈 Unique Adaptive Metrics

| Metric | Mean | Std | Interpretation |
|--------|------|-----|----------------|
| CLIP-Image Score | {adaptive_df['clip_image_score'].mean():.3f} | {adaptive_df['clip_image_score'].std():.3f} | Text-image alignment |
| Aesthetic Score | {adaptive_df['aesthetic_score'].mean():.3f} | {adaptive_df['aesthetic_score'].std():.3f} | Visual appeal |

"""
        
        # 保存报告
        with open(self.output_dir / "final_comparison_report.md", "w") as f:
            f.write(report)
        
        # 保存CSV
        comparison_df.to_csv(self.output_dir / "quality_comparison_table.csv", index=False)
        
        print("📊 Final comparison report generated!")
        return comparison_df

def main():
    comparator = QualityComparison()
    
    # 加载数据
    baseline_metrics, adaptive_df = comparator.load_data()
    
    # 生成对比表格
    comparison_df = comparator.generate_report(baseline_metrics, adaptive_df)
    
    # 创建可视化
    comparator.create_visualizations(baseline_metrics, adaptive_df)
    
    print("✅ Quality comparison complete!")
    print(f"📁 Results saved in: {comparator.output_dir}")

if __name__ == "__main__":
    main() 