# Comprehensive Adaptive Attention Framework for Efficient Video Diffusion Models

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/release/python-3100/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.1.2+-ee4c2c?logo=pytorch&logoColor=white)](https://pytorch.org/get-started/locally/)
[![CUDA](https://img.shields.io/badge/CUDA-11.8+-green.svg?logo=nvidia&logoColor=white)](https://developer.nvidia.com/cuda-downloads)

## 📖 Overview

This repository contains the official implementation of **"Comprehensive Adaptive Attention Framework with Multi-Strategy Optimization for Efficient Video Diffusion Models"** by YiZhi Sun from Northwestern Polytechnical University.

Our framework introduces an intelligent adaptive attention system that **dynamically selects optimal attention strategies** from a comprehensive library based on layer characteristics and input complexity, achieving significant improvements in both efficiency and quality for SVD-XT video generation.

### Key Achievements
- **10.5% reduction in inference time** with enhanced stability (16.8% variance reduction)
- **Dramatic quality improvements**: 88.4% better LPIPS-Video, 62.1% better SSIM, 55.8% better PSNR
- **12.3% improvement in edge consistency** for better temporal stability
- **Drop-in replacement** for existing SVD-XT architectures
- **Intelligent resource allocation** through adaptive gating mechanism

### Technical Innovation

Our framework integrates **7 different attention mechanisms** through an intelligent adaptive system:

```
Input → [Linear, Performer, Linformer, Flash, Multi-Scale, Temporal, Cross] → Adaptive Gating → Output
```

**Attention Library:**
- **Linear Attention**: O(n) complexity for efficiency
- **Performer Attention**: Random feature mapping with linear complexity  
- **Linformer Attention**: Low-rank projections for memory efficiency
- **Flash Attention**: IO-aware exact attention computation
- **Multi-Scale Attention**: Hierarchical feature processing
- **Temporal-Aware Attention**: Specialized temporal consistency modeling
- **Cross-Attention**: Multi-modal conditioning and feature interaction

## Installation

### Prerequisites
- Python 3.10+
- CUDA 11.8+
- GPU with ≥16GB VRAM (24GB recommended)
- PyTorch 2.1.2+

### Quick Setup

1. **Clone the repository**
```bash
git clone https://github.com/sunyizhi/adaptive-attention-svd.git
cd adaptive-attention-svd
```

2. **Environment setup**
```bash
conda create -n adaptive-svd python=3.10
conda activate adaptive-svd

# Install PyTorch with CUDA
pip install torch==2.1.2 torchvision==0.16.2 --index-url https://download.pytorch.org/whl/cu118

# Install dependencies
pip install -r requirements.txt
pip install -e .
```

### Key Dependencies
```text
torch>=2.1.2
diffusers>=0.21.4
omegaconf>=2.3.0
transformers>=4.25.1
opencv-python>=4.8.0
lpips>=0.1.4
scikit-image>=0.21.0
```

## Quick Start

### Basic Video Generation

```python
from integrate_adaptive_svd_simple import SimpleAdaptiveIntegrator
from PIL import Image

# Initialize the adaptive framework
integrator = SimpleAdaptiveIntegrator(device="cuda")

# Load input image
image = Image.open("input/example.jpg")

# Generate video with adaptive attention
video_path = integrator.generate_video(
    image=image,
    output_path="outputs/adaptive_video.mp4",
    num_frames=18,
    steps=25
)
```

### Command Line Usage

```bash
# Single video generation
python integrate_adaptive_svd_simple.py \
    --input_path "input/your_image.jpg" \
    --output_dir "outputs/" \
    --num_frames 18

# Batch processing
python batch_adaptive_test_simple.py \
    --input_dir "input/" \
    --output_dir "outputs/batch_results/" \
    --num_samples 100
```

## Experimental Results

### Performance Comparison (540 video samples)

| Metric | Baseline SVD-XT | Adaptive Framework | Improvement |
|--------|------------------|-------------------|-------------|
| **Generation Time (s)** | 103.98 ± 3.33 | 93.08 ± 2.77 | **-10.5%** |
| **LPIPS-Video** | 0.595 ± 0.089 | 0.069 ± 0.012 | **-88.4%** |
| **SSIM** | 0.422 ± 0.067 | 0.684 ± 0.045 | **+62.1%** |
| **PSNR (dB)** | 14.7 ± 2.1 | 22.9 ± 1.8 | **+55.8%** |
| **Edge Consistency** | 31.78 ± 22.67 | 27.88 ± 21.51 | **+12.3%** |
| **Aesthetic Score** | 0.698 ± 0.149 | 0.619 ± 0.174 | -11.3% |

### Temporal Consistency Analysis (100 video samples)

| Metric | Baseline | Adaptive | Assessment |
|--------|----------|----------|------------|
| Temporal Smoothness | 28.35 ± 13.28 | 29.51 ± 12.32 | Comparable |
| Pixel Variance | 1029.61 ± 884.99 | 1098.83 ± 813.64 | Stable |
| **Edge Consistency** | 31.78 ± 22.67 | **27.88 ± 21.51** | **+12.3% Better** |

## Reproducing Paper Results

### 1. Download Evaluation Dataset
```bash
# The evaluation uses 485 COCO-derived high-resolution images
# Place images in the 'input/' directory
# Dataset will be automatically processed during evaluation
```

### 2. Generate Baseline Results
```bash
# Run baseline SVD-XT model testing (includes model loading time)
python run_full_baseline_test.py \
    --batch_size 50 \
    --max_images 540 \
    --input_dir "input/" \
    --num_frames 18 \
    --num_steps 25 \
    --seed 42

# This will generate baseline videos and timing data in baseline/results/
```

### 3. Generate Adaptive Results  
```bash
# Run adaptive framework testing
python batch_adaptive_test_simple.py \
    --input_dir "input/" \
    --output_dir "batch_adaptive_results/" \
    --num_samples 540 \
    --batch_size 50
```

### 4. Run Baseline vs Adaptive Comparison
```bash
python compare_baseline_adaptive.py \
    --baseline_dir "baseline/results/videos/" \
    --adaptive_dir "batch_adaptive_results/" \
    --output_dir "comparison_results/" \
    --num_samples 540 \
    --eval_metrics "lpips,ssim,psnr,aesthetic"
```

### 5. Generate Performance Comparison Charts
```bash
# Generate visual comparison charts
python generate_latest_comparison_chart_v2.py

# This creates detailed performance visualization in outputs/visualizations/
# Shows inference time comparison, throughput analysis, and statistical metrics
```

### 6. Quality Evaluation
```bash
# Comprehensive quality assessment
python video_quality_evaluation.py \
    --adaptive_dir "batch_adaptive_results/" \
    --baseline_dir "baseline/results/videos/" \
    --metrics "lpips,ssim,psnr,aesthetic" \
    --output_dir "quality_evaluation_results/"

# Temporal consistency evaluation  
python temporal_consistency_evaluation_baseline_compatible.py \
    --input_dir "batch_adaptive_results/" \
    --output_dir "temporal_evaluation_results/"
```

### 7. Performance Benchmarking
```bash
# Baseline performance analysis (includes model loading)
python run_full_baseline_test.py \
    --batch_size 10 \
    --max_images 100 \
    --input_dir "input/" \
    --verbose

# Adaptive performance analysis
python batch_adaptive_test_simple.py \
    --input_dir "input/" \
    --num_samples 100 \
    --benchmark_mode
```

## Project Structure

```
adaptive-attention-svd/
├── run_full_baseline_test.py            # Baseline SVD-XT testing script
├── integrate_adaptive_svd_simple.py     # Main adaptive integration
├── batch_adaptive_test_simple.py        # Adaptive batch processing
├── compare_baseline_adaptive.py         # Baseline vs Adaptive comparison
├── generate_latest_comparison_chart_v2.py # Performance visualization
├── video_quality_evaluation.py          # Quality assessment
├── temporal_consistency_evaluation_baseline_compatible.py
├── sgm/
│   └── modules/
│       ├── adaptive_attention_complete.py  # Core adaptive attention
│       ├── attention_integration.py        # Integration utilities
│       ├── video_attention.py             # Video-specific attention
│       └── spacetime_attention.py         # Temporal modeling
├── configs/                            # Configuration files
├── scripts/                            # Sampling and demo scripts
├── input/                              # Example input images
└── analysis_results/                    # Evaluation results
```

## Configuration

### Adaptive Attention Configuration

```python
# Example configuration for adaptive attention
adaptive_config = {
    "attention_library": {
        "linear": {"rank": 64, "enable": True},
        "performer": {"num_features": 256, "kernel": "relu"},
        "linformer": {"seq_len": 512, "k": 128},
        "flash": {"block_size": 512, "enable": True},
        "multiscale": {"scales": [1, 2, 4]},
        "temporal": {"pos_encoding": "learned"},
        "cross": {"num_heads": 8}
    },
    "gating_mechanism": {
        "type": "learned",
        "complexity_aware": True,
        "layer_specific": True
    }
}
```

### Layer-Specific Assignment Strategy

```python
layer_assignment = {
    "early_layers": ["linear", "performer"],     # Efficiency focus
    "middle_layers": ["multiscale", "flash"],   # Quality focus  
    "deep_layers": ["temporal", "cross"]        # Consistency focus
}
```

## Advanced Usage

### Custom Attention Integration

```python
from sgm.modules.adaptive_attention_complete import AdaptiveMultiModalAttention

# Initialize adaptive attention module
adaptive_attention = AdaptiveMultiModalAttention(
    dim=1024,
    num_heads=16,
    attention_types=["linear", "flash", "temporal"],
    gating_type="learned"
)

# Use in your model
output = adaptive_attention(
    x=input_features,
    context=conditioning,
    complexity_map=complexity_assessment
)
```

### Batch Processing with Quality Control

```python
from batch_adaptive_test_simple import BatchAdaptiveProcessor

processor = BatchAdaptiveProcessor(
    input_dir="input/",
    output_dir="outputs/",
    quality_threshold=0.7,  # SSIM threshold
    adaptive_config="configs/adaptive_high_quality.yaml"
)

results = processor.process_batch(
    num_samples=100,
    monitor_quality=True,
    save_metrics=True
)
```

## Monitoring and Analysis

### Performance Monitoring
```bash
# Real-time performance tracking
python generate_latest_comparison_chart_v2.py \
    --monitor_memory \
    --track_inference_time \
    --output_charts "monitoring/"
```

### Quality Analysis
```bash
# Comprehensive quality comparison
python fix_quality_evaluation.py \
    --baseline_dir "baseline_results/" \
    --adaptive_dir "adaptive_results/" \
    --generate_plots
```

## Citation

If you use this work in your research, please cite:

```bibtex
@article{sun2024adaptive,
  title={Comprehensive Adaptive Attention Framework with Multi-Strategy Optimization for Efficient Video Diffusion Models},
  author={Sun, YiZhi},
  journal={arXiv preprint arXiv:2024.XXXXX},
  year={2024},
  institution={Northwestern Polytechnical University}
}
```

## Contributing

We welcome contributions! Areas for improvement:
- [ ] Additional attention mechanisms
- [ ] Extended evaluation metrics  
- [ ] Multi-GPU support
- [ ] Real-time inference optimization
- [ ] Mobile deployment

### Development Setup
```bash
# Install development dependencies
pip install -e ".[dev]"
pip install black isort pytest mypy

# Run tests
pytest tests/
black . && isort .
```

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## Acknowledgments

- **Stability AI** for the foundational SVD-XT model
- **Flash Attention** authors for memory-efficient implementations
- **Northwestern Polytechnical University** for computational resources
- Open-source community for attention mechanism research

## Contact

**YiZhi Sun**  
Email: `sunyizhi@mail.nwpu.edu.cn`  
Institution: School of Computer Science, Northwestern Polytechnical University  
Location: Xi'an, Shaanxi 710072, China  

### For Support:
- **Bug Reports**: [Create an Issue](https://github.com/sunyizhi/adaptive-attention-svd/issues)
- **Feature Requests**: [Discussion Board](https://github.com/sunyizhi/adaptive-attention-svd/discussions)  
- **Research Collaboration**: Contact via email

---

**Star this repository if our work helps your research!** 