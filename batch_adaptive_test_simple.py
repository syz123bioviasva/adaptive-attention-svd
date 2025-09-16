#!/usr/bin/env python3

"""
简单的批量测试脚本 - 直接调用已验证的integrate_adaptive_svd_simple.py
支持随机抓取照片和断点续传
"""

import os
import json
import time
import random
import subprocess
import argparse
from glob import glob
from datetime import datetime

def find_input_images(input_dir):
    """查找输入图像文件"""
    supported_formats = ['*.jpg', '*.jpeg', '*.png', '*.bmp']
    image_files = []
    
    for format_pattern in supported_formats:
        image_files.extend(glob(os.path.join(input_dir, format_pattern)))
    
    image_files.sort()
    return image_files

def load_existing_results(output_dir):
    """加载已有的测试结果"""
    existing_results = []
    completed_images = set()
    
    if not os.path.exists(output_dir):
        return existing_results, completed_images
    
    # 查找现有的结果JSON文件
    result_files = glob(os.path.join(output_dir, "batch_results_*.json"))
    
    for result_file in sorted(result_files):
        try:
            with open(result_file, 'r', encoding='utf-8') as f:
                data = json.load(f)
                for result in data.get("individual_results", []):
                    existing_results.append(result)
                    if result.get("success", False):
                        completed_images.add(result.get("image_name", ""))
                print(f"加载已有结果文件: {result_file} ({len(data.get('individual_results', []))} 条记录)")
        except Exception as e:
            print(f"警告: 无法加载结果文件 {result_file}: {e}")
    
    return existing_results, completed_images

def check_video_exists(output_dir, test_index):
    """检查指定测试目录中是否已有视频文件"""
    test_output_dir = os.path.join(output_dir, f"video_{test_index:04d}")
    video_path = os.path.join(test_output_dir, "adaptive", "000000.mp4")
    
    if os.path.exists(video_path):
        return True, video_path
    return False, None

def select_images_to_process(image_files, completed_images, max_images, random_selection, random_seed=None):
    """选择要处理的图像，排除已完成的"""
    if random_seed is not None:
        random.seed(random_seed)
    
    # 过滤掉已完成的图像
    remaining_images = [img for img in image_files 
                       if os.path.basename(img) not in completed_images]
    
    print(f"总图像: {len(image_files)}, 已完成: {len(completed_images)}, 剩余: {len(remaining_images)}")
    
    if not remaining_images:
        print("所有图像都已处理完成！")
        return []
    
    if random_selection:
        if max_images and max_images < len(remaining_images):
            selected_images = random.sample(remaining_images, max_images)
            print(f"随机选择 {max_images} 个图像进行处理")
        else:
            selected_images = remaining_images.copy()
            random.shuffle(selected_images)
            print(f"随机顺序处理所有 {len(selected_images)} 个剩余图像")
    else:
        # 按原有顺序处理
        if max_images:
            selected_images = remaining_images[:max_images]
            print(f"按顺序处理前 {len(selected_images)} 个图像")
        else:
            selected_images = remaining_images
            print(f"按顺序处理所有 {len(selected_images)} 个剩余图像")
    
    return selected_images

def find_next_available_index(output_dir):
    """找到下一个可用的video_xxxx索引"""
    existing_dirs = glob(os.path.join(output_dir, "video_*"))
    if not existing_dirs:
        return 0
    
    indices = []
    for dir_path in existing_dirs:
        dir_name = os.path.basename(dir_path)
        if dir_name.startswith("video_"):
            try:
                index = int(dir_name.split("_")[1])
                indices.append(index)
            except:
                pass
    
    return max(indices) + 1 if indices else 0

def run_single_test(image_path, output_base_dir, test_params, test_index):
    """运行单个测试 - 直接调用integrate_adaptive_svd_simple.py"""
    
    # 为每个测试创建独立输出目录
    test_output_dir = os.path.join(output_base_dir, f"video_{test_index:04d}")
    
    # 检查是否已经有视频文件（断点续传）
    video_exists, existing_video_path = check_video_exists(output_base_dir, test_index)
    if video_exists:
        print(f"[{test_index+1:3d}] {os.path.basename(image_path)}: 已存在，跳过")
        return {
            "test_index": test_index,
            "image_path": image_path,
            "image_name": os.path.basename(image_path),
            "output_dir": test_output_dir,
            "video_path": existing_video_path,
            "success": True,
            "generation_time_seconds": 0,  # 跳过的设为0
            "total_time_seconds": 0,
            "test_params": test_params.copy(),
            "timestamp": datetime.now().isoformat(),
            "skipped": True
        }
    
    # 直接构建命令
    cmd = [
        "python", "integrate_adaptive_svd_simple.py",
        "--test-mode", "adaptive",
        "--input", image_path,
        "--output", test_output_dir,
        "--frames", str(test_params['frames']),
        "--steps", str(test_params['steps']),
        "--decoding_t", str(test_params['decoding_t']),
        "--seed", str(test_params['seed']),
        "--replacement-strategy", test_params['strategy']
    ]
    
    start_time = time.time()
    
    try:
        # 执行命令
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
        end_time = time.time()
        
        if result.returncode == 0:
            # 解析输出获取生成时间
            output_lines = result.stdout.split('\n')
            generation_time = None
            
            for line in output_lines:
                if "生成时间:" in line and "秒" in line:
                    try:
                        # 提取时间数字
                        time_str = line.split("生成时间:")[1].split("秒")[0].strip()
                        generation_time = float(time_str)
                        break
                    except:
                        pass
            
            if generation_time is None:
                generation_time = end_time - start_time
            
            # 查找生成的视频
            video_files = glob(os.path.join(test_output_dir, "adaptive", "*.mp4"))
            video_path = video_files[0] if video_files else None
            
            print(f"[{test_index+1:3d}] {os.path.basename(image_path)}: 成功 ({generation_time:.2f}秒)")
            
            return {
                "test_index": test_index,
                "image_path": image_path,
                "image_name": os.path.basename(image_path),
                "output_dir": test_output_dir,
                "video_path": video_path,
                "success": True,
                "generation_time_seconds": generation_time,
                "total_time_seconds": end_time - start_time,
                "test_params": test_params.copy(),
                "timestamp": datetime.now().isoformat()
            }
        else:
            print(f"[{test_index+1:3d}] {os.path.basename(image_path)}: 失败 (返回码: {result.returncode})")
            return {
                "test_index": test_index,
                "image_path": image_path,
                "image_name": os.path.basename(image_path),
                "success": False,
                "error": f"返回码: {result.returncode}",
                "stderr": result.stderr,
                "test_params": test_params.copy(),
                "timestamp": datetime.now().isoformat()
            }
            
    except subprocess.TimeoutExpired:
        print(f"[{test_index+1:3d}] {os.path.basename(image_path)}: 失败 (超时)")
        return {
            "test_index": test_index,
            "image_path": image_path,
            "image_name": os.path.basename(image_path),
            "success": False,
            "error": "超时",
            "test_params": test_params.copy(),
            "timestamp": datetime.now().isoformat()
        }
    except Exception as e:
        print(f"[{test_index+1:3d}] {os.path.basename(image_path)}: 失败 (错误: {str(e)})")
        return {
            "test_index": test_index,
            "image_path": image_path,
            "image_name": os.path.basename(image_path),
            "success": False,
            "error": str(e),
            "test_params": test_params.copy(),
            "timestamp": datetime.now().isoformat()
        }

def main():
    parser = argparse.ArgumentParser(description="简单批量测试 - 调用integrate_adaptive_svd_simple.py")
    
    parser.add_argument("--input_dir", default="input", help="输入图像目录")
    parser.add_argument("--output_dir", default="batch_adaptive_results", help="输出结果目录")
    parser.add_argument("--max_images", type=int, default=None, help="最大处理图像数量")
    
    # 随机选择参数
    parser.add_argument("--random", action="store_true", help="随机选择和处理图像")
    parser.add_argument("--random_seed", type=int, default=None, help="随机种子（可重现结果）")
    
    # 视频生成参数
    parser.add_argument("--frames", type=int, default=18, help="视频帧数")
    parser.add_argument("--steps", type=int, default=25, help="去噪步数")
    parser.add_argument("--decoding_t", type=int, default=2, help="解码批次大小")
    parser.add_argument("--seed", type=int, default=42, help="随机种子")
    parser.add_argument("--replacement_strategy", choices=["conservative", "moderate", "aggressive"],
                       default="conservative", help="注意力模块替换策略")
    
    args = parser.parse_args()
    
    print("简单批量测试 - 调用integrate_adaptive_svd_simple.py (支持断点续传)")
    print(f"输入目录: {args.input_dir}")
    print(f"输出目录: {args.output_dir}")
    if args.max_images:
        print(f"最大图像数: {args.max_images}")
    if args.random:
        print(f"随机模式: 是")
        if args.random_seed:
            print(f"随机种子: {args.random_seed}")
    
    # 创建输出目录
    os.makedirs(args.output_dir, exist_ok=True)
    
    # 加载已有的测试结果
    print("\n正在检查已有的测试结果...")
    existing_results, completed_images = load_existing_results(args.output_dir)
    
    # 查找图像文件
    image_files = find_input_images(args.input_dir)
    if not image_files:
        print(f"在 {args.input_dir} 中没有找到图像文件")
        return
    
    print(f"找到 {len(image_files)} 个图像文件")
    
    # 选择要处理的图像（排除已完成的）
    selected_images = select_images_to_process(
        image_files, completed_images, args.max_images, args.random, args.random_seed
    )
    
    if not selected_images:
        print("没有新图像需要处理")
        return
    
    total_images = len(selected_images)
    print(f"开始批量测试 - 总共 {total_images} 个新图像")
    print("=" * 60)
    
    # 测试参数
    test_params = {
        "frames": args.frames,
        "steps": args.steps,
        "decoding_t": args.decoding_t,
        "seed": args.seed,
        "strategy": args.replacement_strategy
    }
    
    # 找到下一个可用的索引
    next_index = find_next_available_index(args.output_dir)
    print(f"开始索引: video_{next_index:04d}")
    
    # 结果记录（包含已有结果）
    all_results = existing_results.copy()
    new_results = []
    successful_tests = 0
    start_time = datetime.now()
    
    # 逐个处理图像
    for img_idx, image_path in enumerate(selected_images):
        current_index = next_index + img_idx
        result = run_single_test(image_path, args.output_dir, test_params, current_index)
        new_results.append(result)
        all_results.append(result)
        
        if result["success"]:
            successful_tests += 1
        
        # 每10个显示进度
        if (img_idx + 1) % 10 == 0:
            print(f"进度: {img_idx + 1}/{total_images} ({(img_idx + 1)/total_images:.1%}) - 成功率: {successful_tests/(img_idx + 1):.1%}")
    
    # 计算统计信息
    end_time = datetime.now()
    total_duration = (end_time - start_time).total_seconds()
    
    # 计算本次测试的统计
    new_successful_results = [r for r in new_results if r["success"] and not r.get("skipped", False)]
    if new_successful_results:
        generation_times = [r["generation_time_seconds"] for r in new_successful_results]
        mean_time = sum(generation_times) / len(generation_times)
        std_time = (sum((t - mean_time) ** 2 for t in generation_times) / len(generation_times)) ** 0.5
    else:
        mean_time = std_time = 0
    
    # 计算总体统计
    all_successful_results = [r for r in all_results if r["success"] and not r.get("skipped", False)]
    total_successful = len(all_successful_results)
    total_failed = len(all_results) - len([r for r in all_results if r["success"]])
    
    # 保存完整结果
    final_results = {
        "test_info": {
            "latest_update_timestamp": end_time.isoformat(),
            "total_duration_seconds": total_duration,
            "new_images_processed": total_images,
            "total_images_ever_processed": len(all_results),
            "random_selection": args.random,
            "random_seed": args.random_seed,
            "test_params": test_params
        },
        "results_summary": {
            "total_successful_generations": total_successful,
            "total_failed_generations": total_failed,
            "overall_success_rate": total_successful / len(all_results) if all_results else 0,
            "new_successful_generations": successful_tests,
            "new_failed_generations": total_images - successful_tests,
            "new_success_rate": successful_tests / total_images if total_images > 0 else 0,
            "mean_generation_time_seconds": mean_time,
            "std_generation_time_seconds": std_time
        },
        "individual_results": all_results
    }
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    result_file = os.path.join(args.output_dir, f"batch_results_{timestamp}.json")
    
    try:
        with open(result_file, 'w', encoding='utf-8') as f:
            json.dump(final_results, f, indent=2, ensure_ascii=False)
        print(f"结果已保存到: {result_file}")
    except Exception as e:
        print(f"警告: 无法保存结果文件: {e}")
        # 尝试保存到临时位置
        temp_file = f"/tmp/batch_results_{timestamp}.json"
        try:
            with open(temp_file, 'w', encoding='utf-8') as f:
                json.dump(final_results, f, indent=2, ensure_ascii=False)
            print(f"结果已保存到临时位置: {temp_file}")
        except:
            print("无法保存结果文件")
    
    # 打印摘要
    print("\n" + "=" * 60)
    print("批量测试完成")
    print("=" * 60)
    print(f"本次处理: {total_images} 个图像")
    print(f"本次成功: {successful_tests} 个")
    print(f"本次失败: {total_images - successful_tests} 个")
    print(f"本次成功率: {successful_tests/total_images:.1%}")
    print(f"本次耗时: {total_duration/3600:.2f} 小时")
    
    print(f"\n总体统计:")
    print(f"总处理: {len(all_results)} 个图像")
    print(f"总成功: {total_successful} 个")
    print(f"总失败: {total_failed} 个")
    print(f"总成功率: {total_successful/len(all_results):.1%}")
    
    if new_successful_results:
        print(f"平均生成时间: {mean_time:.2f} ± {std_time:.2f} 秒")
    print("=" * 60)

if __name__ == "__main__":
    main() 