#!/usr/bin/env python
"""
MultiScaleFusionNet 创新改进模块并行实验脚本

四个创新改进方案在4张GPU上并行运行:
- GPU 0: ECA (Efficient Channel Attention)
- GPU 1: DCNv2 (Deformable Convolution v2)
- GPU 2: GCNet (Global Context Network)
- GPU 3: Strip Pooling + PSA (Polarized Self-Attention)

运行方式:
    python run_improved_experiments.py

参数说明:
    --data_dir: 数据目录 (默认: /dev/shm/pt_data 或 dataset/pt_data)
    --epochs: 训练轮数 (默认: 16)
    --gpus: 可用GPU列表 (默认: 0,1,2,3)
"""

import os
import sys
import json
import subprocess
import time
import argparse
from datetime import datetime
from pathlib import Path
from typing import List, Dict, Optional

# 项目根目录
PROJECT_ROOT = Path(__file__).parent.parent.parent


# =============================================================================
# 实验配置
# =============================================================================

IMPROVED_EXPERIMENTS = [
    {
        'name': 'multiscale_fusion_eca',
        'model': 'multiscale_fusion_eca',
        'backbone': 'resnet50',
        'epochs': 16,
        'batch_size': 24,
        'lr': 1e-4,
        'gpu': 0,
        'description': '方案1: ECA高效通道注意力 - 用1D卷积替代FC层，自适应核大小'
    },
    {
        'name': 'multiscale_fusion_dcn',
        'model': 'multiscale_fusion_dcn',
        'backbone': 'resnet50',
        'epochs': 16,
        'batch_size': 20,  # DCN显存消耗较大
        'lr': 1e-4,
        'gpu': 1,
        'description': '方案2: DCNv2可变形卷积 - 学习空间采样偏移量和调制因子'
    },
    {
        'name': 'multiscale_fusion_gc',
        'model': 'multiscale_fusion_gc',
        'backbone': 'resnet50',
        'epochs': 16,
        'batch_size': 24,
        'lr': 1e-4,
        'gpu': 2,
        'description': '方案3: GCNet全局上下文 - 简化Non-local，O(N)复杂度'
    },
    {
        'name': 'multiscale_fusion_strip_psa',
        'model': 'multiscale_fusion_strip_psa',
        'backbone': 'resnet50',
        'epochs': 16,
        'batch_size': 22,  # Strip Pooling + PSA显存消耗中等
        'lr': 1e-4,
        'gpu': 3,
        'description': '方案4: Strip Pooling + PSA - 条带池化+极化自注意力'
    }
]


def find_data_dir() -> Path:
    """查找数据目录"""
    # 优先使用内存盘
    shm_path = Path('/dev/shm/pt_data')
    if shm_path.exists():
        return shm_path

    # 其次使用项目目录
    project_path = PROJECT_ROOT / 'dataset' / 'pt_data'
    if project_path.exists():
        return project_path

    raise FileNotFoundError("未找到数据目录，请指定 --data_dir 参数")


def run_single_experiment(
    exp: Dict,
    data_dir: Path,
    log_dir: Path,
    epochs: Optional[int] = None
) -> subprocess.Popen:
    """
    启动单个实验进程

    Args:
        exp: 实验配置
        data_dir: 数据目录
        log_dir: 日志目录
        epochs: 覆盖的epoch数

    Returns:
        subprocess.Popen 进程对象
    """
    name = exp['name']
    gpu_id = exp['gpu']
    exp_epochs = epochs if epochs else exp['epochs']

    log_file = log_dir / f'{name}.log'

    cmd = [
        sys.executable,
        str(PROJECT_ROOT / 'project' / 'scripts' / 'train_from_pt.py'),
        '--data_dir', str(data_dir),
        '--model', exp['model'],
        '--backbone', exp['backbone'],
        '--epochs', str(exp_epochs),
        '--batch_size', str(exp['batch_size']),
        '--lr', str(exp['lr']),
        '--device', f"cuda:{gpu_id}",
        '--experiment', name
    ]

    # 打开日志文件
    f = open(log_file, 'w')
    f.write("=" * 60 + "\n")
    f.write(f"实验: {name}\n")
    f.write(f"描述: {exp['description']}\n")
    f.write(f"开始时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
    f.write(f"GPU: cuda:{gpu_id}\n")
    f.write(f"Epochs: {exp_epochs}\n")
    f.write(f"Batch Size: {exp['batch_size']}\n")
    f.write(f"Learning Rate: {exp['lr']}\n")
    f.write(f"命令: {' '.join(cmd)}\n")
    f.write("=" * 60 + "\n\n")
    f.flush()

    # 启动进程
    process = subprocess.Popen(
        cmd,
        stdout=f,
        stderr=subprocess.STDOUT,
        cwd=str(PROJECT_ROOT)
    )

    return process, f


def run_all_experiments_parallel(
    data_dir: Path,
    epochs: Optional[int] = None,
    gpu_ids: Optional[List[int]] = None
) -> Dict[str, Dict]:
    """
    并行运行所有实验

    Args:
        data_dir: 数据目录
        epochs: 覆盖的epoch数
        gpu_ids: 可用GPU列表

    Returns:
        实验结果字典
    """
    # 创建日志目录
    log_dir = PROJECT_ROOT / 'project' / 'models' / 'improved_logs'
    log_dir.mkdir(parents=True, exist_ok=True)

    # 更新GPU分配
    experiments = IMPROVED_EXPERIMENTS.copy()
    if gpu_ids:
        for i, exp in enumerate(experiments):
            exp['gpu'] = gpu_ids[i % len(gpu_ids)]

    print("=" * 60)
    print("MultiScaleFusionNet 创新改进模块并行实验")
    print("=" * 60)
    print(f"开始时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"数据目录: {data_dir}")
    print(f"日志目录: {log_dir}")
    print()

    # 启动所有进程
    processes = {}
    log_files = {}

    print("启动实验进程:")
    print("-" * 60)
    for exp in experiments:
        name = exp['name']
        process, log_file = run_single_experiment(exp, data_dir, log_dir, epochs)
        processes[name] = {
            'process': process,
            'gpu': exp['gpu'],
            'description': exp['description']
        }
        log_files[name] = log_file
        print(f"  [GPU {exp['gpu']}] {name}")
        print(f"           {exp['description']}")
        print(f"           PID: {process.pid}")

    print("-" * 60)
    print(f"\n所有 {len(experiments)} 个实验已启动，等待完成...")
    print("查看实时日志:")
    for name in processes:
        print(f"  tail -f {log_dir / f'{name}.log'}")
    print()

    # 等待所有进程完成
    results = {}
    for name, info in processes.items():
        process = info['process']
        process.wait()

        # 关闭日志文件
        f = log_files[name]
        f.write("\n" + "=" * 60 + "\n")
        f.write(f"结束时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"返回码: {process.returncode}\n")
        f.close()

        # 记录结果
        status = 'completed' if process.returncode == 0 else 'failed'
        results[name] = {
            'status': status,
            'gpu': info['gpu'],
            'returncode': process.returncode,
            'description': info['description']
        }

        symbol = '[OK]' if status == 'completed' else '[FAIL]'
        print(f"  {symbol} {name} (GPU {info['gpu']})")

    return results


def main():
    parser = argparse.ArgumentParser(
        description='MultiScaleFusionNet 创新改进模块并行实验'
    )
    parser.add_argument(
        '--data_dir',
        type=str,
        default=None,
        help='数据目录 (默认: /dev/shm/pt_data 或 dataset/pt_data)'
    )
    parser.add_argument(
        '--epochs',
        type=int,
        default=16,
        help='训练轮数 (默认: 16)'
    )
    parser.add_argument(
        '--gpus',
        type=str,
        default='0,1,2,3',
        help='可用GPU列表，逗号分隔 (默认: 0,1,2,3)'
    )

    args = parser.parse_args()

    # 解析GPU列表
    gpu_ids = [int(g) for g in args.gpus.split(',')]

    # 查找数据目录
    if args.data_dir:
        data_dir = Path(args.data_dir)
    else:
        try:
            data_dir = find_data_dir()
        except FileNotFoundError as e:
            print(f"错误: {e}")
            sys.exit(1)

    if not data_dir.exists():
        print(f"错误: 数据目录不存在 {data_dir}")
        sys.exit(1)

    # 检查GPU数量
    if len(gpu_ids) < len(IMPROVED_EXPERIMENTS):
        print(f"警告: GPU数量 ({len(gpu_ids)}) 少于实验数量 ({len(IMPROVED_EXPERIMENTS)})")
        print("       部分实验将共享GPU")

    # 显示配置
    print("\n实验配置:")
    print("-" * 60)
    for i, exp in enumerate(IMPROVED_EXPERIMENTS):
        gpu = gpu_ids[i % len(gpu_ids)]
        print(f"  {exp['name']}")
        print(f"    GPU: {gpu}, Batch: {exp['batch_size']}, Epochs: {args.epochs}")
        print(f"    {exp['description']}")
    print()

    # 运行实验
    start_time = time.time()
    results = run_all_experiments_parallel(data_dir, args.epochs, gpu_ids)
    elapsed = time.time() - start_time

    # 保存结果
    result_file = PROJECT_ROOT / 'project' / 'models' / 'improved_results.json'
    with open(result_file, 'w') as f:
        json.dump({
            'experiments': results,
            'total_time_minutes': elapsed / 60,
            'epochs': args.epochs,
            'data_dir': str(data_dir),
            'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        }, f, indent=2, ensure_ascii=False)

    # 打印总结
    print("\n" + "=" * 60)
    print("实验总结")
    print("=" * 60)

    completed = sum(1 for r in results.values() if r['status'] == 'completed')
    failed = len(results) - completed

    print(f"成功: {completed}/{len(results)}")
    if failed > 0:
        print(f"失败: {failed}/{len(results)}")
    print(f"总耗时: {elapsed/60:.1f} 分钟")

    # 检查保存的模型
    checkpoint_dir = PROJECT_ROOT / 'project' / 'models' / 'checkpoints'
    if checkpoint_dir.exists():
        print("\n保存的最佳模型:")
        for exp in IMPROVED_EXPERIMENTS:
            name = exp['name']
            best_model = checkpoint_dir / f'{name}_best.pth'
            if best_model.exists():
                size_mb = best_model.stat().st_size / (1024 * 1024)
                print(f"  [OK] {name}_best.pth ({size_mb:.1f} MB)")
            else:
                print(f"  [--] {name}_best.pth (未找到)")

    print(f"\n结果保存到: {result_file}")
    print(f"日志目录: {PROJECT_ROOT / 'project' / 'models' / 'improved_logs'}")
    print(f"\n结束时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

    # 返回状态码
    sys.exit(0 if failed == 0 else 1)


if __name__ == '__main__':
    main()
