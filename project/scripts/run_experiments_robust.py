#!/usr/bin/env python
"""
健壮的批量实验运行脚本
- 出错自动跳过继续下一个实验
- 支持nohup后台运行
- 自动分配GPU
- 记录所有实验状态
"""

import os
import sys
import json
import subprocess
import time
from datetime import datetime
from pathlib import Path
import traceback

PROJECT_ROOT = Path(__file__).parent.parent.parent

# 实验配置
EXPERIMENTS = [
    # 基准实验
    {
        'name': 'unet_resnet34_baseline',
        'model': 'unet',
        'backbone': 'resnet34',
        'epochs': 64,
        'batch_size': 16,
        'lr': 1e-4,
        'gpu': 0
    },
    {
        'name': 'unet_resnet50',
        'model': 'unet',
        'backbone': 'resnet50',
        'epochs': 64,
        'batch_size': 16,
        'lr': 1e-4,
        'gpu': 1
    },
    {
        'name': 'deeplabv3plus_resnet50_baseline',
        'model': 'deeplabv3plus',
        'backbone': 'resnet50',
        'epochs': 64,
        'batch_size': 16,
        'lr': 1e-4,
        'gpu': 2
    },
    {
        'name': 'deeplabv3plus_resnet101',
        'model': 'deeplabv3plus',
        'backbone': 'resnet101',
        'epochs': 64,
        'batch_size': 12,  # 减小batch size因为更大的模型
        'lr': 1e-4,
        'gpu': 3
    },
    # 创新模型实验
    {
        'name': 'multiscale_fusion_resnet50',
        'model': 'multiscale_fusion',
        'backbone': 'resnet50',
        'epochs': 64,
        'batch_size': 12,
        'lr': 1e-4,
        'gpu': 0  # 复用GPU 0
    },
    {
        'name': 'multiscale_fusion_resnet101',
        'model': 'multiscale_fusion',
        'backbone': 'resnet101',
        'epochs': 64,
        'batch_size': 8,
        'lr': 1e-4,
        'gpu': 1  # 复用GPU 1
    },
]

def get_experiment_status_file():
    """获取实验状态文件路径"""
    status_dir = PROJECT_ROOT / 'project' / 'models' / 'experiment_status'
    status_dir.mkdir(parents=True, exist_ok=True)
    return status_dir / 'status.json'

def load_experiment_status():
    """加载实验状态"""
    status_file = get_experiment_status_file()
    if status_file.exists():
        with open(status_file) as f:
            return json.load(f)
    return {}

def save_experiment_status(status):
    """保存实验状态"""
    status_file = get_experiment_status_file()
    with open(status_file, 'w') as f:
        json.dump(status, f, indent=2, ensure_ascii=False)

def run_single_experiment(exp_config, data_dir):
    """运行单个实验"""
    name = exp_config['name']
    print(f"\n{'='*60}")
    print(f"开始实验: {name}")
    print(f"时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"{'='*60}")

    cmd = [
        sys.executable,
        str(PROJECT_ROOT / 'project' / 'scripts' / 'train_from_pt.py'),
        '--data_dir', str(data_dir),
        '--model', exp_config['model'],
        '--backbone', exp_config['backbone'],
        '--epochs', str(exp_config['epochs']),
        '--batch_size', str(exp_config['batch_size']),
        '--lr', str(exp_config['lr']),
        '--device', f"cuda:{exp_config['gpu']}",
        '--experiment', name
    ]

    print(f"命令: {' '.join(cmd)}")

    # 运行实验
    log_dir = PROJECT_ROOT / 'project' / 'models' / 'nohup_logs'
    log_dir.mkdir(parents=True, exist_ok=True)
    log_file = log_dir / f'{name}.log'

    try:
        with open(log_file, 'w') as f:
            process = subprocess.Popen(
                cmd,
                stdout=f,
                stderr=subprocess.STDOUT,
                cwd=str(PROJECT_ROOT)
            )
            process.wait()

        if process.returncode == 0:
            return 'completed', None
        else:
            return 'failed', f'返回码: {process.returncode}'

    except Exception as e:
        return 'error', str(e)

def run_parallel_experiments(experiments, data_dir):
    """并行运行一批实验(按GPU分组)"""
    import threading

    results = {}
    threads = []

    def run_and_record(exp):
        name = exp['name']
        status, error = run_single_experiment(exp, data_dir)
        results[name] = {'status': status, 'error': error}

    # 为每个实验创建线程
    for exp in experiments:
        t = threading.Thread(target=run_and_record, args=(exp,))
        threads.append(t)
        t.start()

    # 等待所有线程完成
    for t in threads:
        t.join()

    return results

def main():
    print("="*60)
    print("批量实验运行脚本 (健壮版)")
    print(f"开始时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("="*60)

    data_dir = PROJECT_ROOT / 'dataset' / 'pt_data'

    if not data_dir.exists():
        print(f"错误: 数据目录不存在 {data_dir}")
        sys.exit(1)

    # 加载之前的状态
    status = load_experiment_status()

    # 分批运行实验
    # 第一批: GPU 0-3 各一个实验
    batch1 = [exp for exp in EXPERIMENTS[:4]]
    # 第二批: 复用GPU的实验
    batch2 = [exp for exp in EXPERIMENTS[4:]]

    print(f"\n第一批实验 ({len(batch1)} 个):")
    for exp in batch1:
        print(f"  - {exp['name']} (GPU {exp['gpu']})")

    print(f"\n第二批实验 ({len(batch2)} 个):")
    for exp in batch2:
        print(f"  - {exp['name']} (GPU {exp['gpu']})")

    # 运行第一批
    print("\n" + "="*60)
    print("开始第一批实验...")
    print("="*60)

    for exp in batch1:
        name = exp['name']
        if name in status and status[name].get('status') == 'completed':
            print(f"\n跳过已完成: {name}")
            continue

        try:
            exp_status, error = run_single_experiment(exp, data_dir)
            status[name] = {
                'status': exp_status,
                'error': error,
                'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
                'config': exp
            }
            save_experiment_status(status)

            if exp_status == 'completed':
                print(f"✓ 实验完成: {name}")
            else:
                print(f"✗ 实验失败: {name} - {error}")
                print("  继续下一个实验...")

        except Exception as e:
            print(f"✗ 实验异常: {name}")
            print(f"  错误: {e}")
            traceback.print_exc()
            status[name] = {
                'status': 'exception',
                'error': str(e),
                'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S')
            }
            save_experiment_status(status)
            print("  继续下一个实验...")

    # 运行第二批
    print("\n" + "="*60)
    print("开始第二批实验...")
    print("="*60)

    for exp in batch2:
        name = exp['name']
        if name in status and status[name].get('status') == 'completed':
            print(f"\n跳过已完成: {name}")
            continue

        try:
            exp_status, error = run_single_experiment(exp, data_dir)
            status[name] = {
                'status': exp_status,
                'error': error,
                'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
                'config': exp
            }
            save_experiment_status(status)

            if exp_status == 'completed':
                print(f"✓ 实验完成: {name}")
            else:
                print(f"✗ 实验失败: {name} - {error}")
                print("  继续下一个实验...")

        except Exception as e:
            print(f"✗ 实验异常: {name}")
            print(f"  错误: {e}")
            status[name] = {
                'status': 'exception',
                'error': str(e),
                'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S')
            }
            save_experiment_status(status)
            print("  继续下一个实验...")

    # 打印总结
    print("\n" + "="*60)
    print("实验总结")
    print("="*60)

    completed = sum(1 for s in status.values() if s.get('status') == 'completed')
    failed = sum(1 for s in status.values() if s.get('status') in ['failed', 'error', 'exception'])

    print(f"完成: {completed}/{len(EXPERIMENTS)}")
    print(f"失败: {failed}/{len(EXPERIMENTS)}")

    print("\n各实验状态:")
    for name, s in status.items():
        symbol = '✓' if s.get('status') == 'completed' else '✗'
        print(f"  {symbol} {name}: {s.get('status')}")
        if s.get('error'):
            print(f"      错误: {s.get('error')}")

    print(f"\n结束时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("="*60)

if __name__ == '__main__':
    main()
