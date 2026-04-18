#!/usr/bin/env python
"""
并行批量实验运行脚本
- 四卡并行，每张卡一个实验 (GPU 0, 1, 2, 3)
- 每批4个实验同时运行
- 出错自动跳过继续
- 支持nohup后台运行
"""

import os
import sys
import json
import subprocess
import time
from datetime import datetime
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
import traceback

PROJECT_ROOT = Path(__file__).parent.parent.parent

# 可用的GPU列表 (四卡轮流)
AVAILABLE_GPUS = [0, 1, 2, 3]

# 实验配置 - 不指定GPU，运行时自动轮流分配
# batch_size 已加大以加快训练速度
EXPERIMENTS = [
    {
        'name': 'multiscale_fusion_resnet50',
        'model': 'multiscale_fusion',
        'backbone': 'resnet50',
        'epochs': 16,
        'batch_size': 24,
        'lr': 1e-4,
    },
    {
        'name': 'multiscale_fusion_resnet101',
        'model': 'multiscale_fusion',
        'backbone': 'resnet101',
        'epochs': 16,
        'batch_size': 16,
        'lr': 1e-4,
    },
    {
        'name': 'fcn_resnet50',
        'model': 'fcn',
        'backbone': 'resnet50',
        'epochs': 16,
        'batch_size': 32,
        'lr': 1e-4,
    },
    {
        'name': 'pspnet_resnet50',
        'model': 'pspnet',
        'backbone': 'resnet50',
        'epochs': 16,
        'batch_size': 24,
        'lr': 1e-4,
    },
    {
        'name': 'segnet_resnet34',
        'model': 'segnet',
        'backbone': 'resnet34',
        'epochs': 16,
        'batch_size': 32,
        'lr': 1e-4,
    },
    {
        'name': 'hrnet_48',
        'model': 'hrnet',
        'backbone': 'resnet50',
        'epochs': 16,
        'batch_size': 24,
        'lr': 1e-4,
    },
    {
        'name': 'efficientunet',
        'model': 'efficientunet',
        'backbone': 'resnet50',  # efficientunet 使用内置 backbone
        'epochs': 16,
        'batch_size': 32,
        'lr': 1e-4,
    },
    {
        'name': 'pspnet_resnet101',
        'model': 'pspnet',
        'backbone': 'resnet101',
        'epochs': 16,
        'batch_size': 16,
        'lr': 1e-4,
    },
]

def run_experiment(exp_config, gpu_id, data_dir, project_root):
    """运行单个实验（串行，指定GPU）"""
    name = exp_config['name']
    log_dir = project_root / 'project' / 'models' / 'nohup_logs'
    log_dir.mkdir(parents=True, exist_ok=True)
    log_file = log_dir / f'{name}.log'

    cmd = [
        sys.executable,
        str(project_root / 'project' / 'scripts' / 'train_from_pt.py'),
        '--data_dir', str(data_dir),
        '--model', exp_config['model'],
        '--backbone', exp_config['backbone'],
        '--epochs', str(exp_config['epochs']),
        '--batch_size', str(exp_config['batch_size']),
        '--lr', str(exp_config['lr']),
        '--device', f"cuda:{gpu_id}",
        '--experiment', name
    ]

    try:
        with open(log_file, 'w') as f:
            f.write(f"开始时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"GPU: cuda:{gpu_id}\n")
            f.write(f"命令: {' '.join(cmd)}\n")
            f.write("="*60 + "\n")
            f.flush()

            process = subprocess.Popen(
                cmd,
                stdout=f,
                stderr=subprocess.STDOUT,
                cwd=str(project_root)
            )
            process.wait()

            f.write("\n" + "="*60 + "\n")
            f.write(f"结束时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"返回码: {process.returncode}\n")

        return {
            'name': name,
            'gpu': gpu_id,
            'status': 'completed' if process.returncode == 0 else 'failed',
            'returncode': process.returncode,
            'error': None if process.returncode == 0 else f'返回码: {process.returncode}'
        }

    except Exception as e:
        return {
            'name': name,
            'gpu': gpu_id,
            'status': 'exception',
            'error': str(e)
        }

def run_batch_parallel(batch, data_dir, project_root):
    """并行运行一批实验（直接用subprocess，避免进程重复）"""
    processes = {}
    log_files = {}
    log_dir = project_root / 'project' / 'models' / 'nohup_logs'
    log_dir.mkdir(parents=True, exist_ok=True)

    # 启动所有进程
    for exp in batch:
        name = exp['config']['name']
        gpu_id = exp['gpu']
        config = exp['config']
        log_file = log_dir / f'{name}.log'

        cmd = [
            sys.executable,
            str(project_root / 'project' / 'scripts' / 'train_from_pt.py'),
            '--data_dir', str(data_dir),
            '--model', config['model'],
            '--backbone', config['backbone'],
            '--epochs', str(config['epochs']),
            '--batch_size', str(config['batch_size']),
            '--lr', str(config['lr']),
            '--device', f"cuda:{gpu_id}",
            '--experiment', name
        ]

        f = open(log_file, 'w')
        f.write(f"开始时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"GPU: cuda:{gpu_id}\n")
        f.write(f"命令: {' '.join(cmd)}\n")
        f.write("="*60 + "\n")
        f.flush()

        process = subprocess.Popen(
            cmd,
            stdout=f,
            stderr=subprocess.STDOUT,
            cwd=str(project_root)
        )
        processes[name] = {'process': process, 'gpu': gpu_id}
        log_files[name] = f
        print(f"  启动: {name} (GPU {gpu_id}, PID {process.pid})")

    # 等待所有进程完成
    results = {}
    for name, info in processes.items():
        process = info['process']
        gpu_id = info['gpu']
        process.wait()

        f = log_files[name]
        f.write("\n" + "="*60 + "\n")
        f.write(f"结束时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"返回码: {process.returncode}\n")
        f.close()

        status = 'completed' if process.returncode == 0 else 'failed'
        results[name] = {
            'name': name,
            'gpu': gpu_id,
            'status': status,
            'returncode': process.returncode,
            'error': None if process.returncode == 0 else f'返回码: {process.returncode}'
        }
        status_symbol = '✓' if status == 'completed' else '✗'
        print(f"  {status_symbol} {name} (GPU {gpu_id}): {status}")

    return results


def main():
    print("="*60)
    print("并行批量实验运行脚本 (四卡并行，每卡一个实验)")
    print(f"可用GPU: {AVAILABLE_GPUS}")
    print(f"开始时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("="*60)

    # 使用 RAM 缓存的数据（更快）
    data_dir = Path('/dev/shm/pt_data')
    if not data_dir.exists():
        # 回退到磁盘数据
        data_dir = PROJECT_ROOT / 'dataset' / 'pt_data'
        print("注意: 使用磁盘数据，建议先复制到 /dev/shm")

    if not data_dir.exists():
        print(f"错误: 数据目录不存在 {data_dir}")
        sys.exit(1)

    print(f"数据目录: {data_dir}")

    # 状态文件
    status_dir = PROJECT_ROOT / 'project' / 'models' / 'experiment_status'
    status_dir.mkdir(parents=True, exist_ok=True)
    status_file = status_dir / 'status.json'

    all_results = {}
    total_start_time = time.time()

    # 将实验分批，每批4个（对应4张卡）
    num_gpus = len(AVAILABLE_GPUS)
    batches = []
    for i in range(0, len(EXPERIMENTS), num_gpus):
        batch = []
        for j, exp in enumerate(EXPERIMENTS[i:i+num_gpus]):
            gpu_id = AVAILABLE_GPUS[j]
            batch.append({'config': exp, 'gpu': gpu_id})
        batches.append(batch)

    # 打印实验计划
    print(f"\n共 {len(EXPERIMENTS)} 个实验，分 {len(batches)} 批运行:")
    for batch_idx, batch in enumerate(batches):
        print(f"\n第 {batch_idx + 1} 批 ({len(batch)} 个并行):")
        for exp in batch:
            print(f"  - {exp['config']['name']} -> GPU {exp['gpu']}")

    print("\n" + "="*60)

    # 逐批并行运行
    for batch_idx, batch in enumerate(batches):
        print(f"\n{'='*60}")
        print(f"第 {batch_idx + 1}/{len(batches)} 批开始 ({len(batch)} 个实验并行)")
        print("="*60)

        for exp in batch:
            print(f"  - {exp['config']['name']} (GPU {exp['gpu']}, batch_size={exp['config']['batch_size']})")

        print("\n开始运行...")
        start_time = time.time()

        results = run_batch_parallel(batch, data_dir, PROJECT_ROOT)
        all_results.update(results)

        elapsed = time.time() - start_time
        print(f"\n第 {batch_idx + 1} 批完成，耗时: {elapsed/60:.1f} 分钟")

        # 每批完成后保存状态
        status = {
            name: {
                'status': r['status'],
                'gpu': r.get('gpu'),
                'error': r.get('error'),
                'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S')
            }
            for name, r in all_results.items()
        }
        with open(status_file, 'w') as f:
            json.dump(status, f, indent=2, ensure_ascii=False)

    # 打印总结
    total_elapsed = time.time() - total_start_time
    print("\n" + "="*60)
    print("实验总结")
    print("="*60)

    total = len(all_results)
    completed = sum(1 for r in all_results.values() if r['status'] == 'completed')
    failed = total - completed

    print(f"总计: {total} 个实验")
    print(f"成功: {completed} 个")
    print(f"失败: {failed} 个")
    print(f"总耗时: {total_elapsed/60:.1f} 分钟 ({total_elapsed/3600:.1f} 小时)")

    print("\n各实验状态:")
    for name, result in all_results.items():
        symbol = '✓' if result['status'] == 'completed' else '✗'
        gpu_info = f"GPU {result.get('gpu', '?')}"
        print(f"  {symbol} {name} ({gpu_info}): {result['status']}")
        if result.get('error'):
            print(f"      错误: {result['error']}")

    # 检查checkpoints
    print("\n已保存的模型:")
    checkpoint_dir = PROJECT_ROOT / 'project' / 'models' / 'checkpoints'
    if checkpoint_dir.exists():
        for f in sorted(checkpoint_dir.glob('*_best.pth')):
            print(f"  - {f.name}")

    print(f"\n结束时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("="*60)

if __name__ == '__main__':
    main()
