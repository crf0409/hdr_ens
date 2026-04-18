#!/usr/bin/env python
"""
Experiment runner for batch training of all models.
Runs baseline and ablation experiments as defined in config.
"""

import os
import sys
import json
import subprocess
import argparse
from pathlib import Path
from datetime import datetime
from typing import List, Dict, Optional
import pandas as pd


# Add project root to path
PROJECT_ROOT = Path(__file__).parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT / 'project' / 'scripts'))

from config import get_config


def run_experiment(
    experiment_name: str,
    gpu_id: int = 0,
    epochs: Optional[int] = None,
    batch_size: Optional[int] = None
) -> Dict:
    """
    Run a single experiment.

    Args:
        experiment_name: Name of experiment from config
        gpu_id: GPU device ID
        epochs: Override number of epochs
        batch_size: Override batch size

    Returns:
        Dictionary with experiment results
    """
    print(f"\n{'='*60}")
    print(f"Running experiment: {experiment_name}")
    print(f"{'='*60}\n")

    cmd = [
        sys.executable,
        str(PROJECT_ROOT / 'project' / 'scripts' / 'train.py'),
        '--experiment', experiment_name,
        '--device', f'cuda:{gpu_id}'
    ]

    if epochs:
        cmd.extend(['--epochs', str(epochs)])
    if batch_size:
        cmd.extend(['--batch_size', str(batch_size)])

    # Run training
    start_time = datetime.now()

    try:
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            check=True
        )
        success = True
        error_msg = None
    except subprocess.CalledProcessError as e:
        success = False
        error_msg = e.stderr
        print(f"Experiment failed: {e}")

    end_time = datetime.now()
    duration = (end_time - start_time).total_seconds()

    return {
        'experiment': experiment_name,
        'success': success,
        'duration_seconds': duration,
        'error': error_msg,
        'start_time': start_time.isoformat(),
        'end_time': end_time.isoformat()
    }


def run_all_experiments(
    experiments: List[str],
    gpu_ids: List[int] = [0],
    parallel: bool = False,
    epochs: Optional[int] = None,
    batch_size: Optional[int] = None
) -> pd.DataFrame:
    """
    Run multiple experiments.

    Args:
        experiments: List of experiment names
        gpu_ids: List of GPU IDs for parallel training
        parallel: Run experiments in parallel
        epochs: Override epochs
        batch_size: Override batch size

    Returns:
        DataFrame with results summary
    """
    results = []

    if parallel and len(gpu_ids) > 1:
        # Run experiments in parallel on different GPUs
        import multiprocessing as mp

        def worker(exp_name, gpu_id, queue):
            result = run_experiment(exp_name, gpu_id, epochs, batch_size)
            queue.put(result)

        queue = mp.Queue()
        processes = []

        for i, exp_name in enumerate(experiments):
            gpu_id = gpu_ids[i % len(gpu_ids)]
            p = mp.Process(target=worker, args=(exp_name, gpu_id, queue))
            processes.append(p)

            if len(processes) >= len(gpu_ids):
                # Wait for a slot
                for p in processes:
                    p.start()
                for p in processes:
                    p.join()
                    result = queue.get()
                    results.append(result)
                processes = []

        # Handle remaining
        for p in processes:
            p.start()
        for p in processes:
            p.join()
            result = queue.get()
            results.append(result)
    else:
        # Run sequentially
        for exp_name in experiments:
            result = run_experiment(exp_name, gpu_ids[0], epochs, batch_size)
            results.append(result)

    return pd.DataFrame(results)


def collect_results(experiments: List[str]) -> pd.DataFrame:
    """
    Collect and compare results from completed experiments.
    """
    from evaluate import compare_experiments

    config = get_config()
    results_dir = config['evaluation'].reports_dir

    all_results = {}

    for exp_name in experiments:
        results_file = results_dir / f"{exp_name}_results.json"
        if results_file.exists():
            with open(results_file) as f:
                all_results[exp_name] = json.load(f)
        else:
            print(f"Warning: No results found for {exp_name}")

    if all_results:
        return compare_experiments(all_results, results_dir)
    else:
        return pd.DataFrame()


def main():
    parser = argparse.ArgumentParser(description='Run experiments')
    parser.add_argument('--experiments', nargs='+', default=None,
                        help='Specific experiments to run (default: all)')
    parser.add_argument('--gpu', nargs='+', type=int, default=[0],
                        help='GPU IDs to use')
    parser.add_argument('--parallel', action='store_true',
                        help='Run in parallel on multiple GPUs')
    parser.add_argument('--epochs', type=int, default=None,
                        help='Override epochs')
    parser.add_argument('--batch_size', type=int, default=None,
                        help='Override batch size')
    parser.add_argument('--baselines_only', action='store_true',
                        help='Run only baseline experiments')
    parser.add_argument('--ablation_only', action='store_true',
                        help='Run only ablation experiments')
    parser.add_argument('--collect', action='store_true',
                        help='Collect and compare results only')
    args = parser.parse_args()

    config = get_config()
    all_experiments = list(config['experiment'].experiments.keys())

    # Filter experiments
    if args.experiments:
        experiments = [e for e in args.experiments if e in all_experiments]
    elif args.baselines_only:
        experiments = [e for e in all_experiments if 'baseline' in e.lower()]
    elif args.ablation_only:
        experiments = [e for e in all_experiments if 'ablation' in e.lower()]
    else:
        experiments = all_experiments

    print(f"Experiments to run: {experiments}")

    if args.collect:
        # Just collect and compare results
        results_df = collect_results(experiments)
        if not results_df.empty:
            print("\nExperiment Comparison:")
            print(results_df.to_string())
    else:
        # Run experiments
        results_df = run_all_experiments(
            experiments,
            gpu_ids=args.gpu,
            parallel=args.parallel,
            epochs=args.epochs,
            batch_size=args.batch_size
        )

        # Save run summary
        output_dir = PROJECT_ROOT / 'results' / 'experiment_runs'
        output_dir.mkdir(parents=True, exist_ok=True)

        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        results_df.to_csv(output_dir / f'run_summary_{timestamp}.csv', index=False)

        print("\n" + "="*60)
        print("Experiment Run Summary")
        print("="*60)
        print(results_df.to_string())

        # Collect final results
        print("\n" + "="*60)
        print("Collecting Results...")
        print("="*60)
        collect_results(experiments)


if __name__ == '__main__':
    main()
