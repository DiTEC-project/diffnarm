import multiprocessing
import os
import traceback
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed

warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
from datetime import datetime

from src.utils import load_datasets, get_seeds
from src.experiments.rule_mining.run_rule_quality import (
    METHODS, METRICS, N_RUNS, _effective_cfg, rule_stats)
from src.experiments.rule_mining.diffnarm_runner import run_diffnarm

# ── config ────────────────────────────────────────────────────────────────────

N_PARALLEL = 10
DEVICE = 'cpu'

BASE_METHOD = 'diffnarm_equal_width'

# arm → overrides applied AFTER the per-dataset tuned params are merged
ARMS = {
    'masking': {},
    'denoising_0.3': {'corruption': 'denoising', 'noise_factor': 0.3},
    'denoising_0.5': {'corruption': 'denoising', 'noise_factor': 0.5},
    'denoising_0.7': {'corruption': 'denoising', 'noise_factor': 0.7},
}


def _parallel_task(args):
    import torch as _torch
    _torch.set_num_threads(1)
    cfg, df, seed, run_idx = args
    rules, exec_time, coverage, n_collapsed = run_diffnarm(df, {**cfg, 'device': DEVICE}, seed)
    return run_idx, seed, rules, exec_time, coverage, n_collapsed


def _log(method_name, dataset_name, run_idx, n_runs, stats, exec_time, coverage, n_collapsed):
    ts = datetime.now().strftime('%H:%M:%S')
    metric_parts = ' '.join(f'{m}={stats.get(m, float("nan")):.3f}' for m in METRICS)
    print(
        f"[{ts}] {method_name} | {dataset_name} | run {run_idx + 1}/{n_runs} | "
        f"rules={stats['n_rules']:.0f} {metric_parts} cov={coverage:.3f} collapsed={n_collapsed} time={exec_time:.1f}s",
        flush=True,
    )


if __name__ == '__main__':
    seeds = get_seeds(N_RUNS)
    datasets = load_datasets()
    per_run_rows = []
    average_rows = []

    for arm_name, arm_overrides in ARMS.items():
        for dataset_name, df in datasets.items():
            actual_cfg = _effective_cfg(BASE_METHOD, METHODS[BASE_METHOD], dataset_name)
            actual_cfg = {**actual_cfg, **arm_overrides, 'show_progress': False}
            run_results = []

            tasks = [(actual_cfg, df, seeds[i], i) for i in range(N_RUNS)]
            with ProcessPoolExecutor(max_workers=N_PARALLEL,
                                     mp_context=multiprocessing.get_context('spawn')) as pool:
                futures = {pool.submit(_parallel_task, t): t[3] for t in tasks}
                for future in as_completed(futures):
                    try:
                        run_idx, seed, rules, exec_time, coverage, n_collapsed = future.result()
                        stats = rule_stats(rules)
                        row = {
                            'arm': arm_name,
                            'corruption': arm_overrides.get('corruption', 'masking'),
                            'noise_factor': arm_overrides.get('noise_factor', np.nan),
                            'dataset': dataset_name,
                            'run': run_idx + 1, 'seed': seed,
                            'exec_time': exec_time, 'coverage': coverage,
                            'n_collapsed': n_collapsed, **stats,
                        }
                        run_results.append(row)
                        per_run_rows.append(row)
                        _log(arm_name, dataset_name, run_idx, N_RUNS, stats, exec_time, coverage,
                             n_collapsed)
                    except Exception as e:
                        ts = datetime.now().strftime('%H:%M:%S')
                        print(
                            f"[{ts}] {arm_name} | {dataset_name} | run {futures[future] + 1}/{N_RUNS} | "
                            f"ERROR: {e}\n{traceback.format_exc()}",
                            flush=True)

            if run_results:
                avg = {
                    'arm': arm_name,
                    'corruption': arm_overrides.get('corruption', 'masking'),
                    'noise_factor': arm_overrides.get('noise_factor', np.nan),
                    'dataset': dataset_name,
                    'n_runs': len(run_results),
                    'exec_time': np.mean([r['exec_time'] for r in run_results]),
                    **{k: np.nanmean([r[k] for r in run_results])
                       for k in ['n_rules', 'coverage', 'n_collapsed'] + METRICS},
                }
                average_rows.append(avg)

    os.makedirs('out', exist_ok=True)
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    out_path = f'out/masking_vs_denoising_{timestamp}.xlsx'

    numeric_cols = ['exec_time', 'n_rules', 'coverage'] + METRICS + ['n_collapsed']
    avg_df = pd.DataFrame(average_rows)
    overall_df = (
        avg_df.groupby('arm')[numeric_cols]
        .mean()
        .reset_index()
    )

    _per_run_cols = (['arm', 'corruption', 'noise_factor', 'dataset', 'run', 'seed',
                      'exec_time', 'n_rules', 'coverage'] + METRICS + ['n_collapsed'])
    _avg_cols = (['arm', 'corruption', 'noise_factor', 'dataset',
                  'exec_time', 'n_rules', 'coverage'] + METRICS + ['n_collapsed'])

    with pd.ExcelWriter(out_path, engine='openpyxl') as writer:
        pd.DataFrame(per_run_rows).reindex(columns=_per_run_cols).to_excel(writer, sheet_name='Per Run', index=False)
        avg_df.reindex(columns=_avg_cols).to_excel(writer, sheet_name='Averages', index=False)
        overall_df.to_excel(writer, sheet_name='Overall Averages', index=False)

    print(f'\nSaved → {out_path}')