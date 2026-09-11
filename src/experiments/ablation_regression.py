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

N_PARALLEL = 10
DEVICE = 'cpu'

DISCRETIZERS = ['equal_freq', 'equal_width', 'kmeans', 'zscore', 'jenks', 'gmm', 'optbinning']

# ablation arm → overrides applied AFTER the per-dataset tuned params are merged
ABLATIONS = {
    'reg': {},
    'noreg': {'lambda_reg': 0},  # setting lambda_reg to 0 means do not propagate regression loss to boundary learning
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

    for disc in DISCRETIZERS:
        base_name = f'diffnarm_{disc}'
        base_cfg = METHODS[base_name]
        for abl_name, abl_overrides in ABLATIONS.items():
            method_name = f'bce_{abl_name}_{disc}'
            for dataset_name, df in datasets.items():
                actual_cfg = _effective_cfg(base_name, base_cfg, dataset_name)
                actual_cfg = {**actual_cfg, **abl_overrides, 'show_progress': False}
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
                                'method': method_name, 'ablation': abl_name, 'discretizer': disc,
                                'dataset': dataset_name,
                                'run': run_idx + 1, 'seed': seed,
                                'exec_time': exec_time, 'coverage': coverage,
                                'n_collapsed': n_collapsed, **stats,
                            }
                            run_results.append(row)
                            per_run_rows.append(row)
                            _log(method_name, dataset_name, run_idx, N_RUNS, stats, exec_time, coverage,
                                 n_collapsed)
                        except Exception as e:
                            ts = datetime.now().strftime('%H:%M:%S')
                            print(
                                f"[{ts}] {method_name} | {dataset_name} | run {futures[future] + 1}/{N_RUNS} | "
                                f"ERROR: {e}\n{traceback.format_exc()}",
                                flush=True)

                if run_results:
                    avg = {
                        'method': method_name, 'ablation': abl_name, 'discretizer': disc,
                        'dataset': dataset_name,
                        'n_runs': len(run_results),
                        'exec_time': np.mean([r['exec_time'] for r in run_results]),
                        **{k: np.nanmean([r[k] for r in run_results])
                           for k in ['n_rules', 'coverage', 'n_collapsed'] + METRICS},
                    }
                    average_rows.append(avg)

    os.makedirs('out', exist_ok=True)
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    out_path = f'out/ablation_regression_{timestamp}.xlsx'

    numeric_cols = ['exec_time', 'n_rules', 'coverage'] + METRICS + ['n_collapsed']
    avg_df = pd.DataFrame(average_rows)
    overall_avg_df = (
        avg_df.groupby(['method', 'ablation', 'discretizer'])[numeric_cols]
        .mean()
        .reset_index()
    )
    ablation_df = (
        avg_df.groupby('ablation')[numeric_cols]
        .mean()
        .reset_index()
    )

    _per_run_cols = (['method', 'ablation', 'discretizer', 'dataset', 'run', 'seed',
                      'exec_time', 'n_rules', 'coverage'] + METRICS + ['n_collapsed'])
    _avg_cols = (['method', 'ablation', 'discretizer', 'dataset',
                  'exec_time', 'n_rules', 'coverage'] + METRICS + ['n_collapsed'])

    with pd.ExcelWriter(out_path, engine='openpyxl') as writer:
        pd.DataFrame(per_run_rows).reindex(columns=_per_run_cols).to_excel(writer, sheet_name='Per Run', index=False)
        avg_df.reindex(columns=_avg_cols).to_excel(writer, sheet_name='Averages', index=False)
        overall_avg_df.to_excel(writer, sheet_name='Overall Averages', index=False)
        ablation_df.to_excel(writer, sheet_name='Ablation Summary', index=False)

    print(f'\nSaved → {out_path}')
