import multiprocessing
import os
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime

import pandas as pd

from src.utils import load_datasets, get_seeds
from src.experiments.rule_mining.run_rule_quality import METHODS, _effective_cfg, dispatch, rule_stats, METRICS, DEVICE

METHOD_NAME = 'diffnarm'
N_RUNS = 10
N_PARALLEL = 10

BETA_CONFIGS = {
    'geometric_1_10': {'beta_schedule': 'geometric', 'beta_start': 1.0, 'beta_end': 10.0},
    'geometric_0.1_10': {'beta_schedule': 'geometric', 'beta_start': 0.1, 'beta_end': 10.0},
    'geometric_0.1_1': {'beta_schedule': 'geometric', 'beta_start': 0.1, 'beta_end': 1.0},
    'constant_1': {'beta_schedule': 'geometric', 'beta_start': 1.0, 'beta_end': 1.0},
    'constant_10': {'beta_schedule': 'geometric', 'beta_start': 10.0, 'beta_end': 10.0},
    'linear_1_10': {'beta_schedule': 'linear', 'beta_start': 1.0, 'beta_end': 10.0},
    'learnable': {'beta_schedule': 'learnable', 'beta_start': 1.0, 'beta_end': 10.0},
}


def _cfg_for(dataset_name, beta_cfg):
    eff = _effective_cfg(METHOD_NAME, METHODS[METHOD_NAME], dataset_name)
    return {**eff, **beta_cfg}


def _task(args):
    import torch
    torch.set_num_threads(1)
    label, dataset_name, cfg, df, seed, run_idx = args
    rules, exec_time, coverage, n_collapsed = dispatch(METHOD_NAME, {**cfg, 'device': DEVICE}, df, seed)
    return label, dataset_name, run_idx, seed, rules, exec_time, coverage, n_collapsed


if __name__ == '__main__':
    seeds = get_seeds(N_RUNS)
    datasets = load_datasets()
    rows = []

    for label, beta_cfg in BETA_CONFIGS.items():
        for dataset_name, df in datasets.items():
            cfg = _cfg_for(dataset_name, beta_cfg)
            tasks = [(label, dataset_name, cfg, df, seeds[i], i) for i in range(N_RUNS)]
            with ProcessPoolExecutor(max_workers=N_PARALLEL, mp_context=multiprocessing.get_context('spawn')) as pool:
                futures = {pool.submit(_task, t): t[5] for t in tasks}
                for future in as_completed(futures):
                    try:
                        lb, ds, run_idx, seed, rules, exec_time, coverage, n_collapsed = future.result()
                        stats = rule_stats(rules)
                        row = {'beta_config': lb, 'method': METHOD_NAME, 'dataset': ds, 'run': run_idx + 1,
                               'seed': seed, 'exec_time': exec_time, 'coverage': coverage,
                               'n_collapsed': n_collapsed, **stats}
                        rows.append(row)
                        ts = datetime.now().strftime('%H:%M:%S')
                        print(f"[{ts}] {lb} | {ds} | run {run_idx + 1}/{N_RUNS} | "
                              f"rules={stats['n_rules']:.0f} time={exec_time:.1f}s", flush=True)
                    except Exception as e:
                        print(f"{label} | {dataset_name} | ERROR: {e}\n{traceback.format_exc()}", flush=True)

    os.makedirs('out', exist_ok=True)
    ts = datetime.now().strftime('%Y%m%d_%H%M%S')
    out_path = f'out/beta_schedule_analysis_{ts}.xlsx'
    cols = ['beta_config', 'method', 'dataset', 'run', 'seed', 'exec_time', 'n_rules', 'coverage'] \
        + METRICS + ['n_collapsed']
    df_out = pd.DataFrame(rows).reindex(columns=cols)
    agg = ['exec_time', 'n_rules', 'coverage'] + METRICS + ['n_collapsed']

    with pd.ExcelWriter(out_path, engine='openpyxl') as writer:
        df_out.to_excel(writer, sheet_name='Per Run', index=False)
        df_out.groupby(['beta_config', 'dataset'])[agg].mean().reset_index().to_excel(
            writer, sheet_name='Averages', index=False)
        df_out.groupby('beta_config')[agg].mean().reset_index().to_excel(
            writer, sheet_name='Overall Averages', index=False)

    print(f'Saved -> {out_path}')
