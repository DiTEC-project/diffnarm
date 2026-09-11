import multiprocessing
import os
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime

import pandas as pd

from src.utils import load_datasets, get_seeds
from src.experiments.rule_mining.run_rule_quality import (
    METHODS, _effective_cfg, dispatch, rule_stats, METRICS, DEVICE, _DEFAULT_MIN_ESTIMATES,
)

METHOD_NAME = 'diffnarm_equal_width'
N_RUNS = 10
N_PARALLEL = 10

SWEEPS = [
    {'param': 'rule_frequency', 'values': [0.5, 0.4, 0.3, 0.25, 0.2, 0.1],
     'fixed': {'rule_strength': _DEFAULT_MIN_ESTIMATES['rule_strength']}},
    {'param': 'rule_strength', 'values': [0.5, 0.6, 0.7, 0.8, 0.9],
     'fixed': {'rule_frequency': _DEFAULT_MIN_ESTIMATES['rule_frequency']}},
]


def _cfg_for(dataset_name, sweep_param, fixed, value):
    eff = _effective_cfg(METHOD_NAME, METHODS[METHOD_NAME], dataset_name)
    return {**eff, 'min_estimates': {**fixed, sweep_param: value}}


def _task(args):
    import torch
    torch.set_num_threads(1)
    sweep_param, value, dataset_name, cfg, df, seed, run_idx = args
    rules, exec_time, coverage, n_collapsed = dispatch(METHOD_NAME, {**cfg, 'device': DEVICE}, df, seed)
    return sweep_param, value, dataset_name, run_idx, seed, rules, exec_time, coverage, n_collapsed


if __name__ == '__main__':
    seeds = get_seeds(N_RUNS)
    datasets = load_datasets()
    rows = []

    for sweep in SWEEPS:
        sweep_param, values, fixed = sweep['param'], sweep['values'], sweep['fixed']
        for value in values:
            for dataset_name, df in datasets.items():
                cfg = _cfg_for(dataset_name, sweep_param, fixed, value)
                tasks = [(sweep_param, value, dataset_name, cfg, df, seeds[i], i) for i in range(N_RUNS)]
                with ProcessPoolExecutor(max_workers=N_PARALLEL,
                                          mp_context=multiprocessing.get_context('spawn')) as pool:
                    futures = {pool.submit(_task, t): t[6] for t in tasks}
                    for future in as_completed(futures):
                        try:
                            sp, v, ds, run_idx, seed, rules, exec_time, coverage, n_collapsed = future.result()
                            stats = rule_stats(rules)
                            row = {'sweep_param': sp, 'value': v, 'method': METHOD_NAME, 'dataset': ds,
                                   'run': run_idx + 1, 'seed': seed, 'exec_time': exec_time, 'coverage': coverage,
                                   'n_collapsed': n_collapsed, **stats}
                            rows.append(row)
                            ts = datetime.now().strftime('%H:%M:%S')
                            print(f"[{ts}] {sp}={v} | {ds} | run {run_idx + 1}/{N_RUNS} | "
                                  f"rules={stats['n_rules']:.0f} time={exec_time:.1f}s", flush=True)
                        except Exception as e:
                            print(f"{sweep_param}={value} | {dataset_name} | ERROR: {e}\n{traceback.format_exc()}",
                                  flush=True)

    os.makedirs('out', exist_ok=True)
    ts = datetime.now().strftime('%Y%m%d_%H%M%S')
    out_path = f'out/hyperparam_rule_gates_{ts}.xlsx'
    cols = ['sweep_param', 'value', 'method', 'dataset', 'run', 'seed', 'exec_time', 'n_rules', 'coverage'] \
        + METRICS + ['n_collapsed']
    df_out = pd.DataFrame(rows).reindex(columns=cols)
    agg = ['exec_time', 'n_rules', 'coverage'] + METRICS + ['n_collapsed']

    with pd.ExcelWriter(out_path, engine='openpyxl') as writer:
        df_out.to_excel(writer, sheet_name='Per Run', index=False)
        df_out.groupby(['sweep_param', 'value', 'dataset'])[agg].mean().reset_index().to_excel(
            writer, sheet_name='Averages', index=False)
        df_out.groupby(['sweep_param', 'value'])[agg].mean().reset_index().to_excel(
            writer, sheet_name='Overall Averages', index=False)

    print(f'Saved -> {out_path}')
