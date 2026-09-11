import json
import multiprocessing
import os
import pathlib
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime

import pandas as pd

from src.utils import load_datasets, get_seeds
from src.experiments.rule_mining.run_rule_quality import METHODS, _effective_cfg, dispatch, rule_stats, METRICS, DEVICE

METHOD_NAME = 'diffnarm_equal_width'
N_RUNS = 10
N_PARALLEL = 10

COLLAPSE_THRESHOLD_VALUES = [0.25, 0.375, 0.5, 0.625, 0.75]
N_BINS_VALUES = [5]

# Per-n_bins retuned params, matching n_bins_analysis.py's pattern.
_RULE_MINING_DIR = pathlib.Path(__file__).parent / 'rule_mining'
_RETUNED_DIFFNARM_PARAMS = {}
for _nb in N_BINS_VALUES:
    _dn_path = _RULE_MINING_DIR / f'diffnarm_best_params_{_nb}bins.json'
    if _dn_path.exists():
        with open(_dn_path) as _f:
            _RETUNED_DIFFNARM_PARAMS[_nb] = json.load(_f)['diffnarm']


def _cfg_for(dataset_name, collapse_threshold, n_bins):
    eff = _effective_cfg(METHOD_NAME, METHODS[METHOD_NAME], dataset_name)
    retuned = _RETUNED_DIFFNARM_PARAMS.get(n_bins, {}).get(dataset_name)
    if retuned:
        eff = {**eff, **retuned}
    return {**eff, 'n_bins': n_bins, 'collapse_threshold': collapse_threshold}


def _task(args):
    import torch
    torch.set_num_threads(1)
    collapse_threshold, n_bins, dataset_name, cfg, df, seed, run_idx = args
    rules, exec_time, coverage, n_collapsed = dispatch(METHOD_NAME, {**cfg, 'device': DEVICE}, df, seed)
    return collapse_threshold, n_bins, dataset_name, run_idx, seed, rules, exec_time, coverage, n_collapsed


if __name__ == '__main__':
    seeds = get_seeds(N_RUNS)
    datasets = load_datasets()
    rows = []

    for n_bins in N_BINS_VALUES:
        for collapse_threshold in COLLAPSE_THRESHOLD_VALUES:
            for dataset_name, df in datasets.items():
                cfg = _cfg_for(dataset_name, collapse_threshold, n_bins)
                tasks = [(collapse_threshold, n_bins, dataset_name, cfg, df, seeds[i], i) for i in range(N_RUNS)]
                with ProcessPoolExecutor(max_workers=N_PARALLEL,
                                         mp_context=multiprocessing.get_context('spawn')) as pool:
                    futures = {pool.submit(_task, t): t[6] for t in tasks}
                    for future in as_completed(futures):
                        try:
                            ct, nb, ds, run_idx, seed, rules, exec_time, coverage, n_collapsed = future.result()
                            stats = rule_stats(rules)
                            row = {'collapse_threshold': ct, 'n_bins': nb, 'method': METHOD_NAME, 'dataset': ds,
                                   'run': run_idx + 1, 'seed': seed, 'exec_time': exec_time, 'coverage': coverage,
                                   'n_collapsed': n_collapsed, **stats}
                            rows.append(row)
                            ts = datetime.now().strftime('%H:%M:%S')
                            print(f"[{ts}] collapse_threshold={ct} | n_bins={nb} | {ds} | run {run_idx + 1}/{N_RUNS} | "
                                  f"rules={stats['n_rules']:.0f} collapsed={n_collapsed} time={exec_time:.1f}s", flush=True)
                        except Exception as e:
                            print(f"collapse_threshold={collapse_threshold} | n_bins={n_bins} | {dataset_name} | "
                                  f"ERROR: {e}\n{traceback.format_exc()}", flush=True)

    os.makedirs('out', exist_ok=True)
    ts = datetime.now().strftime('%Y%m%d_%H%M%S')
    out_path = f'out/collapse_threshold_analysis_{ts}.xlsx'
    cols = ['collapse_threshold', 'n_bins', 'method', 'dataset', 'run', 'seed', 'exec_time', 'n_rules', 'coverage'] \
        + METRICS + ['n_collapsed']
    df_out = pd.DataFrame(rows).reindex(columns=cols)
    agg = ['exec_time', 'n_rules', 'coverage'] + METRICS + ['n_collapsed']

    with pd.ExcelWriter(out_path, engine='openpyxl') as writer:
        df_out.to_excel(writer, sheet_name='Per Run', index=False)
        df_out.groupby(['collapse_threshold', 'n_bins', 'dataset'])[agg].mean().reset_index().to_excel(
            writer, sheet_name='Averages', index=False)
        df_out.groupby(['collapse_threshold', 'n_bins'])[agg].mean().reset_index().to_excel(
            writer, sheet_name='Overall Averages', index=False)

    print(f'Saved -> {out_path}')
