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

DIFFNARM_METHODS = ['diffnarm_equal_width']
AERIAL_METHODS = ['aerial_equal_freq', 'aerial_equal_width', 'aerial_kmeans', 'aerial_zscore',
                  'aerial_jenks', 'aerial_gmm', 'aerial_optbinning']
FPGROWTH_METHODS = ['fpgrowth_equal_freq', 'fpgrowth_equal_width', 'fpgrowth_kmeans', 'fpgrowth_zscore',
                    'fpgrowth_jenks', 'fpgrowth_gmm', 'fpgrowth_optbinning']
METHOD_NAMES = DIFFNARM_METHODS

N_BINS_VALUES = [10]
N_RUNS = 10
N_PARALLEL = 10

# Per-n_bins retuned params, re-optimized for that bin count via tune_diffnarm.py / tune_aerial.py
# rather than reusing the n_bins=5 config. Applied type-based (all diffnarm_*/aerial_* variants
# share the same per-dataset tuning), matching _effective_cfg's n_bins=5 behavior.
_RULE_MINING_DIR = pathlib.Path(__file__).parent / 'rule_mining'
_RETUNED_DIFFNARM_PARAMS = {}
_RETUNED_AERIAL_PARAMS = {}
for _nb in N_BINS_VALUES:
    _dn_path = _RULE_MINING_DIR / f'diffnarm_best_params_{_nb}bins.json'
    if _dn_path.exists():
        with open(_dn_path) as _f:
            _RETUNED_DIFFNARM_PARAMS[_nb] = json.load(_f)['diffnarm']
    _ae_path = _RULE_MINING_DIR / f'aerial_best_params_{_nb}bins.json'
    if _ae_path.exists():
        with open(_ae_path) as _f:
            _RETUNED_AERIAL_PARAMS[_nb] = json.load(_f)


def _cfg_for(method_name, dataset_name, n_bins):
    eff = _effective_cfg(method_name, METHODS[method_name], dataset_name)
    cfg_type = METHODS[method_name]['type']
    if cfg_type == 'diffnarm':
        retuned = _RETUNED_DIFFNARM_PARAMS.get(n_bins, {}).get(dataset_name)
    elif cfg_type == 'aerial_disc':
        retuned = _RETUNED_AERIAL_PARAMS.get(n_bins, {}).get(dataset_name)
    else:
        retuned = None
    if retuned:
        eff = {**eff, **retuned}
    return {**eff, 'n_bins': n_bins}


def _task(args):
    import torch
    torch.set_num_threads(1)
    method_name, n_bins, dataset_name, cfg, df, seed, run_idx = args
    print(cfg)
    rules, exec_time, coverage, n_collapsed = dispatch(method_name, {**cfg, 'device': DEVICE}, df, seed)
    return method_name, n_bins, dataset_name, run_idx, seed, rules, exec_time, coverage, n_collapsed


if __name__ == '__main__':
    seeds = get_seeds(N_RUNS)
    datasets = load_datasets()
    rows = []

    for method_name in METHOD_NAMES:
        n_runs = 1 if METHODS[method_name]['deterministic'] else N_RUNS
        for n_bins in N_BINS_VALUES:
            for dataset_name, df in datasets.items():
                cfg = _cfg_for(method_name, dataset_name, n_bins)
                tasks = [(method_name, n_bins, dataset_name, cfg, df, seeds[i] if n_runs > 1 else None, i)
                         for i in range(n_runs)]
                with ProcessPoolExecutor(max_workers=N_PARALLEL,
                                         mp_context=multiprocessing.get_context('spawn')) as pool:
                    futures = {pool.submit(_task, t): t[6] for t in tasks}
                    for future in as_completed(futures):
                        try:
                            m, nb, ds, run_idx, seed, rules, exec_time, coverage, n_collapsed = future.result()
                            stats = rule_stats(rules)
                            row = {'method': m, 'n_bins': nb, 'dataset': ds, 'run': run_idx + 1, 'seed': seed,
                                   'exec_time': exec_time, 'coverage': coverage, 'n_collapsed': n_collapsed, **stats}
                            rows.append(row)
                            ts = datetime.now().strftime('%H:%M:%S')
                            print(f"[{ts}] {m} | n_bins={nb} | {ds} | run {run_idx + 1}/{n_runs} | "
                                  f"rules={stats['n_rules']:.0f} time={exec_time:.1f}s", flush=True)
                            print(stats)
                        except Exception as e:
                            print(f"{method_name} | n_bins={n_bins} | {dataset_name} | "
                                  f"ERROR: {e}\n{traceback.format_exc()}", flush=True)

    os.makedirs('out', exist_ok=True)
    ts = datetime.now().strftime('%Y%m%d_%H%M%S')
    out_path = f'out/n_bins_analysis_{ts}.xlsx'
    cols = ['method', 'n_bins', 'dataset', 'run', 'seed', 'exec_time', 'n_rules', 'coverage'] + METRICS + [
        'n_collapsed']
    df_out = pd.DataFrame(rows).reindex(columns=cols)
    agg = ['exec_time', 'n_rules', 'coverage'] + METRICS + ['n_collapsed']

    with pd.ExcelWriter(out_path, engine='openpyxl') as writer:
        df_out.to_excel(writer, sheet_name='Per Run', index=False)
        df_out.groupby(['method', 'n_bins', 'dataset'])[agg].mean().reset_index().to_excel(
            writer, sheet_name='Averages', index=False)
        df_out.groupby(['method', 'n_bins'])[agg].mean().reset_index().to_excel(
            writer, sheet_name='Overall Averages', index=False)

    print(f'Saved -> {out_path}')
