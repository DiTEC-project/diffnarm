import multiprocessing
import os
import time
import tracemalloc
import warnings

warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime

# ── config ─────────────────────────────────────────────────────────────────────

ROW_COUNTS = [10000]
COL_COUNTS = [5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 60, 70, 80, 90, 100]
N_RUNS = 3
N_PARALLEL = 1
SEED = 42
N_BINS = 5
DEVICE = 'cpu'

_MIN_ESTIMATES = {'rule_frequency': 0.25, 'rule_strength': 0.8}

METHODS = {
    'diffnarm': {
        'type': 'diffnarm',
        'n_bins': N_BINS, 'epochs': 2, 'lr': 5e-3, 'mask_prob': 0.75,
        'max_antecedents': 2, 'min_estimates': _MIN_ESTIMATES,
        'lambda_bce': 1, 'lambda_reg': 10,
        'lambda_conf_recon': 0,
        'beta_start': 1.0, 'beta_end': 10.0,
        'reg_placement': 'own_bins_only',
        'ae_updates_boundaries': True,
        'use_pairwise_support': True,
        'init_discretizer': 'equal_freq',
        'layer_dims': [2],
        'batch_size': 32,
        'device': DEVICE,
    },
    # 'aerial_equal_freq': {
    #     'type': 'aerial_disc',
    #     'discretizer': 'equal_freq',
    #     'n_bins': N_BINS, 'epochs': 2, 'lr': 5e-3,
    #     'max_antecedents': 2, 'min_estimates': _MIN_ESTIMATES,
    #     'layer_dims': [2],
    #     'batch_size': 32,
    #     'device': DEVICE,
    # },
    # 'fpgrowth_equal_freq_min_sup_0_2': {
    #     'type': 'fpgrowth',
    #     'discretizer': 'equal_freq',
    #     'n_bins': N_BINS, 'max_antecedents': 2,
    #     'min_support': 0.2, 'min_confidence': 0.8,
    # },
    # 'fpgrowth_equal_freq_min_sup_0_1': {
    #     'type': 'fpgrowth',
    #     'discretizer': 'equal_freq',
    #     'n_bins': N_BINS, 'max_antecedents': 2,
    #     'min_support': 0.1, 'min_confidence': 0.8,
    # },
    # 'fpgrowth_equal_freq_min_sup_0_01': {
    #     'type': 'fpgrowth',
    #     'discretizer': 'equal_freq',
    #     'n_bins': N_BINS, 'max_antecedents': 2,
    #     'min_support': 0.01, 'min_confidence': 0.8,
    # },
    # 'niaarm_gwo': {
    #     'type': 'niaarm', 'algorithm': 'gwo',
    #     'population_size': 200, 'max_evals': 50_000,
    # },
    # 'niaarm_hho': {
    #     'type': 'niaarm', 'algorithm': 'hho',
    #     'population_size': 200, 'max_evals': 50_000,
    # },
    # 'swarm_acor': {
    #     'type': 'swarm_narm', 'algorithm': 'acor',
    #     'archive_size': 200, 'ant_colony_size': 50, 'max_evals': 50_000,
    #     'q': 0.1, 'e': 0.85,
    # },
    # 'swarm_bat': {
    #     'type': 'swarm_narm', 'algorithm': 'bat',
    #     'population_size': 200, 'pareto_points': 3, 'max_evals': 50_000,
    # },
}

SELECTED_METHODS = list(METHODS.keys())


# ── synthetic data ─────────────────────────────────────────────────────────────

def make_synthetic(n_rows, n_cols, seed):
    rng = np.random.default_rng(seed)
    data = rng.standard_normal((n_rows, n_cols))
    return pd.DataFrame(data, columns=[f'feature_{i}' for i in range(n_cols)])


# ── dispatch (end-to-end, including pre-discretization) ───────────────────────

def _dispatch(cfg, df, seed):
    from src.experiments.rule_mining.diffnarm_runner import run_diffnarm
    from src.experiments.rule_mining.aerial_runner import run_aerial
    from src.experiments.rule_mining.baselines.niaarm_runner import run_niaarm
    from src.experiments.rule_mining.baselines.fpgrowth_runner import run_fpgrowth, DISCRETIZERS

    t = cfg['type']
    if t == 'diffnarm':
        return run_diffnarm(df, cfg, seed)
    if t == 'aerial_disc':
        df_disc = DISCRETIZERS[cfg['discretizer']](df, n_bins=cfg.get('n_bins', N_BINS))
        return run_aerial(df_disc, cfg, seed)
    if t == 'niaarm':
        return run_niaarm(df, cfg['algorithm'], cfg, seed)
    if t == 'fpgrowth':
        return run_fpgrowth(df, cfg['discretizer'], cfg)
    if t == 'swarm_narm':
        from src.experiments.rule_mining.baselines.swarm_narm_runner import run_swarm_narm
        return run_swarm_narm(df, cfg['algorithm'], cfg, seed)
    raise ValueError(f'Unknown method type: {t}')


# ── parallel task ──────────────────────────────────────────────────────────────

def _parallel_task(args):
    method_name, cfg, n_cols, n_rows, run_idx, seed = args
    df = make_synthetic(n_rows, n_cols, seed)

    tracemalloc.start()
    t0 = time.time()
    try:
        _dispatch(cfg, df, seed)
    except Exception as e:
        tracemalloc.stop()
        raise e
    elapsed = time.time() - t0
    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    return method_name, n_cols, n_rows, run_idx, seed, elapsed, peak_bytes / (1024 ** 2)


def _handle_result(result, results):
    method_name, n_cols, n_rows, run_idx, seed, elapsed, peak_mb = result
    results.setdefault((method_name, n_cols, n_rows), []).append((elapsed, peak_mb))
    ts = datetime.now().strftime('%H:%M:%S')
    print(f'[{ts}] {method_name} | n_cols={n_cols} n_rows={n_rows} run={run_idx + 1}: '
          f'{elapsed:.2f}s {peak_mb:.1f}MB', flush=True)


# ── main ───────────────────────────────────────────────────────────────────────

if __name__ == '__main__':
    seeds = [SEED + i for i in range(N_RUNS)]

    tasks = [
        (method_name, METHODS[method_name], n_cols, n_rows, run_idx, seed)
        for method_name in SELECTED_METHODS
        for n_cols in COL_COUNTS
        for n_rows in ROW_COUNTS
        for run_idx, seed in enumerate(seeds)
    ]

    results = {}  # (method_name, n_cols) -> list of (elapsed, peak_mb)

    if N_PARALLEL == 1:
        for task in tasks:
            method_name, _, n_cols, n_rows, run_idx, seed = task
            try:
                _handle_result(_parallel_task(task), results)
            except Exception as e:
                ts = datetime.now().strftime('%H:%M:%S')
                print(f'[{ts}] {method_name} | n_cols={n_cols} run={run_idx + 1}: ERROR ({e})',
                      flush=True)
    else:
        with ProcessPoolExecutor(max_workers=N_PARALLEL,
                                 mp_context=multiprocessing.get_context('spawn')) as pool:
            futures = {pool.submit(_parallel_task, t): t for t in tasks}
            for future in as_completed(futures):
                task = futures[future]
                method_name, _, n_cols, n_rows, run_idx, seed = task
                try:
                    _handle_result(future.result(), results)
                except Exception as e:
                    ts = datetime.now().strftime('%H:%M:%S')
                    print(f'[{ts}] {method_name} | n_cols={n_cols} run={run_idx + 1}: ERROR ({e})',
                          flush=True)

    rows = []
    for (method_name, n_cols, n_rows), measurements in sorted(results.items()):
        times = [m[0] for m in measurements]
        mems = [m[1] for m in measurements]
        rows.append({
            'method': method_name,
            'n_cols': n_cols,
            'n_rows': n_rows,
            'mean_time_s': np.mean(times),
            'std_time_s': np.std(times),
            'mean_peak_mb': np.mean(mems),
            'std_peak_mb': np.std(mems),
            'n_runs': len(times),
        })

    os.makedirs('out', exist_ok=True)
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    out_path = f'out/scalability_{timestamp}.xlsx'
    pd.DataFrame(rows).to_excel(out_path, index=False)
    print(f'\nSaved → {out_path}')
