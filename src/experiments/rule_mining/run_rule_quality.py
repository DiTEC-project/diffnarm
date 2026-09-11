import json
import logging
import multiprocessing
import os
import pathlib
import traceback
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed

warnings.filterwarnings('ignore')

_aerial_logger = logging.getLogger("aerial")
_aerial_logger.setLevel(logging.DEBUG)
if not _aerial_logger.handlers:
    _h = logging.StreamHandler()
    _h.setLevel(logging.DEBUG)
    _aerial_logger.addHandler(_h)

import numpy as np
import pandas as pd
from datetime import datetime

from src.utils import load_datasets, get_seeds
from src.experiments.rule_mining.diffnarm_runner import run_diffnarm
from src.experiments.rule_mining.aerial_runner import run_aerial
from src.experiments.rule_mining.baselines.niaarm_runner import run_niaarm
from src.experiments.rule_mining.baselines.fpgrowth_runner import run_fpgrowth, DISCRETIZERS
from src.experiments.rule_mining.baselines.swarm_narm_runner import run_swarm_narm

N_RUNS = 10
N_PARALLEL = 10
DEVICE = 'cpu'
DATASET_RULE_FREQUENCY = {
    'magic_gamma_telescope': 0.02,
    'breast_cancer': 0.1,
    'heart_disease': 0.1,
}

TUNED_PARAMS_PATH = pathlib.Path(__file__).parent / 'diffnarm_best_params.json'
AERIAL_TUNED_PARAMS_PATH = pathlib.Path(__file__).parent / 'aerial_best_params.json'
NIAARM_TUNED_PARAMS_PATH = pathlib.Path(__file__).parent / 'niaarm_best_params.json'

with open(TUNED_PARAMS_PATH) as f:
    DATASET_OVERRIDES = json.load(f)

with open(AERIAL_TUNED_PARAMS_PATH) as f:
    _AERIAL_DATASET_PARAMS = json.load(f)

_NIAARM_DATASET_PARAMS = {}
if NIAARM_TUNED_PARAMS_PATH.exists():
    with open(NIAARM_TUNED_PARAMS_PATH) as f:
        _NIAARM_DATASET_PARAMS = json.load(f)

# Single point of control: metrics reported in all outputs and Excel sheets.
# Keys must match the normalized rule dict keys returned by all runners.
METRICS = ['support', 'confidence', 'zhang']

_AERIAL_TYPES = ('diffnarm', 'aerial_disc')

_DEFAULT_MIN_ESTIMATES = {'rule_frequency': 0.25, 'rule_strength': 0.8}

METHODS = {
    'diffnarm': {
        'type': 'diffnarm', 'deterministic': False, 'beta_mode': 'anneal',
        'n_runs': N_RUNS,
        'n_bins': 5, 'epochs': 5, 'lr': 5e-3, 'mask_prob': 0.75,
        'max_antecedents': 2, 'min_estimates': _DEFAULT_MIN_ESTIMATES,
        'lambda_bce': 1, 'lambda_reg': 10,
        'lambda_conf_recon': 0,
        'beta_start': 1.0, 'beta_end': 10.0,
        'reg_placement': 'own_bins_only',
        'ae_updates_boundaries': True,
        'use_pairwise_support': True,
    },
    'bce_mdmm': {
        'type': 'diffnarm', 'deterministic': False, 'beta_mode': 'anneal',
        'n_runs': N_RUNS,
        'n_bins': 5, 'epochs': 5, 'lr': 5e-3, 'mask_prob': 0.75,
        'max_antecedents': 2, 'min_estimates': _DEFAULT_MIN_ESTIMATES,
        'lambda_bce': 1, 'lambda_reg': 10,
        'lambda_conf_recon': 0,
        'beta_start': 0.1, 'beta_end': 10.0,
        'reg_placement': 'own_bins_only',
        'ae_updates_boundaries': True,
        'use_pairwise_support': True,
        'mdmm_mode': 'bce_primary',
        'mdmm_constraint_type': 'max',
        'mdmm_max_secondary': 0.1,
        'mdmm_init_weight': 10,
    },
    'aerial_equal_freq': {
        'type': 'aerial_disc', 'deterministic': False,
        'n_runs': N_RUNS,
        'discretizer': 'equal_freq',
        'n_bins': 5, 'epochs': 2, 'lr': 5e-3,
        'max_antecedents': 2, 'min_estimates': _DEFAULT_MIN_ESTIMATES,
    },
    'aerial_equal_width': {
        'type': 'aerial_disc', 'deterministic': False,
        'n_runs': N_RUNS,
        'discretizer': 'equal_width',
        'n_bins': 5, 'epochs': 2, 'lr': 5e-3,
        'max_antecedents': 2, 'min_estimates': _DEFAULT_MIN_ESTIMATES,
    },
    'aerial_kmeans': {
        'type': 'aerial_disc', 'deterministic': False,
        'n_runs': N_RUNS,
        'discretizer': 'kmeans',
        'n_bins': 5, 'epochs': 2, 'lr': 5e-3,
        'max_antecedents': 2, 'min_estimates': _DEFAULT_MIN_ESTIMATES,
    },
    'aerial_zscore': {
        'type': 'aerial_disc', 'deterministic': False,
        'n_runs': N_RUNS,
        'discretizer': 'zscore',
        'n_bins': 5, 'epochs': 2, 'lr': 5e-3,
        'max_antecedents': 2, 'min_estimates': _DEFAULT_MIN_ESTIMATES,
    },
    'aerial_jenks': {
        'type': 'aerial_disc', 'deterministic': False,
        'n_runs': N_RUNS,
        'discretizer': 'jenks',
        'n_bins': 5, 'epochs': 2, 'lr': 5e-3,
        'max_antecedents': 2, 'min_estimates': _DEFAULT_MIN_ESTIMATES,
    },
    'aerial_gmm': {
        'type': 'aerial_disc', 'deterministic': False,
        'n_runs': N_RUNS,
        'discretizer': 'gmm',
        'n_bins': 5, 'epochs': 2, 'lr': 5e-3,
        'max_antecedents': 2, 'min_estimates': _DEFAULT_MIN_ESTIMATES,
    },
    'aerial_optbinning': {
        'type': 'aerial_disc', 'deterministic': False,
        'n_runs': N_RUNS,
        'discretizer': 'optbinning',
        'n_bins': 5, 'epochs': 2, 'lr': 5e-3,
        'max_antecedents': 2, 'min_estimates': _DEFAULT_MIN_ESTIMATES,
    },
    'niaarm_de': {
        'type': 'niaarm', 'deterministic': False,
        'n_runs': N_RUNS,
        'algorithm': 'de',
        'population_size': 200, 'max_evals': 50000,
    },
    'niaarm_pso': {
        'type': 'niaarm', 'deterministic': False,
        'n_runs': N_RUNS,
        'algorithm': 'pso',
        'population_size': 200, 'max_evals': 50000,
    },
    'niaarm_ba': {
        'type': 'niaarm', 'deterministic': False,
        'n_runs': N_RUNS,
        'algorithm': 'ba',
        'population_size': 200, 'max_evals': 50000,
    },
    'niaarm_ga': {
        'type': 'niaarm', 'deterministic': False,
        'n_runs': N_RUNS,
        'algorithm': 'ga',
        'population_size': 200, 'max_evals': 50000,
    },
    'niaarm_hho': {
        'type': 'niaarm', 'deterministic': False,
        'n_runs': N_RUNS,
        'algorithm': 'hho',
        'population_size': 200, 'max_evals': 50000,
    },
    'niaarm_gwo': {
        'type': 'niaarm', 'deterministic': False,
        'n_runs': N_RUNS,
        'algorithm': 'gwo',
        'population_size': 200, 'max_evals': 50000,
    },
    'swarm_narm_acor_r': {
        'type': 'swarm_narm', 'deterministic': False,
        'n_runs': N_RUNS,
        'algorithm': 'acor',
        'archive_size': 200, 'ant_colony_size': 50, 'max_evals': 50_000,
        'q': 0.1, 'e': 0.85,
    },
    'swarm_narm_mob_arm': {
        'type': 'swarm_narm', 'deterministic': False,
        'n_runs': N_RUNS,
        'algorithm': 'bat',
        'population_size': 200, 'pareto_points': 3, 'max_evals': 50_000,
    },
    'swarm_narm_mocanar': {
        'type': 'swarm_narm', 'deterministic': False,
        'n_runs': N_RUNS,
        'algorithm': 'cuckoo',
        'population_size': 200, 'num_of_increment': 3, 'max_evals': 50_000,
    },
    'swarm_narm_mopar': {
        'type': 'swarm_narm', 'deterministic': False,
        'n_runs': N_RUNS,
        'algorithm': 'particle',
        'population_size': 200, 'max_evals': 50_000,
    },
    'fpgrowth_equal_freq': {
        'type': 'fpgrowth', 'deterministic': True,
        'n_runs': 1,
        'discretizer': 'equal_freq',
        'n_bins': 5, 'max_antecedents': 2
    },
    'fpgrowth_equal_width': {
        'type': 'fpgrowth', 'deterministic': True,
        'n_runs': 1,
        'discretizer': 'equal_width',
        'n_bins': 5, 'max_antecedents': 2
    },
    'fpgrowth_kmeans': {
        'type': 'fpgrowth', 'deterministic': True,
        'n_runs': 1,
        'discretizer': 'kmeans',
        'n_bins': 5, 'max_antecedents': 2
    },
    'fpgrowth_zscore': {
        'type': 'fpgrowth', 'deterministic': True,
        'n_runs': 1,
        'discretizer': 'zscore',
        'n_bins': 5, 'max_antecedents': 2
    },
    'fpgrowth_jenks': {
        'type': 'fpgrowth', 'deterministic': True,
        'n_runs': 1,
        'discretizer': 'jenks',
        'n_bins': 5, 'max_antecedents': 2
    },
    'fpgrowth_gmm': {
        'type': 'fpgrowth', 'deterministic': True,
        'n_runs': 1,
        'discretizer': 'gmm',
        'n_bins': 5, 'max_antecedents': 2
    },
    'fpgrowth_optbinning': {
        'type': 'fpgrowth', 'deterministic': True,
        'n_runs': 1,
        'discretizer': 'optbinning',
        'n_bins': 5, 'max_antecedents': 2
    },
}

for _disc in ['equal_freq', 'equal_width', 'kmeans', 'zscore', 'jenks', 'gmm', 'optbinning']:
    METHODS[f'diffnarm_{_disc}'] = {**METHODS['diffnarm'], 'init_discretizer': _disc}
    METHODS[f'bce_mdmm_{_disc}'] = {**METHODS['bce_mdmm'], 'init_discretizer': _disc}

# if True, also save each run's rules (antecedents, consequent, support,
# confidence, zhang) to out/rules_{method}_{dataset}_{ts}.xlsx, one sheet per seed
SAVE_RULES_XLSX = True


def _print_rules(method_name, dataset_name, seed, rules):
    print(f"  rules ({method_name} | {dataset_name} | seed={seed}):")
    for r in rules:
        print(f"    IF {r.get('antecedents')}  THEN {r.get('consequent')}  "
              f"[supp={r.get('support', float('nan')):.3f} conf={r.get('confidence', float('nan')):.3f} "
              f"zhang={r.get('zhang', float('nan')):.3f}]")


def _save_rules_xlsx(rules_by_dataset, out_path):
    """One sheet per dataset, all seeds' rules stacked."""
    with pd.ExcelWriter(out_path, engine='openpyxl') as writer:
        for dataset_name, rules_by_seed in rules_by_dataset.items():
            rows = [
                {'seed': seed, **{k: r.get(k) for k in ['antecedents', 'consequent', 'support', 'confidence', 'zhang']}}
                for seed, rules in rules_by_seed.items() for r in rules
            ]
            pd.DataFrame(rows).to_excel(writer, sheet_name=dataset_name[:31], index=False)


def rule_stats(rules):
    if not rules:
        return {'n_rules': 0, **{m: np.nan for m in METRICS}}
    return {
        'n_rules': len(rules),
        **{m: float(np.nanmean([r.get(m, np.nan) for r in rules])) for m in METRICS},
    }


def dispatch(method_name, cfg, df, seed):
    t = cfg['type']
    if t == 'diffnarm':
        return run_diffnarm(df, cfg, seed)  # (rules, exec_time, coverage, n_collapsed)
    elif t == 'aerial_disc':
        rules, exec_time, coverage = run_aerial(DISCRETIZERS[cfg['discretizer']](df, n_bins=cfg.get('n_bins', 5)), cfg,
                                                seed)
    elif t == 'niaarm':
        rules, exec_time, coverage = run_niaarm(df, cfg['algorithm'], cfg, seed)
    elif t == 'swarm_narm':
        rules, exec_time, coverage = run_swarm_narm(df, cfg['algorithm'], cfg, seed)
    elif t == 'fpgrowth':
        rules, exec_time, coverage = run_fpgrowth(df, cfg['discretizer'], cfg)
    else:
        raise ValueError(f"Unknown method type: {t}")
    return rules, exec_time, coverage, 0


def _parallel_task(args):
    import torch as _torch
    _torch.set_num_threads(1)
    method_name, cfg, df, seed, run_idx = args
    rules, exec_time, coverage, n_collapsed = dispatch(method_name, {**cfg, 'device': DEVICE}, df, seed)
    return run_idx, seed, rules, exec_time, coverage, n_collapsed


def _log(method_name, dataset_name, run_idx, n_runs, stats, exec_time, coverage, n_collapsed):
    ts = datetime.now().strftime('%H:%M:%S')
    metric_parts = ' '.join(f'{m}={stats.get(m, float("nan")):.3f}' for m in METRICS)
    print(
        f"[{ts}] {method_name} | {dataset_name} | run {run_idx + 1}/{n_runs} | "
        f"rules={stats['n_rules']:.0f} {metric_parts} cov={coverage:.3f} collapsed={n_collapsed} time={exec_time:.1f}s",
        flush=True,
    )


def _effective_cfg(method_name, cfg, dataset_name):
    """Apply per-dataset overrides for diffnarm, aerial, and niaarm."""
    overrides = {}
    if cfg['type'] in ('diffnarm'):
        dataset_params = DATASET_OVERRIDES.get('diffnarm', {})
        if dataset_name in dataset_params:
            overrides.update(dataset_params[dataset_name])
    if cfg['type'] == 'aerial_disc' and dataset_name in _AERIAL_DATASET_PARAMS:
        overrides.update(_AERIAL_DATASET_PARAMS[dataset_name])
    if cfg['type'] == 'niaarm' and method_name in _NIAARM_DATASET_PARAMS:
        if dataset_name in _NIAARM_DATASET_PARAMS[method_name]:
            overrides.update(_NIAARM_DATASET_PARAMS[method_name][dataset_name])
    if cfg['type'] == 'swarm_narm' and method_name in _NIAARM_DATASET_PARAMS:
        if dataset_name in _NIAARM_DATASET_PARAMS[method_name]:
            overrides.update(_NIAARM_DATASET_PARAMS[method_name][dataset_name])
    result = {**cfg, **overrides} if overrides else cfg
    if cfg['type'] in _AERIAL_TYPES:
        rf = DATASET_RULE_FREQUENCY.get(dataset_name, _DEFAULT_MIN_ESTIMATES['rule_frequency'])
        me = dict(result.get('min_estimates', {}))
        me['rule_frequency'] = rf
        result = {**result, 'min_estimates': me}
    elif cfg['type'] == 'fpgrowth':
        rf = DATASET_RULE_FREQUENCY.get(dataset_name, _DEFAULT_MIN_ESTIMATES['rule_frequency'])
        result = {**result, 'min_support': rf, 'min_confidence': _DEFAULT_MIN_ESTIMATES['rule_strength']}
    elif cfg['type'] == 'swarm_narm':
        rf = DATASET_RULE_FREQUENCY.get(dataset_name, _DEFAULT_MIN_ESTIMATES['rule_frequency'])
        result = {**result, 'min_support': rf, 'min_confidence': _DEFAULT_MIN_ESTIMATES['rule_strength']}
    return result


if __name__ == '__main__':
    seeds = get_seeds(N_RUNS)
    # use the "names" variable of load_datasets() to select individual datasets, the default is all
    datasets = load_datasets()
    per_run_rows = []
    average_rows = []
    rules_by_dataset = {}
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')

    # Possible options for "selected methods" array

    # "diffnarm_equal_freq", "diffnarm_equal_width", "diffnarm_kmeans", "diffnarm_zscore",
    #                         "diffnarm_jenks", "diffnarm_gmm", "diffnarm_optbinning"
    # "niaarm_de", "niaarm_ba", "niaarm_ga", "niaarm_pso"
    # "swarm_narm_acor_r", "swarm_narm_mob_arm", "swarm_narm_mocanar"
    # "fpgrowth_equal_freq", "fpgrowth_equal_width", "fpgrowth_kmeans", "fpgrowth_zscore",
    #                         "fpgrowth_jenks", "fpgrowth_gmm", "fpgrowth_optbinning"
    # "aerial_equal_freq", "aerial_equal_width", "aerial_kmeans", "aerial_zscore",
    #                         "aerial_jenks", "aerial_gmm", "aerial_optbinning"
    selected_methods = ["diffnarm_equal_width"]

    for method_name, cfg in {k: v for k, v in METHODS.items() if k in selected_methods}.items():
        n_runs = cfg['n_runs']
        for dataset_name, df in datasets.items():
            print(dataset_name)
            actual_cfg = _effective_cfg(method_name, cfg, dataset_name)
            run_results = []
            rules_by_seed = {}

            if N_PARALLEL > 1 and n_runs > 1:
                tasks = [
                    (method_name, actual_cfg, df, seeds[i] if n_runs > 1 else None, i)
                    for i in range(n_runs)
                ]
                with ProcessPoolExecutor(max_workers=N_PARALLEL,
                                         mp_context=multiprocessing.get_context('spawn')) as pool:
                    futures = {pool.submit(_parallel_task, t): t[4] for t in tasks}
                    for future in as_completed(futures):
                        try:
                            run_idx, seed, rules, exec_time, coverage, n_collapsed = future.result()
                            stats = rule_stats(rules)
                            row = {
                                'method': method_name, 'dataset': dataset_name,
                                'run': run_idx + 1, 'seed': seed,
                                'exec_time': exec_time, 'coverage': coverage,
                                'n_collapsed': n_collapsed, **stats,
                            }
                            run_results.append(row)
                            per_run_rows.append(row)
                            if SAVE_RULES_XLSX:
                                rules_by_seed[seed] = rules
                                _print_rules(method_name, dataset_name, seed, rules)
                            _log(method_name, dataset_name, run_idx, n_runs, stats, exec_time, coverage,
                                 n_collapsed)
                        except Exception as e:
                            ts = datetime.now().strftime('%H:%M:%S')
                            print(
                                f"[{ts}] {method_name} | {dataset_name} | run {futures[future] + 1}/{n_runs} | ERROR: {e}\n{traceback.format_exc()}",
                                flush=True)
            else:
                for run_idx in range(n_runs):
                    seed = seeds[run_idx] if n_runs > 1 else None
                    try:
                        rules, exec_time, coverage, n_collapsed = dispatch(method_name,
                                                                           {**actual_cfg, 'device': DEVICE}, df, seed)
                        stats = rule_stats(rules)
                        row = {
                            'method': method_name, 'dataset': dataset_name,
                            'run': run_idx + 1, 'seed': seed,
                            'exec_time': exec_time, 'coverage': coverage,
                            'n_collapsed': n_collapsed, **stats,
                        }
                        run_results.append(row)
                        per_run_rows.append(row)
                        if SAVE_RULES_XLSX:
                            rules_by_seed[seed] = rules
                            _print_rules(method_name, dataset_name, seed, rules)
                        _log(method_name, dataset_name, run_idx, n_runs, stats, exec_time, coverage, n_collapsed)
                    except Exception as e:
                        ts = datetime.now().strftime('%H:%M:%S')
                        print(
                            f"[{ts}] {method_name} | {dataset_name} | run {run_idx + 1}/{n_runs} | ERROR: {e}\n{traceback.format_exc()}",
                            flush=True)

            if run_results:
                avg = {
                    'method': method_name, 'dataset': dataset_name,
                    'n_runs': len(run_results),
                    'exec_time': np.mean([r['exec_time'] for r in run_results]),
                    **{k: np.nanmean([r[k] for r in run_results])
                       for k in ['n_rules', 'coverage', 'n_collapsed'] + METRICS},
                }
                average_rows.append(avg)

            if SAVE_RULES_XLSX and rules_by_seed:
                rules_by_dataset[dataset_name] = rules_by_seed

    os.makedirs('out', exist_ok=True)

    if SAVE_RULES_XLSX and rules_by_dataset:
        rules_path = f'out/rules_{timestamp}.xlsx'
        _save_rules_xlsx(rules_by_dataset, rules_path)
        print(f'Rules saved -> {rules_path}')

    out_path = f'out/rule_quality_{timestamp}.xlsx'

    avg_df = pd.DataFrame(average_rows)
    numeric_cols = ['exec_time', 'n_rules', 'coverage'] + METRICS + ['n_collapsed']
    overall_avg_df = (
        avg_df.groupby('method')[numeric_cols]
        .mean()
        .reset_index()
    )

    _per_run_cols = ['method', 'dataset', 'run', 'seed', 'exec_time', 'n_rules', 'coverage'] + METRICS + ['n_collapsed']
    _avg_cols = ['method', 'dataset', 'exec_time', 'n_rules', 'coverage'] + METRICS + ['n_collapsed']

    with pd.ExcelWriter(out_path, engine='openpyxl') as writer:
        pd.DataFrame(per_run_rows).reindex(columns=_per_run_cols).to_excel(writer, sheet_name='Per Run', index=False)
        avg_df.reindex(columns=_avg_cols).to_excel(writer, sheet_name='Averages', index=False)
        overall_avg_df.to_excel(writer, sheet_name='Overall Averages', index=False)
        params_rows = []
        _skip = {'type', 'deterministic', 'n_runs'}
        for method_name, cfg in METHODS.items():
            for dataset_name in datasets:
                eff = _effective_cfg(method_name, cfg, dataset_name)
                row = {'method': method_name, 'dataset': dataset_name}
                for pk, pv in eff.items():
                    if pk in _skip:
                        continue
                    if isinstance(pv, dict):
                        for sk, sv in pv.items():
                            row[f'{pk}.{sk}'] = sv
                    else:
                        row[pk] = pv
                params_rows.append(row)
        pd.DataFrame(params_rows).to_excel(writer, sheet_name='Params', index=False)

    print(f'\nSaved → {out_path}')
