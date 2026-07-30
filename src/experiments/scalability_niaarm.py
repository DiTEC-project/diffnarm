import contextlib
import io
import json
import multiprocessing
import os
import pathlib
import time
import traceback
import warnings
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed

warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
from datetime import datetime
from niaarm import Dataset, get_rules

from src.utils import load_datasets, get_seeds
from src.experiments.rule_mining.baselines.niaarm_runner import ALGORITHMS, coverage
from src.experiments.rule_mining.baselines.swarm_narm_runner import (
    _numeric_only, _sanitize_df, _set_seeds,
    _acor_iterations, _bat_iterations, _cuckoo_generations,
    _solutions_to_rules,
    _acor_masks, _bat_masks, _cuckoo_masks,
)
from src.experiments.rule_mining.baselines.swarm_narm.ant_colony import AntColonyOptimization
from src.experiments.rule_mining.baselines.swarm_narm.bat_algorithm import BatAlgorithm
from src.experiments.rule_mining.baselines.swarm_narm.cuckoo_search import CuckooSearchOptimization
from src.experiments.rule_mining.baselines.swarm_narm.helpers.data_discretization import find_intervals
from src.experiments.rule_mining.run_rule_quality import DATASET_RULE_FREQUENCY, _DEFAULT_MIN_ESTIMATES

# ── config ────────────────────────────────────────────────────────────────────

MAX_EVALS = 50000
EVAL_STEP = 5000
EVAL_CHECKPOINTS = list(range(EVAL_STEP, MAX_EVALS + 1, EVAL_STEP))

N_RUNS = 3
N_PARALLEL = 45
SEEDS = get_seeds(N_RUNS)

DATASET_NAMES = ["ionosphere"]

NIAARM_METHODS = {
    'niaarm_hho': {'algorithm': 'hho', 'population_size': 200, 'levy': 0.01},
    'niaarm_gwo': {'algorithm': 'gwo', 'population_size': 200},
}

SWARM_METHODS = {
    'swarm_acor': {
        'algorithm': 'acor',
        'archive_size': 200, 'ant_colony_size': 50, 'q': 0.1, 'e': 0.85,
    },
    'swarm_bat': {
        'algorithm': 'bat',
        'population_size': 200, 'pareto_points': 3,
    },
}

# per-dataset tuned params, merged over the base configs like run_rule_quality._effective_cfg
_BEST_PARAMS_PATH = pathlib.Path(__file__).parent / 'rule_mining' / 'niaarm_best_params.json'
with open(_BEST_PARAMS_PATH) as f:
    _BEST_PARAMS = json.load(f)

_TUNED_KEYS = {
    'niaarm_hho': 'niaarm_hho',
    'niaarm_gwo': 'niaarm_gwo',
    'swarm_acor': 'swarm_narm_acor_r',
    'swarm_bat':  'swarm_narm_mob_arm',
}


def _effective_params(method_name, method_type, params, dataset_name):
    overrides = _BEST_PARAMS.get(_TUNED_KEYS[method_name], {}).get(dataset_name, {})
    p = {**params, **overrides}
    if method_type == 'swarm':
        p['min_support'] = DATASET_RULE_FREQUENCY.get(dataset_name,
                                                      _DEFAULT_MIN_ESTIMATES['rule_frequency'])
        p['min_confidence'] = _DEFAULT_MIN_ESTIMATES['rule_strength']
    return p

# ── metric helpers ─────────────────────────────────────────────────────────────

def _summarize_rules(rules):
    if not rules:
        return {'n_rules': 0, 'avg_support': float('nan'), 'avg_confidence': float('nan'),
                'avg_zhang': float('nan')}
    return {
        'n_rules': len(rules),
        'avg_support': float(np.mean([r['support'] for r in rules])),
        'avg_confidence': float(np.mean([r['confidence'] for r in rules])),
        'avg_zhang': float(np.nanmean([r['zhang'] for r in rules])),
    }


def _summarize_niaarm_rules(rules):
    if not rules:
        return {'n_rules': 0, 'avg_support': float('nan'), 'avg_confidence': float('nan'),
                'avg_zhang': float('nan')}
    return {
        'n_rules': len(rules),
        'avg_support': float(np.mean([float(r.support) for r in rules])),
        'avg_confidence': float(np.mean([float(r.confidence) for r in rules])),
        'avg_zhang': float(np.nanmean([float(r.zhang) for r in rules])),
    }


def _average_summaries(summaries):
    return {
        'n_rules': float(np.mean([s['n_rules'] for s in summaries])),
        'avg_support': float(np.nanmean([s['avg_support'] for s in summaries])),
        'avg_confidence': float(np.nanmean([s['avg_confidence'] for s in summaries])),
        'avg_zhang': float(np.nanmean([s['avg_zhang'] for s in summaries])),
        'coverage': float(np.nanmean([s['coverage'] for s in summaries])),
    }


# ── swarm helper ───────────────────────────────────────────────────────────────

def _run_swarm_once(df, algo_name, p, seed):
    _set_seeds(seed)
    if algo_name == 'acor':
        aco = AntColonyOptimization(
            data=df,
            archive_size=p.get('archive_size', 50),
            ant_colony_size=p.get('ant_colony_size', 200),
            max_iterations=_acor_iterations(p),
            alpha1=p.get('alpha1', 4), alpha2=p.get('alpha2', 4),
            alpha3=p.get('alpha3', 1), alpha4=p.get('alpha4', 0.001),
            alpha5=p.get('alpha5', 1),
            q=p.get('q', 0.1), e=p.get('e', 0.85),
        )
        with contextlib.redirect_stdout(io.StringIO()):
            solutions = aco.ant_colony_optimization_for_continuous_domains()
        rules, cov = _solutions_to_rules(solutions, _acor_masks, df)

    elif algo_name == 'bat':
        bat = BatAlgorithm(
            data=df,
            population_size=p.get('population_size', 200),
            iterations=_bat_iterations(p),
            pareto_points=p.get('pareto_points', 3),
            alpha=p.get('alpha', 0.9), beta=p.get('beta', 0.5),
            gamma=p.get('gamma', 0.9), delta=p.get('delta', 0.1),
            min_support=p.get('min_support', 0.1),
            min_confidence=p.get('min_confidence', 0.8),
        )
        with contextlib.redirect_stdout(io.StringIO()):
            solutions = bat.mob_arm()
        attrs = bat.attributes
        intervals = find_intervals(df, attrs)
        id_to_interval = {attr: {id_: iv for id_, iv in intervals[attr]} for attr in attrs}
        rules, cov = _solutions_to_rules(solutions, _bat_masks, df,
                                         extra=(id_to_interval, attrs))

    elif algo_name == 'cuckoo':
        cs = CuckooSearchOptimization(
            data=df,
            population_size=p.get('population_size', 200),
            pa=p.get('pa', 0.25), pmut=p.get('pmut', 0.1),
            num_of_tourn=p.get('num_of_tourn', 5),
            max_generation=_cuckoo_generations(p),
            num_of_increment=p.get('num_of_increment', 3),
            num_of_rnd_cuckoo=p.get('num_of_rnd_cuckoo', 5),
            w1=p.get('w1', 0.5), w2=p.get('w2', 0.5), w3=p.get('w3', 0.5),
            min_support=p.get('min_support', 0.1),
            min_confidence=p.get('min_confidence', 0.8),
        )
        with contextlib.redirect_stdout(io.StringIO()):
            solutions = cs.multi_objective_cuckoo_search_algorithm()
        rules, cov = _solutions_to_rules(solutions, _cuckoo_masks, df)

    else:
        raise ValueError(f"Unknown SwarmNARM algorithm: {algo_name}")

    return rules, cov


# ── parallel task ─────────────────────────────────────────────────────────────

def _parallel_task(args):
    method_name, method_type, params, df, max_evals, seed = args
    p = {**params, 'max_evals': max_evals}
    t0 = time.time()
    if method_type == 'niaarm':
        algo = ALGORITHMS[params['algorithm']](p, seed)
        rules, _ = get_rules(Dataset(df), algo, ('support', 'confidence'),
                             max_evals=max_evals, logging=False)
        summary = _summarize_niaarm_rules(rules)
        summary['coverage'] = coverage(rules, df)
    else:
        df_clean = _numeric_only(_sanitize_df(df))
        rules, cov = _run_swarm_once(df_clean, params['algorithm'], p, seed)
        summary = _summarize_rules(rules)
        summary['coverage'] = cov
    return method_name, max_evals, time.time() - t0, summary


# ── main ──────────────────────────────────────────────────────────────────────

if __name__ == '__main__':
    datasets = load_datasets(names=DATASET_NAMES)

    for dataset_name, df in datasets.items():
        print(f"\n=== Dataset: {dataset_name} ===", flush=True)

        tasks = []
        for method_name, params in NIAARM_METHODS.items():
            p = _effective_params(method_name, 'niaarm', params, dataset_name)
            for max_evals in EVAL_CHECKPOINTS:
                for seed in SEEDS:
                    tasks.append((method_name, 'niaarm', p, df, max_evals, seed))
        for method_name, params in SWARM_METHODS.items():
            p = _effective_params(method_name, 'swarm', params, dataset_name)
            for max_evals in EVAL_CHECKPOINTS:
                for seed in SEEDS:
                    tasks.append((method_name, 'swarm', p, df, max_evals, seed))

        bucket = defaultdict(list)  # (method_name, max_evals) -> [(elapsed, summary)]

        with ProcessPoolExecutor(max_workers=N_PARALLEL,
                                 mp_context=multiprocessing.get_context('spawn')) as pool:
            futures = {pool.submit(_parallel_task, t): t for t in tasks}
            for future in as_completed(futures):
                t = futures[future]
                method_name, method_type, params, _, max_evals, seed = t
                try:
                    mn, me, elapsed, summary = future.result()
                    bucket[(mn, me)].append((elapsed, summary))
                    ts = datetime.now().strftime('%H:%M:%S')
                    print(f"[{ts}] {mn} | max_evals={me:>6} | seed={seed} | "
                          f"time={elapsed:.1f}s | rules={summary['n_rules']} | "
                          f"conf={summary['avg_confidence']:.3f} | "
                          f"cov={summary['coverage']:.3f}", flush=True)
                except Exception as e:
                    ts = datetime.now().strftime('%H:%M:%S')
                    print(f"[{ts}] {method_name} | max_evals={max_evals} | seed={seed} | "
                          f"ERROR: {e}\n{traceback.format_exc()}", flush=True)

        rows = []
        for (method_name, max_evals), run_data in sorted(bucket.items()):
            avg = _average_summaries([s for _, s in run_data])
            rows.append({
                'dataset': dataset_name,
                'method': method_name,
                'max_evals': max_evals,
                'exec_time': float(np.mean([e for e, _ in run_data])),
                **avg,
            })

        os.makedirs('out', exist_ok=True)
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        out_path = f'out/scalability_{dataset_name}_{timestamp}.xlsx'

        result_df = pd.DataFrame(rows, columns=['dataset', 'method', 'max_evals',
                                                 'exec_time', 'n_rules',
                                                 'avg_support', 'avg_confidence',
                                                 'avg_zhang', 'coverage'])
        with pd.ExcelWriter(out_path, engine='openpyxl') as writer:
            result_df.to_excel(writer, sheet_name='Scalability', index=False)

        print(f'\nSaved → {out_path}')