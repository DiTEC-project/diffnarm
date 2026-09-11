import json
import multiprocessing
import pathlib
import warnings

warnings.filterwarnings('ignore')

import torch
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import optuna

optuna.logging.set_verbosity(optuna.logging.WARNING)
from optuna.storages import JournalStorage, JournalFileStorage

from src.utils import load_datasets
from src.experiments.rule_mining.diffnarm_runner import run_diffnarm
from src.experiments.rule_mining.baselines.aerial_prediscretized import run_aerial_prediscretized

# ── config ─────────────────────────────────────────────────────────────────────

N_TUNE_RUNS = 5  # seeds per trial
N_OPTUNA_JOBS = 10  # parallel Optuna trials
N_TRIALS = 30  # Optuna trials per (method, dataset)

TUNE_DATASETS = None
DEVICE = 'cpu'

# AERIAL_DISCRETIZERS = ['equal_freq', 'equal_width', 'kmeans', 'zscore', 'jenks', 'gmm', 'optbinning']
AERIAL_DISCRETIZERS = ['equal_width']

# Initialization the diffnarm tuning optimizes for — must match the diffnarm_{disc}
# variant whose results are reported (run_diffnarm defaults to equal_freq otherwise)
INIT_DISCRETIZER = 'equal_width'

# Same values as run_rule_quality.py / run_rule_generalizability.py so tuning is
# scored under the exact extraction gate the experiments evaluate with
DATASET_RULE_FREQUENCY = {
    'magic_gamma_telescope': 0.02,
    'breast_cancer': 0.1,
    'heart_disease': 0.1,
}

_diffnarm_BASE = {
    'n_bins': 5,
    'lr': 5e-3,
    'max_antecedents': 2,
    'min_estimates': {'rule_frequency': 0.25, 'rule_strength': 0.8},
    'lambda_bce': 1,
    'lambda_reg': 10,
    'lambda_conf_recon': 0,
    'beta_start': 1.0,
    'beta_end': 10.0,
    'reg_placement': 'own_bins_only',
    'ae_updates_boundaries': True,
    'use_pairwise_support': True,
    'init_discretizer': INIT_DISCRETIZER,
}

_AERIAL_BASE = {
    'n_bins': 5,
    'lr': 5e-3,
    'max_antecedents': 2,
    'min_estimates': {'rule_frequency': 0.25, 'rule_strength': 0.8},
}

# SEARCH SPACES
# Only the keys listed here are tuned by Optuna. Everything else in the resulting
# params comes from (in increasing priority): *_BASE above, then that dataset's
# existing entry in the output file (if the output file already exists) — so
# narrowing the search space to e.g. just 'collapse_threshold' and pointing
# _diffnarm_OUT_PATH at an already-tuned file keeps the rest of that dataset's
# tuned values fixed and only searches the new key.
#
# spec shapes: {'type': 'int'|'float', 'low', 'high', 'log': bool (optional)}
#              {'type': 'categorical', 'choices': list | callable(n_cols) -> list}

DIFFNARM_SEARCH_SPACE = {
    'epochs': {'type': 'int', 'low': 5, 'high': 10},
    'lr': {'type': 'float', 'low': 1e-4, 'high': 1e-2, 'log': True},
    'batch_size': {'type': 'categorical', 'choices': [4, 8, 16, 32, 64]},
    'layer_dims': {'type': 'categorical', 'choices': lambda n_cols: [[2], [4], [8], [16], [n_cols]]},
    'mask_prob': {'type': 'float', 'low': 0.5, 'high': 0.75},
    'lambda_reg': {'type': 'int', 'low': 10, 'high': 30},
    # 'collapse_threshold': {'type': 'float', 'low': 0.25, 'high': 0.9},
}

AERIAL_SEARCH_SPACE = {
    'epochs': {'type': 'int', 'low': 2, 'high': 10},
    'lr': {'type': 'float', 'low': 1e-4, 'high': 1e-2, 'log': True},
    'batch_size': {'type': 'categorical', 'choices': [4, 8, 16, 32, 64]},
    'layer_dims': {'type': 'categorical', 'choices': lambda n_cols: [[2], [4], [8], [16], [n_cols]]},
}


def _suggest(trial, name, spec, n_cols):
    t = spec['type']
    if t == 'categorical':
        choices = spec['choices']
        if callable(choices):
            choices = choices(n_cols)
        return trial.suggest_categorical(name, choices)
    if t == 'int':
        return trial.suggest_int(name, spec['low'], spec['high'], log=spec.get('log', False))
    if t == 'float':
        return trial.suggest_float(name, spec['low'], spec['high'], log=spec.get('log', False))
    raise ValueError(f'unknown search-space type for {name!r}: {t!r}')


def _build_params(trial, base, search_space, existing_for_dataset, n_cols):
    params = {**base, **existing_for_dataset}
    for name, spec in search_space.items():
        params[name] = _suggest(trial, name, spec, n_cols)
    return params


def _search_space_tag(search_space):
    return '-'.join(sorted(search_space))


def _dataset_min_estimates(base, dataset_name):
    rf = DATASET_RULE_FREQUENCY.get(dataset_name, base['min_estimates']['rule_frequency'])
    return {**base['min_estimates'], 'rule_frequency': rf}


_diffnarm_LOG_PATH = pathlib.Path(__file__).parent / 'tune_diffnarm_diffnarm.log'
_AERIAL_LOG_PATH = pathlib.Path(__file__).parent / 'tune_aerial.log'
_diffnarm_OUT_PATH = pathlib.Path(__file__).parent / 'diffnarm_best_params.json'
_AERIAL_OUT_PATH = pathlib.Path(__file__).parent / 'aerial_best_params.json'

_EXECUTOR = None


def _get_executor():
    global _EXECUTOR
    if _EXECUTOR is None:
        _EXECUTOR = ProcessPoolExecutor(
            max_workers=N_OPTUNA_JOBS * N_TUNE_RUNS,
            mp_context=multiprocessing.get_context('spawn'),
        )
    return _EXECUTOR


def _run_diffnarm_seed(args):
    torch.set_num_threads(1)
    df, params, seed, device = args
    return run_diffnarm(df, {**params, 'device': device}, seed=seed)[0]


def _run_aerial_seed(args):
    torch.set_num_threads(1)
    df, discretizer, params, seed, device = args
    return run_aerial_prediscretized(df, discretizer, {**params, 'device': device}, seed=seed)[0]


def _score(rules_list):
    scores = []
    for rules in rules_list:
        if not rules:
            scores.append(0.0)
        else:
            conf = np.mean([r['confidence'] for r in rules])
            zhang = np.mean([r['zhang'] for r in rules])
            scores.append(conf * zhang)
    return float(np.mean(scores) - np.std(scores))


def _parallel_score(runner_fn, args_list):
    results = list(_get_executor().map(runner_fn, args_list))
    return _score(results)


def _diffnarm_objective(trial, df, dataset_name, existing_for_dataset):
    n_cols = len(df.columns)
    params = _build_params(trial, _diffnarm_BASE, DIFFNARM_SEARCH_SPACE, existing_for_dataset, n_cols)
    params['min_estimates'] = _dataset_min_estimates(_diffnarm_BASE, dataset_name)
    return _parallel_score(_run_diffnarm_seed, [(df, params, s, DEVICE) for s in range(N_TUNE_RUNS)])


def _aerial_objective(trial, df, discretizer, dataset_name, existing_for_dataset):
    n_cols = len(df.columns)
    params = _build_params(trial, _AERIAL_BASE, AERIAL_SEARCH_SPACE, existing_for_dataset, n_cols)
    params['min_estimates'] = _dataset_min_estimates(_AERIAL_BASE, dataset_name)
    return _parallel_score(_run_aerial_seed, [(df, discretizer, params, s, DEVICE) for s in range(N_TUNE_RUNS)])


def _tune(study_name, objective_fn, log_path):
    storage = JournalStorage(JournalFileStorage(str(log_path)))
    study = optuna.create_study(
        direction='maximize',
        study_name=study_name,
        storage=storage,
        load_if_exists=True,
        pruner=optuna.pruners.MedianPruner(n_startup_trials=10, n_warmup_steps=0),
    )
    remaining = max(0, N_TRIALS - len(study.trials))
    if remaining == 0:
        print(f'    already {N_TRIALS} trials, skipping.')
    else:
        print(f'    {remaining} trials (resuming from {N_TRIALS - remaining})...')
        study.optimize(objective_fn, n_trials=remaining, n_jobs=N_OPTUNA_JOBS)
    print(f'    best={study.best_value:.4f}  params={study.best_params}')
    return study.best_params


if __name__ == '__main__':
    datasets = load_datasets(names=TUNE_DATASETS)

    diffnarm_best = {}
    if _diffnarm_OUT_PATH.exists():
        with open(_diffnarm_OUT_PATH) as f:
            diffnarm_best = json.load(f)

    aerial_best = {}
    if _AERIAL_OUT_PATH.exists():
        with open(_AERIAL_OUT_PATH) as f:
            aerial_best = json.load(f)

    diffnarm_tag = _search_space_tag(DIFFNARM_SEARCH_SPACE)
    aerial_tag = _search_space_tag(AERIAL_SEARCH_SPACE)

    for name, df in datasets.items():
        print(f'\n[{name}] diffnarm')
        existing = diffnarm_best.get('diffnarm', {}).get(name, {})
        best = _tune(
            f'diffnarm_{diffnarm_tag}_{name}',
            lambda t: _diffnarm_objective(t, df, name, existing), _diffnarm_LOG_PATH
        )
        diffnarm_best.setdefault('diffnarm', {})[name] = {**existing, **best}
        with open(_diffnarm_OUT_PATH, 'w') as f:
            json.dump(diffnarm_best, f, indent=2)
        print(f'  saved → {_diffnarm_OUT_PATH}')

        for disc in AERIAL_DISCRETIZERS:
            method_key = f'aerial_{disc}'
            print(f'[{name}] {method_key}')
            existing = aerial_best.get(method_key, {}).get(name, {})
            best = _tune(
                f'{method_key}_{aerial_tag}_{name}',
                lambda t, d=disc, e=existing: _aerial_objective(t, df, d, name, e), _AERIAL_LOG_PATH
            )
            aerial_best.setdefault(method_key, {})[name] = {**existing, **best}
        with open(_AERIAL_OUT_PATH, 'w') as f:
            json.dump(aerial_best, f, indent=2)
        print(f'  saved → {_AERIAL_OUT_PATH}')

    print(f'\nDone. diffnarm → {_diffnarm_OUT_PATH}  aerial → {_AERIAL_OUT_PATH}')
    if _EXECUTOR is not None:
        _EXECUTOR.shutdown()
