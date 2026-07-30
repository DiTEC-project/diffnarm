import json
import pathlib
import warnings

warnings.filterwarnings('ignore')

from concurrent.futures import ProcessPoolExecutor
import numpy as np
import optuna

optuna.logging.set_verbosity(optuna.logging.WARNING)
from optuna.storages import JournalStorage, JournalFileStorage

from src.utils import load_datasets
from src.experiments.rule_mining.baselines.niaarm_runner import run_niaarm
from src.experiments.rule_mining.baselines.swarm_narm_runner import run_swarm_narm

# ── configurations ─────────────────────────────────────────────────────────────────────

N_TUNE_RUNS = 5  # seeds per trial — all run in parallel
N_OPTUNA_JOBS = 15  # parallel Optuna trials
N_TRIALS = 150  # Optuna trials per (algorithm, dataset)
# Numerical only datasets (for swarm_narm, niaarm works on both numerical and categorical):
# ["ionosphere", "breast_cancer", "yeast", "spambase", "magic_gamma_telescope"]
TUNE_DATASETS = ["ionosphere", "breast_cancer", "yeast", "spambase", "magic_gamma_telescope"]

POPULATION_SIZE = 50
MAX_EVALS = 10000

LOG_PATH = pathlib.Path(__file__).parent / 'tune_niaarm.log'
OUT_PATH = pathlib.Path(__file__).parent / 'niaarm_best_params.json'

EXECUTOR = None


def get_executor():
    global EXECUTOR
    if EXECUTOR is None:
        EXECUTOR = ProcessPoolExecutor(max_workers=N_OPTUNA_JOBS * N_TUNE_RUNS)
    return EXECUTOR


def run_niaarm_seed(args):
    algorithm_name, df, params, seed = args
    return run_niaarm(df, algorithm_name, params, seed=seed)[0]


def run_swarm_narm_seed(args):
    algorithm_name, df, params, seed = args
    return run_swarm_narm(df, algorithm_name, params, seed=seed)[0]


def score(rules_list):
    scores = []
    for rules in rules_list:
        if not rules:
            scores.append(0.0)
        else:
            conf = np.mean([r['confidence'] for r in rules])
            zhang = np.mean([r['zhang'] for r in rules])
            scores.append(conf * zhang)
    return float(np.mean(scores) - np.std(scores))


def parallel_score(algorithm_name, df, params):
    args_list = [(algorithm_name, df, params, s) for s in range(N_TUNE_RUNS)]
    results = list(get_executor().map(run_niaarm_seed, args_list))
    return score(results)


def parallel_score_swarm_narm(algorithm_name, df, params):
    args_list = [(algorithm_name, df, params, s) for s in range(N_TUNE_RUNS)]
    results = list(get_executor().map(run_swarm_narm_seed, args_list))
    return score(results)


# ── objectives ─────────────────────────────────────────────────────────────────

def de_objective(trial, df):
    params = {
        'population_size': POPULATION_SIZE,
        'max_evals': MAX_EVALS,
        'differential_weight': trial.suggest_float('differential_weight', 0.1, 2.0),
        'crossover_probability': trial.suggest_float('crossover_probability', 0.1, 1.0),
    }
    return parallel_score('de', df, params)


def pso_objective(trial, df):
    params = {
        'population_size': POPULATION_SIZE,
        'max_evals': MAX_EVALS,
        'c1': trial.suggest_float('c1', 0.5, 4.0),
        'c2': trial.suggest_float('c2', 0.5, 4.0),
        'w': trial.suggest_float('w', 0.1, 1.5),
    }
    return parallel_score('pso', df, params)


def ba_objective(trial, df):
    params = {
        'population_size': POPULATION_SIZE,
        'max_evals': MAX_EVALS,
        'loudness': trial.suggest_float('loudness', 0.1, 2.0),
        'pulse_rate': trial.suggest_float('pulse_rate', 0.1, 1.0),
        'alpha': trial.suggest_float('alpha', 0.5, 1.0),
        'gamma': trial.suggest_float('gamma', 0.01, 0.5),
        'min_frequency': trial.suggest_float('min_frequency', 0.0, 1.0),
        'max_frequency': trial.suggest_float('max_frequency', 1.0, 4.0),
    }
    return parallel_score('ba', df, params)


def ga_objective(trial, df):
    params = {
        'population_size': POPULATION_SIZE,
        'max_evals': MAX_EVALS,
        'tournament_size': trial.suggest_int('tournament_size', 2, 10),
        'mutation_rate': trial.suggest_float('mutation_rate', 0.0, 1.0),
        'crossover_rate': trial.suggest_float('crossover_rate', 0.0, 1.0),
    }
    return parallel_score('ga', df, params)


def hho_objective(trial, df):
    params = {
        'population_size': POPULATION_SIZE,
        'max_evals': MAX_EVALS,
        'levy': trial.suggest_float('levy', 1e-4, 1.0, log=True),
    }
    return parallel_score('hho', df, params)


def gwo_objective(trial, df):
    params = {
        'population_size': POPULATION_SIZE,
        'max_evals': MAX_EVALS,
    }
    return parallel_score('gwo', df, params)


def acor_r_objective(trial, df):
    params = {
        'archive_size': POPULATION_SIZE,
        'ant_colony_size': trial.suggest_int('ant_colony_size', 10, 100),
        'max_evals': MAX_EVALS,
        'q': trial.suggest_float('q', 0.01, 1.0),
        'e': trial.suggest_float('e', 0.1, 1.0),
    }
    return parallel_score_swarm_narm('acor', df, params)


def mob_arm_objective(trial, df):
    params = {
        'population_size': POPULATION_SIZE,
        'max_evals': MAX_EVALS,
        'pareto_points': trial.suggest_int('pareto_points', 1, 5),
        'alpha': trial.suggest_float('alpha', 0.5, 1.0),
        'beta': trial.suggest_float('beta', 0.1, 1.0),
        'gamma': trial.suggest_float('gamma', 0.5, 1.0),
        'delta': trial.suggest_float('delta', 0.01, 0.5),
    }
    return parallel_score_swarm_narm('bat', df, params)


def mocanar_objective(trial, df):
    params = {
        'population_size': POPULATION_SIZE,
        'max_evals': MAX_EVALS,
        'num_of_increment': trial.suggest_int('num_of_increment', 1, 5),
        'num_of_tourn': trial.suggest_int('num_of_tourn', 2, 10),
        'num_of_rnd_cuckoo': trial.suggest_int('num_of_rnd_cuckoo', 1, 10),
        'pa': trial.suggest_float('pa', 0.1, 0.5),
        'pmut': trial.suggest_float('pmut', 0.01, 0.3),
        'w1': trial.suggest_float('w1', 0.1, 1.0),
        'w2': trial.suggest_float('w2', 0.1, 1.0),
        'w3': trial.suggest_float('w3', 0.1, 1.0),
    }
    return parallel_score_swarm_narm('cuckoo', df, params)


def mopar_objective(trial, df):
    params = {
        'population_size': POPULATION_SIZE,
        'max_evals': MAX_EVALS,
        'c1': trial.suggest_float('c1', 0.5, 4.0),
        'c2': trial.suggest_float('c2', 0.5, 4.0),
        'inertia_weight': trial.suggest_float('inertia_weight', 0.1, 1.5),
        'velocity_limit': trial.suggest_float('velocity_limit', 0.5, 5.0),
        'x_rank': trial.suggest_int('x_rank', 1, 10),
    }
    return parallel_score_swarm_narm('particle', df, params)


# ── tuner ──────────────────────────────────────────────────────────────────────

def tune(study_name, objective_fn):
    storage = JournalStorage(JournalFileStorage(str(LOG_PATH)))
    study = optuna.create_study(
        direction='maximize',
        study_name=study_name,
        storage=storage,
        load_if_exists=True,
    )
    remaining = max(0, N_TRIALS - len(study.trials))
    if remaining == 0:
        print(f'    already {N_TRIALS} trials, skipping.')
    else:
        print(f'    {remaining} trials (resuming from {N_TRIALS - remaining})...')
        study.optimize(objective_fn, n_trials=remaining, n_jobs=N_OPTUNA_JOBS)
    print(f'    best={study.best_value:.4f}  params={study.best_params}')
    return study.best_params


ALGORITHMS = {
    # 'de': de_objective,
    # 'pso': pso_objective,
    # 'ba': ba_objective,
    # 'ga': ga_objective,
    # 'hho': hho_objective,
    # 'gwo': gwo_objective,
}

SWARM_NARM_ALGORITHMS = {
    # 'acor_r': acor_r_objective,
    'mob_arm': mob_arm_objective,
    # 'mocanar': mocanar_objective,
    # 'mopar': mopar_objective,
}

# ── main ───────────────────────────────────────────────────────────────────────

if __name__ == '__main__':
    datasets = load_datasets(names=TUNE_DATASETS)

    best = {}
    if OUT_PATH.exists():
        with open(OUT_PATH) as f:
            best = json.load(f)

    for algo_name, objective_fn in ALGORITHMS.items():
        for name, df in datasets.items():
            print(f'\n[{name}] niaarm_{algo_name}')
            best.setdefault(f'niaarm_{algo_name}', {})[name] = tune(
                f'niaarm_{algo_name}_{name}',
                lambda t, fn=objective_fn, d=df: fn(t, d),
            )
            with open(OUT_PATH, 'w') as f:
                json.dump(best, f, indent=2)
            print(f'  saved → {OUT_PATH}')

    for algo_name, objective_fn in SWARM_NARM_ALGORITHMS.items():
        for name, df in datasets.items():
            print(f'\n[{name}] swarm_narm_{algo_name}')
            best.setdefault(f'swarm_narm_{algo_name}', {})[name] = tune(
                f'swarm_narm_{algo_name}_{name}',
                lambda t, fn=objective_fn, d=df: fn(t, d),
            )
            with open(OUT_PATH, 'w') as f:
                json.dump(best, f, indent=2)
            print(f'  saved → {OUT_PATH}')

    print(f'\nDone. → {OUT_PATH}')
    if EXECUTOR is not None:
        EXECUTOR.shutdown()
