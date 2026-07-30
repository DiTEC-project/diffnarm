import contextlib
import io
import random
import re
import time

import numpy as np

from src.experiments.rule_mining.baselines.swarm_narm.ant_colony import AntColonyOptimization
from src.experiments.rule_mining.baselines.swarm_narm.bat_algorithm import BatAlgorithm
from src.experiments.rule_mining.baselines.swarm_narm.cuckoo_search import CuckooSearchOptimization
from src.experiments.rule_mining.baselines.swarm_narm.particle_search import ParticleSearchOptimization
from src.experiments.rule_mining.baselines.swarm_narm.helpers.data_discretization import find_intervals


def _sanitize_df(df):
    df = df.copy()
    seen = {}
    new_cols = []
    for col in df.columns:
        clean = re.sub(r'[^a-zA-Z0-9]', '_', col)
        count = seen.get(clean, 0)
        seen[clean] = count + 1
        new_cols.append(clean if count == 0 else f'{clean}_{count}')
    df.columns = new_cols
    return df


def _numeric_only(df):
    return df.select_dtypes(include='number')


def _set_seeds(seed):
    if seed is not None:
        random.seed(seed)
        np.random.seed(seed)


def _masks_to_dict(ant_mask, cons_mask, n, n_ant):
    ant_count = int(np.sum(ant_mask))
    cons_count = int(np.sum(cons_mask))
    both_count = int(np.sum(ant_mask & cons_mask))
    support = both_count / n if n > 0 else 0.0
    confidence = both_count / ant_count if ant_count > 0 else 0.0
    ant_support = ant_count / n if n > 0 else 0.0
    cons_support = cons_count / n if n > 0 else 0.0
    num = support - ant_support * cons_support
    denom = max(support * (1 - ant_support), ant_support * (cons_support - support), 1e-10)
    zhang = float(num / denom)
    inter = (confidence * (support / cons_support) * (1 - support / n)
             if cons_support > 0 and n > 0 else 0.0)
    return {
        'support': float(round(support, 4)),
        'confidence': float(round(confidence, 4)),
        'zhang': float(round(zhang, 4)),
        'interestingness': float(round(inter, 4)),
        'n_antecedents': n_ant,
    }


def _conf_zhang_from_masks(ant_mask, cons_mask, n):
    ant_count = int(np.sum(ant_mask))
    cons_count = int(np.sum(cons_mask))
    both_count = int(np.sum(ant_mask & cons_mask))
    support = both_count / n if n > 0 else 0.0
    confidence = both_count / ant_count if ant_count > 0 else 0.0
    ant_support = ant_count / n if n > 0 else 0.0
    cons_support = cons_count / n if n > 0 else 0.0
    num = support - ant_support * cons_support
    denom = max(support * (1 - ant_support), ant_support * (cons_support - support), 1e-10)
    return confidence, float(num / denom), support


# ── per-algorithm mask extractors ─────────────────────────────────────────────

def _acor_masks(rule, df):
    attrs = df.columns.tolist()
    n = len(df)
    ant_mask = np.ones(n, dtype=bool)
    cons_mask = np.ones(n, dtype=bool)
    has_ant = has_cons = False
    n_ant = 0
    for c, r in enumerate(rule):
        ac, val, std = r[0], r[1], r[2]
        col = df[attrs[c]].to_numpy()
        if 0.0 <= ac <= 0.33:
            ant_mask &= (col >= val - std) & (col <= val + std)
            has_ant = True
            n_ant += 1
        elif 0.34 <= ac <= 0.66:
            cons_mask &= (col >= val - std) & (col <= val + std)
            has_cons = True
    return (ant_mask, cons_mask, n_ant) if (has_ant and has_cons) else (None, None, 0)


def _bat_masks(rule, df, id_to_interval, attrs):
    n = len(df)
    split_idx = round(float(rule[0]))
    ant_mask = np.ones(n, dtype=bool)
    cons_mask = np.ones(n, dtype=bool)
    has_ant = has_cons = False
    n_ant = 0
    for i, attr in enumerate(attrs):
        if attr not in df.columns:
            continue
        rid = round(float(rule[i + 1]))
        if rid == 0 or rid not in id_to_interval.get(attr, {}):
            continue
        lb, ub = id_to_interval[attr][rid]
        col = df[attr].to_numpy()
        mask = (col >= lb) & (col <= ub)
        counter = i + 1
        if split_idx > counter:
            ant_mask &= mask
            has_ant = True
            n_ant += 1
        else:
            cons_mask &= mask
            has_cons = True
    return (ant_mask, cons_mask, n_ant) if (has_ant and has_cons) else (None, None, 0)


def _cuckoo_masks(rule, df):
    attrs = df.columns.tolist()
    n = len(df)
    ant_mask = np.ones(n, dtype=bool)
    cons_mask = np.ones(n, dtype=bool)
    has_ant = has_cons = False
    n_ant = 0
    for c, r in enumerate(rule):
        loc, lb, ub = int(round(r[0])), r[1], r[2]
        col = df[attrs[c]].to_numpy()
        if loc == 1:
            ant_mask &= (col >= lb) & (col <= ub)
            has_ant = True
            n_ant += 1
        elif loc == 2:
            cons_mask &= (col >= lb) & (col <= ub)
            has_cons = True
    return (ant_mask, cons_mask, n_ant) if (has_ant and has_cons) else (None, None, 0)


def _particle_masks(rule, df):
    attrs = df.columns.tolist()
    n = len(df)
    ant_mask = np.ones(n, dtype=bool)
    cons_mask = np.ones(n, dtype=bool)
    has_ant = has_cons = False
    n_ant = 0
    for c, r in enumerate(rule):
        acn, lb, ub = r[0], r[1], r[2]
        col = df[attrs[c]].to_numpy()
        if 0.0 <= acn <= 0.33:
            ant_mask &= (col >= lb) & (col <= ub)
            has_ant = True
            n_ant += 1
        elif 0.34 <= acn <= 0.66:
            cons_mask &= (col >= lb) & (col <= ub)
            has_cons = True
    return (ant_mask, cons_mask, n_ant) if (has_ant and has_cons) else (None, None, 0)


# ── solution → rule dicts ──────────────────────────────────────────────────────

def _solutions_to_rules(solutions, mask_fn, df, extra=()):
    n = len(df)
    rules = []
    coverage = np.zeros(n, dtype=bool)
    for sol in solutions:
        ant_mask, cons_mask, n_ant = mask_fn(sol.rule, df, *extra)
        if ant_mask is None:
            continue
        coverage |= ant_mask
        rules.append(_masks_to_dict(ant_mask, cons_mask, n, n_ant))
    return rules, float(coverage.mean())


def _solutions_conf_zhang_both(solutions, mask_fn, train_df, test_df, extra=()):
    """Return per-solution (conf_tr, zhang_tr, conf_te, zhang_te, sup_tr, sup_te) tuples
    plus rule-set antecedent coverage on train and test."""
    results = []
    cov_tr = np.zeros(len(train_df), dtype=bool)
    cov_te = np.zeros(len(test_df), dtype=bool)
    for sol in solutions:
        ant_tr, cons_tr, _ = mask_fn(sol.rule, train_df, *extra)
        if ant_tr is None:
            continue
        ant_te, cons_te, _ = mask_fn(sol.rule, test_df, *extra)
        if ant_te is None:
            continue
        c_tr, z_tr, s_tr = _conf_zhang_from_masks(ant_tr, cons_tr, len(train_df))
        c_te, z_te, s_te = _conf_zhang_from_masks(ant_te, cons_te, len(test_df))
        cov_tr |= np.asarray(ant_tr, dtype=bool)
        cov_te |= np.asarray(ant_te, dtype=bool)
        results.append((c_tr, z_tr, c_te, z_te, s_tr, s_te))
    coverage_tr = float(cov_tr.mean()) if len(train_df) else float('nan')
    coverage_te = float(cov_te.mean()) if len(test_df) else float('nan')
    return results, coverage_tr, coverage_te


# ── public run functions ───────────────────────────────────────────────────────

def _acor_iterations(p):
    ant_colony_size = p.get('ant_colony_size', 200)
    if 'max_evals' in p:
        return max(1, p['max_evals'] // ant_colony_size)
    return p.get('max_iterations', 500)


def _bat_iterations(p):
    population_size = p.get('population_size', 200)
    pareto_points = p.get('pareto_points', 3)
    if 'max_evals' in p:
        return max(1, p['max_evals'] // (population_size * pareto_points))
    return p.get('iterations', 500)


def _cuckoo_generations(p):
    population_size = p.get('population_size', 200)
    num_of_increment = p.get('num_of_increment', 3)
    num_of_rnd_cuckoo = p.get('num_of_rnd_cuckoo', 5)
    if 'max_evals' in p:
        return max(1, p['max_evals'] // (num_of_increment * (population_size + num_of_rnd_cuckoo)))
    return p.get('max_generation', 500)


def _particle_iterations(p):
    population_size = p.get('population_size', 200)
    if 'max_evals' in p:
        return max(1, p['max_evals'] // population_size)
    return p.get('max_iterations', 500)


def run_acor(df, params, seed=None):
    df = _numeric_only(_sanitize_df(df))
    _set_seeds(seed)
    p = params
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
    t0 = time.time()
    with contextlib.redirect_stdout(io.StringIO()):
        solutions = aco.ant_colony_optimization_for_continuous_domains()
    exec_time = time.time() - t0
    rules, cov = _solutions_to_rules(solutions, _acor_masks, df)
    return rules, exec_time, cov


def run_bat(df, params, seed=None):
    df = _numeric_only(_sanitize_df(df))
    _set_seeds(seed)
    p = params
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
    t0 = time.time()
    with contextlib.redirect_stdout(io.StringIO()):
        solutions = bat.mob_arm()
    exec_time = time.time() - t0

    attrs = bat.attributes
    intervals = find_intervals(df, attrs)
    id_to_interval = {attr: {id_: iv for id_, iv in intervals[attr]} for attr in attrs}

    rules, cov = _solutions_to_rules(solutions, _bat_masks, df, extra=(id_to_interval, attrs))
    return rules, exec_time, cov


def run_cuckoo(df, params, seed=None):
    df = _numeric_only(_sanitize_df(df))
    _set_seeds(seed)
    p = params
    cs = CuckooSearchOptimization(
        data=df,
        population_size=p.get('population_size', 200),
        pa=p.get('pa', 0.25),
        pmut=p.get('pmut', 0.1),
        num_of_tourn=p.get('num_of_tourn', 5),
        max_generation=_cuckoo_generations(p),
        num_of_increment=p.get('num_of_increment', 3),
        num_of_rnd_cuckoo=p.get('num_of_rnd_cuckoo', 5),
        w1=p.get('w1', 0.5), w2=p.get('w2', 0.5), w3=p.get('w3', 0.5),
        min_support=p.get('min_support', 0.1),
        min_confidence=p.get('min_confidence', 0.8),
    )
    t0 = time.time()
    with contextlib.redirect_stdout(io.StringIO()):
        solutions = cs.multi_objective_cuckoo_search_algorithm()
    exec_time = time.time() - t0
    rules, cov = _solutions_to_rules(solutions, _cuckoo_masks, df)
    return rules, exec_time, cov


def run_particle(df, params, seed=None):
    df = _numeric_only(_sanitize_df(df))
    _set_seeds(seed)
    p = params
    pso = ParticleSearchOptimization(
        data=df,
        population_size=p.get('population_size', 200),
        max_iterations=_particle_iterations(p),
        external_repository_size=p.get('external_repository_size', 50),
        c1=p.get('c1', 2.0), c2=p.get('c2', 2.0),
        inertia_weight=p.get('inertia_weight', 1.0),
        velocity_limit=p.get('velocity_limit', 2.0),
        x_rank=p.get('x_rank', 5),
    )
    t0 = time.time()
    with contextlib.redirect_stdout(io.StringIO()):
        solutions = pso.multi_objective_particle_search_optimization_algorithm()
    exec_time = time.time() - t0
    rules, cov = _solutions_to_rules(solutions, _particle_masks, df)
    return rules, exec_time, cov


RUNNERS = {
    'acor': run_acor,
    'bat': run_bat,
    'cuckoo': run_cuckoo,
    'particle': run_particle,
}


def run_swarm_narm(df, algo_name, params, seed=None):
    return RUNNERS[algo_name](df, params, seed)


# ── generalizability fold runner ───────────────────────────────────────────────

def _gen_metrics(per_rule_results, coverage_tr=float('nan'), coverage_te=float('nan')):
    if not per_rule_results:
        return {
            'n_rules': 0,
            'conf_train': float('nan'), 'conf_test': float('nan'), 'delta_conf': float('nan'),
            'zhang_train': float('nan'), 'zhang_test': float('nan'), 'delta_zhang': float('nan'),
            'support_train': float('nan'), 'support_test': float('nan'), 'delta_support': float('nan'),
            'coverage_train': float('nan'), 'coverage_test': float('nan'), 'delta_coverage': float('nan'),
        }
    confs_tr = [r[0] for r in per_rule_results]
    zhangs_tr = [r[1] for r in per_rule_results]
    confs_te = [r[2] for r in per_rule_results]
    zhangs_te = [r[3] for r in per_rule_results]
    sups_tr = [r[4] for r in per_rule_results]
    sups_te = [r[5] for r in per_rule_results]
    n = len(per_rule_results)
    return {
        'n_rules': n,
        'conf_train': float(np.mean(confs_tr)),
        'conf_test': float(np.mean(confs_te)),
        'delta_conf': float(np.mean([b - a for a, b in zip(confs_tr, confs_te)])),
        'zhang_train': float(np.mean(zhangs_tr)),
        'zhang_test': float(np.mean(zhangs_te)),
        'delta_zhang': float(np.mean([b - a for a, b in zip(zhangs_tr, zhangs_te)])),
        'support_train': float(np.mean(sups_tr)),
        'support_test': float(np.mean(sups_te)),
        'delta_support': float(np.mean([b - a for a, b in zip(sups_tr, sups_te)])),
        'coverage_train': coverage_tr,
        'coverage_test': coverage_te,
        'delta_coverage': coverage_te - coverage_tr,
    }


def run_swarm_narm_fold(train_df, test_df, algo_name, params, seed=None):
    train_df = _numeric_only(_sanitize_df(train_df))
    test_df = _numeric_only(_sanitize_df(test_df))
    _set_seeds(seed)

    p = params
    if algo_name == 'acor':
        aco = AntColonyOptimization(
            data=train_df,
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
        mask_fn, extra = _acor_masks, ()

    elif algo_name == 'bat':
        bat = BatAlgorithm(
            data=train_df,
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
        intervals = find_intervals(train_df, attrs)
        id_to_interval = {attr: {id_: iv for id_, iv in intervals[attr]} for attr in attrs}
        mask_fn, extra = _bat_masks, (id_to_interval, attrs)

    elif algo_name == 'cuckoo':
        cs = CuckooSearchOptimization(
            data=train_df,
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
        mask_fn, extra = _cuckoo_masks, ()

    elif algo_name == 'particle':
        pso = ParticleSearchOptimization(
            data=train_df,
            population_size=p.get('population_size', 200),
            max_iterations=_particle_iterations(p),
            external_repository_size=p.get('external_repository_size', 50),
            c1=p.get('c1', 2.0), c2=p.get('c2', 2.0),
            inertia_weight=p.get('inertia_weight', 1.0),
            velocity_limit=p.get('velocity_limit', 2.0),
            x_rank=p.get('x_rank', 5),
        )
        with contextlib.redirect_stdout(io.StringIO()):
            solutions = pso.multi_objective_particle_search_optimization_algorithm()
        mask_fn, extra = _particle_masks, ()

    else:
        raise ValueError(f"Unknown IAIB algorithm: {algo_name}")

    per_rule, coverage_tr, coverage_te = _solutions_conf_zhang_both(solutions, mask_fn, train_df, test_df, extra)
    return _gen_metrics(per_rule, coverage_tr, coverage_te)