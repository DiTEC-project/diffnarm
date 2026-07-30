import time

import numpy as np
from niaarm import Dataset, get_rules
from niapy.algorithms.basic import (
    DifferentialEvolution,
    ParticleSwarmOptimization,
    BatAlgorithm,
    GeneticAlgorithm,
    HarrisHawksOptimization,
    GreyWolfOptimizer,
)

NIAARM_METRICS = ('support', 'confidence')

ALGORITHMS = {
    'de': lambda p, seed: DifferentialEvolution(
        population_size=p['population_size'],
        seed=seed,
        differential_weight=p.get('differential_weight', 1.0),
        crossover_probability=p.get('crossover_probability', 0.8),
    ),
    'pso': lambda p, seed: ParticleSwarmOptimization(
        population_size=p['population_size'],
        seed=seed,
        c1=p.get('c1', 2.0),
        c2=p.get('c2', 2.0),
        w=p.get('w', 1.0),
    ),
    'ba': lambda p, seed: BatAlgorithm(
        population_size=p['population_size'],
        seed=seed,
        loudness=p.get('loudness', 1.0),
        pulse_rate=p.get('pulse_rate', 1.0),
        alpha=p.get('alpha', 0.97),
        gamma=p.get('gamma', 0.1),
        min_frequency=p.get('min_frequency', 0.0),
        max_frequency=p.get('max_frequency', 2.0),
    ),
    'ga': lambda p, seed: GeneticAlgorithm(
        population_size=p['population_size'],
        seed=seed,
        tournament_size=p.get('tournament_size', 5),
        mutation_rate=p.get('mutation_rate', 0.25),
        crossover_rate=p.get('crossover_rate', 0.25),
    ),
    'hho': lambda p, seed: HarrisHawksOptimization(
        population_size=p['population_size'],
        seed=seed,
        levy=p.get('levy', 0.01),
    ),
    'gwo': lambda p, seed: GreyWolfOptimizer(
        population_size=p['population_size'],
        seed=seed,
    ),
}


def coverage(rules, df):
    n = len(df)
    covered = np.zeros(n, dtype=bool)
    for rule in rules:
        mask = np.ones(n, dtype=bool)
        for feat in rule.antecedent:
            if feat.dtype != 'cat':
                mask &= (df[feat.name].to_numpy() >= feat.min_val) & (df[feat.name].to_numpy() <= feat.max_val)
            else:
                mask &= df[feat.name].isin(feat.categories).to_numpy()
        covered |= mask
    return float(covered.mean())


def run_niaarm(df, algorithm_name, params, seed=None):
    algo = ALGORITHMS[algorithm_name](params, seed)
    dataset = Dataset(df)

    start = time.time()
    rules, _ = get_rules(
        dataset, algo, NIAARM_METRICS,
        max_evals=params.get('max_evals', 50000),
        logging=False,
    )
    exec_time = time.time() - start

    cov = coverage(rules, df)
    result = []
    for rule in rules:
        result.append({
            'support': float(rule.support),
            'confidence': float(rule.confidence),
            'interestingness': float(getattr(rule, 'interestingness', np.nan)),
            'zhang': float(getattr(rule, 'zhang', np.nan)),
            'n_antecedents': len(rule.antecedent),
        })
    return result, exec_time, cov
