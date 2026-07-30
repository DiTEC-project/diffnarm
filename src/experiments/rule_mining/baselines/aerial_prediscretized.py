import time

import numpy as np
import torch

from src.diffnarm.model import train
from src.diffnarm.rule_extraction import generate_rules
from src.utils.discretization import (
    equal_frequency_discretization,
    equal_width_discretization,
    kmeans_discretization,
    zscore_discretization,
    jenks_discretization,
    gmm_discretization,
    optbinning_discretization,
)

DISCRETIZERS = {
    'equal_freq': equal_frequency_discretization,
    'equal_width': equal_width_discretization,
    'kmeans': kmeans_discretization,
    'zscore': zscore_discretization,
    'jenks': jenks_discretization,
    'gmm': gmm_discretization,
    'optbinning': optbinning_discretization,
}


def run_aerial_prediscretized(df, discretizer_name, params, seed=None):
    if seed is not None:
        torch.manual_seed(seed)
        np.random.seed(seed)

    df_disc = DISCRETIZERS[discretizer_name](df, n_bins=params.get('n_bins', 5))

    start = time.time()
    model = train(
        df_disc,
        epochs=params.get('epochs', 10),
        lr=params.get('lr', 5e-3),
        batch_size=params.get('batch_size', None),
        layer_dims=params.get('layer_dims', [len(df.columns)]),
        show_progress=False,
    )
    if model is None:
        return [], time.time() - start, 0.0

    result = generate_rules(
        model,
        max_antecedents=params.get('max_antecedents', 3),
        min_estimates=params.get('min_estimates', {'rule_frequency': 0.25, 'rule_strength': 0.8}),
        quality_metrics=['support', 'confidence', 'zhangs_metric', 'interestingness'],
    )
    exec_time = time.time() - start

    result = result or {}
    rules = result.get('rules', [])
    coverage = float(result.get('statistics', {}).get('data_coverage', np.nan))
    normalized = []
    for r in rules:
        normalized.append({
            'support': float(r.get('support', np.nan)),
            'confidence': float(r.get('confidence', np.nan)),
            'interestingness': float(r.get('interestingness', np.nan)),
            'zhang': float(r.get('zhangs_metric', np.nan)),
            'n_antecedents': len(r.get('antecedents', [])),
        })
    return normalized, exec_time, coverage
