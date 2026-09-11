import time

import numpy as np
import torch

from src.diffnarm.model import train
from src.diffnarm.rule_extraction import generate_rules


def run_aerial(df_disc, params, seed=None):
    if seed is not None:
        torch.manual_seed(seed)
        np.random.seed(seed)
    start = time.time()
    model = train(
        df_disc,
        epochs=2,
        lr=params.get('lr', 5e-3),
        batch_size=params.get('batch_size', None),
        layer_dims=params.get('layer_dims', None),
        show_progress=params.get('show_progress', True),
        show_bins=params.get('show_bins', False),
        device=params.get('device', None),
    )
    if model is None:
        return [], time.time() - start, 0.0

    result = generate_rules(
        model,
        max_antecedents=params.get('max_antecedents', 2),
        min_estimates=params.get('min_estimates', {'rule_frequency': 0.1, 'rule_strength': 0.9}),
        quality_metrics=params.get('quality_metrics', ['support', 'confidence', 'zhangs_metric', 'interestingness']),
    )
    exec_time = time.time() - start

    result = result or {}
    rules = result.get('rules', [])
    coverage = float(result.get('statistics', {}).get('data_coverage', np.nan))
    normalized = []
    for r in rules:
        normalized.append({
            'antecedents': ' AND '.join(f"{a['feature']}={a['value']}" for a in r.get('antecedents', [])),
            'consequent': '{}={}'.format(r['consequent']['feature'], r['consequent']['value']),
            'support': float(r.get('support', np.nan)),
            'confidence': float(r.get('confidence', np.nan)),
            'interestingness': float(r.get('interestingness', np.nan)),
            'zhang': float(r.get('zhangs_metric', np.nan)),
            'n_antecedents': len(r.get('antecedents', [])),
        })
    return normalized, exec_time, coverage
