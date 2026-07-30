import time

import numpy as np
import torch

from src.diffnarm.model import train
from src.diffnarm.rule_extraction import generate_rules


def _find_collapsed_features(model):
    """Entropy criterion: flag feature if exp(H) < k/2 (effective bins less than half nominal)."""
    cont_cols_set = {col for info in model._groups.values() for col in info['cols']}
    hard = model.input_vectors.to_numpy()
    collapsed = set()
    for fvi in model.feature_value_indices:
        col = fvi['feature']
        if col not in cont_cols_set:
            continue
        k = fvi['end'] - fvi['start']
        bin_counts = hard[:, fvi['start']:fvi['end']].sum(axis=0)
        bin_occ = bin_counts / (bin_counts.sum() + 1e-10)
        H = float(-np.sum(bin_occ * np.log(bin_occ + 1e-10)))
        if np.exp(H) < k / 2:
            collapsed.add(col)
    return collapsed


def run_diffnarm(df, params, seed=None):
    if seed is not None:
        torch.manual_seed(seed)
        np.random.seed(seed)
    start = time.time()
    model = train(
        df,
        n_bins=params.get('n_bins', 5),
        mask_prob=params.get('mask_prob', 0.75),
        epochs=params.get('epochs', None),
        lr=params.get('lr', None),
        batch_size=params.get('batch_size', None),
        layer_dims=params.get('layer_dims', None),
        show_progress=params.get('show_progress', True),
        show_bins=params.get('show_bins', False),
        device=params.get('device', 'cpu'),
        lambda_conf_recon=params.get('lambda_conf_recon', 0.0),
        lambda_reg=params.get('lambda_reg', 0.0),
        beta_start=params.get('beta_start', 1.0),
        beta_end=params.get('beta_end', 10.0),
        lambda_bce=params.get('lambda_bce', 1.0),
        ae_updates_boundaries=params.get('ae_updates_boundaries', True),
        reg_placement=params.get('reg_placement', 'own_bins_only'),
        init_discretizer=params.get('init_discretizer', 'equal_freq'),
        mdmm_mode=params.get('mdmm_mode', None),
        mdmm_constraint_type=params.get('mdmm_constraint_type', 'max'),
        mdmm_max_secondary=params.get('mdmm_max_secondary', 0.1),
        mdmm_init_weight=params.get('mdmm_init_weight', 10),
        mdmm_scale=params.get('mdmm_scale', 1.0),
        mdmm_damping=params.get('mdmm_damping', 1.0),
        corruption=params.get('corruption', 'masking'),
        noise_factor=params.get('noise_factor', 0.5),
    )
    if model is None:
        return [], time.time() - start, 0.0, 0

    collapsed = _find_collapsed_features(model)
    non_collapsed = [fvi['feature'] for fvi in model.feature_value_indices if fvi['feature'] not in collapsed]

    result = generate_rules(
        model,
        max_antecedents=params.get('max_antecedents', 2),
        min_estimates=params.get('min_estimates', {'rule_frequency': 0.1, 'rule_strength': 0.8}),
        quality_metrics=['support', 'confidence', 'zhangs_metric', 'interestingness'],
        use_pairwise_support=params.get('use_pairwise_support', True),
        target_classes=non_collapsed,
        features_of_interest=non_collapsed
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
    return normalized, exec_time, coverage, len(collapsed)
