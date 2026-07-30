"""
Rule generalizability experiments.
This is very similar to run_rule_quality.py with the following difference:
    datasets are split into k-folds, rules are learned from k-1 folds and the quality is evaluated on that 1 fold
    which was left out, this is then repeated for each fold.
"""
import json
import logging
import multiprocessing
import os
import pathlib
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed

warnings.filterwarnings('ignore')

_aerial_logger = logging.getLogger("aerial")
_aerial_logger.setLevel(logging.WARNING)

import numpy as np
import pandas as pd
from datetime import datetime
from sklearn.model_selection import KFold

from src.utils import load_datasets, get_seeds
from src.utils.discretization import compute_init_bounds
from src.diffnarm.data_preparation import is_effectively_categorical

# ── config ────────────────────────────────────────────────────────────────────

N_FOLDS = 5
N_SEEDS = 10
N_PARALLEL = 10
DEVICE = 'cpu'

GEN_METRICS = ['n_rules', 'conf_train', 'conf_test', 'delta_conf',
               'zhang_train', 'zhang_test', 'delta_zhang',
               'support_train', 'support_test', 'delta_support',
               'coverage_train', 'coverage_test', 'delta_coverage']

_HERE = pathlib.Path(__file__).parent
_RULE_MINING = _HERE.parent / 'rule_mining'

TUNED_PARAMS_PATH = _RULE_MINING / 'diffnarm_best_params_diffnarm.json'
AERIAL_TUNED_PARAMS_PATH = _RULE_MINING / 'aerial_best_params.json'
NIAARM_TUNED_PARAMS_PATH = _RULE_MINING / 'niaarm_best_params.json'

with open(TUNED_PARAMS_PATH) as f:
    diffnarm_DATASET_OVERRIDES = json.load(f)

_AERIAL_DATASET_PARAMS = {}
if AERIAL_TUNED_PARAMS_PATH.exists():
    with open(AERIAL_TUNED_PARAMS_PATH) as f:
        _AERIAL_DATASET_PARAMS = json.load(f)

_NIAARM_DATASET_PARAMS = {}
if NIAARM_TUNED_PARAMS_PATH.exists():
    with open(NIAARM_TUNED_PARAMS_PATH) as f:
        _NIAARM_DATASET_PARAMS = json.load(f)

DATASET_RULE_FREQUENCY = {
    'magic_gamma_telescope': 0.02,
    'breast_cancer': 0.1,
    'heart_disease': 0.1,
}

_DEFAULT_MIN_ESTIMATES = {'rule_frequency': 0.25, 'rule_strength': 0.8}

# ── methods ───────────────────────────────────────────────────────────────────

METHODS = {
    'diffnarm': {
        'type': 'diffnarm', 'deterministic': False,
        'n_bins': 5, 'epochs': 5, 'lr': 5e-3, 'mask_prob': 0.75,
        'max_antecedents': 2, 'min_estimates': _DEFAULT_MIN_ESTIMATES,
        'lambda_bce': 1, 'lambda_reg': 10, 'lambda_conf_recon': 0,
        'beta_start': 1.0, 'beta_end': 10.0,
        'reg_placement': 'own_bins_only',
        'ae_updates_boundaries': True,
        'use_pairwise_support': True,
    },
    'aerial_equal_freq': {
        'type': 'aerial_disc', 'deterministic': False,
        'discretizer': 'equal_freq',
        'n_bins': 5, 'epochs': 2, 'lr': 5e-3,
        'max_antecedents': 2, 'min_estimates': _DEFAULT_MIN_ESTIMATES,
        'use_pairwise_support': True,
    },
    'aerial_equal_width': {
        'type': 'aerial_disc', 'deterministic': False,
        'discretizer': 'equal_width',
        'n_bins': 5, 'epochs': 2, 'lr': 5e-3,
        'max_antecedents': 2, 'min_estimates': _DEFAULT_MIN_ESTIMATES,
        'use_pairwise_support': True,
    },
    'aerial_kmeans': {
        'type': 'aerial_disc', 'deterministic': False,
        'discretizer': 'kmeans',
        'n_bins': 5, 'epochs': 2, 'lr': 5e-3,
        'max_antecedents': 2, 'min_estimates': _DEFAULT_MIN_ESTIMATES,
        'use_pairwise_support': True,
    },
    'aerial_zscore': {
        'type': 'aerial_disc', 'deterministic': False,
        'discretizer': 'zscore',
        'n_bins': 5, 'epochs': 2, 'lr': 5e-3,
        'max_antecedents': 2, 'min_estimates': _DEFAULT_MIN_ESTIMATES,
        'use_pairwise_support': True,
    },
    'aerial_jenks': {
        'type': 'aerial_disc', 'deterministic': False,
        'discretizer': 'jenks',
        'n_bins': 5, 'epochs': 2, 'lr': 5e-3,
        'max_antecedents': 2, 'min_estimates': _DEFAULT_MIN_ESTIMATES,
        'use_pairwise_support': True,
    },
    'aerial_gmm': {
        'type': 'aerial_disc', 'deterministic': False,
        'discretizer': 'gmm',
        'n_bins': 5, 'epochs': 2, 'lr': 5e-3,
        'max_antecedents': 2, 'min_estimates': _DEFAULT_MIN_ESTIMATES,
        'use_pairwise_support': True,
    },
    'aerial_optbinning': {
        'type': 'aerial_disc', 'deterministic': False,
        'discretizer': 'optbinning',
        'n_bins': 5, 'epochs': 2, 'lr': 5e-3,
        'max_antecedents': 2, 'min_estimates': _DEFAULT_MIN_ESTIMATES,
        'use_pairwise_support': True,
    },
    'niaarm_de': {
        'type': 'niaarm', 'deterministic': False,
        'algorithm': 'de', 'population_size': 200, 'max_evals': 50000,
    },
    'niaarm_pso': {
        'type': 'niaarm', 'deterministic': False,
        'algorithm': 'pso', 'population_size': 200, 'max_evals': 50000,
    },
    'niaarm_ba': {
        'type': 'niaarm', 'deterministic': False,
        'algorithm': 'ba', 'population_size': 200, 'max_evals': 50000,
    },
    'niaarm_ga': {
        'type': 'niaarm', 'deterministic': False,
        'algorithm': 'ga', 'population_size': 200, 'max_evals': 50000,
    },
    'niaarm_hho': {
        'type': 'niaarm', 'deterministic': False,
        'algorithm': 'hho', 'population_size': 200, 'max_evals': 50000,
    },
    'niaarm_gwo': {
        'type': 'niaarm', 'deterministic': False,
        'algorithm': 'gwo', 'population_size': 200, 'max_evals': 50000,
    },
    'swarm_narm_acor_r': {
        'type': 'swarm_narm', 'deterministic': False,
        'algorithm': 'acor',
        'archive_size': 200, 'ant_colony_size': 50, 'max_evals': 50_000,
        'q': 0.1, 'e': 0.85,
    },
    'swarm_narm_mob_arm': {
        'type': 'swarm_narm', 'deterministic': False,
        'algorithm': 'bat',
        'population_size': 200, 'pareto_points': 3, 'max_evals': 50_000,
    },
    'swarm_narm_mocanar': {
        'type': 'swarm_narm', 'deterministic': False,
        'algorithm': 'cuckoo',
        'population_size': 200, 'num_of_increment': 3, 'max_evals': 50_000,
    },
    'swarm_narm_mopar': {
        'type': 'swarm_narm', 'deterministic': False,
        'algorithm': 'particle',
        'population_size': 200, 'max_evals': 50_000,
    },
    'fpgrowth_equal_freq': {
        'type': 'fpgrowth', 'deterministic': True,
        'discretizer': 'equal_freq', 'n_bins': 5, 'max_antecedents': 2,
    },
    'fpgrowth_equal_width': {
        'type': 'fpgrowth', 'deterministic': True,
        'discretizer': 'equal_width', 'n_bins': 5, 'max_antecedents': 2,
    },
    'fpgrowth_kmeans': {
        'type': 'fpgrowth', 'deterministic': True,
        'discretizer': 'kmeans', 'n_bins': 5, 'max_antecedents': 2,
    },
    'fpgrowth_zscore': {
        'type': 'fpgrowth', 'deterministic': True,
        'discretizer': 'zscore', 'n_bins': 5, 'max_antecedents': 2,
    },
    'fpgrowth_jenks': {
        'type': 'fpgrowth', 'deterministic': True,
        'discretizer': 'jenks', 'n_bins': 5, 'max_antecedents': 2,
    },
    'fpgrowth_gmm': {
        'type': 'fpgrowth', 'deterministic': True,
        'discretizer': 'gmm', 'n_bins': 5, 'max_antecedents': 2,
    },
    'fpgrowth_optbinning': {
        'type': 'fpgrowth', 'deterministic': True,
        'discretizer': 'optbinning', 'n_bins': 5, 'max_antecedents': 2,
    },
}

for _disc in ['equal_freq', 'equal_width', 'kmeans', 'zscore', 'jenks', 'gmm', 'optbinning']:
    METHODS[f'diffnarm_{_disc}'] = {**METHODS['diffnarm'], 'init_discretizer': _disc}


def _nan_metrics():
    return {'n_rules': 0, **{k: np.nan for k in GEN_METRICS if k != 'n_rules'}}


def _identify_col_types(df):
    cont, cat = [], []
    for col in df.columns:
        (cat if is_effectively_categorical(df[col], col) else cont).append(col)
    return cont, cat


def _compute_boundaries(train_df, cont_cols, n_bins, disc_name):
    bounds = {}
    for col in cont_cols:
        vals = train_df[col].dropna().values.astype(float)
        bounds[col] = compute_init_bounds(vals, n_bins, disc_name)
    return bounds


def _build_disc_df(df, cont_cols, cat_cols, boundaries_dict):
    result = {}
    for col in cont_cols:
        bounds = boundaries_dict[col]
        vals = df[col].fillna(df[col].median()).values.astype(float)
        result[col] = [f"bin_{i}" for i in np.searchsorted(bounds, vals)]
    for col in cat_cols:
        result[col] = df[col].astype(str).values
    return pd.DataFrame(result, index=df.index)


def _disc_df_to_binary(df_disc, vocab):
    vocab_idx = {v: i for i, v in enumerate(vocab)}
    n, m = len(df_disc), len(vocab)
    binary = np.zeros((n, m), dtype=np.float32)
    for col in df_disc.columns:
        vals = df_disc[col].astype(str).values
        rows, cols_idx = [], []
        for row_i, val in enumerate(vals):
            ci = vocab_idx.get(f"{col}__{val}")
            if ci is not None:
                rows.append(row_i)
                cols_idx.append(ci)
        if rows:
            binary[rows, cols_idx] = 1.0
    return binary


def _apply_diffnarm_to_test(model, test_df_orig):
    test_df = test_df_orig.copy()
    test_df.columns = [c.replace('__', '--') for c in test_df.columns]

    boundaries = model.get_boundaries()
    cont_cols_set = set(boundaries.keys())
    fvi_map = {fvi['feature']: fvi for fvi in model.feature_value_indices}

    n, m = len(test_df), len(model.feature_values)
    binary = np.zeros((n, m), dtype=np.float32)

    for fvi in model.feature_value_indices:
        col = fvi['feature']
        s, e = fvi['start'], fvi['end']
        if col not in test_df.columns:
            continue
        if col in cont_cols_set:
            vals = test_df[col].fillna(test_df[col].median()).values.astype(float)
            bin_idx = np.clip(np.searchsorted(boundaries[col], vals), 0, e - s - 1)
            binary[np.arange(n), s + bin_idx] = 1.0
        else:
            items = model.feature_values[s:e]
            val_to_col = {item.split('__', 1)[1]: s + j for j, item in enumerate(items)}
            rows, cols_idx = [], []
            for row_i, val in enumerate(test_df[col].astype(str)):
                ci = val_to_col.get(val)
                if ci is not None:
                    rows.append(row_i)
                    cols_idx.append(ci)
            if rows:
                binary[rows, cols_idx] = 1.0

    return binary


def _compute_conf_zhang(ant_idx, cons_idx, binary):
    ant_mask = np.all(binary[:, ant_idx] == 1, axis=1)
    cons_mask = binary[:, cons_idx] == 1
    both = ant_mask & cons_mask
    sup_ant = float(ant_mask.mean())
    sup_cons = float(cons_mask.mean())
    sup = float(both.mean())
    conf = sup / sup_ant if sup_ant > 0 else 0.0
    num = sup - sup_ant * sup_cons
    den = max(sup * (1 - sup_ant), sup_ant * (sup_cons - sup)) + 1e-10
    return conf, num / den, sup, ant_mask


def _eval_gen_metrics(rules_as_items, train_bin, test_bin, vocab_idx):
    if not rules_as_items:
        return _nan_metrics()

    confs_tr, confs_te, zhangs_tr, zhangs_te = [], [], [], []
    sups_tr, sups_te = [], []
    cov_tr = np.zeros(len(train_bin), dtype=bool)
    cov_te = np.zeros(len(test_bin), dtype=bool)

    for ant_items, cons_item in rules_as_items:
        ant_idx = [vocab_idx[it] for it in ant_items if it in vocab_idx]
        if not ant_idx or cons_item not in vocab_idx:
            continue
        cons_idx = vocab_idx[cons_item]
        c_tr, z_tr, s_tr, mask_tr = _compute_conf_zhang(ant_idx, cons_idx, train_bin)
        c_te, z_te, s_te, mask_te = _compute_conf_zhang(ant_idx, cons_idx, test_bin)
        confs_tr.append(c_tr)
        confs_te.append(c_te)
        zhangs_tr.append(z_tr)
        zhangs_te.append(z_te)
        sups_tr.append(s_tr)
        sups_te.append(s_te)
        cov_tr |= mask_tr
        cov_te |= mask_te

    if not confs_tr:
        return {'n_rules': len(rules_as_items), **{k: np.nan for k in GEN_METRICS if k != 'n_rules'}}

    return {
        'n_rules': len(rules_as_items),
        'conf_train': float(np.mean(confs_tr)),
        'conf_test': float(np.mean(confs_te)),
        'delta_conf': float(np.mean([b - a for a, b in zip(confs_tr, confs_te)])),
        'zhang_train': float(np.mean(zhangs_tr)),
        'zhang_test': float(np.mean(zhangs_te)),
        'delta_zhang': float(np.mean([b - a for a, b in zip(zhangs_tr, zhangs_te)])),
        'support_train': float(np.mean(sups_tr)),
        'support_test': float(np.mean(sups_te)),
        'delta_support': float(np.mean([b - a for a, b in zip(sups_tr, sups_te)])),
        'coverage_train': float(cov_tr.mean()),
        'coverage_test': float(cov_te.mean()),
        'delta_coverage': float(cov_te.mean() - cov_tr.mean()),
    }


def _niaarm_mask(features, df):
    mask = np.ones(len(df), dtype=bool)
    for feat in features:
        if feat.dtype != 'cat':
            mask &= (df[feat.name].to_numpy() >= feat.min_val) & (df[feat.name].to_numpy() <= feat.max_val)
        else:
            mask &= df[feat.name].isin(feat.categories).to_numpy()
    return mask


def _eval_niaarm_rule_on_df(rule, df):
    ant_mask = _niaarm_mask(rule.antecedent, df)
    cons_mask = _niaarm_mask(rule.consequent, df)
    both = ant_mask & cons_mask
    sup_ant = float(ant_mask.mean())
    sup_cons = float(cons_mask.mean())
    sup = float(both.mean())
    conf = sup / sup_ant if sup_ant > 0 else 0.0
    num = sup - sup_ant * sup_cons
    den = max(sup * (1 - sup_ant), sup_ant * (sup_cons - sup)) + 1e-10
    return conf, num / den, sup, ant_mask


def _run_fpgrowth_fold(train_df, test_df, disc_name, params):
    from mlxtend.frequent_patterns import fpgrowth, association_rules
    from mlxtend.preprocessing import TransactionEncoder

    cont_cols, cat_cols = _identify_col_types(train_df)
    n_bins = params.get('n_bins', 5)
    boundaries = _compute_boundaries(train_df, cont_cols, n_bins, disc_name)
    train_disc = _build_disc_df(train_df, cont_cols, cat_cols, boundaries)
    test_disc = _build_disc_df(test_df, cont_cols, cat_cols, boundaries)

    vocab = []
    for col in train_disc.columns:
        for val in sorted(train_disc[col].astype(str).unique()):
            vocab.append(f"{col}__{val}")
    vocab_idx = {v: i for i, v in enumerate(vocab)}

    transactions = [[f"{col}__{val}" for col, val in row.items()]
                    for _, row in train_disc.astype(str).iterrows()]
    te = TransactionEncoder()
    df_encoded = pd.DataFrame(te.fit_transform(transactions), columns=te.columns_)

    min_support = params.get('min_support', 0.25)
    min_confidence = params.get('min_confidence', 0.8)
    try:
        frequent = fpgrowth(df_encoded, min_support=min_support, use_colnames=True,
                            max_len=params.get('max_antecedents', 2) + 1)
        if frequent.empty:
            return _nan_metrics()
        rules_df = association_rules(frequent, metric='confidence', min_threshold=min_confidence,
                                     num_itemsets=len(frequent))
    except Exception:
        return _nan_metrics()

    rules_as_items = []
    for _, row in rules_df.iterrows():
        ant = frozenset(row['antecedents'])
        for cons in row['consequents']:
            rules_as_items.append((ant, cons))
    if not rules_as_items:
        return _nan_metrics()

    train_bin = _disc_df_to_binary(train_disc, vocab)
    test_bin = _disc_df_to_binary(test_disc, vocab)
    return _eval_gen_metrics(rules_as_items, train_bin, test_bin, vocab_idx)


def _run_aerial_fold(train_df, test_df, disc_name, params, seed):
    import torch
    from src.diffnarm.model import train as aerial_train
    from src.diffnarm.rule_extraction import generate_rules

    if seed is not None:
        torch.manual_seed(seed)
        np.random.seed(seed)

    cont_cols, cat_cols = _identify_col_types(train_df)
    n_bins = params.get('n_bins', 5)
    boundaries = _compute_boundaries(train_df, cont_cols, n_bins, disc_name)
    train_disc = _build_disc_df(train_df, cont_cols, cat_cols, boundaries)
    test_disc = _build_disc_df(test_df, cont_cols, cat_cols, boundaries)

    model = aerial_train(
        train_disc,
        epochs=params.get('epochs', 2),
        lr=params.get('lr', 5e-3),
        batch_size=params.get('batch_size', None),
        layer_dims=params.get('layer_dims', None),
        show_progress=False,
        device=params.get('device', 'cpu'),
    )
    if model is None:
        return _nan_metrics()

    result = generate_rules(
        model,
        max_antecedents=params.get('max_antecedents', 2),
        min_estimates=params.get('min_estimates', _DEFAULT_MIN_ESTIMATES),
        quality_metrics=['support', 'confidence', 'zhangs_metric', 'interestingness'],
        use_pairwise_support=params.get('use_pairwise_support', True),
    )
    rules = (result or {}).get('rules', [])
    if not rules:
        return _nan_metrics()

    vocab = model.feature_values
    vocab_idx = {v: i for i, v in enumerate(vocab)}
    train_bin = model.input_vectors.to_numpy(dtype=np.float32)
    test_bin = _disc_df_to_binary(test_disc, vocab)

    rules_as_items = [
        (frozenset(f"{a['feature']}__{a['value']}" for a in r['antecedents']),
         f"{r['consequent']['feature']}__{r['consequent']['value']}")
        for r in rules
    ]
    return _eval_gen_metrics(rules_as_items, train_bin, test_bin, vocab_idx)


def _run_diffnarm_fold(train_df, test_df, params, seed):
    import torch
    from src.diffnarm.model import train as diffnarm_train
    from src.diffnarm.rule_extraction import generate_rules
    from src.experiments.rule_mining.diffnarm_runner import _find_collapsed_features

    if seed is not None:
        torch.manual_seed(seed)
        np.random.seed(seed)

    model = diffnarm_train(
        train_df,
        n_bins=params.get('n_bins', 5),
        mask_prob=params.get('mask_prob', 0.75),
        epochs=params.get('epochs', 5),
        lr=params.get('lr', 5e-3),
        batch_size=params.get('batch_size', None),
        layer_dims=params.get('layer_dims', None),
        show_progress=False,
        device=params.get('device', 'cpu'),
        lambda_conf_recon=params.get('lambda_conf_recon', 0.0),
        lambda_reg=params.get('lambda_reg', 0.0),
        beta_start=params.get('beta_start', 1.0),
        beta_end=params.get('beta_end', 10.0),
        lambda_bce=params.get('lambda_bce', 1.0),
        ae_updates_boundaries=params.get('ae_updates_boundaries', True),
        reg_placement=params.get('reg_placement', 'own_bins_only'),
        init_discretizer=params.get('init_discretizer', 'equal_freq'),
    )
    if model is None:
        return _nan_metrics()

    collapsed = _find_collapsed_features(model)
    non_collapsed = [fvi['feature'] for fvi in model.feature_value_indices
                     if fvi['feature'] not in collapsed]

    result = generate_rules(
        model,
        max_antecedents=params.get('max_antecedents', 2),
        min_estimates=params.get('min_estimates', _DEFAULT_MIN_ESTIMATES),
        quality_metrics=['support', 'confidence', 'zhangs_metric', 'interestingness'],
        use_pairwise_support=params.get('use_pairwise_support', True),
        target_classes=non_collapsed,
        features_of_interest=non_collapsed,
    )
    rules = (result or {}).get('rules', [])
    if not rules:
        return _nan_metrics()

    vocab = model.feature_values
    vocab_idx = {v: i for i, v in enumerate(vocab)}
    train_bin = model.input_vectors.to_numpy(dtype=np.float32)
    test_bin = _apply_diffnarm_to_test(model, test_df)

    rules_as_items = [
        (frozenset(f"{a['feature']}__{a['value']}" for a in r['antecedents']),
         f"{r['consequent']['feature']}__{r['consequent']['value']}")
        for r in rules
    ]
    return _eval_gen_metrics(rules_as_items, train_bin, test_bin, vocab_idx)


def _run_niaarm_fold(train_df, test_df, algo_name, params, seed):
    from niaarm import Dataset, get_rules
    from src.experiments.rule_mining.baselines.niaarm_runner import ALGORITHMS

    algo = ALGORITHMS[algo_name](params, seed)
    dataset = Dataset(train_df)
    rules, _ = get_rules(dataset, algo, ('support', 'confidence'),
                         max_evals=params.get('max_evals', 50000), logging=False)

    if not rules:
        return _nan_metrics()

    confs_tr, confs_te, zhangs_tr, zhangs_te = [], [], [], []
    sups_tr, sups_te = [], []
    cov_tr = np.zeros(len(train_df), dtype=bool)
    cov_te = np.zeros(len(test_df), dtype=bool)

    for rule in rules:
        # Train conf/zhang stay sourced from niaarm's own attributes; the extra
        # train-side evaluation is only for support and antecedent coverage
        c_tr = float(rule.confidence)
        z_tr = float(getattr(rule, 'zhang', 0.0))
        _, _, s_tr, mask_tr = _eval_niaarm_rule_on_df(rule, train_df)
        c_te, z_te, s_te, mask_te = _eval_niaarm_rule_on_df(rule, test_df)
        confs_tr.append(c_tr)
        confs_te.append(c_te)
        zhangs_tr.append(z_tr)
        zhangs_te.append(z_te)
        sups_tr.append(s_tr)
        sups_te.append(s_te)
        cov_tr |= mask_tr
        cov_te |= mask_te

    n = len(rules)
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
        'coverage_train': float(cov_tr.mean()),
        'coverage_test': float(cov_te.mean()),
        'delta_coverage': float(cov_te.mean() - cov_tr.mean()),
    }


def _effective_cfg(method_name, cfg, dataset_name):
    overrides = {}
    if cfg['type'] == 'diffnarm':
        ds_params = diffnarm_DATASET_OVERRIDES.get('diffnarm', {})
        if dataset_name in ds_params:
            overrides.update(ds_params[dataset_name])
    if cfg['type'] == 'aerial_disc' and dataset_name in _AERIAL_DATASET_PARAMS:
        overrides.update(_AERIAL_DATASET_PARAMS[dataset_name])
    if cfg['type'] == 'niaarm' and method_name in _NIAARM_DATASET_PARAMS:
        if dataset_name in _NIAARM_DATASET_PARAMS[method_name]:
            overrides.update(_NIAARM_DATASET_PARAMS[method_name][dataset_name])
    if cfg['type'] == 'swarm_narm' and method_name in _NIAARM_DATASET_PARAMS:
        if dataset_name in _NIAARM_DATASET_PARAMS[method_name]:
            overrides.update(_NIAARM_DATASET_PARAMS[method_name][dataset_name])
    result = {**cfg, **overrides} if overrides else cfg

    if cfg['type'] in ('diffnarm', 'aerial_disc'):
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


def _parallel_fold_task(args):
    import torch as _torch
    _torch.set_num_threads(1)
    method_name, cfg, train_df, test_df, seed, fold_idx, run_idx = args
    t = cfg['type']
    if t == 'fpgrowth':
        metrics = _run_fpgrowth_fold(train_df, test_df, cfg['discretizer'], cfg)
    elif t == 'aerial_disc':
        metrics = _run_aerial_fold(train_df, test_df, cfg['discretizer'], cfg, seed)
    elif t == 'diffnarm':
        metrics = _run_diffnarm_fold(train_df, test_df, cfg, seed)
    elif t == 'niaarm':
        metrics = _run_niaarm_fold(train_df, test_df, cfg['algorithm'], cfg, seed)
    elif t == 'swarm_narm':
        from src.experiments.rule_mining.baselines.swarm_narm_runner import run_swarm_narm_fold
        metrics = run_swarm_narm_fold(train_df, test_df, cfg['algorithm'], cfg, seed)
    else:
        raise ValueError(f"Unknown method type: {t}")
    return fold_idx, run_idx, seed, metrics


def _log(method_name, dataset_name, fold_idx, run_idx, n_folds, n_runs, metrics):
    ts = datetime.now().strftime('%H:%M:%S')
    parts = ' '.join(f"{k}={metrics.get(k, float('nan')):.3f}"
                     for k in GEN_METRICS if k != 'n_rules')
    print(
        f"[{ts}] {method_name} | {dataset_name} | fold {fold_idx + 1}/{n_folds} run {run_idx + 1}/{n_runs} | "
        f"rules={int(metrics.get('n_rules', 0))} {parts}",
        flush=True,
    )


if __name__ == '__main__':
    seeds = get_seeds(N_SEEDS)
    datasets = load_datasets()
    kfold = KFold(n_splits=N_FOLDS, shuffle=True, random_state=42)

    per_run_rows = []
    average_rows = []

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
        for dataset_name, df in datasets.items():
            actual_cfg = {**_effective_cfg(method_name, cfg, dataset_name), 'device': DEVICE}
            is_det = cfg.get('deterministic', False)
            run_seeds = [None] if is_det else seeds
            n_runs = len(run_seeds)

            tasks = []
            df_arr = np.arange(len(df))
            for fold_idx, (train_idx, test_idx) in enumerate(kfold.split(df_arr)):
                train_fold = df.iloc[train_idx].reset_index(drop=True)
                test_fold = df.iloc[test_idx].reset_index(drop=True)
                for run_idx, seed in enumerate(run_seeds):
                    tasks.append((method_name, actual_cfg, train_fold, test_fold,
                                  seed, fold_idx, run_idx))

            run_results = []

            if N_PARALLEL > 1 and len(tasks) > 1:
                with ProcessPoolExecutor(max_workers=N_PARALLEL,
                                         mp_context=multiprocessing.get_context('spawn')) as pool:
                    futures = {pool.submit(_parallel_fold_task, t): (t[5], t[6]) for t in tasks}
                    for future in as_completed(futures):
                        fi, ri = futures[future]
                        try:
                            fold_idx, run_idx, seed, metrics = future.result()
                            row = {'method': method_name, 'dataset': dataset_name,
                                   'fold': fold_idx + 1, 'run': run_idx + 1, 'seed': seed,
                                   **metrics}
                            run_results.append(row)
                            per_run_rows.append(row)
                            _log(method_name, dataset_name, fold_idx, run_idx,
                                 N_FOLDS, n_runs, metrics)
                        except Exception as e:
                            ts = datetime.now().strftime('%H:%M:%S')
                            print(f"[{ts}] {method_name} | {dataset_name} | "
                                  f"fold {fi + 1} run {ri + 1} | ERROR: {e}", flush=True)
            else:
                for task in tasks:
                    fold_idx, run_idx, seed, metrics = _parallel_fold_task(task)
                    row = {'method': method_name, 'dataset': dataset_name,
                           'fold': fold_idx + 1, 'run': run_idx + 1, 'seed': seed,
                           **metrics}
                    run_results.append(row)
                    per_run_rows.append(row)
                    _log(method_name, dataset_name, fold_idx, run_idx,
                         N_FOLDS, n_runs, metrics)

            if run_results:
                avg = {
                    'method': method_name,
                    'dataset': dataset_name,
                    **{k: float(np.nanmean([r.get(k, float('nan')) for r in run_results]))
                       for k in GEN_METRICS},
                }
                average_rows.append(avg)

    os.makedirs('out', exist_ok=True)
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    out_path = f'out/rule_generalizability_{timestamp}.xlsx'

    avg_df = pd.DataFrame(average_rows)
    if avg_df.empty or 'method' not in avg_df.columns:
        overall_avg_df = pd.DataFrame()
    else:
        overall_avg_df = (
            avg_df.groupby('method')[list(GEN_METRICS)]
            .mean()
            .reset_index()
        )

    with pd.ExcelWriter(out_path, engine='openpyxl') as writer:
        pd.DataFrame(per_run_rows).to_excel(writer, sheet_name='Per Run', index=False)
        avg_df.to_excel(writer, sheet_name='Averages', index=False)
        overall_avg_df.to_excel(writer, sheet_name='Overall Averages', index=False)

    print(f'\nSaved → {out_path}')
