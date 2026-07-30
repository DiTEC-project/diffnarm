"""
DiffNARM model implementation with pytorch
Main components are a masked under-complete autoencoder, soft binning per group of features that has the same binning
    (see soft_binning.py for soft binning layer implementation), a straight through estimator (STE), and the training function.
It is partially built on top of PyAerial implementation with the following differences: soft binning and STE,
    masking instead of denoising, collapsed feature detection, and a regression objective using numerical feature's
    own soft binning assignments.
"""

import logging
import math
from datetime import datetime
from collections import defaultdict
from typing import Dict, Optional, Union

import torch
import pandas as pd
import numpy as np
from torch import nn
import torch.nn.functional as F
from tqdm import tqdm
from torch.utils.data import TensorDataset, DataLoader

from src.diffnarm.data_preparation import _one_hot_encoding_with_feature_tracking, is_effectively_categorical
from src.diffnarm.soft_binning import SoftBinningLayer
from src.utils.discretization import compute_init_bounds as _compute_init_bounds_for_col

logger = logging.getLogger("aerial")


def _ste_argmax(x, ranges):
    """
    Forward: argmax (hard one-hot) per feature group.
    Backward: straight-through — gradient passes through as if argmax were identity.

    Uses the identity trick: hard + x - x.detach()
      - forward evaluates to hard (the x terms cancel)
      - backward gradient flows through x (identity)
    """
    B, W = x.shape
    lengths = [r.stop - r.start for r in ranges]
    if ranges and len(set(lengths)) == 1 and lengths[0] * len(ranges) == W:
        L, n_f = lengths[0], len(ranges)
        x_3d = x.view(B, n_f, L)
        idx = x_3d.argmax(dim=2, keepdim=True)
        hard = torch.zeros_like(x_3d).scatter_(2, idx, 1.0).view(B, W)
        return hard + x - x.detach()
    hard = torch.zeros_like(x)
    for r in ranges:
        idx = x[:, r.start:r.stop].argmax(dim=1, keepdim=True)
        hard[:, r.start:r.stop].scatter_(1, idx, 1.0)
    return hard + x - x.detach()


def _build_mlp(dims):
    """
    A simple MLP that is used to create encoder and decoder units
    :param dims: layer dimensions
    :return: MLP
    """
    layers = []
    for i in range(len(dims) - 1):
        layers.append(nn.Linear(dims[i], dims[i + 1]))
        if i < len(dims) - 2:
            layers.append(nn.Tanh())
    return nn.Sequential(*layers)


class AutoEncoder(nn.Module):
    def __init__(self, input_dim, feature_count, layer_dims=None):
        super().__init__()
        self.feature_values = None
        self.feature_value_indices = None
        self.input_vectors = None

        if layer_dims is None:
            n = max(1, math.ceil(math.log(input_dim, 32)) - 1)
            ratio = (feature_count / input_dim) ** (1 / n)
            dims = [input_dim]
            for _ in range(1, n):
                dims.append(max(feature_count, int(dims[-1] * ratio)))
            dims.append(min(feature_count, 2))
        else:
            dims = [input_dim] + layer_dims

        self.encoder = _build_mlp(dims)
        self.decoder = _build_mlp(list(reversed(dims)))

        for m in list(self.encoder) + list(self.decoder):
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                m.bias.data.zero_()

    def forward(self, x, softmax_ranges):
        y = self.decoder(self.encoder(x))
        return torch.cat([F.softmax(y[:, r.start:r.stop], dim=1) for r in softmax_ranges], dim=1)


class SoftBinningAutoEncoder(nn.Module):
    """
    An under-complete masked autoencoder with soft binning
    """

    def __init__(self, cont_cols, n_bins_per_feature, init_bounds, col_types, fvi_map, total_dim, feature_count,
                 layer_dims=None, cont_means=None, cont_stds=None):
        super().__init__()
        self.feature_values = None
        self.feature_value_indices = None
        self.input_vectors = None

        self.register_buffer('_cont_means',
                             torch.tensor(cont_means, dtype=torch.float32) if cont_means is not None else None)
        self.register_buffer('_cont_stds',
                             torch.tensor(cont_stds, dtype=torch.float32) if cont_stds is not None else None)

        groups = defaultdict(list)
        for i, col in enumerate(cont_cols):
            groups[n_bins_per_feature[col]].append((col, i))

        self.binning_layers = nn.ModuleDict()
        self._groups = {}
        for k, col_idx_pairs in groups.items():
            cols = [c for c, _ in col_idx_pairs]
            self.binning_layers[str(k)] = SoftBinningLayer(len(cols), k, np.stack([init_bounds[c] for c in cols]))
            self._groups[k] = {'cols': cols, 'cont_indices': [i for _, i in col_idx_pairs]}

        self.n_cont_features = len(cont_cols)

        self.reg_weight = nn.Parameter(torch.empty(self.n_cont_features, total_dim))
        self.reg_bias = nn.Parameter(torch.zeros(self.n_cont_features))
        nn.init.xavier_uniform_(self.reg_weight)
        loo_mask = torch.ones(self.n_cont_features, total_dim)
        for j, col in enumerate(cont_cols):
            s, e = fvi_map[col]['start'], fvi_map[col]['end']
            loo_mask[j, s:e] = 0.0
        self.register_buffer('_loo_mask', loo_mask)

        mask_init = torch.zeros(total_dim)
        for _, col in col_types:
            s, e = fvi_map[col]['start'], fvi_map[col]['end']
            mask_init[s:e] = 1.0 / (e - s)
        self.mask_token = nn.Parameter(mask_init, requires_grad=False)

        # Per-feature regression modes (own_bins_only, own_bins_and_others)
        self._cont_fvi = [(fvi_map[col]['start'], fvi_map[col]['end']) for col in cont_cols]
        _n_cat_dims = total_dim - sum(e - s for s, e in self._cont_fvi)
        n_cont = len(cont_cols)
        self.reg_own_bins_only_layers = nn.ModuleList([
            nn.Linear(e - s, 1) for s, e in self._cont_fvi
        ])
        _reg_sizes = [e - s for s, e in self._cont_fvi]
        self._uniform_reg_bins = bool(_reg_sizes) and len(set(_reg_sizes)) == 1
        self._reg_n_bins_uniform = _reg_sizes[0] if self._uniform_reg_bins else 0
        self._fast_assemble = self._uniform_reg_bins and all(t == 'cont' for t, _ in col_types)
        if self._uniform_reg_bins:
            self.register_buffer(
                '_cont_reg_idx',
                torch.tensor([s + i for s, e in self._cont_fvi for i in range(self._reg_n_bins_uniform)],
                             dtype=torch.long),
            )
        self.reg_own_and_others_layers = nn.ModuleList([
            nn.Linear((e - s) + (n_cont - 1) + _n_cat_dims, 1) for s, e in self._cont_fvi
        ])
        self.inner = AutoEncoder(total_dim, feature_count, layer_dims)

        encoder_dim = [m for m in self.inner.encoder.modules() if isinstance(m, nn.Linear)][-1].out_features
        self.encoder_reg_weight = nn.Parameter(torch.empty(self.n_cont_features, encoder_dim))
        self.encoder_reg_bias = nn.Parameter(torch.zeros(self.n_cont_features))
        nn.init.xavier_uniform_(self.encoder_reg_weight)
        self._total_dim = total_dim

        col_to_layer = {col: (k, i) for k, info in self._groups.items() for i, col in enumerate(info['cols'])}
        cat_offset = 0
        self._assembly = []
        for t, col in col_types:
            s, e = fvi_map[col]['start'], fvi_map[col]['end']
            if t == 'cont':
                k, feat_idx = col_to_layer[col]
                self._assembly.append((True, k, feat_idx, s, e))
            else:
                self._assembly.append((False, None, cat_offset, s, e))
                cat_offset += (e - s)

    @property
    def encoder(self):
        return self.inner.encoder

    @property
    def decoder(self):
        return self.inner.decoder

    def forward(self, x, softmax_ranges):
        return self.inner.forward(x, softmax_ranges)

    def _bin_and_assemble(self, cont_batch, cat_batch):
        if self._cont_means is not None:
            cont_batch = (cont_batch - self._cont_means) / self._cont_stds
        layer_out = {k: self.binning_layers[str(k)](cont_batch[:, info['cont_indices']])
                     for k, info in self._groups.items()}
        if self._fast_assemble:
            k = next(iter(layer_out))
            return layer_out[k].reshape(cont_batch.shape[0], self._total_dim)
        x = torch.empty(cont_batch.shape[0], self._total_dim, device=cont_batch.device, dtype=torch.float32)
        for is_cont, k, idx, s, e in self._assembly:
            x[:, s:e] = layer_out[k][:, idx, :] if is_cont else cat_batch[:, idx:idx + (e - s)]
        return x

    def regress(self, assembled: torch.Tensor) -> torch.Tensor:
        """
        NOT USED IN THE EXPERIMENTS, see regress_own_bins_only() function
        LOO regression on soft bins: predict feature j from all bins except j's own.
        """
        w = self.reg_weight * self._loo_mask
        return assembled @ w.T + self.reg_bias

    def regress_from_encoder(self, assembled: torch.Tensor) -> torch.Tensor:
        """
        NOT USED IN THE EXPERIMENTS
        Regression from encoder bottleneck. Gradient updates encoder only (not decoder).
        """
        enc_out = self.inner.encoder(assembled)
        return enc_out @ self.encoder_reg_weight.T + self.encoder_reg_bias

    def regress_from_decoder(self, assembled: torch.Tensor, softmax_ranges) -> torch.Tensor:
        """
        NOT USED IN THE EXPERIMENTS
        LOO regression from decoder output. Gradient updates both encoder and decoder.
        """
        decoded = self.inner.forward(assembled, softmax_ranges)
        w = self.reg_weight * self._loo_mask
        return decoded @ w.T + self.reg_bias

    def regress_own_bins_only(self, assembled: torch.Tensor) -> torch.Tensor:
        """Per-feature regression from own soft bin probs only. One Linear(n_bins_f, 1) per feature."""
        if not self._uniform_reg_bins:
            return torch.cat([
                self.reg_own_bins_only_layers[j](assembled[:, s:e])
                for j, (s, e) in enumerate(self._cont_fvi)
            ], dim=1)
        L, n_f = self._reg_n_bins_uniform, self.n_cont_features
        w = torch.stack([l.weight[0] for l in self.reg_own_bins_only_layers])  # (n_f, L)
        b = torch.stack([l.bias[0] for l in self.reg_own_bins_only_layers])  # (n_f,)
        x_cont = assembled[:, self._cont_reg_idx].view(assembled.shape[0], n_f, L)
        return (x_cont * w).sum(dim=2) + b

    def regress_own_bins_from_decoder(self, assembled: torch.Tensor, softmax_ranges) -> torch.Tensor:
        """
        NOT USED IN THE EXPERIMENTS
        Per-feature regression from own decoded bin probs. Uses reconstructed output, not raw soft bins.
        """
        decoded = self.inner.forward(assembled, softmax_ranges)
        return torch.cat([
            self.reg_own_bins_only_layers[j](decoded[:, s:e])
            for j, (s, e) in enumerate(self._cont_fvi)
        ], dim=1)

    def regress_own_bins_and_others(self, assembled: torch.Tensor, cont_norm: torch.Tensor,
                                    cat_batch: torch.Tensor) -> torch.Tensor:
        """
        NOT USED IN THE EXPERIMENTS
        Per-feature regression: own soft bins + z-scored other cont features + one-hot cats.
        """
        preds = []
        for j, (s, e) in enumerate(self._cont_fvi):
            other_cont = torch.cat([cont_norm[:, :j], cont_norm[:, j + 1:]], dim=1)
            inp = torch.cat([assembled[:, s:e], other_cont, cat_batch], dim=1)
            preds.append(self.reg_own_and_others_layers[j](inp))
        return torch.cat(preds, dim=1)

    def get_boundaries(self):
        with torch.no_grad():
            result = {}
            for k, info in self._groups.items():
                raw = self.binning_layers[str(k)].get_hard_boundaries()
                for i, col in enumerate(info['cols']):
                    if self._cont_means is not None:
                        ci = info['cont_indices'][i]
                        result[col] = raw[i] * self._cont_stds[ci].item() + self._cont_means[ci].item()
                    else:
                        result[col] = raw[i]
            return result


def _apply_feature_mask(target, feature_value_indices, mask_prob, device,
                        feat_idx_map=None, uniform_fill=None):
    """
    Randomly mask entire features with probability mask_prob, replacing with 1/n_values (uniform).

    Fast path (when feat_idx_map and uniform_fill are precomputed):
      - One rand call for all features × samples
      - torch.where for the fill — no Python loop, no in-place ops on the clone
    Fallback: Python loop over features (used when precomputed tensors not provided).
    """
    batch_size = target.shape[0]
    n_features = len(feature_value_indices)
    feat_mask = torch.rand(batch_size, n_features, device=device) < mask_prob  # (B, F)
    if feat_idx_map is not None:
        position_mask = feat_mask[:, feat_idx_map]  # (B, total_dim)
        masked = torch.where(position_mask, uniform_fill, target)
    else:
        position_mask = torch.zeros(target.shape, dtype=torch.bool, device=device)
        masked = target.clone()
        for fi, fvi in enumerate(feature_value_indices):
            fm = feat_mask[:, fi]
            masked[fm, fvi['start']:fvi['end']] = 1.0 / (fvi['end'] - fvi['start'])
            position_mask[fm, fvi['start']:fvi['end']] = True
    return masked, position_mask


def _confidence_reconstruction_loss(recon, target, cross_mask, eps=1e-8):
    """
    NOT USED IN THE EXPERIMENTS
    """
    B = target.shape[0]
    p = target.mean(0)
    joint = target.T @ target / B
    conf_target = joint / p.unsqueeze(1).clamp(min=eps)
    conf_recon = (target.T @ recon) / (p.unsqueeze(1) * B).clamp(min=eps)
    diff = (conf_target - conf_recon) * cross_mask
    return (diff ** 2).sum() / cross_mask.sum()


def train(transactions: pd.DataFrame,
          n_bins: Union[int, Dict[str, int]] = 3,
          mask_prob: float = 0.75,
          lr: float = 5e-3,
          epochs: int = 5,
          batch_size: int = None,
          num_workers: int = 1,
          layer_dims: list = None,
          device: str = None,
          patience: int = 10,
          delta: float = 1e-3,
          show_progress: bool = True,
          show_bins: bool = False,
          lambda_conf_recon: float = 0.0,
          lambda_reg: float = 0.0,
          beta_start: float = 1.0,
          beta_end: float = 10.0,
          lambda_bce: float = 1.0,
          ae_updates_boundaries: bool = True,
          reg_placement: str = 'own_bins_only',
          init_discretizer: str = 'equal_freq',
          mdmm_mode: str = None,
          mdmm_constraint_type: str = 'max',
          mdmm_max_secondary: float = 0.5,
          mdmm_init_weight: float = 2,
          mdmm_scale: float = 1.0,
          mdmm_damping: float = 1.0,
          corruption: str = 'masking',
          noise_factor: float = 0.5) -> Optional[Union[AutoEncoder, SoftBinningAutoEncoder]]:
    transactions = transactions.copy()
    transactions.columns = [col.replace('__', '--') for col in transactions.columns]

    constant_cols = [col for col in transactions.columns if transactions[col].nunique() <= 1]
    if constant_cols:
        transactions = transactions.drop(columns=constant_cols)
        logger.debug(f"Dropped {len(constant_cols)} constant column(s): {constant_cols}")

    col_types = [('cat' if is_effectively_categorical(transactions[col], col) else 'cont', col)
                 for col in transactions.columns]
    cont_cols = [col for t, col in col_types if t == 'cont']
    cat_cols = [col for t, col in col_types if t == 'cat']

    for col in cont_cols:
        if transactions[col].isna().any():
            # apply median imputation to continuous columns
            transactions[col] = transactions[col].fillna(transactions[col].median())

    cat_vectors, cat_fvi = None, []
    if cat_cols:
        cat_vectors, cat_fvi = _one_hot_encoding_with_feature_tracking(transactions[cat_cols].astype(str), num_workers)
        if cat_vectors is None:
            return None

    # n_bins can be an int or a dict keyed by original column names (with __ instead of --)
    n_bins_dict = {}
    for col in cont_cols:
        orig = col.replace('--', '__')
        n_bins_dict[col] = n_bins if isinstance(n_bins, int) else n_bins.get(orig, n_bins.get(col, 3))

    # Compute init_bounds before fvi_map so deduplication can update n_bins_dict first.
    # pd.qcut with duplicates='drop' merges identical percentile boundaries caused by tied values
    # (e.g. detection floors in RNA columns), reducing n_bins for that feature rather than
    # producing stacked near-empty bins.
    init_bounds = {}
    if cont_cols:
        for col in cont_cols:
            k = n_bins_dict[col]
            if k < 2:
                raise ValueError(f"n_bins must be >= 2, got {k} for '{col}'")
            vals = transactions[col].dropna().values.astype(float)
            if len(vals) == 0:
                raise ValueError(f"Column '{col}' has no valid values.")
            # Cap k to the number of equal-frequency bins the data can actually support.
            # A feature whose mode occupies > (k-1)/k of rows cannot fill k bins regardless
            # of discretizer — equal_freq reduces k implicitly via pd.qcut duplicates='drop',
            # but other methods keep k=5 and place boundaries in the non-zero cluster, leaving
            # exp(H) < k/2 post-training → flagged collapsed. Align k up-front so all
            # discretizers use the same collapse threshold for each feature.
            n_distinct_quantile_groups = len(np.unique(np.percentile(vals, np.linspace(0, 100, k + 1))))
            effective_k = max(2, n_distinct_quantile_groups - 1)
            if effective_k < k:
                logger.debug(
                    f"Column '{col}': reduced k from {k} to {effective_k} (skewed data, only {effective_k} distinct quantile groups).")
                k = effective_k
                n_bins_dict[col] = k
            if init_discretizer == 'equal_freq':
                _, bin_edges = pd.qcut(vals, k, retbins=True, duplicates='drop')
                bounds = bin_edges[1:-1]
                if len(bounds) + 1 < k:
                    bounds_pct = np.percentile(vals, np.linspace(0, 100, k + 1)[1:-1])
                    if len(bounds) == 0:
                        unique_sorted = np.unique(vals)
                        if len(unique_sorted) < 2:
                            raise ValueError(f"Column '{col}' has only 1 unique value; cannot bin.")
                        bounds = np.array([(unique_sorted[0] + unique_sorted[1]) / 2.0])
                        logger.debug(
                            f"Column '{col}': all percentiles tied, reduced to 2 bins with boundary at {bounds[0]:.4g}.")
                        n_bins_dict[col] = 2
                    elif len(np.unique(bounds_pct)) == k - 1:
                        bounds = bounds_pct
                        logger.debug(f"Column '{col}': pd.qcut endpoint tie ({k}→{len(bin_edges) - 1} bins), "
                                     f"reverting to {k}-bin percentile boundaries.")
                    else:
                        logger.debug(f"Column '{col}': reduced from {k} to {len(bounds) + 1} bins (tied percentiles).")
                        n_bins_dict[col] = len(bounds) + 1
            else:
                bounds = _compute_init_bounds_for_col(vals, k, init_discretizer)
                if len(bounds) + 1 < k:
                    logger.debug(f"Column '{col}': {init_discretizer} returned {len(bounds) + 1} bins (requested {k}).")
                    n_bins_dict[col] = len(bounds) + 1
            init_bounds[col] = bounds

    # Build feature_value_indices and feature_values in original column order
    fvi_map, feature_value_indices, feature_values, start = {}, [], [], 0
    cat_col_to_fvi = {e['feature']: e for e in cat_fvi}

    for t, col in col_types:
        if t == 'cont':
            k = n_bins_dict[col]
            entry = {'feature': col, 'start': start, 'end': start + k}
            feature_values.extend([f"{col}__bin_{i}" for i in range(k)])
        else:
            n_vals = cat_col_to_fvi[col]['end'] - cat_col_to_fvi[col]['start']
            entry = {'feature': col, 'start': start, 'end': start + n_vals}
            feature_values.extend([c for c in cat_vectors.columns if c.startswith(f"{col}__")])
        fvi_map[col] = entry
        feature_value_indices.append(entry)
        start = entry['end']

    total_dim = start

    device_ = torch.device(device if device else "cuda" if torch.cuda.is_available() else "cpu")

    n_samples = len(transactions)
    if batch_size is None:
        batch_size = next((bs for thresh, bs in [(200, 2), (500, 4), (1000, 8), (5000, 32)] if n_samples < thresh), 64)
    cont_np = transactions[cont_cols].to_numpy(dtype=np.float32) if cont_cols else np.zeros((n_samples, 0),
                                                                                            dtype=np.float32)
    cat_np = cat_vectors.to_numpy(dtype=np.float32) if cat_vectors is not None else np.zeros((n_samples, 0),
                                                                                             dtype=np.float32)
    if cont_cols:
        _means = np.nanmean(cont_np, axis=0)
        _stds = np.maximum(np.nanstd(cont_np, axis=0), 1e-8)
        cont_norm_np = ((cont_np - _means) / _stds).astype(np.float32)
        col_to_ci = {col: ci for ci, col in enumerate(cont_cols)}
        init_bounds_norm = {
            col: (init_bounds[col] - _means[col_to_ci[col]]) / _stds[col_to_ci[col]]
            for col in cont_cols
        }
    else:
        cont_norm_np = np.zeros((n_samples, 0), dtype=np.float32)
        init_bounds_norm = {}

    if cont_cols:
        model = SoftBinningAutoEncoder(cont_cols, n_bins_dict, init_bounds_norm, col_types, fvi_map, total_dim,
                                       len(col_types), layer_dims,
                                       cont_means=_means, cont_stds=_stds)
    else:
        model = AutoEncoder(total_dim, len(col_types), layer_dims)

    model = model.to(device_)
    model.train()

    cont_tensor = torch.from_numpy(cont_np)
    cat_tensor = torch.from_numpy(cat_np)
    cont_norm_tensor = torch.from_numpy(cont_norm_np)
    dataloader = DataLoader(TensorDataset(cont_tensor, cat_tensor, cont_norm_tensor), batch_size=batch_size,
                            shuffle=(batch_size < n_samples))

    softmax_ranges = [range(fvi['start'], fvi['end']) for fvi in feature_value_indices]

    if cont_cols:
        for layer in model.binning_layers.values():
            layer.log_beta.requires_grad_(False)
            layer.log_beta.data.fill_(np.log(beta_start))

    model_params = [p for p in model.parameters() if p.requires_grad]

    if mdmm_mode and cont_cols:
        from mdmm import MaxConstraint, EqConstraint, MDMM
        _secondary_holder = [None]
        if mdmm_constraint_type == 'eq':
            _constraint = EqConstraint(
                lambda: _secondary_holder[0],
                value=mdmm_max_secondary, scale=mdmm_scale, damping=mdmm_damping,
            )
        else:
            _constraint = MaxConstraint(
                lambda: _secondary_holder[0],
                max=mdmm_max_secondary, scale=mdmm_scale, damping=mdmm_damping,
            )
        mdmm_module = MDMM([_constraint]).to(device_)
        lam_params = [c.lmbda for c in mdmm_module]
        slack_params = [c.slack for c in mdmm_module if hasattr(c, 'slack')]
        optimizer = torch.optim.Adam(
            [{'params': model_params, 'lr': lr, 'weight_decay': 2e-8},
             {'params': lam_params, 'lr': -lr}]
            + ([{'params': slack_params, 'lr': lr}] if slack_params else []),
        )
        _constraint.lmbda.data.fill_(mdmm_init_weight)
    else:
        mdmm_module = None
        optimizer = torch.optim.Adam(model_params, lr=lr, weight_decay=2e-8)

    # Precompute tensors for vectorized masking (single rand call, torch.where fill — no Python loop per batch)
    _n_features = len(feature_value_indices)
    _uniform_fill = torch.zeros(total_dim, device=device_)
    _feat_idx_map = torch.zeros(total_dim, dtype=torch.long, device=device_)
    for fi, fvi in enumerate(feature_value_indices):
        _uniform_fill[fvi['start']:fvi['end']] = 1.0 / (fvi['end'] - fvi['start'])
        _feat_idx_map[fvi['start']:fvi['end']] = fi

    cross_mask = torch.ones(total_dim, total_dim, device=device_)
    for fvi in feature_value_indices:
        cross_mask[fvi['start']:fvi['end'], fvi['start']:fvi['end']] = 0.0

    best_loss, patience_counter = float('inf'), 0
    bar_fmt = "\033[94m{desc} - aerial - INFO - Training: {percentage:3.0f}%|{bar}| {n_fmt}/{total_fmt} epochs | loss: {postfix}\033[0m"
    epoch_iter = tqdm(range(epochs), desc="", disable=not show_progress, bar_format=bar_fmt, leave=True, position=0)

    for epoch in epoch_iter:
        epoch_iter.set_description_str(datetime.now().strftime("%Y-%m-%d %H:%M:%S,%f")[:-3])
        epoch_loss = 0.0

        if cont_cols:
            t = epoch / max(epochs - 1, 1)
            current_beta = beta_start * (beta_end / beta_start) ** t
            for layer in model.binning_layers.values():
                layer.log_beta.data.fill_(np.log(current_beta))

        for cont_batch, cat_batch, cont_norm_batch in dataloader:
            cont_batch = cont_batch.to(device_, non_blocking=True)
            cat_batch = cat_batch.to(device_, non_blocking=True)
            cont_norm_batch = cont_norm_batch.to(device_, non_blocking=True)

            assembled = model._bin_and_assemble(cont_batch, cat_batch) if cont_cols else cat_batch
            target = _ste_argmax(assembled, softmax_ranges)
            bce_input = target if ae_updates_boundaries else target.detach()
            if corruption == 'denoising':
                # Aerial+-style: element-wise Gaussian noise, BCE over all positions
                # (all-False position_mask routes the BCE below to the full-target branch)
                masked_input = (bce_input + torch.randn_like(bce_input) * noise_factor).clamp(0, 1)
                position_mask = torch.zeros(bce_input.shape, dtype=torch.bool, device=device_)
            else:
                masked_input, position_mask = _apply_feature_mask(
                    bce_input, feature_value_indices, mask_prob, device_,
                    feat_idx_map=_feat_idx_map, uniform_fill=_uniform_fill)
            recon = model(masked_input, softmax_ranges).clamp(1e-7, 1 - 1e-7)
            need_bce = lambda_bce > 0 or mdmm_module is not None
            need_reg = cont_cols and (lambda_reg > 0 or mdmm_module is not None)

            bce_val = None
            if need_bce:
                B = recon.shape[0]
                if position_mask.any():
                    bce_val = F.binary_cross_entropy(
                        recon[position_mask], bce_input[position_mask], reduction='sum'
                    ) / (B * _n_features)
                else:
                    bce_val = F.binary_cross_entropy(
                        recon, bce_input, reduction='sum'
                    ) / (B * _n_features)

            reg_val = None
            if need_reg:
                if reg_placement == 'encoder':
                    preds = model.regress_from_encoder(assembled)
                elif reg_placement == 'decoder':
                    preds = model.regress_own_bins_from_decoder(assembled, softmax_ranges)
                elif reg_placement == 'own_bins_only':
                    preds = model.regress_own_bins_only(assembled)
                else:
                    preds = model.regress(assembled)
                reg_val = nn.functional.mse_loss(preds, cont_norm_batch)

            if mdmm_module is not None:
                if mdmm_mode == 'bce_primary':
                    _secondary_holder[0] = reg_val
                    loss = mdmm_module(bce_val).value
                else:
                    _secondary_holder[0] = bce_val
                    loss = mdmm_module(reg_val).value
            else:
                loss = torch.zeros(1, device=device_)
                if bce_val is not None:
                    loss = loss + lambda_bce * bce_val
                if reg_val is not None:
                    loss = loss + lambda_reg * reg_val

            if lambda_conf_recon > 0:
                loss = loss + lambda_conf_recon * _confidence_reconstruction_loss(recon, target, cross_mask)

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            epoch_loss += loss.item()

        epoch_loss /= len(dataloader)
        epoch_iter.set_postfix_str(f"{epoch_loss:.4f}")

        if show_bins and cont_cols:
            boundaries = model.get_boundaries()
            parts = [f"{col}: [{', '.join(f'{b:.4g}' for b in boundaries[col])}]" for col in cont_cols]
            print(f"  epoch {epoch + 1} bins | " + " | ".join(parts), flush=True)

        if epoch_loss < best_loss - delta:
            best_loss, patience_counter = epoch_loss, 0
        else:
            patience_counter += 1
            if patience_counter >= patience:
                epoch_iter.close()
                break

    epoch_iter.close()
    model.eval()

    with torch.inference_mode():
        if cont_cols:
            # Replace placeholder bin labels with learned boundary intervals
            boundaries = model.get_boundaries()
            for col in cont_cols:
                edges = np.concatenate([[-np.inf], boundaries[col], [np.inf]])
                fvi = fvi_map[col]
                for i in range(n_bins_dict[col]):
                    feature_values[fvi['start'] + i] = f"{col}__({edges[i]:.4g}, {edges[i + 1]:.4g}]"

            hard_matrix = np.zeros((n_samples, total_dim), dtype=np.float32)
            rows = np.arange(n_samples)
            for ci, col in enumerate(cont_cols):
                s = fvi_map[col]['start']
                bin_assignments = np.searchsorted(boundaries[col], cont_np[:, ci])
                hard_matrix[rows, s + bin_assignments] = 1.0
            for col in cat_cols:
                s, e = fvi_map[col]['start'], fvi_map[col]['end']
                cs, ce = cat_col_to_fvi[col]['start'], cat_col_to_fvi[col]['end']
                hard_matrix[:, s:e] = cat_np[:, cs:ce]
            input_vectors = pd.DataFrame(hard_matrix, columns=feature_values)
        else:
            input_vectors = pd.DataFrame(cat_np, columns=feature_values)

    model.feature_values = feature_values
    model.feature_value_indices = feature_value_indices
    model.input_vectors = input_vectors

    return model
