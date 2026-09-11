import pathlib

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch

from src.diffnarm.model import train
from src.diffnarm.rule_extraction import extract_significant_features_and_ignored_indices, _initialize_input_vectors
from src.experiments.rule_mining.diffnarm_runner import _find_collapsed_features
from src.experiments.rule_mining.run_rule_quality import METHODS, _effective_cfg, DEVICE
from src.utils import load_datasets, get_seeds

METHOD_NAME = 'diffnarm_equal_width'
N_RUNS = 10
N_DIAG_BINS = 10
OUT_DIR = pathlib.Path('out/reliability_diagrams')


def _implication_matrix(model):
    """One batched forward pass, marking each significant feature value alone.
    Returns the marked indices and M[i, k] = P(value k | value indices[i] marked)."""
    collapsed = _find_collapsed_features(model, collapse_threshold=0.5)
    non_collapsed = [fvi['feature'] for fvi in model.feature_value_indices if fvi['feature'] not in collapsed]
    significant_features, ignored_vals = extract_significant_features_and_ignored_indices(non_collapsed, model)
    ignored = set(ignored_vals)
    values = [idx for f in significant_features for idx in range(f['start'], f['end']) if idx not in ignored]
    if not values:
        return [], None, {}

    index_to_range = {}
    for cat in model.feature_value_indices:
        for idx in range(cat['start'], cat['end']):
            index_to_range[idx] = (cat['start'], cat['end'])

    input_vector_size = model.encoder[0].in_features
    unmarked = _initialize_input_vectors(input_vector_size, model.feature_value_indices)
    fvi_ranges = [range(c['start'], c['end']) for c in model.feature_value_indices]

    test = np.tile(unmarked, (len(values), 1))
    for row, idx in enumerate(values):
        start, end = index_to_range[idx]
        test[row, start:end] = 0
        test[row, idx] = 1
    batch = torch.tensor(test, dtype=torch.float32)
    with torch.inference_mode():
        M = model(batch, fvi_ranges).cpu().numpy()
    return values, M, index_to_range


def _pair_estimates(values, M, index_to_range, transaction_array):
    """Pairwise-geomean (DiffNARM) and min-based (Aerial+) antecedent support estimates,
    against the exact support read off the hard transaction matrix, for every cross-feature pair."""
    pairwise, min_based, actual = [], [], []
    n = len(values)
    for i in range(n):
        a = values[i]
        ra = index_to_range[a]
        pa = M[i, a]
        for j in range(i + 1, n):
            b = values[j]
            if index_to_range[b] == ra:
                continue
            pb = M[j, b]
            p_b_given_a = M[i, b]
            p_a_given_b = M[j, a]
            pw = np.exp(0.5 * (
                    np.log(max(p_b_given_a, 1e-12)) + np.log(max(pa, 1e-12)) +
                    np.log(max(p_a_given_b, 1e-12)) + np.log(max(pb, 1e-12))
            ))
            mb = min(pa, pb)
            act = float(np.mean((transaction_array[:, a] == 1) & (transaction_array[:, b] == 1)))
            pairwise.append(pw)
            min_based.append(mb)
            actual.append(act)
    return np.array(pairwise), np.array(min_based), np.array(actual)


def _bin_curve(estimate, actual, n_bins=N_DIAG_BINS):
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    idx = np.clip(np.digitize(estimate, edges[1:-1]), 0, n_bins - 1)
    mean_est = np.full(n_bins, np.nan)
    mean_act = np.full(n_bins, np.nan)
    counts = np.zeros(n_bins, dtype=int)
    for b in range(n_bins):
        mask = idx == b
        counts[b] = mask.sum()
        if counts[b] > 0:
            mean_est[b] = estimate[mask].mean()
            mean_act[b] = actual[mask].mean()
    return mean_est, mean_act, counts


def _ece(mean_est, mean_act, counts):
    """Expected Calibration Error: count-weighted mean absolute gap between
    estimated and actual antecedent support, over the same bins as the diagram."""
    counts = np.asarray(counts, dtype=float)
    valid = counts > 0
    if not valid.any():
        return float('nan')
    return float(np.sum(counts[valid] * np.abs(mean_act[valid] - mean_est[valid])) / np.sum(counts[valid]))


FONT_TITLE = 18
FONT_LABEL = 16
FONT_TICK = 14
FONT_LEGEND = 17


def _draw_panel(ax, title, pw_est, pw_act, mb_est, mb_act, highlight=False, legend=True,
                pw_ece=None, mb_ece=None):
    ax.plot([0, 1], [0, 1], color='grey', linestyle='--', linewidth=1.5, label='perfect approximation')
    ax.plot(pw_est, pw_act, marker='o', color='#1f77b4', linewidth=2, linestyle='--', label='pairwise geomean (DiffNARM)')
    ax.plot(mb_est, mb_act, marker='s', color='#ff7f0e', linewidth=2, linestyle='--', label='min-based (Aerial+)')
    ax.set_xlabel('approximated antecedent support', fontsize=FONT_LABEL)
    ax.set_ylabel('actual antecedent support', fontsize=FONT_LABEL)
    ax.set_title(title, fontsize=FONT_TITLE, fontweight='bold' if highlight else 'normal')
    ax.tick_params(labelsize=FONT_TICK)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    if legend:
        ax.legend(fontsize=FONT_LEGEND - 2, loc='lower right')
    if pw_ece is not None and mb_ece is not None:
        ax.text(0.03, 0.97, f'ECE  DiffNARM: {pw_ece:.3f}\nECE  Aerial+: {mb_ece:.3f}',
                transform=ax.transAxes, fontsize=FONT_LABEL - 2, va='top', ha='left',
                bbox=dict(boxstyle='round', facecolor='white', alpha=0.85, edgecolor='0.6'))
    if highlight:
        for spine in ax.spines.values():
            spine.set_edgecolor('#d62728')
            spine.set_linewidth(3)


def _plot(title, pw_est, pw_act, mb_est, mb_act, out_path, pw_ece=None, mb_ece=None):
    fig, ax = plt.subplots(figsize=(4.5, 4.5))
    _draw_panel(ax, title, pw_est, pw_act, mb_est, mb_act, legend=True, pw_ece=pw_ece, mb_ece=mb_ece)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _plot_combined(curves, eces, out_path):
    """3-per-row grid of dataset panels, with the average across datasets as its own
    full-width row at the end (i.e. 3-3-3-1 for the current 9 datasets)."""
    from matplotlib.lines import Line2D
    from matplotlib.gridspec import GridSpec

    names = sorted(k for k in curves if k != 'average_across_datasets')
    ncols = 3
    n_dataset_rows = int(np.ceil(len(names) / ncols))
    fig = plt.figure(figsize=(5.2 * ncols, 5.2 * (n_dataset_rows + 1)))
    gs = GridSpec(n_dataset_rows + 1, ncols, figure=fig)

    for i, name in enumerate(names):
        row, col = divmod(i, ncols)
        ax = fig.add_subplot(gs[row, col])
        pw_est, pw_act, mb_est, mb_act = curves[name]
        pw_ece, mb_ece = eces[name]
        _draw_panel(ax, name.replace('_', ' '), pw_est, pw_act, mb_est, mb_act,
                    legend=False, pw_ece=pw_ece, mb_ece=mb_ece)

    avg_ax = fig.add_subplot(gs[n_dataset_rows, ncols // 2])
    pw_est, pw_act, mb_est, mb_act = curves['average_across_datasets']
    pw_ece, mb_ece = eces['average_across_datasets']
    _draw_panel(avg_ax, 'Average across datasets', pw_est, pw_act, mb_est, mb_act,
                highlight=True, legend=False, pw_ece=pw_ece, mb_ece=mb_ece)

    legend_elems = [
        Line2D([0], [0], color='#1f77b4', marker='o', linewidth=2, linestyle='--', label='pairwise (DiffNARM)'),
        Line2D([0], [0], color='#ff7f0e', marker='s', linewidth=2, linestyle='--', label='min-based (Aerial+)'),
        Line2D([0], [0], color='grey', linestyle='--', linewidth=2, label='perfect approximation'),
    ]
    fig.legend(handles=legend_elems, loc='upper center', ncol=3, fontsize=FONT_LEGEND,
               bbox_to_anchor=(0.5, 1.01), frameon=False)
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    fig.savefig(out_path, dpi=200, bbox_inches='tight')
    plt.close(fig)


def _process_dataset(name, pw_all, mb_all, act_all, save_raw=True):
    """Bins the raw (estimate, actual) pairs, computes ECE for both estimators, plots the
    panel, and persists everything needed to redo all of this without retraining."""
    pw_est, pw_act, pw_counts = _bin_curve(pw_all, act_all)
    mb_est, mb_act, mb_counts = _bin_curve(mb_all, act_all)
    pw_ece = _ece(pw_est, pw_act, pw_counts)
    mb_ece = _ece(mb_est, mb_act, mb_counts)
    _plot(name, pw_est, pw_act, mb_est, mb_act, OUT_DIR / f'{name}.png', pw_ece=pw_ece, mb_ece=mb_ece)
    np.savez(OUT_DIR / f'{name}_curves.npz', pw_est=pw_est, pw_act=pw_act, mb_est=mb_est, mb_act=mb_act,
             pw_counts=pw_counts, mb_counts=mb_counts, pw_ece=pw_ece, mb_ece=mb_ece)
    if save_raw:
        np.savez(OUT_DIR / f'{name}_raw.npz', pw=pw_all, mb=mb_all, actual=act_all)
    return pw_est, pw_act, mb_est, mb_act, pw_ece, mb_ece


def _finalize(per_dataset_curves, per_dataset_eces):
    """Averages across datasets, plots the combined paper figure, and writes the ECE summary."""
    if not per_dataset_curves:
        return
    pw_est_avg = np.nanmean([c[0] for c in per_dataset_curves.values()], axis=0)
    pw_act_avg = np.nanmean([c[1] for c in per_dataset_curves.values()], axis=0)
    mb_est_avg = np.nanmean([c[2] for c in per_dataset_curves.values()], axis=0)
    mb_act_avg = np.nanmean([c[3] for c in per_dataset_curves.values()], axis=0)
    pw_ece_avg = float(np.nanmean([e[0] for e in per_dataset_eces.values()]))
    mb_ece_avg = float(np.nanmean([e[1] for e in per_dataset_eces.values()]))

    _plot('Average across datasets', pw_est_avg, pw_act_avg, mb_est_avg, mb_act_avg,
          OUT_DIR / 'average_across_datasets.png', pw_ece=pw_ece_avg, mb_ece=mb_ece_avg)
    np.savez(OUT_DIR / 'average_across_datasets_curves.npz',
             pw_est=pw_est_avg, pw_act=pw_act_avg, mb_est=mb_est_avg, mb_act=mb_act_avg,
             pw_ece=pw_ece_avg, mb_ece=mb_ece_avg)

    curves = {**per_dataset_curves, 'average_across_datasets': (pw_est_avg, pw_act_avg, mb_est_avg, mb_act_avg)}
    eces = {**per_dataset_eces, 'average_across_datasets': (pw_ece_avg, mb_ece_avg)}
    _plot_combined(curves, eces, OUT_DIR / 'reliability_diagrams.png')

    import csv
    with open(OUT_DIR / 'ece_summary.csv', 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=['dataset', 'ece_pairwise_diffnarm', 'ece_min_based_aerial'])
        writer.writeheader()
        for name, (pw_ece, mb_ece) in eces.items():
            writer.writerow({'dataset': name, 'ece_pairwise_diffnarm': pw_ece, 'ece_min_based_aerial': mb_ece})


def main():
    seeds = get_seeds(N_RUNS)
    datasets = load_datasets()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    per_dataset_curves = {}
    per_dataset_eces = {}

    for dataset_name, df in datasets.items():
        cfg = _effective_cfg(METHOD_NAME, METHODS[METHOD_NAME], dataset_name)
        pw_all, mb_all, act_all = [], [], []
        for seed in seeds:
            torch.manual_seed(seed)
            np.random.seed(seed)
            model = train(
                df, n_bins=cfg.get('n_bins', 5), mask_prob=cfg.get('mask_prob', 0.75),
                epochs=cfg.get('epochs'), lr=cfg.get('lr'), batch_size=cfg.get('batch_size'),
                layer_dims=cfg.get('layer_dims'), show_progress=False, device=DEVICE,
                lambda_conf_recon=cfg.get('lambda_conf_recon', 0.0), lambda_reg=cfg.get('lambda_reg', 0.0),
                beta_start=cfg.get('beta_start', 1.0), beta_end=cfg.get('beta_end', 10.0),
                lambda_bce=cfg.get('lambda_bce', 1.0), ae_updates_boundaries=cfg.get('ae_updates_boundaries', True),
                reg_placement=cfg.get('reg_placement', 'own_bins_only'),
                init_discretizer=cfg.get('init_discretizer', 'equal_width'),
            )
            if model is None:
                continue
            values, M, index_to_range = _implication_matrix(model)
            if not values:
                continue
            transaction_array = model.input_vectors.to_numpy(copy=True)
            pw, mb, act = _pair_estimates(values, M, index_to_range, transaction_array)
            pw_all.append(pw)
            mb_all.append(mb)
            act_all.append(act)
            print(f"{dataset_name} | seed={seed} | pairs={len(pw)}", flush=True)

        if not pw_all:
            continue
        pw_all = np.concatenate(pw_all)
        mb_all = np.concatenate(mb_all)
        act_all = np.concatenate(act_all)

        pw_est, pw_act, mb_est, mb_act, pw_ece, mb_ece = _process_dataset(dataset_name, pw_all, mb_all, act_all)
        per_dataset_curves[dataset_name] = (pw_est, pw_act, mb_est, mb_act)
        per_dataset_eces[dataset_name] = (pw_ece, mb_ece)

    _finalize(per_dataset_curves, per_dataset_eces)
    print(f'Saved -> {OUT_DIR}')


def regenerate_from_raw():
    """Rebuilds every panel, the combined figure, and the ECE summary from the *_raw.npz
    files saved by main() — no retraining. Run after tweaking binning, fonts, or layout."""
    per_dataset_curves = {}
    per_dataset_eces = {}
    for raw_path in sorted(OUT_DIR.glob('*_raw.npz')):
        name = raw_path.name[:-len('_raw.npz')]
        data = np.load(raw_path)
        pw_est, pw_act, mb_est, mb_act, pw_ece, mb_ece = _process_dataset(
            name, data['pw'], data['mb'], data['actual'], save_raw=False)
        per_dataset_curves[name] = (pw_est, pw_act, mb_est, mb_act)
        per_dataset_eces[name] = (pw_ece, mb_ece)
    _finalize(per_dataset_curves, per_dataset_eces)
    print(f'Regenerated -> {OUT_DIR}')


if __name__ == '__main__':
    main()
