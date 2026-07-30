import os
import warnings
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
from datetime import datetime

from src.utils import load_datasets, get_seeds
from src.experiments.rule_mining.diffnarm_runner import run_diffnarm
from src.experiments.rule_mining.run_rule_quality import rule_stats

# ── hyperparameter grid ────────────────────────────────────────────────────────
# Vary one parameter at a time; others stay at the default below.

DEFAULTS = {
    'n_bins': 5,
    'epochs': 10,
    'lr': 5e-3,
    'noise_factor': 0.5,
    'max_antecedents': 3,
    'min_rule_frequency': 0.5,
    'min_rule_strength': 0.8,
}

GRID = {
    'n_bins':            [3, 5, 7, 10],
    'epochs':            [5, 10, 20, 50],
    'lr':                [1e-3, 5e-3, 1e-2, 5e-2],
    'noise_factor':      [0.1, 0.3, 0.5, 0.8],
    'max_antecedents':   [2, 3, 4],
    'min_rule_frequency': [0.3, 0.5, 0.7],
    'min_rule_strength':  [0.6, 0.8, 0.9],
}

N_RUNS = 5
DATASETS = None  # None = all 10; or e.g. ['banknote_authentication', 'heart_disease']

# ── main ───────────────────────────────────────────────────────────────────────

if __name__ == '__main__':
    seeds = get_seeds(N_RUNS)
    datasets = load_datasets(DATASETS)

    rows = []

    for param_name, values in GRID.items():
        print(f'\n{"=" * 60}\nHyperparam: {param_name}\n{"=" * 60}')

        for value in values:
            params = {**DEFAULTS, param_name: value}
            print(f'  {param_name}={value}')

            for dataset_name, df in datasets.items():
                run_results = []
                for run_idx in range(N_RUNS):
                    seed = seeds[run_idx]
                    try:
                        rules, exec_time = run_diffnarm(df, params, seed)
                        stats = rule_stats(rules)
                        run_results.append({'exec_time': exec_time, **stats})
                    except Exception as e:
                        print(f'    {dataset_name} run {run_idx + 1}: error ({e})')

                if run_results:
                    rows.append({
                        'param': param_name,
                        'value': value,
                        'dataset': dataset_name,
                        'n_runs': len(run_results),
                        'exec_time': np.mean([r['exec_time'] for r in run_results]),
                        **{k: np.nanmean([r[k] for r in run_results])
                           for k in ['n_rules', 'support', 'confidence', 'interestingness', 'zhang']},
                    })
                    print(f'    {dataset_name}: n_rules={rows[-1]["n_rules"]:.0f}'
                          f'  support={rows[-1]["support"]:.3f}'
                          f'  conf={rows[-1]["confidence"]:.3f}')

    os.makedirs('out', exist_ok=True)
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    out_path = f'out/hyperparams_{timestamp}.xlsx'
    pd.DataFrame(rows).to_excel(out_path, index=False)
    print(f'\nSaved → {out_path}')