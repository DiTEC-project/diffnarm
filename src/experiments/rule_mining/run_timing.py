import os
import warnings
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
from datetime import datetime

from src.utils import load_datasets, get_seeds
from src.experiments.rule_mining.run_rule_quality import METHODS, dispatch

# ── config ─────────────────────────────────────────────────────────────────────

N_RUNS = 5       # fewer runs needed for timing — still averaged for stability
DATASETS = None  # None = all 10

# ── main ───────────────────────────────────────────────────────────────────────

if __name__ == '__main__':
    seeds = get_seeds(N_RUNS)
    datasets = load_datasets(DATASETS)

    rows = []

    for method_name, cfg in METHODS.items():
        print(f'\n{method_name}')
        n_runs = min(cfg['n_runs'], N_RUNS)

        for dataset_name, df in datasets.items():
            times = []
            for run_idx in range(n_runs):
                seed = seeds[run_idx] if n_runs > 1 else None
                try:
                    _, exec_time = dispatch(method_name, cfg, df, seed)
                    times.append(exec_time)
                    print(f'  {dataset_name} run {run_idx + 1}: {exec_time:.2f}s')
                except Exception as e:
                    print(f'  {dataset_name} run {run_idx + 1}: error ({e})')

            if times:
                rows.append({
                    'method': method_name,
                    'dataset': dataset_name,
                    'n_rows': len(df),
                    'n_cols': len(df.columns),
                    'mean_time': np.mean(times),
                    'std_time': np.std(times),
                    'min_time': np.min(times),
                    'max_time': np.max(times),
                })

    os.makedirs('out', exist_ok=True)
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    out_path = f'out/timing_{timestamp}.xlsx'
    pd.DataFrame(rows).to_excel(out_path, index=False)
    print(f'\nSaved → {out_path}')
