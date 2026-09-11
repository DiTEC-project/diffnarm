import time

import numpy as np
import pandas as pd
from mlxtend.frequent_patterns import fpgrowth, association_rules
from mlxtend.preprocessing import TransactionEncoder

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


def _interestingness(confidence, support, cons_support, n):
    if cons_support == 0:
        return np.nan
    return confidence * (support / cons_support) * (1 - support / n)


def _zhang(support, ant_support, cons_support):
    num = support - ant_support * cons_support
    denom = max(support * (1 - ant_support), ant_support * (cons_support - support), 1e-10)
    return num / denom


def _coverage(rules_df, df_disc):
    row_items = [
        {f"{col}__{val}" for col, val in row.items()}
        for _, row in df_disc.astype(str).iterrows()
    ]
    covered = np.zeros(len(df_disc), dtype=bool)
    for _, rule_row in rules_df.iterrows():
        ant = set(rule_row['antecedents'])
        for i, items in enumerate(row_items):
            if not covered[i] and ant.issubset(items):
                covered[i] = True
    return float(covered.mean())


def run_fpgrowth(df, discretizer_name, params):
    df_disc = DISCRETIZERS[discretizer_name](df, n_bins=params.get('n_bins', 5))

    transactions = [
        [f"{col}__{val}" for col, val in row.items()]
        for _, row in df_disc.astype(str).iterrows()
    ]
    te = TransactionEncoder()
    df_encoded = pd.DataFrame(te.fit_transform(transactions), columns=te.columns_)

    n = len(df_encoded)
    print("One-hot encoded column count:", len(df_encoded.columns))
    start = time.time()
    try:
        print("Started to mine rules with fpgrowth ", discretizer_name)
        frequent_items = fpgrowth(
            df_encoded,
            min_support=params.get('min_support', 0.5),
            use_colnames=True,
            max_len=(params.get("max_antecedents", 2) + 1)
        )
        print("Frequent itemsets:", len(frequent_items))
        if frequent_items.empty:
            return [], time.time() - start, 0.0
        rules_df = association_rules(
            frequent_items,
            metric='confidence',
            min_threshold=params.get('min_confidence', 0.5),
            num_itemsets=len(frequent_items),
        )
    except Exception:
        return [], time.time() - start, 0.0
    exec_time = time.time() - start

    coverage = _coverage(rules_df, df_disc)
    result = []
    for _, row in rules_df.iterrows():
        sup = row['support']
        conf = row['confidence']
        ant_sup = row['antecedent support']
        cons_sup = row['consequent support']
        result.append({
            'antecedents': ' AND '.join(sorted(item.replace('__', '=', 1) for item in row['antecedents'])),
            'consequent': ' AND '.join(sorted(item.replace('__', '=', 1) for item in row['consequents'])),
            'support': float(sup),
            'confidence': float(conf),
            'interestingness': float(_interestingness(conf, sup, cons_sup, n)),
            'zhang': float(_zhang(sup, ant_sup, cons_sup)),
            'n_antecedents': len(row['antecedents']),
        })
    return result, exec_time, coverage
