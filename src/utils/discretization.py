"""
Partially adapted from https://github.com/DiTEC-project/pyaerial
"""
import logging

import numpy as np
import pandas as pd
import jenkspy
from sklearn.cluster import KMeans
from sklearn.mixture import GaussianMixture
from sklearn.tree import DecisionTreeClassifier

logger = logging.getLogger("aerial")


def _filter_numerical_columns(df: pd.DataFrame, n_bins):
    """
    Filter numerical columns suitable for discretization.

    Skips columns that are:
    - Have ≤n_bins unique values (no benefit from discretization)

    :param df: DataFrame
    :param n_bins: number of bins for discretization
    :return: tuple of (suitable_columns, skipped_columns) as lists
    """
    num_cols = df.select_dtypes(include=[np.number]).columns
    suitable = []
    skipped = []

    for col in num_cols:
        n_unique = df[col].nunique()
        n_total = len(df[col].dropna())

        if n_total == 0:
            skipped.append((col, n_unique, 'no-data'))
        elif n_unique <= n_bins:
            skipped.append((col, n_unique, f'≤{n_bins}bins'))
        else:
            suitable.append(col)

    if skipped:
        skipped_info = [f"{col}({n},{reason})" for col, n, reason in skipped]
        logger.info(f"Converting {len(skipped)} low-cardinality columns to categorical: {', '.join(skipped_info)}")

    return suitable, [col for col, _, _ in skipped]


def equal_frequency_discretization(df: pd.DataFrame, n_bins=5):
    """
    Discretize numerical columns into n_bins intervals of equal frequency (quantile-based).

    Reference:
        Dougherty, J., Kohavi, R., & Sahami, M. (1995). Supervised and unsupervised discretization
        of continuous features. In Machine Learning Proceedings 1995 (pp. 194-202). Morgan Kaufmann.
    """
    df_discretized = df.copy()
    suitable_cols, skipped_cols = _filter_numerical_columns(df, n_bins)

    for col in suitable_cols:
        try:
            df_discretized[col] = pd.qcut(df[col], q=n_bins, duplicates='drop')
            df_discretized[col] = df_discretized[col].astype(str)
        except ValueError:
            logger.debug(f"Column '{col}' could not be discretized due to insufficient unique values.")

    for col in skipped_cols:
        df_discretized[col] = df_discretized[col].astype(str)

    return df_discretized


def equal_width_discretization(df: pd.DataFrame, n_bins=5):
    """
    Discretize numerical columns into n_bins intervals of equal width.

    Reference:
        Dougherty, J., Kohavi, R., & Sahami, M. (1995). Supervised and unsupervised discretization
        of continuous features. In Machine Learning Proceedings 1995 (pp. 194-202). Morgan Kaufmann.
    """
    df_discretized = df.copy()
    suitable_cols, skipped_cols = _filter_numerical_columns(df, n_bins)

    for col in suitable_cols:
        try:
            df_discretized[col] = pd.cut(df[col], bins=n_bins)
            df_discretized[col] = df_discretized[col].astype(str)
        except ValueError:
            logger.debug(f"Column '{col}' could not be discretized due to insufficient unique values.")

    for col in skipped_cols:
        df_discretized[col] = df_discretized[col].astype(str)

    return df_discretized


def kmeans_discretization(df: pd.DataFrame, n_bins=5, random_state=42):
    """
    Discretize numerical columns using k-means clustering. Boundaries are placed at midpoints
    between consecutive sorted cluster centers.
    """
    df_discretized = df.copy()
    suitable_cols, skipped_cols = _filter_numerical_columns(df, n_bins)

    for col in suitable_cols:
        try:
            values = df.loc[df[col].notna(), col].values.reshape(-1, 1)
            kmeans = KMeans(n_clusters=n_bins, random_state=random_state, n_init=10)
            kmeans.fit(values)
            centers = np.sort(kmeans.cluster_centers_.flatten())
            boundaries = [-np.inf] + [(centers[i] + centers[i + 1]) / 2 for i in range(len(centers) - 1)] + [np.inf]
            df_discretized[col] = pd.cut(df[col], bins=boundaries, duplicates='drop')
            df_discretized[col] = df_discretized[col].astype(str)
        except Exception as e:
            logger.debug(f"Column '{col}' could not be discretized using k-means: {e}")

    for col in skipped_cols:
        df_discretized[col] = df_discretized[col].astype(str)

    return df_discretized


def zscore_discretization(df: pd.DataFrame, n_bins: int = 5, n_std: float = 1.0):
    """
    Discretize numerical columns using evenly-spaced z-score boundaries within ±n_std standard
    deviations. Values outside that range fall into the edge bins.
    """
    df_discretized = df.copy()
    num_cols, skipped_cols = _filter_numerical_columns(df, n_bins=n_bins)

    for col in skipped_cols:
        df_discretized[col] = df_discretized[col].astype(str)

    for col in num_cols:
        try:
            mean, std = df[col].mean(), df[col].std()
            if std == 0 or pd.isna(std):
                logger.debug(f"Column '{col}' has zero or invalid std. Skipping.")
                continue
            z_edges = np.linspace(-n_std, n_std, n_bins - 1)
            bins = [-np.inf] + [mean + z * std for z in z_edges] + [np.inf]
            df_discretized[col] = pd.cut(df[col], bins=bins, labels=False)
            df_discretized[col] = df_discretized[col].astype("Int64")
        except Exception as e:
            logger.debug(f"Column '{col}' could not be discretized: {e}")

    return df_discretized


def jenks_discretization(df: pd.DataFrame, n_bins: int = 5):
    """
    Jenks Natural Breaks — finds boundaries that minimize within-bin variance and maximize
    between-bin variance (1D optimal clustering via dynamic programming).
    """
    df_discretized = df.copy()
    suitable_cols, skipped_cols = _filter_numerical_columns(df, n_bins)

    for col in skipped_cols:
        df_discretized[col] = df_discretized[col].astype(str)

    for col in suitable_cols:
        try:
            vals = df[col].dropna().values
            breaks = jenkspy.jenks_breaks(vals, n_classes=n_bins)
            bins = [-np.inf] + list(breaks[1:-1]) + [np.inf]
            df_discretized[col] = pd.cut(df[col], bins=bins, duplicates='drop')
            df_discretized[col] = df_discretized[col].astype(str)
        except Exception as e:
            logger.debug(f"Column '{col}' could not be discretized using Jenks: {e}")

    return df_discretized


def gmm_discretization(df: pd.DataFrame, n_bins: int = 5, random_state: int = 42):
    """
    GMM-based discretization — fits a Gaussian Mixture Model per feature and places boundaries
    at midpoints between adjacent sorted component means.
    """
    df_discretized = df.copy()
    suitable_cols, skipped_cols = _filter_numerical_columns(df, n_bins)

    for col in skipped_cols:
        df_discretized[col] = df_discretized[col].astype(str)

    for col in suitable_cols:
        try:
            vals = df[col].dropna().values.reshape(-1, 1)
            gmm = GaussianMixture(n_components=n_bins, random_state=random_state)
            gmm.fit(vals)
            means = np.sort(gmm.means_.flatten())
            boundaries = [-np.inf] + [(means[i] + means[i + 1]) / 2 for i in range(len(means) - 1)] + [np.inf]
            df_discretized[col] = pd.cut(df[col], bins=boundaries, duplicates='drop')
            df_discretized[col] = df_discretized[col].astype(str)
        except Exception as e:
            logger.debug(f"Column '{col}' could not be discretized using GMM: {e}")

    return df_discretized


def optbinning_discretization(df: pd.DataFrame, n_bins: int = 5):
    """
    OptBinning unsupervised discretization — uses ContinuousOptimalBinning with the feature as
    its own target, minimizing within-bin variance via MILP (equivalent to Jenks but solved optimally).
    Requires: pip install optbinning
    """
    try:
        from optbinning import ContinuousOptimalBinning
    except ImportError:
        raise ImportError("optbinning is required: pip install optbinning")

    df_discretized = df.copy()
    suitable_cols, skipped_cols = _filter_numerical_columns(df, n_bins)

    for col in skipped_cols:
        df_discretized[col] = df_discretized[col].astype(str)

    for col in suitable_cols:
        try:
            vals = df[col].dropna().values
            binner = ContinuousOptimalBinning(max_n_bins=n_bins)
            binner.fit(vals, vals)
            bins = [-np.inf] + list(binner.splits) + [np.inf]
            df_discretized[col] = pd.cut(df[col], bins=bins, duplicates='drop')
            df_discretized[col] = df_discretized[col].astype(str)
        except Exception as e:
            logger.debug(f"Column '{col}' could not be discretized using OptBinning: {e}")

    return df_discretized


def entropy_based_discretization(df: pd.DataFrame, target_col: str, n_bins=5):
    """
    Supervised discretization using a decision tree to find entropy-minimizing split points
    (approximation of MDLP).

    Reference:
        Fayyad, U., & Irani, K. (1993). Multi-interval discretization of continuous-valued
        attributes for classification learning. IJCAI 1993.
    """
    if target_col not in df.columns:
        raise ValueError(f"Target column '{target_col}' not found in DataFrame columns: {list(df.columns)}")

    df_discretized = df.copy()
    all_suitable, all_skipped = _filter_numerical_columns(df, n_bins)
    num_cols = [col for col in all_suitable if col != target_col]
    skipped_cols = [col for col in all_skipped if col != target_col]

    for col in skipped_cols:
        df_discretized[col] = df_discretized[col].astype(str)

    if not num_cols:
        logger.warning("No numerical columns found to discretize (excluding target).")
        return df_discretized

    successfully_discretized, failed_columns = [], []

    for col in num_cols:
        try:
            valid_mask = df[col].notna() & df[target_col].notna()
            if valid_mask.sum() < n_bins:
                failed_columns.append(col)
                continue
            X = df.loc[valid_mask, col].values.reshape(-1, 1)
            y = df.loc[valid_mask, target_col].values
            tree = DecisionTreeClassifier(max_leaf_nodes=n_bins, random_state=42)
            tree.fit(X, y)
            thresholds = np.unique(np.sort(tree.tree_.threshold[tree.tree_.threshold != -2]))
            if len(thresholds) == 0:
                bins = [df[col].min() - 0.001, df[col].max() + 0.001]
            else:
                bins = np.concatenate([[-np.inf], thresholds, [np.inf]])
            df_discretized[col] = pd.cut(df[col], bins=bins, duplicates='drop')
            df_discretized[col] = df_discretized[col].astype(str)
            successfully_discretized.append(col)
        except Exception as e:
            logger.debug(f"Column '{col}' could not be discretized using entropy-based method: {e}")
            failed_columns.append(col)

    if not successfully_discretized:
        raise ValueError(f"Entropy-based discretization failed for all columns: {failed_columns}")
    if failed_columns:
        logger.warning(f"Entropy-based discretization failed for {len(failed_columns)} columns: {failed_columns}")

    return df_discretized


def chimerge_discretization(df: pd.DataFrame, target_col: str, max_bins=5, significance_level=0.05):
    """
    ChiMerge — supervised discretization that iteratively merges adjacent intervals with the
    lowest chi-square statistic until max_bins is reached or the stopping criterion is met.

    Reference:
        Kerber, R. (1992). ChiMerge: Discretization of numeric attributes. AAAI 1992.
    """
    from scipy.stats import chi2

    if target_col not in df.columns:
        raise ValueError(f"Target column '{target_col}' not found in DataFrame columns: {list(df.columns)}")

    df_discretized = df.copy()
    all_suitable, all_skipped = _filter_numerical_columns(df, max_bins)
    num_cols = [col for col in all_suitable if col != target_col]
    skipped_cols = [col for col in all_skipped if col != target_col]

    for col in skipped_cols:
        df_discretized[col] = df_discretized[col].astype(str)

    if not num_cols:
        logger.warning("No numerical columns found to discretize (excluding target).")
        return df_discretized

    successfully_discretized, failed_columns = [], []

    for col in num_cols:
        try:
            valid_mask = df[col].notna() & df[target_col].notna()
            if valid_mask.sum() < max_bins:
                failed_columns.append(col)
                continue

            values = df.loc[valid_mask, col].values
            target = df.loc[valid_mask, target_col].values
            classes = np.unique(target)
            n_classes = len(classes)

            sorted_values = np.sort(values)
            unique_values = np.unique(sorted_values)
            boundaries = np.unique(np.percentile(sorted_values, np.linspace(0, 100, min(100, len(unique_values))))) \
                if len(unique_values) > 100 else unique_values

            def get_intervals(boundaries):
                intervals = []
                for i in range(len(boundaries) - 1):
                    mask = (values >= boundaries[i]) & (values < boundaries[i + 1])
                    freq = np.array([np.sum(target[mask] == c) for c in classes])
                    if freq.sum() > 0:
                        intervals.append({'start': boundaries[i], 'end': boundaries[i + 1], 'freq': freq})
                mask = values >= boundaries[-1]
                freq = np.array([np.sum(target[mask] == c) for c in classes])
                if freq.sum() > 0:
                    intervals.append({'start': boundaries[-1], 'end': np.inf, 'freq': freq})
                return intervals

            def chi_sq(f1, f2):
                combined, t1, t2 = f1 + f2, f1.sum(), f2.sum()
                total = t1 + t2
                if total == 0:
                    return np.inf
                return sum(
                    (f1[i] - combined[i] * t1 / total) ** 2 / (combined[i] * t1 / total) +
                    (f2[i] - combined[i] * t2 / total) ** 2 / (combined[i] * t2 / total)
                    for i in range(len(f1)) if combined[i] * t1 / total > 0 and combined[i] * t2 / total > 0
                )

            intervals = get_intervals(boundaries)
            critical = chi2.ppf(1 - significance_level, n_classes - 1)

            while len(intervals) > max_bins:
                scores = [chi_sq(intervals[i]['freq'], intervals[i + 1]['freq']) for i in range(len(intervals) - 1)]
                idx = int(np.argmin(scores))
                if scores[idx] > critical and len(intervals) <= max_bins * 2:
                    break
                merged = {'start': intervals[idx]['start'], 'end': intervals[idx + 1]['end'],
                          'freq': intervals[idx]['freq'] + intervals[idx + 1]['freq']}
                intervals = intervals[:idx] + [merged] + intervals[idx + 2:]

            bin_edges = np.unique([-np.inf] + [iv['start'] for iv in intervals[1:]] + [np.inf])
            df_discretized[col] = pd.cut(df[col], bins=bin_edges, duplicates='drop')
            df_discretized[col] = df_discretized[col].astype(str)
            successfully_discretized.append(col)

        except Exception as e:
            logger.debug(f"Column '{col}' could not be discretized using ChiMerge: {e}")
            failed_columns.append(col)

    if not successfully_discretized:
        raise ValueError(f"ChiMerge discretization failed for all columns: {failed_columns}")
    if failed_columns:
        logger.warning(f"ChiMerge failed for {len(failed_columns)} columns: {failed_columns}")

    return df_discretized


def compute_init_bounds(vals: np.ndarray, k: int, discretizer: str = 'equal_freq') -> np.ndarray:
    """
    Compute up to k-1 interior boundary points for SoftBinningLayer initialization.
    Returns a numpy array of length <= k-1. Callers must handle reduced length (fewer bins).
    Falls back to equal_freq if the requested discretizer raises an exception.
    """
    vals = np.asarray(vals, dtype=float)
    vals = vals[np.isfinite(vals)]

    try:
        if discretizer == 'equal_freq':
            _, edges = pd.qcut(vals, k, retbins=True, duplicates='drop')
            bounds = edges[1:-1]
        elif discretizer == 'equal_width':
            _, edges = pd.cut(vals, bins=k, retbins=True)
            bounds = edges[1:-1]
        elif discretizer == 'kmeans':
            from sklearn.cluster import KMeans
            km = KMeans(n_clusters=k, random_state=42, n_init=10)
            km.fit(vals.reshape(-1, 1))
            centers = np.sort(km.cluster_centers_.flatten())
            bounds = np.array([(centers[i] + centers[i + 1]) / 2 for i in range(len(centers) - 1)])
        elif discretizer == 'zscore':
            mean, std = float(vals.mean()), float(vals.std())
            if std == 0:
                _, edges = pd.qcut(vals, k, retbins=True, duplicates='drop')
                bounds = edges[1:-1]
            else:
                bounds = mean + np.linspace(-1.0, 1.0, k - 1) * std
        elif discretizer == 'jenks':
            import jenkspy
            breaks = jenkspy.jenks_breaks(vals.tolist(), n_classes=k)
            bounds = np.array(breaks[1:-1])
        elif discretizer == 'gmm':
            from sklearn.mixture import GaussianMixture
            gmm = GaussianMixture(n_components=k, random_state=42)
            gmm.fit(vals.reshape(-1, 1))
            means = np.sort(gmm.means_.flatten())
            bounds = np.array([(means[i] + means[i + 1]) / 2 for i in range(len(means) - 1)])
        elif discretizer == 'optbinning':
            from optbinning import ContinuousOptimalBinning
            binner = ContinuousOptimalBinning(max_n_bins=k)
            binner.fit(vals, vals)
            bounds = np.array(binner.splits)
        else:
            raise ValueError(f"Unknown discretizer: '{discretizer}'")
    except Exception:
        _, edges = pd.qcut(vals, k, retbins=True, duplicates='drop')
        bounds = edges[1:-1]

    if len(bounds) == 0:
        unique_sorted = np.unique(vals)
        bounds = np.array([(unique_sorted[0] + unique_sorted[-1]) / 2.0])
        logger.debug(
            f"compute_init_bounds ({discretizer}): all bins collapsed, "
            f"using midpoint boundary at {bounds[0]:.4g}")
    return bounds


def custom_bins_discretization(df: pd.DataFrame, bins_dict: dict):
    """
    Discretize columns using user-specified bin edges. bins_dict maps column name to list of edges.
    Example: {'age': [0, 18, 30, 50, 100], 'income': [0, 30000, 60000, np.inf]}
    """
    df_discretized = df.copy()
    for col, bins in bins_dict.items():
        if col not in df.columns:
            logger.warning(f"Column '{col}' not found in DataFrame. Skipping.")
            continue
        if not pd.api.types.is_numeric_dtype(df[col]):
            logger.warning(f"Column '{col}' is not numeric. Skipping.")
            continue
        try:
            df_discretized[col] = pd.cut(df[col], bins=bins, duplicates='drop')
            df_discretized[col] = df_discretized[col].astype(str)
        except Exception as e:
            logger.error(f"Error discretizing column '{col}' with custom bins: {e}")
    return df_discretized
