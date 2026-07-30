"""
Rule extraction by probing a trained autoencoder.

Antecedents are grown one feature value at a time from the feature values that meet the
rule frequency threshold, and are filtered by their estimated frequency before they are
probed, so the autoencoder is only queried for antecedents that pass the frequency check
"""

from collections import defaultdict

import torch

from src.diffnarm.model import AutoEncoder
from src.diffnarm.rule_quality import (
    calculate_rule_metrics,
    DEFAULT_RULE_METRICS,
    AVAILABLE_METRICS
)
import numpy as np
import logging

logger = logging.getLogger("aerial")

# ── neural extraction gates ─────────────────────────────────────────────────────
# Probabilistic metrics derived purely from autoencoder forward passes.
#
#   rule_frequency  – for a single feature value, P(value | value marked): the model's own
#                     implication probability of that value when it is marked in the input.
#                     For longer antecedents, the geomean over ordered pairs of P(b|a)·P(a).
#
#   rule_strength   – P(consequent | antecedent marked): how strongly the model
#                     activates the consequent given the antecedent. Original Aerial+ metric.

ESTIMATE_NAMES = ['rule_frequency', 'rule_strength']
DEFAULT_MIN_ESTIMATES = {'rule_frequency': 0.25, 'rule_strength': 0.8}


def generate_rules(autoencoder: AutoEncoder, features_of_interest: list = None,
                   min_estimates: dict = None, max_antecedents=2, target_classes=None,
                   quality_metrics=None, num_workers=1,
                   min_confidence: float = None, min_support: float = None,
                   use_pairwise_support: bool = True):
    """
    Extract association rules from a trained Autoencoder using Aerial+ algorithm.

    :param autoencoder: a trained Autoencoder for ARM
    :param features_of_interest: list: only look for rules with these features on the antecedent side
    :param min_estimates: dict mapping estimate name → threshold, used as the sole extraction gates.
        Available keys: rule_frequency, rule_strength.
        Default: {'rule_frequency': 0.25, 'rule_strength': 0.8}
    :param max_antecedents: max number of antecedents (default=2).
        Pass None for no limit: antecedents are grown until none passes the frequency gate.
    :param target_classes: if given, only generate rules with these as consequents
    :param quality_metrics: hard metrics to compute post-hoc on the binary transaction matrix.
        Default: ['support', 'confidence', 'zhangs_metric']. Available: see rule_quality.AVAILABLE_METRICS
    :param num_workers: parallel workers for quality metric calculation (default=1)
    :param min_confidence: post-filter: only keep rules with hard confidence >= this value
    :param min_support: post-filter: only keep rules with hard support >= this value
    :param use_pairwise_support: if True (default), the frequency of an antecedent is the geomean
        over ordered pairs of P(b|a)·P(a), where P(a) = P(a | a marked); if False, it is the
        minimum single feature value frequency of its members.
    :return: dict with 'rules' (list of rules with quality metrics) and 'statistics'
    """
    if not autoencoder:
        logger.error("A trained Autoencoder has to be provided before generating rules.")
        return None

    if quality_metrics is not None:
        invalid = [m for m in quality_metrics if m not in AVAILABLE_METRICS]
        if invalid:
            logger.error(f"Invalid quality metrics: {invalid}. Available: {AVAILABLE_METRICS}")
            return None

    if min_estimates is not None:
        invalid_est = [k for k in min_estimates if k not in ESTIMATE_NAMES]
        if invalid_est:
            logger.error(f"Invalid estimate names: {invalid_est}. Available: {ESTIMATE_NAMES}")
            return None

    gates = min_estimates if min_estimates is not None else DEFAULT_MIN_ESTIMATES.copy()

    logger.info("Mining association rules...")
    result = _generate_rules_core(autoencoder, features_of_interest, gates,
                                  max_antecedents, target_classes, quality_metrics, num_workers,
                                  use_pairwise_support=use_pairwise_support)

    if min_confidence is not None or min_support is not None:
        result = _apply_post_filters(result, autoencoder, min_confidence, min_support, quality_metrics)

    logger.info(
        f"Mining complete: {len(result['rules'])} rules with avg support={result['statistics'].get('average_support', 0):.3f}, "
        f"avg confidence={result['statistics'].get('average_confidence', 0):.3f}")
    return result


def _apply_post_filters(result, autoencoder, min_confidence, min_support, quality_metrics):
    """Apply post-filters and recalculate statistics if rules were filtered."""
    rules = result['rules']
    filtered = [r for r in rules
                if (min_confidence is None or r.get('confidence', 1.0) >= min_confidence)
                and (min_support is None or r.get('support', 1.0) >= min_support)]

    if len(filtered) == len(rules):
        return result

    logger.info(f"Post-filtering: {len(rules)} -> {len(filtered)} rules")

    if not filtered:
        logger.info("No rules remaining after post-filtering. Consider tuning the similarity and frequency thresholds.")
        return {'rules': [], 'statistics': {}}

    transaction_array = autoencoder.input_vectors.to_numpy(copy=True)
    coverage = np.zeros(len(transaction_array), dtype=bool)
    for rule in filtered:
        indices = [autoencoder.feature_values.index(f"{a['feature']}__{a['value']}") for a in rule['antecedents']]
        coverage |= np.all(transaction_array[:, indices] == 1, axis=1)

    metrics = quality_metrics if quality_metrics else DEFAULT_RULE_METRICS.copy()
    return {'rules': filtered,
            'statistics': _calculate_aggregate_stats(filtered, coverage, len(transaction_array), metrics)}


def _generate_rules_core(autoencoder, features_of_interest, gates,
                         max_antecedents, target_classes, quality_metrics, num_workers,
                         use_pairwise_support=True):
    if quality_metrics is None:
        quality_metrics = DEFAULT_RULE_METRICS.copy()
    else:
        invalid_metrics = [m for m in quality_metrics if m not in AVAILABLE_METRICS]
        if invalid_metrics:
            logger.error(f"Invalid quality metrics: {invalid_metrics}. Available: {AVAILABLE_METRICS}")
            return {'rules': [], 'statistics': {}}

    min_frequency = gates.get('rule_frequency', 0.0)
    min_strength = gates.get('rule_strength', None)

    rules_with_indices = []
    input_vector_size = autoencoder.encoder[0].in_features

    # No limit: antecedents can hold at most one value per feature
    if max_antecedents is None:
        max_antecedents = len(autoencoder.feature_value_indices)

    significant_features, insignificant_feature_values = extract_significant_features_and_ignored_indices(
        features_of_interest, autoencoder)

    feature_value_indices = autoencoder.feature_value_indices
    unmarked_features = _initialize_input_vectors(input_vector_size, feature_value_indices)

    index_to_feature_range = {}
    for cat in feature_value_indices:
        for idx in range(cat['start'], cat['end']):
            index_to_feature_range[idx] = (cat['start'], cat['end'])

    significant_consequents, insignificant_consequent_values = extract_significant_features_and_ignored_indices(
        target_classes, autoencoder)
    significant_consequent_indices = [
        index
        for feature in significant_consequents
        for index in range(feature['start'], feature['end'])
        if index not in insignificant_consequent_values
    ]

    fvi_ranges = [range(cat['start'], cat['end']) for cat in feature_value_indices]

    transaction_array = autoencoder.input_vectors.to_numpy(copy=True)
    num_transactions = len(transaction_array)

    ignored = set(int(idx) for idx in np.asarray(insignificant_feature_values, dtype=int).ravel())
    significant_feature_values = [
        idx
        for feature in significant_features
        for idx in range(feature['start'], feature['end'])
        if idx not in ignored
    ]

    def _forward(antecedent_lists):
        test_vectors = np.tile(unmarked_features, (len(antecedent_lists), 1))
        for row, antecedents in enumerate(antecedent_lists):
            for idx in antecedents:
                start, end = index_to_feature_range[idx]
                test_vectors[row, start:end] = 0
                test_vectors[row, idx] = 1
        batch = torch.tensor(test_vectors, dtype=torch.float32).to(next(autoencoder.parameters()).device)
        with torch.inference_mode():
            return autoencoder(batch, fvi_ranges).cpu().numpy()

    def _emit_rules(antecedents, implication_probabilities):
        antecedent_ranges = set(index_to_feature_range[idx] for idx in antecedents)
        for consequent_idx in significant_consequent_indices:
            if index_to_feature_range[consequent_idx] in antecedent_ranges:
                continue
            if min_strength is not None and implication_probabilities[consequent_idx] < min_strength:
                continue
            rules_with_indices.append({
                'antecedent_indices': sorted(int(idx) for idx in antecedents),
                'consequent_index': int(consequent_idx)
            })

    # Frequency of a feature value is the Autoencoder's own implication probability of that
    # value when it is marked in the input
    frequent_feature_values = []
    single_antecedent_probs = []
    feature_value_frequencies = np.zeros(input_vector_size)
    if significant_feature_values:
        for idx, implication_probabilities in zip(
                significant_feature_values, _forward([[idx] for idx in significant_feature_values])):
            feature_value_frequencies[idx] = implication_probabilities[idx]
            if implication_probabilities[idx] > min_frequency:
                frequent_feature_values.append(idx)
                single_antecedent_probs.append(implication_probabilities)

    if frequent_feature_values:
        # Implication probabilities per marked feature value, in log space for the
        # frequency estimation of longer antecedents
        log_frequencies = np.log(np.maximum(feature_value_frequencies, 1e-12))
        log_implication_probs = {}
        for idx, implication_probabilities in zip(frequent_feature_values, single_antecedent_probs):
            _emit_rules((idx,), implication_probabilities)
            log_implication_probs[idx] = np.log(np.maximum(implication_probabilities, 1e-12))

        # Fixed order (descending frequency): every antecedent is built exactly once, by
        # extending it only with feature values that come later in this order
        frequent_feature_values.sort(key=lambda idx: -feature_value_frequencies[idx])
        feature_value_rank = {idx: pos for pos, idx in enumerate(frequent_feature_values)}

        # Antecedents are grown from the retained feature values only: an antecedent reaches the
        # Autoencoder only if its estimated frequency passes the gate, and only antecedents that
        # passed are grown further. Estimated frequency: geomean over ordered pairs of P(b|a)·P(a),
        # both being the Autoencoder's implication probabilities when a is marked in the input.
        # With use_pairwise_support=False the estimate is the minimum single feature value frequency
        # instead (state holds that minimum).
        antecedent_combinations = [
            ((idx,), 0.0 if use_pairwise_support else float(feature_value_frequencies[idx]))
            for idx in frequent_feature_values
        ]

        for r in range(2, max_antecedents + 1):
            n_pairs = r * (r - 1)
            extended_combinations = []
            for antecedents, state in antecedent_combinations:
                antecedent_ranges = set(index_to_feature_range[idx] for idx in antecedents)
                for new_antecedent in frequent_feature_values[feature_value_rank[antecedents[-1]] + 1:]:
                    if index_to_feature_range[new_antecedent] in antecedent_ranges:
                        continue
                    if use_pairwise_support:
                        new_state = state + sum(
                            log_implication_probs[idx][new_antecedent] + log_frequencies[idx]
                            + log_implication_probs[new_antecedent][idx] + log_frequencies[new_antecedent]
                            for idx in antecedents
                        )
                        frequency_estimate = np.exp(new_state / n_pairs)
                    else:
                        new_state = min(state, float(feature_value_frequencies[new_antecedent]))
                        frequency_estimate = new_state
                    if frequency_estimate <= min_frequency:
                        continue
                    extended_combinations.append((antecedents + (new_antecedent,), new_state))

            if not extended_combinations:
                break

            implications_batch = _forward([antecedents for antecedents, _ in extended_combinations])
            for (antecedents, _), implication_probabilities in zip(extended_combinations, implications_batch):
                _emit_rules(antecedents, implication_probabilities)
            antecedent_combinations = extended_combinations

    if len(rules_with_indices) == 0:
        logger.info("No rules found.")
        return {'rules': [], 'statistics': {}}

    all_metrics = calculate_rule_metrics(
        rules_with_indices, transaction_array, quality_metrics, num_workers=num_workers
    )

    final_rules = []
    dataset_coverage = np.zeros(num_transactions, dtype=bool)

    for rule_idx, metrics in zip(rules_with_indices, all_metrics):
        ant_indices = rule_idx['antecedent_indices']
        cons_index = rule_idx['consequent_index']

        antecedent_mask = metrics.pop('_antecedent_mask')
        dataset_coverage |= antecedent_mask

        antecedents = [
            {'feature': autoencoder.feature_values[idx].split('__', 1)[0],
             'value': autoencoder.feature_values[idx].split('__', 1)[1]}
            for idx in ant_indices
        ]
        consequent = {
            'feature': autoencoder.feature_values[cons_index].split('__', 1)[0],
            'value': autoencoder.feature_values[cons_index].split('__', 1)[1]
        }

        rule = {'antecedents': antecedents, 'consequent': consequent}
        rule.update(metrics)
        final_rules.append(rule)

    stats = _calculate_aggregate_stats(final_rules, dataset_coverage, num_transactions, quality_metrics)
    return {'rules': final_rules, 'statistics': stats}


def extract_significant_features_and_ignored_indices(features_of_interest, autoencoder):
    feature_value_indices = autoencoder.feature_value_indices
    feature_values = autoencoder.feature_values

    if not (features_of_interest and type(features_of_interest) == list and len(features_of_interest) > 0):
        return feature_value_indices, []

    value_constraints = defaultdict(set)
    interest_features = set()

    for f in features_of_interest:
        if isinstance(f, str):
            interest_features.add(f)
        elif isinstance(f, dict):
            for k, v in f.items():
                interest_features.add(k)
                value_constraints[k].add(v)

    significant_features = [f for f in feature_value_indices if f['feature'] in interest_features]

    values_to_ignore = [
        i for f in feature_value_indices if f['feature'] in value_constraints
        for i in range(f['start'], f['end'])
        if feature_values[i].split('__', 1)[-1] not in value_constraints[f['feature']]
    ]

    return significant_features, values_to_ignore


def _initialize_input_vectors(input_vector_size, categories):
    vector_with_unmarked_features = np.zeros(input_vector_size)
    for category in categories:
        vector_with_unmarked_features[category['start']:category['end']] = 1 / (
                category['end'] - category['start'])
    return vector_with_unmarked_features


def _calculate_aggregate_stats(rules, dataset_coverage, num_transactions, quality_metrics):
    if not rules:
        return {}

    stats = {'rule_count': len(rules)}

    for metric in quality_metrics:
        values = [rule[metric] for rule in rules if metric in rule]
        if values:
            stats[f'average_{metric}'] = float(round(np.mean(values), 3))

    if 'rule_coverage' in rules[0]:
        coverage_values = [rule['rule_coverage'] for rule in rules]
        stats['average_coverage'] = float(round(np.mean(coverage_values), 3))

    stats['data_coverage'] = float(round(np.sum(dataset_coverage) / num_transactions, 3))

    return stats