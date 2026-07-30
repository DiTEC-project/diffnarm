# Adapted from https://github.com/rahul-sharmaa/Performance-Analysis-of-SI-based-Algorithms

import math


def calculate_objectives(antecedent, consequent, contain_both, all_records,
                         consequent_attributes, all_attributes):
    """6-arg form called by all algorithm files."""
    support = _support(contain_both, all_records)
    confidence = _confidence(antecedent, contain_both)
    comprehensibility = _comprehensibility(consequent_attributes, all_attributes)
    interestingness = _interestingness(antecedent, consequent, contain_both, all_records)
    return support, confidence, comprehensibility, interestingness


def _support(records_both, all_records):
    return records_both / all_records if all_records else 0.0


def _confidence(antecedent_records, records_both):
    return records_both / antecedent_records if antecedent_records else 0.0


def _comprehensibility(consequent_attributes, all_attributes):
    if all_attributes <= 0:
        return 0.0
    return math.log(1 + consequent_attributes) / math.log(1 + all_attributes)


def _interestingness(antecedent_records, consequent_records, records_both, all_records):
    if antecedent_records == 0 or consequent_records == 0:
        return 0.0
    return ((records_both / antecedent_records) *
            (records_both / consequent_records) *
            (1 - records_both / all_records))