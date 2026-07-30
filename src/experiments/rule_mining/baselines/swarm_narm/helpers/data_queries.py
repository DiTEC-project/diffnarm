# Adapted from https://github.com/rahul-sharmaa/Performance-Analysis-of-SI-based-Algorithms

import numpy as np


# removed string operations in the original code to make it run faster
def query_records_range(antecedent, consequent, data_np, col_to_idx):
    n = len(data_np)

    def _mask(terms):
        m = np.ones(n, dtype=bool)
        for col_name, lb, ub in terms:
            col = data_np[:, col_to_idx[col_name]]
            m &= (col >= lb) & (col <= ub)
        return m

    ant_mask = _mask(antecedent) if antecedent else np.ones(n, dtype=bool)
    cons_mask = _mask(consequent) if consequent else np.ones(n, dtype=bool)
    ant_count = int(ant_mask.sum())
    cons_count = int(cons_mask.sum())

    if antecedent and consequent:
        both = int((ant_mask & cons_mask).sum())
    elif antecedent:
        both = ant_count
    else:
        both = cons_count

    return ant_count, cons_count, both, n


# removed string operations in the original code to make it run faster
def query_records_id(antecedent, consequent, id_arrays):
    n = len(next(iter(id_arrays.values())))

    def _mask(terms):
        m = np.ones(n, dtype=bool)
        for col_name, interval_id in terms:
            m &= (id_arrays[col_name] == interval_id)
        return m

    ant_mask = _mask(antecedent) if antecedent else np.ones(n, dtype=bool)
    cons_mask = _mask(consequent) if consequent else np.ones(n, dtype=bool)
    ant_count = int(ant_mask.sum())
    cons_count = int(cons_mask.sum())

    if antecedent and consequent:
        both = int((ant_mask & cons_mask).sum())
    elif antecedent:
        both = ant_count
    else:
        both = cons_count

    return ant_count, cons_count, both, n


def find_antecedent_and_consequent_parts(rule, attributes, function):
    antecedent = []
    consequent = []
    for counter, r in enumerate(rule):
        antecedent, consequent = function(rule, r, attributes, counter, antecedent, consequent)
    return antecedent, consequent


def antecedent_consequent_mob_arm(rule, r, attributes, counter, antecedent, consequent):
    if r != 0 and counter > 0:
        if rule[0] > counter:
            antecedent.append((attributes[counter - 1], r))
        else:
            consequent.append((attributes[counter - 1], r))
    return antecedent, consequent


def antecedent_consequent_mocanar(_, r, attributes, counter, antecedent, consequent):
    if r[0] == 1:
        antecedent.append((attributes[counter], r[1], r[2]))
    if r[0] == 2:
        consequent.append((attributes[counter], r[1], r[2]))
    return antecedent, consequent


def antecedent_consequent_aco_r(_, r, attributes, counter, antecedent, consequent):
    if 0.0 <= r[0] <= 0.33:
        antecedent.append((attributes[counter], r[1] - r[2], r[1] + r[2]))
    if 0.34 <= r[0] <= 0.66:
        consequent.append((attributes[counter], r[1] - r[2], r[1] + r[2]))
    return antecedent, consequent


def antecedent_consequent_mopar(_, r, attributes, counter, antecedent, consequent):
    if 0.0 <= r[0] <= 0.33:
        antecedent.append((attributes[counter], r[1], r[2]))
    if 0.34 <= r[0] <= 0.66:
        consequent.append((attributes[counter], r[1], r[2]))
    return antecedent, consequent