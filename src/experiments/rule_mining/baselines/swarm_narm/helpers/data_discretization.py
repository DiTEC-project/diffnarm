# Adapted from https://github.com/rahul-sharmaa/Performance-Analysis-of-SI-based-Algorithms

import numpy as np
import pandas as pd


def discretize_data(data, att):
    data_dict = find_intervals(data, att)
    df_list = []
    att_new = []
    for a in att:
        att_new.append(a + " value")
        att_new.append(a + " interval")
        att_new.append(a + " id")

    for ind in range(0, int(data.iloc[:, 0].count())):
        row = []
        for d_en, d in enumerate(data):
            param = data.iloc[ind, d_en]
            for e in data_dict[d]:
                if e[1][0] <= param < e[1][1]:
                    row.append(round(param, 4))
                    row.append(e[1])
                    row.append(e[0])
                    break
            else:
                row.append(round(param, 4))
                row.append((None, None))
                row.append(0)
        df_list.append(row)

    df1 = pd.DataFrame(df_list, columns=att_new)
    a = df1.columns.str.split(' ', expand=True).values
    df1.columns = pd.MultiIndex.from_tuples([x for x in a])
    return df1


def find_intervals(data, att):
    data_dict = {}
    data_np = data.to_numpy()
    for c, a in enumerate(att):
        count = 3
        col = data_np[:, c].astype(float)
        maxim = float(np.nanmax(col))
        minim = round(float(np.nanmin(col)), 4)
        inter = round((maxim - minim) / count, 4)
        if inter == 0:
            data_dict[a] = [(1, (minim, maxim + 1e-6))]
            continue
        c1 = 1
        intervals = []
        cur = minim
        for i in range(1, int(count) + 1):
            new_min = round(cur + inter, 4)
            try:
                counter = int(((col >= cur) & (col <= new_min)).sum())
            except Exception:
                counter = 0
            if counter > 0:
                intervals.append((c1, (cur, new_min)))
                c1 += 1
            cur = round(new_min + 0.0001, 4)
        if not intervals:
            intervals = [(1, (minim, maxim + 1e-6))]
        data_dict[a] = intervals
    return data_dict


# alias used by bat_algorithm.py
discretize = discretize_data