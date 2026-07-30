# Adapted from https://github.com/rahul-sharmaa/Performance-Analysis-of-SI-based-Algorithms

def define_lb_and_ub(attributes, data):
    lb, ub = [], []
    desc = data.describe()
    for i in range(len(attributes)):
        lb.append(desc.iloc[3, i])
        ub.append(desc.iloc[7, i])
    return lb, ub