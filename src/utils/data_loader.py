import os
import pandas as pd

DATA_DIR = os.path.join(os.path.dirname(__file__), '..', '..', 'data')

ALL_DATASETS = [
    'adult',
    'breast_cancer',
    'chronic_kidney_disease',
    'german_credit',
    'heart_disease',
    'ionosphere',
    'magic_gamma_telescope',
    'room_occupancy',
    'yeast',
]


def load_datasets(names=None):
    names = names or ALL_DATASETS
    return {name: pd.read_csv(os.path.join(DATA_DIR, f'{name}.csv')) for name in names}
