import json
import os

import numpy as np

_SEED_FILE = os.path.join(os.path.dirname(__file__), 'seeds.json')
BASE_SEED = 42
N_RUNS = 10


def generate_seeds(base_seed=BASE_SEED, n=N_RUNS):
    rng = np.random.RandomState(base_seed)
    return [int(x) for x in rng.randint(0, 2 ** 31, size=n)]


def get_seeds(n=N_RUNS, base_seed=BASE_SEED):
    if os.path.exists(_SEED_FILE):
        with open(_SEED_FILE) as f:
            data = json.load(f)
        if data['base_seed'] == base_seed and len(data['seeds']) >= n:
            return data['seeds'][:n]
    seeds = generate_seeds(base_seed, n)
    _save(seeds, base_seed)
    return seeds


def _save(seeds, base_seed):
    with open(_SEED_FILE, 'w') as f:
        json.dump({'base_seed': base_seed, 'seeds': seeds}, f, indent=2)


if __name__ == '__main__':
    seeds = generate_seeds()
    _save(seeds, BASE_SEED)
    print(f"Saved {len(seeds)} seeds to {_SEED_FILE}")
    print(seeds)