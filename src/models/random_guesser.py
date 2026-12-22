import numpy as np


def random_guess(n, rate=0.01, seed=42):
    
    rng = np.random.default_rng(seed)
    return (rng.random(n) < rate).astype(int)
