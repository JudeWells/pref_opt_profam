import numpy as np


def create_splits(n_total, n_train, n_val=128, n_test=2000, seed=42):
    """Create deterministic train/val/test index splits.

    Args:
        n_total: Total number of variants in the dataset.
        n_train: Number of training sequences.
        n_val: Number of validation sequences (default 128).
        n_test: Max number of test sequences (default 2000).
        seed: Random seed for reproducibility.

    Returns:
        Tuple of (train_idx, val_idx, test_idx) numpy arrays.
    """
    rng = np.random.RandomState(seed)
    indices = rng.permutation(n_total)
    train_idx = indices[:n_train]
    val_idx = indices[n_train : n_train + n_val]
    remaining = indices[n_train + n_val :]
    test_idx = remaining[:n_test]
    return train_idx, val_idx, test_idx
