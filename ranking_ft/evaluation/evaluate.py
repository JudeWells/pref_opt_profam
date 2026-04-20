"""Evaluation utilities for fitness prediction."""

import numpy as np
from scipy.stats import spearmanr


def compute_spearman(predicted_scores, ground_truth_fitness):
    """Compute Spearman rank correlation.

    Args:
        predicted_scores: numpy array of model scores.
        ground_truth_fitness: numpy array of DMS fitness values.

    Returns:
        Spearman correlation coefficient (float).
    """
    corr, pvalue = spearmanr(predicted_scores, ground_truth_fitness)
    return corr
