import torch
import torch.nn.functional as F


def bradley_terry_loss(scores, fitness_values):
    """Bradley-Terry pairwise ranking loss.

    Args:
        scores: (B,) differentiable log-likelihood scores from the model
        fitness_values: (B,) ground-truth DMS fitness values

    Returns:
        Scalar loss tensor with gradients.
    """
    B = scores.shape[0]
    # Pairwise score differences: (B, B)
    score_diffs = scores.unsqueeze(1) - scores.unsqueeze(0)
    # Ground-truth pairwise labels: 1 if y_i > y_j
    targets = (fitness_values.unsqueeze(1) > fitness_values.unsqueeze(0)).float()
    # Exclude self-comparisons
    mask = 1.0 - torch.eye(B, device=scores.device)
    # BCE on pairwise comparisons
    loss = F.binary_cross_entropy_with_logits(score_diffs, targets, reduction="none")
    return 0.5 * (loss * mask).sum() / mask.sum()
