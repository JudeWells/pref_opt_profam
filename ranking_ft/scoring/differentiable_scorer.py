"""Differentiable log-likelihood scoring for ProFam fine-tuning.

Adapts ProFam's _score_seqs_kv_cache to retain gradient flow through the
variant forward pass, enabling backprop through the Bradley-Terry ranking loss.
"""

import random
from typing import List, Optional

import numpy as np
import torch

from src.models.utils import InputAwareDynamicCache, log_likelihood_from_outputs


def build_prompt_ids(
    tokenized_conditioning_sequences: List[List[int]],
    sep_token_id: int,
    start_tokens: Optional[List[int]] = None,
    max_context_tokens: int = 8192,
    n_sequences: Optional[int] = None,
    weights: Optional[np.ndarray] = None,
    rng: Optional[np.random.Generator] = None,
):
    """Build a prompt from conditioning (MSA) sequences.

    Follows the same pattern as score_sequences.py: start_tokens + seq1 + [SEP] + seq2 + ...

    Args:
        tokenized_conditioning_sequences: List of token ID lists for each MSA sequence.
        sep_token_id: The [SEP] token ID.
        start_tokens: Typically [47, 63] for [start-of-document] + [RAW].
        max_context_tokens: Max tokens available for the prompt.
        n_sequences: Number of conditioning sequences to sample. If None, use as many as fit.
        weights: Sampling weights for conditioning sequences (e.g. diversity weights).
        rng: Numpy random generator for reproducible sampling.

    Returns:
        List of token IDs for the prompt.
    """
    if start_tokens is None:
        start_tokens = [47, 63]
    if rng is None:
        rng = np.random.default_rng(42)

    total_seqs = len(tokenized_conditioning_sequences)
    if total_seqs == 0:
        return list(start_tokens)

    seq_lengths = [len(s) for s in tokenized_conditioning_sequences]

    # Determine how many sequences to sample
    if n_sequences is None:
        # Fit as many as possible
        n_sequences = total_seqs

    n_sequences = min(n_sequences, total_seqs)

    # Sample indices
    p = None
    if weights is not None:
        w = np.asarray(weights, dtype=np.float64)
        w = np.clip(w, 0.0, None)
        s = float(w.sum())
        if s > 0:
            p = w / s

    idxs = rng.choice(
        np.arange(total_seqs), size=min(n_sequences, total_seqs), replace=False, p=p
    ).tolist()

    # Trim to fit within max_context_tokens
    prompt_ids = list(start_tokens)
    for i, idx in enumerate(idxs):
        tokens_to_add = tokenized_conditioning_sequences[idx]
        # Check if adding this sequence would exceed the budget
        # +1 for the [SEP] token between sequences
        extra = len(tokens_to_add) + (1 if i < len(idxs) - 1 else 0)
        if len(prompt_ids) + extra > max_context_tokens:
            break
        prompt_ids.extend(tokens_to_add)
        if i < len(idxs) - 1:
            prompt_ids.append(sep_token_id)

    return prompt_ids


def cache_context(model, prompt_ids, device):
    """Compute and cache KV states for the MSA conditioning context.

    This is done without gradients — the context is frozen during fine-tuning.

    Args:
        model: The LlamaLitModule (or its .model attribute).
        prompt_ids: List of token IDs for the MSA prompt.
        device: torch device.

    Returns:
        past_key_values from the model's forward pass.
    """
    input_ids = torch.tensor(prompt_ids, dtype=torch.long, device=device).unsqueeze(0)
    with torch.no_grad():
        outputs = model.model(input_ids=input_ids, use_cache=True)
    return outputs.past_key_values


def score_variants_differentiable(
    model,
    past_key_values,
    completion_ids,
    sub_batch_size: int = 4,
):
    """Score variant sequences with gradient flow for fine-tuning.

    Args:
        model: The LlamaLitModule with .model and .tokenizer attributes.
        past_key_values: Cached KV states from the conditioning context (frozen).
        completion_ids: (1, N, L) tensor of tokenized variant sequences.
        sub_batch_size: Number of variants per forward pass (for memory).

    Returns:
        scores: (N,) tensor of mean log-likelihoods with gradients attached.
    """
    pad_token_id = model.tokenizer.pad_token_id
    N = completion_ids.shape[1]
    L = completion_ids.shape[2]
    all_scores = []

    for batch_start in range(0, N, sub_batch_size):
        batch_end = min(batch_start + sub_batch_size, N)
        # (sub_B, L)
        this_ids = completion_ids[0, batch_start:batch_end]
        actual_bs = this_ids.shape[0]

        # Trim trailing padding for efficiency
        mask = this_ids != pad_token_id
        indices = torch.arange(L, device=this_ids.device).expand(actual_bs, -1)
        indices = torch.where(mask, indices, torch.zeros_like(indices))
        max_len = indices.max().item() + 1
        this_ids = this_ids[:, :max_len]

        # Expand the frozen KV cache for this sub-batch
        cache = InputAwareDynamicCache.from_legacy_cache(past_key_values)
        cache.batch_repeat_interleave(actual_bs)

        # Forward pass WITH gradients
        outputs = model.model(
            input_ids=this_ids,
            past_key_values=cache,
            use_cache=False,
        )

        # Compute log-likelihoods (differentiable)
        labels = torch.where(
            this_ids == pad_token_id, -100, this_ids.clone()
        )
        log_ll = log_likelihood_from_outputs(outputs, labels, start_ix=0)

        # Mask padding and compute mean per sequence
        shift_labels = labels[..., 1:].to(log_ll.device)
        mask = shift_labels != -100
        denom = mask.sum(dim=-1).clamp(min=1)
        ll_mean = (log_ll * mask).sum(dim=-1) / denom
        all_scores.append(ll_mean)

    return torch.cat(all_scores)  # (N,) with gradient graph


@torch.no_grad()
def score_variants_no_grad(
    model,
    past_key_values,
    completion_ids,
    batch_size: int = 8,
):
    """Score variant sequences without gradients (for evaluation).

    Same as score_variants_differentiable but faster and uses less memory.
    """
    pad_token_id = model.tokenizer.pad_token_id
    N = completion_ids.shape[1]
    L = completion_ids.shape[2]
    all_scores = []

    for batch_start in range(0, N, batch_size):
        batch_end = min(batch_start + batch_size, N)
        this_ids = completion_ids[0, batch_start:batch_end]
        actual_bs = this_ids.shape[0]

        # Trim trailing padding
        mask = this_ids != pad_token_id
        indices = torch.arange(L, device=this_ids.device).expand(actual_bs, -1)
        indices = torch.where(mask, indices, torch.zeros_like(indices))
        max_len = indices.max().item() + 1
        this_ids = this_ids[:, :max_len]

        cache = InputAwareDynamicCache.from_legacy_cache(past_key_values)
        cache.batch_repeat_interleave(actual_bs)

        outputs = model.model(
            input_ids=this_ids,
            past_key_values=cache,
            use_cache=False,
        )

        labels = torch.where(
            this_ids == pad_token_id, -100, this_ids.clone()
        )
        log_ll = log_likelihood_from_outputs(outputs, labels, start_ix=0)

        shift_labels = labels[..., 1:].to(log_ll.device)
        mask = shift_labels != -100
        denom = mask.sum(dim=-1).clamp(min=1)
        ll_mean = (log_ll * mask).sum(dim=-1) / denom
        all_scores.append(ll_mean)

    return torch.cat(all_scores).cpu().float().numpy()
