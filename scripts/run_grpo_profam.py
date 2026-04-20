#!/usr/bin/env python
"""GRPO-style fine-tuning of ProFam on ProteinGym.

Instead of Bradley-Terry ranking loss, uses PPO-clipped policy gradient
with DMS fitness scores as rewards. Adapted from ThinkingPLM GRPO implementation.

Key differences from ranking loss:
- Reward = DMS fitness score (group-normalized to advantages)
- PPO-style clipped importance ratio loss
- Per-token log-prob ratio between current and initial policy
- Optional KL regularization to prevent distribution drift
"""

import argparse
import copy
import json
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from scipy.stats import spearmanr

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)
sys.path.insert(0, os.path.join(PROJECT_ROOT, "profam_batched"))

from ranking_ft.data.proteingym_dataset import (
    find_msa_for_dataset,
    prepare_dataset_splits,
)
from ranking_ft.scoring.differentiable_scorer import (
    build_prompt_ids,
    cache_context,
    score_variants_no_grad,
)
from ranking_ft.evaluation.evaluate import compute_spearman
from scripts.run_finetune import load_model, tokenize_msa, compute_diversity_weights

from src.models.utils import InputAwareDynamicCache, log_likelihood_from_outputs


def compute_per_token_log_probs(model, past_key_values, completion_ids, sub_batch_size=4):
    """Compute per-token log-probabilities for each variant.

    Returns:
        log_probs: (N, L-1) tensor of per-token log-probs
        masks: (N, L-1) boolean mask (True = valid token)
    """
    pad_token_id = model.tokenizer.pad_token_id
    N = completion_ids.shape[1]
    L = completion_ids.shape[2]
    all_lps = []
    all_masks = []

    for batch_start in range(0, N, sub_batch_size):
        batch_end = min(batch_start + sub_batch_size, N)
        this_ids = completion_ids[0, batch_start:batch_end]  # (sub_B, L)
        actual_bs = this_ids.shape[0]

        # Trim trailing padding
        mask = this_ids != pad_token_id
        indices = torch.arange(L, device=this_ids.device).expand(actual_bs, -1)
        indices = torch.where(mask, indices, torch.zeros_like(indices))
        max_len = indices.max().item() + 1
        this_ids = this_ids[:, :max_len]

        # Expand frozen KV cache
        cache = InputAwareDynamicCache.from_legacy_cache(past_key_values)
        cache.batch_repeat_interleave(actual_bs)

        # Forward pass with gradients
        outputs = model.model(
            input_ids=this_ids,
            past_key_values=cache,
            use_cache=False,
        )

        # Per-token log-probs via cross-entropy
        logits = outputs.logits[:, :-1, :]  # (B, L-1, V)
        targets = this_ids[:, 1:]  # (B, L-1)

        log_probs = -F.cross_entropy(
            logits.reshape(-1, logits.size(-1)),
            targets.reshape(-1),
            reduction="none",
        ).reshape(targets.shape)

        # Mask for valid (non-padding) tokens
        valid_mask = targets != pad_token_id

        # Pad back to full length L-1
        if max_len - 1 < L - 1:
            pad_size = (L - 1) - (max_len - 1)
            log_probs = F.pad(log_probs, (0, pad_size), value=0.0)
            valid_mask = F.pad(valid_mask, (0, pad_size), value=False)

        all_lps.append(log_probs)
        all_masks.append(valid_mask)

    return torch.cat(all_lps), torch.cat(all_masks)


def grpo_loss(new_lps, old_lps, valid_mask, advantages, clip_ratio=0.2):
    """PPO-clipped GRPO loss.

    Args:
        new_lps: (N, L) per-token log-probs under current policy
        old_lps: (N, L) per-token log-probs under initial policy (detached)
        valid_mask: (N, L) boolean mask
        advantages: (N,) per-sequence advantages (normalized rewards)
        clip_ratio: PPO clipping epsilon

    Returns:
        loss: scalar tensor with gradients
        metrics: dict with diagnostics
    """
    log_ratio = new_lps - old_lps
    ratio = torch.exp(log_ratio)
    clipped_ratio = torch.clamp(ratio, 1.0 - clip_ratio, 1.0 + clip_ratio)

    adv = advantages.unsqueeze(1)  # (N, 1)
    surr1 = ratio * adv
    surr2 = clipped_ratio * adv
    per_token_obj = torch.min(surr1, surr2)

    num_valid = valid_mask.float().sum(dim=1).clamp(min=1)
    per_seq_obj = (per_token_obj * valid_mask.float()).sum(dim=1) / num_valid
    loss = -per_seq_obj.mean()

    with torch.no_grad():
        ratio_valid = ratio.detach()[valid_mask]
        clip_frac = (
            ((ratio_valid < 1.0 - clip_ratio) | (ratio_valid > 1.0 + clip_ratio))
            .float().mean().item()
        ) if ratio_valid.numel() > 0 else 0.0

    metrics = {
        "grpo_loss": loss.item(),
        "clip_fraction": clip_frac,
        "mean_ratio": ratio_valid.mean().item() if ratio_valid.numel() > 0 else 1.0,
        "mean_advantage": advantages.mean().item(),
    }
    return loss, metrics


def main():
    parser = argparse.ArgumentParser(description="GRPO fine-tuning of ProFam on ProteinGym")
    parser.add_argument("--dataset", type=str, required=True)
    parser.add_argument("--config", type=str, default="configs/finetune.yaml")
    parser.add_argument("--n_train", type=int, default=128)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output_dir", type=str, default="outputs_grpo")
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--clip_ratio", type=float, default=0.2)
    parser.add_argument("--max_epochs", type=int, default=50)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--sub_batch_size", type=int, default=4)
    parser.add_argument("--eval_batch_size", type=int, default=8)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--attn_implementation", type=str, default=None)
    args = parser.parse_args()

    # Load config
    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    device = args.device or cfg.get("device", "cuda")
    attn_impl = args.attn_implementation or cfg.get("attn_implementation", "sdpa")
    dataset_name = args.dataset

    # Paths
    csv_path = os.path.join(PROJECT_ROOT, cfg["proteingym_dir"], f"{dataset_name}.csv")
    msa_path = find_msa_for_dataset(dataset_name, os.path.join(PROJECT_ROOT, cfg["msa_dir"]))

    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"CSV not found: {csv_path}")
    if msa_path is None:
        raise FileNotFoundError(f"MSA not found for: {dataset_name}")

    print(f"Dataset: {dataset_name}")
    print(f"n_train={args.n_train}, seed={args.seed}, lr={args.lr}, clip={args.clip_ratio}")

    # Load model
    ckpt_dir = os.path.join(PROJECT_ROOT, cfg["checkpoint_dir"])
    print(f"Loading model from {ckpt_dir}...")
    model = load_model(ckpt_dir, attn_implementation=attn_impl, device=device, dtype=cfg.get("dtype", "bfloat16"))

    # Data splits
    train_ds, val_ds, test_ds = prepare_dataset_splits(
        csv_path, args.n_train, cfg.get("n_val", 128), cfg.get("n_test", 2000), args.seed
    )
    print(f"Split: train={len(train_ds)}, val={len(val_ds)}, test={len(test_ds)}")

    # MSA context
    print("Tokenizing MSA...")
    tokenized_msa = tokenize_msa(model, msa_path)
    diversity_weights = compute_diversity_weights(msa_path)
    prompt_ids = build_prompt_ids(
        tokenized_msa,
        sep_token_id=model.tokenizer.sep_token_id,
        start_tokens=cfg.get("start_tokens", [47, 63]),
        max_context_tokens=cfg.get("max_context_tokens", 8000),
        weights=diversity_weights,
    )

    # Compute frozen KV cache (encoder frozen, as in paper)
    print("Computing frozen KV cache...")
    frozen_model = copy.deepcopy(model)
    frozen_model.eval()
    for p in frozen_model.parameters():
        p.requires_grad = False
    frozen_kv = cache_context(frozen_model, prompt_ids, device)
    frozen_kv = tuple(tuple(t.detach().clone() for t in layer) for layer in frozen_kv)

    # Tokenize all variants
    def tokenize(sequences):
        comp = model.tokenizer.encode_completions(
            sequences,
            bos_token=model.tokenizer.sep_token,
            eos_token=model.tokenizer.sep_token,
        )
        return torch.as_tensor(comp["input_ids"], dtype=torch.long).unsqueeze(0).to(device)

    train_comp_ids = tokenize(train_ds.sequences)
    test_comp_ids = tokenize(test_ds.sequences)

    # Compute old log-probs (under initial policy, frozen)
    print("Computing initial policy log-probs...")
    model.eval()
    with torch.no_grad():
        old_lps, old_masks = compute_per_token_log_probs(
            model, frozen_kv, train_comp_ids, sub_batch_size=args.sub_batch_size
        )
    old_lps = old_lps.detach()
    old_masks = old_masks.detach()

    # Zero-shot evaluation
    print("\nZero-shot evaluation...")
    zs_scores = score_variants_no_grad(model, frozen_kv, test_comp_ids, batch_size=args.eval_batch_size)
    zs_spearman = compute_spearman(zs_scores, test_ds.fitness_values)
    print(f"Zero-shot Spearman: {zs_spearman:.4f}")

    # Delete frozen model copy
    del frozen_model
    torch.cuda.empty_cache()

    # Prepare rewards (DMS fitness scores, normalized to advantages)
    train_fitness = torch.tensor(train_ds.fitness_values, dtype=torch.float32, device=device)

    # Training
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    best_val_spearman = -float("inf")
    best_state = None
    patience_counter = 0
    initial_state = copy.deepcopy(model.state_dict())

    print(f"\nGRPO fine-tuning: lr={args.lr}, clip={args.clip_ratio}, batch={args.batch_size}")

    for epoch in range(args.max_epochs):
        model.train()
        perm = torch.randperm(len(train_ds))
        epoch_losses = []
        epoch_clip_fracs = []

        for batch_start in range(0, len(train_ds), args.batch_size):
            batch_idx = perm[batch_start : batch_start + args.batch_size]
            batch_comp_ids = train_comp_ids[:, batch_idx]
            batch_old_lps = old_lps[batch_idx]
            batch_old_masks = old_masks[batch_idx]
            batch_fitness = train_fitness[batch_idx]

            # Normalize rewards to advantages (group-relative)
            adv = (batch_fitness - batch_fitness.mean()) / (batch_fitness.std() + 1e-8)

            # Compute new per-token log-probs under current policy
            new_lps, new_masks = compute_per_token_log_probs(
                model, frozen_kv, batch_comp_ids, sub_batch_size=args.sub_batch_size
            )

            # Combined valid mask
            valid = batch_old_masks & new_masks

            # GRPO loss
            loss, metrics = grpo_loss(new_lps, batch_old_lps, valid, adv, args.clip_ratio)

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            epoch_losses.append(metrics["grpo_loss"])
            epoch_clip_fracs.append(metrics["clip_fraction"])

        mean_loss = np.mean(epoch_losses)
        mean_clip = np.mean(epoch_clip_fracs)

        # Validation
        model.eval()
        val_comp_ids = tokenize(val_ds.sequences)
        val_scores = score_variants_no_grad(model, frozen_kv, val_comp_ids, batch_size=args.eval_batch_size)
        val_spearman = compute_spearman(val_scores, val_ds.fitness_values)

        print(f"  Epoch {epoch+1}/{args.max_epochs}: loss={mean_loss:.4f}, clip={mean_clip:.3f}, val_spearman={val_spearman:.4f}")

        if val_spearman > best_val_spearman:
            best_val_spearman = val_spearman
            best_state = copy.deepcopy(model.state_dict())
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= args.patience:
                print(f"  Early stopping at epoch {epoch+1}")
                break

    # Restore best
    if best_state is not None:
        model.load_state_dict(best_state)
    else:
        model.load_state_dict(initial_state)
    model.eval()
    print(f"Best val Spearman: {best_val_spearman:.4f}")

    # Test
    print("\nEvaluating on test set...")
    ft_scores = score_variants_no_grad(model, frozen_kv, test_comp_ids, batch_size=args.eval_batch_size)
    ft_spearman = compute_spearman(ft_scores, test_ds.fitness_values)
    print(f"Fine-tuned Spearman: {ft_spearman:.4f}")
    print(f"Improvement: {ft_spearman - zs_spearman:+.4f}")

    # Save
    save_dir = os.path.join(args.output_dir, dataset_name, f"n{args.n_train}_seed{args.seed}")
    os.makedirs(save_dir, exist_ok=True)
    results = {
        "dataset": dataset_name,
        "n_train": args.n_train,
        "seed": args.seed,
        "lr": args.lr,
        "clip_ratio": args.clip_ratio,
        "method": "grpo",
        "zero_shot_spearman": float(zs_spearman),
        "finetuned_spearman": float(ft_spearman),
        "improvement": float(ft_spearman - zs_spearman),
        "best_val_spearman": float(best_val_spearman),
        "n_epochs": epoch + 1,
    }
    with open(os.path.join(save_dir, "results.json"), "w") as f:
        json.dump(results, f, indent=2)
    print(f"Results saved to {save_dir}/results.json")


if __name__ == "__main__":
    main()
