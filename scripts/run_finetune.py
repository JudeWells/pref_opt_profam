#!/usr/bin/env python
"""Run ranking-based fine-tuning on a single ProteinGym dataset."""

import argparse
import json
import os
import sys

import numpy as np
import torch
import yaml

# Add project root and profam to path
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)
sys.path.insert(0, os.path.join(PROJECT_ROOT, "profam_batched"))

from ranking_ft.data.proteingym_dataset import (
    find_msa_for_dataset,
    load_proteingym_csv,
    prepare_dataset_splits,
)
from ranking_ft.scoring.differentiable_scorer import (
    build_prompt_ids,
    cache_context,
    score_variants_no_grad,
)
from ranking_ft.training.trainer import RankingFinetuner
from ranking_ft.evaluation.evaluate import compute_spearman

# ProFam imports (from profam_batched package)
from src.models.llama import LlamaLitModule
from src.sequence.fasta import read_fasta
from src.data.msa_subsampling import compute_homology_sequence_weights_with_cache


def load_model(checkpoint_dir, attn_implementation="sdpa", device="cuda", dtype="bfloat16"):
    """Load ProFam model from checkpoint."""
    ckpt_path = os.path.join(checkpoint_dir, "checkpoints/last.ckpt")
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(f"Checkpoint not found at {ckpt_path}")

    ckpt_blob = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    hyper_params = ckpt_blob.get("hyper_parameters", {})
    cfg_obj = hyper_params.get("config", None)
    if cfg_obj is None:
        raise RuntimeError("Could not find 'config' in checkpoint hyper_parameters")

    setattr(cfg_obj, "attn_implementation", attn_implementation)
    setattr(cfg_obj, "_attn_implementation", attn_implementation)

    model = LlamaLitModule.load_from_checkpoint(
        ckpt_path, config=cfg_obj, strict=False
    )

    dtype_map = {
        "float32": torch.float32,
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
    }
    model.to(device, dtype=dtype_map[dtype])
    return model


def tokenize_msa(model, msa_path):
    """Read and tokenize conditioning MSA sequences."""
    _, seqs = read_fasta(msa_path, keep_insertions=False, to_upper=True, keep_gaps=False)
    tokenized = [
        model.tokenizer(
            seq.upper().replace("-", "").replace(".", ""),
            add_special_tokens=False,
        )["input_ids"]
        for seq in seqs
    ]
    return tokenized


def compute_diversity_weights(msa_path, theta=0.2):
    """Compute homology-based diversity weights for MSA sequences.

    Returns 1/neighbor_count weights so that redundant sequences are downweighted.
    """
    _, aligned_seqs = read_fasta(msa_path, keep_insertions=False, to_upper=True, keep_gaps=True)
    weights = compute_homology_sequence_weights_with_cache(
        msa_file=msa_path,
        sequences=aligned_seqs,
        theta=theta,
    )
    return weights


def main():
    parser = argparse.ArgumentParser(description="Fine-tune ProFam with ranking loss")
    parser.add_argument("--dataset", type=str, required=True, help="ProteinGym dataset name")
    parser.add_argument("--config", type=str, default="configs/finetune.yaml")
    parser.add_argument("--n_train", type=int, default=128)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output_dir", type=str, default="outputs")
    # Override config options
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--max_epochs", type=int, default=None)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--attn_implementation", type=str, default=None)
    args = parser.parse_args()

    # Load config
    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    # Create a simple namespace for config
    class Config:
        pass

    config = Config()
    for k, v in cfg.items():
        setattr(config, k, v)

    # Apply CLI overrides
    if args.lr is not None:
        config.lr = args.lr
    if args.max_epochs is not None:
        config.max_epochs = args.max_epochs
    if args.device is not None:
        config.device = args.device
    if args.attn_implementation is not None:
        config.attn_implementation = args.attn_implementation

    device = config.device
    dataset_name = args.dataset

    # Paths
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    csv_path = os.path.join(project_root, config.proteingym_dir, f"{dataset_name}.csv")
    msa_path = find_msa_for_dataset(
        dataset_name, os.path.join(project_root, config.msa_dir)
    )

    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"Dataset CSV not found: {csv_path}")
    if msa_path is None:
        raise FileNotFoundError(f"MSA not found for dataset: {dataset_name}")

    print(f"Dataset: {dataset_name}")
    print(f"CSV: {csv_path}")
    print(f"MSA: {msa_path}")
    print(f"n_train={args.n_train}, seed={args.seed}")

    # Load model
    ckpt_dir = os.path.join(project_root, config.checkpoint_dir)
    print(f"Loading model from {ckpt_dir}...")
    model = load_model(
        ckpt_dir,
        attn_implementation=config.attn_implementation,
        device=device,
        dtype=config.dtype,
    )

    # Prepare data splits
    train_ds, val_ds, test_ds = prepare_dataset_splits(
        csv_path, args.n_train, config.n_val, config.n_test, args.seed
    )
    print(f"Split sizes: train={len(train_ds)}, val={len(val_ds)}, test={len(test_ds)}")

    # Tokenize MSA and compute diversity weights
    print("Tokenizing MSA conditioning sequences...")
    tokenized_msa = tokenize_msa(model, msa_path)
    print(f"  {len(tokenized_msa)} conditioning sequences tokenized")

    print("Computing diversity weights...")
    diversity_weights = compute_diversity_weights(msa_path)
    print(f"  Weights computed (min={diversity_weights.min():.4f}, max={diversity_weights.max():.4f})")

    # Zero-shot evaluation (before fine-tuning)
    print("\nComputing zero-shot scores...")
    prompt_ids = build_prompt_ids(
        tokenized_msa,
        sep_token_id=model.tokenizer.sep_token_id,
        start_tokens=config.start_tokens,
        max_context_tokens=config.max_context_tokens,
        weights=diversity_weights,
    )
    past_kv = cache_context(model, prompt_ids, device)

    test_completion_ids = model.tokenizer.encode_completions(
        test_ds.sequences,
        bos_token=model.tokenizer.sep_token,
        eos_token=model.tokenizer.sep_token,
    )
    test_completion_ids = (
        torch.as_tensor(test_completion_ids["input_ids"], dtype=torch.long)
        .unsqueeze(0)
        .to(device)
    )

    zero_shot_scores = score_variants_no_grad(
        model, past_kv, test_completion_ids, batch_size=config.eval_batch_size
    )
    zero_shot_spearman = compute_spearman(zero_shot_scores, test_ds.fitness_values)
    print(f"Zero-shot Spearman: {zero_shot_spearman:.4f}")

    # Fine-tune with LR sweep
    save_dir = os.path.join(
        args.output_dir, dataset_name, f"n{args.n_train}_seed{args.seed}"
    )

    # Determine LR candidates
    lr_candidates = getattr(config, "lr_sweep", None)
    if args.lr is not None:
        lr_candidates = [args.lr]
    elif lr_candidates is None:
        lr_candidates = [config.lr]

    # Save initial model weights for reloading between LR trials
    import copy
    initial_state_dict = copy.deepcopy(model.state_dict())

    best_overall_val = -float("inf")
    best_lr = lr_candidates[0]
    best_state = None
    best_history = None

    print(f"\nLR sweep: {lr_candidates}")
    for lr in lr_candidates:
        # Reload initial weights
        model.load_state_dict(copy.deepcopy(initial_state_dict))
        config.lr = lr

        print(f"\n--- LR={lr} ---")
        finetuner = RankingFinetuner(
            model=model,
            tokenized_conditioning_sequences=tokenized_msa,
            config=config,
            weights=diversity_weights,
        )
        history = finetuner.train(train_ds, val_ds, save_dir=None)

        peak_val = max(history["val_spearman"])
        if peak_val > best_overall_val:
            best_overall_val = peak_val
            best_lr = lr
            best_state = copy.deepcopy(model.state_dict())
            best_history = history

    # Restore best model from LR sweep
    print(f"\nBest LR: {best_lr} (val Spearman: {best_overall_val:.4f})")
    model.load_state_dict(best_state)

    # Save best checkpoint
    os.makedirs(save_dir, exist_ok=True)
    torch.save(best_state, os.path.join(save_dir, "best_model.pt"))

    # Evaluate fine-tuned model on test set using the SAME frozen KV cache
    # (computed from initial weights, same as zero-shot — only decoder changed)
    print("\nEvaluating fine-tuned model on test set...")
    finetuned_scores = score_variants_no_grad(
        model, past_kv, test_completion_ids, batch_size=config.eval_batch_size
    )
    finetuned_spearman = compute_spearman(finetuned_scores, test_ds.fitness_values)
    print(f"Fine-tuned Spearman: {finetuned_spearman:.4f}")
    print(f"Improvement: {finetuned_spearman - zero_shot_spearman:+.4f}")

    # Save results
    results = {
        "dataset": dataset_name,
        "n_train": args.n_train,
        "seed": args.seed,
        "zero_shot_spearman": float(zero_shot_spearman),
        "finetuned_spearman": float(finetuned_spearman),
        "improvement": float(finetuned_spearman - zero_shot_spearman),
        "best_val_spearman": float(best_overall_val),
        "best_lr": best_lr,
        "n_epochs": len(best_history["train_loss"]),
        "config": {
            "lr_sweep": lr_candidates,
            "batch_size": config.batch_size,
            "max_epochs": config.max_epochs,
        },
    }
    results_path = os.path.join(save_dir, "results.json")
    with open(results_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to {results_path}")

    return results


if __name__ == "__main__":
    main()
