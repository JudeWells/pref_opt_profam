#!/usr/bin/env python
"""Run zero-shot ProFam scoring on ProteinGym datasets."""

import argparse
import json
import os
import sys

import numpy as np
import torch
import yaml

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)
sys.path.insert(0, os.path.join(PROJECT_ROOT, "profam_batched"))

from ranking_ft.data.proteingym_dataset import find_msa_for_dataset, load_proteingym_csv
from ranking_ft.scoring.differentiable_scorer import (
    build_prompt_ids,
    cache_context,
    score_variants_no_grad,
)
from ranking_ft.evaluation.evaluate import compute_spearman
from scripts.run_finetune import load_model, tokenize_msa, compute_diversity_weights


def main():
    parser = argparse.ArgumentParser(description="Zero-shot ProFam scoring on ProteinGym")
    parser.add_argument("--dataset", type=str, default=None, help="Single dataset name (if not set, runs all from config)")
    parser.add_argument("--config", type=str, default="configs/finetune.yaml")
    parser.add_argument("--output_dir", type=str, default="outputs/zero_shot")
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--attn_implementation", type=str, default=None)
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    device = args.device or cfg.get("device", "cuda")
    attn_impl = args.attn_implementation or cfg.get("attn_implementation", "sdpa")
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

    datasets = [args.dataset] if args.dataset else cfg["datasets"]

    # Load model once
    ckpt_dir = os.path.join(project_root, cfg["checkpoint_dir"])
    print(f"Loading model from {ckpt_dir}...")
    model = load_model(ckpt_dir, attn_implementation=attn_impl, device=device, dtype=cfg.get("dtype", "bfloat16"))
    model.eval()

    results = []
    for dataset_name in datasets:
        print(f"\n{'='*60}")
        print(f"Dataset: {dataset_name}")

        csv_path = os.path.join(project_root, cfg["proteingym_dir"], f"{dataset_name}.csv")
        msa_path = find_msa_for_dataset(dataset_name, os.path.join(project_root, cfg["msa_dir"]))

        if not os.path.exists(csv_path):
            print(f"  SKIP: CSV not found: {csv_path}")
            continue
        if msa_path is None:
            print(f"  SKIP: MSA not found")
            continue

        sequences, fitness_values, _ = load_proteingym_csv(csv_path)
        print(f"  {len(sequences)} variants loaded")

        tokenized_msa = tokenize_msa(model, msa_path)
        print(f"  {len(tokenized_msa)} conditioning sequences")

        diversity_weights = compute_diversity_weights(msa_path)

        prompt_ids = build_prompt_ids(
            tokenized_msa,
            sep_token_id=model.tokenizer.sep_token_id,
            start_tokens=cfg.get("start_tokens", [47, 63]),
            max_context_tokens=cfg.get("max_context_tokens", 8000),
            weights=diversity_weights,
        )
        past_kv = cache_context(model, prompt_ids, device)

        comp_tok = model.tokenizer.encode_completions(
            sequences,
            bos_token=model.tokenizer.sep_token,
            eos_token=model.tokenizer.sep_token,
        )
        completion_ids = (
            torch.as_tensor(comp_tok["input_ids"], dtype=torch.long)
            .unsqueeze(0)
            .to(device)
        )

        scores = score_variants_no_grad(
            model, past_kv, completion_ids,
            batch_size=cfg.get("eval_batch_size", 8),
        )
        spearman = compute_spearman(scores, fitness_values)
        print(f"  Spearman correlation: {spearman:.4f}")

        results.append({
            "dataset": dataset_name,
            "n_variants": len(sequences),
            "n_msa_sequences": len(tokenized_msa),
            "spearman": float(spearman),
        })

    # Save results
    os.makedirs(args.output_dir, exist_ok=True)
    results_path = os.path.join(args.output_dir, "zero_shot_results.json")
    with open(results_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to {results_path}")

    # Print summary table
    print(f"\n{'Dataset':<45} {'Spearman':>10}")
    print("-" * 56)
    for r in results:
        print(f"{r['dataset']:<45} {r['spearman']:>10.4f}")
    mean_spearman = np.mean([r["spearman"] for r in results])
    print("-" * 56)
    print(f"{'Mean':<45} {mean_spearman:>10.4f}")


if __name__ == "__main__":
    main()
