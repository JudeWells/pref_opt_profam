#!/usr/bin/env python
"""Run full experiment sweep: all datasets x n_train values x seeds."""

import argparse
import json
import os
import subprocess
import sys

import pandas as pd
import yaml


def main():
    parser = argparse.ArgumentParser(description="Run full fine-tuning experiment sweep")
    parser.add_argument("--config", type=str, default="configs/finetune.yaml")
    parser.add_argument("--output_dir", type=str, default="outputs")
    parser.add_argument("--datasets", nargs="+", default=None, help="Override dataset list")
    parser.add_argument("--n_train_values", nargs="+", type=int, default=None)
    parser.add_argument("--seeds", nargs="+", type=int, default=None)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--dry_run", action="store_true", help="Print commands without running")
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    datasets = args.datasets or cfg["datasets"]
    n_train_values = args.n_train_values or cfg["n_train_values"]
    seeds = args.seeds or cfg["seeds"]

    script_dir = os.path.dirname(os.path.abspath(__file__))
    finetune_script = os.path.join(script_dir, "run_finetune.py")

    total_runs = len(datasets) * len(n_train_values) * len(seeds)
    print(f"Experiment sweep: {len(datasets)} datasets x {len(n_train_values)} n_train x {len(seeds)} seeds = {total_runs} runs")

    run_count = 0
    for dataset in datasets:
        for n_train in n_train_values:
            for seed in seeds:
                run_count += 1
                result_dir = os.path.join(
                    args.output_dir, dataset, f"n{n_train}_seed{seed}"
                )
                result_file = os.path.join(result_dir, "results.json")

                # Skip if already completed
                if os.path.exists(result_file):
                    print(f"[{run_count}/{total_runs}] SKIP (exists): {dataset} n={n_train} seed={seed}")
                    continue

                cmd = [
                    sys.executable, finetune_script,
                    "--dataset", dataset,
                    "--config", args.config,
                    "--n_train", str(n_train),
                    "--seed", str(seed),
                    "--output_dir", args.output_dir,
                ]
                if args.device:
                    cmd.extend(["--device", args.device])

                print(f"\n[{run_count}/{total_runs}] {dataset} n={n_train} seed={seed}")

                if args.dry_run:
                    print(f"  CMD: {' '.join(cmd)}")
                    continue

                try:
                    subprocess.run(cmd, check=True)
                except subprocess.CalledProcessError as e:
                    print(f"  FAILED: {e}")
                    continue

    # Aggregate results
    if not args.dry_run:
        aggregate_results(args.output_dir, datasets, n_train_values, seeds)


def aggregate_results(output_dir, datasets, n_train_values, seeds):
    """Collect all results into a summary CSV and print table."""
    rows = []
    for dataset in datasets:
        for n_train in n_train_values:
            spearmans_zs = []
            spearmans_ft = []
            for seed in seeds:
                result_file = os.path.join(
                    output_dir, dataset, f"n{n_train}_seed{seed}", "results.json"
                )
                if os.path.exists(result_file):
                    with open(result_file) as f:
                        r = json.load(f)
                    spearmans_zs.append(r["zero_shot_spearman"])
                    spearmans_ft.append(r["finetuned_spearman"])

            if spearmans_ft:
                import numpy as np
                rows.append({
                    "dataset": dataset,
                    "n_train": n_train,
                    "zero_shot_mean": np.mean(spearmans_zs),
                    "zero_shot_std": np.std(spearmans_zs),
                    "finetuned_mean": np.mean(spearmans_ft),
                    "finetuned_std": np.std(spearmans_ft),
                    "improvement": np.mean(spearmans_ft) - np.mean(spearmans_zs),
                    "n_seeds": len(spearmans_ft),
                })

    if rows:
        df = pd.DataFrame(rows)
        summary_path = os.path.join(output_dir, "experiment_summary.csv")
        df.to_csv(summary_path, index=False)
        print(f"\n{'='*80}")
        print("EXPERIMENT SUMMARY")
        print(f"{'='*80}")
        print(df.to_string(index=False, float_format="%.4f"))
        print(f"\nSaved to {summary_path}")


if __name__ == "__main__":
    main()
