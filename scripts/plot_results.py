#!/usr/bin/env python
"""Generate per-assay line plots comparing fine-tuning experiments.

For each of the 8 ProteinGym assays, creates a line plot:
  x-axis: number of training samples (0 = zero-shot base model)
  y-axis: Spearman correlation
  Lines: one per experiment (e.g. PoET frozen, PoET non-frozen, ProFam)

Usage:
  python scripts/plot_results.py \
    --experiments \
      "PoET (frozen encoder):outputs_poet_ft" \
      "PoET (non-frozen):outputs_poet_nonfrozen" \
      "ProFam:outputs" \
    --output_dir plots
"""

import argparse
import json
import glob
import os
from collections import defaultdict

import numpy as np
import matplotlib.pyplot as plt


def load_results(results_dir):
    """Load all results.json files from a results directory.

    Returns dict: {(dataset, n_train): [result_dicts]}
    """
    groups = defaultdict(list)
    for f in glob.glob(os.path.join(results_dir, "*", "*", "results.json")):
        with open(f) as fh:
            r = json.load(fh)
        groups[(r["dataset"], r["n_train"])].append(r)
    return groups


def get_datasets(all_groups):
    """Get sorted list of unique dataset names across all experiments."""
    datasets = set()
    for groups in all_groups.values():
        for (ds, _) in groups.keys():
            datasets.add(ds)
    return sorted(datasets)


def main():
    parser = argparse.ArgumentParser(description="Plot fine-tuning results")
    parser.add_argument(
        "--experiments", nargs="+", required=True,
        help="Experiments as 'label:results_dir' pairs"
    )
    parser.add_argument("--output_dir", type=str, default="plots")
    parser.add_argument("--figsize", type=float, nargs=2, default=[8, 5])
    args = parser.parse_args()

    # Parse experiments
    experiments = {}
    for exp in args.experiments:
        label, results_dir = exp.split(":", 1)
        experiments[label] = results_dir

    # Load all results
    all_groups = {}
    for label, results_dir in experiments.items():
        groups = load_results(results_dir)
        if not groups:
            print(f"WARNING: No results found in {results_dir}")
            continue
        all_groups[label] = groups
        n_results = sum(len(v) for v in groups.values())
        print(f"Loaded {n_results} results for '{label}' from {results_dir}")

    if not all_groups:
        print("No results to plot.")
        return

    datasets = get_datasets(all_groups)
    os.makedirs(args.output_dir, exist_ok=True)

    # Color and style per experiment
    colors = plt.cm.tab10.colors
    styles = ["-o", "-s", "-^", "-D", "-v", "-<", "->", "-p"]

    # Per-dataset plots
    for ds in datasets:
        fig, ax = plt.subplots(1, 1, figsize=tuple(args.figsize))

        for i, (label, groups) in enumerate(all_groups.items()):
            # Collect n_train values and corresponding spearmans for this dataset
            n_vals = sorted(set(n for (d, n) in groups.keys() if d == ds))
            if not n_vals:
                continue

            # Get zero-shot value (mean across all seeds and n_train)
            zs_values = []
            for n in n_vals:
                key = (ds, n)
                if key in groups:
                    zs_values.extend([r["zero_shot_spearman"] for r in groups[key]])
            zs_mean = np.mean(zs_values) if zs_values else None

            # Build arrays: x=0 is zero-shot, then n_train values
            x_vals = [0] + n_vals
            y_means = [zs_mean] if zs_mean is not None else []
            y_stds = [0.0]  # no std for zero-shot (it's the same model)

            for n in n_vals:
                key = (ds, n)
                if key in groups:
                    ft_vals = [r["finetuned_spearman"] for r in groups[key]]
                    y_means.append(np.mean(ft_vals))
                    y_stds.append(np.std(ft_vals))
                else:
                    y_means.append(np.nan)
                    y_stds.append(0.0)

            y_means = np.array(y_means)
            y_stds = np.array(y_stds)

            style = styles[i % len(styles)]
            color = colors[i % len(colors)]
            ax.plot(x_vals, y_means, style, color=color, label=label,
                    markersize=6, linewidth=1.5)
            ax.fill_between(x_vals, y_means - y_stds, y_means + y_stds,
                            alpha=0.15, color=color)

        ax.set_xlabel("Number of training samples")
        ax.set_ylabel("Spearman correlation")
        ax.set_title(ds.replace("_", " "))
        ax.legend(fontsize=9)
        ax.grid(True, alpha=0.3)
        ax.set_xlim(left=-10)

        plot_path = os.path.join(args.output_dir, f"{ds}.png")
        fig.tight_layout()
        fig.savefig(plot_path, dpi=150)
        plt.close(fig)
        print(f"Saved {plot_path}")

    # Summary plot: mean across datasets
    fig, ax = plt.subplots(1, 1, figsize=tuple(args.figsize))

    for i, (label, groups) in enumerate(all_groups.items()):
        n_vals = sorted(set(n for (_, n) in groups.keys()))
        if not n_vals:
            continue

        # Mean zero-shot across all datasets
        all_zs = [r["zero_shot_spearman"] for rs in groups.values() for r in rs]
        zs_mean = np.mean(all_zs)

        x_vals = [0] + n_vals
        y_means = [zs_mean]
        y_stds = [0.0]

        for n in n_vals:
            # Average across datasets for this n
            ds_means = []
            for ds in datasets:
                key = (ds, n)
                if key in groups:
                    ft_vals = [r["finetuned_spearman"] for r in groups[key]]
                    ds_means.append(np.mean(ft_vals))
            if ds_means:
                y_means.append(np.mean(ds_means))
                y_stds.append(np.std(ds_means))
            else:
                y_means.append(np.nan)
                y_stds.append(0.0)

        y_means = np.array(y_means)
        y_stds = np.array(y_stds)

        style = styles[i % len(styles)]
        color = colors[i % len(colors)]
        ax.plot(x_vals, y_means, style, color=color, label=label,
                markersize=6, linewidth=1.5)
        ax.fill_between(x_vals, y_means - y_stds, y_means + y_stds,
                        alpha=0.15, color=color)

    ax.set_xlabel("Number of training samples")
    ax.set_ylabel("Spearman correlation (mean across 8 assays)")
    ax.set_title("Average performance across all assays")
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)
    ax.set_xlim(left=-10)

    plot_path = os.path.join(args.output_dir, "mean_all_assays.png")
    fig.tight_layout()
    fig.savefig(plot_path, dpi=150)
    plt.close(fig)
    print(f"Saved {plot_path}")

    print(f"\nAll plots saved to {args.output_dir}/")


if __name__ == "__main__":
    main()
