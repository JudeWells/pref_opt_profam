#!/usr/bin/env python
"""Leave-One-Out Cross-Validation for PoET ranking fine-tuning.

Train on 7 assays simultaneously, evaluate zero-shot on the held-out 8th.
Each gradient step accumulates ranking loss from multiple assays to ensure
mixed gradients. Validation on held-out assay determines early stopping.

Memory-optimized: fp16 model, float32 loss, small sub-batches, gradient accumulation.
"""

import argparse
import copy
import json
import os
import sys
import gc

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.rnn import pad_sequence
from scipy.stats import spearmanr

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "proteingym/baselines/PoET"))
from poet.alphabets import Uniprot21
from poet.fasta import parse_stream
from poet.models.poet import PoET

import io
import string
import pyzstd

ASCII_LOWERCASE_BYTES = string.ascii_lowercase.encode()

# All 8 datasets with their DMS indices
ALL_DATASETS = [
    ("BLAT_ECOLX_Jacquier_2013", 22),
    ("CALM1_HUMAN_Weile_2017", 27),
    ("DLG4_RAT_McLaughlin_2012", 48),
    ("DYR_ECOLI_Thompson_2019", 53),
    ("P53_HUMAN_Giacomelli_2018_WT_Nutlin", 118),
    ("REV_HV1H2_Fernandes_2016", 158),
    ("RL40A_YEAST_Roscoe_2013", 162),
    ("TAT_HV1BR_Fernandes_2016", 196),
]


def append_startstop(x, alphabet):
    if x.ndim == 1:
        x = x[None, :]
    x_ = np.empty((x.shape[0], x.shape[1] + 2), dtype=x.dtype)
    x_[:, 0] = alphabet.start_token
    x_[:, -1] = alphabet.stop_token
    x_[:, 1:-1] = x
    return x_.flatten() if x.shape[0] == 1 else x_


def read_maybe_zstd(path):
    data = open(path, "rb").read()
    if path.endswith(".zst"):
        data = pyzstd.decompress(data)
    return data


def get_seqs_from_fastalike(filepath):
    return [s for _, s in parse_stream(io.BytesIO(read_maybe_zstd(filepath)), upper=False)]


def get_encoded_msa(msa_sequences, alphabet):
    return np.vstack([
        alphabet.encode(s.translate(None, delete=ASCII_LOWERCASE_BYTES))
        for s in msa_sequences
    ])


def sample_msa(msa, alphabet, max_tokens, seed=42):
    rng = np.random.default_rng(seed)
    idxs = rng.permutation(len(msa))
    seqs, total = [], 0
    for i in idxs:
        seq = msa[i]
        seq = seq[seq != alphabet.gap_token]
        if total + len(seq) > max_tokens:
            break
        seqs.append(seq)
        total += len(seq)
    return seqs


def bradley_terry_loss(scores, fitness_values):
    B = scores.shape[0]
    if B < 2:
        return torch.tensor(0.0, device=scores.device, requires_grad=True)
    score_diffs = scores.unsqueeze(1) - scores.unsqueeze(0)
    targets = (fitness_values.unsqueeze(1) > fitness_values.unsqueeze(0)).float()
    mask = 1.0 - torch.eye(B, device=scores.device)
    loss = F.binary_cross_entropy_with_logits(score_diffs, targets, reduction="none")
    return 0.5 * (loss * mask).sum() / mask.sum()


def score_batch(decoder, frozen_memory, variants, alphabet, sub_batch_size=4):
    """Score a batch of variants with gradients. Memory-efficient via sub-batching.

    Uses fp16 model but float32 loss to avoid NaN.
    """
    max_len = max(len(v) for v in variants)
    criteria = nn.CrossEntropyLoss(ignore_index=alphabet.mask_token, reduction="none")

    all_scores = []
    for start in range(0, len(variants), sub_batch_size):
        batch = variants[start : start + sub_batch_size]
        actual_bs = len(batch)
        batch_t = pad_sequence(
            [torch.from_numpy(v).long() for v in batch],
            batch_first=True,
            padding_value=alphabet.mask_token,
        )
        if batch_t.size(1) < max_len:
            batch_t = F.pad(batch_t, (0, max_len - batch_t.size(1)), value=alphabet.mask_token)
        batch_t = batch_t.cuda()

        mem_copy = copy.deepcopy(frozen_memory)
        mem = decoder.logits_allocate_memory(
            memory=mem_copy, batch_size=actual_bs, length=max_len - 1
        )
        logits = decoder.logits(batch_t[:, :-1], mem, preallocated_memory=True)
        targets = batch_t[:, 1:]
        score = -criteria(logits.float().transpose(1, 2), targets).sum(dim=1)
        all_scores.append(score)

    return torch.cat(all_scores)


@torch.no_grad()
def score_eval(decoder, frozen_memory, variants, alphabet, batch_size=4):
    """Score variants without gradients."""
    max_len = max(len(v) for v in variants)
    criteria = nn.CrossEntropyLoss(ignore_index=alphabet.mask_token, reduction="none")
    mem = decoder.logits_allocate_memory(
        memory=copy.deepcopy(frozen_memory), batch_size=batch_size, length=max_len - 1
    )
    all_scores = []
    for start in range(0, len(variants), batch_size):
        batch = variants[start : start + batch_size]
        batch_t = pad_sequence(
            [torch.from_numpy(v).long() for v in batch],
            batch_first=True,
            padding_value=alphabet.mask_token,
        )
        if batch_t.size(1) < max_len:
            batch_t = F.pad(batch_t, (0, max_len - batch_t.size(1)), value=alphabet.mask_token)
        batch_t = batch_t.cuda()
        logits = decoder.logits(batch_t[:, :-1], mem, preallocated_memory=True)
        targets = batch_t[:, 1:]
        score = -criteria(logits.float().transpose(1, 2), targets).sum(dim=1)
        all_scores.append(score.cpu().numpy())
    return np.hstack(all_scores)


class AssayData:
    """Holds all data for one assay."""

    def __init__(self, name, dms_index, variants, fitness, frozen_memory):
        self.name = name
        self.dms_index = dms_index
        self.variants = variants  # list of encoded numpy arrays
        self.fitness = fitness  # numpy float32 array
        self.frozen_memory = frozen_memory  # list of PackedTensorSequences


def load_assay(name, dms_index, ref_df, dms_folder, msa_folder, alphabet, encoder,
               n_train, seed, context_length):
    """Load and prepare one assay: data split + frozen MSA memory."""
    ref_series = ref_df.iloc[dms_index]
    msa_start = int(ref_series["MSA_start"])
    msa_end = int(ref_series["MSA_end"])
    variants_filename = ref_series["DMS_filename"]

    df = pd.read_csv(os.path.join(dms_folder, variants_filename))
    all_seqs = df["mutated_sequence"].values
    all_fitness = df["DMS_score"].values.astype(np.float32)

    # Subsample and split
    rng = np.random.RandomState(seed)
    total_needed = n_train + 500  # train + test pool
    if len(all_seqs) > total_needed:
        idxs = rng.choice(len(all_seqs), size=total_needed, replace=False)
        all_seqs = all_seqs[idxs]
        all_fitness = all_fitness[idxs]

    perm = rng.permutation(len(all_seqs))
    train_idx = perm[:n_train]
    test_idx = perm[n_train:]

    def encode(sequences):
        return [
            append_startstop(
                alphabet.encode(s[msa_start - 1 : msa_end].encode()), alphabet=alphabet
            )
            for s in sequences
        ]

    train_variants = encode(all_seqs[train_idx])
    train_fitness = all_fitness[train_idx]
    test_variants = encode(all_seqs[test_idx])
    test_fitness = all_fitness[test_idx]

    # MSA
    msa_filepath = os.path.join(msa_folder, variants_filename.replace(".csv", ".a3m.zst"))
    if not os.path.exists(msa_filepath):
        msa_filepath = os.path.join(msa_folder, variants_filename.replace(".csv", ".a3m"))

    msa_sequences = get_seqs_from_fastalike(msa_filepath)
    msa = get_encoded_msa(msa_sequences, alphabet)
    msa_sampled = sample_msa(msa, alphabet, max_tokens=context_length, seed=seed)

    # Frozen memory from encoder
    segment_sizes = torch.tensor([len(s) for s in msa_sampled]).cuda()
    msa_tensor = torch.cat([torch.from_numpy(s).long() for s in msa_sampled]).cuda()
    with torch.no_grad():
        frozen_memory = encoder.embed(msa_tensor.unsqueeze(0), segment_sizes.unsqueeze(0))
    # Convert to float32 to match decoder
    for layer_mem in frozen_memory:
        layer_mem.x = layer_mem.x.float()

    return (
        AssayData(name, dms_index, train_variants, train_fitness, frozen_memory),
        AssayData(name, dms_index, test_variants, test_fitness, frozen_memory),
    )


def main():
    parser = argparse.ArgumentParser(description="LOOCV PoET ranking fine-tuning")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--DMS_reference_file_path", type=str, required=True)
    parser.add_argument("--DMS_data_folder", type=str, required=True)
    parser.add_argument("--MSA_folder", type=str, required=True)
    parser.add_argument("--output_dir", type=str, default="outputs_loocv")
    parser.add_argument("--held_out_index", type=int, required=True,
                        help="Index 0-7 into the 8 datasets: which to hold out")
    parser.add_argument("--n_train_per_assay", type=int, default=48,
                        help="Training samples per assay")
    parser.add_argument("--n_val", type=int, default=128,
                        help="Validation samples from held-out assay")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--lr", type=float, default=3e-5)
    parser.add_argument("--max_epochs", type=int, default=50)
    parser.add_argument("--batch_per_assay", type=int, default=16,
                        help="Variants sampled per assay per gradient step")
    parser.add_argument("--sub_batch_size", type=int, default=4,
                        help="Variants per forward pass (memory)")
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--context_length", type=int, default=4096,
                        help="MSA context tokens (reduced for memory)")
    parser.add_argument("--assays_per_step", type=int, default=4,
                        help="Number of training assays to sample per gradient step")
    args = parser.parse_args()

    held_out_name, held_out_dms_idx = ALL_DATASETS[args.held_out_index]
    train_datasets = [d for i, d in enumerate(ALL_DATASETS) if i != args.held_out_index]

    print(f"LOOCV: held out = {held_out_name} (index {args.held_out_index})")
    print(f"Training on {len(train_datasets)} assays, {args.n_train_per_assay} samples each")
    print(f"Assays per gradient step: {args.assays_per_step}")

    # Load model
    print("\nLoading PoET...")
    ckpt = torch.load(args.checkpoint)
    model_args = ckpt["hyper_parameters"]["model_spec"]["init_args"]
    state_dict = {k.split(".", 1)[1]: v for k, v in ckpt["state_dict"].items()}
    del ckpt

    # Frozen encoder (fp16)
    encoder = PoET(**model_args)
    encoder.load_state_dict(copy.deepcopy(state_dict))
    encoder = encoder.cuda().half().eval()
    for p in encoder.parameters():
        p.requires_grad = False

    alphabet = Uniprot21(include_gap=True, include_startstop=True, distinct_startstop=True)
    ref_df = pd.read_csv(args.DMS_reference_file_path)

    # Load all assays (compute frozen memories with encoder)
    print("\nLoading assays and computing MSA embeddings...")
    train_assays = []
    for name, dms_idx in train_datasets:
        print(f"  Loading {name}...")
        train_data, _ = load_assay(
            name, dms_idx, ref_df, args.DMS_data_folder, args.MSA_folder,
            alphabet, encoder, args.n_train_per_assay, args.seed, args.context_length
        )
        train_assays.append(train_data)

    # Held-out assay: split into val + test
    print(f"  Loading {held_out_name} (held out)...")
    ref_series = ref_df.iloc[held_out_dms_idx]
    msa_start = int(ref_series["MSA_start"])
    msa_end = int(ref_series["MSA_end"])
    variants_filename = ref_series["DMS_filename"]

    df = pd.read_csv(os.path.join(args.DMS_data_folder, variants_filename))
    all_seqs = df["mutated_sequence"].values
    all_fitness = df["DMS_score"].values.astype(np.float32)

    rng = np.random.RandomState(args.seed)
    perm = rng.permutation(len(all_seqs))
    val_idx = perm[:args.n_val]
    test_idx = perm[args.n_val:args.n_val + 500]

    def encode_held_out(sequences):
        return [
            append_startstop(
                alphabet.encode(s[msa_start - 1 : msa_end].encode()), alphabet=alphabet
            )
            for s in sequences
        ]

    val_variants = encode_held_out(all_seqs[val_idx])
    val_fitness = all_fitness[val_idx]
    test_variants = encode_held_out(all_seqs[test_idx])
    test_fitness = all_fitness[test_idx]

    # Held-out MSA memory
    msa_filepath = os.path.join(args.MSA_folder, variants_filename.replace(".csv", ".a3m.zst"))
    if not os.path.exists(msa_filepath):
        msa_filepath = os.path.join(args.MSA_folder, variants_filename.replace(".csv", ".a3m"))
    msa_sequences = get_seqs_from_fastalike(msa_filepath)
    msa = get_encoded_msa(msa_sequences, alphabet)
    msa_sampled = sample_msa(msa, alphabet, max_tokens=args.context_length, seed=args.seed)
    segment_sizes = torch.tensor([len(s) for s in msa_sampled]).cuda()
    msa_tensor = torch.cat([torch.from_numpy(s).long() for s in msa_sampled]).cuda()
    with torch.no_grad():
        held_out_memory = encoder.embed(msa_tensor.unsqueeze(0), segment_sizes.unsqueeze(0))
    for layer_mem in held_out_memory:
        layer_mem.x = layer_mem.x.float()

    # Free encoder
    del encoder
    torch.cuda.empty_cache()
    gc.collect()

    print(f"\nTrain: {len(train_assays)} assays x {args.n_train_per_assay} = {sum(len(a.variants) for a in train_assays)} total")
    print(f"Val: {len(val_variants)} from {held_out_name}")
    print(f"Test: {len(test_variants)} from {held_out_name}")
    print(f"GPU memory: {torch.cuda.memory_allocated()/1e9:.1f} GB")

    # Trainable decoder (fp16 — cast to float32 only for loss)
    decoder = PoET(**model_args)
    decoder.load_state_dict(state_dict)
    decoder = decoder.cuda().float()  # float32 for stable gradients
    del state_dict

    # Zero-shot evaluation on held-out
    print("\nZero-shot evaluation on held-out assay...")
    decoder.eval()
    zs_scores = score_eval(decoder, held_out_memory, test_variants, alphabet, batch_size=4)
    zs_spearman = spearmanr(zs_scores, test_fitness)[0]
    print(f"Zero-shot Spearman ({held_out_name}): {zs_spearman:.4f}")

    initial_state = copy.deepcopy(decoder.state_dict())

    # Training
    optimizer = torch.optim.Adam(decoder.parameters(), lr=args.lr)
    best_val_spearman = -float("inf")
    best_state = None
    patience_counter = 0

    print(f"\nTraining: lr={args.lr}, batch_per_assay={args.batch_per_assay}, "
          f"assays_per_step={args.assays_per_step}, max_epochs={args.max_epochs}")

    for epoch in range(args.max_epochs):
        decoder.train()
        epoch_losses = []

        # Determine number of steps per epoch
        # Each step samples assays_per_step assays and batch_per_assay variants from each
        min_assay_size = min(len(a.variants) for a in train_assays)
        steps_per_epoch = max(1, min_assay_size // args.batch_per_assay)

        for step in range(steps_per_epoch):
            optimizer.zero_grad()
            step_loss = 0.0
            n_assays_this_step = 0

            # Sample a random subset of training assays
            assay_indices = np.random.choice(
                len(train_assays), size=min(args.assays_per_step, len(train_assays)),
                replace=False
            )

            for ai in assay_indices:
                assay = train_assays[ai]

                # Sample a mini-batch from this assay
                batch_idx = np.random.choice(
                    len(assay.variants), size=min(args.batch_per_assay, len(assay.variants)),
                    replace=False
                )
                batch_variants = [assay.variants[i] for i in batch_idx]
                batch_fitness = torch.tensor(
                    assay.fitness[batch_idx], dtype=torch.float32, device="cuda"
                )

                # Score and compute ranking loss for this assay
                scores = score_batch(
                    decoder, assay.frozen_memory, batch_variants, alphabet,
                    sub_batch_size=args.sub_batch_size
                )
                loss = bradley_terry_loss(scores.float(), batch_fitness)

                # Accumulate gradients (scale by 1/n_assays for equal weighting)
                (loss / len(assay_indices)).backward()
                step_loss += loss.item()
                n_assays_this_step += 1

            # Step optimizer after accumulating from all sampled assays
            torch.nn.utils.clip_grad_norm_(decoder.parameters(), 1.0)
            optimizer.step()

            epoch_losses.append(step_loss / max(n_assays_this_step, 1))

        mean_loss = np.mean(epoch_losses)

        # Validation on held-out assay
        decoder.eval()
        val_scores = score_eval(decoder, held_out_memory, val_variants, alphabet, batch_size=4)
        val_spearman = spearmanr(val_scores, val_fitness)[0]

        print(f"  Epoch {epoch+1}/{args.max_epochs}: loss={mean_loss:.4f}, "
              f"val_spearman({held_out_name})={val_spearman:.4f}")

        if val_spearman > best_val_spearman:
            best_val_spearman = val_spearman
            best_state = copy.deepcopy(decoder.state_dict())
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= args.patience:
                print(f"  Early stopping at epoch {epoch+1}")
                break

    # Restore best
    if best_state is not None:
        decoder.load_state_dict(best_state)
    else:
        decoder.load_state_dict(initial_state)
    decoder.eval()
    print(f"Best val Spearman: {best_val_spearman:.4f}")

    # Test on held-out
    print(f"\nTest evaluation on {held_out_name}...")
    ft_scores = score_eval(decoder, held_out_memory, test_variants, alphabet, batch_size=4)
    ft_spearman = spearmanr(ft_scores, test_fitness)[0]
    print(f"Fine-tuned Spearman: {ft_spearman:.4f}")
    print(f"Improvement over zero-shot: {ft_spearman - zs_spearman:+.4f}")

    # Save
    save_dir = os.path.join(
        args.output_dir,
        f"heldout_{held_out_name}",
        f"n{args.n_train_per_assay}_seed{args.seed}"
    )
    os.makedirs(save_dir, exist_ok=True)
    results = {
        "held_out_dataset": held_out_name,
        "held_out_index": args.held_out_index,
        "n_train_per_assay": args.n_train_per_assay,
        "n_train_assays": len(train_assays),
        "total_train_variants": sum(len(a.variants) for a in train_assays),
        "seed": args.seed,
        "lr": args.lr,
        "context_length": args.context_length,
        "assays_per_step": args.assays_per_step,
        "batch_per_assay": args.batch_per_assay,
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
