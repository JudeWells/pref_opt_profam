#!/usr/bin/env python
"""GRPO-style fine-tuning of PoET on ProteinGym.

PPO-clipped policy gradient with DMS fitness scores as rewards.
Uses frozen encoder / trainable decoder split as in the ranking loss version.
"""

import argparse
import copy
import json
import os
import sys

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.rnn import pad_sequence
from scipy.stats import spearmanr

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "proteingym/baselines/PoET"))
from poet.alphabets import Uniprot21
from poet.fasta import parse_stream
from poet.models.modules.packed_sequence import PackedTensorSequences
from poet.models.poet import PoET

import io
import string
import pyzstd

ASCII_LOWERCASE_BYTES = string.ascii_lowercase.encode()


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


def compute_per_token_log_probs_poet(model, memory, variants, alphabet, batch_size=8):
    """Compute per-token log-probs for variants under current model.

    Returns:
        log_probs: (N, L-1) tensor
        masks: (N, L-1) boolean mask
    """
    max_len = max(len(v) for v in variants)
    criteria = nn.CrossEntropyLoss(ignore_index=alphabet.mask_token, reduction="none")

    all_lps = []
    all_masks = []

    for start in range(0, len(variants), batch_size):
        batch = variants[start : start + batch_size]
        actual_bs = len(batch)
        batch_t = pad_sequence(
            [torch.from_numpy(v).long() for v in batch],
            batch_first=True,
            padding_value=alphabet.mask_token,
        )
        if batch_t.size(1) < max_len:
            batch_t = F.pad(batch_t, (0, max_len - batch_t.size(1)), value=alphabet.mask_token)
        batch_t = batch_t.cuda()

        # Deep copy memory for logits_allocate_memory
        mem_copy = copy.deepcopy(memory)
        mem = model.logits_allocate_memory(
            memory=mem_copy, batch_size=actual_bs, length=max_len - 1
        )

        logits = model.logits(batch_t[:, :-1], mem, preallocated_memory=True)
        targets = batch_t[:, 1:]

        # Per-token log-probs
        log_probs = -criteria(logits.float().transpose(1, 2), targets)
        valid_mask = targets != alphabet.mask_token

        all_lps.append(log_probs)
        all_masks.append(valid_mask)

    return torch.cat(all_lps), torch.cat(all_masks)


@torch.no_grad()
def score_variants_eval(model, memory, variants, alphabet, batch_size=8):
    """Score variants without gradients."""
    max_len = max(len(v) for v in variants)
    criteria = nn.CrossEntropyLoss(ignore_index=alphabet.mask_token, reduction="none")
    mem = model.logits_allocate_memory(
        memory=copy.deepcopy(memory), batch_size=batch_size, length=max_len - 1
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
        logits = model.logits(batch_t[:, :-1], mem, preallocated_memory=True)
        targets = batch_t[:, 1:]
        score = -criteria(logits.float().transpose(1, 2), targets).sum(dim=1)
        all_scores.append(score.cpu().numpy())
    return np.hstack(all_scores)


def grpo_loss(new_lps, old_lps, valid_mask, advantages, clip_ratio=0.2):
    """PPO-clipped GRPO loss."""
    log_ratio = new_lps - old_lps
    ratio = torch.exp(log_ratio)
    clipped_ratio = torch.clamp(ratio, 1.0 - clip_ratio, 1.0 + clip_ratio)

    adv = advantages.unsqueeze(1)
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

    return loss, {"grpo_loss": loss.item(), "clip_fraction": clip_frac}


def main():
    parser = argparse.ArgumentParser(description="GRPO fine-tuning of PoET on ProteinGym")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--DMS_reference_file_path", type=str, required=True)
    parser.add_argument("--DMS_data_folder", type=str, required=True)
    parser.add_argument("--DMS_index", type=int, required=True)
    parser.add_argument("--MSA_folder", type=str, required=True)
    parser.add_argument("--output_dir", type=str, default="outputs_grpo_poet")
    parser.add_argument("--n_train", type=int, default=48)
    parser.add_argument("--n_val", type=int, default=128)
    parser.add_argument("--n_test", type=int, default=500)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--lr", type=float, default=3e-5)
    parser.add_argument("--clip_ratio", type=float, default=0.2)
    parser.add_argument("--max_epochs", type=int, default=50)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--eval_batch_size", type=int, default=2)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--context_length", type=int, default=8192)
    args = parser.parse_args()

    # Load model — frozen encoder + trainable decoder
    print("Loading PoET model...")
    ckpt = torch.load(args.checkpoint)
    model_args = ckpt["hyper_parameters"]["model_spec"]["init_args"]
    state_dict = {k.split(".", 1)[1]: v for k, v in ckpt["state_dict"].items()}
    del ckpt

    encoder = PoET(**model_args)
    encoder.load_state_dict(copy.deepcopy(state_dict))
    encoder = encoder.cuda().half().eval()
    for p in encoder.parameters():
        p.requires_grad = False

    decoder = PoET(**model_args)
    decoder.load_state_dict(state_dict)
    decoder = decoder.cuda().float()
    del state_dict

    alphabet = Uniprot21(include_gap=True, include_startstop=True, distinct_startstop=True)

    # Load dataset
    ref_df = pd.read_csv(args.DMS_reference_file_path)
    ref_series = ref_df.iloc[args.DMS_index]
    dataset_name = ref_series["DMS_id"]
    msa_start = int(ref_series["MSA_start"])
    msa_end = int(ref_series["MSA_end"])
    wt_sequence = ref_series["target_seq"][msa_start - 1 : msa_end]
    variants_filename = ref_series["DMS_filename"]

    print(f"Dataset: {dataset_name}, WT length: {len(wt_sequence)}")

    variants_df = pd.read_csv(os.path.join(args.DMS_data_folder, variants_filename))
    all_sequences = variants_df["mutated_sequence"].values
    all_fitness = variants_df["DMS_score"].values.astype(np.float32)

    rng = np.random.RandomState(args.seed)
    total_needed = args.n_train + args.n_val + args.n_test
    if len(all_sequences) > total_needed:
        idxs = rng.choice(len(all_sequences), size=total_needed, replace=False)
        all_sequences = all_sequences[idxs]
        all_fitness = all_fitness[idxs]

    perm = rng.permutation(len(all_sequences))
    train_idx = perm[: args.n_train]
    val_idx = perm[args.n_train : args.n_train + args.n_val]
    test_idx = perm[args.n_train + args.n_val :]

    train_seqs, train_fitness = all_sequences[train_idx], all_fitness[train_idx]
    val_seqs, val_fitness = all_sequences[val_idx], all_fitness[val_idx]
    test_seqs, test_fitness = all_sequences[test_idx], all_fitness[test_idx]

    print(f"Split: train={len(train_seqs)}, val={len(val_seqs)}, test={len(test_seqs)}")

    def encode_variants(sequences):
        return [
            append_startstop(alphabet.encode(s[msa_start - 1 : msa_end].encode()), alphabet=alphabet)
            for s in sequences
        ]

    train_variants = encode_variants(train_seqs)
    val_variants = encode_variants(val_seqs)
    test_variants = encode_variants(test_seqs)

    # MSA
    msa_filepath = os.path.join(args.MSA_folder, variants_filename.replace(".csv", ".a3m.zst"))
    if not os.path.exists(msa_filepath):
        msa_filepath = os.path.join(args.MSA_folder, variants_filename.replace(".csv", ".a3m"))
    print(f"MSA: {msa_filepath}")
    msa_sequences = get_seqs_from_fastalike(msa_filepath)
    msa = get_encoded_msa(msa_sequences, alphabet)
    msa_sampled = sample_msa(msa, alphabet, max_tokens=args.context_length, seed=args.seed)
    print(f"Sampled {len(msa_sampled)} MSA seqs, {sum(len(s) for s in msa_sampled)} tokens")

    # Frozen memory from encoder
    print("Computing frozen MSA embeddings...")
    segment_sizes = torch.tensor([len(s) for s in msa_sampled]).cuda()
    msa_tensor = torch.cat([torch.from_numpy(s).long() for s in msa_sampled]).cuda()
    with torch.no_grad():
        frozen_memory = encoder.embed(msa_tensor.unsqueeze(0), segment_sizes.unsqueeze(0))
    for layer_mem in frozen_memory:
        layer_mem.x = layer_mem.x.float()
    del encoder
    torch.cuda.empty_cache()

    # Compute old log-probs under initial decoder
    print("Computing initial policy log-probs...")
    decoder.eval()
    with torch.no_grad():
        old_lps, old_masks = compute_per_token_log_probs_poet(
            decoder, frozen_memory, train_variants, alphabet, batch_size=4
        )
    old_lps = old_lps.detach()
    old_masks = old_masks.detach()

    # Zero-shot eval
    print("\nZero-shot evaluation...")
    zs_scores = score_variants_eval(decoder, frozen_memory, test_variants, alphabet, args.eval_batch_size)
    zs_spearman = spearmanr(zs_scores, test_fitness)[0]
    print(f"Zero-shot Spearman: {zs_spearman:.4f}")

    initial_state = copy.deepcopy(decoder.state_dict())
    train_fitness_t = torch.tensor(train_fitness, dtype=torch.float32, device="cuda")

    # Training
    optimizer = torch.optim.Adam(decoder.parameters(), lr=args.lr)
    best_val_spearman = -float("inf")
    best_state = None
    patience_counter = 0

    print(f"\nGRPO fine-tuning: lr={args.lr}, clip={args.clip_ratio}, batch={args.batch_size}")

    for epoch in range(args.max_epochs):
        decoder.train()
        perm_e = np.random.permutation(len(train_variants))
        epoch_losses = []

        for batch_start in range(0, len(train_variants), args.batch_size):
            batch_idx = perm_e[batch_start : batch_start + args.batch_size]
            batch_variants = [train_variants[i] for i in batch_idx]
            batch_old_lps = old_lps[batch_idx]
            batch_old_masks = old_masks[batch_idx]
            batch_fitness = train_fitness_t[batch_idx]

            # Normalize to advantages
            adv = (batch_fitness - batch_fitness.mean()) / (batch_fitness.std() + 1e-8)

            # New log-probs under current decoder
            new_lps, new_masks = compute_per_token_log_probs_poet(
                decoder, frozen_memory, batch_variants, alphabet, batch_size=4
            )

            valid = batch_old_masks & new_masks
            loss, metrics = grpo_loss(new_lps, batch_old_lps, valid, adv, args.clip_ratio)

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(decoder.parameters(), 1.0)
            optimizer.step()

            epoch_losses.append(metrics["grpo_loss"])

        mean_loss = np.mean(epoch_losses)

        # Validation
        decoder.eval()
        val_scores = score_variants_eval(decoder, frozen_memory, val_variants, alphabet, args.eval_batch_size)
        val_spearman = spearmanr(val_scores, val_fitness)[0]

        print(f"  Epoch {epoch+1}/{args.max_epochs}: loss={mean_loss:.4f}, val_spearman={val_spearman:.4f}")

        if val_spearman > best_val_spearman:
            best_val_spearman = val_spearman
            best_state = copy.deepcopy(decoder.state_dict())
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= args.patience:
                print(f"  Early stopping at epoch {epoch+1}")
                break

    if best_state is not None:
        decoder.load_state_dict(best_state)
    else:
        decoder.load_state_dict(initial_state)
    decoder.eval()
    print(f"Best val Spearman: {best_val_spearman:.4f}")

    # Test
    print("\nEvaluating on test set...")
    ft_scores = score_variants_eval(decoder, frozen_memory, test_variants, alphabet, args.eval_batch_size)
    ft_spearman = spearmanr(ft_scores, test_fitness)[0]
    print(f"Fine-tuned Spearman: {ft_spearman:.4f}")
    print(f"Improvement: {ft_spearman - zs_spearman:+.4f}")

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
    import pandas as pd
    main()
