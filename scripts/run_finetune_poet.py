#!/usr/bin/env python
"""Ranking-based fine-tuning of PoET on ProteinGym, replicating Hawkins-Hooker et al.

Key design per paper (Appendix A.2):
- Clone PoET into frozen encoder (ϕ) and trainable decoder (θ)
- Compute MSA embeddings H = f_ϕ(MSA) ONCE before training with frozen encoder
- Fine-tune decoder θ using Bradley-Terry ranking loss on frozen H
- Context length: 8192 tokens
- Adam optimizer, lr from {1e-4, 3e-5, 1e-5}, batch size 32, 50 epochs
"""

import argparse
import copy
import json
import os
import sys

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
    """Sample MSA sequences to fit within max_tokens, removing gaps."""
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


def score_variants_train(decoder_model, frozen_memory, variants, alphabet, batch_size=8):
    """Score variants using decoder with frozen memory. Returns tensor with gradients.

    Uses deep copy of frozen_memory per sub-batch to handle logits_allocate_memory
    in-place modifications.
    """
    max_len = max(len(v) for v in variants)
    criteria = nn.CrossEntropyLoss(ignore_index=alphabet.mask_token, reduction="none")

    all_scores = []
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

        # Deep copy the frozen memory (NOT the model) so logits_allocate_memory
        # doesn't corrupt the original for subsequent sub-batches
        mem_copy = copy.deepcopy(frozen_memory)
        mem = decoder_model.logits_allocate_memory(
            memory=mem_copy, batch_size=actual_bs, length=max_len - 1
        )

        logits = decoder_model.logits(batch_t[:, :-1], mem, preallocated_memory=True)
        targets = batch_t[:, 1:]
        score = -criteria(logits.float().transpose(1, 2), targets).sum(dim=1)
        all_scores.append(score)

    return torch.cat(all_scores)


@torch.no_grad()
def score_variants_eval(decoder_model, frozen_memory, variants, alphabet, batch_size=8):
    """Score variants without gradients (for evaluation)."""
    max_len = max(len(v) for v in variants)
    criteria = nn.CrossEntropyLoss(ignore_index=alphabet.mask_token, reduction="none")

    # Deep copy once for eval — in-place ops are fine since no grad
    mem = decoder_model.logits_allocate_memory(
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
        logits = decoder_model.logits(batch_t[:, :-1], mem, preallocated_memory=True)
        targets = batch_t[:, 1:]
        score = -criteria(logits.float().transpose(1, 2), targets).sum(dim=1)
        all_scores.append(score.cpu().numpy())
    return np.hstack(all_scores)


def bradley_terry_loss(scores, fitness_values):
    B = scores.shape[0]
    score_diffs = scores.unsqueeze(1) - scores.unsqueeze(0)
    targets = (fitness_values.unsqueeze(1) > fitness_values.unsqueeze(0)).float()
    mask = 1.0 - torch.eye(B, device=scores.device)
    loss = F.binary_cross_entropy_with_logits(score_diffs, targets, reduction="none")
    return 0.5 * (loss * mask).sum() / mask.sum()


def main():
    parser = argparse.ArgumentParser(description="Fine-tune PoET with ranking loss")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--DMS_reference_file_path", type=str, required=True)
    parser.add_argument("--DMS_data_folder", type=str, required=True)
    parser.add_argument("--DMS_index", type=int, required=True)
    parser.add_argument("--MSA_folder", type=str, required=True)
    parser.add_argument("--output_dir", type=str, default="outputs_poet_ft")
    parser.add_argument("--n_train", type=int, default=48)
    parser.add_argument("--n_val", type=int, default=128)
    parser.add_argument("--n_test", type=int, default=500)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--lr", type=float, default=3e-5)
    parser.add_argument("--max_epochs", type=int, default=50)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--eval_batch_size", type=int, default=8)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--context_length", type=int, default=8192)
    args = parser.parse_args()

    # =========================================
    # 1. Load model and create encoder/decoder split
    # =========================================
    print("Loading PoET model...")
    ckpt = torch.load(args.checkpoint)
    model_args = ckpt["hyper_parameters"]["model_spec"]["init_args"]
    state_dict = {k.split(".", 1)[1]: v for k, v in ckpt["state_dict"].items()}
    del ckpt

    # Create FROZEN encoder — used only for MSA embedding, never updated
    encoder = PoET(**model_args)
    encoder.load_state_dict(copy.deepcopy(state_dict))
    encoder = encoder.cuda().half().eval()
    for p in encoder.parameters():
        p.requires_grad = False

    # Create TRAINABLE decoder — fine-tuned on ranking loss
    # Use float32 for stable gradient updates
    decoder = PoET(**model_args)
    decoder.load_state_dict(state_dict)
    decoder = decoder.cuda().float()
    del state_dict

    alphabet = Uniprot21(include_gap=True, include_startstop=True, distinct_startstop=True)

    # =========================================
    # 2. Load dataset and split
    # =========================================
    ref_df = pd.read_csv(args.DMS_reference_file_path)
    ref_series = ref_df.iloc[args.DMS_index]
    dataset_name = ref_series["DMS_id"]
    msa_start = int(ref_series["MSA_start"])
    msa_end = int(ref_series["MSA_end"])
    wt_sequence = ref_series["target_seq"][msa_start - 1 : msa_end]
    variants_filename = ref_series["DMS_filename"]

    print(f"Dataset: {dataset_name}")
    print(f"WT length: {len(wt_sequence)}")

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

    # =========================================
    # 3. Compute frozen MSA embeddings with encoder (ONCE)
    # =========================================
    msa_filepath = os.path.join(args.MSA_folder, variants_filename.replace(".csv", ".a3m.zst"))
    if not os.path.exists(msa_filepath):
        msa_filepath = os.path.join(args.MSA_folder, variants_filename.replace(".csv", ".a3m"))
    print(f"MSA: {msa_filepath}")
    msa_sequences = get_seqs_from_fastalike(msa_filepath)
    msa = get_encoded_msa(msa_sequences, alphabet)
    print(f"MSA sequences: {len(msa)}")

    msa_sampled = sample_msa(msa, alphabet, max_tokens=args.context_length, seed=args.seed)
    print(f"Sampled {len(msa_sampled)} MSA seqs, {sum(len(s) for s in msa_sampled)} tokens")

    # Compute frozen memory using ENCODER (frozen, fp16)
    print("Computing frozen MSA embeddings with encoder...")
    segment_sizes = torch.tensor([len(s) for s in msa_sampled]).cuda()
    msa_tensor = torch.cat([torch.from_numpy(s).long() for s in msa_sampled]).cuda()
    with torch.no_grad():
        frozen_memory = encoder.embed(msa_tensor.unsqueeze(0), segment_sizes.unsqueeze(0))
    # Convert memory to float32 to match decoder
    for layer_mem in frozen_memory:
        layer_mem.x = layer_mem.x.float()

    # Free encoder to save GPU memory
    del encoder
    torch.cuda.empty_cache()
    print(f"GPU memory after freeing encoder: {torch.cuda.memory_allocated()/1e9:.1f} GB")

    # =========================================
    # 4. Zero-shot evaluation with decoder
    # =========================================
    print("\nZero-shot evaluation...")
    decoder.eval()
    zs_scores = score_variants_eval(decoder, frozen_memory, test_variants, alphabet, args.eval_batch_size)
    zs_spearman = spearmanr(zs_scores, test_fitness)[0]
    print(f"Zero-shot Spearman: {zs_spearman:.4f}")

    # Save initial decoder state
    initial_state = copy.deepcopy(decoder.state_dict())

    # =========================================
    # 5. Fine-tuning (decoder only, frozen memory)
    # =========================================
    decoder.train()
    optimizer = torch.optim.Adam(decoder.parameters(), lr=args.lr)

    best_val_spearman = -float("inf")
    best_state = None
    patience_counter = 0

    print(f"\nFine-tuning decoder: lr={args.lr}, batch={args.batch_size}, max_epochs={args.max_epochs}")

    for epoch in range(args.max_epochs):
        decoder.train()
        perm_e = np.random.permutation(len(train_variants))
        epoch_losses = []

        for batch_start in range(0, len(train_variants), args.batch_size):
            batch_idx = perm_e[batch_start : batch_start + args.batch_size]
            batch_variants = [train_variants[i] for i in batch_idx]
            batch_fitness = torch.tensor(
                train_fitness[batch_idx], dtype=torch.float32, device="cuda"
            )

            # Score using DECODER with FROZEN memory
            scores = score_variants_train(
                decoder, frozen_memory, batch_variants, alphabet,
                batch_size=min(8, len(batch_variants))
            )

            loss = bradley_terry_loss(scores.float(), batch_fitness)

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(decoder.parameters(), 1.0)
            optimizer.step()

            epoch_losses.append(loss.item())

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

    # Restore best
    if best_state is not None:
        decoder.load_state_dict(best_state)
    else:
        print("WARNING: No improvement, restoring initial weights")
        decoder.load_state_dict(initial_state)
    decoder.eval()
    print(f"Best val Spearman: {best_val_spearman:.4f}")

    # =========================================
    # 6. Test evaluation
    # =========================================
    print("\nEvaluating on test set...")
    ft_scores = score_variants_eval(decoder, frozen_memory, test_variants, alphabet, args.eval_batch_size)
    ft_spearman = spearmanr(ft_scores, test_fitness)[0]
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
        "context_length": args.context_length,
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
