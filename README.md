# Ranking-Based Fine-Tuning for Protein Fitness Prediction

Benchmarking likelihood-based fine-tuning methods on ProteinGym, comparing **ProFam** (251M Llama-based protein family LM) and **PoET** (autoregressive family model) using Bradley-Terry ranking loss and GRPO.

Based on: *"Likelihood-based Fine-tuning of Protein Language Models for Few-shot Fitness Prediction and Design"* (Hawkins-Hooker et al., 2026).

## Quick Start

### 1. Environment

```bash
# ProFam
conda env create -f environment.yml
conda activate profam_finetune
pip install -e profam_batched/
pip install biotite biotraj rootutils rich shellingham numba
# On GPU nodes: pip install --force-reinstall torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124

# PoET (separate env)
cd proteingym/baselines/PoET
make create_conda_env
make download_model
```

### 2. Data

- **ProteinGym CSVs**: `ProteinGym/DMS_ProteinGym_substitutions/*.csv` (columns: `mutant`, `mutated_sequence`, `DMS_score`)
- **ProFam MSAs**: `msas/*_filtered.fasta` (hhfilter: 75% coverage, 90% max identity)
- **PoET MSAs**: `proteingym/baselines/PoET/data/msas/DMS_substitutions/*.a3m`

### 3. Run Fine-Tuning

```bash
# ProFam with ranking loss
export PYTHONPATH=.:profam_batched
python scripts/run_finetune.py --dataset BLAT_ECOLX_Jacquier_2013 --n_train 128 --seed 42 --lr 1e-4

# PoET with ranking loss
conda activate poet
python scripts/run_finetune_poet.py --checkpoint data/poet.ckpt \
  --DMS_reference_file_path reference_files/DMS_substitutions.csv \
  --DMS_data_folder data/DMS_ProteinGym_substitutions \
  --DMS_index 22 --MSA_folder data/msas/DMS_substitutions \
  --n_train 48 --lr 3e-5

# GRPO alternative
python scripts/run_grpo_profam.py --dataset BLAT_ECOLX_Jacquier_2013 --n_train 128 --lr 1e-4
```

### 4. Full Experiment Sweep

```bash
# ProFam: 8 datasets x 4 n_train x 3 seeds = 96 runs
python scripts/run_experiment.py --config configs/finetune.yaml

# PoET: 8 datasets x 2 n_train x 3 seeds = 48 runs
bash scripts/run_poet_experiment.sh

# Multi-GPU parallel runs
bash scripts/run_grpo_experiment_parallel.sh  # 4 GPUs
bash scripts/run_loocv_parallel.sh             # 8 GPUs
```

### 5. Generate Plots

```bash
python scripts/plot_results.py \
  --experiments \
    "PoET ranking:results_collected/poet_frozen" \
    "PoET GRPO:results_collected/poet_grpo" \
    "ProFam ranking:results_collected/profam" \
    "ProFam GRPO:results_collected/profam_grpo" \
  --output_dir plots
```

## Results Summary

### Mean Spearman Improvement (averaged over 8 assays, 3 seeds)

| Method | n=48 | n=128 |
|--------|------|-------|
| **PoET ranking** | **+0.158** | **+0.224** |
| PoET GRPO | +0.132 | +0.170 |
| ProFam ranking (LR sweep) | +0.079 | +0.131 |
| ProFam GRPO | +0.073 | +0.093 |

### Key Findings

1. **Ranking loss outperforms GRPO** for both models. Bradley-Terry is specifically designed for pairwise ranking; GRPO is a more general policy gradient that doesn't leverage this structure.

2. **PoET benefits more from fine-tuning** (~2x improvement vs ProFam at matching n_train), despite ProFam having stronger zero-shot scores on several assays.

3. **ProFam's zero-shot is strong with diversity-weighted MSA sampling** (~0.67 on BLAT vs 0.55 without weights). This leaves less headroom for fine-tuning improvement.

4. **Best learning rates**: lr=1e-4 for ProFam (selected 57% of the time by validation, 96% positive), lr=3e-5 for PoET.

5. **Cross-assay transfer is minimal** (+0.011 mean). LOOCV training on 7 assays provides small but positive transfer to the held-out 8th.

6. **Freezing the encoder doesn't affect performance** (±0.003). It's purely a computational optimization to avoid recomputing MSA embeddings each batch.

### Per-Dataset Patterns

- **P53_HUMAN**: Largest gains for both models (PoET: +0.52, ProFam: +0.28 at n=128). PoET's zero-shot is poor (0.25) here.
- **DLG4_RAT**: ProFam catches up at n=512 (0.75) matching PoET n=128 (0.70).
- **BLAT_ECOLX**: Both models have strong zero-shot (~0.64-0.67). Fine-tuning provides minimal improvement and can hurt with aggressive LR.
- **CALM1_HUMAN**: Difficult for all methods. Fine-tuning often degrades performance.

## Architecture

### ProFam Fine-Tuning Pipeline

```
1. Load ProFam (LlamaLitModule) from checkpoint
2. Build MSA prompt with diversity-weighted sampling → tokenize
3. Compute frozen KV cache with encoder copy → delete encoder
4. For each epoch:
   a. Sample batch of 32 training variants → tokenize as completions
   b. Score via differentiable forward pass using frozen KV cache
   c. Compute Bradley-Terry loss over all 32x32 pairs
   d. Backprop + Adam optimizer step
5. Early stopping on validation Spearman (128 sequences)
6. Evaluate best checkpoint on test set
```

### PoET Fine-Tuning Pipeline

```
1. Load PoET, clone into frozen encoder (fp16) + trainable decoder (fp32)
2. Compute MSA embeddings H = encoder.embed(MSA) → delete encoder
3. For each epoch:
   a. Sample batch → encode with Uniprot21 alphabet + start/stop tokens
   b. Score via decoder.logits(variants, H) with deep-copied memory
   c. Compute Bradley-Terry loss
   d. Backprop + Adam optimizer step
5. Early stopping on validation Spearman
6. Evaluate best checkpoint on test set
```

## Gotchas and Lessons Learned

### Critical: Frozen Encoder for Correct Implementation

The paper (Appendix A.2) specifies cloning PoET into separate encoder (frozen) and decoder (trainable) weights. The MSA embeddings are computed **once** before training and never updated. Our initial implementation re-computed MSA embeddings with the updating model each batch, which didn't match the paper. However, we empirically verified that **freezing vs not freezing the encoder makes no performance difference** (±0.003 across 48 runs). The paper recommends it for computational efficiency.

### PoET fp16 Gradients Produce NaN

PoET's flash attention (v2.1.1) produces NaN during backpropagation when the model is in fp16. The fix: use **float32 for the trainable decoder** and cast logits to float32 before loss computation (`logits.float().transpose(1, 2)`). The frozen encoder can stay in fp16 since it has no gradients. Memory cost: ~2x for the decoder (~800MB → ~1.6GB), but this is manageable.

### PoET `logits_allocate_memory` Corrupts Memory In-Place

`model.logits_allocate_memory()` modifies the memory tensors in-place (expands batch dimension). When scoring multiple sub-batches during training, you must **deep-copy the frozen memory** before each call:

```python
mem_copy = copy.deepcopy(frozen_memory)
mem = model.logits_allocate_memory(memory=mem_copy, batch_size=bs, length=max_len - 1)
logits = model.logits(batch[:, :-1], mem, preallocated_memory=True)
```

Without the deep copy, the second sub-batch gets corrupted memory. For evaluation (no grad), you can allocate once and reuse.

### PoET `logits()` with `preallocated_memory=False` Fails

Calling `model.logits(x, memory, preallocated_memory=False)` raises `ValueError` because the batch dimension doesn't match. Always use `logits_allocate_memory()` first, then `preallocated_memory=True`.

### DLG4_RAT OOMs on A100 40GB

DLG4_RAT_McLaughlin_2012 has longer sequences that cause OOM on 40GB GPUs with the float32 decoder + memory deep-copy approach. Solutions:
- Run on H100 80GB (works reliably)
- Reduce `--context_length` from 8192 to 4096 (reduces MSA embedding size)
- Reduce `--sub_batch_size` to 2

### ProFam Namespace Collision

ProFam uses `src/` as its package namespace. Our code was originally in `src/` too, causing import conflicts. Renamed to `ranking_ft/` and use `PYTHONPATH=.:profam_batched` to resolve both packages.

### Diversity Weights Dramatically Improve ProFam Zero-Shot

ProFam's zero-shot jumps from ~0.55 to ~0.67 on BLAT_ECOLX when using homology-based diversity weights for MSA subsampling (vs uniform random). Always use `compute_diversity_weights()` for fair comparisons. The weights are computed via `compute_homology_sequence_weights_with_cache()` from profam's MSA subsampling module and cached to disk.

### LR Sweep Can Hurt on Some Datasets

The 3-LR sweep (1e-4, 3e-5, 1e-5) selects by validation Spearman (128 sequences). On datasets where fine-tuning doesn't help (BLAT, CALM1), the sweep picks lr=1e-5 which is "safe" but still slightly degrades test performance. A fixed lr=1e-4 gives better average improvement (+0.188 when selected) but worse on the safe datasets. Consider the use case when choosing between sweep and fixed LR.

### PoET MSA Files: .a3m vs .a3m.zst

PoET's scoring script hardcodes `.a3m.zst` paths. Our MSA files are uncompressed `.a3m`. We patched `score.py` to fall back to `.a3m` if `.a3m.zst` doesn't exist:

```python
msa_filepath = (args.MSA_folder / variants_filename).with_suffix(".a3m.zst")
if not msa_filepath.exists():
    msa_filepath = (args.MSA_folder / variants_filename).with_suffix(".a3m")
```

### ProFam Checkpoint Warning

Loading ProFam always warns: `Found keys that are not in the model state dict but in the checkpoint: ['model.token_embedder.weight']`. This is harmless — the key is handled differently in the checkpoint vs model.

### Bradley-Terry Loss: Batch Must See All Pairs

The ranking loss computes all N×N pairwise comparisons within a batch. You cannot use standard gradient accumulation (splitting the batch) because each sub-batch would only see a subset of pairs. Instead, score all N variants (in sub-batches for memory), collect all scores into one tensor, then compute the loss over the full N×N matrix.

### conda on AWS Deep Learning AMIs

The Deep Learning Base AMIs don't include conda. Install miniconda manually. PyTorch from conda channels may install CPU-only versions — always `pip install --force-reinstall torch --index-url .../cu124` after conda env creation. Also need to `conda tos accept` before first env creation.

### PoET DMS Index Mapping

PoET uses 0-based row indices into `reference_files/DMS_substitutions.csv`. The 8 benchmark datasets map to indices: 22 (BLAT), 27 (CALM1), 48 (DLG4), 53 (DYR), 118 (P53), 158 (REV), 162 (RL40A), 196 (TAT).

## Multi-GPU Parallel Execution

For sweeps across datasets, split datasets into groups and assign each group to a GPU:

```bash
run_group() {
    local GPU=$1; shift; local DATASETS=("$@")
    for DS in "${DATASETS[@]}"; do
        CUDA_VISIBLE_DEVICES=$GPU python script.py --dataset $DS ...
    done
}
run_group 0 BLAT_ECOLX CALM1_HUMAN > gpu0.log 2>&1 &
run_group 1 DLG4_RAT DYR_ECOLI > gpu1.log 2>&1 &
wait
```

The p4d.24xlarge (8x A100 40GB) can run 8 experiments in parallel. Each ProFam run uses ~25-30GB, each PoET run ~30-37GB.

## References

- Hawkins-Hooker et al. (2026). "Likelihood-based Fine-tuning of Protein Language Models for Few-shot Fitness Prediction and Design." bioRxiv.
- Truong Jr & Bepler (2023). "PoET: A generative model of protein families as sequences-of-sequences." NeurIPS.
- ProFam: github.com/JudeWells/profam_batched
- ProteinGym: github.com/OATML-Markslab/ProteinGym
