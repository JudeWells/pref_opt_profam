#!/bin/bash
# Run all missing DLG4_RAT_McLaughlin_2012 GRPO runs on H100 (80GB)
# PoET GRPO + ProFam GRPO, sequential
set -e

export PATH="$HOME/miniconda3/bin:$PATH"

SEEDS="42 43 44"
N_TRAIN_VALUES="48 128"

# ============================================
# 1. PoET GRPO for DLG4
# ============================================
echo "=========================================="
echo "PoET GRPO - DLG4_RAT_McLaughlin_2012"
echo "=========================================="

eval "$(conda shell.bash hook)"
conda activate poet

POET_DIR=/home/ubuntu/ProteinGym/proteingym/baselines/PoET
OUTPUT_DIR=/home/ubuntu/pref_opt_profam/outputs_grpo_poet

for N_TRAIN in $N_TRAIN_VALUES; do
  for SEED in $SEEDS; do
    RESULT="$OUTPUT_DIR/DLG4_RAT_McLaughlin_2012/n${N_TRAIN}_seed${SEED}/results.json"
    if [ -f "$RESULT" ]; then
      echo "SKIP (exists): PoET GRPO DLG4 n=$N_TRAIN seed=$SEED"
      continue
    fi
    echo ""
    echo "--- PoET GRPO DLG4 n=$N_TRAIN seed=$SEED ---"
    python /home/ubuntu/pref_opt_profam/scripts/run_grpo_poet.py \
      --checkpoint $POET_DIR/data/poet.ckpt \
      --DMS_reference_file_path /home/ubuntu/ProteinGym/reference_files/DMS_substitutions.csv \
      --DMS_data_folder $POET_DIR/data/DMS_ProteinGym_substitutions \
      --DMS_index 48 \
      --MSA_folder $POET_DIR/data/msas/DMS_substitutions \
      --output_dir $OUTPUT_DIR \
      --n_train $N_TRAIN --n_test 500 --seed $SEED \
      --lr 3e-5 --max_epochs 50 --patience 10 \
      --batch_size 32 --eval_batch_size 2 --context_length 8192
  done
done

echo ""
echo "PoET GRPO DLG4 done"

# ============================================
# 2. ProFam GRPO for DLG4
# ============================================
echo ""
echo "=========================================="
echo "ProFam GRPO - DLG4_RAT_McLaughlin_2012"
echo "=========================================="

conda activate profam_finetune
cd /home/ubuntu/pref_opt_profam
export PYTHONPATH=/home/ubuntu/pref_opt_profam:/home/ubuntu/pref_opt_profam/profam_batched

OUTPUT_DIR=/home/ubuntu/pref_opt_profam/outputs_grpo

for N_TRAIN in $N_TRAIN_VALUES; do
  for SEED in $SEEDS; do
    RESULT="$OUTPUT_DIR/DLG4_RAT_McLaughlin_2012/n${N_TRAIN}_seed${SEED}/results.json"
    if [ -f "$RESULT" ]; then
      echo "SKIP (exists): ProFam GRPO DLG4 n=$N_TRAIN seed=$SEED"
      continue
    fi
    echo ""
    echo "--- ProFam GRPO DLG4 n=$N_TRAIN seed=$SEED ---"
    python scripts/run_grpo_profam.py \
      --dataset DLG4_RAT_McLaughlin_2012 \
      --n_train $N_TRAIN --seed $SEED \
      --lr 1e-4 \
      --output_dir $OUTPUT_DIR
  done
done

echo ""
echo "=========================================="
echo "ALL DLG4 RUNS COMPLETE"
echo "=========================================="
