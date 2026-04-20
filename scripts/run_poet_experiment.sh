#!/bin/bash
# Run PoET ranking-based fine-tuning across 8 datasets, multiple n_train, 3 seeds
set -e

export PATH="$HOME/miniconda3/bin:$PATH"
eval "$(conda shell.bash hook)"
conda activate poet

POET_DIR=/home/ubuntu/ProteinGym/proteingym/baselines/PoET
SCRIPT_DIR=/home/ubuntu/pref_opt_profam/scripts
CHECKPOINT=$POET_DIR/data/poet.ckpt
REF_FILE=/home/ubuntu/ProteinGym/reference_files/DMS_substitutions.csv
DMS_FOLDER=$POET_DIR/data/DMS_ProteinGym_substitutions
MSA_FOLDER=$POET_DIR/data/msas/DMS_substitutions
OUTPUT_DIR=/home/ubuntu/pref_opt_profam/outputs_poet_ft

# DMS indices for our 8 datasets
INDICES=(22 27 48 53 118 158 162 196)
SEEDS=(42 43 44)
N_TRAIN_VALUES=(48 128)
LR=3e-5

cd $POET_DIR

for IDX in "${INDICES[@]}"; do
  for N_TRAIN in "${N_TRAIN_VALUES[@]}"; do
    for SEED in "${SEEDS[@]}"; do
      # Get dataset name for skip check
      DATASET=$(python3 -c "import pandas as pd; print(pd.read_csv('$REF_FILE').iloc[$IDX]['DMS_id'])")
      RESULT_FILE="$OUTPUT_DIR/$DATASET/n${N_TRAIN}_seed${SEED}/results.json"

      if [ -f "$RESULT_FILE" ]; then
        echo "SKIP (exists): $DATASET n=$N_TRAIN seed=$SEED"
        continue
      fi

      echo ""
      echo "=========================================="
      echo "Dataset: $DATASET (index=$IDX) n=$N_TRAIN seed=$SEED lr=$LR"
      echo "=========================================="

      python $SCRIPT_DIR/run_finetune_poet.py \
        --checkpoint $CHECKPOINT \
        --DMS_reference_file_path $REF_FILE \
        --DMS_data_folder $DMS_FOLDER \
        --DMS_index $IDX \
        --MSA_folder $MSA_FOLDER \
        --output_dir $OUTPUT_DIR \
        --n_train $N_TRAIN \
        --n_test 500 \
        --seed $SEED \
        --lr $LR \
        --max_epochs 50 \
        --patience 10 \
        --batch_size 32 \
        --eval_batch_size 2 \
        --context_length 8192

    done
  done
done

echo ""
echo "=== ALL DONE ==="
