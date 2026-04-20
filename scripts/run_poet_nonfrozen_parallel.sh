#!/bin/bash
# Run PoET non-frozen encoder fine-tuning across 4 GPUs in parallel
set -e

export PATH="$HOME/miniconda3/bin:$PATH"
eval "$(conda shell.bash hook)"
conda activate poet

POET_DIR=/home/ubuntu/ProteinGym/proteingym/baselines/PoET
SCRIPT=/home/ubuntu/pref_opt_profam/scripts/run_finetune_poet_nonfrozen.py
CHECKPOINT=$POET_DIR/data/poet.ckpt
REF_FILE=/home/ubuntu/ProteinGym/reference_files/DMS_substitutions.csv
DMS_FOLDER=$POET_DIR/data/DMS_ProteinGym_substitutions
MSA_FOLDER=$POET_DIR/data/msas/DMS_substitutions
OUTPUT_DIR=/home/ubuntu/pref_opt_profam/outputs_poet_nonfrozen

# 8 datasets split into 4 groups (2 datasets each)
# Group 0 (GPU 0): indices 22, 27
# Group 1 (GPU 1): indices 48, 53
# Group 2 (GPU 2): indices 118, 158
# Group 3 (GPU 3): indices 162, 196

SEEDS=(42 43 44)
N_TRAIN_VALUES=(48 128)
LR=3e-5

run_group() {
    local GPU=$1
    shift
    local INDICES=("$@")

    for IDX in "${INDICES[@]}"; do
      for N_TRAIN in "${N_TRAIN_VALUES[@]}"; do
        for SEED in "${SEEDS[@]}"; do
          DATASET=$(python3 -c "import pandas as pd; print(pd.read_csv('$REF_FILE').iloc[$IDX]['DMS_id'])")
          RESULT_FILE="$OUTPUT_DIR/$DATASET/n${N_TRAIN}_seed${SEED}/results.json"

          if [ -f "$RESULT_FILE" ]; then
            echo "[GPU $GPU] SKIP: $DATASET n=$N_TRAIN seed=$SEED"
            continue
          fi

          echo "[GPU $GPU] Running: $DATASET n=$N_TRAIN seed=$SEED"
          CUDA_VISIBLE_DEVICES=$GPU python $SCRIPT \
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
            --context_length 8192 || echo "[GPU $GPU] FAILED: $DATASET n=$N_TRAIN seed=$SEED"

        done
      done
    done
    echo "[GPU $GPU] All done"
}

mkdir -p $OUTPUT_DIR

# Launch 4 groups in parallel
run_group 0 22 27 > $OUTPUT_DIR/gpu0.log 2>&1 &
run_group 1 48 53 > $OUTPUT_DIR/gpu1.log 2>&1 &
run_group 2 118 158 > $OUTPUT_DIR/gpu2.log 2>&1 &
run_group 3 162 196 > $OUTPUT_DIR/gpu3.log 2>&1 &

echo "Launched 4 parallel GPU jobs (PIDs: $(jobs -p | tr '\n' ' '))"
echo "Logs: $OUTPUT_DIR/gpu[0-3].log"
wait
echo "=== ALL DONE ==="
