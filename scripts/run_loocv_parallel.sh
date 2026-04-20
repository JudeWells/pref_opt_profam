#!/bin/bash
# Run 8-fold LOOCV on 8 GPUs (one fold per GPU)
set -e

export PATH="$HOME/miniconda3/bin:$PATH"
eval "$(conda shell.bash hook)"
conda activate poet

POET_DIR=/home/ubuntu/ProteinGym/proteingym/baselines/PoET
SCRIPT=/home/ubuntu/pref_opt_profam/scripts/run_poet_loocv.py
CHECKPOINT=$POET_DIR/data/poet.ckpt
REF_FILE=/home/ubuntu/ProteinGym/reference_files/DMS_substitutions.csv
DMS_FOLDER=$POET_DIR/data/DMS_ProteinGym_substitutions
MSA_FOLDER=$POET_DIR/data/msas/DMS_substitutions
OUTPUT_DIR=/home/ubuntu/pref_opt_profam/outputs_loocv

SEEDS="42 43 44"
N_TRAIN=48

mkdir -p $OUTPUT_DIR

run_fold() {
    local GPU=$1
    local FOLD=$2

    for SEED in $SEEDS; do
        echo "[GPU $GPU] Fold $FOLD seed=$SEED"
        CUDA_VISIBLE_DEVICES=$GPU python $SCRIPT \
            --checkpoint $CHECKPOINT \
            --DMS_reference_file_path $REF_FILE \
            --DMS_data_folder $DMS_FOLDER \
            --MSA_folder $MSA_FOLDER \
            --output_dir $OUTPUT_DIR \
            --held_out_index $FOLD \
            --n_train_per_assay $N_TRAIN \
            --seed $SEED \
            --lr 3e-5 \
            --max_epochs 50 \
            --patience 10 \
            --batch_per_assay 16 \
            --sub_batch_size 2 \
            --assays_per_step 4 \
            --context_length 4096 \
            || echo "[GPU $GPU] FAILED: fold=$FOLD seed=$SEED"
    done
    echo "[GPU $GPU] All done"
}

# 8 folds on 8 GPUs
for i in $(seq 0 7); do
    run_fold $i $i > $OUTPUT_DIR/gpu${i}.log 2>&1 &
done

echo "Launched 8 LOOCV folds on 8 GPUs (3 seeds each = 24 runs)"
echo "Logs: $OUTPUT_DIR/gpu[0-7].log"
wait
echo "=== ALL DONE ==="
