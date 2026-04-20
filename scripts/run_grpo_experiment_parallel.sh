#!/bin/bash
# Run GRPO fine-tuning of ProFam across 4 GPUs in parallel
set -e

export PATH="$HOME/miniconda3/bin:$PATH"
eval "$(conda shell.bash hook)"
conda activate profam_finetune

cd /home/ubuntu/pref_opt_profam
export PYTHONPATH=/home/ubuntu/pref_opt_profam:/home/ubuntu/pref_opt_profam/profam_batched

SCRIPT=scripts/run_grpo_profam.py
OUTPUT_DIR=outputs_grpo
LR=1e-4

# 8 datasets split into 4 groups (2 each)
DATASETS_0="BLAT_ECOLX_Jacquier_2013 CALM1_HUMAN_Weile_2017"
DATASETS_1="DLG4_RAT_McLaughlin_2012 DYR_ECOLI_Thompson_2019"
DATASETS_2="P53_HUMAN_Giacomelli_2018_WT_Nutlin REV_HV1H2_Fernandes_2016"
DATASETS_3="RL40A_YEAST_Roscoe_2013 TAT_HV1BR_Fernandes_2016"

SEEDS="42 43 44"
N_TRAIN_VALUES="48 128"

run_group() {
    local GPU=$1
    local DATASETS=$2

    for DS in $DATASETS; do
      for N_TRAIN in $N_TRAIN_VALUES; do
        for SEED in $SEEDS; do
          RESULT="$OUTPUT_DIR/$DS/n${N_TRAIN}_seed${SEED}/results.json"
          if [ -f "$RESULT" ]; then
            echo "[GPU $GPU] SKIP: $DS n=$N_TRAIN seed=$SEED"
            continue
          fi

          echo "[GPU $GPU] Running: $DS n=$N_TRAIN seed=$SEED"
          CUDA_VISIBLE_DEVICES=$GPU python $SCRIPT \
            --dataset $DS \
            --n_train $N_TRAIN \
            --seed $SEED \
            --lr $LR \
            --output_dir $OUTPUT_DIR \
            || echo "[GPU $GPU] FAILED: $DS n=$N_TRAIN seed=$SEED"
        done
      done
    done
    echo "[GPU $GPU] All done"
}

mkdir -p $OUTPUT_DIR

run_group 0 "$DATASETS_0" > $OUTPUT_DIR/gpu0.log 2>&1 &
run_group 1 "$DATASETS_1" > $OUTPUT_DIR/gpu1.log 2>&1 &
run_group 2 "$DATASETS_2" > $OUTPUT_DIR/gpu2.log 2>&1 &
run_group 3 "$DATASETS_3" > $OUTPUT_DIR/gpu3.log 2>&1 &

echo "Launched 4 parallel GPU jobs"
echo "Logs: $OUTPUT_DIR/gpu[0-3].log"
wait
echo "=== ALL DONE ==="
