#!/bin/bash
# Run PoET GRPO fine-tuning on GPUs 4-7 (parallel with ProFam GRPO on GPUs 0-3)
set -e

export PATH="$HOME/miniconda3/bin:$PATH"
eval "$(conda shell.bash hook)"
conda activate poet

POET_DIR=/home/ubuntu/ProteinGym/proteingym/baselines/PoET
SCRIPT=/home/ubuntu/pref_opt_profam/scripts/run_grpo_poet.py
CHECKPOINT=$POET_DIR/data/poet.ckpt
REF_FILE=/home/ubuntu/ProteinGym/reference_files/DMS_substitutions.csv
DMS_FOLDER=$POET_DIR/data/DMS_ProteinGym_substitutions
MSA_FOLDER=$POET_DIR/data/msas/DMS_substitutions
OUTPUT_DIR=/home/ubuntu/pref_opt_profam/outputs_grpo_poet

# Split 8 datasets across GPUs 4-7
DATASETS_4="BLAT_ECOLX_Jacquier_2013 CALM1_HUMAN_Weile_2017"
DATASETS_5="DLG4_RAT_McLaughlin_2012 DYR_ECOLI_Thompson_2019"
DATASETS_6="P53_HUMAN_Giacomelli_2018_WT_Nutlin REV_HV1H2_Fernandes_2016"
DATASETS_7="RL40A_YEAST_Roscoe_2013 TAT_HV1BR_Fernandes_2016"

# DMS indices matching each dataset
declare -A IDX_MAP
IDX_MAP[BLAT_ECOLX_Jacquier_2013]=22
IDX_MAP[CALM1_HUMAN_Weile_2017]=27
IDX_MAP[DLG4_RAT_McLaughlin_2012]=48
IDX_MAP[DYR_ECOLI_Thompson_2019]=53
IDX_MAP[P53_HUMAN_Giacomelli_2018_WT_Nutlin]=118
IDX_MAP[REV_HV1H2_Fernandes_2016]=158
IDX_MAP[RL40A_YEAST_Roscoe_2013]=162
IDX_MAP[TAT_HV1BR_Fernandes_2016]=196

SEEDS="42 43 44"
N_TRAIN_VALUES="48 128"
LR=3e-5

run_group() {
    local GPU=$1
    local DATASETS=$2

    for DS in $DATASETS; do
      local IDX=${IDX_MAP[$DS]}
      for N_TRAIN in $N_TRAIN_VALUES; do
        for SEED in $SEEDS; do
          RESULT="$OUTPUT_DIR/$DS/n${N_TRAIN}_seed${SEED}/results.json"
          if [ -f "$RESULT" ]; then
            echo "[GPU $GPU] SKIP: $DS n=$N_TRAIN seed=$SEED"
            continue
          fi

          echo "[GPU $GPU] Running: $DS (idx=$IDX) n=$N_TRAIN seed=$SEED"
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
            --context_length 8192 \
            || echo "[GPU $GPU] FAILED: $DS n=$N_TRAIN seed=$SEED"
        done
      done
    done
    echo "[GPU $GPU] All done"
}

mkdir -p $OUTPUT_DIR

run_group 4 "$DATASETS_4" > $OUTPUT_DIR/gpu4.log 2>&1 &
run_group 5 "$DATASETS_5" > $OUTPUT_DIR/gpu5.log 2>&1 &
run_group 6 "$DATASETS_6" > $OUTPUT_DIR/gpu6.log 2>&1 &
run_group 7 "$DATASETS_7" > $OUTPUT_DIR/gpu7.log 2>&1 &

echo "Launched PoET GRPO on GPUs 4-7"
wait
echo "=== ALL DONE ==="
