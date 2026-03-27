#!/bin/bash

# Path to the sigmoid head training configs. Example: "configs/train_head_only.yaml"
TRAIN_CONFIG=$1  
# Path to the training data configs. Example: "configs/tulu3_data.yaml" for olmo or "configs/towerblocks_data.yaml" for tower
TRAIN_DATA_CONFIG=$2 
# Path to the batch configs (depending on GPU size). Example: "configs/batch_size_H100.yaml"
BATCH_CONFIG=$3 
# Path to base model configs. Example: "configs/model.yaml"
MODEL_CONFIG=$4  
# Weight and Biases run ID (optional). Can pass in a pre-existing ID to continue training from checkpoint
WANDB_RUN_ID=$5  

# List of test datasets to test QE on self-generated outputs
declare -a TEST_GENERATE_DATA_CONFIGS=( "configs/paracrawl_data.yaml" "configs/wmt24_data.yaml" "configs/pawsx.yaml" )
# List of test datasets to test QE on pre-existing outputs with forced decoding
declare -a TEST_SCORE_DATA_CONFIGS=( "configs/wmt24_enzh_FD_allmt.yaml" "configs/wmt24_ende_FD_allmt.yaml" "configs/pawsx.yaml" )

if [ -z "$WANDB_RUN_ID" ]; then
    WANDB_RUN_ID=$(date +%s%N)
fi

mkdir -p output/${WANDB_RUN_ID}


echo "Training starts..."
python train_sigmoid_head.py \
    --config-file-path ${TRAIN_CONFIG} ${BATCH_CONFIG} ${TRAIN_DATA_CONFIG} ${MODEL_CONFIG} \
    --wandb-run-id ${WANDB_RUN_ID}

# Inference and test on self-generated outputs
for TEST_GENERATE_DATA_CONFIG in "${TEST_GENERATE_DATA_CONFIGS[@]}"; do
    echo "Inference starts..."
    python inference_sigmoid_head.py \
        --config-file-path "configs/generate_and_eval.yaml" ${BATCH_CONFIG} ${TEST_GENERATE_DATA_CONFIG} ${MODEL_CONFIG} \
        --wandb-run-id ${WANDB_RUN_ID}

    echo "Evaluation starts..."
    python evaluate.py \
        --config-file-path "configs/generate_and_eval.yaml" ${TEST_GENERATE_DATA_CONFIG} \
        --wandb-run-id ${WANDB_RUN_ID}
done

# Inference and test on pre-existing outputs with forced decoding
for TEST_SCORE_DATA_CONFIG in "${TEST_SCORE_DATA_CONFIGS[@]}"; do
    echo "Inference starts..."
    python inference_sigmoid_head.py \
        --config-file-path "configs/force_decoding_and_eval.yaml" ${BATCH_CONFIG} ${TEST_SCORE_DATA_CONFIG} ${MODEL_CONFIG} \
        --wandb-run-id ${WANDB_RUN_ID}

    echo "Evaluation starts..."
    python evaluate.py \
        --config-file-path "configs/force_decoding_and_eval.yaml" ${TEST_SCORE_DATA_CONFIG} \
        --wandb-run-id ${WANDB_RUN_ID}
done