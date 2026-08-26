#!/bin/bash

GPUS=4
EPOCHS=2
BASE_BATCH=128
batch_size=$((BASE_BATCH / GPUS))

start_gpu=0
end_gpu=$((start_gpu + GPUS -1))
gpu_ids=$(seq -s, $start_gpu $end_gpu)

output_dir="../../work_dirs/baseline-bs${batch_size}-${GPUS}gpu-ep${EPOCHS}"

ROOT_DIR=$(pwd)
data_path=$ROOT_DIR/../../data/uav_dataset/trainset.json
dataset_path=$ROOT_DIR/../../data/train_dataset/
deepspeed_config=$ROOT_DIR/scripts/zero2.json
master_port=$((10000 + RANDOM % 50000))

log_dir="${output_dir}/logs"
mkdir -p "${log_dir}"
log_file="${log_dir}/train_$(date +%Y%m%d_%H%M%S).log"


export PYTHONPATH=$ROOT_DIR:$ROOT_DIR/../..
deepspeed \
    --include localhost:${gpu_ids} \
    --master_port $master_port \
    $ROOT_DIR/llamavid/train/train_uav/train_uav_notice.py \
    --data_path $data_path \
    --dataset_path $dataset_path \
    --output_dir $output_dir \
    --version imgsp_uav \
    --is_multimodal True \
    --model_max_length 2048 \
    --model_name_or_path $ROOT_DIR/../../model_zoo/LLM/vicuna-7b-v1.5 \
    --vision_tower $ROOT_DIR/../../model_zoo/LAVIS/eva_vit_g.pth \
    --image_processor $ROOT_DIR/llamavid/processor/clip-patch14-224 \
    --mm_projector_type mlp2x_gelu \
    --mm_vision_select_layer -2 \
    --mm_use_im_start_end False \
    --mm_use_im_patch_token False \
    --bert_type "qformer_pretrain_freeze" \
    --pretrain_qformer $ROOT_DIR/../../model_zoo/LAVIS/instruct_blip_vicuna7b_trimmed.pth \
    --num_query 32 \
    --deepspeed $deepspeed_config \
    --num_train_epochs $EPOCHS \
    --per_device_train_batch_size $batch_size \
    --per_device_eval_batch_size 1 \
    --gradient_accumulation_steps 2 \
    --learning_rate 5e-4 \
    --weight_decay 0. \
    --warmup_ratio 0.03 \
    --lr_scheduler_type "cosine" \
    --bf16 True \
    --tf32 True \
    --gradient_checkpointing True \
    --dataloader_num_workers 8 \
    --evaluation_strategy "no" \
    --save_strategy "steps" \
    --save_steps 500 \
    --save_total_limit 1 \
    --logging_steps 1 \
    --report_to wandb \
    --tune_mm_mlp_adapter True \
    --tune_waypoint_predictor True \
    --video_fps 1 \
    --compress_type "mean" \
    --lora_enable True \
    --lazy_preprocess True \
    --dataset_type "collect" \
    --skip_map_names "London_Street", "BrushifyCountryRoads" \
    --unfreeze_qformer False \
    --use_angle_and_norm_loss True \
    2>&1 | tee "${log_file}"