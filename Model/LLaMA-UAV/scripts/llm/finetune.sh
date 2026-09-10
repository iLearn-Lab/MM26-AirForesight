#!/bin/bash

GPUS=4
EPOCHS=2
BASE_BATCH=128
batch_size=$((BASE_BATCH / GPUS))

start_gpu=4
end_gpu=$((start_gpu + GPUS -1))
gpu_ids=$(seq -s, $start_gpu $end_gpu)

semmap_weight_bg=0.5
semmap_weight_semantic=1.0

semmap_weights=$(python3 -c "print(' '.join([str($semmap_weight_bg)] + [str($semmap_weight_semantic)]*19))")


output_dir="../../work_dirs/Airforesight-final-bs${batch_size}-${GPUS}gpu-ep${EPOCHS}"

log_dir="${output_dir}/logs"
mkdir -p "${log_dir}"
log_file="${log_dir}/train_$(date +%Y%m%d_%H%M%S).log"

ROOT_DIR=$(pwd)
data_path=$ROOT_DIR/../../data/uav_dataset/trainset.json
dataset_path=$ROOT_DIR/../../data/train_dataset/
deepspeed_config=$ROOT_DIR/scripts/zero2.json
master_port=$((10000 + RANDOM % 50000))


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
    --pred_waypoint True \
    --pretrain_checkpoint_path $ROOT_DIR/../../work_dirs/baseline-bs32-4gpu-ep2-collectData-skipScene \
    --use_history_images False \
    --history_token_num 17 \
    --pred_map_mask True \
    --semantic_map_mask_class_weights $semmap_weights \
    --freeze_semantic_map_position_embedding True \
    --semantic_map_size 224 \
    --num_semantic_map_token 9 \
    --semantic_map_mask_loss_scale 0.5 \
    --num_semantic_map_mask_classes 20 \
    --use_custom_causal_mask True \
    --pred_next_waypoint_mask True \
    --next_waypoint_mask_loss_scale 0.5 \
    --pred_future_map_mask True \
    --use_mask_prompt True \
    --map_mask_prompt_text "First, imagine the current semantic top-down map, and mentally plan the agent's intended trajectory on this map:" \
    --future_map_mask_prompt_text "Finally, imagine the future semantic map after executing this planned trajectory:" \
    --unfreeze_qformer True \
    --lr_multi "vlm_att_encoder:0.2\\vlm_att_ln:0.2\\vlm_att_query:0.2" \
    --lr_multi_mode "ratio" \
    --adam_beta2 0.95 \
    --use_angle_and_norm_loss True \
    --use_aligned_topdown_map True \
    --use_trajectory_direction_constraint True \
    --trajectory_direction_constraint_loss_scale 0.001 \
    2>&1 | tee "${log_file}"

    # --pred_student_waypoint True \
    # --student_waypoint_feature_loss_type "mse" \
    # --student_waypoint_feature_loss_scale 0.01 \
    # --student_waypoint_loss_scale 0.01 \
    # --use_trajectory_direction_constraint False \
    # --trajectory_direction_constraint_loss_scale 1.0 \
    # --dagger_data_path $ROOT_DIR/../../data/uav_dataset/dagger_set.json \
    # --dagger_dataset_dir $ROOT_DIR/../../data/dagger_data/ \
    # --max_grad_norm 50 \
    # --max_grad_norm 50 \
    # --lr_multi "vlm_att:0.1\\semantic:0.1\\history:0.1\\mm_projector:0.1" \
    # --lr_multi "vlm_att:1e-4\\waypoint_emb:1e-6\\waypoints_fc:1e-6\\waypoints_output:1e-6\\lora:1e-4\\mm_projector:1e-4" \