#!/bin/bash

# ROOT_DIR='/path/to/your/root/eval/result/dir' # ROOT_DIR="./closeloop_eval/"
# ANALYSIS_LIST="eval dir list" # ANALYSIS_LIST="baseline baseline2"
# PATH_TYPE_LIST="full easy hard" # full easy hard

# ROOT_DIR='./test_weights/llama-uav-7b'
MODEL_NAME=${1:-baseline-his_1token-bs32-4gpu-ep2}
ROOT_DIR='./work_dirs/'$MODEL_NAME
PATH_TYPE_LIST="full easy hard"
# ANALYSIS_LIST="eval_test_results_unseen"
# DOMAIN_FILTER_LIST="unseen_scene unseen_object"
ANALYSIS_LIST="eval_test_results"
DOMAIN_FILTER_LIST="seen"

# CUDA_VISIBLE_DEVICES=0 python3 ./AirVLN/utils/metric.py \
CUDA_VISIBLE_DEVICES=0 python3 ./utils/metric.py \
    --root_dir $ROOT_DIR \
    --analysis_list $ANALYSIS_LIST \
    --path_type_list $PATH_TYPE_LIST \
    --domain_filter_list $DOMAIN_FILTER_LIST > "$ROOT_DIR/result.txt" 2>&1

