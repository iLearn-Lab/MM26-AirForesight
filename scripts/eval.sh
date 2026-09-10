#!/bin/bash

ROOT_DIR=$(cd "$(dirname "$0")"/.. && pwd)
echo "[Info] ROOT_DIR set to: $ROOT_DIR"

USER_NAME=$(whoami)
echo "[Info] USER_NAME set to: $USER_NAME"

# === 位置参数（带默认值）===
# $1: model_name (默认 baseline-bs32-4gpu-ep2)
# $2: BASE_GPU_ID (默认 0)
# $3: BASE_SERVER_PORT (默认 25000)
# $4: NUM_CLIENTS (默认 1)
model_name=${1:-finetune-predmask-skipScene-bs32-4gpu-ep2-collectData}
BASE_GPU_ID=${2:-0}
BASE_SERVER_PORT=${3:-25000}
NUM_CLIENTS=${4:-4}

echo "[Args] model_name=$model_name, BASE_GPU_ID=$BASE_GPU_ID, BASE_SERVER_PORT=$BASE_SERVER_PORT, NUM_CLIENTS=$NUM_CLIENTS"


MODEL_PATH=$ROOT_DIR/work_dirs/$model_name
TRAG_MODEL_PATH=$ROOT_DIR/test_weights/traveluav-traj-model
MODEL_DIR=$ROOT_DIR/Model/LLaMA-UAV
DATASET_PATH=$ROOT_DIR/data/train_dataset
# DATASET_PATH=$ROOT_DIR/data/train_dataset_new
EVAL_JSON_PATH=$ROOT_DIR/data/uav_dataset/seen_valset.json

BASE_DDP_PORT=80005
LOCK_FILE="$MODEL_PATH/.run_lock"

mkdir -p "$MODEL_PATH/pids"

if [ -f "$LOCK_FILE" ]; then
    echo "[Error] 已有脚本在运行，检测到锁文件：$LOCK_FILE"
    exit 1
fi
touch "$LOCK_FILE"

wait_for_port() {
    local port=$1
    local timeout=${2:-30}
    for ((i=0; i<$timeout; i++)); do
        if lsof -iTCP:"$port" -sTCP:LISTEN -t >/dev/null ; then
            return 0
        fi
        sleep 1
    done
    return 1
}

start_server() {
    local port=$1
    echo "[Server:$port] 尝试启动服务端"
    echo "[Debug] === start_server 被调用 port=$port ==="

    if lsof -iTCP:"$port" -sTCP:LISTEN -t >/dev/null ; then
        echo "[Server:$port] 警告：端口已被占用，跳过服务端启动。"
        return 1
    fi

    python "$ROOT_DIR/airsim_plugin/AirVLNSimulatorServerTool.py" --port "$port" > >(sed "s/^/[Server:$port] /") 2>&1 &
    echo $! > "$MODEL_PATH/pids/server_${port}.pid"
    return 0
}

start_client() {
    local client_id=$1
    local gpu_id=$2
    local server_port=$3
    local ddp_port=$4
    local total_clients=$5
    echo "[Debug] === start_client 被调用 client_id=$client_id ==="

    echo "[Client:$client_id] 等待服务端端口 $server_port 开放..."
    if ! wait_for_port "$server_port" 30; then
        echo "[Client:$client_id] 错误：端口 $server_port 未能在 30 秒内监听，跳过该客户端。"
        return 1
    fi

    # 启动客户端
    echo "[Client:$client_id] 启动客户端, GPU: $gpu_id, 服务端端口: $server_port, DDP端口: $ddp_port"
    (
        CUDA_VISIBLE_DEVICES=$gpu_id python -u "$ROOT_DIR/src/vlnce_src/eval.py" \
            --run_type eval \
            --name TravelLLM \
            --gpu_id "$gpu_id" \
            --model_path "$MODEL_PATH" \
            --traj_model_path "$TRAG_MODEL_PATH" \
            --simulator_tool_port "$server_port" \
            --DDP_MASTER_PORT "$ddp_port" \
            --batchSize 1 \
            --always_help True \
            --use_gt True \
            --maxWaypoints 200 \
            --dataset_path "$DATASET_PATH" \
            --eval_save_path "$MODEL_PATH/eval_test_results" \
            --model_base "$ROOT_DIR/model_zoo/LLM/vicuna-7b-v1.5" \
            --vision_tower "$ROOT_DIR/model_zoo/LAVIS/eva_vit_g.pth" \
            --image_processor "$MODEL_DIR/llamavid/processor/clip-patch14-224" \
            --eval_json_path "$EVAL_JSON_PATH" \
            --map_spawn_area_json_path "$ROOT_DIR/data/meta/map_spawnarea_info.json" \
            --object_name_json_path "$ROOT_DIR/data/meta/object_description.json" \
            --groundingdino_config "$ROOT_DIR/tools_generate_map/tools/GroundingDINO/groundingdino/config/GroundingDINO_SwinT_OGC.py" \
            --groundingdino_model_path "$ROOT_DIR/tools_generate_map/tools/GroundingDINO/groundingdino_swint_ogc.pth" \
            --client_id "$client_id" \
            --total_clients "$total_clients" \
            --use_history_images False \
            --pred_map_mask True \
            --num_semantic_map_token 9 \
            --use_custom_causal_mask True \
            --pred_future_map_mask True \
            --use_mask_prompt True \
            --map_mask_prompt_text "First, imagine the current semantic top-down map, and mentally plan the agent’s intended trajectory on this map:" \
            --future_map_mask_prompt_text "Finally, imagine the future semantic map after executing this planned trajectory:" \
            --eval_only_easy False \
            > >(sed "s/^/[Client:$client_id] /") 2>&1
    ) &
    # --eval_only_easy True \
    echo $! > "$MODEL_PATH/pids/client_${client_id}.pid"
}

cleanup() {
    echo "[Info] 正在清理所有进程..."
    for pid_file in "$MODEL_PATH/pids/"*.pid; do
        if [ -f "$pid_file" ]; then
            pid=$(cat "$pid_file")
            echo "停止进程 $pid_file (PID: $pid)"
            kill -9 "$pid" 2>/dev/null || true

            if [[ "$pid_file" == *client_* ]]; then
                client_id=$(basename "$pid_file" | sed 's/client_\(.*\)\.pid/\1/')
                server_port=$((BASE_SERVER_PORT + client_id * 1000))
                echo "[Client:$client_id] 清理 Server:$server_port..."
                ps aux | grep 'AirVLNSimulatorServerTool.py' | grep "$server_port" | grep -v grep | awk '{print $2}' | xargs -r kill -9
            fi

            rm -f "$pid_file"
        fi
    done
    rm -f "$LOCK_FILE"
    ps -u "$USER_NAME" -f | grep airsim_plugin | grep -v grep | awk '{print $2}' | xargs -r kill -9
    ps -u "$USER_NAME" -f | grep simulators | grep -v grep | awk '{print $2}' | xargs -r kill -9
    ps -u "$USER_NAME" -f | grep vlnce_src | grep -v grep | awk '{print $2}' | xargs -r kill -9
    echo "[Info] 清理完成"
    exit 0
}

trap cleanup EXIT SIGINT SIGTERM

main() {
    for ((client_idx=0; client_idx<NUM_CLIENTS; client_idx++)); do
        echo ">>>> client_idx=$client_idx before"

        gpu_id=$((BASE_GPU_ID + client_idx))
        server_port=$((BASE_SERVER_PORT + client_idx * 1000))
        ddp_port=$((BASE_DDP_PORT + client_idx))

        echo "[Main] client_idx=$client_idx, gpu_id=$gpu_id, server_port=$server_port"
        echo "[Main] 正在启动 Client:$client_idx"

        if start_server "$server_port"; then
            echo "[Main] 服务端启动成功，准备启动客户端 $client_idx"
            start_client "$client_idx" "$gpu_id" "$server_port" "$ddp_port" "$NUM_CLIENTS"
        else
            echo "[Main] Client:$client_idx 的服务端未能成功启动，客户端跳过启动"
        fi

        echo "[Main] Client:$client_idx 执行结束"
    done
    wait
}

main
