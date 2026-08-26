#!/bin/bash

set -u
set -o pipefail

ROOT_DIR=$(cd "$(dirname "$0")"/.. && pwd)
MODEL_NAME=${1:-baseline-bs32-4gpu-ep2}
BASE_GPU_ID=${2:-0}
BASE_SERVER_PORT=${3:-25000}
NUM_CLIENTS=${4:-4}

CMD=(bash "$ROOT_DIR/scripts/eval.sh" "$MODEL_NAME" "$BASE_GPU_ID" "$BASE_SERVER_PORT" "$NUM_CLIENTS")

PID_DIR="$ROOT_DIR/work_dirs/$MODEL_NAME/pids"
SLEEP_INTERVAL=5
MAX_RESTART_COUNT=5

EVAL_PID=""
restart_count=0

cleanup_eval() {
    if [[ -n "$EVAL_PID" ]]; then
        if kill -0 "$EVAL_PID" 2>/dev/null; then
            echo "[Monitor] 停止 eval.sh (PID: $EVAL_PID)"
            kill -TERM "$EVAL_PID" 2>/dev/null || true
            wait "$EVAL_PID" 2>/dev/null || true
        fi
        EVAL_PID=""
    fi
}

trap cleanup_eval EXIT INT TERM

shopt -s nullglob

while true; do
    echo "[Monitor] 启动 eval.sh: ${CMD[*]}"
    "${CMD[@]}" &
    EVAL_PID=$!
    restart_needed=false

    echo "[Monitor] eval.sh PID: $EVAL_PID，等待客户端进程..."
    while kill -0 "$EVAL_PID" 2>/dev/null; do
        client_pid_files=("$PID_DIR"/client_*.pid)

        if (( ${#client_pid_files[@]} >= NUM_CLIENTS )); then
            break
        fi

        sleep "$SLEEP_INTERVAL"
    done

    if ! kill -0 "$EVAL_PID" 2>/dev/null; then
        wait "$EVAL_PID"
        exit_code=$?
        echo "[Monitor] eval.sh 已结束，退出码 $exit_code"
        exit "$exit_code"
    fi

    echo "[Monitor] 开始监控客户端进程..."

    while kill -0 "$EVAL_PID" 2>/dev/null; do
        for pid_file in "$PID_DIR"/client_*.pid; do
            [[ -f "$pid_file" ]] || continue
            client_id=$(basename "$pid_file" | sed 's/client_\([0-9]*\)\.pid/\1/')
            pid=$(tr -d ' \n\t' < "$pid_file")

            if [[ -z "$pid" ]]; then
                echo "[Monitor] 警告：$pid_file 内容为空"
                continue
            fi

            if ! kill -0 "$pid" 2>/dev/null; then
                echo "[Monitor] 检测到 Client:$client_id (PID: $pid) 终止，准备重启 eval.sh"
                restart_needed=true
                break
            fi
        done

        if [[ "$restart_needed" == true ]]; then
            break
        fi

        sleep "$SLEEP_INTERVAL"
    done

    if kill -0 "$EVAL_PID" 2>/dev/null; then
        cleanup_eval
    else
        wait "$EVAL_PID"
    fi

    if [[ "$restart_needed" == true ]]; then
        restart_count=$((restart_count + 1))
        if (( restart_count > MAX_RESTART_COUNT )); then
            echo "[Monitor] 已达到最大重启次数 ($MAX_RESTART_COUNT)，不再重启"
            exit 1
        fi
        echo "[Monitor] 将在 5 秒后重启 eval.sh (第 $restart_count/$MAX_RESTART_COUNT 次重启)"
        sleep 5
        continue
    fi

    echo "[Monitor] eval.sh 已正常结束，不再重启"
    break
done

exit 0

