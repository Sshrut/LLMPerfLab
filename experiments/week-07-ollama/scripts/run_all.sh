#!/usr/bin/env bash

set -u

ROOT=/workspace/week7-ollama

cd "$ROOT"
source "$ROOT/env.sh"

mkdir -p \
    results \
    telemetry \
    logs \
    environment \
    failures


SERVER_PID=""
TELEMETRY_PID=""

CURRENT_PARALLEL=""
CURRENT_QUEUE=""
CURRENT_CONTEXT=""


stop_telemetry() {

    if [ -n "${TELEMETRY_PID:-}" ]
    then
        kill "$TELEMETRY_PID" \
            2>/dev/null || true

        wait "$TELEMETRY_PID" \
            2>/dev/null || true
    fi

    TELEMETRY_PID=""
}


stop_server() {

    stop_telemetry

    if [ -n "${SERVER_PID:-}" ]
    then

        kill "$SERVER_PID" \
            2>/dev/null || true

        for i in $(seq 1 20)
        do

            if ! kill -0 "$SERVER_PID" \
                2>/dev/null
            then
                break
            fi

            sleep 1
        done

        kill -9 "$SERVER_PID" \
            2>/dev/null || true

        wait "$SERVER_PID" \
            2>/dev/null || true
    fi

    SERVER_PID=""

    pkill -x ollama \
        2>/dev/null || true

    sleep 2
}


cleanup_all() {

    stop_telemetry
    stop_server
}


trap cleanup_all EXIT INT TERM


wait_for_server() {

    for i in $(seq 1 120)
    do

        if curl -sf \
            http://127.0.0.1:11434/api/version \
            >/dev/null
        then
            return 0
        fi

        sleep 1
    done

    return 1
}


start_server() {

    NAME="$1"
    PARALLEL="$2"
    QUEUE="$3"
    CONTEXT="$4"


    echo
    echo "========================================"
    echo "START SERVER: $NAME"
    echo "PARALLEL=$PARALLEL"
    echo "QUEUE=$QUEUE"
    echo "CONTEXT=$CONTEXT"
    echo "========================================"


    stop_server


    CURRENT_PARALLEL="$PARALLEL"
    CURRENT_QUEUE="$QUEUE"
    CURRENT_CONTEXT="$CONTEXT"


    cat > \
        "environment/config_${NAME}.txt" <<CONFIG
name=$NAME
OLLAMA_NUM_PARALLEL=$PARALLEL
OLLAMA_MAX_QUEUE=$QUEUE
OLLAMA_CONTEXT_LENGTH=$CONTEXT
OLLAMA_FLASH_ATTENTION=1
OLLAMA_KV_CACHE_TYPE=f16
OLLAMA_MAX_LOADED_MODELS=1
OLLAMA_KEEP_ALIVE=-1
CONFIG


    env \
      OLLAMA_HOST="127.0.0.1:11434" \
      OLLAMA_MODELS="$ROOT/models" \
      OLLAMA_NUM_PARALLEL="$PARALLEL" \
      OLLAMA_MAX_QUEUE="$QUEUE" \
      OLLAMA_CONTEXT_LENGTH="$CONTEXT" \
      OLLAMA_FLASH_ATTENTION="1" \
      OLLAMA_KV_CACHE_TYPE="f16" \
      OLLAMA_MAX_LOADED_MODELS="1" \
      OLLAMA_KEEP_ALIVE="-1" \
      OLLAMA_NO_CLOUD="1" \
      OLLAMA_DEBUG="1" \
      ollama serve \
        > "logs/server_${NAME}.log" \
        2>&1 &


    SERVER_PID=$!


    echo "$SERVER_PID" \
        > "logs/server_${NAME}.pid"


    if ! wait_for_server
    then

        echo \
          "Server did not start" \
          > "failures/${NAME}_server_start.txt"

        return 1
    fi


    curl -s \
      http://127.0.0.1:11434/api/version \
      > "environment/version_${NAME}.json"


    echo "Preloading model..."


    if ! curl -sf \
      --max-time 600 \
      http://127.0.0.1:11434/api/generate \
      -d '{
        "model":"gpt-oss:20b",
        "keep_alive":-1
      }' \
      > "logs/preload_${NAME}.json"
    then

        echo \
          "Model preload failed" \
          > "failures/${NAME}_preload.txt"

        return 1
    fi


    sleep 3


    ollama ps \
      > "environment/ollama_ps_${NAME}.txt" \
      2>&1 || true


    nvidia-smi \
      > "environment/nvidia_${NAME}_loaded.txt"


    echo "Server/model ready."

    return 0
}


start_telemetry() {

    NAME="$1"

    FILE="telemetry/${NAME}.csv"


    echo \
"epoch_sec,gpu_util_pct,memory_util_pct,memory_used_mib,memory_total_mib,power_w" \
        > "$FILE"


    (
        while true
        do

            TS=$(date +%s.%N)

            ROW=$(
                nvidia-smi \
                  --query-gpu=utilization.gpu,utilization.memory,memory.used,memory.total,power.draw \
                  --format=csv,noheader,nounits \
                  2>/dev/null \
                  | head -1
            )

            echo "$TS,$ROW"

            sleep 0.5

        done

    ) >> "$FILE" &


    TELEMETRY_PID=$!
}


run_test() {

    NAME="$1"
    CONCURRENCY="$2"
    REQUESTS="$3"
    NUM_PREDICT="$4"


    echo
    echo "----------------------------------------"
    echo "TEST: $NAME"
    echo "parallel=$CURRENT_PARALLEL"
    echo "queue=$CURRENT_QUEUE"
    echo "context=$CURRENT_CONTEXT"
    echo "concurrency=$CONCURRENCY"
    echo "requests=$REQUESTS"
    echo "num_predict=$NUM_PREDICT"
    echo "----------------------------------------"


    if [ -z "${SERVER_PID:-}" ] \
       || \
       ! kill -0 "$SERVER_PID" \
           2>/dev/null
    then

        echo \
          "Server not alive before test" \
          > "failures/${NAME}_server_dead_before.txt"

        return
    fi


    ollama ps \
      > "logs/${NAME}_ollama_ps_before.txt" \
      2>&1 || true


    nvidia-smi \
      > "logs/${NAME}_nvidia_before.txt"


    date --iso-8601=seconds \
      > "logs/${NAME}_start.txt"


    start_telemetry "$NAME"


    set +e

    python scripts/load_test.py \
      --name "$NAME" \
      --parallel "$CURRENT_PARALLEL" \
      --max-queue "$CURRENT_QUEUE" \
      --num-ctx "$CURRENT_CONTEXT" \
      --concurrency "$CONCURRENCY" \
      --requests "$REQUESTS" \
      --num-predict "$NUM_PREDICT" \
      --timeout 600 \
      --output "results/${NAME}.jsonl" \
      > "logs/client_${NAME}.log" \
      2>&1

    EXIT_CODE=$?

    set -e


    stop_telemetry


    echo "$EXIT_CODE" \
      > "logs/${NAME}_exit_code.txt"


    cat "logs/client_${NAME}.log"


    ollama ps \
      > "logs/${NAME}_ollama_ps_after.txt" \
      2>&1 || true


    nvidia-smi \
      > "logs/${NAME}_nvidia_after.txt"


    date --iso-8601=seconds \
      > "logs/${NAME}_end.txt"


    if [ "$EXIT_CODE" -ne 0 ]
    then

        echo \
          "load_test exit code $EXIT_CODE" \
          > "failures/${NAME}_client_runner.txt"
    fi


    if ! kill -0 "$SERVER_PID" \
        2>/dev/null
    then

        echo \
          "Server died during test" \
          > "failures/${NAME}_server_died.txt"
    fi


    sleep 3
}


echo "========================================"
echo "WEEK 7 START"
echo "========================================"

date \
  | tee logs/week7_start.txt


nvidia-smi \
  > environment/nvidia_before_all.txt



# ==================================================
# EXPERIMENT A
#
# OLLAMA_NUM_PARALLEL=1
# Observe queueing as client concurrency rises.
# ==================================================

if start_server \
    "p1_ctx4k" \
    1 \
    512 \
    4096
then

    run_test "p1_ctx4k_c1" 1 1 64
    run_test "p1_ctx4k_c2" 2 2 64
    run_test "p1_ctx4k_c4" 4 4 64
    run_test "p1_ctx4k_c8" 8 8 64
fi



# ==================================================
# EXPERIMENT B1
#
# OLLAMA_NUM_PARALLEL=2
# ==================================================

if start_server \
    "p2_ctx4k" \
    2 \
    512 \
    4096
then

    run_test "p2_ctx4k_c1" 1 1 64
    run_test "p2_ctx4k_c2" 2 2 64
    run_test "p2_ctx4k_c4" 4 4 64
    run_test "p2_ctx4k_c8" 8 8 64
fi



# ==================================================
# EXPERIMENT B2
#
# OLLAMA_NUM_PARALLEL=4
# ==================================================

if start_server \
    "p4_ctx4k" \
    4 \
    512 \
    4096
then

    run_test "p4_ctx4k_c1" 1 1 64
    run_test "p4_ctx4k_c2" 2 2 64
    run_test "p4_ctx4k_c4" 4 4 64
    run_test "p4_ctx4k_c8" 8 8 64
fi



# ==================================================
# EXPERIMENT C
#
# Context capacity × parallelism.
#
# Compare:
#   4K × parallel 1/4   (already captured above)
# with
#   16K × parallel 1/4
# ==================================================

if start_server \
    "p1_ctx16k" \
    1 \
    512 \
    16384
then

    run_test "p1_ctx16k_c1" 1 1 64
fi


if start_server \
    "p4_ctx16k" \
    4 \
    512 \
    16384
then

    run_test "p4_ctx16k_c4" 4 4 64
fi



# ==================================================
# EXPERIMENT D
#
# Intentional queue overload.
#
# One running request.
# Queue limit = 2.
# Eight simultaneous requests.
#
# Some HTTP 503s are EXPECTED.
# ==================================================

if start_server \
    "queue_p1_q2_ctx4k" \
    1 \
    2 \
    4096
then

    run_test \
      "queue_p1_q2_ctx4k_c8" \
      8 \
      8 \
      256
fi



stop_server


nvidia-smi \
  > environment/nvidia_after_all.txt


date \
  | tee logs/week7_end.txt


echo
echo "========================================"
echo "WEEK 7 COMPLETE"
echo "========================================"

