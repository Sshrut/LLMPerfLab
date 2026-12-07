#!/usr/bin/env bash

set -u

ROOT=/workspace/week5-bad-server
cd "$ROOT"

source "$ROOT/env.sh"

mkdir -p \
    results \
    telemetry \
    logs \
    failures \
    environment

export PYTHONUNBUFFERED=1

SERVER_PID=""
GPU_PID=""


cleanup_gpu() {
    if [ -n "${GPU_PID:-}" ]; then
        kill "$GPU_PID" 2>/dev/null || true
        wait "$GPU_PID" 2>/dev/null || true
        GPU_PID=""
    fi
}


cleanup_server() {
    if [ -n "${SERVER_PID:-}" ]; then
        kill "$SERVER_PID" 2>/dev/null || true
        wait "$SERVER_PID" 2>/dev/null || true
        SERVER_PID=""
    fi
}


cleanup() {
    cleanup_gpu
    cleanup_server
}


trap cleanup EXIT INT TERM


echo "========================================"
echo "WEEK 5 START"
echo "========================================"

date | tee logs/experiment_start.txt


# ==================================================
# Start server
# ==================================================

echo
echo "Starting server..."

uvicorn scripts.server:app \
    --host 0.0.0.0 \
    --port 8000 \
    --workers 1 \
    > logs/server.log \
    2>&1 &

SERVER_PID=$!

echo "$SERVER_PID" > logs/server.pid


# ==================================================
# Wait until server/model is ready
# ==================================================

echo "Waiting for server/model..."

SERVER_READY=0

for i in $(seq 1 300)
do
    if curl -s \
        http://127.0.0.1:8000/health \
        > /dev/null
    then
        SERVER_READY=1
        break
    fi

    if ! kill -0 "$SERVER_PID" 2>/dev/null
    then
        echo "Server exited during startup."
        tail -100 logs/server.log
        exit 1
    fi

    sleep 2
done


if [ "$SERVER_READY" -ne 1 ]; then
    echo "Server did not become ready."
    tail -100 logs/server.log
    exit 1
fi


echo "SERVER READY"


nvidia-smi \
    > environment/nvidia_smi_model_loaded.txt


# ==================================================
# Warmup
# ==================================================

echo
echo "Running warmup..."

curl -s \
    -X POST \
    http://127.0.0.1:8000/generate-threaded \
    -H "Content-Type: application/json" \
    -d '{
        "request_id": -1,
        "prompt": "Warm up the language model.",
        "max_new_tokens": 16
    }' \
    > logs/warmup_response.json


echo
echo "Warmup complete."


# ==================================================
# GPU telemetry
# ==================================================

start_gpu_monitor() {

    NAME="$1"

    FILE="$ROOT/telemetry/${NAME}.csv"

    echo \
"timestamp,gpu_util_pct,memory_util_pct,memory_used_mib,memory_total_mib,power_w" \
        > "$FILE"

    (
        while true
        do
            TS=$(date --iso-8601=seconds)

            DATA=$(nvidia-smi \
                --query-gpu=utilization.gpu,utilization.memory,memory.used,memory.total,power.draw \
                --format=csv,noheader,nounits \
                | head -n 1 \
                | sed 's/, /,/g')

            echo "${TS},${DATA}"

            sleep 0.5
        done
    ) >> "$FILE" &

    GPU_PID=$!
}


run_test() {

    NAME="$1"
    ENDPOINT="$2"
    CONCURRENCY="$3"
    REQUESTS="$4"

    echo
    echo "========================================"
    echo "TEST: $NAME"
    echo "Endpoint: $ENDPOINT"
    echo "Concurrency: $CONCURRENCY"
    echo "Requests: $REQUESTS"
    echo "========================================"


    if ! kill -0 "$SERVER_PID" 2>/dev/null
    then
        echo "Server is no longer running." \
            | tee "failures/${NAME}_server_dead.txt"

        return 1
    fi


    nvidia-smi \
        > "logs/${NAME}_gpu_before.txt"


    date --iso-8601=seconds \
        > "logs/${NAME}_start.txt"


    start_gpu_monitor "$NAME"


    python scripts/load_test.py \
        --endpoint "$ENDPOINT" \
        --concurrency "$CONCURRENCY" \
        --requests "$REQUESTS" \
        --output-tokens 64 \
        --output "results/${NAME}.jsonl" \
        > "logs/${NAME}.log" \
        2>&1

    EXIT_CODE=$?


    cleanup_gpu


    date --iso-8601=seconds \
        > "logs/${NAME}_end.txt"


    echo "$EXIT_CODE" \
        > "logs/${NAME}_exit_code.txt"


    nvidia-smi \
        > "logs/${NAME}_gpu_after.txt"


    cat "logs/${NAME}.log"


    if [ "$EXIT_CODE" -ne 0 ]; then
        echo \
            "Client experiment exited with code $EXIT_CODE" \
            > "failures/${NAME}.txt"
    fi


    if ! kill -0 "$SERVER_PID" 2>/dev/null
    then
        echo \
            "Server died during $NAME" \
            > "failures/${NAME}_server_crash.txt"

        return 1
    fi


    sleep 3

    return 0
}


# ==================================================
# Experiment A
# async def + blocking model.generate
# ==================================================

run_test \
    async_c1 \
    /generate-async-blocking \
    1 \
    1

run_test \
    async_c4 \
    /generate-async-blocking \
    4 \
    4

run_test \
    async_c16 \
    /generate-async-blocking \
    16 \
    16


# ==================================================
# Experiment B
# threaded independent generate calls
# ==================================================

run_test \
    threaded_c1 \
    /generate-threaded \
    1 \
    1

run_test \
    threaded_c2 \
    /generate-threaded \
    2 \
    2

run_test \
    threaded_c4 \
    /generate-threaded \
    4 \
    4

run_test \
    threaded_c8 \
    /generate-threaded \
    8 \
    8

run_test \
    threaded_c16 \
    /generate-threaded \
    16 \
    16

run_test \
    threaded_c32 \
    /generate-threaded \
    32 \
    32


# ==================================================
# Overload / flood
# ==================================================

if kill -0 "$SERVER_PID" 2>/dev/null
then

    run_test \
        threaded_c100 \
        /generate-threaded \
        100 \
        100

else

    echo \
        "Skipped c100 because server was already dead." \
        > failures/threaded_c100_skipped.txt

fi


echo
echo "========================================"
echo "TESTS FINISHED"
echo "========================================"


nvidia-smi \
    > environment/nvidia_smi_before_server_stop.txt


cleanup_server


sleep 2


nvidia-smi \
    > environment/nvidia_smi_after_server_stop.txt


date | tee logs/experiment_end.txt

echo "WEEK 5 COMPLETE"

