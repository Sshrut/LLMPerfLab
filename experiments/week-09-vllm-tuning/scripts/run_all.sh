#!/usr/bin/env bash

set -u -o pipefail

ROOT=/workspace/week9-vllm
VENV=/workspace/week9-venv

MODEL=openai/gpt-oss-20b
PORT=8000

export HF_HOME=/workspace/hf_cache
export MODEL
export VLLM_URL="http://127.0.0.1:${PORT}"

source "$VENV/bin/activate"

SERVER_PID=""


stop_server() {

  if [[ -n "${SERVER_PID:-}" ]] \
     && kill -0 "$SERVER_PID" 2>/dev/null
  then

    kill "$SERVER_PID" 2>/dev/null || true

    for _ in $(seq 1 60)
    do

      kill -0 "$SERVER_PID" 2>/dev/null \
        || break

      sleep 1

    done

    kill -9 "$SERVER_PID" \
      2>/dev/null || true

  fi

  pkill -f \
    "vllm serve ${MODEL}" \
    2>/dev/null || true

  SERVER_PID=""

  sleep 2
}


wait_server() {

  local name="$1"

  for _ in $(seq 1 900)
  do

    if curl -fsS \
      "http://127.0.0.1:${PORT}/health" \
      >/dev/null 2>&1
    then

      curl -sS \
        "http://127.0.0.1:${PORT}/metrics" \
        > "$ROOT/environment/${name}_startup_metrics.txt" \
        || true

      nvidia-smi \
        > "$ROOT/environment/${name}_loaded_nvidia.txt"

      return 0

    fi


    if [[ -n "${SERVER_PID:-}" ]] \
       && ! kill -0 "$SERVER_PID" 2>/dev/null
    then

      echo "SERVER FAILED: $name"

      tail -n 200 \
        "$ROOT/logs/server_${name}.log" \
        || true

      return 1
    fi

    sleep 1

  done

  return 1
}


start_server() {

  local name="$1"

  shift

  stop_server

  {
    printf 'vllm serve %q ' "$MODEL"

    printf '%q ' \
      --host 127.0.0.1 \
      --port "$PORT" \
      --generation-config vllm \
      --enable-request-id-headers \
      --enable-logging-iteration-details \
      --jit-monitor-mode warn \
      "$@"

    printf '\n'

  } > "$ROOT/environment/server_${name}.command.txt"


  vllm serve "$MODEL" \
    --host 127.0.0.1 \
    --port "$PORT" \
    --generation-config vllm \
    --enable-request-id-headers \
    --enable-logging-iteration-details \
    --jit-monitor-mode warn \
    "$@" \
    > "$ROOT/logs/server_${name}.log" \
    2>&1 &


  SERVER_PID=$!

  echo "$SERVER_PID" \
    > "$ROOT/logs/server_${name}.pid"


  if ! wait_server "$name"
  then

    echo \
      "startup failure" \
      > "$ROOT/failures/server_${name}.txt"

    return 1
  fi
}


warmup() {

  local name="$1"
  local requests="$2"
  local inputs="$3"
  local outputs="$4"

  echo "Warmup: $name"

  python "$ROOT/scripts/loadgen.py" \
    --out "$ROOT/warmup/${name}.jsonl" \
    --requests "$requests" \
    --input-tokens "$inputs" \
    --output-tokens "$outputs" \
    --request-rate inf \
    --max-client-concurrency "$requests" \
    > "$ROOT/logs/warmup_${name}.log" \
    2>&1 || true

  sleep 3
}


run_test() {

  local name="$1"

  shift

  echo
  echo "RUNNING: $name"
  echo


  curl -sS \
    "http://127.0.0.1:${PORT}/metrics" \
    > "$ROOT/telemetry/${name}_metrics_before.txt" \
    || true

  nvidia-smi \
    > "$ROOT/telemetry/${name}_nvidia_before.txt"


  date -Is \
    > "$ROOT/telemetry/${name}_start.txt"


  python "$ROOT/scripts/monitor_system.py" \
    --out "$ROOT/telemetry/${name}_system.csv" \
    --interval 0.5 &

  local sys_pid=$!


  python "$ROOT/scripts/monitor_vllm.py" \
    --out "$ROOT/telemetry/${name}_vllm.csv" \
    --interval 0.5 &

  local metrics_pid=$!


  python "$ROOT/scripts/loadgen.py" \
    --out "$ROOT/results/${name}.jsonl" \
    "$@" \
    > "$ROOT/logs/client_${name}.log" \
    2>&1

  local rc=$?


  kill \
    "$sys_pid" \
    "$metrics_pid" \
    2>/dev/null || true

  wait "$sys_pid" \
    2>/dev/null || true

  wait "$metrics_pid" \
    2>/dev/null || true


  date -Is \
    > "$ROOT/telemetry/${name}_end.txt"


  echo "$rc" \
    > "$ROOT/logs/client_${name}.exitcode"


  curl -sS \
    "http://127.0.0.1:${PORT}/metrics" \
    > "$ROOT/telemetry/${name}_metrics_after.txt" \
    || true


  nvidia-smi \
    > "$ROOT/telemetry/${name}_nvidia_after.txt"


  if [[ "$rc" -ne 0 ]]
  then

    echo \
      "client exit code: $rc" \
      > "$ROOT/failures/${name}.txt"

  fi

  sleep 3
}


trap stop_server EXIT INT TERM


##################################################
#
# A — REQUEST-RATE SATURATION
#
##################################################

start_server A_rate \
  --max-model-len 32768 \
  --gpu-memory-utilization 0.90 \
  --max-num-seqs 64 \
  --max-num-batched-tokens 2048 \
  --enable-chunked-prefill \
  --no-enable-prefix-caching \
  || exit 1


warmup \
  A_rate \
  32 \
  2048 \
  64


for rate in 0.5 1 2 4 6 8 12 16
do

  safe_rate=$(echo "$rate" | tr '.' '_')

  run_test \
    "A_rate_${safe_rate}" \
    --requests 32 \
    --input-tokens 2048 \
    --output-tokens 256 \
    --request-rate "$rate" \
    --max-client-concurrency 128

done


##################################################
#
# B — MAX_NUM_SEQS SWEEP
#
##################################################

for seqs in 8 16 32 64
do

  start_server "B_seqs_${seqs}" \
    --max-model-len 32768 \
    --gpu-memory-utilization 0.90 \
    --max-num-seqs "$seqs" \
    --max-num-batched-tokens 2048 \
    --enable-chunked-prefill \
    --no-enable-prefix-caching \
    || exit 1


  warmup \
    "B_seqs_${seqs}" \
    64 \
    128 \
    16


  run_test \
    "B_seqs_${seqs}" \
    --requests 64 \
    --input-tokens 2048 \
    --output-tokens 256 \
    --request-rate inf \
    --max-client-concurrency 64

done


##################################################
#
# C — MAX_NUM_BATCHED_TOKENS SWEEP
#
# Mixed workload:
# alternating 1K / 16K prompts.
#
##################################################

for tokens in 512 1024 2048 4096 8192
do

  start_server "C_tokens_${tokens}" \
    --max-model-len 32768 \
    --gpu-memory-utilization 0.90 \
    --max-num-seqs 32 \
    --max-num-batched-tokens "$tokens" \
    --enable-chunked-prefill \
    --no-enable-prefix-caching \
    || exit 1


  warmup \
    "C_tokens_${tokens}" \
    8 \
    "1024,16384" \
    32


  run_test \
    "C_tokens_${tokens}" \
    --requests 24 \
    --input-tokens "1024,16384" \
    --output-tokens 256 \
    --request-rate 4 \
    --max-client-concurrency 64

done


##################################################
#
# D — KV CACHE SIZE SWEEP
#
##################################################

for kv in 1G 2G 4G 8G
do

  safe_kv=$(echo "$kv" | tr '[:upper:]' '[:lower:]')


  start_server "D_kv_${safe_kv}" \
    --max-model-len 8192 \
    --kv-cache-memory-bytes "$kv" \
    --max-num-seqs 64 \
    --max-num-batched-tokens 2048 \
    --enable-chunked-prefill \
    --no-enable-prefix-caching \
    || exit 1


  warmup \
    "D_kv_${safe_kv}" \
    8 \
    1024 \
    64


  run_test \
    "D_kv_${safe_kv}" \
    --requests 16 \
    --input-tokens 4096 \
    --output-tokens 1024 \
    --request-rate inf \
    --max-client-concurrency 16

done


##################################################
#
# E — REQUEST COUNT BACKPRESSURE
#
##################################################

start_server E_unbounded \
  --max-model-len 8192 \
  --gpu-memory-utilization 0.90 \
  --max-num-seqs 8 \
  --max-num-batched-tokens 2048 \
  --enable-chunked-prefill \
  --no-enable-prefix-caching \
  || exit 1


warmup \
  E_unbounded \
  8 \
  2048 \
  64


run_test \
  E_unbounded \
  --requests 64 \
  --input-tokens 4096 \
  --output-tokens 1024 \
  --request-rate inf \
  --max-client-concurrency 64


start_server E_qreq24 \
  --max-model-len 8192 \
  --gpu-memory-utilization 0.90 \
  --max-num-seqs 8 \
  --max-num-batched-tokens 2048 \
  --max-num-queued-reqs 24 \
  --enable-chunked-prefill \
  --no-enable-prefix-caching \
  || exit 1


warmup \
  E_qreq24 \
  8 \
  2048 \
  64


run_test \
  E_qreq24 \
  --requests 64 \
  --input-tokens 4096 \
  --output-tokens 1024 \
  --request-rate inf \
  --max-client-concurrency 64


##################################################
#
# F — PREFILL TOKEN BACKPRESSURE
#
##################################################

start_server F_unbounded \
  --max-model-len 32768 \
  --gpu-memory-utilization 0.90 \
  --max-num-seqs 16 \
  --max-num-batched-tokens 2048 \
  --enable-chunked-prefill \
  --no-enable-prefix-caching \
  || exit 1


warmup \
  F_unbounded \
  4 \
  4096 \
  32


run_test \
  F_unbounded \
  --requests 20 \
  --input-tokens 16384 \
  --output-tokens 256 \
  --request-rate inf \
  --max-client-concurrency 20


start_server F_qtokens64k \
  --max-model-len 32768 \
  --gpu-memory-utilization 0.90 \
  --max-num-seqs 16 \
  --max-num-batched-tokens 2048 \
  --max-num-queued-tokens 64K \
  --enable-chunked-prefill \
  --no-enable-prefix-caching \
  || exit 1


warmup \
  F_qtokens64k \
  4 \
  4096 \
  32


run_test \
  F_qtokens64k \
  --requests 20 \
  --input-tokens 16384 \
  --output-tokens 256 \
  --request-rate inf \
  --max-client-concurrency 20


##################################################
#
# G — DELIBERATE MEMORY FAILURE
#
##################################################

stop_server

echo "Running deliberate failure test..."

set +e

timeout 120s \
  vllm serve "$MODEL" \
    --host 127.0.0.1 \
    --port "$PORT" \
    --generation-config vllm \
    --max-model-len 8192 \
    --kv-cache-memory-bytes 70G \
    --max-num-seqs 16 \
    --max-num-batched-tokens 2048 \
    --enable-chunked-prefill \
    --no-enable-prefix-caching \
    > "$ROOT/logs/server_G_deliberate_failure.log" \
    2>&1

G_RC=$?

set -e 2>/dev/null || true

echo "$G_RC" \
  > "$ROOT/logs/G_deliberate_failure.exitcode"

if [[ "$G_RC" -eq 0 ]]
then

  echo \
    "Unexpectedly started successfully." \
    > "$ROOT/failures/G_unexpected_success.txt"

fi


##################################################
#
# FINISH
#
##################################################

stop_server

date -Is \
  > "$ROOT/environment/completed.txt"

nvidia-smi \
  > "$ROOT/environment/nvidia-final.txt"

df -h \
  > "$ROOT/environment/disk-final.txt"

du -sh "$ROOT" \
  > "$ROOT/environment/results-size.txt"


tar \
  -C /workspace \
  -czf /workspace/week9-vllm-results.tar.gz \
  week9-vllm


cd /workspace

sha256sum \
  week9-vllm-results.tar.gz \
  > week9-vllm-results.tar.gz.sha256


echo
echo "======================================"
echo "WEEK 9 COMPLETE"
echo "======================================"
echo
echo "/workspace/week9-vllm-results.tar.gz"
echo

