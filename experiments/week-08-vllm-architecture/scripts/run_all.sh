#!/usr/bin/env bash
set -u -o pipefail

ROOT=/workspace/week8-vllm
VENV=/workspace/week8-venv

MODEL=openai/gpt-oss-20b
PORT=8000

export HF_HOME=/workspace/hf_cache
export MODEL
export VLLM_URL="http://127.0.0.1:${PORT}"

source "$VENV/bin/activate"

mkdir -p \
  "$ROOT/results" \
  "$ROOT/telemetry" \
  "$ROOT/logs" \
  "$ROOT/environment" \
  "$ROOT/failures"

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
        "http://127.0.0.1:${PORT}/v1/models" \
        > "$ROOT/environment/models_${name}.json" \
        || true

      curl -sS \
        "http://127.0.0.1:${PORT}/metrics" \
        > "$ROOT/environment/metrics_${name}_startup.txt" \
        || true

      nvidia-smi \
        > "$ROOT/environment/nvidia_${name}_loaded.txt"

      return 0
    fi

    if [[ -n "${SERVER_PID:-}" ]] \
       && ! kill -0 "$SERVER_PID" 2>/dev/null
    then

      echo \
        "server exited during startup: $name"

      tail -n 200 \
        "$ROOT/logs/server_${name}.log" \
        || true

      return 1
    fi

    sleep 1
  done

  echo \
    "server readiness check failed: $name"

  return 1
}


start_server() {

  local name="$1"
  shift

  stop_server

  nvidia-smi \
    > "$ROOT/environment/nvidia_${name}_before_load.txt"

  {
    printf 'vllm serve %q ' "$MODEL"

    printf '%q ' \
      --host 127.0.0.1 \
      --port "$PORT" \
      --generation-config vllm \
      --enable-logging-iteration-details \
      --enable-request-id-headers \
      "$@"

    printf '\n'

  } > "$ROOT/environment/server_${name}.command.txt"


  vllm serve "$MODEL" \
    --host 127.0.0.1 \
    --port "$PORT" \
    --generation-config vllm \
    --enable-logging-iteration-details \
    --enable-request-id-headers \
    "$@" \
    > "$ROOT/logs/server_${name}.log" \
    2>&1 &

  SERVER_PID=$!

  echo "$SERVER_PID" \
    > "$ROOT/logs/server_${name}.pid"


  if ! wait_server "$name"
  then

    echo \
      "server startup failed: $name" \
      > "$ROOT/failures/server_${name}.txt"

    exit 1
  fi


  python "$ROOT/scripts/bench.py" \
    --scenario smoke \
    --out "$ROOT/results/${name}_smoke.jsonl" \
    > "$ROOT/logs/client_${name}_smoke.log" \
    2>&1 || {

      echo \
        "smoke test failed: $name" \
        > "$ROOT/failures/smoke_${name}.txt"

      exit 1
    }

  sleep 2
}


run_test() {

  local name="$1"
  shift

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

  local met_pid=$!


  python "$ROOT/scripts/bench.py" \
    --out "$ROOT/results/${name}.jsonl" \
    "$@" \
    > "$ROOT/logs/client_${name}.log" \
    2>&1

  local rc=$?


  kill \
    "$sys_pid" \
    "$met_pid" \
    2>/dev/null || true

  wait "$sys_pid" \
    2>/dev/null || true

  wait "$met_pid" \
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
      "client exit code $rc" \
      > "$ROOT/failures/${name}.txt"
  fi

  sleep 2
}


trap stop_server EXIT INT TERM


########################################
# A + B
#
# Baseline:
# continuous batching
# paged KV behavior
#
# Prefix caching OFF to avoid
# accidental reuse.
########################################

start_server baseline \
  --max-model-len 65536 \
  --gpu-memory-utilization 0.90 \
  --max-num-seqs 64 \
  --max-num-batched-tokens 2048 \
  --enable-chunked-prefill \
  --no-enable-prefix-caching


########################################
# EXPERIMENT A
# Continuous batching
########################################

run_test \
  A_continuous \
  --scenario continuous


########################################
# EXPERIMENT B
# Paged KV behavior
########################################

run_test \
  B_kv_2k \
  --scenario kv_single \
  --prompt-tokens 2048

run_test \
  B_kv_8k \
  --scenario kv_single \
  --prompt-tokens 8192

run_test \
  B_kv_16k \
  --scenario kv_single \
  --prompt-tokens 16384

run_test \
  B_kv_32k \
  --scenario kv_single \
  --prompt-tokens 32768

run_test \
  B_kv_mix \
  --scenario kv_mix


########################################
# EXPERIMENT C
# Chunked prefill ON
########################################

start_server chunked_on \
  --max-model-len 32768 \
  --gpu-memory-utilization 0.90 \
  --max-num-seqs 64 \
  --max-num-batched-tokens 2048 \
  --enable-chunked-prefill \
  --no-enable-prefix-caching

run_test \
  C_chunked_on \
  --scenario chunked


########################################
# EXPERIMENT C
# Chunked prefill OFF
#
# Without chunked prefill,
# max_num_batched_tokens must be
# >= max_model_len.
########################################

start_server chunked_off \
  --max-model-len 32768 \
  --gpu-memory-utilization 0.90 \
  --max-num-seqs 64 \
  --max-num-batched-tokens 32768 \
  --no-enable-chunked-prefill \
  --no-enable-prefix-caching

run_test \
  C_chunked_off \
  --scenario chunked


########################################
# EXPERIMENT D
# Prefix caching OFF
########################################

start_server prefix_off \
  --max-model-len 16384 \
  --gpu-memory-utilization 0.90 \
  --max-num-seqs 32 \
  --max-num-batched-tokens 16384 \
  --enable-chunked-prefill \
  --no-enable-prefix-caching

run_test \
  D_prefix_off \
  --scenario prefix \
  --shared-prefix-tokens 8192 \
  --unique-suffix-tokens 256


########################################
# EXPERIMENT D
# Prefix caching ON
#
# Fresh server means fresh cache.
########################################

start_server prefix_on \
  --max-model-len 16384 \
  --gpu-memory-utilization 0.90 \
  --max-num-seqs 32 \
  --max-num-batched-tokens 16384 \
  --enable-chunked-prefill \
  --enable-prefix-caching

run_test \
  D_prefix_on \
  --scenario prefix \
  --shared-prefix-tokens 8192 \
  --unique-suffix-tokens 256


########################################
# EXPERIMENT E
#
# Intentionally restrict the KV pool
# to 1 GiB and increase concurrency.
########################################

start_server pressure \
  --max-model-len 8192 \
  --kv-cache-memory-bytes 1073741824 \
  --max-num-seqs 64 \
  --max-num-batched-tokens 2048 \
  --enable-chunked-prefill \
  --no-enable-prefix-caching


run_test \
  E_pressure_c4 \
  --scenario pressure \
  --requests 4

run_test \
  E_pressure_c8 \
  --scenario pressure \
  --requests 8

run_test \
  E_pressure_c12 \
  --scenario pressure \
  --requests 12

run_test \
  E_pressure_c16 \
  --scenario pressure \
  --requests 16


########################################
# FINISH
########################################

stop_server

nvidia-smi \
  > "$ROOT/environment/nvidia-final.txt"

df -h \
  > "$ROOT/environment/disk-final.txt"

du -sh "$ROOT" \
  > "$ROOT/environment/results-size.txt"

date -Is \
  > "$ROOT/environment/completed.txt"


tar \
  -C /workspace \
  -czf /workspace/week8-vllm-results.tar.gz \
  week8-vllm

cd /workspace

sha256sum \
  week8-vllm-results.tar.gz \
  > week8-vllm-results.tar.gz.sha256


echo
echo "WEEK 8 COMPLETE"
echo
echo "Results:"
echo "$ROOT"
echo
echo "Archive:"
echo "/workspace/week8-vllm-results.tar.gz"
