#!/usr/bin/env bash

set -u

ROOT=/workspace/week6-batching

cd "$ROOT"

source "$ROOT/env.sh"

mkdir -p \
    results \
    telemetry \
    logs \
    failures \
    environment


export PYTHONUNBUFFERED=1


echo "========================================"
echo "WEEK 6 START"
echo "========================================"

date \
    | tee logs/experiment_start.txt


nvidia-smi \
    > environment/nvidia_smi_before.txt


echo
echo "========================================"
echo "RUNNING GPU BATCHING LAB"
echo "========================================"


set +e

python scripts/batch_lab.py \
    > logs/batch_lab.log \
    2>&1

BATCH_EXIT=$?

set -e


echo "$BATCH_EXIT" \
    > logs/batch_lab_exit_code.txt


cat logs/batch_lab.log


if [ "$BATCH_EXIT" -ne 0 ]
then

    echo \
        "batch_lab.py failed with exit code $BATCH_EXIT" \
        > failures/batch_lab_runner.txt

else

    echo
    echo "GPU batching lab completed."

fi


echo
echo "========================================"
echo "RUNNING SCHEDULER SIMULATION"
echo "========================================"


set +e

python scripts/scheduler_sim.py \
    > logs/scheduler_sim.log \
    2>&1

SIM_EXIT=$?

set -e


echo "$SIM_EXIT" \
    > logs/scheduler_sim_exit_code.txt


cat logs/scheduler_sim.log


if [ "$SIM_EXIT" -ne 0 ]
then

    echo \
        "scheduler_sim.py failed with exit code $SIM_EXIT" \
        > failures/scheduler_sim_runner.txt
fi


nvidia-smi \
    > environment/nvidia_smi_after.txt


date \
    | tee logs/experiment_end.txt


echo
echo "========================================"
echo "WEEK 6 COMPLETE"
echo "========================================"

