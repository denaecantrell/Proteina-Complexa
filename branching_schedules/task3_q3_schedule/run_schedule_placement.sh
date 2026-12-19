#!/usr/bin/env bash
# Experiment: Q3, does branch placement change what the search finds.
# Description: Runs one branching schedule to a fixed wall-clock budget, repeating the search until spent.
# To run: SCHED_NAMES_OVERRIDE=early SCHED_STEPS_OVERRIDE="[0,25,50,100,400]" bash run_schedule_placement.sh <gpu-uuid> <budget-seconds> <target>

set -uo pipefail

GPU_UUID="${1:?usage: run_schedule_placement.sh <gpu-uuid> <budget-seconds> [target...]}"
BUDGET="${2:?missing budget in seconds}"
shift 2
if [ "$#" -gt 0 ]; then
    TARGETS=("$@")
else
    TARGETS=(02_PDL1 05_CD45)
fi

REPO="$HOME/Proteina-Complexa"
LEDGER="$REPO/branching_schedules/task3_q3_schedule/ledgers/${LEDGER_NAME:-placement_ledger.csv}"

SCHED_NAMES=(${SCHED_NAMES_OVERRIDE:-early late})
SCHED_STEPS=(${SCHED_STEPS_OVERRIDE:-"[0,25,50,100,400]" "[0,300,325,350,400]"})

cd "$REPO" || exit 1
export PATH="$HOME/miniconda3/envs/complexa/bin:$PATH"
set +u; source env.sh >/dev/null 2>&1; set -u
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES="$GPU_UUID"

# JAX preallocates about 75% of the device by default, which starves PyTorch.
# The generator and the AF2 reward share one card here.
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.3
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

[ -f "$LEDGER" ] || \
    echo "target,schedule,steps,repeat,seed,elapsed_s,cumulative_s,run_name,gpu_uuid" > "$LEDGER"

SEED_BASE="${SEED_BASE:-$((RANDOM % 1000 * 100000))}"
seed_n=0

for TARGET in "${TARGETS[@]}"; do
    for i in "${!SCHED_NAMES[@]}"; do
        SCHED="${SCHED_NAMES[$i]}"
        STEPS="${SCHED_STEPS[$i]}"
        # Commas separate ledger fields, so record the schedule semicolon-joined.
        STEPS_CSV=$(echo "${STEPS//[\[\]]/}" | tr ',' ';')
        cum=0
        rep=0
        while [ "$cum" -lt "$BUDGET" ]; do
            rep=$((rep + 1))
            seed_n=$((seed_n + 1))
            SEED=$((SEED_BASE + seed_n))
            RUN="sp_${TARGET}_${SCHED}_s${SEED}"
            start=$(date +%s)
            complexa generate configs/search_binder_local_pipeline.yaml \
                ++run_name="$RUN" \
                ++generation.task_name="$TARGET" \
                ++generation.search.algorithm=beam-search \
                ++generation.search.step_checkpoints="$STEPS" \
                ++seed="$SEED" \
                >/dev/null 2>&1
            rc=$?
            end=$(date +%s)
            elapsed=$((end - start))
            cum=$((cum + elapsed))
            echo "$TARGET,$SCHED,$STEPS_CSV,$rep,$SEED,$elapsed,$cum,$RUN,$GPU_UUID" >> "$LEDGER"
            printf '[%s] %-12s %-5s rep%-3d rc=%d %5ds cum=%6ds/%ds\n' \
                "$(date -u +%H:%M:%S)" "$TARGET" "$SCHED" "$rep" "$rc" "$elapsed" "$cum" "$BUDGET"
            if [ "$rc" -ne 0 ]; then
                echo "  non-zero exit, stopping this cell"
                break
            fi
            # Do not start a repeat that would clearly overrun the budget.
            if [ $((cum + elapsed)) -gt $((BUDGET + BUDGET / 4)) ]; then
                echo "  next repeat would overrun, stopping this cell"
                break
            fi
        done
    done
done

echo "PLACEMENT SWEEP DONE on $GPU_UUID"
