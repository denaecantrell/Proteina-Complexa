#!/usr/bin/env bash
# Experiment: Q1, when the backbone and sequence commit.
# Description: Forks one trajectory at each step and runs an unforked continuation beside it.
# To run: LEDGER_NAME=paired_a.csv SEED_BASE=9100000 bash run_sister_branches.sh <gpu-uuid>

set -uo pipefail
GPU="${1:?usage: run_sister_branches.sh <gpu-uuid>}"
REPO="$HOME/Proteina-Complexa"
STEPS=(${STEPS_OVERRIDE:-25 50 75 100 150 200 250 300 325 350})
TARGETS=(${TARGETS_OVERRIDE:-02_PDL1 04_IFNAR2 01_PD1 05_CD45 27_HER2_AAV})
NB="${NB:-4}"
LEDGER="$REPO/branching_schedules/task3_q1_commitment/ledgers/${LEDGER_NAME:-pred_ledger.csv}"
TEST="${TEST_NAME:-pred_test}"
PREFIX="${RUN_PREFIX:-pd}"

cd "$REPO" || exit 1
export PYTHONPATH="$PWD"
export PATH="$HOME/miniconda3/envs/complexa/bin:$PATH"
set +u; source env.sh >/dev/null 2>&1; set -u
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="$GPU"
# JAX will happily take the whole card and then AF2 and the generator fight over
# what is left. 0.3 is what stopped the OOMs.
export XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_MEM_FRACTION=0.3
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

probe () {  # target step seed nsamples run_name
    complexa generate configs/search_binder_local_pipeline.yaml \
        ++run_name="$5" ++generation.task_name="$1" \
        ++generation.search.algorithm=sister-branch \
        ++generation.search.sister_branch.branch_step="$2" \
        ++generation.search.sister_branch.n_branch="$NB" \
        ++generation.search.sister_branch.control=true \
        ++generation.dataloader.dataset.nres.nsamples="$4" \
        ++seed="$3" >/dev/null 2>&1
}

# here because a 4h sweep once wrote nothing but fork dirs and I did not
# notice until the analysis came back with no control column lol.
rm -rf "$REPO"/inference/*"$TEST"
echo "=== test ==="
probe 02_PDL1 200 13 2 "$TEST"
SD=$(ls -d "$REPO"/inference/*"$TEST" 2>/dev/null | head -1)
if [ -z "$SD" ]; then
    echo "test produced no run directory; releasing the card"
    exit 1
fi
# nsamples 2 with n_branch 4 and a control gives 2 * (1 + 4 + 1) = 12 designs.
n=$(ls "$SD" | grep -c ^job)
npred=$(ls "$SD" | grep -c -- "-pred200$")
nctrl=$(ls "$SD" | grep -c -- "-ctrl$")
nfork=$(ls "$SD" | grep -c -- "-s200to400br")
echo "  designs=$n  pred=$npred  forks=$nfork  control=$nctrl  (want 12 / 2 / 8 / 2)"
if [ "$n" -ne 12 ] || [ "$npred" -ne 2 ] || [ "$nfork" -ne 8 ] || [ "$nctrl" -ne 2 ]; then
    # counts, not just "did it run". it ran fine the time it silently dropped
    # the control and everything downstream was quietly wrong.
    echo "test did not produce the three groups; releasing the card"
    exit 1
fi
echo "test OK"

[ -f "$LEDGER" ] || echo "target,branch_step,seed,elapsed_s,run_name,gpu_uuid" > "$LEDGER"
# one seed per target, so every fork step cuts the same trajectory
BASE="${SEED_BASE:-$((RANDOM % 1000 * 10000))}"
ti=0
for T in "${TARGETS[@]}"; do
    ti=$((ti + 1)); s=$((BASE + ti))
    for ST in "${STEPS[@]}"; do
        RUN="${PREFIX}_${T}_br${ST}_s${s}"
        a=$(date +%s); probe "$T" "$ST" "$s" 4 "$RUN"; rc=$?; e=$(( $(date +%s) - a ))
        echo "$T,$ST,$s,$e,$RUN,$GPU" >> "$LEDGER"
        printf '[%s] %-12s fork@%-4s rc=%d %5ds\n' "$(date -u +%H:%M:%S)" "$T" "$ST" "$rc" "$e"
    done
done
echo "PRED SWEEP DONE"
