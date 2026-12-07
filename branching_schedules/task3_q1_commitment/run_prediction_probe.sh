#!/usr/bin/env bash
# Fork a trajectory, keep the prediction made at the fork, and run an unforked
# control alongside it.
#
# The sibling probe can only say whether independent continuations agree. This
# one also saves x_1_pred, the model's estimate of the finished structure as it
# stood at the fork, so a design can be measured against what the model already
# expected rather than only against its siblings. The control is an unforked
# 0-to-nsteps run from the same noise: forking tiles the state into a larger
# batch and changes how the sampler chunks its work, and the control is what
# shows that this is inert.
#
# Smoke-tests first and refuses to start the sweep otherwise. Unlike
# run_probe_sweep.sh there is no fallback algorithm to drop to, so a failed
# smoke test releases the card rather than spending hours on a probe that is
# not measuring what it claims.
#
# usage: run_pred_sweep.sh <gpu-uuid>

set -uo pipefail
GPU="${1:?usage: run_pred_sweep.sh <gpu-uuid>}"
REPO="$HOME/Proteina-Complexa"
STEPS=(${STEPS_OVERRIDE:-25 50 75 100 150 200 250 300 325 350})
TARGETS=(${TARGETS_OVERRIDE:-02_PDL1 04_IFNAR2 01_PD1 05_CD45 27_HER2_AAV})
NB="${NB:-4}"
LEDGER="$REPO/branching_schedules/task3_q1_commitment/ledgers/${LEDGER_NAME:-pred_ledger.csv}"
SMOKE="${SMOKE_NAME:-pred_smoke}"
PREFIX="${RUN_PREFIX:-pd}"

cd "$REPO" || exit 1
export PYTHONPATH="$PWD"
export PATH="$HOME/miniconda3/envs/complexa/bin:$PATH"
set +u; source env.sh >/dev/null 2>&1; set -u
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="$GPU"
export XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_MEM_FRACTION=0.3
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

probe () {  # target step seed nsamples run_name
    complexa generate configs/search_binder_local_pipeline.yaml \
        ++run_name="$5" ++generation.task_name="$1" \
        ++generation.search.algorithm=commitment-probe-pred \
        ++generation.search.commitment_probe.branch_step="$2" \
        ++generation.search.commitment_probe.n_branch="$NB" \
        ++generation.search.commitment_probe.control=true \
        ++generation.dataloader.dataset.nres.nsamples="$4" \
        ++seed="$3" >/dev/null 2>&1
}

rm -rf "$REPO"/inference/*"$SMOKE"
echo "=== smoke test ==="
probe 02_PDL1 200 13 2 "$SMOKE"
SD=$(ls -d "$REPO"/inference/*"$SMOKE" 2>/dev/null | head -1)
if [ -z "$SD" ]; then
    echo "smoke test produced no run directory; releasing the card"
    exit 1
fi
# nsamples 2 with n_branch 4 and a control gives 2 * (1 + 4 + 1) = 12 designs.
n=$(ls "$SD" | grep -c ^job)
npred=$(ls "$SD" | grep -c -- "-pred200$")
nctrl=$(ls "$SD" | grep -c -- "-ctrl$")
nfork=$(ls "$SD" | grep -c -- "-s200to400br")
echo "  designs=$n  pred=$npred  forks=$nfork  control=$nctrl  (want 12 / 2 / 8 / 2)"
if [ "$n" -ne 12 ] || [ "$npred" -ne 2 ] || [ "$nfork" -ne 8 ] || [ "$nctrl" -ne 2 ]; then
    echo "smoke test did not produce the three groups; releasing the card"
    exit 1
fi
echo "smoke test OK"

[ -f "$LEDGER" ] || echo "target,branch_step,seed,elapsed_s,run_name,gpu_uuid" > "$LEDGER"
# PAIRED: the seed is fixed per target, so every fork step forks the same
# trajectory. Differences between steps are then attributable to where the
# fork was taken rather than to which trajectory happened to be drawn.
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
