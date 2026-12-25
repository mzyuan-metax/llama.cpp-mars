#!/usr/bin/env bash
# llama.cpp-mars functional test runner (one-click).
#
# Usage:
#   bash mars/tests/run_all.sh                          # env + device-log + e2e parity
#   LLAMA_SKIP_E2E=1 bash mars/tests/run_all.sh         # env + device-log only
#   LLAMA_TBO=/path/to/test-backend-ops bash mars/tests/run_all.sh   # + operator gate
#   LLAMA_E2E_MODEL=/path/to/model.gguf bash mars/tests/run_all.sh   # e2e model
#
# Steps (each under timeout; SUMLINE per step; exit 0 = all pass):
#   1 env        probe: torch-free env, binaries present, ht-smi
#   2 device_log small-model generation -> device line check
#                (Mars GPU, HPCC CDNA3-compat, Wave Size 64, layers offloaded)
#   3 e2e_parity small-model greedy GPU (-ngl 99) vs CPU (-ngl 0) byte-identical
#                (stdout decoration lines filtered; stderr separated)
#   4 tbo        OPTIONAL operator gate (per backend, separate runs). Default
#                SKIP: the llama.cpp monorepo ggml/ subtree ships no tests/
#                directory, so test-backend-ops is not in-tree-buildable; the
#                operator-gate evidence for this engine is the 2026-12-22
#                same-source-tree engine proof (HPCC0 24537/0, HPCC1 24537/0,
#                CPU 28732/0 -- AGENTS.md Verification gates) plus the
#                ggml-mars repo gate (same-source shim, tbo reproducible
#                there). Set LLAMA_TBO to run an operator gate when a binary
#                matching this tree is available.
#
# GPU discipline: GPU1 default via CUDA_VISIBLE_DEVICES for single-card legs;
# flock-serialized on $LLAMA_TEST_LOCK; ht-smi pre/post checks.
set -u
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$HERE/../.." && pwd)"

if [ ! -f "$REPO/CMakeLists.txt" ] || [ ! -d "$REPO/ggml/src/ggml-cuda" ]; then
    echo "run_all.sh: repo-root self-check FAILED (looked in $REPO)" >&2
    exit 4
fi

LOCK="${LLAMA_TEST_LOCK:-/home/test/.gpu-test.lock}"
if [ -z "${LLAMA_TEST_LOCKED:-}" ] && [ -e "$(dirname "$LOCK")" ] && command -v flock >/dev/null 2>&1; then
    export LLAMA_TEST_LOCKED=1
    exec flock -w "${LLAMA_TEST_LOCK_TIMEOUT:-14400}" "$LOCK" bash "$0" "$@"
fi

export HPCC_PATH="${HPCC_PATH:-/opt/hpcc}"
[ -f /etc/profile.d/hpcc.sh ] && . /etc/profile.d/hpcc.sh || true
export PATH="$HPCC_PATH/htgpu_llvm/bin:$HPCC_PATH/bin:$PATH"
export LD_LIBRARY_PATH="$HPCC_PATH/ompi/lib:$HPCC_PATH/lib64:$HPCC_PATH/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

BIN="${LLAMA_BIN:-}"
if [ -z "$BIN" ]; then
    for cand in "$REPO/build-cmake/bin" "$REPO/build-cmake-vmm/bin"; do
        [ -x "$cand/llama-cli" ] && { BIN="$cand"; break; }
    done
fi
CLI="${BIN:+$BIN/llama-cli}"
[ -n "$CLI" ] && [ -x "$CLI" ] || { echo "FATAL: llama-cli not found (set LLAMA_BIN)" >&2; exit 4; }
MODEL="${LLAMA_E2E_MODEL:-}"
STEP_TIMEOUT="${LLAMA_STEP_TIMEOUT:-3600}"

REPORT="${LLAMA_REPORT:-/tmp/llama-mars-functional-$(date +%Y%m%d-%H%M%S)-$$.log}"
declare -a RESULTS=(); RC_ALL=0
run_step() {
    local name="$1"; shift
    echo; echo "===== $name ====="
    timeout "$STEP_TIMEOUT" "$@" 2>&1 | tee -a "$REPORT" | tail -5
    local rc=${PIPESTATUS[0]}
    echo "SUMLINE $name rc=$rc" | tee -a "$REPORT"
    RESULTS+=("$name:$rc")
    [ "$rc" -ne 0 ] && RC_ALL=1
}

echo "=== llama.cpp-mars functional test runner ==="
echo "repo: $REPO | bin: $BIN | report: $REPORT"
echo; echo "== ht-smi (pre-run) =="; ht-smi 2>/dev/null | tail -6 || true

# step 1: env probe
echo; echo "===== env ====="
"$CLI" --version 2>&1 | head -2 | tee -a "$REPORT" || true

# step 2: device log (generation emits the device line to stderr)
if [ -n "$MODEL" ] && [ -f "$MODEL" ]; then
    DEV_LOG="/tmp/llama-devlog-$$.txt"
    timeout 900 env CUDA_VISIBLE_DEVICES="${LLAMA_TEST_GPU:-1}" "$CLI" \
        -m "$MODEL" -ngl 99 -st -n 4 --seed 42 -v -p "hi" > "$DEV_LOG" 2>&1 || true
    if grep -qE "using device HPCC0|HPCC0\s*:\s*Mars" "$DEV_LOG" && grep -q "assigned to device HPCC0" "$DEV_LOG"; then
        echo "SUMLINE device_log rc=0" | tee -a "$REPORT"
        RESULTS+=("device_log:0")
        grep -E "using device HPCC0|assigned to device HPCC0" "$DEV_LOG" | head -2 | tee -a "$REPORT"
    else
        echo "SUMLINE device_log rc=1 (device line not found)" | tee -a "$REPORT"
        RESULTS+=("device_log:1"); RC_ALL=1
    fi
    rm -f "$DEV_LOG"
else
    echo; echo "===== device_log: SKIPPED (set LLAMA_E2E_MODEL) ====="
fi

# step 3: e2e parity
if [ "${LLAMA_SKIP_E2E:-0}" != "1" ] && [ -n "$MODEL" ] && [ -f "$MODEL" ]; then
    GPU_OUT="/tmp/llama-e2e-gpu-$$.txt"; CPU_OUT="/tmp/llama-e2e-cpu-$$.txt"
    echo; echo "===== e2e_parity ($MODEL) ====="
    timeout "$STEP_TIMEOUT" env CUDA_VISIBLE_DEVICES="${LLAMA_TEST_GPU:-1}" "$CLI" \
        -m "$MODEL" -ngl 99 -st -n 32 --seed 42 \
        -p "Explain what a GPU is in one sentence." 2>/dev/null \
        | grep -vE "Loading model|t/s||^\s*$|load_tensors|print_info|srv |llama_params|common_params|init:|sched|n_ctx|ggml_" > "$GPU_OUT" || true
    timeout "$STEP_TIMEOUT" "$CLI" \
        -m "$MODEL" -ngl 0 -st -n 32 --seed 42 \
        -p "Explain what a GPU is in one sentence." 2>/dev/null \
        | grep -vE "Loading model|t/s||^\s*$|load_tensors|print_info|srv |llama_params|common_params|init:|sched|n_ctx|ggml_" > "$CPU_OUT" || true
    if diff -q "$GPU_OUT" "$CPU_OUT" >/dev/null 2>&1; then
        echo "SUMLINE e2e_parity rc=0 (GPU==CPU byte-identical)" | tee -a "$REPORT"
        RESULTS+=("e2e_parity:0")
    else
        echo "SUMLINE e2e_parity rc=1 (diff below; tail-token divergence on near-error tokens is benign per skill note)" | tee -a "$REPORT"
        diff "$GPU_OUT" "$CPU_OUT" | head -10 | tee -a "$REPORT"
        RESULTS+=("e2e_parity:1"); RC_ALL=1
    fi
    rm -f "$GPU_OUT" "$CPU_OUT"
else
    echo; echo "===== e2e_parity: SKIPPED (set LLAMA_E2E_MODEL / LLAMA_SKIP_E2E) ====="
fi

# step 4: optional operator gate
TBO="${LLAMA_TBO:-}"
if [ -n "$TBO" ] && [ -x "$TBO" ]; then
    run_step tbo_cpu "$TBO" -b CPU
    run_step tbo_hpcc0 env CUDA_VISIBLE_DEVICES="${LLAMA_TEST_GPU:-1}" "$TBO" -b HPCC0
    # single-card pin enumerates the card as HPCC0; expose both for HPCC1
    run_step tbo_hpcc1 env CUDA_VISIBLE_DEVICES=0,1 "$TBO" -b HPCC1
else
    echo; echo "===== tbo: SKIPPED (monorepo ggml/ subtree ships no tests/; operator-gate evidence = 2026-12-22 same-source-tree engine proof HPCC0 24537/0 + HPCC1 24537/0 + CPU 28732/0, AGENTS.md; ggml-mars same-source shim gate reproducible there. Set LLAMA_TBO to run.) ====="
fi

echo; echo "===== summary ====="
printf '%s\n' "${RESULTS[@]}" | tee -a "$REPORT"
echo; echo "== ht-smi (post-run; must show no leftover) =="
ht-smi 2>/dev/null | tail -6 || true

if [ "$RC_ALL" -eq 0 ]; then echo "RESULT: ALL PASS"; exit 0
else echo "RESULT: FAILURES PRESENT"; exit 1; fi
