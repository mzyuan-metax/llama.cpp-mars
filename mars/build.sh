#!/bin/bash
# Build llama.cpp ggml (CPU + CUDA-on-HPCC) and test-backend-ops on Mars HTCC.
# Usage: bash build.sh [objname ...]   (no args = full build)
set -u
source /etc/profile.d/hpcc.sh >/dev/null 2>&1
ROOT=${ROOT:-/home/test/llama-mars}
SRC=$ROOT/ggml
BUILD=$ROOT/build
OBJ=$BUILD/obj
LOG=$BUILD/logs
mkdir -p "$OBJ" "$LOG"

# ggml-version.h is cmake-generated upstream; materialize it for manual builds
if [ ! -f "$SRC/src/ggml-version.h" ]; then
    cat > "$SRC/src/ggml-version.h" <<EOF
#pragma once
#define GGML_VERSION "1.2.0"
#define GGML_COMMIT  "7b923e60"
#define GGML_VERSION_MAJOR (1)
#define GGML_VERSION_MINOR (2)
#define GGML_VERSION_PATCH (0)
EOF
fi

CUDA_BRIDGE=/opt/hpcc/tools/cu-bridge/include
INC="-I$SRC/include -I$SRC/src"
HOST_FLAGS="-O2 -std=c++17 -fno-strict-aliasing -D_GNU_SOURCE -D_XOPEN_SOURCE=600 -DGGML_SCHED_MAX_COPIES=1 -DGGML_USE_CUDA -DGGML_USE_CPU -pthread"
CUDA_INC="-I$CUDA_BRIDGE -I/opt/hpcc/include -I/opt/hpcc/include/hcblas -I$SRC/src/ggml-cuda/vendors/hpcc_include -I$SRC/src/ggml-cuda $INC"
CUDA_DEFS="-DGGML_USE_HIP -DGGML_USE_HPCC -DGGML_HIP_NO_VMM -DGGML_CUDA_FA_QUANTS=\"f16,f16\""
HTC_FLAGS="-x hpcc -offload-arch native -O2 -std=c++17 --hpcc-path=/opt/hpcc $CUDA_INC $CUDA_DEFS"

# ---- host source list ----
HOST_FILES="
$SRC/src/ggml.c
$SRC/src/ggml-alloc.c
$SRC/src/ggml-quants.c
$SRC/src/ggml.cpp
$SRC/src/ggml-backend.cpp
$SRC/src/ggml-backend-meta.cpp
$SRC/src/ggml-backend-reg.cpp
$SRC/src/ggml-opt.cpp
$SRC/src/ggml-threading.cpp
$SRC/src/ggml-backend-dl.cpp
$SRC/src/gguf.cpp
$SRC/src/ggml-cpu/ggml-cpu.c
$SRC/src/ggml-cpu/ggml-cpu.cpp
$SRC/src/ggml-cpu/repack.cpp
$SRC/src/ggml-cpu/hbm.cpp
$SRC/src/ggml-cpu/quants.c
$SRC/src/ggml-cpu/traits.cpp
$SRC/src/ggml-cpu/binary-ops.cpp
$SRC/src/ggml-cpu/unary-ops.cpp
$SRC/src/ggml-cpu/vec.cpp
$SRC/src/ggml-cpu/ops.cpp
$SRC/src/ggml-cpu/amx/amx.cpp
$SRC/src/ggml-cpu/amx/mmq.cpp
$SRC/src/ggml-cpu/tiled/tiled.cpp
$SRC/src/ggml-cpu/tiled/tiled-kernel.cpp
$SRC/src/ggml-cpu/arch/x86/quants.c
$SRC/src/ggml-cpu/arch/x86/repack.cpp
$ROOT/tests/test-backend-ops.cpp
"

CPU_INC="-I$SRC/src/ggml-cpu -I$SRC/src/ggml-cpu/arch/x86"
CPU_FLAGS="-march=native -Wno-unused-function -Wno-unused-variable -Wno-unused-but-set-variable -Wno-sign-compare -Wno-maybe-uninitialized"

compile_host() {
    f="$1"; base=$(basename "$f"); name="host_${base}.o"
    # unique names for same-basename files
    name="host_$(echo "$f" | sed "s|$SRC/||; s|/|_|g").o"
    out="$OBJ/$name"
    extra="$INC $HOST_FLAGS"
    case "$f" in
        *ggml-cpu*) extra="$extra $CPU_INC $CPU_FLAGS" ;;
    esac
    if [ -f "$out" ] && [ "$out" -nt "$f" ]; then return 0; fi
    if [[ "$f" == *.c ]]; then
        gcc -O2 -std=c11 -D_GNU_SOURCE -D_XOPEN_SOURCE=600 -DGGML_SCHED_MAX_COPIES=1 -DGGML_USE_CUDA -DGGML_USE_CPU -pthread \
            $INC $CPU_INC $CPU_FLAGS -c "$f" -o "$out" > "$LOG/$name.log" 2>&1
    else
        g++ $extra -c "$f" -o "$out" > "$LOG/$name.log" 2>&1
    fi
    rc=$?
    if [ $rc -ne 0 ]; then echo "FAIL $f (see $LOG/$name.log)"; return $rc; fi
    return 0
}

compile_cuda() {
    f="$1"; name="${f#*ggml-cuda/}"; name="cuda_$(echo "$name" | sed 's|/|_|g').o"
    out="$OBJ/$name"
    extra="$HTC_FLAGS"
    case "$f" in
        */fattn.cu|*/fattn-tile.cu)
            for k in q4_0 q4_1 q5_0 q5_1 q8_0 bf16 f16 f8_e4m3; do
                for v in q4_0 q4_1 q5_0 q5_1 q8_0 bf16 f16 f8_e4m3; do
                    ku=$(echo $k | tr a-z A-Z); vu=$(echo $v | tr a-z A-Z)
                    if [ "$k" = "f16" ] && [ "$v" = "f16" ]; then val=1; else val=0; fi
                    extra="$extra -DGGML_CUDA_FA_${ku}_${vu}=$val"
                done
            done ;;
    esac
    if [ -f "$out" ] && [ "$out" -nt "$f" ]; then return 0; fi
    htcc $extra -c "$f" -o "$out" > "$LOG/$name.log" 2>&1
    rc=$?
    if [ $rc -ne 0 ]; then echo "FAIL $name (see $LOG/$name.log)"; return $rc; fi
    return 0
}

if [ "${1:-}" = "--list-cuda" ]; then
    ls $SRC/src/ggml-cuda/*.cu
    ls $SRC/src/ggml-cuda/template-instances/mmq-instance-*.cu
    ls $SRC/src/ggml-cuda/template-instances/mmf-instance-*.cu
    echo $SRC/src/ggml-cuda/template-instances/fattn-vec-instance-f16-f16.cu
    ls $SRC/src/ggml-cuda/template-instances/fattn-tile-instance-f16-f16-*.cu
    ls $SRC/src/ggml-cuda/template-instances/fattn-mma-f16-instance-f16-f16-*.cu
    exit 0
fi

if [ "$#" -gt 0 ]; then
    # recompile specific files (path relative to ggml/src, e.g. ggml-cuda/mma.cuh or ggml-cuda/ggml-cuda.cu)
    for arg in "$@"; do
        case "$arg" in
            *.cu) f="$SRC/src/$arg"; if [[ "$arg" == ggml-cuda/* ]]; then f="$SRC/src/$arg"; fi
                  rm -f "$OBJ/cuda_$(echo "${arg#ggml-cuda/}" | sed 's|/|_|g').o"; compile_cuda "$f" ;;
            *) f="$SRC/src/$arg"; rm -f "$OBJ/host_$(echo "$arg" | sed 's|/|_|g').o"; compile_host "$f" ;;
        esac
    done
    exit 0
fi

CUDA_FILES=$(ls $SRC/src/ggml-cuda/*.cu)
CUDA_FILES="$CUDA_FILES $(ls $SRC/src/ggml-cuda/template-instances/mmq-instance-*.cu)"
CUDA_FILES="$CUDA_FILES $(ls $SRC/src/ggml-cuda/template-instances/mmf-instance-*.cu)"
CUDA_FILES="$CUDA_FILES $SRC/src/ggml-cuda/template-instances/fattn-vec-instance-f16-f16.cu"
CUDA_FILES="$CUDA_FILES $(ls $SRC/src/ggml-cuda/template-instances/fattn-tile-instance-f16-f16-*.cu)"
CUDA_FILES="$CUDA_FILES $(ls $SRC/src/ggml-cuda/template-instances/fattn-mma-f16-instance-f16-f16-*.cu)"

echo "=== compiling host ($(echo $HOST_FILES | wc -w) files) ==="
export -f compile_host
export SRC OBJ LOG INC HOST_FLAGS CPU_INC CPU_FLAGS
echo $HOST_FILES | tr ' ' '\n' | grep -v '^$' | xargs -P 32 -I{} bash -c 'compile_host "$@"' _ {}

echo "=== compiling cuda ($(echo $CUDA_FILES | wc -w) files) ==="
export -f compile_cuda
export HTC_FLAGS
echo $CUDA_FILES | tr ' ' '\n' | grep -v '^$' | xargs -P 32 -I{} bash -c 'compile_cuda "$@"' _ {}

echo "=== linking ==="
htcc -o $ROOT/test-backend-ops $OBJ/*.o --hpcc-path=/opt/hpcc -L/opt/hpcc/lib -lruntime_cu -lhcblas -lhcblasLt 2>&1 | tail -40
echo "link rc=${PIPESTATUS[0]}"
