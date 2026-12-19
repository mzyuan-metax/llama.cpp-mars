#!/bin/bash
# Build llama library (host) + gen_demo on Mars HTCC, link against ggml objects (host + CUDA-on-HPCC).
set -u
source /etc/profile.d/hpcc.sh >/dev/null 2>&1
ROOT=${ROOT:-/home/test/llama-mars}
GGML=$ROOT/ggml
LSRC=$ROOT
OBJ=$ROOT/build/llama_obj
LOG=$ROOT/build/logs
mkdir -p "$OBJ" "$LOG"

# llama-version.h is cmake-generated upstream; materialize it for manual builds
if [ ! -f "$LSRC/src/llama-version.h" ]; then
    cat > "$LSRC/src/llama-version.h" <<EOF
#pragma once

#define LLAMA_VERSION "1.2.0"
#define LLAMA_COMMIT  "7b923e60"
EOF
fi

INC="-I$GGML/include -I$GGML/src -I$LSRC/include -I$LSRC/src"
FLAGS="-O2 -std=c++17 -pthread -fno-strict-aliasing -D_GNU_SOURCE -D_XOPEN_SOURCE=600 -DGGML_SCHED_MAX_COPIES=1 -DGGML_USE_CUDA -DGGML_USE_CPU"

compile_one() {
    f="$1"
    rel=$(echo "$f" | sed "s|$LSRC/||; s|/|_|g")
    out="$OBJ/$rel.o"
    if [ -f "$out" ] && [ "$out" -nt "$f" ]; then return 0; fi
    g++ $FLAGS $INC -c "$f" -o "$out" > "$LOG/llama_$rel.log" 2>&1
    rc=$?
    if [ $rc -ne 0 ]; then echo "FAIL $rel (see $LOG/llama_$rel.log)"; return $rc; fi
    return 0
}
export -f compile_one
export ROOT LSRC OBJ LOG INC FLAGS

FILES=$(ls $LSRC/src/*.cpp $LSRC/src/models/*.cpp)
echo "=== compiling llama lib ($(echo $FILES | wc -w) files) ==="
echo $FILES | tr ' ' '\n' | xargs -P 48 -I{} bash -c 'compile_one "$@"' _ {}
echo "=== compiling gen_demo ==="
g++ $FLAGS $INC -c $ROOT/gen_demo.cpp -o $OBJ/gen_demo.o > $LOG/gen_demo.log 2>&1 || { echo "FAIL gen_demo"; tail -20 $LOG/gen_demo.log; exit 1; }
echo "=== linking ==="
GGML_OBJS=$(ls $ROOT/build/obj/*.o | grep -v test-backend-ops)
htcc -o $ROOT/gen_demo $GGML_OBJS $OBJ/*.o --hpcc-path=/opt/hpcc -L/opt/hpcc/lib -lruntime_cu -lhcblas -lhcblasLt -ldl -lpthread 2>&1 | tail -30
echo "link rc=${PIPESTATUS[0]}"
ls -la $ROOT/gen_demo 2>/dev/null
