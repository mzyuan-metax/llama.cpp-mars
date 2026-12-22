#pragma once

// Mars HTHPCC vendor compatibility header for llama.cpp ggml-cuda.
//
// 接入方式：让 ggml-cuda 以 ROCm/CDNA 的 wave64 + MFMA 路径编译（复用 tile<> 抽象与
// 所有 `#ifdef GGML_USE_HIP` 的 wave64 分支），通过本文件里的「模拟函数层」把
//   - AMD GCN/MFMA builtin  -> Mars htcc 的 __builtin_htc_mma_* / 软件实现
//   - 缺失的 CUDA 内建 __dp4a -> 软件实现
//   - 少量 hip API 名称      -> cu-bridge 的 cuda* 等价物
// 全部对齐到 Mars 真机（SDK 3.10.2.6，htcore1000，waveSize=64）。

#include <cuda_runtime.h>
#include <cuda.h>
#include <cublas_v2.h>
#include <cublasLt.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cstdint>

// GGML_USE_NCCL: cu-bridge 的 nccl.h shim（NCCL API -> HCCL），与 vendors/cuda.h 一致。
#ifdef GGML_USE_NCCL
#include <nccl.h>
#endif // GGML_USE_NCCL

// Mars 物理 wave 宽度为 64，线程掩码必须 64 位。
typedef uint64_t ggml_cuda_thread_mask_t;

// llama.cpp 的 HIP 构建把 __CUDA_ARCH__ 固定为高值（vendors/hip.h: 1300），
// 设备端用不到 NVIDIA 的 TURING/AMPERE/... 宏（它们都带 !defined(GGML_USE_HIP) 守卫），
// 这里保持一致以免 host/device 两侧分叉。
#ifdef __CUDA_ARCH__
#undef __CUDA_ARCH__
#endif
#define __CUDA_ARCH__ 1300

// ---------------------------------------------------------------------------
// 架构族：向 llama.cpp 呈现 CDNA3（wave64 + MFMA 16x16x16 f16/bf16、16x16x32 i8、
// 16x16x8 tf32），对应 Mars htcore1000 的 __builtin_htc_mma_* 能力集合。
// ---------------------------------------------------------------------------
#ifndef CDNA
#define CDNA
#endif
#ifndef CDNA3
#define CDNA3
#endif

// ---------------------------------------------------------------------------
// hip API 兼容名（ggml-cuda 的 GGML_USE_HIP 分支里仅用到这几个）
// ---------------------------------------------------------------------------
#define hipSuccess                   cudaSuccess
#define hipGetLastError              cudaGetLastError
#define hipErrorNotSupported         cudaErrorNotSupported
// cu-bridge 无 CoarseGrain 枚举；该调用仅是性能提示，退化为 ReadMostly。
#define hipMemAdviseSetCoarseGrain   cudaMemAdviseSetReadMostly

// ---------------------------------------------------------------------------
// 缺失的 CUDA 内建：__dp4a（4x int8 点积 + 累加）
// ext_vector_type(4) 在 htcc 上生成逐字节乘加（探针 TEST5 数值与参考一致）。
// ---------------------------------------------------------------------------
typedef __attribute__((ext_vector_type(4))) signed char   int8x4_t;
typedef __attribute__((ext_vector_type(4))) unsigned char uint8x4_t;

static __device__ __forceinline__ int hpcc_dp4a_i(const int a, const int b, const int c) {
    const int8x4_t va = reinterpret_cast<const int8x4_t &>(a);
    const int8x4_t vb = reinterpret_cast<const int8x4_t &>(b);
    return c + va[0] * vb[0] + va[1] * vb[1] + va[2] * vb[2] + va[3] * vb[3];
}

static __device__ __forceinline__ unsigned int hpcc_dp4a_u(const unsigned int a, const unsigned int b, const unsigned int c) {
    const uint8x4_t va = reinterpret_cast<const uint8x4_t &>(a);
    const uint8x4_t vb = reinterpret_cast<const uint8x4_t &>(b);
    return c + (unsigned) va[0] * vb[0] + (unsigned) va[1] * vb[1] + (unsigned) va[2] * vb[2] + (unsigned) va[3] * vb[3];
}

static __device__ __forceinline__ int __dp4a(const int a, const int b, const int c) {
    return hpcc_dp4a_i(a, b, c);
}

static __device__ __forceinline__ unsigned int __dp4a(const unsigned int a, const unsigned int b, const unsigned int c) {
    return hpcc_dp4a_u(a, b, c);
}

// ---------------------------------------------------------------------------
// 模拟函数层：AMD GCN builtin 名 -> Mars htcc builtin / 软件实现
// 说明：名为 __builtin_* 的宏在预处理阶段是普通宏，展开后指向 Mars 实现。
// 数值与 fragment 布局已由真机探针逐元素核对（p_shim_math.cpp / p_builtin_layout.cpp）。
// ---------------------------------------------------------------------------

// MFMA 16x16x16 f16 -> Mars 16x16x16f16
#define __builtin_amdgcn_mfma_f32_16x16x16f16(a, b, c, i0, i1, i2) \
    __builtin_htc_mma_16x16x16f16((a), (b), (c))

// MFMA 16x16x16 bf16 (1k) -> Mars 16x16x16bf16
#define __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(a, b, c, i0, i1, i2) \
    __builtin_htc_mma_16x16x16bf16((a), (b), (c))

// MFMA 16x16x16 i8 -> Mars 16x16x16i8
#define __builtin_amdgcn_mfma_i32_16x16x16i8(a, b, c, i0, i1, i2) \
    __builtin_htc_mma_16x16x16i8((a), (b), (c))

// MFMA 16x16x32 i8 (CDNA3 / gfx942) -> 拆成两次 16x16x16i8。
// llama.cpp 的 CDNA3 路径把 tile<16,8,int> 的两段 int 直接 reinterpret 成 int64 传入，
// 低 32 位即 CDNA2 路径的 A.x[0] 段、高 32 位即 A.x[1] 段，因此按 lo/hi 两次累加等价。
typedef int hpcc_i32x4_t __attribute__((ext_vector_type(4)));

static __device__ __forceinline__ hpcc_i32x4_t hpcc_mfma_i32_16x16x32_i8(
        const int64_t a, const int64_t b, const hpcc_i32x4_t c) {
    const int a0 = (int) (uint32_t) ((uint64_t) a & 0xffffffffu);
    const int a1 = (int) (uint32_t) ((uint64_t) a >> 32);
    const int b0 = (int) (uint32_t) ((uint64_t) b & 0xffffffffu);
    const int b1 = (int) (uint32_t) ((uint64_t) b >> 32);
    hpcc_i32x4_t acc = __builtin_htc_mma_16x16x16i8(a0, b0, c);
    acc = __builtin_htc_mma_16x16x16i8(a1, b1, acc);
    return acc;
}

#define __builtin_amdgcn_mfma_i32_16x16x32_i8(a, b, c, i0, i1, i2) \
    hpcc_mfma_i32_16x16x32_i8((int64_t) (a), (int64_t) (b), (c))

// MFMA 16x16x8 tf32 (CDNA3 xf32) -> Mars 16x16x8tf32
#define __builtin_amdgcn_mfma_f32_16x16x8_xf32(a, b, c, i0, i1, i2) \
    __builtin_htc_mma_16x16x8tf32((a), (b), (c))

// GCN sdot4 / sudot4 -> 软件 dp4a
#define __builtin_amdgcn_sdot4(a, b, c, sat) hpcc_dp4a_i((a), (b), (c))
#define __builtin_amdgcn_sudot4(neg_a, a, neg_b, b, c, sat) hpcc_dp4a_u((unsigned) (a), (unsigned) (b), (unsigned) (c))

// GCN 等待/调度提示 -> Mars 等价物 / 空操作
#define __builtin_amdgcn_s_sleep(x)                  __nanosleep(100)
#define __builtin_amdgcn_sched_group_barrier(m, c, i) ((void) 0)

// GCN v_alignbyte_b32：取 {hi,lo} 拼接后的 8 字节里从第 c 字节起的 4 字节
static __device__ __forceinline__ uint32_t hpcc_alignbyte(const uint32_t hi, const uint32_t lo, const uint32_t c) {
    const uint64_t concat = ((uint64_t) hi << 32) | (uint64_t) lo;
    return (uint32_t) (concat >> (8 * (c & 3u)));
}
#define __builtin_amdgcn_alignbyte(hi, lo, c) hpcc_alignbyte((uint32_t) (hi), (uint32_t) (lo), (uint32_t) (c))

// GCN readlane -> 64 宽 __shfl_sync
#define __builtin_amdgcn_readlane(v, l) __shfl_sync((unsigned long long) 0xffffffffffffffffULL, (v), (l))

// GCN v_perm_b32：选择字节。sel 每个字节给出一个 0..7 的源字节号：
// 0..3 取 lo 的字节，4..7 取 hi 的字节（与 hip.h 的软件实现一致）。
// CUDA __byte_perm 的 selector 是 4 个 4bit nibble，这里做一次压缩映射。
static __device__ __forceinline__ uint32_t ggml_hip_perm(const uint32_t hi, const uint32_t lo, const uint32_t sel) {
    const uint32_t s = ((sel)        & 7u)
                     | (((sel >>  8) & 7u) << 4)
                     | (((sel >> 16) & 7u) << 8)
                     | (((sel >> 24) & 7u) << 12);
    return __byte_perm(lo, hi, s);
}
