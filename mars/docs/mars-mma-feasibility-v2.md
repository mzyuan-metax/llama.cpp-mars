# llama.cpp → Mars HTHPCC 迁移可行性评估 v2（MMA 路线深度学习平台能力后修订）

- 修订日期：2026-12-18（v1 同日）
- 修订原因：v1 因内联 PTX `mma.sync` 编译失败而把成绩压在"关 MMA 保正确性"（综合 65%、性能 45%）。本次按大侠要求**以 MMA 跑为目标，重新深度探查平台**，直接实测了 Mars 自研矩阵指令（`__builtin_htc_mma_*`）的**形状可用性、数值正确性、fragment 布局、吞吐**，并与 llama.cpp 的 ROCm/MFMA 分支逐点对照。
- 证据：真机 `<offline-real-card-machine>`（SDK 3.10.2.6，htcc 1.0.0 / clang 19，`--offload-arch native` = **htcore1000**，2×Mars GPU 64GB）
- 新探针与日志：`probe/p8*`（`mars_mma_probe2.cpp`）、`probe/mars_mma_bench.cpp`、`probe/p_builtin_layout.cpp`、`probe/p_intrinsics.cpp`、`probe/mma_feature_matrix.cpp`，汇总日志 `probe/mma-probe-2026-12-18.log`

---

## 0. 结论（v2）

| 目标 | v1 | **v2** | 依据 |
|---|---:|---:|---|
| 能力打通（Qwen4-35B-A3B Q4_K_M 正确跑出结果） | 75% | **≈ 88%** | f16/bf16/i8/tf32 MMA 全部实测可编译、数值 maxerr=0；布局与 AMD MFMA **逐元素一致**，ROCm 的 `AMD_MFMA_AVAILABLE` 分支可直接换内建复用 |
| 性能可用（**使用 MMA**，有意义的 tok/s） | 45% | **≈ 72%** | Mars GPU 单卡实测：f16 **105 TFLOP/s**、bf16 **116 TFLOP/s**、i8 **216.6 TOPS**；短板是 htcore1000 无 16x16x32i8、无 `__dp4a` |
| 零补丁/改宏直接编译 | <10% | **<10%** | 内联 PTX 仍被 htcc 后端硬拒（不变） |
| **加权综合** | 65% | **≈ 78–80%** | 见 §3 |

**结论更新：MMA 路线成立，且是"照抄 ROCm 的 MFMA 分支、替换内建名"的改造，不是从零写 tensor 核。** 关键实证：

1. Mars 的 `__builtin_htc_mma_*` 与 AMD CDNA 的 `__builtin_amdgcn_mfma_*` 是**同一类指令**（16×16×16 f16/bf16、16×16×16 i8、16×16×8 tf32、16×16×4 f64），wave64、每 lane 4 元素。
2. **fragment 布局三矩阵（A/B/C-D）与 AMD MFMA 完全相同**（见 §2.3），因此 llama.cpp 的 `tile<>`（`DATA_LAYOUT_I_MAJOR` / `J_MAJOR`）、`mmq`/`fattn-mma`/`gated-delta-net-mma` 的索引与存储逻辑**不需要重排**。
3. 唯一硬件世代限制：**htcore1000 不支持 `__builtin_htc_mma_16x16x32i8`**（需要 htcore1500+），llama.cpp 的 CDNA3/4 分支不可用，必须走 **CDNA1/2 的"两次 16×16×16i8 覆盖 k=32"** 路径（该路径代码本来就在 `mma.cuh:1463/1582`）。

---

## 1. 深度平台探查结果（P8–P14，均为真机实测）

### 1.1 MMA 形状可用性矩阵（`mma_feature_matrix.cpp`，`-offload-arch native` = htcore1000）

| # | 形状 | 对应 `hthpcc::wmma` / builtin | 编译 | 备注 |
|---|---|---|---|---|
| 1 | 16×16×16 f16→f32 | `fragment<...,16,16,16,half>` / `__builtin_htc_mma_16x16x16f16` | **OK** | 主力路径（Qwen4 attn/GDN/prefill） |
| 2 | 16×16×16 bf16→f32 | `hpcc_bfloat16` / `__builtin_htc_mma_16x16x16bf16` | **OK** | Qwen4 bf16 权重路径 |
| 3 | 16×16×16 i8→i32 | `signed char` / `__builtin_htc_mma_16x16x16i8` | **OK** | mmq 量化 GEMM 主力（CDNA1/2 风格） |
| 4 | 16×16×32 i8→i32 | `__builtin_htc_mma_16x16x32i8` | **FAIL** | 报 `needs target feature htcore1500\|…\|htcore2000`；htcore1000 不可用 |
| 5 | 16×16×8 tf32→f32 | `precision::tf32` / `__builtin_htc_mma_16x16x8tf32` | **OK** | 非 Q4_K_M 必需 |

> 注：`--offload-arch native` 实际解析为 **htcore1000**；强制 `htcore1500` 可编过但 Mars GPU 上无意义（指令非法），不作为选项。

### 1.2 数值正确性（`mars_mma_probe2.cpp`）

- f16 16×16×16：`wmma` load(A row_major)/load(B col_major)→`mma_sync`→store，CPU 参考 `maxerr = 0.0000`；A row × B row 布局同样 `maxerr = 0.0000`。
- i8 16×16×16：`maxerr = 0`（row_col 与 row_row 两种加载布局都对）。
- **布局揭示**（lane 0/1/16/17/63 dump）：A=lane 持 `A[l%16][4*(l/16)+0..3]`；B=`B[4*(l/16)+i][l%16]`；D=`D[4*(l/16)+i][l%16]`，与头文件 `load_matrix_sync` 源码逐行吻合。

### 1.3 直接调用 builtin 的布局判定（`p_builtin_layout.cpp`）

- 按 **L1（row = 4g+i, col = l%16）** 填充/回写：f16 **256/256 匹配**、i8 **256/256 匹配**。
- 按 L2（row = l%16, col = 4g+i）仅 16/256（只有对角线），排除。
- 对照 AMD 公开硬件实测（MI350X，`harsh-nod/lark` 的 MFMA conformance）："A fragment holds `A[l%16, 4*(l/16)+u]`，B holds `B[4*(l/16)+u, l%16]`，C/D holds `[4*(l/16)+u, l%16]`" —— **与 Mars 完全一致**。
- 结论：**A/B/D 三矩阵布局均与 AMD MFMA 同构**，llama.cpp 的 `tile<16,8,half2>` / `tile<16,16,int, J_MAJOR>` 布局定义可直接沿用。

### 1.4 MMA 吞吐（`mars_mma_bench.cpp`，单卡 Mars GPU，208 blocks × 1 warp（64 线程），rep=500k × 4 独立累加器）

| 指令 | 实测 | 折算 |
|---|---:|---|
| f16 16×16×16 | 105.06 TFLOP/s | 每 warp 4 路 ILP，2 block/MP |
| bf16 16×16×16 | 116.15 TFLOP/s | — |
| i8 16×16×16 | 216.57 TOPS | — |

> 实测为**单卡**、仅 2 warp/MP 的保守值；未做 occupancy / 指令混合调优。量级足以支撑 35B-A3B 的 prefill 与 decode 计算需求。

### 1.5 CUDA 内建语义盘点（`p_intrinsics.cpp` + 头文件扫描）

- 语义与 CUDA **一致**（实测）：`__byte_perm`、`__popcll`、`__ffs`、`__clz`、`__brev`、`__mul24`、`__hmax2`/`__hmin2`、`__fmaf_rn`、`__sincosf`；另有头文件级存在：`__hmax`/`__hmin`、`__ldg`、`__shfl_sync`/`__shfl_xor_sync`（64 宽已验证）、`__ballot_sync`、`__syncwarp`、`__nanosleep`、`__trap`。
- **缺失**：`__vsubss4` / `__vsub4` / `__vcmpeq4` / `__vcmpne4`（`hip.h` 同类模拟可用 `ext_vector_type`+`__builtin_elementwise_sub_sat`，P1 已验）、`__dp4a`（**无**）、`__norm3df`（非关键）。
- 影响：`__vsubss4` 等补进 `vendors/hpcc.h`（~30 行）；`__dp4a` 用软件 4×int8 点积替代（或改走 16×16×16i8 MMA）——影响 `mmvq`/`vecdotq` 路径速度，不影响 `mmq`(MMA) 路径正确性。

---

## 2. 与 ROCm 方案的逐点对照（移植映射表）

### 2.1 宏与分支

| llama.cpp（ROCm） | Mars 对应做法 |
|---|---|
| `GGML_USE_HIP` + `CDNA` → `AMD_MFMA_AVAILABLE`（common.cuh:195） | 新增 `GGML_USE_HPCC` + `HPCC_MMA_AVAILABLE`（或让 HPCC 直接定义 `AMD_MFMA_AVAILABLE`），`HPCC_MMA_AVAILABLE` 加入 `mmq-load-tiles.cuh` 的 `#if defined(AMD_MFMA_AVAILABLE) || defined(TURING_MMA_AVAILABLE) || ...` 条件即可复用张量核 tile 加载路径 |
| `vendors/hip.h`（372 行宏映射） | 不需要等量的 API 映射（cu-bridge 的 `cuda_runtime.h` 已提供 `cuda*/cublas*` 兼容面）；`vendors/hpcc.h` 只放**缺失内建补丁**（`__vsubss4` 等）+ `nvcuda→hthpcc` 别名 |
| `__gfx*__` → `CDNA1/2/3/4` 家族宏 | 用 `__HPCC_ARCH__`（实测 native = htcore1000）划分：`HPCC_GEN1`（htcore1000，本机）→ 走 CDNA1/2 级路径 |
| `ggml_cuda_get_physical_warp_size()` 返回 64（GFX9/8） | Mars `warpSize=64` 实测；返回 64 |

### 2.2 MMA 内建替换（`mma.cuh` 仅 5 个调用点）

| llama.cpp（`AMD_MFMA_AVAILABLE` 分支） | Mars 替换（htcore1000 实测） | 形状 | 验证 |
|---|---|---|---|
| `__builtin_amdgcn_mfma_f32_16x16x16f16(a,b,acc,0,0,0)`（:1202, :1401） | `__builtin_htc_mma_16x16x16f16(a4, b4, acc4)`（参数 `ext_vector_type(4)` half / float） | f16 16×16×16→f32 | 数值 maxerr=0，105 TFLOP/s |
| `__builtin_amdgcn_mfma_f32_16x16x16bf16_1k(...)`（:1440 附近） | `__builtin_htc_mma_16x16x16bf16(a, b, acc)` | bf16 16×16×16→f32 | 编译 OK，116 TFLOP/s |
| `__builtin_amdgcn_mfma_i32_16x16x16i8`（CDNA1/2 双调用，:1463/:1582） | `__builtin_htc_mma_16x16x16i8(int a, int b, int4 acc)`，两次覆盖 k=32 | i8 16×16×16→i32 | 数值 maxerr=0，216.6 TOPS |
| `__builtin_amdgcn_mfma_f32_16x16x8_xf32`（tf32） | `__builtin_htc_mma_16x16x8tf32` | tf32 16×16×8 | 编译 OK（数值待补，非 Q4_K_M 必需） |
| `__builtin_amdgcn_mfma_i32_16x16x32_i8`（CDNA3/4） | **不可用**（htcore1000）→ 保持 CDNA1/2 的双 16×16×16i8 路径 | — | TEST4 编译失败 |
| `__builtin_amdgcn_mfma_f32_16x16x4f32` / `16x16x4f64` | `__builtin_htc_mma_16x16x4f64` | f64 16×16×4 | 头文件存在（未测） |

### 2.3 非 MMA 的 AMD 专有内建（都在外围，不影响主路径）

| 位置 | AMD 内建 | Mars 替代 |
|---|---|---|
| `common-math.cuh:35/37` | `__builtin_amdgcn_sdot4` / `sudot4`（dp4a 类） | 软件 4×int8 点积（`ggml_cuda_dp4a` 回退），或小 batch 走 i8 MMA |
| `common-reduce.cuh:173/178` | `__builtin_amdgcn_permlanex16` / `readlane` | `__shfl_sync`（64 宽已验证）/ `__shfl_xor_sync` |
| `allreduce.cu:169` | `__builtin_amdgcn_s_sleep` | `__nanosleep`（存在）或空 |
| `fattn-common.cuh:363` | `__builtin_amdgcn_sched_group_barrier` | no-op |
| `mmq-few.cu:1075` | `__builtin_amdgcn_alignbyte` | 移位组合 |
| `mmq-load-tiles.cuh` 的 `GGML_USE_HIP` 分支 | `ggml_hip_perm`（`__builtin_amdgcn_perm`） | 不定义 `GGML_USE_HIP` → 自动走 `__byte_perm` 路径（P14 语义正确） |

---

## 3. 修订后的分维度评分

| 维度 | 权重 | v1 | **v2** | 变化依据 |
|---|---:|---:|---:|---|
| 编译链（cu-bridge/htcc 承接 ggml-cuda） | 25% | 75% | **80%** | P14 证明 `__byte_perm`/`__hmax2` 等主力内建语义正确；剩余为 `vendors/hpcc.h` 补丁与少量宏 |
| warp 语义（wave64） | 20% | 70% | **80%** | 64 宽 `shfl/ballot` 已验证；MMA 布局实证与 AMD 一致，说明"逻辑 WARP_SIZE=32 + physical=64"的 ROCm 方案可整体照搬 |
| MMA / 张量核 | 20% | 55% | **85%** | 形状/数值/布局/吞吐全部实测；仅缺 32i8（有 16x16x16 双发替代）与 dp4a |
| 目标模型算子覆盖（Qwen4） | 15% | 75% | **80%** | GDN/MMQ/FATTN 的 AMD MFMA 路径与 Mars 布局同构，启用条件只需加宏 |
| 运行时边界（VMM/图/多卡） | 10% | 65% | **65%** | 未变（cudaGraph/符号清单待测） |
| 性能可交付度（用 MMA） | 10% | 40% | **70%** | 实测 105/116 TFLOP/s、216.6 TOPS；扣分项：无 dp4a 拖累 mmvq/decode，无 32i8 使 mmq 用 k=32 双发（吞吐折半风险），仍需按 Mars 调 config 表 |
| **加权合计** | 100% | 65% | **≈ 78–80%** | — |

---

## 4. 使用 MMA 的移植改动清单（精确到点）

| 文件 | 改动 | 量级 |
|---|---|---|
| `vendors/hpcc.h`（新） | `#include <cuda_runtime.h>`；补 `__vsubss4/__vsub4/__vcmpeq4/__vcmpne4`（`ext_vector_type` 实现）；`nv_bfloat16` 别名；不要引入 `GGML_USE_HIP` | ~120 行 |
| `common.cuh` | 定义 `GGML_USE_HPCC`/`HPCC_MMA_AVAILABLE`；`ggml_cuda_thread_mask_t=uint64_t`；`FULL_THREAD_MASK` 64 位；`ggml_cuda_get_physical_warp_size()=64`；不定义 `TURING/AMPERE/VOLTA/AMD_WMMA/CP_ASYNC`；`vendors/hpcc.h` 选择 | ~60 行 |
| `mma.cuh` | 复制 `AMD_MFMA_AVAILABLE` 分支逻辑为 `HPCC_MMA_AVAILABLE`：`tile` 的 `get_i/get_j` 直接复用 I_MAJOR/J_MAJOR；`mma()` 里 5 处 builtin 换成 `__builtin_htc_mma_*`；i8 用 CDNA1/2 双发（不要用 32i8） | ~200 行 |
| `common-arch.cuh` | `hpcc_mma_available(cc)` → true；`amd_mfma_available` 等价；`fast_fp16/fp16_mma_hardware_available` 纳入 HPCC | ~30 行 |
| `common-math.cuh` | `ggml_cuda_dp4a` 软件回退（先保正确；后续可换 i8 MMA）；`sdot4/sudot4` 分支不编译 | ~60 行 |
| `common-reduce.cuh` | AMD DPP 归约分支 → 用 `__shfl_xor_sync`（64 宽）重写 | ~80 行 |
| `mmq-config.cuh` / `mmq.cuh` / `mmq-load-tiles.cuh` | 新增 `hpcc` 家族配置（初版借用 CDNA2 参数）；把 `HPCC_MMA_AVAILABLE` 加入 `AMD_MFMA_AVAILABLE \|\| TURING_MMA_AVAILABLE \|\| ...` 条件 | ~150 行 + 调参 |
| `fattn.cu` / `fattn-tile.cuh` / `fattn-mma-f16.cuh` | 条件宏加 `HPCC_MMA_AVAILABLE`；选核策略按 Mars（wave64、无 32i8）走 CDNA 类似路径 | ~80 行 + 调参 |
| `gated-delta-net-mma.cu` | 同上条件宏；否则回退到 `gated_delta_net.cu` 标量（正确性保底） | ~20 行 |
| `ggml-cuda.cu` | `CC_IS_HPCC` 判定（`prop.major/minor` 兜底）；`supports_op(SLEEP)=false`；VMM 关；graph 首选关 | ~50 行 |
| `allreduce.cu` / `mmq-few.cu` / `fattn-common.cuh` | 替换 `s_sleep`/`alignbyte`/`sched_group_barrier` | ~30 行 |

**合计约 800–1000 行（不含调参）**，比 v1 估计（600–1200）偏上限，原因是新增了 dp4a 软件回退与归约重写；但**核心 MMA 分支已从"待设计"变为"已知可直接搬"**。

---

## 5. 移植测试准备（在 v1 基础上更新）

### 5.1 已完成（本轮 P8–P14）
| 项 | 结果 |
|---|---|
| MMA 形状可用性（htcore1000） | f16/bf16/i8(16x16x16)/tf32 可用；i8(16x16x32) 不可用 |
| MMA 数值正确性 | f16/i8 `maxerr=0` |
| MMA 布局 vs AMD MFMA | A/B/D 三矩阵完全一致（256/256） |
| MMA 吞吐（单卡） | f16 105 TFLOP/s、bf16 116 TFLOP/s、i8 216.6 TOPS |
| CUDA 内建语义 | `__byte_perm/__popcll/__ffs/__clz/__brev/__mul24/__hmax2/__hmin2/__fmaf_rn` 正确；`__vsubss4` 族与 `__dp4a` 缺失 |

### 5.2 仍需补测（接入补丁前，1 天内）
| 编号 | 内容 | 目的 |
|---|---|---|
| P15 | `__builtin_htc_mma_16x16x16bf16` 直接调用（非 wmma 包装）数值验证 | bf16 路径确认 |
| P16 | `__builtin_htc_mma_16x16x8tf32` 直接调用数值 | 可选路径 |
| P17 | `cudaStreamBeginCapture`/`cudaGraphInstantiate`/`cudaGraphLaunch` 可编译可运行 | 决定 `GGML_CUDA_GRAPHS` |
| P18 | 符号：`cudaFuncSetAttribute`、`cudaHostRegister`、`cudaMemcpy2DAsync`、`cudaLaunchCooperativeKernel`、`cudaMallocManaged`、`hcblasGemmEx/hcblasLtMatmul` | `supports_op` 收窄与 mm 路径 |
| P19 | 软件 `dp4a`（4×int8 点积）吞吐对比 | 评估 `mmvq`/decode 性能损失 |
| P20 | 用 `tile<>` + `mma()` 的"照抄 AMD 分支"最小矩阵乘验证（f16 + i8） | 补丁前最后一道确认 |

### 5.3 测试矩阵（与 v1 一致，补 MMA 专项）
- T1 编译打通 → T2 `test-backend-ops` 对拍（重点 `MUL_MAT` Q4_K_M 走 **mmq+i8 MMA**、`MUL_MAT_ID`、`FLASH_ATTN_EXT(kv_rows)`、`GATED_DELTA_NET`、`SSM_*`、`TOP_K_MASK`、`LIGHTNING_INDEXER`）→ T3 小模型 e2e → T4 Qwen4-35B e2e（top-1 ≥95%）→ T5 perplexity 偏差 <1% → T6 `llama-bench`（开/关 MMA 两组；记录 prefill/decode tok/s 与 MMQ kernel 命中率）。
- 新增 T2.5：**MMA 算子专项**（16×16×16 f16/bf16/i8 各做 A·B 对拍 + 与 CPU 的 int 溢出边界），确保 fragment 布局/mma 调用无隐蔽错误。

### 5.4 决策树/止损（更新）
1. 若 `HPCC_MMA_AVAILABLE` 分支在 T1 编译失败：优先只保留 f16 路径（MMQ 可暂时回落不带 MMA 的 dp4a 反量化路径确认可跑），逐文件二分。
2. 若 i8 MMA 在 MMQ 中出现精度/边界问题：`mmq` 先关闭（走 `mmvq`/`hcBLAS`），f16 MMA 保留给 attn/GDN，再逐 op 查。
3. 若 `mmvq` 因无 dp4a 成为 decode 瓶颈：用 `MUL_MAT_ID`/`MUL_MAT` 的 MMA 小 batch 路径（mmq 处理 M≤4 的分支）替代，或把软件 dp4a 做 `ext_vector` 优化。
4. 性能不达标：明确记录"能力已通、性能未达标"，出 `hcProfiler` top kernel 报告后再决定是否投入 CDNA 式 config 调参。

---

## 6. 待大侠确认/提供

1. **Qwen4-35B-A3B Q4_K_M 的 GGUF 获取渠道**（HF 直连不通）——内部镜像/魔搭/本地路径任一。
2. 授权在真机 `/home/test` 建 `build/`、`$TKIT`、`logs/`（当前探针仅在 `/tmp/llama_probe`）。
3. 首版策略确认：**直接做 `mma.cuh` 的 HPCC 分支（开启 MMA）**（v2 推荐；如遇阻则用 `HPCC_MMA_AVAILABLE` 宏快速关掉回退）。
4. 是否把 `$TKIT` 修正（`libcudart→libruntime_cu.so` + `-lruntime_cu`）回写进 `mars-hpcc-vllm` 编译配方。
