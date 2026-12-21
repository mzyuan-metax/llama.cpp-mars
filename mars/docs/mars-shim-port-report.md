# llama.cpp 移植 Mars HTHPCC 实测报告（模拟函数插件 / Shim 方案）

- 日期：2026-12-18
- 目标平台：Mars GPU ×2（htcore1000），HTHPCC SDK 3.10.2.6，htcc 1.0.0（clang 19）
- 源码基线：llama.cpp **v1.2.0**（commit `7b923e60`，本地目录 `llama.cpp/`）
- 结论：**方案成立，且已闭环验证**——补丁仅 9 个文件 / 309 行（只动 `ggml/`，llama 库 227 个源文件 0 修改），真机完成全量编译链接、算子级验证 **47483/47483 通过**、真实模型端到端推理跑通（Qwen3-0.6B Q4_K_M，144.6 tok/s，29/29 层全部 offload 至 2 张 Mars GPU，贪心输出与 CPU 基线逐字一致）。

---

## 1. 方案概述：GGML_USE_HIP + GGML_USE_HPCC 双宏"模拟函数插件"

思路：不新写一套后端、也不改写 kernel，而是让 llama.cpp 误以为自己运行在 **ROCm / CDNA3 (gfx942)** 上，由一层薄 vendor shim 把 AMD 专有内建与宏翻译到 Mars htcc 的能力集上。

三个关键决策：

1. **用 `GGML_USE_HIP` 激活 ROCm 路径**：CDNA/wave64 的 `#ifdef GGML_USE_HIP` 分支（warehouse tile<> 抽象、cdna mmq 配置、MMF、moe cache 等）全部复用。
2. **用 `GGML_USE_HPCC` 做差异隔离**：把 HIP 专有的 DPP/swizzle 归约（`common-reduce.cuh`）、`v_dot2_f32_f16` inline asm（`common-math.cuh`）、`prefetch` asm（`internal-ops.cu`）、读全局函数指针的 `constexpr`（`mma.cuh`）以及 32×32 i8 MMA（Mars GPU 无对应 builtin）绕过，改走通用 `__shfl_xor_sync`（64 宽）与软件回退。
3. **编译期伪装 CDNA3、运行期伪装 CC_CDNA3**：`vendors/hpcc.h` 定义 `CDNA`/`CDNA3` 与 `__CUDA_ARCH__ 1300`；`ggml_cuda_init` 中把 `devices[id].cc` 强制置为 `GGML_CUDA_CC_CDNA3`（0x942）并设置 `smpbo = sharedMemPerBlockOptin`，于是 `amd_mfma_available`、`mmq get_config` 选 CDNA 配置、`mmf` 等全部自然落入 CDNA 分支。

### 1.1 内建映射（`vendors/hpcc.h`，约 180 行）

| AMD 内建 / 宏 | Mars htcc 实现 |
|---|---|
| `__builtin_amdgcn_mfma_f32_16x16x16f16` | `__builtin_htc_mma_16x16x16f16(a,b,c)` |
| `__builtin_amdgcn_mfma_f32_16x16x16bf16_1k` | `__builtin_htc_mma_16x16x16bf16(a,b,c)` |
| `__builtin_amdgcn_mfma_i32_16x16x16i8` | `__builtin_htc_mma_16x16x16i8(a,b,c)` |
| `__builtin_amdgcn_mfma_i32_16x16x32_i8` | 拆成 lo32 / hi32 两次 `htc_mma_16x16x16i8` 累加（Mars GPU 无 16x16x32 builtin） |
| `__builtin_amdgcn_mfma_f32_16x16x8_xf32` | `__builtin_htc_mma_16x16x8tf32(a,b,c)` |
| `__builtin_amdgcn_sdot4` / `sudot4` | 软件 `__dp4a`（`ext_vector_type(4) signed char` 逐字节乘加） |
| `__builtin_amdgcn_alignbyte` | 移位 + 拼接软件实现 |
| `__builtin_amdgcn_readlane` | `__shfl_sync(0xffffffffffffffffULL, v, lane)` |
| `__builtin_amdgcn_s_sleep` / `sched_group_barrier` | `__nanosleep(100)` / no-op |
| `__vsub4` / `__vcmpne4` / `__byte_perm` / `__shfl_*` | htcc 原生提供（探针验证语义一致） |
| HIP 头/宏 | 转 cu-bridge：`cuda_runtime.h`、`cublas_v2.h`/`cublasLt.h`（→ hcBLAS）、`cooperative_groups.h`（`hpcc_include/hip/hip_cooperative_groups.h` 转发） |

### 1.2 补丁清单（`local-patch/llama.cpp-hpcc-shim.patch`，309 行）

| 文件 | 改动 |
|---|---|
| `ggml/src/ggml-cuda/vendors/hpcc.h` | 新增：全部内建/宏映射与 `__dp4a` 软件实现 |
| `ggml/src/ggml-cuda/vendors/hpcc_include/hip/hip_cooperative_groups.h` | 新增：转发到 cu-bridge `cooperative_groups.h` |
| `ggml/include/ggml-cuda.h` | `GGML_CUDA_NAME="HPCC"`、`GGML_CUBLAS_NAME="hcBLAS"` |
| `ggml/src/ggml-cuda/common.cuh` | vendor 头选择加 `GGML_USE_HPCC`；`GGML_COMMON_DECL_HIP/IMPL_HIP` 块避开；`ggml_cuda_get_physical_warp_size()` 在 HPCC 下返回 64 |
| `ggml/src/ggml-cuda/common-reduce.cuh` | 2 处 `#if defined(GGML_USE_HIP)` → `&& !defined(GGML_USE_HPCC)`，走通用 `ggml_cuda_shfl_xor` / `shfl_up` 归约 |
| `ggml/src/ggml-cuda/common-math.cuh` | `V_DOT2_F32_F16_AVAILABLE` 在 HPCC 下关闭（不生成 `v_dot2` asm） |
| `ggml/src/ggml-cuda/internal-ops.cu` | `prefetch.global.L1` asm 在 HPCC 下不编译 |
| `ggml/src/ggml-cuda/mma.cuh` | ① `tile<I,J,...>` 的 `ne` 用常量 64（避免 host pass 在全局初始化中引用 `__device__` 函数导致 htcc 报错）；② 32×32 i8 `mma()` 分支在 HPCC 下关闭 |
| `ggml/src/ggml-cuda/ggml-cuda.cu` | init 时置 `smpbo`/`cc=GGML_CUDA_CC_CDNA3`，日志打印 HPCC (CDNA3-compat) |

> 补丁可通过 `git apply` 重新应用到 v1.2.0 源码树；已用 `git apply --check -R` 校验完整一致。

---

## 2. 真机构建方法（无 cmake / ninja）

真机 `/home/test`（Ubuntu 22.04，128 核，无 cmake/ninja/pkg-config，有 gcc/g++/make/python3/git）。构建脚本：`remote/build.sh`（ggml + ggml-cuda + test-backend-ops）、`remote/build_llama.sh`（llama 库 227 源 + gen_demo）。

### 2.1 ggml-cuda 设备端编译参数（核心配方）

```bash
source /etc/profile.d/hpcc.sh
htcc -x hpcc -offload-arch native -O2 -std=c++17 --hpcc-path=/opt/hpcc \
  -I/opt/hpcc/tools/cu-bridge/include \
  -I/opt/hpcc/include -I/opt/hpcc/include/hcblas \
  -I ggml/src/ggml-cuda/vendors/hpcc_include \
  -I ggml/include -I ggml/src -I ggml/src/ggml-cuda \
  -DGGML_USE_HIP -DGGML_USE_HPCC -DGGML_HIP_NO_VMM \
  -DGGML_CUDA_FA_QUANTS=\"f16,f16\" \
  -DGGML_CUDA_FA_<K>_<V>=0/1 ...   # 64 个 KV 组合宏，仅 f16_f16=1
  -c <file>.cu -o <file>.o
```

要点：
- **必须加 `-I/opt/hpcc/include/hcblas`**（cu-bridge `cublasLt.h` 内部 `#include "hcblasLt.h"`）。
- 编译期只实例化 **f16×f16** 的 FlashAttention（其余 KV 量化组合宏置 0），覆盖 Qwen 系列主路径；如需其它 FA KV 组合，在 `GGML_CUDA_FA_QUANTS` 追加并重编 `fattn*.cu` 实例即可。
- 链接：`htcc -o <exe> obj/*.o --hpcc-path=/opt/hpcc -L/opt/hpcc/lib -lruntime_cu -lhcblas -lhcblasLt -ldl -lpthread`。
- Host 端（ggml 通用/CPU 后端与 llama 库）用 `g++ -O2 -std=c++17 -pthread -D_GNU_SOURCE -D_XOPEN_SOURCE=600 -DGGML_SCHED_MAX_COPIES=1 -DGGML_USE_CUDA -DGGML_USE_CPU`。

### 2.2 本地/远程辅助脚本

- `remote/r.py`：`run '<cmd>' [timeout]`、`put <local> <remote>`、`get <remote> <local>`、`sync <relpath>`。
  - Windows Git Bash 下调用需 `export MSYS_NO_PATHCONV=1; export MSYS2_ARG_CONV_EXCL="*"`，否则 `/home/test/...` 会被 MSYS 转成 Windows 路径导致 sftp 报 `FileNotFoundError`。
- 构建产物：`/home/test/llama/build/obj/*.o`（178 个 ggml/ggml-cuda 目标文件）、`/home/test/llama/build/llama_obj/*.o`（llama 库 227 源 + gen_demo）、可执行 `test-backend-ops`（227 MB）、`gen_demo`（231 MB）。

---

## 3. 验证结果

### 3.1 算子级：`test-backend-ops`（全量）

- 结果：**47483 OK / 0 FAIL**，`3/3 backends passed`（HPCC0、HPCC1、CPU）。
- 关键算子：`MUL_MAT` 5831 条，`MUL_MAT_ID` 3212 条，`FLASH_ATTN_EXT` 9142 条，`GATED_DELTA_NET` 216 条，`SSM_SCAN` 112 条，全部 OK（覆盖 MMQ 的 q4_K/q6_K 等量化矩阵乘、MMF、FA MMA f16、MoE 路由的 MUL_MAT_ID）。
- 日志：真机 `/home/test/llama/logs/full.txt`、`logs/mulmat.txt`。

### 3.2 端到端：Qwen3-0.6B Q4_K_M GGUF 推理（`gen_demo`）

- 设备识别：
  ```
  ggml_cuda_init: found 2 HPCC devices (Total VRAM: 130240 MiB):
    Device 0: Mars GPU, HPCC (CDNA3-compat 0x942), VMM: no, Wave Size: 64, VRAM: 65120 MiB
    Device 1: Mars GPU, HPCC (CDNA3-compat 0x942), VMM: no, Wave Size: 64, VRAM: 65120 MiB
  ```
- 分层：`load_tensors: offloaded 29/29 layers to GPU` — layer 0–14 → HPCC0（133.91 MiB），layer 15–28 → HPCC1（238.74 MiB），splits=3（含 1 个 host split）。
- 输出（`-ngl 999`，prompt `The capital of France is`，n_predict 32，贪心）：
  ```
  output:  Paris. The capital of France is also the capital of the country. The capital of France is also the capital of the country. The capital of France is also
  --- generated 32 tokens in 0.22 s = 144.6 tok/s   (model loaded in 0.19 s)
  ```
- 与 CPU 基线（`-ngl 0`，95.4–98.0 tok/s）**贪心输出逐字一致**，说明数值路径正确。
- 日志：`remote_stage/gen_demo_gpu.log`、`remote_stage/gen_demo_cpu.log`。

### 3.3 观察到的细节与限制

- `token_embd.weight (q6_K)` 因 `HPCC_Host` 缓冲类型不支持而回退到 CPU（日志：`cannot be used with preferred buffer type HPCC_Host, using CPU instead`）；不影响正确性，也不改变其余层 GPU 卸载。如需全 GPU，可在 CMake/构建期放开对应量化对量化缓冲的支持。
- CPU 基线日志中有一次 `ggml_backend_sched_alloc_splits: failed to allocate graph, reserving` 的重试打印（schedule 扩容一次后成功），属正常行为。
- 未启用 VMM（`GGML_HIP_NO_VMM`），不需要 `cuMem*` 系列接口。
- 当前只编译/使用了 f16-f16 的 FlashAttention 实例；若 35B MoE 模型（如 Qwen4-35B-A3B）使用其它 KV 量化组合或 DSA/MLA 类 FA，需要按同样方式追加实例化宏。

---

## 4. 对 Qwen4-35B-A3B-GGUF 目标的适用性

- llama.cpp v1.2.0 源码中已存在 `qwen`, `qwen2moe`, `qwen3moe`, `qwen35`, `qwen35moe`, `qwen4exp` 等架构实现（`src/llama-arch.cpp` 与 `src/models/`），具备 Qwen4 系列 MoE 模型的加载与计算路径。
- MoE 所需的 `MUL_MAT_ID`（路由专家乘加）在 `test-backend-ops` 中 3212 条全部通过，覆盖 2 张卡的 HPCC 后端；MoE 层在 `llama-model` 层的设备分配同样是常规的 `load_tensors layer assigned to HPCC`。
- **待完成（外部依赖）**：(1) 获取 Qwen4-35B-A3B GGUF（Q4_K_M 约 36GB，真机 `/home/test` 有 235GB 空闲，可直接放下；需大侠提供模型下载渠道或上传）；(2) 真机下载后跑同一 `gen_demo` 做端到端与吞吐测试（显存 2×64GB 足够，权重可按 0–27 / 28–55 两层切到 HPCC0/1）；(3) 可选做 `perf` 模式基准与对拍。

---

## 5. 后续工作建议

1. **交付形态**：当前为"源码补丁 + 手工构建脚本"；若需给团队复现，建议在 llama.cpp 的 CMake 中新增 `GGML_HPCC` 选项（`enable_language(HIP)` 不适用，用 `htcc` 作为自定义编译器语言），并补充 `ggml-hpcc` 预设；本机 Windows 无 SDK，CMake 配置需在真机验证。
2. **大模型准备**：拿到 Qwen4-35B-A3B GGUF 后，按 3.2 同一流程验证，记录 prefill/decode 吞吐与显存占用。
3. **可选优化**：把 `token_embd` 的 q6_K 量化缓冲在 HPCC 上支持（避免 CPU 回退）；如需更高吞吐，再评估 MMQ/MMF 在 Mars GPU 上的调参（tile 配置、wave64 occupancy）。

---

## 6. 产物索引

| 路径 | 说明 |
|---|---|
| `local-patch/llama.cpp-hpcc-shim.patch` | 完整补丁（9 文件，309 行，含新增 `hpcc.h` 与 `hpcc_include`） |
| `remote/build.sh` | ggml/ggml-cuda/test-backend-ops 手工构建脚本（真机 `/home/test/llama/build.sh`） |
| `remote/build_llama.sh` | llama 库 + gen_demo 手工构建脚本（真机 `/home/test/llama/build_llama.sh`） |
| `remote/gen_demo.cpp` | 最小 llama.cpp 生成器（支持 `ngl` 参数对比 CPU/GPU） |
| `remote/r.py` | 远程执行/上传/下载辅助脚本 |
| `remote_stage/gen_demo_gpu.log` / `gen_demo_cpu.log` | 端到端推理日志 |
| `probe/` | 前期能力探针与 `mma-probe-2026-12-18.log` |
| `mars-port-feasibility.md` / `mars-mma-feasibility-v2.md` / `rocm-adaptation-report.md` | 前期调研与评估报告 |
