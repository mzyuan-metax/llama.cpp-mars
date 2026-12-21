# llama.cpp → Mars HTHPCC 迁移可行性与准备工作评估

- 评估日期：2026-12-18
- 评估对象：llama.cpp v1.2.0（`qwen4exp` 图）+ Qwen4-35B-A3B-GGUF Q4_K_M，单卡/双卡 Mars GPU 64GB
- 参考基线：llama.cpp 的 ROCm/HIP 适配（见 `rocm-adaptation-report.md`）与 Mars cu-bridge 编译链（见 `research-report.md`）
- 依据：**真机 `<offline-real-card-machine>` 实测探针**（2026-12-18，SDK 3.10.2.6，htcc 1.0.0 / clang 19），探针源码与结果在 `D:\WorkSpace\session-2026-12-18-llamacpp-mars\probe\`

---

## 0. 结论

| 目标 | 可行性 |
|---|---|
| **能力打通：Qwen4-35B-A3B Q4_K_M 在 Mars 上跑出正确结果** | **约 75%** |
| **性能可用（相对 Mars 硬件有意义的 tok/s）** | **约 45%** |
| **零补丁/改宏直接编译** | **< 10%**（内联 PTX `mma.sync` 被 htcc 后端硬拒） |
| 加权综合 | **约 65%** |

判断：**可以迁移，但必须像 ROCm 一样新增一套厂商分支（`GGML_USE_HPCC` 风格），而不是靠 cu-bridge 无感承接。** 真机实测已经确认了 ROCm 方案依赖的绝大多数原语在 Mars 上齐备（含 WMMA 级 MMA 指令与 64 宽 warp shuffle），同时确认了唯一的硬阻断点——内联 PTX。核心工程量集中在 `mma.cuh` 的 HPCC 分支与 warp64 语义对齐，其余是配置与门禁工作。

---

## 1. 真机实测证据（2026-12-18）

| 探针 | 测试内容 | 结果 | 结论 |
|---|---|---|---|
| P1 | `__attribute__((ext_vector_type(4)))` + `__builtin_elementwise_sub_sat`（`hip.h` 用来模拟 `__vsubss4`） | **编译通过并运行正确**（`has_elementwise_sub_sat=1`，饱和减结果 0xffffffff） | ROCm 的 intrinsic 模拟手法可直接搬用 |
| P2 | `warpSize`、`__shfl_xor_sync` 宽度语义、`__ballot_sync` 64 位掩码、模板 `__launch_bounds__` | `warpSize=64`；`xor32 width=64` 跨越 32 边界正确（lane0→32、lane33→1、lane63→31）；`width=32` 子波语义正确（lane33→49）；`down1` 正确；`ballot(0xffffffffffffffff, lane<40)=0x000000ffffffffff`；**模板 `__launch_bounds__(NT)` 编译运行均通过** | warp64 语义**原生可用**，且比 ROCm 编译器更宽松 |
| P3 | 内联 PTX `mma.sync.aligned.m16n8k16...` | **失败**：`fatal error: error in backend: Broken function found, compilation aborted!`（clang 前端放过，LLVM 后端崩溃） | **硬阻断**：llama.cpp 的 NVIDIA `mma.cuh` 分支不可编译，必须排除 |
| P4 | htcc 自带 MMA 能力 | 存在 `__builtin_htc_mma_16x16x16f16`、`_16x16x16bf16`、`_16x16x16i8`、`_16x16x32i8`、`_16x16x8tf32`、`_16x16x4f64`、`__builtin_htc_mov_shfl`、`__builtin_htc_bsm_bpermute`；头文件 `__clang_hpcc_mma_functions.h`（3163 行）实现 `hthpcc::wmma`（`nvcuda` 被宏映射为 `hthpcc`） | **Mars 有等价于 AMD MFMA/WMMA 的矩阵指令层**，可作为 `mma.cuh` 新分支的实现基础 |
| P5 | `__has_builtin` 系列 | `__shfl_xor_sync`/`__ballot_sync`/`__popcll`/`__dp4a` 都是"设备函数"而非 builtin（定义在 `__clang_hpcc_device_functions.h` / `__clang_hpccc_math.h`，由 cu-bridge 头引入）；`__builtin_amdgcn_*` 全无（预期） | 需通过 `#include cuda_runtime.h` + `-I cu-bridge/include` 使用；不能照抄 `hip.h` 的 amdgcn 内建 |
| P6 | 设备属性 | **`warpSize=64`、`mp=104`、`cc=10.0`、`sharedMemPerBlockOptin=65536`、name=`Mars GPU`** | 与之前校准一致；`prop.major/minor` 可用作 CC 回退 |
| P7 | `hthpcc::wmma`（16×16×16 f16，全 1 矩阵，期望 16.0） | `<<<1,32>>>` **错误**（c[0]=357.3）；`<<<1,64>>>` **正确**（c[0]=16.0, c[255]=16.0） | WMMA 类 API **可用**，但 fragment 按**整波 64 线程**布局，32 线程是错的——这直接印证 `WARP_SIZE=32` 硬编码风险，也说明 `mma.cuh` 新分支必须按 64 lane 布局写 `tile::get_i/get_j` |
| 编译参数 | 直编 `.cpp/.cu` 所需 flag | 需 `-I/opt/hpcc/tools/cu-bridge/include -I/opt/hpcc/include`，链接需 `-L/opt/hpcc/lib -lruntime_cu`；`cuda_runtime.h` 不会被默认搜索 | 构建准备必须落到 `$TKIT` 与链接参数上 |
| 链接库 | `wcuda*` 符号归属 | `wcudaMalloc` 等符号在 **`/opt/hpcc/lib/libruntime_cu.so`**；`libhcruntime.so` 的 `NEEDED` 不含 `runtime_cu` | **修正既有配方**：`$TKIT/lib64/libcudart.so` 应指向 `libruntime_cu.so`（或同时 `-lruntime_cu`），否则只 `-lcudart→libhcruntime` 会留未解析符号 |

---

## 2. 分维度可行性评分

| 维度 | 权重 | 评分 | 说明 |
|---|---:|---:|---|
| 编译链（cu-bridge/htcc 承接 ggml-cuda） | 25% | **75%** | C++17、`ext_vector_type`、template `__launch_bounds__`、shfl/ballot 均已验证；唯一硬阻断是内联 PTX（5 文件 55 处），但全部位于 `TURING/AMPERE_MMA_AVAILABLE`/`CP_ASYNC_AVAILABLE`/`SLEEP` 等宏门控内，可像 HIP 一样用新厂商宏排除 |
| warp 语义（wave64） | 20% | **70%** | `warpSize=64`、`__shfl_*_sync` width 语义已验证正确（甚至比 ROCm 宽松）；但 `WARP_SIZE=32` 编译期常量 246 处、`GGML_CUDA_FULL_THREAD_MASK` 在 CUDA 路径是 `uint32_t` 会被截成 `0xffffffff`（只覆盖半波）、`ggml_cuda_get_physical_warp_size()` 在非 HIP 下返回 32——三处都要在 HPCC 分支改掉；blockDim=32 的半波启动（P7）需逐 kernel 复核 |
| MMA / 张量核 | 20% | **55%** | `__builtin_htc_mma_*`（f16/bf16/i8/tf32/f64）与 `hthpcc::wmma` 可用，覆盖面接近 AMD MFMA；但 `mma.cuh` 的 `tile<I,J,T,layout>` 是 **32 线程** fragment 约定，Mars 是 **64 线程**（P7），需要仿 `AMD_MFMA_AVAILABLE` 分支新增 `HPCC_MMA_AVAILABLE` 的 tile 布局与 `mma()` 实现，并做布局探针确定 `get_i/get_j`。回退路径存在（关 MMA → mmvq/fattn-tile/GDN 标量 kernel），所以是"性能/工期风险"而非"能不能跑" |
| 目标模型算子覆盖（Qwen4） | 15% | **75%** | CUDA 侧 kernel 齐备（gated_delta_net 有标量回退 `gated_delta_net.cu`，`gated-delta-net-mma.cu` 是加速版；ssm-conv/scan、top_k_mask、lightning_indexer、fattn kv_rows 均在）；主要风险是逐算子精度对拍的工作量，而非缺失 |
| 运行时边界（VMM/图/多卡/内存） | 10% | **65%** | VMM 可关（`-DGGML_CUDA_NO_VMM=ON`）；HIP graph 类比 `cudaGraph*`，cu-bridge 是否支持 graph capture 未测（列为 P8）；NCCL 关、走内置 AllReduce；RCCL 在 Mars 有 hccl 但接口不同需另配 |
| 性能可交付度 | 10% | **40%** | 无 NVIDIA tensor path；即便 MMA 分支打通，MMQ/fatnn 的 wave64 家族调参（I/J/nthreads/occupancy/SRAM 布局）需要按 Mars 实机调；短期应视为"正确性优先" |
| **加权合计** | 100% | **≈ 65%** | 其中"能跑对"≈75%，"跑得快"≈45% |

---

## 3. 缺口清单（按文件，给补丁设计用）

| 文件 | 需要做什么 | 依据 |
|---|---|---|
| `ggml/src/ggml-cuda/common.cuh` | 新增 `GGML_USE_HPCC` 分支：选 `vendors/hpcc.h`；`ggml_cuda_thread_mask_t → uint64_t`；`GGML_CUDA_FULL_THREAD_MASK` 保持 64 位；`ggml_cuda_get_physical_warp_size() → 64`；`ggml_cuda_syncwarp()` 空或保留；`CPU/PDL/CUB` 不定义；`TURING/AMPERE/BLACKWELL/VOLTA_MMA_AVAILABLE` 不定义；新增 `HPCC_MMA_AVAILABLE`（及必要时的 `HPCC_WMMA_*`）；`ggml_cuda_get_max_cpy_bytes()→16` | P3/P7/§4 |
| `vendors/hpcc.h`（新，仿 `hip.h`） | include `cuda_runtime.h`（cu-bridge 会做 `cuda*→wcuda*` 宏映射，**不要重复定义**）；定义 `FP8_AVAILABLE`（如 cu-bridge fp8 可用）；补齐 `__vsubss4`/`__vsub4`/`__vcmpeq4`/`__vcmpne4`（用 P1 验证过的 `ext_vector_type` 方案）；`__trap`；`nv_bfloat16` 等别名 | P1/P5 |
| `mma.cuh` | **排除 NVIDIA PTX 分支**；新增 `HPCC_MMA_AVAILABLE` 的 `tile` 与 `mma()` 实现（首选 `__builtin_htc_mma_16x16x16f16/bf16/i8/tf32` 直接映射 `tile<16,16>` 等；或走 `hthpcc::wmma`），fragment 布局按 64 lane 写 `get_i/get_j`（先做布局探针 P11 再写） | P3/P4/P7 |
| `common-math.cuh` | `ggml_cuda_dp4a`：Mars 无 `__dp4a` builtin（P5）；先标量/`ext_vector_type` 乘法路径保正确，后续看 htcc 是否有对应指令；`ggml_cuda_mad(half2)` 保持通用实现 | P5 |
| `convert.cuh` / `common-float.cuh` | fp8/bf16 转换：检查 cu-bridge 头里 `__nv_cvt_fp8_*` 是否存在（未测，P10）；缺则用软件转换 | — |
| `mmq-config.cuh` | 新增 `hpcc` 家族返回表（初版可全部回退 `pascal-dp4a` 等价配置或直接关闭 MMQ，让 `MUL_MAT` 走 `mmvq`/`hcBLAS`）；`amd_mfma_available/amd_wmma_available` 等价谓词 `hpcc_mma_available(cc)` | — |
| `ggml-cuda.cu` | `GGML_CUDA_CC_IS_HPCC`（`OFFSET_HPCC + cc`，用 `prop.major/minor` 兜底）；`supports_op` 对 `SLEEP` 返回 false；VMM 关；检查 `cudaLaunchCooperativeKernel` / `cudaHostRegister` / `cudaMemcpy2DAsync` 在 cu-bridge 的符号支持（P9） | P6 |
| `gated-delta-net-mma.cu` / `fattn-mma-f16.cuh` / `mmf.cuh` | 需要把 `AMPERE_MMA_AVAILABLE || AMD_*_AVAILABLE` 的宏条件补上 `HPCC_MMA_AVAILABLE`（否则 `NO_DEVICE_CODE`）；或第一版全部关掉走标量回退 | gated_delta_net.cu:592-607 有回退分支 |
| `fattn-tile.cuh` / `fattn.cu` | AMD 有独立 config 表与选核策略；Mars 初版用默认 NVIDIA 分支 + `warp_size=64`，需验证 `nwarps`/`ncols` 假设；后续再按 Mars GPU 调参 | — |

**代码量估计**：新增/修改约 **600–1200 行**（`vendors/hpcc.h` ~150、`mma.cuh` 分支 ~200、`common.cuh` ~80、`ggml-cuda.cu` ~60、`mmq/fattn` 配置与条件 ~150–500），集中在 8–10 个文件。相对 ROCm 稳态 751 行的量级相当，但**调参部分（MMQ 家族表、fatnn 选核）是持续工作**。

---

## 4. 移植测试需要准备的事情

### 4.1 环境与物料（P0 前）

| 项 | 内容 | 状态 |
|---|---|---|
| 真机 | `<offline-real-card-machine>`，2×Mars GPU 64GB，SDK 3.10.2.6，离线；`source /etc/profile.d/hpcc.sh`；用户 `test` 在 `video` 组 | ✅ 已可用 |
| 工具 | **cmake 4.5.1**（Linux x86_64 tar.gz，67MB）+ **ninja 1.13.2**（可选，make 已有）；均需带入 | ⬜ 待带入 |
| 源码 | llama.cpp v1.2.0 裁剪包（去 `.git`/`docs`/`models/*.gguf`，约 86MB → tar.gz 20–30MB） | ✅ 本地已有 |
| `$TKIT` | 虚拟 CUDA Toolkit：`include`→`cu-bridge/include`；`lib64` 软链 **`libcudart.so/.so.11.0/.so.11.7.60`、`libcudart_static.a` → `$HPCC/lib/libruntime_cu.so`**（P2 修正：不要只链 `libhcruntime.so`）；`libcuda.so`→`libsymbol_cu.so`；`libcublas*`→`libhcblas*.so`；`libnccl`→`libhccl.so`；`libcurand`→`libhcrand.so`；`libcudnn`→`libhcdnn.so`；`bin/` 放 mock `a.out`/`conf.json`；`nvvm/libdevice/libdevice.bc` 空占位 | ⬜ 按修正后重搭 |
| `nvcc` shim | 探测走 `mock_nvcc.py`（报 11.6.55），编译透传 `cu-bridge/bin/cucc`；**禁 `CUCC_CMAKE_ENTRY=2`** | ⬜ 复用 vLLM 配方 |
| env | `HPCC_PATH`、`CUDA_PATH=$TKIT`、`CUCC_PATH`、`CUBRIDGE_HOME`（可写）、`CPATH=$TKIT/include`、`LD_LIBRARY_PATH=$HPCC_PATH/lib:...` | ⬜ |
| 模型 | 冒烟：Qwen3-0.6B / Qwen2.5-0.5B Instruct **Q4_K_M**（0.5–1GB）；目标：**Qwen4-35B-A3B-GGUF Q4_K_M**（~36GB，常驻 ~22GB） | ⬜ HF 不可直连，等内部/镜像渠道 |
| 磁盘 | 254GB 可用：源码 0.1GB + build 5–15GB + 模型 36GB + staging ≈ 80GB 内 | ✅ 足够（建 build 于 `/home/test`） |
| CPU 参考基线 | 同机 `-ngl 0`（128 vCPU）跑同一 GGUF 得 logits/top1/perplexity；固定 prompt + 固定 seed | ⬜ |

### 4.2 源码补丁与构建准备（阶段 A）

1. 建本地工作分支 + 补丁目录（`patches/0001-vendor-hpcc.patch` 等），保证可回放。
2. 首版 CMake（沿用 `research-report.md` §3.3 并在 `$TKIT` 修正后）：
   `-DGGML_CUDA=ON -DCMAKE_CUDA_COMPILER=$TKIT/bin/nvcc -DCMAKE_CUDA_ARCHITECTURES=80 -DCUDAToolkit_ROOT=$TKIT -DGGML_NATIVE=OFF -DGGML_CUDA_GRAPHS=OFF -DGGML_CUDA_NO_VMM=ON -DGGML_CUDA_NCCL=OFF -DGGML_CUDA_FA=ON -DLLAMA_CURL=OFF -DLLAMA_BUILD_TESTS=OFF`
   并在 linker flags 追加 `-L$HPCC/lib -lruntime_cu -lhcruntime`。
3. **两步编译策略**（降低调试面）：
   - 第一步只编 `ggml-base` + 少量 `ggml-cuda` 源（`ggml.c`+`common`+`ggml-cuda.cu` 等），确认 cu-bridge 头/库/链接 OK；
   - 第二步全量编 `ggml-cuda`，先把编译错误按文件归类，确认是否只有 PTX 类（预期）；
   - 第三步打 `GGML_USE_HPCC` 补丁（`common.cuh`/`vendors/hpcc.h`/`mma.cuh` 首版先关 MMA），再全量编。
4. 构建开关约定：
   - 先关：`GGML_CUDA_GRAPHS=OFF`、`GGML_CUDA_NO_VMM=ON`、`GGML_CUDA_NCCL=OFF`、`GGML_CUDA_FA=ON`（tile 路径）
   - 环境变量：首版设 `GGML_CUDA_DISABLE_GRAPHS=1` 兜底；`GGML_CUDA_DEVICES` 暂不动。

### 4.3 追加探针（P8–P12，接入补丁前做，1 天内）

| 编号 | 探针 | 影响 |
|---|---|---|
| P8 | `cudaStreamBeginCapture` / `cudaGraphInstantiate` / `cudaGraphLaunch` 在 cu-bridge 是否可用 | 决定 `GGML_CUDA_GRAPHS` 开关 |
| P9 | 符号清单：`nm -D` 查 `cudaLaunchCooperativeKernel`、`cudaHostRegister`、`cudaMemcpy2DAsync`、`cudaFuncSetAttribute`、`cudaDeviceCanAccessPeer`、`cudaStreamCreateWithFlags`、`cudaMemsetAsync`、`cudaEventRecord`、`hcblasGemmEx/hcblasLtMatmul`（`libhcblas*.so`） | 决定 `supports_op` 收窄项与 mm 路径 |
| P10 | `cuda_fp8.h` / `cuda_bf16.h` 的 `__nv_cvt_fp8_*`、`__bfloat1622float2` 可用性；`__dp4a` 是否有设备函数实现 | 决定 `convert.cuh`/`common-math.cuh` 分支 |
| P11 | **wmma fragment 布局探针**：`hthpcc::wmma::fragment<accumulator,16,16,16,float>` 每 lane 持有 8 个 float 的 `(i,j)` 映射（print lane → element 坐标），以及 A/B fragment 的 lane→(i,j) 映射 | 写 `mma.cuh` 的 `tile::get_i/get_j` 必需，**这是 MMA 分支的前置** |
| P12 | `cudaGetDeviceProperties` 的 `integrated`/`unifiedAddressing`、`cudaMallocManaged` 是否可用、`cudaMemcpyAsync` 对 36GB mmap 张量的表现（是否需 HIP 式 pinned staging） | 决定是否移植 HIP 的大张量 H2D staging（`ggml-cuda.cu:1053-1125`） |

### 4.4 测试矩阵（按阶段，每阶段有退出标准）

| 阶段 | 测试 | 通过标准 |
|---|---|---|
| T0 | 工具链原语（P1/P2/P6/P7 已完成） | ✅ 已通过 |
| T1 | 编译打通：`cmake --build` 全量 `ggml-cuda` | 0 error；错误只剩 PTX 且已被 HPCC 补丁排除 |
| T2 | **算子级对拍**：用 llama.cpp 自带 `test-backend-ops`（需 `LLAMA_BUILD_TESTS=ON`，离线需本地 googletest）或自写 harness，逐 op 对比 GPU vs CPU | 先跑：`MUL_MAT`(Q4_K_M/F16 BF16)、`MUL_MAT_ID`、`RMS_NORM`、`ROPE`、`SOFT_MAX`、`FLASH_ATTN_EXT`（含 `kv_rows`）、`TOP_K`/`TOP_K_MASK`、`GATED_DELTA_NET`、`SSM_CONV`、`SSM_SCAN`、`LIGHTNING_INDEXER`、`CPY/SET_ROWS/GET_ROWS/CONT`；关键 op 100% 通过，其余 ≥ 95% |
| T3 | 冒烟模型 e2e：Qwen3-0.6B/1.7B Q4_K_M，`-ngl 99 --temp 0`，短 prompt | 输出与 CPU 参考一致（top-1 token 全部一致） |
| T4 | 目标模型 e2e：Qwen4-35B-A3B Q4_K_M，单卡 64GB，8K–32K 上下文 | top-1 与 CPU 对齐率 ≥ 95%（抽样 20 条 prompt）；不 OOM/不 hang |
| T5 | 精度门禁：`llama-perplexity`（固定语料、固定 ctx）vs CPU | 偏差 < 1%（相对）；NaN/Inf = 0 |
| T6 | 性能基线：`llama-bench`（pp512 / tg32）记录 prefill/decode tok/s，开/关 MMA 两组；`hcProfiler` 定位 top-5 kernel | 产出基线数字，作为后续调参依据（不设通过线，只记录） |
| T7 | 稳定性：长上下文 32K、连续 100 轮 decode、多卡（可选） | 无崩溃、无显存泄漏 |

### 4.5 止损线与决策树

1. **T1 内联 PTX 补丁后仍报后端 fatal**：检查是否遗漏某个 `__CUDA_ARCH__ >= 800` 门控（如 `static_assert` 或 PTX 宏），逐个 `grep -nE 'asm\s*(volatile)?\s*\('` 排查 5 个文件；仍不解则把 `mma.cuh`/`cp-async.cuh` 对 HPCC 整体置空走回退。
2. **P11 布局探针 1 天内无法定出 `tile` 布局**：首版直接关闭 `HPCC_MMA_AVAILABLE`（`GGML_HPCC_NO_MMA` 风格），让 `mmq`/`fattn-mma`/`GDN-mma` 全部回退到标量/vec 路径，先打通正确性；MMA 作为独立优化迭代。
3. **P8（graph）/P9（符号）任一不支持**：对应功能关闭即可，不阻塞主线。
4. **性能长期不达标**：明确记录为"能力已通、性能未达标"，用 `hcProfiler` 出 top kernel 报告再决定是否投入调参。

---

## 5. 需要大侠决定/提供的事项

1. **Qwen4-35B-A3B Q4_K_M 的 GGUF 获取渠道**（HF 直连不通）——内部镜像/魔搭/本地路径任一。
2. 是否授权在真机 `/home/test` 下建 `build/`、`$TKIT`、`logs/` 目录并写入探针与构建产物（当前只在 `/tmp/llama_probe` 写了探针脚本）。
3. 首版策略确认：**先关 MMA 保正确性，再开 MMA 优化**（推荐，风险最低）还是直接投入 `mma.cuh` HPCC 分支。
4. 是否需要把 `$TKIT` 修正（`libcudart→libruntime_cu.so`）回写进 `mars-hpcc-vllm` 的编译配方（该文档当前写的是 `libhcruntime.so`，与本次实测不符）。
