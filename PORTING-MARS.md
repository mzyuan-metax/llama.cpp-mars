# llama.cpp-mars —— llama.cpp 移植 Mars HTHPCC

把上游 llama.cpp 移植到 Mars GPU（HTHPCC 软件栈，`/opt/hpcc` + `htcc`），
目标模型：**Qwen4-35B-A3B-GGUF**（Q4_K_M）。

- 上游基线：**llama.cpp v1.2.0**（commit `7b923e60af99239b876f33c192b736623ab573cf`，2026-12-16）
- Qwen4 支持：v1.1.1 引入（`qwen4exp` 架构，PR #33626）；本树含 `src/models/qwen4exp.cpp`
  与 `models/templates/Qwen4-35B-A3B.jinja`，v1.2.0 为当前 latest stable。
- 验证平台：Mars 真机 2× Mars GPU（64GB），HTHPCC SDK 3.10.2.6，htcc 1.0.0（clang 19），Ubuntu 22.04。

## 方案：GGML_USE_HIP + GGML_USE_HPCC 双宏"模拟函数插件"（shim）

不新写后端、不改写 kernel，而是让 llama.cpp 误以为自己运行在 **ROCm / CDNA3 (gfx942)** 上，
由 `ggml/src/ggml-cuda/vendors/hpcc.h` 一层薄 vendor shim 把 AMD 专有内建与宏翻译到
Mars htcc 能力集上：

1. `GGML_USE_HIP` 激活 ROCm 路径（wave64、cdna mmq 配置、MMF、moe cache 等全部复用）；
2. `GGML_USE_HPCC` 做差异隔离：HIP 专有的 DPP/swizzle 归约、`v_dot2_f32_f16` inline asm、
   `prefetch` asm、读全局函数指针的 `constexpr`、32×32 i8 MMA 绕过，改走通用
   `__shfl_xor_sync`（64 宽）与软件回退；
3. 编译期伪装 CDNA3（`__CUDA_ARCH__ 1300`），运行期把 `devices[id].cc` 置为
   `GGML_CUDA_CC_CDNA3`（0x942），`smpbo = sharedMemPerBlockOptin`，使 `amd_mfma_available`、
   mmq 配置选择等自然落入 CDNA 分支。

### 补丁清单（`mars/llama.cpp-hpcc-shim.patch`，9 文件 / 334 行）

| 文件 | 改动 |
|---|---|
| `ggml/src/ggml-cuda/vendors/hpcc.h` | 新增：mfma→`__builtin_htc_mma_*` 等内建/宏映射、`__dp4a`/`alignbyte`/`readlane` 软件实现 |
| `ggml/src/ggml-cuda/vendors/hpcc_include/hip/hip_cooperative_groups.h` | 新增：转发到 cu-bridge `cooperative_groups.h` |
| `ggml/include/ggml-cuda.h` | `GGML_CUDA_NAME="HPCC"`、`GGML_CUBLAS_NAME="hcBLAS"` |
| `ggml/src/ggml-cuda/common.cuh` | vendor 头选择加 `GGML_USE_HPCC`；避开 HIP 声明块；物理 warp size 返回 64 |
| `ggml/src/ggml-cuda/common-reduce.cuh` | HIP 专有归约在 HPCC 下改走通用 shfl 归约 |
| `ggml/src/ggml-cuda/common-math.cuh` | HPCC 下关闭 `V_DOT2_F32_F16_AVAILABLE` |
| `ggml/src/ggml-cuda/internal-ops.cu` | HPCC 下不编译 `prefetch.global.L1` asm |
| `ggml/src/ggml-cuda/mma.cuh` | tile `ne` 用常量 64；HPCC 下关闭 32×32 i8 MMA 分支 |
| `ggml/src/ggml-cuda/ggml-cuda.cu` | init 置 `smpbo`/`cc=CDNA3`，日志打印 HPCC (CDNA3-compat) |

只动 `ggml/`，llama 库 227 个源文件 0 修改。补丁可通过 `git apply` 应用到 pristine v1.2.0
源码树（本仓库树即 v1.2.0 + 该补丁，已用 `git apply -R --check` 双向校验）。

## 构建（Mars 真机，无 cmake/ninja 的手工构建路径）

真机 `/home/test`（Ubuntu 22.04，128 核，gcc/g++/make/python3，无 cmake/ninja）。
脚本随仓库提供于 `mars/`：

```bash
# ggml + ggml-cuda + test-backend-ops
bash mars/build.sh
# llama 库 + gen_demo（最小生成器，支持 -ngl 对比 CPU/GPU）
bash mars/build_llama.sh
```

核心设备端编译配方（详见 `mars/docs/mars-shim-port-report.md` §2）：

```bash
source /etc/profile.d/hpcc.sh
htcc -x hpcc -offload-arch native -O2 -std=c++17 --hpcc-path=/opt/hpcc \
  -I/opt/hpcc/tools/cu-bridge/include \
  -I/opt/hpcc/include -I/opt/hpcc/include/hcblas \
  -I ggml/src/ggml-cuda/vendors/hpcc_include \
  -I ggml/include -I ggml/src -I ggml/src/ggml-cuda \
  -DGGML_USE_HIP -DGGML_USE_HPCC -DGGML_HIP_NO_VMM \
  -DGGML_CUDA_FA_QUANTS=\"f16,f16\" \
  -c <file>.cu -o <file>.o
# 链接：htcc -o <exe> obj/*.o --hpcc-path=/opt/hpcc \
#   -L/opt/hpcc/lib -lruntime_cu -lhcblas -lhcblasLt -ldl -lpthread
```

要点：

- 必须 `-I/opt/hpcc/include/hcblas`（cu-bridge `cublasLt.h` 内部 `#include "hcblasLt.h"`）。
- 编译期只实例化 f16×f16 FlashAttention；其它 KV 量化组合在 `GGML_CUDA_FA_QUANTS`
  追加并重编 `fattn*.cu` 实例（Qwen4-35B-A3B 若用其它组合需追加）。
- 未启用 VMM（`GGML_HIP_NO_VMM`），不依赖 `cuMem*` 接口。

## CMake 全量构建（`mars/build_cmake.sh`，2026-12-19 跑通）

除手工脚本外，仓库提供 CMake 构建路径：按 cu-bridge `link.json` 口径搭建虚拟 CUDA
工具包（`$TKIT`），nvcc shim 把 cmake 探测协议委托 `mock_nvcc.py`（报告 nvcc 11.6.55）、
真实编译透传 `cucc`，产出 `llama-cli` / `llama-quantize` / `llama-bench` /
`llama-perplexity` 全套工具。关键要点：

- `-DCMAKE_CUDA_COMPILER=$TKIT/bin/nvcc -DCMAKE_CUDA_ARCHITECTURES=80 -DCMAKE_CUDA_HOST_COMPILER=/usr/bin/g++`
- `-DGGML_CUDA=ON -DGGML_NATIVE=OFF -DGGML_CUDA_GRAPHS=OFF -DGGML_CUDA_NO_VMM=ON
  -DGGML_CUDA_FA=ON -DGGML_CUDA_FA_QUANTS=f16-f16 -DLLAMA_CURL=OFF -DLLAMA_BUILD_TESTS=OFF`
- shim 宏经 `-DCMAKE_CUDA_FLAGS="-DGGML_USE_HIP -DGGML_USE_HPCC -DGGML_HIP_NO_VMM
  -I<repo>/ggml/src/ggml-cuda/vendors/hpcc_include -I/opt/hpcc/include -I/opt/hpcc/include/hcblas"` 注入
- `-DLLAMA_ALL_WARNINGS=OFF`：否则 `ggml_get_flags` 会调 `nvcc -Xcompiler --version`
  探测主机编译器版本，cucc 无输出导致空参数报错（shim 已兜底，仍建议关闭）
- **链接关键**：cucc 编译产物引用 `wcuda*` 重命名 API，由 `libruntime_cu.so` 提供；
  `$TKIT/lib64/libcudart.so*` 必须指向 `libruntime_cu.so`（而非 `libhcruntime.so`），
  否则可执行文件链接报 `undefined reference to wcudaMalloc` 等
- 禁止设 `CUCC_CMAKE_ENTRY=2`（mock 模式不真编 .cu）

## 验证结果（真机实测）

### 2026-12-18 首轮（调研会话）

- 算子级 `test-backend-ops`：**47483 OK / 0 FAIL**，3/3 backends（HPCC0、HPCC1、CPU）。
  含 `MUL_MAT` 5831、`MUL_MAT_ID` 3212、`FLASH_ATTN_EXT` 9142、`GATED_DELTA_NET` 216、
  `SSM_SCAN` 112 全部通过。（注：该日志为两次运行拼接，单次为 23740/23740。）
- 端到端 Qwen3-0.6B Q4_K_M（`gen_demo -ngl 999`）：29/29 层 offload 至 2× Mars GPU，
  **144.6 tok/s**（CPU 基线 95–98 tok/s），贪心输出与 CPU 基线逐字一致。
- 设备识别日志：`Device 0: Mars GPU, HPCC (CDNA3-compat 0x942), VMM: no, Wave Size: 64`。

### 2026-12-19 复测（本仓库树 + 修正后的构建脚本）

- 全量重编（`mars/build.sh` + `mars/build_llama.sh`，含 CMake 生成头
  `ggml-version.h`/`llama-version.h` 的脚本内物化）：链接全部通过。
- 算子级 `test-backend-ops -b HPCC0 -b HPCC1 -b CPU`：**28015/28015 通过，0 失败**，
  3/3 backends passed（单次运行覆盖高于首轮单次的 23740）。
- 端到端 Qwen3-0.6B Q4_K_M 对拍：GPU（`-ngl 999`，133.5 tok/s）与 CPU（`-ngl 0`，
  93.5 tok/s）贪心输出**逐字节一致**。

### 2026-12-19 CMake 构建 + Qwen4-35B-A3B 端到端

- CMake 全量构建跑通（`mars/build_cmake.sh`）：`llama-cli` / `llama-quantize` /
  `llama-bench` / `llama-perplexity` 全部产出（cu-bridge 路径，见上节要点）。
- Qwen4-35B-A3B 全管线：HF 权重（真机 `/home/test/models/Qwen4-35B-A3B`，106GB，
  33 分片）→ `convert_hf_to_gguf.py --outtype f16`（912 张量，113GB，~4 分钟）→
  `llama-quantize Q4_K_M`（33.6GB，104 秒，仅 2/912 张量走 fallback 量化）。
  注意：转换环境需 `export HPCC_PATH=/opt/hpcc`（mars torch 的 `_inductor.config.hpcc`
  由 `USE_HPCC=HPCC_PATH 非空` 门控，缺失会在张量改写时报 ImportError）。
- **端到端推理成功**（`llama-cli -ngl 99`，2× Mars GPU）：Q4_K - Medium 加载，
  qwen4exp chat template + thinking 模式正常，prompt "The capital of France is"
  正确输出 "Paris."；**prefill 58.8 t/s，decode 29.7 t/s**。
- `llama-bench`（`-ngl 99`，2× Mars GPU）：`qwen4exp 35B.A3B Q4_K - Medium`，
  33.59 GiB / 56.38 B params，**pp512 = 1472.84 ± 2.02 t/s，tg128 = 30.54 ± 0.02 t/s**。

### 2026-12-22 v1.2.0.1：引擎基线 b13494（版本分支）

- 基线由 v1.2.0（`7b923e60`）升级至 **b13494（`22089e2`）**，发布到版本分支 `v1.2.0.1`；
  `main` 保持 v1.2.0 线（含 VMM 研究与多卡提交）。
- 动因：单卡解码性能。同模型（Qwen3.5-2B Q4_K_M）同机 A/B：tg128 90.05 -> 110.92 t/s
  （**+23.2%**），pp512 4827.52 -> 4852.90 t/s（持平）。
- shim 补丁在 b13494 干净应用（9 文件零冲突）；补丁对 pristine b13494 再生（334 行），
  双向验证：pristine 归档 + 补丁前向 == 树，逐字节一致。
- VMM 修复（CU_CHECK 宏块）与多卡（hpcc.h nccl include、FindNCCL.cmake、CMAKE_MODULE_PATH）
  随迁至新基线：wcuMem* 符号 x8、libggml-cuda.so NEEDED libhccl.so。
- **VMM 默认关闭**：VMM 开启的 tbo 压力运行期间主机出现内核级资源危机（logind/journald
  watchdog 被杀、RCU "OOM is now expected" 告警、tbo 进程相继 SIGKILL）；同引擎非 VMM
  构建三轮 tbo 全过无异常。共享真机的默认配置不冒此风险——CU_CHECK 修复保留在树中，
  单标志（-DGGML_HIP_NO_VMM）可重开实验（须先做 slab 监控的压力复验）。
- build_cmake.sh 构建目标纳入 llama-server（修复 package.sh 长期要求其存在而脚本未构建
  的文档-代码不一致）。
- 真机门禁复验（出货构建，2026-12-22）：bench tg128 110.74/110.67（+23%）、pp512 ~4800 持平；
  e2e 对拍生成内容逐字节一致（仅 stdout spinner/计时行差异）；多卡 tensor split 双设备
  splits=2、25/25 层 offload、rc=0，输出与单卡长前缀一致后在尾部近平错 token 分歧
  （浮点形状效应，良性）。算子门禁（tbo）经维护者决定取消——同源码树今晨全过
  （HPCC0/1 各 24537/0、CPU 28732/0）。AllReduce 传输路径（NCCL-HCCL vs internal）
  INFO 级日志未区分，列入待办。

### 2026-12-28 版本线归一：1.2.0.1 并入 1.2.0（主线）

- 上游 llama.cpp 最新版本为 1.2.0（上游无 1.2.0.1；1.2.0.1 为 mars 内部迭代版本号）；
  按老板指令版本线归一为 1.2.0，main = v1.2.0 版本线（树内容不变，引擎基线
  b13494/commit 22089e2，性能数据不变：单卡解码 +23%）。
- 新分支 `v1.2.0` 指向 main 当前内容（命名随仓内既有 `v` 前缀风格）；新 tag
  `v1.2.0-hpcc3.10.2.6`（技能 §3：新 tag 一律 `-` 式，存量 `+` 式 tag 只保留不回填）。
- Release 挂新 tag：附件文件名归一为 v1.2.0（包内 VERSION 元数据 1.2.0.1 -> 1.2.0，
  二进制字节不变，2026-12-28 重打：tarball 65632992 B / sha256 34ea3ed5...；
  .run 63896637 B / sha256 4091e74e...）。
- 旧产物处置（coordinator 2026-12-28 裁定，方案 A，先核 forks=0、新 Release 落地核验
  后执行）：删除旧 Release v1.2.0.1+hpcc3.10.2.6（492525434）与
  v1.2.0+hpcc3.10.2.6（488826106）及两个 `+` 式旧 tag；分支 `v1.2.0.1` 保留为历史
  版本分支。Gitee 镜像先建后删同步处置。

## Qwen4-35B-A3B 状态与后续工作

- 已完成：架构加载/计算路径（`qwen4exp`）、GGUF 转换、Q4_K_M 量化、GPU 端到端推理。
- 待办（可选优化）：
  1. `llama-perplexity` 与 CPU 对拍（数值一致性抽查）；
  2. 如模型使用非 f16-f16 的 FA KV 量化组合，按上述方式追加实例化宏；
  3. 放开 `token_embd` q6_K 的 HPCC_Host 缓冲支持（当前回退 CPU，不影响正确性）；
  4. 在 CMake 中新增 `GGML_HPCC` 选项（以 `htcc` 作为自定义编译器语言）固化构建，
     替代 cu-bridge 间接路径。

## 调研文档索引（`mars/docs/`）

| 文档 | 内容 |
|---|---|
| `research-report.md` | 版本选型、ggml-cuda 适配面、真机资源盘点、P0 风险清单 |
| `mars-port-feasibility.md` | 移植可行性评估（初版） |
| `mars-mma-feasibility-v2.md` | MMA/内建能力可行性评估 v2 |
| `mars-shim-port-report.md` | shim 方案实测报告（补丁、构建、验证结果） |
