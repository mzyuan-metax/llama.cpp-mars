# llama.cpp 适配 Mars HTHPCC 调研报告（Qwen4-35B-A3B-GGUF）

- 日期：2026-12-18
- 调研范围：版本选型、ggml-cuda 后端源码现状、Mars 真机与 SDK 资源盘点
- 基线与证据：llama.cpp 源码（本地克隆 `D:\WorkSpace\session-2026-12-18-llamacpp-mars\llama.cpp`）、Mars 真机 `<offline-real-card-machine>` 只读探测、SDK 3.10.2.6

---

## 1. 版本选型结论

**选定：llama.cpp v1.2.0**
- tag：`v1.2.0`（annotated tag `d05926e6...` → commit **`7b923e60af99239b876f33c192b736623ab573cf`**，2026-12-16 12:23:06 +0200，`llama.cpp : bump version to 1.2.0 (#34894)`）
- 依据：
  1. Qwen4-35B-A3B 支持由 **v1.1.1**（2026-12-04）引入：chat template / vocabulary / parser 落在 **Qwen4-Exp 图**（arch 名 `qwen4exp`，PR #33626）；v1.2.0 在此基础上包含 PLE conv 图简化等修复，为当前 latest stable。
  2. 上游源码中已具备：`src/models/qwen4exp.cpp`、`conversion/qwen4exp.py`、`models/templates/Qwen4-35B-A3B.jinja`。
  3. 不跟 master/nightly（b13435+ 每日变动，CUDA 侧改动未受控）；若 v1.2.0 出现回归，回退候选为 **v1.1.1**（同样支持 Qwen4）。

**源码事实（v1.2.0）**
- `ggml/src/ggml-cuda/`：78 个 `.cu` + 110 个 `.cuh`，合计 **58,777 行**。
- 编译标准：`CMAKE_CXX_STANDARD 17`（与 cu-bridge C++17 口径一致）；`ggml-cuda/CMakeLists.txt` 要求 `cmake >= 3.18`。
- 离线注意：`LLAMA_BUILD_TESTS` 默认 ON（会 FetchContent googletest）→ 必须 `-DLLAMA_BUILD_TESTS=OFF`；`LLAMA_CURL` 默认 OFF。

---

## 2. ggml-cuda 适配面（源码核对结论）

| 维度 | 事实（文件:位置） | 对 Mars 的含义 |
|---|---|---|
| warp 宽度 | `common.cuh:39` 硬编码 `#define WARP_SIZE 32`，全后端 246 处引用；`ggml_cuda_get_physical_warp_size()` 仅 HIP GFX8/9 返回 64；`ggml-cuda.cu` 运行时读 `prop.warpSize` 进 `devices[].warp_size`（仅用于 mmvf 等启发式） | **头号正确性风险**：Mars GPU 硬件 warpSize=64，而 CUDA 分支按 32 编译，且运行时又可能读到 64 → 编译期/运行期口径不一致。P0 必须做 shuffle 探针 |
| 内联 PTX | 仅 5 个文件、55 处 asm：`mma.cuh`（mma.sync / ldmatrix / movmatrix）、`cp-async.cuh`（cp.async.cg / wait_group）、`common-math.cuh`、`internal-ops.cu`、`sleep.cu` | 编译风险高度集中，范围可控；htcc 是否受理 PTX 语法待 P0 验证 |
| `__CUDA_ARCH__` 映射 | `cu-bridge/bin/conf.json` 把 `-gencode ... code=sm_80*` 映射为 `-DNV_ARCH_A100 -Xdevice -D__CUDA_ARCH__=800`（sm_75→750、sm_70→700、其他 sm_*→800） | 需 `-DCMAKE_CUDA_ARCHITECTURES=80`（或 86→同样落 800）钉死单 arch；**不要**用 default 列表里的 `80-virtual`（映射到 `code=compute_*` 分支会得到 700，关掉 Turing/Ampere 优化路径） |
| CUDA 版本门控 | cu-bridge mock 报告 nvcc 11.6.55；源码中 `CUDART_VERSION >= 11080 / 12000 / 12080 / 13000` 的路径在 11.6 下编译剔除（如 `mma.cuh:27` 的 movmatrix 走 shuffle 回退、CUDA graph 11.8 分支、FP8/NVFP4 量化） | 不阻断；Qwen4 用 Q4_K_M 不依赖 FP8/FP4 |
| CUDA 12+ API | 无 `cuda::memcpy_async`、无 `cuTensorMap/TMA`、无 `cudaMemPool/cudaMallocAsync`、无 `cudaMemcpy3D` | 大幅降低对 cu-bridge 的压力 |
| 用到的其余 API | `cudaGetDeviceProperties`（warpSize/nsm/smpb/smpbo/major.minor）、`cudaDeviceGetAttribute(CooperativeLaunch)`、`cudaFuncSetAttribute`（`gated-delta-net-mma.cu`、`fattn-mma-f16.cuh`、`common.cuh`）、`cudaGraph`（`graph.cuh`、`ggml-cuda.cu`）、`cudaHostAlloc/cudaHostRegister`、cuMem VMM（`CU_MEM_ALLOCATION_TYPE_PINNED` 等）、`cublasLt`（`ggml-cuda.cu`、`fp8.cu`、`common-context.cuh`） | 首轮建议关 `GGML_CUDA_GRAPHS=OFF`、`GGML_CUDA_NO_VMM=ON`；`cudaFuncSetAttribute`（>48KB 动态共享内存）与 cublasLt 需实测 |
| Qwen4 新算子 CUDA 覆盖 | CUDA 侧有专门 kernel/支持：`gated_delta_net.cu`、`gated-delta-net-mma.{cu,cuh}`、`ssm-conv.cu`、`ssm-scan.cu`、`top-k-mask.cu`、`top-k.cu`、`lightning-indexer.cu`、`topk-moe.cu`、`moe-weighted-reduction.cu`；QSA 稀疏注意力走 `GGML_OP_FLASH_ATTN_EXT` 的 `src[5]=kv_rows`（`fattn-tile.cuh:1311`、`fattn-common.cuh:762`）；hc 系列 `dsv4_hc_*` 有 CUDA 实现 | 主体算子 GPU 路径存在，**无整层回退 CPU**；仍需 P0 后按 op 剖析确认 `scale_bias`/`custom_4d` 等小算子（`ggml-cuda` 中未见显式支持，可能 CPU 回退，仅影响性能） |

---

## 3. Mars 真机资源盘点（2026-12-18 实测只读探测）

### 3.1 已有资源（`<offline-real-card-machine>`，用户 `test`，离线）

| 项 | 实测值 |
|---|---|
| GPU | 2× Mars GPU（64GB），`ht-smi 3.100.2`，GPU#0/#1 均 Available；`/dev/htcd` 可访问（用户属 video 组） |
| 主机 | 128 vCPU，2 TB RAM，`/` 254 GB 可用，Ubuntu 22.04 glibc 2.35 |
| SDK | `/opt/hpcc`（3.10.2.6），`/etc/profile.d/hpcc.sh` 已配置 |
| 编译器/工具 | `gcc/g++ 11.4.0`、`make`、`git 2.34.1`、`python3.10`（**无 pip**）、`perl` |
| cu-bridge 资源 | `/opt/hpcc/tools/cu-bridge/`：`bin/{cucc,gnu,gohtccbin,conf*.json,note.md}`、`include/`（含 `cuda_runtime.h`/`cuda_fp16.h`/`cuda_bf16.h`/`cuda_fp8.h`/`cublas_v2.h`/`cublasLt.h`/`cooperative_groups`/`cccl`/`crt`）、`cmake_module/hpcc/`（`FindCUDA.cmake`、`CMake*CUDACompiler*`）、`tools/mock/{mock_nvcc.py,a.out,CMakeCUDACompilerABI.cpp,CMakeCompilerABI.h}`、`extras/CUPTI/include`、`lib/libcuda.so` |
| 兼容库（`/opt/hpcc/lib`） | `libhcruntime.so`、`libhcblas.so`、`libhcblasLt.so`、`libhccl.so`、`libhcrand.so`、`libhcsolver.so`、`libhcfft.so`、`libhcsparse.so`、`libsymbol_cu.so`、`libToolsExt_cu.so`；`/opt/hpcc/lib/stub`；`link.json` 在 `cu-bridge/tools/` |
| 链接替换 | `cu-bridge/bin/conf.json` 自动映射 `-lcudart→-lhcruntime`、`-lcublas→-lhcblas`、`-lcublasLt→-lhcblasLt`、`-lcudnn→-lhcdnn`、`-lnccl→-lhccl` 等 |

### 3.2 缺失、需带入的资源

| 资源 | 说明 | 获取方式 / 体积 |
|---|---|---|
| **cmake ≥ 3.18** | 真机无 `cmake`、`ninja`；llama.cpp 要求 ≥3.14，ggml-cuda 要求 ≥3.18 | GitHub `Kitware/CMake` 最新 `v4.5.1` 的 `cmake-4.5.1-linux-x86_64.tar.gz`（67 MB，沙箱可直连下载）；或选 3.31.x |
| **ninja**（可选） | 真机有 `make`，可用 `-G "Unix Makefiles"`；`ninja-linux.zip` 仅 0.1 MB，建议带上以控并行 | `ninja-build/ninja` `v1.13.2` |
| **虚拟 CUDA Toolkit `$TKIT`** | 按已跑通的 vLLM 配方在 `/home/test` 下拼接：`include`→cu-bridge/include；`lib64/` 软链 `libcudart.so*`→`libhcruntime.so`、`libcudart_static.a`→`libhcruntime.so`、`libcublas.so`→`libhcblas.so`、`libcublasLt.so`→`libhcblasLt.so`、`libnccl.so`→`libhccl.so`、`libcuda.so*`→`libsymbol_cu.so`；`bin/` 放 mock 的 `a.out`、`CMakeCUDACompilerABI.cpp`、`CMakeCompilerABI.h`、`conf.json` 及 cc/c++/gcc/g++ 软链；`nvvm/libdevice/libdevice.bc`（占位）；`targets/x86_64-linux/{lib,include}` 软链 | 纯本地脚本（0 体积），复用 `mars-hpcc-vllm/references/compile-test-recipe.md` |
| **nvcc shim** | `$TKIT/bin/nvcc`：`--version/-V`、`CMakeCUDACompilerId/ABI`、`__cmake_determine_cuda` → 委托 `tools/mock/mock_nvcc.py`（报告 nvcc 11.6.55）；其余透传 `/opt/hpcc/tools/cu-bridge/bin/cucc`。原因：SDK 无 `bin/nvcc`，`cucc --version` 输出 `htcc version 1.0.0` 无法被 CMake 解析 | 本地脚本 |
| **环境脚本** | `HPCC_PATH=/opt/hpcc`；`CUDA_PATH=$TKIT`；`CUCC_PATH=$HPCC_PATH/tools/cu-bridge`；`CUBRIDGE_HOME=<可写目录>`；`CPATH=$TKIT/include`；`PATH=$TKIT/bin:/opt/hpcc/htgpu_llvm/bin:/opt/hpcc/bin:...`；`LD_LIBRARY_PATH=/opt/hpcc/lib:/opt/hpcc/ompi/lib:/opt/hpcc/htgpu_llvm/lib`；**禁止**设 `CUCC_CMAKE_ENTRY=2`（mock 模式 .cu 不真编） | 本地脚本 |
| **llama.cpp v1.2.0 源码包** | 裁剪 `.git`、`docs/`、`models/*.gguf`（测试词表）后约 **86 MB**，tar.gz 约 20–30 MB；sftp 上传到真机 | 本地已克隆，可打包 |
| **模型权重** | 推荐 `Qwen4-35B-A3B-GGUF-wip` 的 **Q4_K_M**（磁盘 ~36 GB，常驻 ~22 GB）；单卡 Mars GPU 64GB 可 `-ngl 99` 全量前移；HF 在沙箱不可直连，需经镜像/内部渠道获取；首轮冒烟另备小模型（Qwen3-0.6B/1.7B Q4_K_M，~0.5–1 GB） | 外部下载，磁盘 254 GB 可容纳 |
| **CPU 参考基线** | 同机 `-ngl 0`（128 核）或 Windows 侧 llama.cpp CPU 产 logits/困惑度，用于数值对拍 | 本地构建 |
| 诊断工具 | `ht-smi`、`/opt/hpcc/bin/hcTracer` 已在；`nm -D /opt/hpcc/lib/libhcruntime.so` 核对符号 | 已在 |

### 3.3 首次构建配置（建议）

```bash
source /home/test/llama-mars/env-llama.sh
cmake -S llama.cpp -B build -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_COMPILER=$TKIT/bin/nvcc \
  -DCMAKE_CUDA_ARCHITECTURES=80 \
  -DCUDAToolkit_ROOT=$TKIT \
  -DGGML_CUDA=ON \
  -DGGML_NATIVE=OFF \
  -DGGML_CUDA_GRAPHS=OFF \
  -DGGML_CUDA_NO_VMM=ON \
  -DGGML_CUDA_NCCL=OFF \
  -DGGML_CUDA_FA=ON \
  -DLLAMA_CURL=OFF \
  -DLLAMA_BUILD_TESTS=OFF
cmake --build build --config Release -j 16 --target llama-cli llama-server llama-bench llama-perplexity
```

降级开关备选：`-DGGML_CUDA_FORCE_CUBLAS=ON`（绕过 mmq 内核，走 hcBLAS）、`-DGGML_CUDA_FORCE_MMQ=ON`（绕过 cuBLAS）。

---

## 4. P0 需在真机验证的风险清单（按优先级）

1. **内联 PTX 编译**：`mma.cuh`（mma.sync/ldmatrix）、`cp-async.cuh`（cp.async.*）在 htcc 下是否受理；失败面集中在 5 个文件。
2. **warp 语义**：`WARP_SIZE=32` 硬编码 vs Mars GPU warpSize=64；探针验证 `__shfl_xor_sync(0xffffffff, …)`、`__ballot_sync`、`__reduce_add_sync` 在 64 宽 wave 上的行为；同时确认 `cudaGetDeviceProperties().warpSize` 经 cu-bridge 返回 32 还是 64（决定 `devices[].warp_size` 与编译期是否一致）。
3. **运行时属性/能力**：`prop.major=10, minor=0` 下 `ggml_cuda_parse_id` 得到的 cc 是否命中预期分支；`cudaFuncSetAttribute` 对 >48KB 动态共享内存是否生效；VMM/`cudaHostRegister` 行为。
4. **hcBLAS/cublasLt 路径**：`cublasGemmEx`/`cublasLtMatmul` 小矩阵数值正确性，`ggml_cuda_should_use_mmq` 分支选择。
5. **端到端数值**：小模型 Q4_K_M（vs CPU 参考）→ 再 Q4_K_M 35B；检查 `scale_bias`、`custom_4d`、`top_k_mask`（F16/F32 限制）等小算子是否回退 CPU。

## 5. 下一步（P0，与既定工期一致）

1. 在真机 `/home/test` 建 `llama-mars/` 目录：上传源码 tar 包、cmake/ninja、生成 `$TKIT` 与环境脚本。
2. 跑通 cmake configure → 先单目标编译 `ggml-cuda`（观察 PTX/模板报错分布与耗时）。
3. 跑 2 个最小探针（warp shuffle + mma/dp4a 数值），再跑小模型 e2e 对拍 CPU 参考。
4. 产出 P0 记录并决定：直接继续全量（Q4_K_M 35B）/ 降级路径（FORCE_CUBLAS、裁剪 PTX 文件）/ 升级路线（ggml-HIP 风格移植）。
