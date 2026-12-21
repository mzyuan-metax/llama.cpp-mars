# llama.cpp-mars 多卡通信支持：调研与实现

> 2026-12-21。目标：让 llama.cpp-mars 在 Mars GPU 双卡（真机 2 卡，PCIe 根 8a/8b）上
> 获得完整多卡通信能力（张量并行 AllReduce + 分层/按行切分的跨卡拷贝）。

## 1. 调研结论

### 1.1 上游 v1.2.0 已内置完整双卡栈（无需新写后端）

| 组件 | 位置 | 作用 |
|---|---|---|
| 切分模式 | `common/arg.cpp`：`--split-mode {none,layer,row,tensor}` | layer=流水线（默认）、row=按行并行、**tensor=张量并行（EXPERIMENTAL）** |
| Meta backend | `ggml/src/ggml-backend-meta.cpp` | TP 调度 + 通用 butterfly AllReduce 兜底 |
| 通信上下文 | `ggml/src/ggml-cuda/ggml-cuda.cu`：`ggml_backend_cuda_comm_context` | 策略链 `nccl → internal → butterfly`，`GGML_CUDA_ALLREDUCE` 环境变量可选 |
| internal AllReduce | `ggml/src/ggml-cuda/allreduce.cu` | **为"无 NVLink/xGMI、PCIe 主机暂存"场景设计**：pinned host memory 暂存 + kernel 内 volatile 忙等同步（`__threadfence_system`），分块 kernel 路径（小张量、解码延迟敏感）|
| P2P 拷贝 | `ggml-cuda.cu`：`cudaDeviceCanAccessPeer` + `cudaMemcpyPeerAsync` | 跨卡张量移动（layer/row 模式 + TP KV）|

internal AllReduce 同步原语 = `volatile` 存储 + `__threadfence_system()` + `__syncthreads()` +
host pinned 内存标志位忙等（注释明确：不用 `atomicAdd_system`，因 PCIe 消费卡无 hostNativeAtomic）。

### 1.2 Mars 栈原语（真机实证，2026-12-21）

| 原语 | 状态 | 证据 |
|---|---|---|
| cu-bridge NCCL shim | **完整** | `/opt/hpcc/tools/cu-bridge/include/nccl.h`：`ENABLE_CUDA_TO_HPCC_ADAPTOR` + 全量类型/错误码/数据类型/归约操作映射（`typedef hcclComm_t ncclComm_t` 等）；ggml 所用 **8/8 函数**（ncclCommInitAll/ncclAllReduce/ncclCommInitRankConfig/ncclGetUniqueId/ncclGetErrorString/ncclCommDestroy/ncclGroupStart/ncclGroupEnd）均有 static inline 直转发（参数序一致） |
| libnccl.so | 构建脚本已接线 | `mars/build_cmake.sh` TKIT：`libnccl.so -> libhccl.so` |
| wcuda P2P/IPC 符号 | 存在 | `libruntime_cu.so`：wcudaDeviceCanAccessPeer/wcudaMemcpyPeer/wcudaIpcGetMemHandle/wcudaIpcOpenMemHandle（5 符号） |
| 双卡可见 | ✓ | 探针 `cudaGetDeviceCount=2` |
| pinned + zero-copy | ✓ | `cudaHostAlloc(Mapped)` + `cudaHostGetDevicePointer` 均 rc=0 |
| `__threadfence_system` + volatile host 写 | ✓ | kernel 写 host pinned 标志，host 读回 **42**（internal AllReduce 核心机制完整工作） |
| **P2P 能力** | **✓ CAN_ACCESS_PEER(0,1)=1** | Mars GPU 对（8a/8b 双 PCIe 根）P2P 可用——`cudaMemcpyPeerAsync` 路径有望直接工作 |
| fence 内建 | ✓ | htcc：`__threadfence`/`__threadfence_block`（`__clang_hpcc_device_functions.h`）；`__threadfence_system` 编译通过 |

### 1.3 缺口定位（旧"no NCCL"限制的根因）

1. **CMake 发现失败**：CMake 无内置 FindNCCL、NCCL 不提供可发现的 NCCLConfig →
   `find_package(NCCL)` 失败 → `GGML_USE_NCCL` 未定义 → 回退 internal AllReduce（CMake 警告
   "NCCL not found, performance for multiple CUDA GPUs will be suboptimal"）。
2. **shim 头缺 include**：`nccl.h` 的 include 在 `vendors/cuda.h`（NVIDIA 路径，GGML_USE_NCCL 守卫）；
   mars 走 `vendors/hpcc.h`（GGML_USE_HPCC 路径，common.cuh 二选一）——**缺同一 include** →
   启用 GGML_USE_NCCL 后 `ncclComm_t` 未声明，编译失败（真机构建实证）。

## 2. 实现（3 处改动）

| 文件 | 改动 |
|---|---|
| `mars/cmake/FindNCCL.cmake`（新增） | 解析 cu-bridge shim：`find_path(nccl.h)` + `find_library(nccl)`（HINTS：CUDAToolkit_ROOT/cu-bridge//opt/hpcc）→ `NCCL_FOUND` + `NCCL::NCCL` imported target；NVIDIA 主机上行为等同标准 NCCL finder |
| `mars/build_cmake.sh` | configure 增 `-DCMAKE_MODULE_PATH=$REPO/mars/cmake` |
| `ggml/src/ggml-cuda/vendors/hpcc.h` | +`#ifdef GGML_USE_NCCL #include <nccl.h> #endif`（镜像 vendors/cuda.h 模式）；shim 补丁 `mars/llama.cpp-hpcc-shim.patch` 同步再生（`git apply -R --check` 双向校验通过：树 == pristine + patch） |

启用后链路：`find_package(NCCL)` 命中 shim → `GGML_USE_NCCL` 编译定义 → ggml-cuda 按 NCCL API
编译（cu-bridge nccl.h → HCCL 实现）→ 链接 `NCCL::NCCL`（libnccl.so → libhccl.so）→
**多卡 AllReduce 跑在 HCCL 上**（MarsLink/优化 PCIe 协议），失败自动回退 internal（host 暂存）
→ 再回退 butterfly。

## 3. 验证（真机双卡）

- [x] 构建：`GGML_USE_NCCL` 启用 + ggml-cuda 编译通过（`cmake build rc=0`；
      `libggml-cuda.so` 218MB，`NEEDED libhccl.so` + hcclCommInitAll/hcclAllReduce/hcclGetErrorString
      符号引用——NCCL→HCCL 链落入二进制）
- [x] 运行：HCCL 通信域初始化确认——`HCCL_DEBUG=INFO` 下 stdout 出现
      `HCCL INFO Bootstrap / HCCL version 2.30.4`（ncclCommInitAll→hcclCommInitAll 实际执行）
- [x] 双卡使用确认：tensor-split 运行中 `ht-smi` 两卡各载 ~11.5GB（基线 860MiB）——
      模型真实切分到 HPCC0+HPCC1；verbose 日志 device_info 列出双卡
- [x] 正确性：Qwen3.5-2B-BF16 贪心 32 token（`-st -p 'The capital of France is' -n 32 --temp 0`）——
      **`--split-mode tensor` 与 `--split-mode layer` 双卡输出与单卡逐字节一致**（IDENTICAL）
- [ ] row 切分：**不支持**——`llama-model.cpp:1447` 要求后端提供 `ggml_backend_split_buffer_type_fn`
      （CUDA VMM split buffer），mars 构建 `GGML_CUDA_NO_VMM=ON` → "device HPCC0 does not support
      split buffers"。启用需 mars 运行时 VMM 支持（独立调研项）
- [x] 性能（llama-bench，Qwen3.5-2B-BF16，`-ngl 99`，2026-12-21）：

      | 配置 | pp512 t/s | tg128 t/s |
      |---|---|---|
      | 单卡（基线） | 8856.03 ± 896.39 | 153.18 ± 0.19 |
      | 双卡 tensor（HCCL，默认） | **13105.32 ± 2637.94（+48%）** | 150.01 ± 1.02（≈基线） |
      | 双卡 tensor（internal host 暂存） | 11352.69 ± 2074.85（+28%） | 128.25 ± 0.36（-16%） |
      | 双卡 layer | 8830.17 ± 1210.04（≈） | 156.69 ± 0.14（+2%） |

      结论：TP 提示处理 **+48%**（matmul 双卡并行 + HCCL AllReduce）；解码 ≈ 单卡
      （latency-bound，AllReduce 开销 ≈ 并行收益，**不降速**）；**HCCL 路径 vs internal
      host 暂存：tg128 +17%、pp512 +15%**（shim 价值量化）；layer 切分 ≈ 单卡
      （流水线不并行单序列，价值在模型容量）。2B 小模型为机制验证口径，更大模型
      （matmul-bound）TP 收益更大。

运行口径（真机）：`CUDA_VISIBLE_DEVICES=0,1 llama-cli -m Qwen3.5-2B-BF16.gguf -ngl 99 -st
--no-display-prompt -p ... -n 32 --temp 0 --split-mode tensor`；HCCL 日志走 stdout（非 stderr），
`HCCL_DEBUG=INFO` 开启。TP 模式上游要求 flash_attn（本构建 FA f16-f16 满足）、采样回退 CPU
（llama-context.cpp:1917 警告，属上游行为）。

## 4. 已知边界

- `--split-mode tensor` 上游标注 EXPERIMENTAL；KV 双卡切分行为以实测为准。
- internal AllReduce 仅支持 2 卡（`n_devices != 2` 回退 butterfly）；NCCL(HCCL) 路径支持任意卡数。
- P2P（CAN_ACCESS_PEER=1）≠ P2P 带宽/正确性全验证——`cudaMemcpyPeerAsync` 实际行为以多卡推理对拍为准。
- HCCL 通信域初始化依赖驱动/拓扑（HCCL_* 环境变量族）；多机场景超出本仓范围。
