# VMM 与 row 切分调研（llama.cpp-mars）

> 2026-12-21（深入修订版）。结论先行：**row 切分与 VMM 是两个独立机制**——row 切分在
> Mars 不可用是**上游 CUDA 后端缺 `ggml_backend_split_buffer_type` 实现**（SYCL/Hexagon 才有），
> 其本质是"按 tensor 逐卡切片 + 运行时 AllReduce"，**不依赖 VMM/跨卡显存映射**；VMM 是另一套
> 显存池机制，Mars 栈 API 齐备（运行时 hcMem* + 驱动 wcuMem* 全套 + cu-bridge 映射），但存在
> 编译面声明缺口与运行时设备能力未验证两项待确认。

## 1. row 切分（--split-mode row）

### 1.1 机制（SYCL 参考实现研读结论）

`--split-mode row` = 按行切分权重的一种张量并行策略。模型加载走
`src/llama-model.cpp:make_gpu_buft_list`：要求后端注册 `ggml_backend_split_buffer_type`
过程地址，否则抛 `device %s does not support split buffers`（Mars 报的错）。

SYCL 参考实现（`ggml-sycl.cpp:1822/1881`）揭示其本质：

- `alloc_buffer` 注释明确："**we allocate them for each tensor separately in init_tensor**"
  ——split buffer 是容器，**每个 tensor 的数据按 tensor_split 比例逐卡分配独立切片**；
- 即：GPU0 持权重行切片 [0, N/2)、GPU1 持 [N/2, N)，各卡在自己的显存上算部分积，
  运行时经 **AllReduce**（张量并行）合并——**每卡切片独立、无跨卡显存映射**；
- buffer type 按 tensor_split 配置缓存（`buft_map`）。

**关键定论：row 切分 = per-device 切片 + 运行时 AllReduce，不需要 VMM/跨卡显存映射。**
（此前版本本文档猜测 VMM 是 row 切分使能项——**有误，已修正**：SYCL 实现证实是逐卡独立切片。）

### 1.2 Mars 现状（代码级定论）

| 后端 | `ggml_backend_split_buffer_type` | 备注 |
|---|---|---|
| SYCL | ✅（`ggml-sycl.cpp:8599` proc 注册 + `:1881` 实现） | 另有 comm_init 等 TP 入口 |
| Hexagon | ✅ | |
| **CUDA（含 Mars/HIP shim 路径）** | **❌ 未实现** | `ggml-cuda.cu` 全文无 split_buffer；proc 注册表（`ggml-cuda.cu:4275`）只有 comm_init/comm_free/comm_allreduce_tensor/comm_init_rank(NCCL)/register_host_buffer/get_features |

**Mars 走 CUDA 后端路径 → `--split-mode row` 在上游 v1.2.0 即不被 CUDA 后端支持**
（与 VMM、与本次多卡改动均无关）。Mars 的并行路径是 `--split-mode tensor`
（meta backend + AllReduce）——**已落地验证**（`MULTI_GPU.md`：双卡输出与单卡逐字节一致、
pp512 +48%）。row 切分是**增量**能力（另一种并行策略）。

### 1.3 在 Mars 上启用 row 切分的路径

1. 为 CUDA/HIP 后端实现 `ggml_backend_split_buffer_type`（镜像 SYCL：buffer type + interface +
   **per-tensor 逐卡切片分配**（init_tensor）+ tensor_split 比例计算）——**实质性后端特性**，
   但**不涉及跨卡显存映射**（逐卡独立分配）；
2. 运行时 AllReduce **复用现有张量并行路径**（已落地：NCCL→HCCL，`ggml_backend_cuda_comm_*`
   proc 已注册）——row 切分的计算合并部分零新增；
3. 工程量评估：中等（split buffer type/interface/alloc 约百行级，参照 SYCL 实现；
   AllReduce 复用）。**风险点**：CUDA/HIP 后端的 tensor 分配路径与 SYCL（dpct）不同，
   init_tensor 逐卡切片的接入点需适配 ggml-alloc 流程。

## 2. VMM（显存池机制，与 row 切分独立）

### 2.1 机制（ggml-cuda）

- **VMM 显存池** `ggml_cuda_pool_vmm`（`ggml-cuda.cu:697`）：`cuMemAddressReserve`（保留 VA）→
  `cuMemCreate`（物理页）→ `cuMemMap`（映射到 VA）→ `cuMemSetAccess`（访问权限）——显存分配池，
  非张量切分机制；
- **编译守卫** `GGML_USE_VMM`（`common.cuh:186` 定义，条件 = 非 CUDA-NO_VMM 且非 HIP-NO_VMM）；
  Mars 构建带 `-DGGML_HIP_NO_VMM` → 未定义 → VMM 池**不编译**；
- **运行时守卫**：池工厂（`ggml-cuda.cu:892`）还需 `ggml_cuda_info().devices[dev].vmm` 为真——
  来自 `cuDeviceGetAttribute(CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED)`
  （`ggml-cuda.cu:405`，同在 `GGML_USE_VMM` 守卫内）。

### 2.2 Mars 栈 VMM API 面（真机探查，2026-12-21）

| 项 | 状态 | 证据 |
|---|---|---|
| 运行时 VMM 实现 | ✅ 存在 | `libhcruntime.so`：`hcMemCreate/hcMemMap/hcMemSetAccess/hcMemAddressReserve/hcMemUnmap` 等 |
| 驱动 VMM 符号 | ✅ **全套** | `libsymbol_cu.so`（libcuda.so 替身）：`wcuMemAddressReserve/wcuMemCreate/wcuMemMap/wcuMemSetAccess/wcuMemUnmap/wcuMemAddressFree/wcuMemGetAllocationGranularity/wcuMemMapArrayAsync`（8 符号全在） |
| cu-bridge 映射 | ✅ 存在 | `bridge/runtime/cuda_to_hpcc_hcr_adaptor.h`：`#define cuMemCreate wcuMemCreate` 等全套 + `cuDeviceGetAttribute wcuDeviceGetAttribute`（:2700）+ `CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED → HC_DEVICE_ATTRIBUTE_...`（:1834） |
| **编译面声明缺口** | ⚠️ **待解决** | cu* 驱动 API 声明/映射**仅在 adaptor 头**，**不在 `cuda.h`**（实测 cuda.h 对 cuMem*/cuDeviceGetAttribute 全 0 命中）；ggml-cuda 经 `vendors/hpcc.h → <cuda.h>` **拿不到** cuMem* 声明 → 启用 VMM 后编译大概率失败，需让 adaptor 可达（shim 加 include 或构建注入） |
| 设备 VMM 能力 | ✅ **确认支持** | 真机探针（2026-12-21）：`cuDeviceGetAttribute(CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED, 0)` → **val=1**（rc=0）——池工厂 `device.vmm` 检查会通过 |
| VMM 粒度 | ✅ 2MB | `cuMemGetAllocationGranularity(RECOMMENDED)` → **2097152**（rc=0） |
| VMM 操作功能性（单卡） | ✅ **全链路 PASS** | 真机探针：`cuMemAddressReserve/cuMemCreate/cuMemMap/cuMemSetAccess` 全 rc=0；**kernel 写 VMM 映射内存 + `cuMemcpyDtoH` 读回 0xDEADBEEF PASS**——数据通路完整可用 |
| VMM 跨卡映射 | ❓ 待专项验证 | API 支持多设备访问（`cuMemSetAccess` 多 access desc——ggml VMM 代码 `ggml-cuda.cu:812` 已用 `access_descs.data(), size()`）；跨卡验证遇上下文模型复杂性（cuCtxSetCurrent 签名），待专项 |

### 2.3 在 Mars 上启用 VMM 的路径

1. **编译面**（前置阻塞项）：让 cu* 驱动 API 声明对 ggml-cuda 可达——方案：`vendors/hpcc.h`
   补 include cu-bridge adaptor（`bridge/runtime/cuda_to_hpcc_hcr_adaptor.h`，TKIT/include 已在
   搜索路径），或构建 flags 注入；需验证 adaptor 头独立包含的副作用（大映射头）；
2. **构建面**：去掉 `-DGGML_HIP_NO_VMM`（并确认 `GGML_CUDA_NO_VMM` 不冲突）；
3. **运行时面**：✅ **已探针确认**（2026-12-21）——设备 VMM 支持=1、粒度 2MB、
   reserve/create/map/setAccess + kernel 写读回全链路 PASS；**运行时无障碍**；
4. 结论修正：VMM 启用的**唯一实际阻塞 = 编译面声明缺口**（§2.2）——运行时已验证可用；
   VMM 池为显存分配优化，**非 row 切分前提**（§1.1 已修正）。

## 3. 结论与建议（修正版）

| 项 | 结论 | 路径 | 与对方关系 | 优先级建议 |
|---|---|---|---|---|
| **row 切分** | Mars 不可用 = 上游 CUDA 后端缺 split_buffer 实现（非 VMM 问题） | 为 CUDA/HIP 后端实现 `ggml_backend_split_buffer_type`（镜像 SYCL per-tensor 逐卡切片）+ 复用现有 AllReduce | **不依赖 VMM**（逐卡独立切片 + AllReduce） | **中**——tensor 切分（已落地）已提供并行；row 切分为增量策略，工程量中等 |
| **VMM** | Mars 栈**运行时已验证可用**（设备支持=1 + 全链路 PASS），唯一阻塞 = 编译面声明缺口 | 补 adaptor include（编译面）+ 去 NO_VMM 重编验证 | 与 row 切分**独立**（显存池 ≠ 张量切分） | **中**——显存池优化；运行时已通，剩编译面接入 |

**修正要点**：row 切分与 VMM **无依赖关系**（此前版本误判 VMM 为 row 切分使能项）——
SYCL 实现证实 row 切分是 per-tensor 逐卡独立切片 + AllReduce；VMM 是独立的显存池机制。
两者可独立推进：row 切分看并行策略需求（tensor 切分已够用则为低优先），VMM 看显存池收益。

## 4. 实现状态（2026-12-21）

### 4.1 已完成（编译面集成 + 验证）

- **编译阻塞根因定位并修复**：上游 `CU_CHECK`（驱动 API 错误检查宏）定义在
  `common-context.cuh:38`，守卫为 `!defined(GGML_USE_HIP) && !defined(GGML_CUDA_NO_VMM)`——
  Mars 带 `GGML_USE_HIP` → 被排除 → VMM 代码（`ggml-cuda.cu:402/722/727/750` 等 11 处用
  `CU_CHECK`）编译失败。**修复**：`ggml-cuda.cu` include 块后补守卫式定义
  （`#if defined(GGML_USE_VMM) && !defined(CU_CHECK)` → `cu_get_error_str` + `CU_CHECK`，
  经 cu-bridge `cuGetErrorString→wcuGetErrorString`）——VMM 关闭时无操作（no-op）。
  shim 补丁 `mars/llama.cpp-hpcc-shim.patch` 同步再生（`git apply -R --check` 一致）。
- **构建启用**：`mars/build_cmake.sh` 的 `SHIM_DEFS` 去 `-DGGML_HIP_NO_VMM`
  （`common.cuh:185` 条件 → `GGML_USE_VMM` 定义 → VMM 池代码编入）。
- **编译验证**：单 TU 预检（提取 compile_commands + 去 NO_VMM）EXIT=0 / 0 错误；全量重编
  成功，`libggml-cuda.so` 含 **4 个 `wcuMem*` VMM 符号引用**（`wcuMemCreate`/`wcuMemAddressReserve`
  等，运行时经 libsymbol_cu 解析）——VMM 代码确在二进制中。
- **VMM API 真机验证**（探针）：设备支持=1、粒度 2MB、reserve/create/map/setAccess +
  kernel 写读回全链路 PASS——VMM 机制运行时可用。

### 4.2 待验证（运行时 e2e）

- [x] **完整推理 e2e**（2026-12-21 干净窗口补验）：VMM 构建端到端推理
      （Qwen3.5-2B-BF16，贪心 32 token，GPU 0）**DONE_RC=0**、143.1 t/s、零错误；
      输出与非 VMM 基线**逐字节一致**（IDENTICAL_TO_BASELINE）——**VMM e2e 闭环通过**。
- [x] **跨卡 VMM 映射专项验证**（2026-12-21）：primary ctx retain/push + 多设备 access desc
      模型——设备0 物理页映射 VA、授予 device0+device1 双权限；**device1 kernel 写该 VA，
      device0 侧 `cuMemcpyDtoH` 读回 0xCAFEBABE PASS**（RES/CREATE/MAP/ACCESS2DEV/KERNEL/D2H 全
      rc=0）——**跨卡 VMM 数据通路完全可用**。
- [ ] SYCL split buffer 的 `init_tensor` 逐卡切片接入点细读（row 切分移植参考）。

### 4.3 结论

VMM 编译面集成**已完成并验证**（编译阻塞修复 + 符号入二进制）；运行时 **e2e 与跨卡映射
均已在真机闭环通过**（输出逐字节一致 + 跨卡 kernel 写读回 PASS）——**VMM 全链路验证完成，
可随下个 release asset 发布**。row 切分仍为独立项（缺后端 split_buffer 实现，与 VMM 无依赖）。
