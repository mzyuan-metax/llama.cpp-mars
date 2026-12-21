# VMM 与 row 切分调研（llama.cpp-mars）

> 2026-12-21。结论先行：**row 切分在 Mars 上不可用是上游 CUDA 后端功能缺口（缺
> `ggml_backend_split_buffer_type` 实现），不是 VMM 开关问题**；VMM 是另一套机制
> （显存池），Mars 栈有部分 API 但存在编译面声明缺口与运行时待验证项。二者通过
> "跨卡显存映射"产生关联：一个像样的 row 切分实现需要 VMM（或 host 暂存回退）。

## 1. row 切分机制与 Mars 现状（代码级定论）

### 1.1 机制

`--split-mode row`（按行切分权重 = 一种张量并行策略）在模型加载时走
`src/llama-model.cpp:make_gpu_buft_list`：

```cpp
if (split_mode == LLAMA_SPLIT_MODE_ROW) {
    auto fn = (ggml_backend_split_buffer_type_t)
        ggml_backend_reg_get_proc_address(reg, "ggml_backend_split_buffer_type");
    if (fn) { buft = fn(dev_index, tensor_split); ... }
    else    { throw "device %s does not support split buffers"; }   // ← Mars 报的错
}
```

即：row 切分要求**后端注册 `ggml_backend_split_buffer_type` 过程地址**，否则直接抛错。

### 1.2 哪些后端实现了它（上游 v1.2.0）

| 后端 | `ggml_backend_split_buffer_type` | 备注 |
|---|---|---|
| SYCL | ✅（`ggml-sycl.cpp:8599`） | 另有 `ggml_backend_comm_init` 等 TP 入口 |
| Hexagon | ✅ | |
| **CUDA（含 Mars/HIP shim 路径）** | **❌ 未实现** | `ggml-cuda.cu` 全文无 split_buffer；proc 注册表（`ggml-cuda.cu:4275`）只有 comm_init/comm_free/comm_allreduce_tensor/comm_init_rank(NCCL)/register_host_buffer/get_features |

**定论**：Mars 走 CUDA 后端路径，`--split-mode row` 在上游 v1.2.0 就**不被 CUDA 后端支持**
（与 VMM、与本次多卡改动均无关）。Mars 的并行路径是 `--split-mode tensor`
（meta backend + AllReduce）——**已落地并验证**（见 `MULTI_GPU.md`：tensor 切分双卡输出与
单卡逐字节一致、pp512 +48%）。row 切分是另一种并行策略，属**增量**能力。

### 1.3 在 Mars 上启用 row 切分需要什么

1. 为 CUDA/HIP 后端实现 `ggml_backend_split_buffer_type`（移植/改写 SYCL 方案到
   CUDA/HIP + Mars 运行时）——**实质性后端特性开发**；
2. split buffer 的语义 = 同一逻辑缓冲跨多卡映射物理显存——理想实现依赖**跨卡显存映射**
   （即 VMM：`cuMemMap` 把同一 VA 映射到不同卡的物理页），或 host 暂存回退（低性能）；
3. 因此 **VMM 是 row 切分理想实现的使能项**（二者关联点）。

## 2. VMM 机制与 Mars 栈现状

### 2.1 机制（ggml-cuda）

- **VMM 显存池** `ggml_cuda_pool_vmm`（`ggml-cuda.cu:697`）：`cuMemAddressReserve` →
  `cuMemCreate`（物理页）→ `cuMemMap`（映射到 VA）→ `cuMemSetAccess`（访问权限，可多卡）；
- **编译守卫**：`GGML_USE_VMM`（`common.cuh:186` 定义，条件 = 非 CUDA-NO_VMM 且非 HIP-NO_VMM）；
  Mars 构建带 `-DGGML_HIP_NO_VMM` → `GGML_USE_VMM` 未定义 → VMM 池**不编译**；
- **运行时守卫**：池工厂（`ggml-cuda.cu:892`）还需 `ggml_cuda_info().devices[dev].vmm` 为真——
  来自 `cuDeviceGetAttribute(CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED)`
  （`ggml-cuda.cu:405`，同样在 `GGML_USE_VMM` 守卫内）；
- 依赖的驱动 API：`cuMemAddressReserve/cuMemCreate/cuMemMap/cuMemSetAccess/cuMemUnmap/
  cuMemAddressFree/cuMemGetAllocationGranularity`。

### 2.2 Mars 栈 VMM API 面（部分探查，真机 ssh 当时不可达）

| 项 | 状态 |
|---|---|
| `libhcruntime.so` | 含 `hcMemCreate/hcMemMap/hcMemSetAccess/hcMemAddressReserve` 等（≥4 符号）——运行时**有** VMM 实现 |
| `libsymbol_cu.so`（libcuda.so 替身） | `wcuMemAddressReserve` 已定义（T）；并导入 `hcMemCreate/hcMemMap/hcMemSetAccess/hcMemAddressReserve`（U）——驱动 VMM API **部分**经 wcu* 暴露 |
| cu-bridge `cuda.h` | **未声明** `cuMemCreate/cuMemMap/cuMemSetAccess` 等（grep 0 命中）——**编译面缺口**：ggml-cuda 的 VMM 代码调用这些 cu* API，但头文件无声明 |
| 设备 VMM 能力 | 待真机探针（`CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED` 是否返回真） |
| VMM 操作功能性 | 待真机探针（reserve/create/map/setAccess 是否实际可用、跨卡映射是否工作） |

### 2.3 在 Mars 上启用 VMM 需要什么

1. **编译面**：补齐 cu* VMM API 声明（shim 头或本地声明头）+ 确认 `wcuMem*`/`hcMem*` 符号映射完整
   （当前仅确认 `wcuMemAddressReserve`，其余 `wcuMemCreate/wcuMemMap/wcuMemSetAccess/...` 待核）；
2. **构建面**：去掉 `-DGGML_HIP_NO_VMM`（并确认 `GGML_CUDA_NO_VMM` 不再生效冲突）；
3. **运行时面**：真机探针确认设备上报 VMM 支持 + reserve/create/map/setAccess 实际可用
   （**待做**——本次调研时真机 ssh 不可达）；
4. 风险：Mars 运行时 VMM 完整性未知（API 存在 ≠ 语义完整）；若运行时 VMM 不完整，
   row 切分Ideal实现受阻（只能 host 暂存回退）。

## 3. 结论与建议

| 项 | 结论 | 路径 | 优先级建议 |
|---|---|---|---|
| **row 切分** | Mars 不可用 = 上游 CUDA 后端缺口（缺 split_buffer_type），非配置问题 | 为 CUDA/HIP 后端实现 `ggml_backend_split_buffer_type`（移植 SYCL 方案）；理想实现需跨卡显存映射（VMM）或 host 暂存回退 | **低**——tensor 切分（已落地）已提供并行能力，row 切分为增量 |
| **VMM** | Mars 栈有部分 API（运行时 hcMem* + 驱动 wcuMemAddressReserve），但编译面缺声明、运行时能力未验证 | 补 cu* 声明 + 核符号映射 + 去 NO_VMM + 真机功能探针 | **中**——是 row 切分理想实现的使能项，也可独立改善显存池 |

**关联**：VMM 与 row 切分通过"跨卡显存映射"关联——VMM 可用是 row 切分理想实现的前提；
但 row 切分本身还缺后端 split_buffer 实现（更大的工程项）。**建议顺序**：先做 VMM 真机
功能探针（成本低、决定 row 切分上限），row 切分实现视 tensor 切分是否已满足需求再定。

## 4. 待办（本次调研未完成项）

- [ ] 真机 VMM 功能探针：`CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED` 查询 +
      reserve/create/map/setAccess 全链路 + 跨卡映射（**真机 ssh 不可达，待恢复后补**）
- [ ] `libsymbol_cu.so` 完整 `wcuMem*`/`wcuVirtual*` 符号集核对（当前仅确认 wcuMemAddressReserve）
- [ ] SYCL `ggml_backend_sycl_split_buffer_type` 实现细节研读（作为 Mars 移植参考）
