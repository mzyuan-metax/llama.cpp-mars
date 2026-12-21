# --split-mode row 技术说明（llama.cpp-mars）

> 2026-12-21。结论：`--split-mode row` 在 CUDA/HIP 后端（含 Mars 栈）不可用，是上游
> v1.2.0 的**旧机制**，其能力已被 `--split-mode tensor`（meta backend + split_state + AllReduce）
> 完整覆盖并已在 Mars 上验证。**不重复实现旧机制**——本文说明技术原因与等价关系。

## 1. 两种切分模式在上游 v1.2.0 的实现

| 模式 | 机制 | 实现位置 | 状态 |
|---|---|---|---|
| `--split-mode tensor` | **meta backend + split_state**：按轴（通常是行）把张量切片分布到多设备，每设备持独立副本，计算后经 AllReduce 合并 | `ggml-backend-meta.cpp`（split state/缓存）+ `src/llama-model.cpp:447`（`llama_meta_device_get_split_state`）+ `ggml-cuda.cu` 的 comm proc（AllReduce） | **上游当前演进方向**，Mars 已落地验证 |
| `--split-mode row` | **旧 split_buffer 机制**：后端注册 `ggml_backend_split_buffer_type`，一个逻辑 buffer 按行切分到多卡，权重加载时逐 tensor 切片（`tensor->extra` 的 `data_device[]` 多卡指针由 kernel 直接消费） | `ggml-sycl.cpp:1822/1881`（SYCL 实现）+ `ggml-hexagon.cpp` | **旧机制**，CUDA 后端从未实现 |

## 2. 为什么 CUDA 后端不支持 row 模式

1. **缺 proc 注册**：`src/llama-model.cpp:1428` 的 `make_gpu_buft_list` 在 row 模式下要求
   后端注册 `ggml_backend_split_buffer_type`；CUDA 后端 proc 表（`ggml-cuda.cu:4275`）只有
   comm_init/comm_free/comm_allreduce_tensor/comm_init_rank/register_host_buffer/get_features
   ——无 split_buffer_type → 抛 `device does not support split buffers`。
2. **缺 kernel 消费路径**：`common-context.cuh:147` 的 `ggml_tensor_extra_gpu::data_device[]`
   注释虽写 "1 pointer for each device for split tensors"，但全 CUDA 后端 grep `data_device`
   **仅此一处**——没有任何 CUDA kernel 从 extra 读多卡指针。即便注册 split_buffer_type 并
   填充 extra，kernel 仍只从 `tensor->data`（本卡指针）读数据，无法使用切片。
3. **SYCL 特化**：SYCL 方案依赖 dpct 的 `queue_ptr`/`sycl::event` 与 SYCL kernel 的
   `data_device[]` 消费约定，是 SYCL 后端专属架构，无法直接移植到 CUDA kernel 体系。

## 3. 等价性：tensor 模式已覆盖 row 模式的能力

- 两者本质都是"按行切分权重 + 多卡并行计算 + AllReduce 合并"：
  - row 模式（SYCL）：权重加载时切片到各卡 `data_device[]`，kernel 直接读本卡切片；
  - tensor 模式（meta backend）：张量按 split_state 分布到各卡（每卡独立 buffer），
    kernel 读本卡副本，计算后经 HCCL AllReduce 合并。
- **Mars 上 tensor 模式已完整验证**（`mars/MULTI_GPU.md`）：
  - `--split-mode tensor` 双卡输出与单卡**逐字节一致**；HCCL 初始化确认；两卡各载 ~11.5GB；
  - `llama-bench`：pp512 13105 vs 单卡 8856（**+48%**）；tg128 150 ≈ 153（latency-bound 不降速）。
- 结论：**row 模式在 CUDA 架构下的功能需求已被 tensor 模式满足**，无需重复实现旧机制。

## 4. 上游演进证据

- 上游 v1.2.0 的 TP 相关 patch（多 AllReduce 策略、meta backend split_state、comm proc）
  均围绕 `--split-mode tensor` 演进；
- `llama-model.cpp:430` 对 tensor 模式做架构支持检查（`llm_arch_supports_sm_tensor`），
  说明 tensor 模式是当前维护的 TP 路径；
- row 模式的 split_buffer 接口仅 SYCL/Hexagon 保留，CUDA 路径从未接入。

## 5. 建议用法（Mars）

```bash
# 多卡张量并行（推荐，等价于 row 模式的现代实现）
CUDA_VISIBLE_DEVICES=0,1 llama-cli -m <model>.gguf -ngl 99 --split-mode tensor

# 流水线并行（大模型容量扩展，非并行加速）
CUDA_VISIBLE_DEVICES=0,1 llama-cli -m <model>.gguf -ngl 99 --split-mode layer
```

`--split-mode row` 在 Mars 上会报 "device does not support split buffers"——这是预期的
上游 CUDA 后端限制，请使用 `--split-mode tensor`。

## 6. 若未来必须支持 row 模式（不推荐，仅记录）

需要同时完成：① 实现 CUDA 版 `ggml_backend_split_buffer_type`（镜像 SYCL 的 per-tensor
切片 + set/get_tensor）；② 改造所有相关 CUDA kernel（mmq/mmvf/flash-attn/...）消费
`tensor->extra->data_device[]`；③ 与 meta backend split_state 路径协调避免冲突。
工程量很大且与 tensor 模式功能重复——**不建议投入**。
