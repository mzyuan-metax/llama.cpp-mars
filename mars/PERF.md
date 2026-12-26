# PERF — llama.cpp-mars 性能台账（2026-12-26 优化轮 #12，CPU 面）

> 方法：`llama-bench -ngl 0 -p 512 -n 128`，**CUDA_VISIBLE_DEVICES 置空**使 CUDA 后端
> 不初始化（日志头实证：`ggml_cuda_init: failed to initialize HPCC: no CUDA-capable
> device is detected`）——纯 CPU 面基线。真机：Mars 真机共享服务器（CPU 面）。
> **GPU（HPCC）面基线阻塞于主机驱动态劣化**（htkwCreateQueueBlock timeout，见
> backlog 2026-12-26 注记）——恢复后 `-ngl 99` 补录 GPU 面得加速比。
> 复现：`CUDA_VISIBLE_DEVICES= ./llama-bench -m <gguf> -ngl 0 -p 512 -n 128`。

## CPU 面基线（2026-12-26 实测，Qwen3.5-2B IQ4_NL 4.5bpw，1.12 GiB）

| test | t/s |
|---|---|
| pp512 | **1030.51 ± 48.42** |
| tg128 | **81.68 ± 1.84** |

## 解读与优化结论

1. **CPU decode 带宽自洽**：tg128 81.68 t/s × 1.12 GiB/ token ≈ 91 GB/s——共享服务器
   多通道 DDR 量级，CPU 面 decode 为带宽 bound（与 ggml-mars CPU MUL_MAT n=1 面
   0.9–1.3 TFLOPS 的访存 bound 结论互证）。
2. **CPU prefill 计算面健康**：pp512 1030 t/s（int8/AVX-512 路径量级）——CPU 面
   prefill/decode 均非异常慢面。
3. **backend 列标签 quirk 入档**：CUDA 后端初始化失败（无设备）时本构建 backend 列
   仍标 HPCC（ngl=0 全 CPU 层）——读表以日志头设备实证为准，标签不作为后端判据。
4. **GPU 面待恢复**：htqw 队列劣化阻塞 GPU 面；恢复后 `-ngl 99` 补录（对照得 CPU/GPU
   加速比；llama.cpp-mars 既有 GPU 证据见 AGENTS §6：Qwen3.5-2B tg128 90.81 t/s @
   graphs ON——CPU 81.68 与之对照量级合理）。

## GPU（HPCC）面基线（2026-12-26 实测，ngl=99，驱动态恢复后补录）

| test | t/s |
|---|---|
| pp512 | **5446.38 ± 377.93** |
| tg128 | **139.62 ± 0.14** |

**GPU/CPU 加速比**：pp 5446/1030 ≈ **5.3×**；tg 139.6/81.7 ≈ **1.7×**（decode 带宽
bound 特征：2B IQ4 逐 token 1.12 GiB 权重读取，GPU 高带宽未完全展开 = 小模型
decode 延迟 bound 口径）。与 AGENTS §6 既有 GPU 证据（Qwen3.5-2B BF16 tg128 90.81
t/s @ graphs ON）为不同量化变体，不作直接对照。

## 复现命令

```bash
cd <build-cmake>/bin
CUDA_VISIBLE_DEVICES= ./llama-bench -m <gguf> -ngl 0 -p 512 -n 128   # CPU 面
./llama-bench -m <gguf> -ngl 99 -p 512 -n 128                        # GPU 面
```
