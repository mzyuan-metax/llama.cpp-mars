# 命令行参数覆盖清单（cli-coverage）— llama.cpp-mars

> 五类覆盖之**命令行参数**类（llama-cli / llama-server / llama-bench /
> llama-quantize 参数面）。状态四态：支持 ✅ / 不支持 ❌（原因具体）/
> 初判不支持 ⏳（不计分母）/ 转支持 ⬆️。

## 覆盖率结论

**命令行参数覆盖率 = 300/301 = 99.7%**（分母 = `llama-cli --help` 参数面
301 项；逐项以 help 输出为准）。

## 不支持（❌，1 项，原因具体）

| 项 | 原因 |
|---|---|
| `--split-mode row` | 上游 CUDA/HIP 后端缺 `ggml_backend_split_buffer_type`（仅 SYCL/Hexagon 实现）——上游缺口非移植缺陷；`--split-mode tensor` 功能等价（张量并行，pp512 +48% 实测）。分析见 [ROW_SPLIT_ANALYSIS.md](../ROW_SPLIT_ANALYSIS.md) |

## 支持（✅，300 项摘要）

全工具链参数面验证覆盖（门禁路径实证）：`-m`（.gguf 文件）、`-ngl`、`-c`、
`--host/--port`、`--split-mode {layer,tensor}` + `--tensor-split`、
`--spec-type draft-mtp` + `--draft`、`--temp 0`、`-st/--single-turn`、
`-no-cnv`（completion 示例）、`--seed`、`-p`、`-n`；llama-bench `-p/-n/-m`；
llama-quantize 档位；llama-server OpenAI 参数。环境变量面：
`GGML_CUDA_DISABLE_GRAPHS` / `GGML_CUDA_GRAPH_DEBUG` / `GGML_CUDA_ALLREDUCE`。

## 初判不支持（⏳，不计分母）

- 无（help 面外未枚举项不做分母声明）。

## 转支持（⬆️）

本轮无。
