# 不支持项与已知缺口清单（llama.cpp-mars v1.2.0）

> 本文件收录**不支持 / 受限**的算子、命令参数与 API（README 只给覆盖率摘要，细节在此）。
> 支持面与验证数据见 README 与 AGENTS.md。更新至 2026-12-22（VMM / 多卡 / NCCL(HCCL) 均已启用）。

## 1. 算子（GGML ops / kernels）

| 项 | 状态 | 说明 |
|---|---|---|
| FlashAttention KV 组合 | **仅 f16×f16** | 构建只实例化 `GGML_CUDA_FA_QUANTS=f16-f16`；q8_0/q4_0/bf16/fp8 等其他 KV 组合未编译（需要时改 `mars/build_cmake.sh` 追加宏并重编 fattn 实例） |
| token_embd（q6_K） | **回退 CPU** | HPCC_Host 缓冲限制，该张量不驻留 GPU（性能影响小，功能正常） |
| `--split-mode row` 所需算子路径 | 不可用 | 见下节"命令参数"；tensor/layer 模式不受影响 |
| 其余 GGML 算子 | 全支持 | test-backend-ops **23742/23742**（HPCC0 与 HPCC1 各自全数通过）、CPU 28017/0；端到端 greedy 输出 GPU vs CPU 逐字节一致佐证推理路径算子语义正确 |

## 2. 命令参数（common/arg.cpp 共 301 个长参数）

| 项 | 状态 | 说明 |
|---|---|---|
| `--split-mode row` | **不可用**（值级） | 参数本身可解析，但加载模型时报 `device does not support split buffers`——上游 CUDA 后端未实现 `ggml_backend_split_buffer_type`（仅 SYCL/Hexagon 有）。**用 `--split-mode tensor` 替代**（功能等价：按行切分 + AllReduce，双卡输出与单卡逐字节一致）。技术说明：`mars/ROW_SPLIT_ANALYSIS.md` |
| 其余 300 个参数 | 全支持 | 含多卡 `--tensor-split`、MTP `--spec-type draft-mtp`/`--draft`、graphs 开关（环境变量 `GGML_CUDA_DISABLE_GRAPHS`）、采样/缓存/性能全家族 |

## 3. API（llama-server）

| 项 | 状态 | 说明 |
|---|---|---|
| OpenAI 兼容端点（`/v1/chat/completions`、`/v1/completions`、`/v1/embeddings`、`/tokenize`、`/v1/models`、`/health` 等） | 支持（上游代码零改动） | 真卡端到端验证：`/health` 200 + `/v1/chat/completions` 生成正常（Qwen3.5-2B / Qwen4-35B-A3B） |
| 多模态（mmproj 视觉输入） | **未验证** | 模型目录含 mmproj 文件，但视觉路径未在 Mars 上测试过——按"未验证"对待，不承诺支持 |
| reasoning/thinking 控制 | 支持 | `chat_template_kwargs: {"enable_thinking": false}`（thinking 模型默认输出在 `reasoning_content`） |

## 4. 构建/运行时已知行为（非缺口，记录在案）

- CUDA graphs 的 `cudaGraphExecUpdate` 在 Mars 运行时返回失败 → ggml 走 destroy + re-instantiate 回退（功能无损，稳态解码不受影响；调试 `GGML_CUDA_GRAPH_DEBUG=1`）。
- VMM 显存池已启用（2026-12-22 e2e 验证：输出与非 VMM 基线逐字节一致）。
- NCCL 路径经 cu-bridge shim 映射到 HCCL（`libnccl.so → libhccl.so`）；多卡 AllReduce 实测 HCCL 路径比 internal host 暂存快（tg128 +17%）。
- FA 仅 f16-f16 → KV cache 量化选项（`-ctk/-ctv` 非 f16）实际不生效，请用 f16。
