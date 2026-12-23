# llama.cpp-mars

## 概述

llama.cpp 是轻量级 LLM 推理引擎（C/C++ 实现，GGUF 模型格式，支持 GPU/CPU 推理与 OpenAI 兼容服务）。本仓库是其 Mars HTHPCC（hpcc）源码移植版：保持 llama.cpp 算法与接口，以双宏 vendor shim 方案完成到 hpcc 工具链（`htcc` 编译器 + `cu-bridge` CUDA 兼容层）的适配，并已在真实 Mars GPU 上完成编译与功能验证。

> 上游源：[ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp)（MIT License）。

### 版本

| 分支 | 版本 | 特性要点 |
|---|---|---|
| `main` | 1.2.0.1 | 引擎基线 b13494；VMM 默认关闭；多卡 tensor/layer + MTP + CUDA graphs |
| `v1.2.0.1` | 1.2.0.1 | 版本分支 |

> 版本线与发布标识（含 SDK 版本）见 [AGENTS.md](AGENTS.md) 与 tags；本节只记上游版本（SDK 版本仅以安装包名 / `HTHPCC SDK ≥` 约束形式出现，§5.2 例外）。

## 特性

**支持**：

- GGUF 模型 GPU 推理：llama-cli / llama-server（OpenAI 兼容 API）/ llama-bench / llama-perplexity / llama-quantize 全工具链
- CUDA graphs 默认启用
- MTP（Multi-Token Prediction）投机解码：`--spec-type draft-mtp`（自投机，无需独立 draft 模型）
- 多卡推理：`--split-mode tensor` / `layer`（AllReduce 经 HCCL）
- test-backend-ops 后端算子测试全数通过（多卡 + CPU 回退）
- 端到端生成门禁：小模型 GPU vs CPU greedy 输出逐字节一致
- HF → GGUF 转换与量化管线（`convert_hf_to_gguf.py` + `llama-quantize`）
- 真卡验证模型：Qwen3.5-2B、Qwen4-35B-A3B（GGUF，llama-server 端到端）

**不支持 / 已知限制**（完整清单见 [mars/UNSUPPORTED.md](mars/UNSUPPORTED.md)）：

- FlashAttention 仅支持 f16-f16 KV
- token_embd（q6_K）回退 CPU
- `--split-mode row` 不可用（上游 CUDA 后端限制；`--split-mode tensor` 功能等价）
- 多模态（mmproj 视觉）未验证
- VMM 默认关闭（已编译进树，单标志可重开；b13494 基线 memcpy2D 不兼容，详见 AGENTS.md）

## 功能

**功能能力**：GGUF 模型 GPU/CPU 推理（llama-cli 交互）、OpenAI 兼容 HTTP 服务（llama-server）、性能基准（llama-bench）、困惑度评估（llama-perplexity）、模型量化（llama-quantize）、HF→GGUF 转换管线；支持单卡 / 多卡（张量并行 / 流水线并行）部署与 MTP 投机解码加速。

**测试覆盖**（项目有什么测什么；逐项清单见 `mars/reports/`）：

| 覆盖类别 | 覆盖率 | 清单 |
|---|---|---|
| 算子（GGML ops） | **23742/23742**（HPCC0/HPCC1 各自全数通过；CPU 28017/28017） | [ops-coverage.md](mars/reports/ops-coverage.md) |
| 命令行参数 | **300/301**（`--split-mode row` 值不可用） | [cli-coverage.md](mars/reports/cli-coverage.md) |
| 服务 API 接口（llama-server） | OpenAI 兼容端点全支持；多模态未验证 | [service-api-coverage.md](mars/reports/service-api-coverage.md) |

> GPU vs CPU greedy 逐字节一致佐证推理路径；不支持项与原因见各清单文件与 [mars/UNSUPPORTED.md](mars/UNSUPPORTED.md)。

## 提示词

复制以下提示词给 AI agent，完成环境检测 → 下载源码 → 编译 → 安装 → 运行 Demo（完整版见 [mars/PROMPT.md](mars/PROMPT.md)）：

```text
你将在一台真实 Linux 机器上安装并运行 llama.cpp-mars（Mars HTHPCC 移植版）。请按顺序完成并在每步后报告结果；任一步失败即停止并说明原因：
1. 检测运行环境：Mars GPU 驱动（/opt/htdriver，用 ht-smi 验证）与 HPCC SDK（/opt/hpcc）是否在位；缺失时给出安装引导（驱动/SDK 为系统级组件，不要自动安装）。
2. 下载源码：git clone https://github.com/mzyuan-metax/llama.cpp-mars.git
3. 编译：bash mars/build.sh && bash mars/build_cmake.sh（CMake 路径，需 cmake/ninja）；或手工 htcc 路径 bash mars/build.sh && bash mars/build_llama.sh。
4. 安装：优先 .run 自安装包（sudo bash llamacpp-mars-v1.2.0-hpcc3.10.2.6-x86_64.run，装入 /opt/llamacpp-mars）；或 bash mars/install.sh。
5. 运行 Demo：llama-server -m <模型目录>/<Model>-Q4_K_M.gguf -ngl 99 --host 0.0.0.0 --port 8080，再 curl http://127.0.0.1:8080/health 验证。
```

## 编译

前置条件：HPCC SDK 与 cu-bridge 编译器包装环境（依赖与环境要求见下方 Requirements 节；完整环境与包装目录见 AGENTS.md）；CMake 路径另需 cmake/ninja。

```bash
bash mars/build.sh && bash mars/build_llama.sh   # 手工 htcc 路径（ggml + llama 库，无需 cmake）
bash mars/build_cmake.sh                          # CMake 全量构建（llama-cli/llama-server/llama-bench 等）
```

完整构建环境、依赖与实机注意事项见 [AGENTS.md](AGENTS.md)。

## 验证

```bash
# 逐后端单独跑（-b 为单值参数，多连用仅最后一个生效且被跳过设备计入通过——勿作门禁）
test-backend-ops -b HPCC0
test-backend-ops -b HPCC1
test-backend-ops -b CPU
```

测试条件：Mars GPU 真卡；后端算子测试全数通过；另以小模型 GPU vs CPU greedy 输出逐字节一致、llama-server OpenAI API 端到端生成 + llama-bench 为门禁；逐项测试数据见 [AGENTS.md](AGENTS.md)。

## 运行（Demo）

### 安装

**方式一：`.run` 自安装包（推荐）**——单文件，内嵌全部二进制与运行库。宿主机前置条件：Mars GPU 驱动（`/opt/htdriver`）与 HPCC SDK（`/opt/hpcc`）已安装（安装器 preflight 检查，缺失时给出引导，不自动安装系统组件）：

```bash
sudo bash llamacpp-mars-v1.2.0-hpcc3.10.2.6-x86_64.run   # 安装（需 root）
sudo /opt/llamacpp-mars/uninstall.sh                      # 卸载（清单驱动，零残留）
```

- 约定目录 `/opt/llamacpp-mars`：全部内容在此（`bin/` 可执行、`lib/` 全部运行库依赖·自包含、`env.sh`、`uninstall.sh`、`install-manifest.txt`、`install.log`、`.installed`）；不向 `/opt/hpcc`、`/opt/htdriver`、`/usr/local`、`~/.bashrc` 写入任何文件
- 环境变量唯一写入 `/etc/profile.d/llamacpp-mars.sh` 标记块（卸载删块，块空则删文件）
- 已存在安装时拒绝覆盖（提示先卸载；`FORCE=1` 强制）；测试可用 `PREFIX=` / `PROFILE_D=` 覆盖到用户目录（无需 root）

**方式二：tar.gz 预编译包 + `mars/install.sh`**（nvm 式一键安装，写入 `~/.bashrc`）：

```bash
git clone https://github.com/mzyuan-metax/llama.cpp-mars.git
cd llama.cpp-mars && bash mars/install.sh   # VERSION=v1.2.0 可指定版本
```

两种装法装完新开终端（或 source 对应 env 脚本）即可直接运行下列命令；启动器/环境自动关联 SDK 与驱动，缺失会明确提示。

### 快速开始（部署模型服务）

`-m` 必须指向模型目录内具体 `.gguf` 文件（传目录不扫描）：

```bash
# OpenAI 兼容服务
llama-server -m <模型目录>/<Model>-Q4_K_M.gguf -ngl 99 --host 0.0.0.0 --port 8080 -c 4096

# 验证服务
curl http://127.0.0.1:8080/health
curl http://127.0.0.1:8080/v1/chat/completions -H "Content-Type: application/json" \
  -d '{"messages":[{"role":"user","content":"hello"}],"chat_template_kwargs":{"enable_thinking":false}}'

# 交互推理 / 性能基准 / 自检（tar.gz 装法提供 llama-mars-doctor）
llama-cli -m <模型目录>/<Model>-Q4_K_M.gguf
llama-bench -m <模型.gguf>
```

### 多卡部署（双卡实测验证）

```bash
# 张量并行（推荐：计算并行，pp512 实测 +48%；双卡输出与单卡逐字节一致）
CUDA_VISIBLE_DEVICES=0,1 llama-server -m <模型目录>/<Model>-Q4_K_M.gguf \
  -ngl 99 --split-mode tensor --host 0.0.0.0 --port 8080 -c 4096

# 流水线并行（模型容量扩展；单请求延迟不降）
CUDA_VISIBLE_DEVICES=0,1 llama-cli -m <模型目录>/<Model>-Q4_K_M.gguf -ngl 99 --split-mode layer

# 显存不均衡切分（按各卡剩余显存比例）
CUDA_VISIBLE_DEVICES=0,1 llama-server -m <模型.gguf> -ngl 99 --split-mode tensor --tensor-split 3,5
```

注意：`--split-mode row` 不可用（用 `tensor` 替代，功能等价；原因见 [mars/ROW_SPLIT_ANALYSIS.md](mars/ROW_SPLIT_ANALYSIS.md)）。

### 性能选项

**CUDA graphs**（默认启用）：

```bash
GGML_CUDA_DISABLE_GRAPHS=1 llama-server -m <模型.gguf> -ngl 99   # 关闭
GGML_CUDA_GRAPH_DEBUG=1 llama-cli -m <模型.gguf> -ngl 99 -v      # 调试
```

**MTP 投机解码**（`--spec-type draft-mtp`，draft 长度 `--draft N`，默认 3）：

```bash
llama-server -m <模型目录>/<Model>-Q4_K_M.gguf -ngl 99 --host 0.0.0.0 --port 8081 -c 8192 --spec-type draft-mtp
llama-cli    -m <模型目录>/<Model>-Q4_K_M.gguf -ngl 99 --spec-type draft-mtp --draft 3
```

### 常用参数速查

| 参数 | 说明 |
|---|---|
| `-m <file.gguf>` | 模型文件（必须指向具体 .gguf，不扫描目录） |
| `-ngl 99` | 全部层 offload 到 GPU |
| `-c <N>` | 上下文长度 |
| `--host / --port` | 服务监听地址 / 端口 |
| `--split-mode {layer,tensor}` | 多卡切分（`row` 不可用）；配合 `--tensor-split N0,N1` 按比例分显存 |
| `--spec-type draft-mtp` / `--draft N` | MTP 投机解码 / draft 长度（默认 3） |
| `--temp 0` | 贪心解码（对拍/复现实验用） |
| `-st` / `--no-display-prompt` | 单轮输出 / 不回显 prompt（脚本化调用） |
| `chat_template_kwargs: {"enable_thinking": false}` | thinking 模型关闭思考（API 请求体） |
| `GGML_CUDA_DISABLE_GRAPHS=1` | 环境变量：关闭 CUDA graphs（默认启用） |
| `GGML_CUDA_ALLREDUCE={nccl,internal}` | 环境变量：多卡 AllReduce 策略（默认 nccl→HCCL；internal=host 暂存回退） |

完整参数表（301 个）以 `llama-cli --help` / `llama-server --help` 为准；不支持项见 [mars/UNSUPPORTED.md](mars/UNSUPPORTED.md)。

### 模型下载与量化档位

使用 **GGUF 格式**模型：HF 上已有现成 GGUF 的模型（官方 `-GGUF` 仓或 unsloth/bartowski 等量化仓）**直接下载、无需转换**；只有 safetensors 权重的模型需经 `convert_hf_to_gguf.py` + `llama-quantize` 两步转换（流程见 [MODEL-GUIDE.md](MODEL-GUIDE.md)）。

| 档位 | 体积（相对 f16） | 质量 | 适用 |
|---|---|---|---|
| F16/BF16 | 100% | 无损 | 开发调试、精度对拍 |
| Q8_0 | ~53% | ≈无损 | 显存充裕 |
| Q6_K | ~41% | 近无损 | 高质量要求 |
| **Q4_K_M** | **~30%** | **好（平衡点）** | **部署推荐默认** |
| IQ4_XS | ~27% | 接近 Q4_K_M | 显存紧张（需 imatrix 版） |
| Q3_K_M | ~24% | 可用（有损） | 显存很紧 |
| Q2_K / IQ2_XXS | ~22% / ~16% | 明显下降 | 极限压缩兜底 |

- **默认选 Q4_K_M**（端到端验证档位）
- KV cache 当前构建固定 f16（FA 仅 f16×f16）；MoE 模型可叠加 MTP 加速
- 完整参考（194 架构支持判断、量化详解、转换命令、显存估算、FAQ）：[MODEL-GUIDE.md](MODEL-GUIDE.md)

## Requirements

**硬件**：Mars GPU（真卡；多卡部署需 2 卡）。

**软件门槛**：HTHPCC SDK ≥ 3.10.2.6（`/opt/hpcc`，`source /etc/profile.d/hpcc.sh`）；Mars GPU 驱动（`/opt/htdriver`，`ht-smi` 验证）。`.run` 安装器 preflight 检查此两项，缺失时给出引导（不自动安装系统组件）。

**构建依赖**（源码编译）：cmake / ninja（可经 pip venv 安装）、gcc/g++（host 编译器）；完整环境见 [AGENTS.md](AGENTS.md)。

**运行时依赖**：随 `.run` / tar.gz 包自带（`lib/` 自包含全部共享库），无需单独安装系统库。

依赖文件：[mars/DEPS.md](mars/DEPS.md)（C++ 项目口径：依赖 + 版本 + 说明）。

> 本项目为 C++ 工程，无 Python 依赖清单；构建依赖为 SDK + 工具链（系统级），运行库随包自带，故未设独立依赖安装脚本（构建环境搭建见 AGENTS.md）。

## Release 情况

各版本以 tag 发布；Release 附两种安装形态（x86_64）：**`.run` 自安装包**（推荐，装入约定目录 `/opt/llamacpp-mars`，含卸载脚本）与 **tar.gz 预编译包**（配合 `mars/install.sh` 一键安装）；见 [Releases](../../releases) 页。

许可与引用：见 [LICENSE](LICENSE)（MIT License）。若对您的研究有帮助，请引用原始工作（见上游 [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp) 仓库的引用说明）。

## Disclaimer / 免责声明

本仓库代码基于上游开源项目适配修改，仅供研究测试使用。运行产生的任何系统异常、GPU 硬件损坏、数据丢失等风险，均由使用者自行承担，仓库维护者不承担相关责任。使用即表示同意本声明。联系邮箱：labelnet@foxmail.com。

The code in this repository is adapted from upstream open-source projects for research and testing only. Users shall bear all risks including system exceptions, GPU hardware damage, data loss, etc. The maintainers are not liable for any damages. By using this code, you agree to this disclaimer. Contact: labelnet@foxmail.com.