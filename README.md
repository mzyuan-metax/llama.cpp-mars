# llama.cpp-mars

## 概述

llama.cpp 是轻量级 LLM 推理引擎（C/C++ 实现，GGUF 模型格式，支持 GPU/CPU 推理与 OpenAI 兼容服务）。本仓库是其 Mars HTHPCC（hpcc）源码移植版：保持 llama.cpp 算法与接口，以双宏 vendor shim 方案完成到 hpcc 工具链（`htcc` 编译器 + `cu-bridge` CUDA 兼容层）的适配，并已在真实 Mars GPU 上完成编译与功能验证。

> 上游源：[ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp)（MIT License）。
> **Mars 版本**：`llama.cpp1.2.0-hpcc3.10.2.6` ——
> 本仓发布版本标识；其余版本线信息见 tags 与 [AGENTS.md](AGENTS.md)。

## 特性

**支持**：
- GGUF 模型 GPU 推理：llama-cli / llama-server（OpenAI 兼容 API）/ llama-bench / llama-perplexity / llama-quantize 全工具链
- CUDA graphs 默认启用（解码提速，实测数据与细节见 AGENTS.md）
- MTP（Multi-Token Prediction）投机解码：`--spec-type draft-mtp`（自投机，无需独立 draft 模型；Qwen4-35B-A3B 实测生成提速约 24%）
- **多卡张量并行**：`--split-mode tensor`（NCCL API 经 cu-bridge shim 映射到 HCCL；双卡输出与单卡逐字节一致，pp512 实测 +48%）与 `--split-mode layer`（流水线，模型容量扩展）
- **VMM 显存池**：已启用并 e2e 验证（输出与非 VMM 基线逐字节一致）
- test-backend-ops 后端算子测试全数通过（多卡 + CPU 回退）
- 端到端生成门禁：小模型 GPU vs CPU greedy 输出逐字节一致
- HF → GGUF 转换与量化管线（`convert_hf_to_gguf.py` + `llama-quantize`，Q4_K_M 等）
- 真卡验证模型：Qwen3.5-2B、Qwen4-35B-A3B（GGUF，llama-server 端到端）

**覆盖率摘要**（细节与逐项清单见专项文件）：

| 维度 | 覆盖率 | 专项文件 |
|---|---|---|
| 算子（GGML ops） | test-backend-ops **23742/23742**（HPCC0/HPCC1 各自全数通过）、CPU 28017/28017；推理路径全覆盖（GPU vs CPU greedy 逐字节一致佐证） | [mars/UNSUPPORTED.md](mars/UNSUPPORTED.md) |
| 命令参数 | **301 个长参数全部支持**（例外：`--split-mode row` 值不可用，用 `tensor` 替代） | [mars/UNSUPPORTED.md](mars/UNSUPPORTED.md) · [mars/ROW_SPLIT_ANALYSIS.md](mars/ROW_SPLIT_ANALYSIS.md) |
| API（llama-server） | OpenAI 兼容端点全支持（上游零改动；`/health` + `/v1/chat/completions` 真卡端到端验证）；多模态（mmproj）未验证 | [mars/UNSUPPORTED.md](mars/UNSUPPORTED.md) |

**不支持 / 已知限制**（完整清单见 [mars/UNSUPPORTED.md](mars/UNSUPPORTED.md)）：
- FlashAttention 仅支持 f16-f16 KV
- token_embd（q6_K）回退 CPU
- `--split-mode row` 不可用（上游 CUDA 后端限制；`--split-mode tensor` 功能等价）
- 多模态（mmproj 视觉）未验证

**分支与版本特性**：

| 分支 | 版本 | 特性要点 |
|---|---|---|
| `main` | 1.2.0 | 当前基线：hpcc 后端适配（vendor shim），真卡全链验证通过 |

## 编译

前置条件：HPCC SDK 与 cu-bridge 编译器包装环境（完整环境设置见 AGENTS.md）；CMake 路径另需 cmake/ninja。

```bash
bash mars/build.sh && bash mars/build_llama.sh   # 手工 htcc 路径（ggml + llama 库，无需 cmake）
bash mars/build_cmake.sh                          # CMake 全量构建（llama-cli/llama-server/llama-bench 等）
```

完整构建环境、依赖与实机注意事项见 [AGENTS.md](AGENTS.md)。

## 验证

```bash
# 逐后端单独跑(-b 为单值参数,多连用仅最后一个生效且被跳过设备计入通过——勿作门禁)
test-backend-ops -b HPCC0
test-backend-ops -b HPCC1
test-backend-ops -b CPU
```

测试条件：Mars GPU 真卡；后端算子测试全数通过；另以小模型 GPU vs CPU greedy 输出逐字节一致、llama-server OpenAI API 端到端生成 + llama-bench 为门禁；逐项测试数据见 [AGENTS.md](AGENTS.md)。

## 运行

### 一键部署（.run 自安装包，推荐）

Release 提供 `.run` 自安装包（单文件，内嵌全部二进制与运行库）。**宿主机前置条件**：Mars GPU 驱动（`/opt/htdriver`）与 HPCC SDK（`/opt/hpcc`）已安装——满足即可安装使用：

```bash
# 安装（需 root；全部文件装入约定目录 /opt/llamacpp-mars，含卸载脚本）
sudo bash llamacpp-mars-v1.2.0-hpcc3.10.2.6-x86_64.run

# 卸载（清单驱动：移除安装目录 + 环境变量块，零残留）
sudo /opt/llamacpp-mars/uninstall.sh
```

安装后新开终端（或 `source /etc/profile.d/llamacpp-mars.sh`）即可直接运行 `llama-server` / `llama-cli` 等。环境变量唯一写入 `/etc/profile.d/llamacpp-mars.sh` 的标记块（不改 `~/.bashrc`；卸载时删块，块空则删文件）。安装器 preflight 检查驱动与 SDK，缺失时给出引导（不自动安装系统组件）；已存在安装时拒绝覆盖（提示先卸载；`FORCE=1` 强制）。测试可用 `PREFIX=` / `PROFILE_D=` 覆盖到用户目录（无需 root）。

**约定目录**：`/opt/llamacpp-mars` —— 安装后全部内容在此目录内：`bin/`（可执行）、`lib/`（全部运行库依赖，自包含，`ldd` 无缺失）、`env.sh`（环境变量入口）、`uninstall.sh`、`install-manifest.txt`（安装清单，卸载依据）、`install.log`、`.installed`（版本/SDK/校验和标记）。不向 `/opt/hpcc`、`/opt/htdriver`、`/usr/local`、`~/.bashrc` 等全局位置写入任何文件。

### 一键部署（tar.gz 预编译包）

Release 提供预编译二进制包 `llama-cpp-mars-v<版本>-hpcc<SDK>-linux-x86_64.tar.gz`（llama-cli / llama-server / llama-bench / llama-perplexity / llama-quantize 与全部运行库）。安装脚本为 nvm 式一键安装：自动下载二进制包、生成带运行时检查的启动器、自动写入 `~/.bashrc` 配置 shell 环境；装完新开终端即可用一条命令部署启动模型：

```bash
# 联网机器：克隆本仓后运行安装脚本（仓库地址自动取自 git remote；VERSION=v1.2.0 可指定版本）
git clone <本仓 URL> llama.cpp-mars
cd llama.cpp-mars && bash mars/install.sh

# 离线机器：tarball 拷到目标机后本地安装（无需 git/网络）
TARBALL=/path/to/llama-cpp-mars-v1.2.0-hpcc3.10.2.6-linux-x86_64.tar.gz bash mars/install.sh
```

安装后新开终端（或 `source ~/.bashrc`；`RC=0` 跳过 shell 配置时需手动 `source <安装目录>/env.sh`），直接运行即可 —— 启动器会自动检查 HPCC SDK 与 Mars GPU 驱动是否安装，缺失会明确提示；只要驱动 + SDK 在位就能运行：

```bash
# 部署启动模型：OpenAI 兼容服务（-m 必须指向模型目录内具体 .gguf 文件）
llama-server -m <模型目录>/<Model>-Q4_K_M.gguf -ngl 99 --host 0.0.0.0 --port 8080 -c 4096

# 验证服务
curl http://127.0.0.1:8080/health
curl http://127.0.0.1:8080/v1/chat/completions -H "Content-Type: application/json" \
  -d '{"messages":[{"role":"user","content":"hello"}],"chat_template_kwargs":{"enable_thinking":false}}'

# 自检：报告 SDK / 驱动 / 工具状态
llama-mars-doctor
```

### 源码运行

```bash
# 交互推理
llama-cli -m <模型目录>/<Model>-Q4_K_M.gguf

# OpenAI 兼容服务（健康检查 /health；对话 /v1/chat/completions）
llama-server -m <模型目录>/<Model>-Q4_K_M.gguf -ngl 99 --host <监听地址> --port <端口> -c <上下文长度>

# 性能基准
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

### 性能选项：CUDA graphs 与 MTP

**CUDA graphs（默认启用，无需配置）**：构建默认 `GGML_CUDA_GRAPHS=ON`（上游默认），降低解码阶段内核发射开销。实测（llama-bench，-p 512 -n 128）：Qwen3.5-2B tg128 87.69→90.81 t/s（+3.6%）、Qwen4-35B-A3B tg128 31.16→33.38 t/s（+7.1%），pp512 持平，贪心输出与关闭时逐字节一致。关闭与调试：

```bash
GGML_CUDA_DISABLE_GRAPHS=1 llama-server -m <模型.gguf> -ngl 99   # 关闭 graphs
GGML_CUDA_GRAPH_DEBUG=1 llama-cli -m <模型.gguf> -ngl 99 -v      # 调试（需 -v 才会透出 ggml DEBUG 日志）
```

**MTP（Multi-Token Prediction，投机解码）**：对带 MTP 权重的模型（如 Qwen4-35B-A3B，GGUF 内含 `blk.*.nextn.*` 张量）用 `--spec-type draft-mtp` 开启。自投机实现，无需独立 draft 模型文件（对目标模型建 MTP 上下文）；draft 长度用 `--draft N` 调整（默认 3）。实测 Qwen4-35B-A3B 生成 32.5→40.3 t/s（+24%）。不带 MTP 权重的模型不受影响。

```bash
# MTP 加速的 OpenAI 服务部署（与默认启用的 graphs 叠加生效）
llama-server -m <模型目录>/Qwen4-35B-A3B-Q4_K_M.gguf -ngl 99 --host 0.0.0.0 --port 8081 -c 8192 --spec-type draft-mtp

# MTP 交互推理
llama-cli -m <模型目录>/Qwen4-35B-A3B-Q4_K_M.gguf -ngl 99 --spec-type draft-mtp --draft 3

# 验证服务
curl http://127.0.0.1:8081/health
```

注意：贪心解码下 MTP 输出可能与单步基线在近平错 token 处分歧（投机解码批量验证的浮点形状效应，固有行为、非缺陷）；本仓支持的 MTP 模型族清单与验证数据见 [AGENTS.md](AGENTS.md)。

### 模型下载与量化档位

llama.cpp-mars 使用 **GGUF 格式**模型：HF 上已有现成 GGUF 的模型（官方 `-GGUF` 仓或 unsloth/bartowski 等量化仓）**直接下载、无需转换**；只有 safetensors 权重的模型需经 `convert_hf_to_gguf.py` + `llama-quantize` 两步转换（流程见 [MODEL-GUIDE.md](MODEL-GUIDE.md)）。

量化档位速查（体积为相对 f16 的近似比例）：

| 档位 | 体积 | 质量 | 适用 |
|---|---|---|---|
| F16/BF16 | 100% | 无损 | 开发调试、精度对拍 |
| Q8_0 | ~53% | ≈无损 | 显存充裕 |
| Q6_K | ~41% | 近无损 | 高质量要求 |
| **Q4_K_M** | **~30%** | **好（平衡点）** | **部署推荐默认** |
| IQ4_XS | ~27% | 接近 Q4_K_M | 显存紧张（需 imatrix 版） |
| Q3_K_M | ~24% | 可用（有损） | 显存很紧 |
| Q2_K / IQ2_XXS | ~22% / ~16% | 明显下降 | 极限压缩兜底 |

- **默认选 Q4_K_M**（端到端验证档位）；`-m` 必须指向具体 `.gguf` 文件（传目录不扫描）
- KV cache 当前构建固定 f16（FA 仅 f16×f16）；MoE 模型可叠加 MTP 加速
- 完整参考（194 架构支持判断、量化详解、转换命令、显存估算、FAQ）：[MODEL-GUIDE.md](MODEL-GUIDE.md)

- Demo 案例：`llama-cli` 交互生成；`llama-server` OpenAI API 端到端
- 模型：GGUF 模型；真卡验证 Qwen3.5-2B、Qwen4-35B-A3B（thinking 模型经 `chat_template_kwargs` 关闭思考，详见 AGENTS.md）；`llama-server -m` 需指向具体 .gguf 文件
- 算子性能：llama-bench 实测（Qwen4-35B-A3B：pp512 约 1473 t/s、tg128 约 30.5 t/s 为 graphs 关闭基线；graphs 启用后 tg128 约 33.4 t/s，见上「性能选项」）；量化管线（HF→f16→Q4_K_M）与逐项数据见 [AGENTS.md](AGENTS.md)

## Release 情况

各版本以 tag 发布；Release 附两种安装形态（linux-x86_64）：**`.run` 自安装包**（推荐，`sudo bash *.run` 装入约定目录 `/opt/llamacpp-mars`，含卸载脚本）与 **tar.gz 预编译包**（配合 `mars/install.sh` 一键安装）；见 [Releases](../../releases) 页。
许可与引用：见 [LICENSE](LICENSE)（MIT License）。若对您的研究有帮助，请引用原始工作（见上游 [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp) 仓库的引用说明）。

## Disclaimer / 免责声明

本仓库代码基于上游开源项目适配修改，仅供研究测试使用。运行产生的任何系统异常、GPU 硬件损坏、数据丢失等风险，均由使用者自行承担，仓库维护者不承担相关责任。使用即表示同意本声明。联系邮箱：labelnet@foxmail.com。

The code in this repository is adapted from upstream open-source projects for research and testing only. Users shall bear all risks including system exceptions, GPU hardware damage, data loss, etc. The maintainers are not liable for any damages. By using this code, you agree to this disclaimer. Contact: labelnet@foxmail.com.
