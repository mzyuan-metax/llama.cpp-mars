[中文版](README_CN.md)

# llama.cpp-mars

## 1. Overview

llama.cpp is a lightweight LLM inference engine (C/C++, GGUF model format,
GPU/CPU inference and an OpenAI-compatible service). This repository is its
**Mars HTHPCC (hpcc) source port**: the llama.cpp algorithms and interfaces
are preserved, adapted to the hpcc toolchain (`htcc` compiler + `cu-bridge`
CUDA compatibility layer) via a dual-macro vendor shim, and verified on real
Mars GPU hardware.

> Upstream source: [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp) (MIT License).

### Versions

| Branch | Version | Highlights |
|---|---|---|
| `main` | 1.2.0.1 | engine baseline b13494; VMM off by default; multi-GPU tensor/layer + MTP + CUDA graphs |
| `v1.2.0.1` | 1.2.0.1 | version branch |

> Version line and release identifiers (incl. SDK version) live in
> [AGENTS.md](AGENTS.md) and tags; this section records upstream versions only.

## 2. Features

**Supported**:
- GGUF model GPU inference: full toolchain — llama-cli / llama-server
  (OpenAI-compatible API) / llama-bench / llama-perplexity / llama-quantize
- CUDA graphs enabled by default
- MTP (Multi-Token Prediction) speculative decoding: `--spec-type draft-mtp`
  (self-speculative, no separate draft model)
- Multi-GPU inference: `--split-mode tensor` / `layer` (AllReduce over HCCL)
- test-backend-ops backend operator gate fully passing (multi-GPU + CPU fallback)
- End-to-end generation gate: small-model GPU vs CPU greedy output byte-identical
- HF → GGUF conversion + quantization pipeline (`convert_hf_to_gguf.py` + `llama-quantize`)
- Real-card verified models: Qwen3.5-2B, Qwen4-35B-A3B (GGUF, llama-server e2e)

**Not supported / known limitations** (full list: [mars/UNSUPPORTED.md](mars/UNSUPPORTED.md)):
- FlashAttention f16-f16 KV only
- token_embd (q6_K) falls back to CPU
- `--split-mode row` unavailable (upstream CUDA backend gap; `--split-mode tensor` functionally equivalent)
- Multimodal (mmproj vision) unverified
- VMM off by default (compiled in-tree, single flag to re-enable; b13494 memcpy2D incompatibility, see AGENTS.md)

## 3. Functionality

Core capabilities: GGUF model GPU/CPU inference (llama-cli interactive),
OpenAI-compatible HTTP service (llama-server), performance benchmarking
(llama-bench), perplexity evaluation (llama-perplexity), model quantization
(llama-quantize), HF→GGUF conversion pipeline; single/multi-GPU deployment
(tensor/layer split) and MTP speculative decoding.

**Test coverage** (what exists is tested; itemized lists in `mars/reports/`):

| Category | Coverage | List |
|---|---|---|
| Operators (GGML ops) | **23742/23742** (HPCC0/HPCC1 each fully passing; CPU 28017/28017) | [ops-coverage.md](mars/reports/ops-coverage.md) |
| CLI parameters | **300/301** (`--split-mode row` value unavailable) | [cli-coverage.md](mars/reports/cli-coverage.md) |
| Service API (llama-server) | OpenAI-compatible endpoints fully supported; multimodal unverified | [service-api-coverage.md](mars/reports/service-api-coverage.md) |

> GPU vs CPU greedy byte-identity corroborates the inference path; unsupported
> items and reasons in the list files and [mars/UNSUPPORTED.md](mars/UNSUPPORTED.md).

## 4. Prompt

Copy the prompt below to an AI agent (full version and constraints in
[mars/PROMPT.md](mars/PROMPT.md)):

```text
Install and verify llama.cpp-mars on a Mars HTHPCC real machine, step by step, report each step, stop on failure:
1. Detect environment: Mars GPU driver (/opt/htdriver, verify with ht-smi) and HPCC SDK (/opt/hpcc); guide if missing, never auto-install system components.
2. Download source: git clone https://github.com/mzyuan-metax/llama.cpp-mars.git
3. Build: bash mars/build.sh && bash mars/build_cmake.sh (or manual path bash mars/build.sh && bash mars/build_llama.sh)
4. Install: sudo bash llamacpp-mars-v1.2.0.1-hpcc3.10.2.6-x86_64.run (or bash mars/install.sh)
5. Verify: llama-server -m <model.gguf> -ngl 99 --host 0.0.0.0 --port 8080, then curl http://127.0.0.1:8080/health.
```

## 5. Build

Prerequisites: HPCC SDK + cu-bridge compiler wrapper environment (see
Requirements below; full environment and wrapper dir in AGENTS.md); the CMake
path also needs cmake/ninja.

```bash
bash mars/build.sh && bash mars/build_llama.sh   # manual htcc path (ggml + llama libs, no cmake)
bash mars/build_cmake.sh                          # full CMake build (llama-cli/llama-server/llama-bench ...)
```

Full build environment, dependencies and real-machine notes: [AGENTS.md](AGENTS.md).

## 6. Verify

```bash
# run each backend separately (-b is single-valued; chaining is a fake gate)
test-backend-ops -b HPCC0
test-backend-ops -b HPCC1
test-backend-ops -b CPU

# one-click runner (tbo gate + small-model GPU/CPU byte-parity)
bash mars/tests/run_all.sh
```

Test conditions: Mars GPU real card; backend operator gate fully passing; plus
small-model GPU vs CPU greedy byte-identity and llama-server OpenAI e2e +
llama-bench as gates; per-item data in [AGENTS.md](AGENTS.md).

## 7. Run (Demo)

### Install

**Option 1: `.run` self-extracting installer (recommended)** — single file with
all binaries and runtime libs embedded. Host prerequisites: Mars GPU driver
(`/opt/htdriver`) and HPCC SDK (`/opt/hpcc`) installed (installer preflight
checks; guidance only, never auto-installs system components):

```bash
sudo bash llamacpp-mars-v1.2.0.1-hpcc3.10.2.6-x86_64.run   # install (root)
sudo /opt/llamacpp-mars/uninstall.sh                      # uninstall (manifest-driven, zero residue)
```

- Convention directory `/opt/llamacpp-mars`: everything lives there (`bin/`,
  self-contained `lib/`, `env.sh`, `uninstall.sh`, manifest, log, `.installed`);
  nothing written to `/opt/hpcc`, `/opt/htdriver`, `/usr/local`, `~/.bashrc`
- Environment written only to the `/etc/profile.d/llamacpp-mars.sh` marker block
- Refuses to clobber an existing install (uninstall first; `FORCE=1` overrides);
  `PREFIX=` / `PROFILE_D=` overrides allow root-less testing

**Option 2: tar.gz prebuilt + `mars/install.sh`** (nvm-style one-command install):

```bash
git clone https://github.com/mzyuan-metax/llama.cpp-mars.git
cd llama.cpp-mars && bash mars/install.sh   # VERSION=v1.2.0 to pin
```

### Quick start (model service)

`-m` must point at a concrete `.gguf` file inside the model dir (dirs are not
scanned):

```bash
# OpenAI-compatible service
llama-server -m <model-dir>/<Model>-Q4_K_M.gguf -ngl 99 --host 0.0.0.0 --port 8080 -c 4096

# verify service
curl http://127.0.0.1:8080/health
curl http://127.0.0.1:8080/v1/chat/completions -H "Content-Type: application/json" \
  -d '{"messages":[{"role":"user","content":"hello"}],"chat_template_kwargs":{"enable_thinking":false}}'

# interactive inference / benchmark / self-check (tar.gz install provides llama-mars-doctor)
llama-cli -m <model-dir>/<Model>-Q4_K_M.gguf
llama-bench -m <model.gguf>
```

### Multi-GPU deployment (two-card verified)

```bash
# tensor parallel (recommended: compute parallel, pp512 +48% measured; byte-identical to single-GPU)
CUDA_VISIBLE_DEVICES=0,1 llama-server -m <model-dir>/<Model>-Q4_K_M.gguf \
  -ngl 99 --split-mode tensor --host 0.0.0.0 --port 8080 -c 4096

# pipeline parallel (capacity extension; per-request latency unchanged)
CUDA_VISIBLE_DEVICES=0,1 llama-cli -m <model-dir>/<Model>-Q4_K_M.gguf -ngl 99 --split-mode layer

# imbalanced memory split (by free memory ratio)
CUDA_VISIBLE_DEVICES=0,1 llama-server -m <model.gguf> -ngl 99 --split-mode tensor --tensor-split 3,5
```

Note: `--split-mode row` unavailable (use `tensor`, functionally equivalent;
see [mars/ROW_SPLIT_ANALYSIS.md](mars/ROW_SPLIT_ANALYSIS.md)).

### Performance options

**CUDA graphs** (enabled by default):

```bash
GGML_CUDA_DISABLE_GRAPHS=1 llama-server -m <model.gguf> -ngl 99   # disable
GGML_CUDA_GRAPH_DEBUG=1 llama-cli -m <model.gguf> -ngl 99 -v      # debug
```

**MTP speculative decoding** (`--spec-type draft-mtp`, draft length `--draft N`, default 3):

```bash
llama-server -m <model-dir>/<Model>-Q4_K_M.gguf -ngl 99 --host 0.0.0.0 --port 8081 -c 8192 --spec-type draft-mtp
llama-cli    -m <model-dir>/<Model>-Q4_K_M.gguf -ngl 99 --spec-type draft-mtp --draft 3
```

### Parameter quick reference

| Parameter | Meaning |
|---|---|
| `-m <file.gguf>` | model file (concrete .gguf; dirs not scanned) |
| `-ngl 99` | offload all layers to GPU |
| `-c <N>` | context length |
| `--host / --port` | service listen address / port |
| `--split-mode {layer,tensor}` | multi-GPU split (`row` unavailable); `--tensor-split N0,N1` for memory-ratio split |
| `--spec-type draft-mtp` / `--draft N` | MTP speculative decoding / draft length (default 3) |
| `--temp 0` | greedy decoding (parity/repro experiments) |
| `-st` / `--single-turn` | single-shot output (scripted use) |
| `chat_template_kwargs: {"enable_thinking": false}` | disable thinking for thinking models (API request body) |
| `GGML_CUDA_DISABLE_GRAPHS=1` | env: disable CUDA graphs (enabled by default) |
| `GGML_CUDA_ALLREDUCE={nccl,internal}` | env: multi-GPU AllReduce strategy (default nccl→HCCL; internal = host-staged fallback) |

Full parameter table (301 entries): `llama-cli --help` / `llama-server --help`;
unsupported items in [mars/UNSUPPORTED.md](mars/UNSUPPORTED.md).

### Model download and quantization tiers

Use **GGUF** models: models with ready GGUF repos (official `-GGUF` or
unsloth/bartowski quant repos) download directly; safetensors-only models need
`convert_hf_to_gguf.py` + `llama-quantize` (flow in [MODEL-GUIDE.md](MODEL-GUIDE.md)).

| Tier | Size (vs f16) | Quality | Use |
|---|---|---|---|
| F16/BF16 | 100% | lossless | dev/debug, precision parity |
| Q8_0 | ~53% | ≈lossless | ample memory |
| Q6_K | ~41% | near-lossless | high quality |
| **Q4_K_M** | **~30%** | **good (balanced)** | **recommended default** |
| IQ4_XS | ~27% | ≈Q4_K_M | tight memory (imatrix needed) |
| Q3_K_M | ~24% | usable (lossy) | very tight |
| Q2_K / IQ2_XXS | ~22% / ~16% | clearly degraded | last resort |

- **Default: Q4_K_M** (end-to-end verified tier)
- KV cache fixed f16 in current build (FA f16×f16 only); MoE models can stack MTP
- Full reference (194 architecture support, quantization details, conversion
  commands, memory estimates, FAQ): [MODEL-GUIDE.md](MODEL-GUIDE.md)

## 8. Requirements

**Hardware**: Mars GPU (real card; multi-GPU deployment needs 2 cards).

**Software floor**: HTHPCC SDK ≥ 3.10.2.6 (`/opt/hpcc`, `source /etc/profile.d/hpcc.sh`);
Mars GPU driver (`/opt/htdriver`, verify with `ht-smi`). The `.run` installer
preflights both (guidance only).

**Build dependencies** (source build): cmake / ninja (pip venv ok), gcc/g++
(host compiler); full environment in [AGENTS.md](AGENTS.md).

**Runtime dependencies**: bundled with `.run` / tar.gz (`lib/` self-contained);
no system libraries needed.

Dependency file: [mars/DEPS.md](mars/DEPS.md) (C++ project convention).

> C++ project with no Python dependency manifest; build deps are SDK +
> toolchain (system-level), runtime libs bundled — hence no standalone
> dependency installer script (environment setup in AGENTS.md).

## 9. Release

Each version ships as a tag; Releases carry two install forms (x86_64):
**`.run` self-extracting installer** (recommended, convention dir
`/opt/llamacpp-mars`, with uninstaller) and **tar.gz prebuilt** (with
`mars/install.sh` one-command install); see the [Releases](../../releases) page.

License and citation: [LICENSE](LICENSE) (MIT). If useful to your research,
cite the original work (upstream [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp)
citation notes).

## Disclaimer

本仓库代码基于上游开源项目适配修改，仅供研究测试使用。运行产生的任何系统异常、GPU 硬件损坏、数据丢失等风险，均由使用者自行承担，仓库维护者不承担相关责任。使用即表示同意本声明。联系邮箱：labelnet@foxmail.com。

The code in this repository is adapted from upstream open-source projects for research and testing only. Users shall bear all risks including system exceptions, GPU hardware damage, data loss, etc. The maintainers are not liable for any damages. By using this code, you agree to this disclaimer. Contact: labelnet@foxmail.com.
