# MODEL-GUIDE — 模型选型与下载指南

本指南说明 llama.cpp-mars 部署时**下载什么模型、选什么量化档位、如何转换**,以及显存估算方法。
简明选型表见 [README「模型下载与量化档位」](README.md#模型下载与量化档位);本文是完整参考。

---

## 1. 格式要求:GGUF(必须)

llama.cpp **只读取 GGUF 格式**的模型文件(safetensors 不能直接加载)。获取 GGUF 有两条路径:

| 路径 | 适用场景 | 说明 |
|---|---|---|
| **直接下载现成 GGUF** | 绝大多数热门模型 | Hugging Face 上多数主流模型有官方或社区量化仓(如模型官方组织的 `-GGUF` 仓库,或 unsloth、bartowski 等量化仓),下载对应量化的 `.gguf` 文件即可,**无需任何转换** |
| **自行转换** | 只有官方 safetensors 权重、无现成 GGUF | 两步:`convert_hf_to_gguf.py`(safetensors → f16 GGUF)→ `llama-quantize`(f16 GGUF → 目标量化档),见 §4 |

> 注意:Ollama registry 的模型包不是本仓的标准获取路线;llama.cpp-mars 面向 HF GGUF 生态。

---

## 2. 量化档位详解

### 2.1 档位总表

体积为相对 f16 的近似比例(bpw = bits per weight);实际体积随模型结构(嵌入层、MoE 路由等)浮动。

| 档位 | 近似 bpw | 相对 f16 体积 | 质量 | 说明 |
|---|---|---|---|---|
| F32 / F16 / BF16 | 32 / 16 / 16 | 200% / 100% / 100% | 无损 | 开发调试、精度对拍基线 |
| Q8_0 | ~8.5 | ~53% | ≈无损 | 显存充裕时的高质量选择 |
| Q6_K | ~6.6 | ~41% | 近无损 | 高质量档 |
| Q5_K_M | ~5.7 | ~36% | 很好 | |
| **Q4_K_M** | **~4.8** | **~30%** | **好(平衡点)** | **部署推荐默认档** |
| Q4_K_S | ~4.6 | ~29% | 好(略低于 M) | S=small,M=medium:混合处理不同敏感度张量 |
| Q4_0 / Q4_1 | ~4.5 / ~4.9 | ~28% / ~31% | 好 | 老式等量量化,无 K-quant 的敏感度混合 |
| IQ4_XS | ~4.25 | ~27% | 接近 Q4_K_M | 需要 imatrix 量化矩阵 |
| IQ4_NL | ~4.5 | ~28% | 接近 Q4_K_M | 非线性网格,需要 imatrix |
| Q3_K_M / Q3_K_S | ~3.9 | ~24% | 可用(有损) | 显存紧张 |
| IQ3_XXS / IQ2_XXS | ~3.4 / ~2.6 | ~21% / ~16% | 明显下降 | 极限压缩 |
| IQ2_XS / IQ2_S / Q2_K | ~3.0 / ~3.4 / ~3.5 | ~19% / ~21% / ~22% | 明显下降 | 兜底档 |
| TQ1_0 / TQ2_0 | ~1.7 / ~2.1 | ~11% / ~13% | 实验性 | 1.58-bit 三值化(特化小模型) |
| MXFP4 / NVFP4 | ~4.25 | ~27% | 好 | 微缩放块格式(新格式) |
| F8_E4M3 | ~8.5 | ~53% | ≈无损 | FP8 |

### 2.2 K-quants 与 I-quants

- **K-quants**(Q2_K…Q6_K、Q4_K_S/M 等):按张量敏感度分组混合位宽,无需额外材料,开箱即用。**Q4_K_M 的 "M" 表示 medium 敏感度混合策略**(另有 S=small 更省、L 仅 Q3/Q5/Q6 有)。
- **I-quants**(IQ 前缀):importance-matrix(imatrix)引导的格点量化,同体积质量更优,但**量化时需要 imatrix 文件**(下载现成档位则无此问题)。

### 2.3 选型建议

| 显存预算 | 推荐 |
|---|---|
| 充裕(模型 ≤ 显存 60%) | Q8_0 或 Q6_K |
| 标准(默认场景) | **Q4_K_M** |
| 紧张 | IQ4_XS(有 imatrix 版)或 Q3_K_M |
| 极限 | Q2_K / IQ2_XXS(质量明显下降,慎用) |

实测锚点(Qwen4-35B-A3B):f16 113 GB → Q4_K_M 33.6 GB(约 1/3.4);Qwen3.5-2B Q4_K_M 约 1.2 GB。

### 2.4 本构建的量化相关边界

- **KV cache 固定 f16**:当前构建的 FlashAttention 仅编译 f16×f16 KV 组合,`--cache-type-k/--cache-type-v` 的量化选项(q4_0/q8_0 等)不可用;需要 KV 量化须追加 FA 量化实例重编。
- 权重量化档位本身不受此限制:各档位 kernel 与后端一体编译,算子测试已覆盖 q4_0/iq4_nl/tq1_0 等;但**端到端验证过的档位为 Q4_K_M**,新档位建议先做小模型 GPU vs CPU 对拍。

---

## 3. 模型架构支持

- 本仓基线包含 **194 个模型架构实现**(`src/models/`),覆盖主流文本模型家族:Qwen 全系(qwen/qwen2/qwen3/qwen3moe/qwen35/qwen35moe/qwen3vl/qwen4exp 等)、DeepSeek(deepseek/v2/v3 系)、GLM(glm4/glm4-moe/glm5-next/glm-dsa 等)、LLaMA 系、Mistral、Cohere、Gemma、Baichuan、Command-R、BLOOM、Falcon、HY、Bailing 等。
- **判断某模型是否支持**:读取模型 GGUF 的 `general.architecture` 字段,对照 `src/models/` 下的实现;上游支持列表亦见 llama.cpp 文档。
- **MTP(投机解码)加速**:以下模型族带 MTP 支持(模型权重含 `blk.*.nextn.*` 张量时可用 `--spec-type draft-mtp` 开启):deepseek2/32/4/41、qwen35/qwen35moe、qwen4exp、glm4/glm4-moe、glm5-next、glm-dsa、mimo2、hy-v3/hy-v4-flash、bailingmoe2/3、cohere2moe、exaone-moe/4、gemma4、dspark 等。实测 Qwen4-35B-A3B 开启后生成提速约 24%。
- **多模态**:mtmd(视觉/音频投影)库已构建;多模态端到端尚未在本移植上验证,使用前请先自测。

---

## 4. 转换流程(无现成 GGUF 时)

```bash
# 第一步:HF safetensors 权重 → f16 GGUF(需 Python 环境 + 本仓 gguf-py)
python convert_hf_to_gguf.py /path/to/hf-model-dir --outtype f16 --outfile model-f16.gguf

# 第二步:f16 GGUF → 目标量化档
llama-quantize model-f16.gguf model-Q4_K_M.gguf Q4_K_M
```

- 参考耗时/体积(Qwen4-35B-A3B,HF 106 GB):f16 转换约 4 分钟(113 GB),Q4_K_M 量化约 2 分钟(33.6 GB);f16 中间文件验证后可删。
- 个别张量回退量化会产生 WARNING,属正常现象。
- 部分新架构的 `config.json` transformers 版本可能不被识别,转换脚本会回退直接读 `config.json`,WARNING 可忽略。
- 需要 imatrix 的 I-quants 档位:先用 `llama-imatrix` 生成矩阵,再 `llama-quantize --imatrix <file>`。

---

## 5. 显存与部署估算

- **单卡 Mars GPU 显存 64 GB**;模型文件体积 + KV cache + 计算缓冲需留余量(建议模型 ≤ 显存 85%)。
- 粗算:Q4_K_M 模型体积 ≈ f16 的 30%;f16 体积 ≈ 参数量 × 2 字节。例:35B 级 Q4_K_M 约 34 GB(单卡可容纳);2B 级约 1.2 GB。
- KV cache 随上下文长度线性增长(f16);长上下文场景按 `--ctx-size` 预估追加。
- 部署:`llama-server -m <具体 .gguf 文件> -ngl 99 ...`(`-ngl 99` 全层 offload 到 GPU;多卡时层自动切分)。`-m` 必须指向具体 `.gguf` 文件,传目录不会被扫描(分片 `model-XXXXX-of-YYYYY.gguf` 除外)。
- 多卡模型(超出单卡显存):llama-server 默认按层切分到多卡;MTP 与 CUDA graphs 均与多卡部署兼容。

---

## 6. 下载来源建议

1. **优先官方 GGUF 仓**:模型官方组织在 HF 发布的 `-GGUF` 仓库(量化档位齐全、与转换脚本同源代码树)。
2. **社区量化仓**:unsloth、bartowski 等(档位丰富,常带 imatrix 版 IQ 档位与 UD 动态量化)。
3. **选文件**:按显存预算对照 §2.3 选档位;默认 Q4_K_M;确认架构在支持列表(§3)。
4. **离线环境**:在联网机下载后传输到目标机(常规文件拷贝,无特殊格式处理);落盘目录自行约定,部署命令指向具体文件即可。

---

## 7. 已验证模型(本仓)

| 模型 | 量化 | 验证内容 |
|---|---|---|
| Qwen3.5-2B | Q4_K_M | 端到端生成、OpenAI 兼容 API、CUDA graphs 对拍(逐字节一致) |
| Qwen4-35B-A3B | Q4_K_M | 端到端生成、OpenAI 兼容 API、MTP 投机解码(+24%)、llama-bench 基线 |

验证口径:后端算子测试(HPCC0/HPCC1/CPU 全过)+ 小模型 GPU vs CPU greedy 逐字节一致 + llama-server OpenAI API 端到端。其他模型/档位按下述流程自测:先 `llama-cli -m <模型> -ngl 99 -p "hello" -n 32` 冒烟,再对拍/压测。

---

## 8. FAQ

**Q:必须转 GGUF 吗?**
A:是——llama.cpp 只读 GGUF。但多数热门模型 HF 上已有现成 GGUF,直接下载即可;只有 safetensors 权重才需要走 §4 转换。

**Q:Q4_K_M 和 Q4_K_S 什么区别?**
A:同为 4-bit K-quant 家族,S(small)更省体积、M(medium)质量略好;拿不准选 M。

**Q:能用 Ollama 拉的模型吗?**
A:不是标准路线。Ollama registry 包带私有元数据层;请使用 HF GGUF 生态(或按 §4 从 safetensors 自建)。

**Q:模型跑出来是乱码/报错怎么办?**
A:依次检查:① 架构是否支持(§3);② 量化档位文件是否完整下载(大文件截断);③ 上下文长度是否超出模型训练长度;④ 用更小模型/更高档位(Q8_0)排除量化敏感性。

**Q:想要更高质量的 4-bit?**
A:找带 imatrix 的 IQ4_XS/IQ4_NL 档(社区量化仓常见),同体积质量优于 Q4_K_M;或直接用 Q5_K_M/Q6_K。