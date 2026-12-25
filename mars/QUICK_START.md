# QUICK_START — llama.cpp-mars

> 根目录 README「编译/验证/运行」三节只留可复制代码块；详细步骤与注意事项
> 统一在此。环境口径见 [ENV.md](ENV.md)；约束与踩坑见根目录 AGENTS.md
> 「Mars HTHPCC port notes」。

## 1. 构建（两条路径，均真机验证）

### 手工 htcc（无需 cmake）

```bash
source /etc/profile.d/hpcc.sh
bash mars/build.sh          # ggml + ggml-cuda + test-backend-ops
bash mars/build_llama.sh    # llama 库 + 示例工具
```

脚本物化 CMake 生成头（`ggml-version.h` / `llama-version.h`，git 树中不存在）。

### CMake 全量（虚拟 CUDA 工具包 + nvcc shim）

```bash
bash mars/build_cmake.sh    # 产出 llama-cli / llama-server / llama-bench / llama-quantize 等
```

关键 configure 项脚本内固化：`-DGGML_USE_HIP -DGGML_USE_HPCC -DGGML_HIP_NO_VMM`、
FA f16-f16、`-DLLAMA_ALL_WARNINGS=OFF -DCMAKE_CUDA_HOST_COMPILER=/usr/bin/g++`。
**禁止 `CUCC_CMAKE_ENTRY=2`**（mock 模式 .cu 不真编）。

链接要点：`$TKIT/lib64/libcudart.so*` 必须指向 `libruntime_cu.so`（cucc 产物引用
`wcuda*`）；改软链后删旧 `libggml-cuda.so*` 强制重链（ninja 不跟踪软链目标变化）。

## 2. 验证（功能测试闭环）

一键 runner（GPU1 + flock + 逐后端 tbo + 小模型 GPU/CPU 贪心逐字节对拍 + 测毕
ht-smi 复核）：

```bash
bash mars/tests/run_all.sh                          # tbo×3 + e2e（需 LLAMA_E2E_MODEL）
LLAMA_SKIP_E2E=1 bash mars/tests/run_all.sh         # 仅 tbo 门禁
LLAMA_TBO=/path/to/test-backend-ops LLAMA_BIN=/path/to/bindir \
  LLAMA_E2E_MODEL=/path/to/model.gguf bash mars/tests/run_all.sh
```

- 退出码 0 = ALL PASS；报告落盘 /tmp/llama-mars-functional-*.log。
- **门禁口径（重要）**：`test-backend-ops -b` 单值参数（后传覆盖先传），被跳过
  设备计入通过数——连用 `-b` 是假门禁；runner 已逐后端单独跑。
- e2e 对拍过滤 stdout 装饰行（spinner 帧/计时行），stderr 分离；多卡 tensor
  split 尾部近平错 token 分歧为浮点形状效应（良性，长前缀一致即非缺陷）。
- b13494 基线：`-no-cnv` 仅 completion 示例注册——脚本化单轮用 `-st`/`--single-turn`。

## 3. 运行（部署与服务）

```bash
# OpenAI 兼容服务（-m 指向目录内具体 .gguf，不扫描目录）
llama-server -m <model-dir>/<Model>-Q4_K_M.gguf -ngl 99 --host 0.0.0.0 --port 8080 -c 4096
curl http://127.0.0.1:8080/health

# 多卡张量并行（pp512 +48% 实测；AllReduce 经 NCCL→HCCL）
CUDA_VISIBLE_DEVICES=0,1 llama-server -m <model.gguf> -ngl 99 --split-mode tensor -c 4096

# MTP 投机解码（自投机，无需 draft 模型）
llama-cli -m <model.gguf> -ngl 99 --spec-type draft-mtp --draft 3
```

安装形态（.run 自安装包 / tar.gz + install.sh）与量化管线见根 README §7 与
AGENTS.md「Model deployment and quantization」。
