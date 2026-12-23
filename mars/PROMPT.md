# llama.cpp-mars 安装与运行提示词（完整版）

> README「提示词」节入口；本文件为完整版，供 AI agent 与开发者使用：完成环境检测 → 下载源码 → 编译 → 安装 → 运行 Demo。

## 提示词正文

你将在一台真实 Linux 机器上安装并运行 llama.cpp-mars（Mars HTHPCC 移植版）。请按顺序完成，并在每步后报告结果；任一步失败即停止并说明原因：

1. **检测运行环境**：
   - Mars GPU 驱动：`/opt/htdriver` 存在且 `ht-smi` 输出正常；
   - HPCC SDK：`/opt/hpcc` 存在（`source /etc/profile.d/hpcc.sh` 设置 `HPCC_PATH`/`PATH`）；
   - 缺失时给出安装引导（驱动/SDK 为系统级组件，不要自动安装）。
2. **下载源码**：
   ```bash
   git clone https://github.com/mzyuan-metax/llama.cpp-mars.git
   cd llama.cpp-mars
   ```
3. **编译**（二选一）：
   ```bash
   bash mars/build.sh && bash mars/build_llama.sh   # 手工 htcc 路径（ggml + llama 库，无需 cmake）
   bash mars/build_cmake.sh                          # CMake 全量构建（需 cmake/ninja）
   ```
4. **安装**（二选一）：
   ```bash
   sudo bash llamacpp-mars-v1.2.0-hpcc3.10.2.6-x86_64.run   # .run 自安装包（推荐，装入 /opt/llamacpp-mars）
   # 或
   bash mars/install.sh                                      # tar.gz 一键安装（写入 ~/.bashrc）
   ```
5. **运行 Demo**：
   ```bash
   llama-server -m <模型目录>/<Model>-Q4_K_M.gguf -ngl 99 --host 0.0.0.0 --port 8080 -c 4096
   curl http://127.0.0.1:8080/health
   ```

## 注意事项

- `-m` 必须指向模型目录内具体 `.gguf` 文件（传目录不扫描）。
- 多卡：`CUDA_VISIBLE_DEVICES=0,1 llama-server ... --split-mode tensor`（`row` 不可用，用 `tensor` 替代）。
- VMM 默认关闭（b13494 基线 memcpy2D 不兼容；已编译进树，单标志可重开，详见 AGENTS.md）。
- 依赖与版本要求见 [DEPS.md](DEPS.md)；不支持项见 [UNSUPPORTED.md](UNSUPPORTED.md)。
- 卸载：`sudo /opt/llamacpp-mars/uninstall.sh`（清单驱动，零残留）。