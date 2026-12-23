# llama.cpp-mars 安装与运行提示词

> README「提示词」节入口。供 AI agent / 开发者按序执行。

## 提示词

在 Mars HTHPCC 真机环境完成 llama.cpp-mars 的安装与验证。按下列步骤顺序执行，每步报告结果，失败即止：

1. **环境检测**：确认 Mars GPU 驱动（`/opt/htdriver`，`ht-smi` 可验证）与 HPCC SDK（`/opt/hpcc`）在位；缺失则给出引导，不自动安装系统组件。
2. **获取源码**：`git clone https://github.com/mzyuan-metax/llama.cpp-mars.git`
3. **编译**：`bash mars/build.sh && bash mars/build_cmake.sh`（或手工路径 `bash mars/build.sh && bash mars/build_llama.sh`）。
4. **安装**：`sudo bash llamacpp-mars-v1.2.0-hpcc3.10.2.6-x86_64.run`（或 `bash mars/install.sh`）。
5. **验证**：`llama-server -m <模型.gguf> -ngl 99 --host 0.0.0.0 --port 8080`，`curl http://127.0.0.1:8080/health` 确认。

## 约束

- `-m` 指向具体 `.gguf` 文件（不扫描目录）。
- 多卡用 `--split-mode tensor`（`row` 不可用）。
- VMM 默认关闭（b13494 基线 memcpy2D 不兼容；单标志可重开，见 AGENTS.md）。
- 依赖见 [DEPS.md](DEPS.md)；不支持项见 [UNSUPPORTED.md](UNSUPPORTED.md)。
- 卸载：`sudo /opt/llamacpp-mars/uninstall.sh`。