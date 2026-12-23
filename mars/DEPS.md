# 依赖清单（llama.cpp-mars）

> C++ 项目依赖文件（仓库规范 §6A.6）：依赖 + 版本 + 说明。README「Requirements」节为其摘要。
> 上游源码结构不变；本文件为移植新增。**依赖模块版本号保留 SDK 版本**（§5.2 例外③）。
> 精确构建版本与实机环境见 [AGENTS.md](../AGENTS.md)。

## 构建 / 运行环境

| 依赖 | 版本 | 说明 |
|---|---|---|
| HPCC SDK | 3.10.2.6（`/opt/hpcc`，最低 ≥ 3.10.2.6） | `htcc` 编译器 + `cu-bridge` CUDA 兼容层；`source /etc/profile.d/hpcc.sh` |
| Mars GPU 驱动 | 与 SDK 配套（`/opt/htdriver`） | `/dev/htcd` 设备节点；`ht-smi` 验证 |
| cmake / ninja | —（可经 pip venv 安装） | CMake 构建路径（`mars/build_cmake.sh`） |
| gcc / g++ | — | host 编译器（手工 htcc 路径亦需 host 工具链） |

## 运行时库

随 `.run` / tar.gz 包自带（`lib/` 自包含全部共享库：ggml / llama 等），无需单独安装系统库。
`.run` 安装目录 `/opt/llamacpp-mars`（含卸载脚本，零残留；不写 `/opt/hpcc`、`/opt/htdriver`、`~/.bashrc`）。

## 上游 / 兄弟仓库依赖

- 上游：[ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp)（MIT）；引擎基线 b13494；ggml 已 vendor 在 llama.cpp 源码树内（非独立仓库依赖）。
- 不依赖其他 `mzyuan-metax/*-mars` 兄弟仓库（NCCL→HCCL 映射在本仓内经 cu-bridge shim 完成）。

## 精确版本

确切构建版本（含 SDK 版本标识 `llama.cpp1.2.0.1-hpcc3.10.2.6`）见 [AGENTS.md](../AGENTS.md) §1 与 tags；wheel/`.run` 文件名承载版本标识。