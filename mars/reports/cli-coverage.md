# 命令行参数覆盖率清单

> 覆盖类别：命令行参数（仓库规范 §5A）。细节见 [../UNSUPPORTED.md](../UNSUPPORTED.md) 与 [../ROW_SPLIT_ANALYSIS.md](../ROW_SPLIT_ANALYSIS.md)。

## 覆盖率

- **300/301** 长参数支持（common/arg.cpp 共 301 个）

## 支持清单

300 个长参数全部支持，含：多卡 `--tensor-split`、MTP `--spec-type draft-mtp` / `--draft`、graphs 开关（环境变量 `GGML_CUDA_DISABLE_GRAPHS`）、采样/缓存/性能全家族。完整参数表以 `llama-cli --help` / `llama-server --help` 为准。

## 不支持清单（含原因）

| 项 | 不支持原因 |
|---|---|
| `--split-mode row`（值级） | 上游 CUDA 后端未实现 `ggml_backend_split_buffer_type`（仅 SYCL/Hexagon 有），加载模型报 `device does not support split buffers`。**用 `--split-mode tensor` 替代**（功能等价：按行切分 + AllReduce，双卡输出与单卡逐字节一致）。技术说明见 [../ROW_SPLIT_ANALYSIS.md](../ROW_SPLIT_ANALYSIS.md) |

## 复现

参数解析：`llama-cli --help`；实测：以对应参数跑端到端生成（`llama-cli` / `llama-server`）。