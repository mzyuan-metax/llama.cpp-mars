# 算子覆盖率清单（GGML ops）

> 覆盖类别：算子（仓库规范 §5A）。覆盖率总结同步至 README「功能」节；不支持项与已知行为细节见 [../UNSUPPORTED.md](../UNSUPPORTED.md)。

## 覆盖率

- **HPCC0：23742/23742**（全数通过）
- **HPCC1：23742/23742**（全数通过）
- CPU 基线：28017/28017
- 端到端佐证：小模型 GPU vs CPU greedy 输出逐字节一致（推理路径算子语义正确）

## 支持清单

全部 GGML 算子（23742 个测试用例）。完整清单以 `test-backend-ops --list-ops` 输出为准（上游 GGML 算子集，本移植无删减）。

## 不支持清单（含原因）

| 项 | 不支持原因 |
|---|---|
| FlashAttention 非 f16×f16 的 KV 组合（q8_0 / q4_0 / bf16 / fp8 等） | 构建只实例化 `GGML_CUDA_FA_QUANTS=f16-f16`；需要时改 `mars/build_cmake.sh` 追加宏并重编 fattn 实例 |
| token_embd（q6_K）GPU 驻留 | HPCC_Host 缓冲限制，该张量回退 CPU（性能影响小，功能正常） |

## 复现

```bash
test-backend-ops -b HPCC0   # 逐后端单独跑（-b 为单值参数）
test-backend-ops -b HPCC1
test-backend-ops -b CPU
```