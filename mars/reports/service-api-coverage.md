# 服务 API 接口覆盖率清单（llama-server）

> 覆盖类别：服务 API 接口（仓库规范 §5A）。细节见 [../UNSUPPORTED.md](../UNSUPPORTED.md)。

## 覆盖率

- OpenAI 兼容端点：**全支持**（上游代码零改动）

## 支持清单

`/v1/chat/completions`、`/v1/completions`、`/v1/embeddings`、`/tokenize`、`/v1/models`、`/health` 等。真卡端到端验证：`/health` 200 + `/v1/chat/completions` 生成正常（Qwen3.5-2B / Qwen4-35B-A3B）。reasoning/thinking 控制支持（`chat_template_kwargs: {"enable_thinking": false}`，thinking 模型默认输出在 `reasoning_content`）。

## 不支持清单（含原因）

| 项 | 不支持原因 |
|---|---|
| 多模态（mmproj 视觉输入） | 模型目录含 mmproj 文件，但视觉路径未在 Mars 上测试过——按「未验证」对待，不承诺支持 |

## 复现

```bash
llama-server -m <模型.gguf> -ngl 99 --host 0.0.0.0 --port 8080
curl http://127.0.0.1:8080/health
curl http://127.0.0.1:8080/v1/chat/completions -H "Content-Type: application/json" \
  -d '{"messages":[{"role":"user","content":"hello"}],"chat_template_kwargs":{"enable_thinking":false}}'
```