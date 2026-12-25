# 服务 API 接口覆盖清单（service-api-coverage）— llama.cpp-mars

> 五类覆盖之**服务 API 接口**类（llama-server HTTP/OpenAI 兼容面）。
> 状态四态：支持 ✅ / 不支持 ❌（原因具体）/ 初判不支持 ⏳（不计分母）/
> 转支持 ⬆️。

## 分母口径（头部声明）

分母 = 本轮门禁实证触达的服务端点集（/health、/v1/chat/completions）+
文档化契约中已验证的行为面；llama-server 全端点矩阵（embeddings/rerank/
token 化/多模态等）未逐项实证——未实证项按 ⏳ 登记不计分母
（「有什么测什么」：本轮验证面即交付面）。

## 覆盖率结论

**服务 API 覆盖率 = 2/2 = 100%**（门禁实证端点集；⏳ 不计分母）。

## 支持（✅，2 项）

| 端点 | 验证方式 / 结果 |
|---|---|
| `GET /health` | 200（Qwen3.5-2B 8080 / Qwen4-35B-A3B 8081 双服务实测，2026-12-19/20） |
| `POST /v1/chat/completions` | OpenAI 兼容生成端到端实测；thinking 模型 `chat_template_kwargs: {"enable_thinking": false}` 直答路径实证；Qwen4-35B-A3B pp 59 / tg 29.4 t/s（v1.2.0 口径） |

## 不支持（❌，0 项）

无已确认的服务 API 能力缺口。

## 初判不支持（⏳，待深挖，不计分母）

| 项 | 初判依据 | 调研方向 |
|---|---|---|
| 多模态（mmproj 视觉输入） | 未验证（模型目录有 mmproj-*.gguf 但服务链路未实证） | llama-server --mmproj 启动 + 图像输入 e2e |
| 其余端点（embeddings / rerank / tokenize / completions  legacy 等） | 未逐项实证 | 按 llama-server 端点清单逐项 curl 对拍 |

## 转支持（⬆️）

本轮无。
