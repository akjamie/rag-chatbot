# Chatbot 图片粘贴与文件附件 E2E 方案（Review 修订版 · Track A 设计输入）

> [!NOTE]
> **范围边界**：本方案是纯粹的 **Chatbot 会话附件**（对齐 ChatGPT / Claude / Cursor 体验），**完全不碰 KB 入库、不写 Qdrant、不做第二套向量库**。
> **SDLC 轨道**：按 `AGENTS.md`，本变更引入新基础设施（MinIO）、改动路由门控、鉴权边界与持久化表结构，属于 **L2 → Track A**（本文件作为 `asdlc new` 的设计输入，验收标准将在 Spec PR 中转为 BDD specs）。

---

## 1. 核心架构（3 个轻量组件）

```mermaid
flowchart LR
    UI["Frontend UI (Paste / Drop / Pick)"] --> Check["Client Check (MIME, <=10MB img / <=20MB doc, Compress + Strip EXIF)"]
    Check -->|"Paste >= 4KB"| Fold["Pasted-Text Chip (pasted-snippet.txt)"]
    Fold --> Check
    Check --> Up["POST /v1/conversations/{id}/attachments"]

    Up --> MinIO["MinIO (S3-compatible, Bucket Lifecycle Backstop)"]
    Up --> PG["PostgreSQL: session_attachments (metadata + extracted_text)"]

    UI --> Stream["POST /chat/stream (+attachment_ids)"]
    Stream --> Gate{"Has active attachments? (request ∪ conversation)"}
    Gate -->|"No"| Legacy["Existing Router (Laya / adaptive_router)"]
    Gate -->|"Yes (default: chat)"| Chat["Direct Multimodal Chat (Skip KB Retrieve)"]
    Gate -->|"Yes + KB/SOP intent"| Hybrid["Existing KB Retrieve + Attachment Context"]

    Chat --> Tool["AttachmentReaderTool (TOC / text / vision)"]
    Hybrid --> Tool
    Tool --> VLM["ChatQwenCompatible (llm.vision_model or main model)"]
    VLM --> Out["Stream SSE + Show Reasoning + Langfuse (metadata only)"]
    Legacy --> Out
```

### 1.1 组件 1：MinIO（S3 兼容对象存储）
- **唯一图片与文件传输链路（B2）**：**所有文件（含图片）一律走 `Upload → MinIO → AttachmentReaderTool → VLM`**，严禁在 `/chat/stream` 请求体里内联 Base64（避免泄入日志与 `langfuse.trace.input`）。
- **保留策略（B4 / Q2，PO 已拍板）**：
  - 由配置项 **`attachments.retention_days`** 控制，默认 **`30` 天**（一个月，可随时调为 `1` 或 `7`，零代码分支）。
  - 会话软删除（`conversations.status = 'deleted'` / `deleted_at`）时联动清理对象与 `extracted_text`；MinIO Bucket Lifecycle Rule 作为 `30` 天兜底（并自动 Abort 未完成的 Multipart Upload）；关闭 Versioning。
- **死会话与历史记录定期清理（新增）**：
  - 通过现有 `APScheduler` 跑每日清理任务（支持 `dry_run` 开关，按批删除避免锁表）：
    1. **孤儿空会话**（上传了附件但始终没发首条消息，`message_count = 0` 且 `updated_at < now() - 24h`）：立即清理空会话 + `session_attachments` + MinIO 对象。
    2. **软删除会话**（`status = 'deleted'` 且 `deleted_at < now() - conversations.purge_grace_days`，默认 `7` 天宽限期）：硬删会话、`messages`（chat histories）、附件行与 MinIO 对象。
    3. **长期不活跃会话**（可配 `conversations.inactive_retention_days`，默认 **`30` 天**与附件保留期对齐，避免“会话还在但附件没了”；关闭则传 `0`）：过期后按同一级联流程清理会话及历史记录（对于仍持续活跃超过 30 天的会话，附件过期仍走 `ATTACHMENT_EXPIRED` 灰显提示）。
- **预览访问（M10）**：不直接向浏览器暴露 MinIO。前端通过 **`GET /v1/conversations/{id}/attachments/{aid}/preview`** 访问，后端重新校验 `get_current_user` 与归属权后流式转发（若未来确需直连，须分离 `S3_INTERNAL_ENDPOINT` 与 `S3_PUBLIC_ENDPOINT` 并配置 CORS）。

### 1.2 组件 2：PostgreSQL 单表 `session_attachments`
- **字段**：`attachment_id`, `tenant_id` (nullable), `user_id`, `conversation_id`, `storage_key`, `filename`, `mime_type`, `size_bytes`, `sha256`, `page_count` (nullable), `unit_count`, `has_images`, `extracted_text` (nullable), `status` (`uploaded | ready | failed`), `error_code` (nullable), `parse_ms` (nullable), `expires_at`, `created_at`。
- **关键约束**：
  - **不存 `expired` 枚举值（B4）**：以 `expires_at` 为唯一权威，读取时惰性判定过期；过期时同步清除 `extracted_text`（或将抽取文本存为同前缀 MinIO 对象由同一 Lifecycle 回收）。
  - **幂等去重（M11）**：同 `conversation_id` + 同 `sha256` 幂等返回已有记录；**严禁跨用户去重**（防存在性探测侧信道）。
  - **Schema 迁移（m7）**：沿用 `conversation/v2_models.py` 的 `ensure_v2_schema` / `metadata.create_all` 模式（缺乏 Alembic 作为既有技术债记录）。
  - **历史回放（B3）**：消息持久化时写入 `messages.metadata.attachments = [{id, filename, mime_type, page_count}]`；回放时 UI 渲染芯片，LLM 历史消息仅注入简短占位符（如 `[attached: q3_report.pdf, 12 pages]`），不塞回全文。

### 1.3 组件 3：内置工具 `AttachmentReaderTool`（不做 Skill）
- 置于 `handler/tools/`，复用 `BaseTool.is_enabled()`（配置 `tools.attachment_reader.enabled: true`）与 `emit_trace`。
- **身份注入安全铁律（M7）**：`user_id`、`tenant_id`、`conversation_id` 只能来自服务端 `user_context`，**严禁作为 LLM 工具参数暴露**。
- **显式工具参数契约（M4）**：
  ```text
  attachment_id : str | None            # 可选；缺省时自动取会话 active set 中最近一个匹配类型附件
  mode          : "text" | "vision"
  pages         : "1-3" | "3"           # 仅 pdf, pptx
  section       : "heading" | "para_range:0-40"   # docx
  sheet         : "Sheet1"              # xlsx
  rows          : "2-200"               # xlsx, csv
  query         : "keyword"             # 任意格式，返回命中 unit 及 ID
  ```
- **按格式读取规则（M4 / Q3）**：
  - 首次仅传 `attachment_id` 时，返回**目录（TOC）**（页数 / 标题路径 / sheet 名 / `has_images`）。
  - **PDF**：`pymupdf`（`page.get_pixmap()`）按需整页渲染为 PNG（`<= 1600px/2048px`）。
  - **`.docx` / `.pptx`**：**不做整页渲染（不引 LibreOffice）**；`vision` 模式改为提取文档内嵌图片（`python-docx` / `python-pptx`）。
  - **硬预算**：单次 `text` 调用上限 `<= 6k tokens`；单轮 `vision` 渲染/读图上限 **3–4 页/张**（另配单会话上限控制成本）。

---

## 2. 行业级限制、服务端复核与依赖

| 类别 | 白名单格式 | 单文件上限 | 合并上限（m4） | 服务端复核 & 处理策略 |
| --- | --- | --- | --- | --- |
| **粘贴长文本** | 纯文本 / 日志 / 代码 | `< 4 KB` 内联；`>= 4 KB` 折成 **pasted-text chip** | 计入文档上限 | React `onPaste` 区分 `clipboardData.items` 的 `image/*` 与 `text/plain` |
| **图片（Vision）** | `png`, `jpeg`, `webp` | 原图 `<= 10 MB` | **单消息 `<= 4` 张图片 且 `<= 5` 个文档，总计 `<= 25 MB`** | 客户端缩放（`<= 1600px`，报错截图 `<= 2048px`）+ 去 EXIF；**服务端 `Pillow` 复核**（`Image.MAX_IMAGE_PIXELS <= 25 MP` 防解压炸弹、强制剥离 EXIF、超长边重编码） |
| **文本 / 日志 / 代码** | `.txt`, `.md`, `.log`, `.json`, `.yaml/.yml`, `.xml`, `.csv`, `.py`, `.java`, `.js/.ts`, `.sql` | `<= 256 KB` | 同上 | Magic/UTF-8 校验；单轮直注预算 `<= 24k tokens`（超出截首尾及 `[ERROR]`/Exception 栈） |
| **多模态文档** | `.pdf`, `.docx`, `.pptx`, `.xlsx` | `<= 20 MB`（建议 `<= 50` 页，服务端硬上限 `<= 200` 页） | 同上 | 加密 PDF 返回 `PARSE_ENCRYPTED`；`pymupdf` 禁 JS；通过 `AttachmentReaderTool` 按需读取 |

### 新增依赖（M3 / Q3，均须 pin 版本）
- `boto3`（S3 / MinIO 协议）
- `Pillow`（**仅限** `AttachmentStorage` 入库校验/去 EXIF/防解压炸弹；工具与 LLM 路径不调用）
- `python-docx`、`python-pptx`、`openpyxl`（read-only 模式）
- Magic-number 校验：手写 ~40 行白名单文件头表（无额外依赖）
- 环境变量写入 `.env.example`：`S3_INTERNAL_ENDPOINT`、`S3_PUBLIC_ENDPOINT`（可选）、`S3_BUCKET`、`S3_ACCESS_KEY`、`S3_SECRET_KEY`、`FEATURES_ATTACHMENTS_ENABLED`、`ATTACHMENTS_RETENTION_DAYS`（默认 `30`）、`CONVERSATIONS_PURGE_GRACE_DAYS`（默认 `7`）、`CONVERSATIONS_INACTIVE_RETENTION_DAYS`（默认 `30`，与附件保留期对齐；`0` 为不自动清理）

---

## 3. 模型适配与 Attachment-Aware Router

### 3.1 `ChatQwenCompatible` 多模态改造（B1，必做）
- 现状核实：`utils/qwen_chat.py:69` 调 `extract_text_content(msg)`，会**静默丢弃** `image_url` block。
- 改造：当 `HumanMessage.content` 为含 `image_url` 的 list 时，输出 OpenAI 兼容 content parts（`{"type": "image_url", "image_url": {"url": "data:image/png;base64,..."}}`）；纯文本消息输出与现网**逐字节一致**。
- **配置与探针（Q1）**：
  - `config/app.yaml` 新增可选 **`llm.vision_model`**；未配置时回退默认主模型（`qwen3.8-flash`）。
  - 仅在 **`features.attachments_enabled=true`** 时，启动执行一次探针：**通过 `ChatQwenCompatible`** 发送 32×32 PNG + text `HumanMessage`；探针失败则**自动禁用 attachments 功能 + 打 ERROR 日志 + `/health` 暴露降级状态，绝不退出主进程**。

### 3.2 Router 规则（B3 / M5）
- **Active Set**：`resolved_ids = request.attachment_ids ∪ {会话内 status='ready' 且未过期的附件}`。提供前端 chip 移除（detach）语义。
- **分流逻辑**：
  1. `resolved_ids` 为空 → **100% 沿用现有 router**（零回归）。
  2. 非空（默认）→ 跳过空文本/Greeting 误判，直接走 **多模态对话（跳过 KB `document_retriever`）**。
  3. 非空且命中 **KB/SOP 意图**（复用 `LayaSystem1Router` 标签，或 `adaptive_router.py` 正则关键词 `SOP|规范|流程|制度|policy|knowledge base|内部文档`）→ 不额外调 LLM 抽关键词，直接把“用户问题 + 附件 TOC/前 N 字符摘要”交给现有 `document_retriever`（已启用 query rewriting）。
- **独立 Perf 待办（m1）**：此前观察到的 `document_retriever` 耗时 31s 另建性能工单排查，不作为路由设计输入。

---

## 4. 安全、可观测性与 Langfuse

- **安全（M6 / M7）**：
  - 鉴权硬校验：`attachment.user_id == user.user_id AND attachment.conversation_id == conversation.id AND conversation.user_id == user.user_id`；`tenant_id` 非空时追加校验。
  - 总开关：`features.attachments_enabled`（回滚开关，关闭即退回纯文本行为）。
  - Prompt Injection：所有附件文本、**Tool 输出及图片 OCR 文本**在喂给 LLM 前剥离/转义 `</attached_file>`，包裹于 `<attached_file name="...">...</attached_file>` 并声明其仅作数据参考。
  - Filename：净化控制字符与 `../`，`Content-Disposition` 使用 `filename*=UTF-8''...`。
  - 明确边界：ClamAV 病毒扫描不在 v1 范围内，列为后续安全增强项。
- **`Show Reasoning`（M8）**：
  - `status_for_trace_frame` 中为 `attachment_reader` 增加 `{"step": "reading_attachment", "label": "Reading attachment..."}`，**置于 `"retriever" in node` 判断之前**。
  - 明确说明：`debug/trace` 在后端受 **`user.role == "admin"`** 门控；普通用户是否可见需另行 PO 决策。
  - `turn_metadata.trace_summary` 增加 `attachment_count`、`attachment_types`、`pages_read`。
- **Langfuse 不变量（M9）**：
  - `AttachmentReaderTool` 通过白名单 `_trace_summary()` 输出 trace（仅允许 `attachment_id`, `filename`, `mime_type`, `mode`, `pages`, `chars_returned`, `image_count`, `parse_ms`）。
  - **强制单测断言**：所有 emitted trace/span 帧中不得出现 `data:image` 或 `base64,`。
- **配额与指标（M11）**：
  - 复用 Redis 做上传接口限流；配置每用户每日上传次数/字节上限、每会话附件数上限。
  - 指标：`attachment_upload_rejected_total{reason}`、`attachment_parse_duration_ms`、`attachment_vision_pages_per_turn`、`attachment_expired_hits_total`。

---

## 5. API 契约与错误码（M1 / M2 / m8）

对齐现有 `api/conversations_v1_routes.py`（`prefix="/v1"`，`conversation` 即 `session`）：

- `POST /v1/conversations/{conversation_id}/attachments`（multipart）：
  - 若 `conversation_id` 不存在，自动创建会话（或按约定返回 `404`）。
  - 落盘 MinIO + 写 PG（`uploaded`）+ 内联解析（预算 **`<= 5s`**）；超时转后台线程，返回 `201 { attachment_id, status: "uploaded" | "ready", filename, mime_type, size_bytes, page_count, unit_count, expires_at }`。
- `GET /v1/conversations/{conversation_id}/attachments/{attachment_id}`：查询元数据与解析状态（前端轮询至 `ready | failed`，就绪前禁用 Send）。
- `GET /v1/conversations/{conversation_id}/attachments/{attachment_id}/preview`：鉴权后流式转发对象内容（M10）。
- `DELETE /v1/conversations/{conversation_id}/attachments/{attachment_id}`：删除对象与 DB 行。
- `POST /chat/stream`：`QueryRequest` 增加 `attachment_ids: list[str] = []`。

统一错误格式 `{ "error_message": "...", "error_code": "..." }`：
`ATTACHMENT_TOO_LARGE`、`ATTACHMENT_UNSUPPORTED_TYPE`、`ATTACHMENT_NOT_READY`（409）、`ATTACHMENT_EXPIRED`、`ATTACHMENT_FORBIDDEN`（403）、`ATTACHMENT_QUOTA_EXCEEDED`（429）、`PARSE_TIMEOUT`、`PARSE_CORRUPT`、`PARSE_ENCRYPTED`。

---

## 6. 非功能需求（NFR）、测试计划与回滚（m5–m7）

- **NFR**：10 MB 上传 p95 `<= 1s`；50 页 PDF 解析 p95 `<= 5s`；attachment gate 首字额外开销 `<= 50ms`；vision turn 目标延迟 `<= 1.5×` 纯文本 turn。
- **测试计划**：
  - **Unit**：`ChatQwenCompatible._build_payload` 保留图片块（B1）、magic-number 头表、NULL `tenant_id` ACL、LLM 传入身份参数被忽略、`</attached_file>` 转义、trace 帧不含 `data:image`/`base64,`（M9）、`status_for_trace_frame` 映射顺序（M8）。
  - **Integration**：MinIO（`testcontainers` 或 `moto`）+ PG（现有 `tests/conftest.py` 模式）。
  - **E2E**：粘贴截图 → 回答正确引用画面；50 页 PDF 问“第 3 页图表”→ 仅对第 3 页触发 vision；第 2 轮不传 `attachment_ids` 追问 → 仍路由至 `AttachmentReaderTool`（B3）；过期附件 → `ATTACHMENT_EXPIRED` 灰显提示（B4）。
- **回滚**：关闭 `features.attachments_enabled` 即可秒级退回现网纯文本链路。

---

## 7. 实施阶段

| 阶段 | 内容 |
| --- | --- |
| **Phase 0（已完成）** | 修复 `ExecutionTracePanel.jsx` Header 计数（使用折叠后的可见逻辑步骤数，解决 `9 steps` → `5 steps`） |
| **Phase 1（Track A Spec + 核心底座）** | `ChatQwenCompatible` 多模态改造 + 启动探针 + MinIO 容器 & `boto3` 存储 + `Pillow` 入库复核 + `session_attachments` 表 + `/v1/conversations/{id}/attachments` 四端点 + `Attachment-Aware Router` |
| **Phase 2（工具 + 前端交互 + E2E）** | `AttachmentReaderTool`（TOC / 按页 text / PDF render / DOCX·PPTX 内嵌图）+ 前端粘贴压缩、pasted-text chip、历史回放与过期态 + 全量测试 & E2E 验收 |
