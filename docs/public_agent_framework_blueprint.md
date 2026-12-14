# Lovart 复刻版无头多模态设计 Agent 框架设计蓝图（v3.0 终版）

> **最终锁定架构决策（5/5 已确认）**：
> 1. **去画布纯无头（Headless-First）**：砍掉 `tldraw/Excalidraw` 画布与 WASM 同步复杂度，聚焦后端多模态 Agent 内核与万级商品 AI 字段自动化生产（可按需外挂轻量 SKU 审校列表页）。
> 2. **原生 Python 异步状态机（No LangGraph）**：1:1 复刻 Lovart 2.0 `next_agent` 的极简可控内核——约 300 行透明异步引擎 + Pydantic v2 强类型契约 + Temporal 耐久批编排，零黑盒框架包袱。
> 3. **宏观确定性护栏 + 微观受控 ReAct（Macro-Deterministic + Micro-ReAct）**：外层硬编码必经门禁（事实提纯、终检、血缘落盘不可跳过），内层规划/生成/自修正阶段赋予 Agent 在 `max_steps`、`max_auto_corrections=2`、`tool_policy` 沙箱内的自主 ReAct 能力。
> 4. **4 层长短期记忆管理机制**：L1 短期工作记忆（结构化槽位 + 主动上下文压缩防遗忘）、L2 长期语义记忆（四级继承 + 三维偏好）、L3 长期情节记忆（历史成败 Few-Shot 案例检索）、L4 长期程序性记忆（离线自进化 `SKILL.md`）。
> 5. **质量优先（无成本上限）+ 双轨韩语排版 + OpenLux API-First + 可插拔小模型/ComfyUI**：全链路直连已实测验证的 **`OpenLux`（`https://api.openlux.ai`，290 模型）** 前沿多模态模型，同时支持挂载轻量小模型微服务与无状态 ComfyUI 工作流节点。

---

## 1. 无头 Agent 全景架构图

```mermaid
flowchart TD
    subgraph Ingest["1. 数据接入与宏观硬门禁 (Macro-Deterministic)"]
        PACK["韩国 Coupang Product Pack (product.json + images/)"]
        EV["EvidenceExtractor (剥离营销 description + VLM 客观盘点 -> EvidenceFactSheet)"]
        REF["Reference Ledger (固化 ref_what + ref_usage 产品锚点契约)"]
    end

    subgraph Memory["2. 四层长短期记忆系统"]
        L1["L1 短期工作记忆 (结构化状态槽 + Context Compaction 上下文压缩)"]
        L2["L2 长期语义记忆 (Global -> Platform -> Category -> Seller 三维规则)"]
        L3["L3 长期情节记忆 (历史高分正例 Few-Shot + 质检失败避坑负例)"]
        L4["L4 长期程序性记忆 (版本化 SKILL.md + YAML tool_policy 强制沙箱)"]
    end

    subgraph Engine["3. 原生 Python 异步引擎 (Macro-Gate + Bounded Micro-ReAct)"]
        REACT["Bounded ReAct Loop (Thought -> Tool Call -> Observation, max_steps=8)"]
        POLICY["Tool Policy Interceptor (强制白名单 + 必先读 references/prompt-rewrite.md)"]
        DAG["两阶段 shared_anchor 调度器 (有图锁锚点 / 无图先建锚点 -> 并行扇出)"]
    end

    subgraph MediaGW["4. 混合执行网关 (OpenLux API-First + SmallModel + ComfyUI)"]
        OCHAT["OpenLux LLM/VLM (/v1/chat/completions: gemini-3.8-flash / claude-sonnet-5-5 / gpt-5.4)"]
        OIMG["OpenLux 图像 (/v1/images/edits: gpt-image-2.5/2.6-sunburst / nano-banana-2.1 / seedream-5-5)"]
        OVID["OpenLux 视频 (Seedance 2.5 Flash / Wan 3.0 / Kling v4 / Vidu Q3)"]
        VEC["Track A 矢量排版引擎 (BiRefNet Mask 安全框 + Noto Sans KR / Pretendard)"]
        SM["可插拔小模型微服务 (BiRefNet / DINOv2 / OCR / FFmpeg 5帧抽帧)"]
        COMFY["可插拔 ComfyUI 工具池 (layer_separation / relight / watermark_remove)"]
    end

    subgraph Critic["5. 宏观硬终检闭环 (不可跳过)"]
        FG["文字 Fact-Grounding & 韩语纯净度 Verifier (拦截未证实参数 + 中韩混字)"]
        IMGC["图像 VLM+CV Critic (原图 vs 生成图双图比对 + OCR 核字)"]
        VIDC["视频 5 帧时序 Critic (DINOv2 漂移分 + 1x5 Contact Sheet VLM 验收)"]
        FIX["有界自修正 (<=2次: 重写 / 语义改字 / 降运镜重绘; 超限进审校队列)"]
    end

    subgraph Store["6. 资产血缘与耐久批调度"]
        TEMP["Temporal 批处理编排 (万级 SKU 断点续跑/限流)"]
        LIN["Asset Lineage DAG (one_id -> parent_one_ids -> qc_result)"]
        OUT["标准化输出包 (ai_fields.json + ai_images/ + ai_videos/ + lineage.json)"]
    end

    TEMP --> PACK --> EV --> REF --> REACT
    L1 <--> REACT
    L2 -.->|"注入领域与审美偏好"| REACT
    L3 -.->|"召回同类目成败案例"| REACT
    L4 -.->|"按需加载 SKILL.md + 策略"| POLICY
    REACT --> POLICY --> DAG

    DAG --> OCHAT
    DAG --> OIMG
    DAG --> OVID
    DAG --> VEC
    DAG --> SM
    DAG --> COMFY

    OCHAT --> FG
    OIMG --> IMGC
    VEC --> IMGC
    OVID --> VIDC

    FG -->|"未通过"| FIX --> REACT
    IMGC -->|"未通过"| FIX
    VIDC -->|"未通过"| FIX

    FG -->|"通过"| OUT
    IMGC -->|"通过"| OUT
    VIDC -->|"通过"| OUT
    OUT --> LIN
    LIN -.->|"离线聚类 >=3 次"| L4
```

---

## 2. 已实测验证的 OpenLux（`https://api.openlux.ai`）模型与协议路由表

通过实测 `GET https://api.openlux.ai/v1/models`，确认可用 **290 个模型**，与 Lovart 2.0 生产目录几乎 100% 对应：

| 模态 / 角色 | 协议端点（`BASE_URL = https://api.openlux.ai`） | 实测首选模型 ID | 备选容灾链（Fallback Chain） |
|---|---|---|---|
| **主认知大脑 / Planner / 韩语 JSON 生成** | `POST /v1/chat/completions`（OpenAI 兼容） | `gemini-3.8-flash:stable` / `claude-sonnet-5-5` | `gpt-5.4` → `gemini-3.1-pro-preview` |
| **VLM 视觉盘点 / Critic / 语义 OCR** | `POST /v1/chat/completions`（多模态 `image_url`） | `gemini-3.8-flash:stable` / `gpt-5.4` | `claude-sonnet-5-5` → `gemini-3.5-flash` |
| **AI 商品图（I2I / T2I / 语义改字）** | `POST /v1/images/edits` / `/v1/images/generations` | `gpt-image-2.6-sunburst` / `gpt-image-2.5-sunburst` | `gemini-nano-banana-2.1` → `doubao-seedream-5-5-261028` |
| **AI 商品视频（主路由：Seedance）** | `POST /api/v3/contents/generations/tasks`<br>轮询 `GET /api/v3/contents/generations/tasks/{task_id}` | `doubao-seedance-2-5-flash-261115` / `doubao-seedance-2-5-260628` | `doubao-seedance-2-0-fast-260128` |
| **AI 商品视频（备选路由：Wan 3.0 / Kling / Vidu）** | `POST /alibailian/api/v1/services/aigc/video-generation/video-synthesis`<br>轮询 `GET /alibailian/tasks/{task_id}` | `wan3.0-video` / `wan2.6-i2v` | `kling-video-v4` → `viduq3-pro` |

---

## 3. 四层长短期记忆与上下文压缩规范

### 3.1 L1 短期工作记忆（`WorkingMemory` + `ContextCompactor`）
- **结构化状态与消息流解耦**：`EvidenceFactSheet`、`ReferenceLedger`、`ArtifactRegistry`、`CriticFeedbackLog` 永远常驻 pinned 槽位，不随对话截断而丢失。
- **主动上下文压缩**：每次工具调用返回（特别是高体积图像 Base64 或长 JSON）后，压缩器将旧轮次的图像载荷折叠为 `[artifact:one_xxx | 2048x2048 | qc=PASS]` 摘要，同时强制重注入 `forbidden_claims` 与 `missing_fields` 摘要——彻底根治 Lovart 实测中“工具返回后合规记忆回漏”的顽疾。

### 3.2 L2 / L3 / L4 长期记忆存储（SQLite 本地开发 / PostgreSQL+pgvector 生产）
- **L2 语义记忆（`semantic_memories`）**：四级作用域继承（`global → platform:coupang → category:헤어액세서리 → seller:A00423944`），按 `domain_context`、`workflow_preference`、`aesthetic_memory` 三个维度精确召回并支持 `pending/confirmed` 状态治理。
- **L3 情节记忆（`episodic_cases`）**：每次 SKU 终检结束后写入高分正例（Prompt + 参数 + 评分）与失败归因负例；新 SKU 入队时按类目与特征召回 Top-3 正例 + Top-3 避坑负例注入 ReAct 上下文。
- **L4 程序性记忆（`skills/*/SKILL.md`）**：离线自进化器聚类高频人工修正与 Critic 失败模式（`sample_count >= 3`），生成候选 `SKILL.md` Diff，审批后版本化发布。

---

## 4. 宏观确定性 + 微观受控 ReAct 执行契约

```text
[Macro Step 1] IngestProductPack (确定性: 校验 product.json + 主图，忽略营销 description)
       │
[Macro Step 2] BuildEvidenceFactSheet + ReferenceLedger (确定性: VLM 客观视觉盘点 + 缺失字段禁令表)
       │
[Macro Step 3] LoadMemoryAndSkill (确定性: 加载 L2/L3 长期记忆 + 命中品类 SKILL.md + 激活 tool_policy 沙箱)
       │
[Macro Step 4] BoundedReActLoop (微观 ReAct: max_steps=8, max_auto_corrections=2)
       │         ├─ 强制前置规则: 调图/视频前必须先 read_skill_file("references/{image|video}/prompt-rewrite.md")
       │         ├─ 自主规划: 决定 Track A (底图+矢量韩文) / Track B (原生字+OCR改字) / 调 ComfyUI / 建锚点
       │         ├─ 并行执行: 生成韩语结构化文字字段 + AI 商品图 + AI 商品视频
       │         └─ 自主修复: 读取 Critic Observation -> 精准重写 / 语义改字 / 降运镜重绘
       │
[Macro Step 5] MandatoryFinalGate (确定性硬终检: 不可跳过!)
       │         ├─ Fact-Grounding + 韩语纯净度 Verifier (拦截中韩混字与未证实参数)
       │         ├─ 图像 VLM+DINOv2 Critic
       │         └─ 视频 5 帧 Contact Sheet 时序 Critic (静音清洗)
       │
[Macro Step 6] CommitOutputAndLineage (确定性: 落盘 ai_enriched/ + 写入 one_id 血缘 + 沉淀 L3 情节记忆)
```

---

## 5. 无画布精简版 4-Sprint 工程落地计划（总周期缩减至 8 周）

| Sprint | 周期 | 交付目标 | 核心代码模块 |
|---|---|---|---|
| **Sprint 1（本轮立即启动）** | 第 1–2 周 | 原生 Python 异步引擎骨架 + OpenLux 适配器 + 四层记忆底座 + Skill 沙箱 + 韩国 Coupang 真实样本 `pid-6561756988` 端到端跑通（AI 韩语文字字段 + 强防幻觉校验 + 双轨出图 + Lineage） | `runtime/`, `memory/`, `skill_engine/`, `media_gateway/`, `coupang_pack_sdk/`, `vector_layout/`, `skills/` |
| **Sprint 2** | 第 3–4 周 | 全量图像 Critic 自动修图（Track B 语义 OCR 改字 + Track A `BiRefNet` 安全框矢量排版）+ Seedance 2.5 / Wan 3.0 AI 商品视频 + FFmpeg 5 帧时序质检 | `critics/visual_critic.py`, `critics/video_5frame_critic.py`, `small_model_worker/` |
| **Sprint 3** | 第 5–6 周 | Temporal 万级 SKU 耐久批处理 + ComfyUI 动态工作流编译器（`layer_separation` / `relight` / `watermark_remove`）+ 轻量审校列表后台 | `batch_orchestrator/`, `media_gateway/comfyui_compiler.py`, `apps/review-console/` |
| **Sprint 4** | 第 7–8 周 | `pgvector` 情节记忆检索 + Arti 离线 Skill 自进化作业 + 5 大韩国类目 Golden Eval 回归评测集 | `memory/episodic_pgvector.py`, `skill_engine/self_evolve.py`, `evals/` |
