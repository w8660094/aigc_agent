# 电商 AIGC 设计 Agent 架构深度调研与韩国电商 AI 字段生成框架设计指南

> **调研基准时间**：2026-12-07 ｜ **证据分级标准**：全文所有技术论断严格标注 **`[实测抓包]`**（Chrome DevTools 生产网络包/DOM/截图）、**`[源码白盒]`**（5 个已克隆 GitHub 仓库精确源码与行号）、**`[业界调研]`**（公开工程架构资料）与 **`[架构推断]`**（基于证据的系统反推）。

---

## 1. 执行摘要与实测实验账单

### 1.1 核心结论速览
1. **Lovart 2.0（`next_agent` + Arti）不是"套壳大模型画图"，而是「双执行平面 + 强 Harness 护栏 + 渐进式 Skill 沙箱 + 血缘画布」的工业级多模态编排系统** `[实测抓包]`：
   - **Agent 编排平面（`/v1/canda/*`）**：内置 262K 上下文预算、强制先读 `references/{image|video}/prompt-rewrite.md`、`curate_references` 绑定参考图使用契约、两阶段 `shared_anchor` DAG（无源图先建锚点再并行 I2I）、每轮最多 5 路并行媒体调用、每轮最多 2 次 VLM Critic 自动修图预算。
   - **画布直连生成器平面（`POST /v1/generator/tasks`）**：跳过 Agent 推理，直接由前端 WASM 签名（`x-client-signature`）调用底层引擎——包括 **ComfyUI 工作流**（`lovart/layer-separation` 拆图层，仅 5 积分）与 **VLM 语义 OCR + Nano Banana Pro**（`改文字` 14 积分、`快捷编辑` 14~20 积分），并叠加 **潮汐动态定价**（高峰 `1.4x` / 低谷 `0.5x`）。
2. **用韩国 Coupang 真实商品数据包（`pid-6561756988` / `엑스비지 무광 집게핀 4종 세트`）实测 Lovart 端到端产出 AI 商品图 + AI 商品视频 + AI 文字字段，既验证了高质量上限，也精准暴露了交互式设计 Agent 应用于"万级 SKU 批量 AI 字段生产"的 4 大硬伤** `[实测抓包]`：
   - **合规提示词回漏**：Agent 在首轮思考中自检并删去了未证实的 `"가벼운 착용감"` / `"안정적으로 고정"`，但在工具返回后的最终 JSON 输出中，这两句未核实宣传语再次悄悄回漏，且 `missing_data_guard_notes` 混入了中文错别字 `"原标题의"`。
   - **视频验收存在"只看封面"盲区**：Agent 自身 CoT 明确坦白 *"关于验收：我只能看到封面图，无法验证完整运动"*——批量无人值守生产绝不能只靠封面帧验收。
   - **强交互画布无法直接承接高吞吐批处理**：Lovart 的 `ask_human` 确认卡与 `tldraw` 客户端落盘模型适合单品精修，不适合直接跑数千 SKU 的异步流水线。
   - **缺少硬 Schema 与证据溯源约束**：仅靠自然语言提示词无法保证 JSON 字段 100% 满足数据库入库约束与零幻觉审计。
3. **目标架构定型：采用「Temporal（耐久批编排）+ LangGraph（单 SKU 认知状态机）+ ComfyUI/多模型网关（视觉执行层）+ 多层确定性/VLM 质检门禁 + 按需人工画布审校」的双模架构**，吸收 Lovart 的 `shared_anchor`、Reference Ledger、`tool_policy` Skill 沙箱与 `one_id` 血缘追踪，规避开源项目（`Loomic` / `Jaaz`）已暴露的源码缺陷。

### 1.2 实测积分账单与证据资产索引 `[实测抓包]`

严格执行 **≤ 2,000 积分预算红线**，全量 6 项线上探针实测累计仅消耗 **`254` 积分**（占预算 **12.7%**，余额 `9,352 → 9,098`，未触碰任何高消耗门限，且未改动用户任何已有项目）：

| 探针编号 | 实测项目 / 场景 | 触发能力与底层路由模型 | 积分消耗 | 核心抓取证据文件 |
|---|---|---|---:|---|
| 0. 零积分侦察 | 既有项目 `2xwci2vi0su8` + Skills Plaza + Arti 记忆 | `tldrawSnapshot`、67 模型目录、自进化 Skill 原始 `SKILL.md`、潮汐定价配置 | **0** | [raw_skill_shopee_vn.network-response](file:///Users/zhangxiaowei/.gemini/antigravity/scratch/lovart-research/captures/raw_skill_shopee_vn.network-response), [skills_plaza_feed_recall.network-response](file:///Users/zhangxiaowei/.gemini/antigravity/scratch/lovart-research/captures/skills_plaza_feed_recall.network-response), [pricing_timeVariantConfig.network-response](file:///Users/zhangxiaowei/.gemini/antigravity/scratch/lovart-research/captures/pricing_timeVariantConfig.network-response) |
| 1. 电商成套规划 | 新项目 `2y6l8vkafu2o`（YUZU LAB 抹茶气泡饮 3 图） | Stage1 T2I 锚点（15）+ Stage2 3×I2I 并行（17×3），`GPT Image Sunburst` | **66** | [probe1_result.png](file:///Users/zhangxiaowei/.gemini/antigravity/scratch/lovart-research/captures/probe1_result.png) |
| 2A. 快捷编辑 | `2y6l8vkafu2o` Touch Edit（柚子叶→鲜切青柚） | SSE `/v1/agent/image_suggestions` + `vertex/anon-bob`（高峰 `14×1.4=20`） | **20** | [probe2_touchedit_mode.png](file:///Users/zhangxiaowei/.gemini/antigravity/scratch/lovart-research/captures/probe2_touchedit_mode.png) |
| 2B. 拆分图层 | `2y6l8vkafu2o` Edit Elements 自动分层 | ComfyUI `lovart/layer-separation`（node 300 `easy showAnything`） | **5** | [layer_separation_result.network-response](file:///Users/zhangxiaowei/.gemini/antigravity/scratch/lovart-research/captures/layer_separation_result.network-response), [probe2_split_done.png](file:///Users/zhangxiaowei/.gemini/antigravity/scratch/lovart-research/captures/probe2_split_done.png) |
| 2C. 改文字 | `2y6l8vkafu2o` 标题改字（一口回甘→清爽回甘） | VLM 语义 OCR `/v1/context/vision/ocr` + `vertex/anon-bob`（平峰 `14`） | **14** | [probe2c_vision_ocr.network-response](file:///Users/zhangxiaowei/.gemini/antigravity/scratch/lovart-research/captures/probe2c_vision_ocr.network-response), [probe2c_text_edit_task.network-response](file:///Users/zhangxiaowei/.gemini/antigravity/scratch/lovart-research/captures/probe2c_text_edit_task.network-response) |
| 3. 韩国 Coupang 实战 Turn 1 | 新项目 `2y70h8mssidc`（`pid-6561756988` 哑光抓夹 4 件套） | `curate_references` + `skill_file` + 2×I2I 并行（17×2）+ JSON 文字字段 | **34** | [korean_coupang_chat_history.network-response](file:///Users/zhangxiaowei/.gemini/antigravity/scratch/lovart-research/captures/korean_coupang_chat_history.network-response), [korean_coupang_ref_frame.network-response](file:///Users/zhangxiaowei/.gemini/antigravity/scratch/lovart-research/captures/korean_coupang_ref_frame.network-response) |
| 4. 韩国 Coupang 实战 Turn 2 | `2y70h8mssidc` 基于梳妆台场景图生成 5s 1:1 短视频 | `references/video/prompt-rewrite.md` + `Seedance 2.5 Flash`（720p/960×960） | **115** | [korean_coupang_lineage_turn2.network-response](file:///Users/zhangxiaowei/.gemini/antigravity/scratch/lovart-research/captures/korean_coupang_lineage_turn2.network-response), [korean_coupang_turn2_done.png](file:///Users/zhangxiaowei/.gemini/antigravity/scratch/lovart-research/captures/korean_coupang_turn2_done.png) |
| **合计** | **全量探针完成** | **初始 `9,352` → 剩余 `9,098`（余量 `1,746` 积分）** | **254** | 全部原始包归档于 [captures/](file:///Users/zhangxiaowei/.gemini/antigravity/scratch/lovart-research/captures/) |

---

## 2. Lovart 2.0（`next_agent` + Arti）完整实现架构反推

### 2.1 系统全景架构图

```mermaid
flowchart TD
    subgraph Client["前端画布与安全层 (Next.js + tldraw + WASM)"]
        UI["ChatCanvas UI / 悬浮工具栏"]
        TLD["tldrawSnapshot 画布引擎 (26bd3a5bd74c3c92.wasm)"]
        SIG["WASM 请求签名器 (signature_wasm_bg.wasm -> x-client-signature)"]
    end

    subgraph Edge["边缘网关与计费风控层"]
        CF["Cloudflare CDN"]
        KONG["Kong Enterprise 3.10 + Envoy (OpenTelemetry traceparent)"]
        CASH["Agent Cashier (并发槽位 take/slot + 潮汐定价 peak 1.4x / offPeak 0.5x)"]
    end

    subgraph AgentPlane["控制平面 A: next_agent 认知编排 (/v1/canda/*)"]
        LOOP["Adaptive Reasoning Agent Loop (262K ctx / 209K budget)"]
        MEM["Arti 2.0 三维记忆 + 离线自进化 Skill 引擎"]
        SKILL["Skill Runtime (YAML frontmatter + tool_policy 强制沙箱)"]
        REF["Reference Ledger (/v1/ref_frame: ref_what + ref_usage)"]
        HARNESS["Harness 护栏 (5并行上限 / VLM Critic / 2次自动修正上限)"]
    end

    subgraph DirectPlane["控制平面 B: 画布直连生成 (/v1/generator/tasks)"]
        SUG["SSE 垂直领域建议引擎 (/v1/agent/image_suggestions)"]
        OCR["VLM 语义位置 OCR (/v1/context/vision/ocr)"]
        TASK["异步生成器调度器 + 轮询网关"]
    end

    subgraph MediaBackends["多模型与工作流执行层 (67 Catalog Tools + 内部 ComfyUI)"]
        IMG["图像路由: GPT Image Sunburst / Nano Banana Pro / Seedream / Flux"]
        VID["视频路由: Seedance 2.5 Flash / Kling 4.0 / Wan 3.0 / Vidu Q2"]
        COMFY["ComfyUI 私有工作流 (lovart/layer-separation 拆图层等)"]
        AUDIT["合规内容审核 (audit_process_uuid)"]
    end

    subgraph Storage["持久化与血缘资产层"]
        PROJ["SHAKKERDATA:// gzip+base64 画布快照 + 乐观锁 version"]
        LIN["血缘 DAG (/v1/canvas/lineage/flush: one_id -> parent/ancestor)"]
        OSS["对象存储 (a.lovart.ai/artifacts/{user,agent,generator}/)"]
    end

    UI --> TLD
    UI --> SIG
    SIG --> CF --> KONG
    KONG --> CASH
    KONG --> LOOP
    KONG --> DirectPlane

    LOOP <--> MEM
    LOOP <--> SKILL
    LOOP <--> REF
    LOOP --> HARNESS
    HARNESS --> IMG
    HARNESS --> VID

    SUG --> TASK
    OCR --> TASK
    TASK --> IMG
    TASK --> COMFY

    IMG --> AUDIT --> OSS
    VID --> AUDIT --> OSS
    COMFY --> OSS

    OSS --> TLD
    TLD --> PROJ
    TLD --> LIN
```

### 2.2 关键子系统逐层拆解

#### 1) 双执行平面设计：Agent 编排 vs 画布直连 `[实测抓包]`
Lovart 并非把所有编辑都塞进大模型对话里，而是做了极其清晰的**延迟与成本分层**：
- **Agent 编排平面（`/v1/canda/*`）**：用于需要规划、跨图一致性、多模态推理的复杂任务（如“生成整套电商主图+场景图+视频”）。主 Agent 名为 `next_agent`，服务端持久化线程状态（`/v1/canda/thread/status`）与完整轨迹（`/v1/canda/chat-history`），并把生成的资产异步写入 `/v1/canda/artifacts/consume` 与 `/v1/canvas/events`。
- **画布直连平面（`POST /v1/generator/tasks`）**：用于单图高频微调（快捷编辑、变清晰、去背景、拆分图层、改文字），完全绕过主 Agent 循环，直接由前端构造参数提交异步任务并轮询 `GET /v1/generator/tasks?task_id=...`。我们在 Probe 2A/2B/2C 中完整实证了三种直连范式：
  1. **快捷编辑（Touch Edit）**：先调 SSE `/v1/agent/image_suggestions` 做两层视觉意图分类（例如识别为 `Food / Drink` 并动态吐出贴图定制建议），再直调 `vertex/anon-bob`（即 Google Nano Banana Pro）。
  2. **拆分图层（Edit Elements，仅 5 积分）**：实测 `lovart/layer-separation` 响应中携带 `metadata: {node_id: "300", node_name: "easy showAnything"}`（`ComfyUI-Easy-Use` 节点），**直接实证其底层为私有 ComfyUI 工作流**！一次调用返回三类结构化产出：干净修复底图 `bg_image`、带 `bbox` 的 Alpha 透明前景 `fg_image` 列表、以及结构化文字图层 `text_render_data`（含 `text`, `font_size_px`, `font_family: "sourcehansans"`, `color_css`, `x/y/w/h`），前端在 tldraw 上直接渲染为可二次编辑的矢量文字 Frame（见下方实测截图）。
  3. **改文字（Edit Text，平峰 14 积分）**：极具巧思的轻量方案——先调 `POST /v1/context/vision/ocr`，由 **VLM 语义 OCR** 返回文字及其自然语言空间描述（例如 `{"text": "0糖冷萃·一口回甘", "position_description": "top-left, line 1"}`），而非易出错的像素坐标框；用户修改后，前端拼出固定 Diff Prompt 模板提交给 `vertex/anon-bob`：
     ```text
     Based on this image,
     change text 0糖冷萃·一口回甘 to 0糖冷萃·清爽回甘, Position: top-left, line 1.
     Requirements:
     - Keep the original font style, color, size, and any effects (shadow, outline, etc.)
     - If new text is longer/shorter, scale to fit the original text area
     - Do not modify any other part of the image
     ```

![拆分图层（ComfyUI lovart/layer-separation）在 tldraw 画布上还原为可编辑 Frame 的实测效果](/Users/zhangxiaowei/.gemini/antigravity/brain/758fa5c7-43d7-4fa1-b6be-904dad4c193f/probe2_split_done.png)

#### 2) Agent 认知循环、强制规则与 Harness 护栏 `[实测抓包]`
从两个项目（`2xwci2vi0su8` 67 条消息、`2y70h8mssidc` 20 条消息）的完整服务端 CoT 轨迹中，我们还原出 Lovart 2.0 `next_agent` 的核心运行机制：
- **自适应思考与 Token 预算**：2.0 界面移除手动 Fast/Thinking 切换；底层配置 `contextWindowSize: 262,144`、`budgetTokens: 209,715`，仅系统提示词 + 记忆 + Skill 索引的基线开销就占约 `51,365 tokens`（24.5%）。
- **工具调用表面与硬顺序约束**：
  - `Skill`：按需加载技能并注入 `policy_snapshot`；
  - `skill_file`：调用任何图像或视频生成前，**强制必须先读取** `references/image/prompt-rewrite.md` 或 `references/video/prompt-rewrite.md`，且**禁止与 `generate_media_v2` 放在同一批并行请求中**（`GEN-MEDIA-ROUTING` 规则）；
  - `curate_references`：用户上传参考图后，强制建立 **Reference Ledger**（`/v1/ref_frame`），为每张图固化 `ref_what`（视觉客观描述）与 `ref_usage`（约束用法，如“必须作为产品外观唯一锚点，严禁增删数量”），且显式声明“用户当前指令优先级高于 Ledger 缓存”，支持纠偏重跑；
  - `ask_human`：结构化澄清卡片（单次最多 3 组选项 + 自由输入），支持用户通过显式指令（如“无需提问确认直接生成”）覆盖已确认记忆；
  - `generate_media_v2` / `edit_media_v2`：统一多模态入口，通过 `task_type`（`generate_image` / `generate_video`）、`tool_hint`、`routed_model`、`reference_image_urls` / `start_frame_image_url`、`correction_of_tool_call_id` 驱动后端 67 个模型目录。
- **两阶段 `shared_anchor` DAG**：当任务包含多张共享同一主体的交付图但用户未提供真实商品图时（如 Probe 1 YUZU LAB），Planner 强制拆成两阶段：**Stage 1 先文生图产出 1 张标准白底产品锚点（15 积分）→ Stage 2 并行图生图全部引用该锚点 URL（17 积分/张）**，杜绝跨图产品变脸。
- **确定性 Harness 护栏**：
  - **并发上限**：单轮最多执行 **5 个并行媒体工具调用**，超出部分被 Harness 截断并在下一轮续发（`2xwci2vi0su8` 9 图请求实证为 5+4 分两轮）。
  - **VLM Critic + 有界自动重试**：每张图像生成后触发视觉质检；若文字错别字/产品形变，通过 `edit_media_v2(correction_of_tool_call_id=...)` 自动修复，但每轮硬性限制 **最多 2 次自动修正（`remaining_auto_corrections`）**，耗尽即停止并向用户如实报告缺陷，防止死循环烧积分。

#### 3) 原始 Skill 结构与权限沙箱机制 `[实测抓包]`
针对用户重点关注的原始 Skill 获取，我们实测了个人自进化 Skill 与官方 Skills Plaza 两类资产：
- **个人自进化 Skill（已完整抓取原始 `SKILL.md`）**：通过 `POST /api/canva/asset/skill/get` 抓到 `Shopee越南站电商产品图生成`（[raw_skill_shopee_vn.network-response](file:///Users/zhangxiaowei/.gemini/antigravity/scratch/lovart-research/captures/raw_skill_shopee_vn.network-response)），其内部为 **编译态版本化包**（含 `manifestHash`/`sourceHash`/`compiledHash`/`filesHash` 与 `sha256` 校验），解码 `SKILL.md` 原文包含标准 6 段式结构 + **强制工具白名单沙箱**：
  ```yaml
  ---
  name: "shopee-vn-product-image-generation-1792628101-7aa5accce1ba4e0cb36c468425f801f8"
  title: "Shopee越南站电商产品图生成"
  namespace: "user-generated"
  extended:
    template: "为Shopee越南站生成{产品名称}的电商图包：参考图{参考图}，主图{主图数量}张..."
    tool_policy:
      allowed_tools: ["skill_file", "write_skill", "ask_human"]
      enforcement: "enforce"
      mode: "restrict"
      version: 1
  ---
  # 正文六大固定结构（attributes.self_evolve.content_labels 定义）：
  ## 适用场景 / ## 步骤 / ## 决策规则 / ## 默认设置 (<!-- skill:defaults -->) / ## 执行时确认 / ## 交付标准
  ```
  其 `attributes.self_evolve` 元数据清晰揭示了 **Arti 2.0 技能自进化机制**：离线定时任务（`scheduled_job`）扫描用户历史项目，在捕获到 `sample_count: 3` 个重复模式项目（`2pd7yuxtyuio`、`2qqxt0d0pp8g`、`2qrbznls1o1s`）后自动归纳蒸馏出个人 `SKILL.md`。
- **官方 PGC 行业 Skill（服务端保护机制）**：抓取 Skills Plaza 全量 20 条召回结果（含 `Amazon Product Listing Images`、`Ecommerce Promotional Branding`、`Product TVC Advertisement`），实证所有官方 `namespace: "industry"`（`type: "pgc"`）及社区公开 `ugc` 技能均设置 **`showMarkdown: false`**，前端仅返回 `skillId`（`industry/amazon-product-listing-images/<versionId>`）、`linkUrl`（`lovart://skill/...`）、多语言 `i18n_title/description`、`bestFor` 标签与案例展示，原始 Prompt/Markdown 全程留在服务端由 `Skill` 工具按需注入，防止核心商业 Prompt 被爬取。

#### 4) 画布存储、血缘图与商业化网关 `[实测抓包]` `[源码白盒]`
- **画布与血缘分离**：画布本体采用 `tldrawSnapshot` 经 gzip+base64 打包为 `SHAKKERDATA://` 串存入 `saveProject`（带 `version` 乐观锁与 `canvasAccessTicket` JWT）；资产血缘独立上报至 `POST /v1/canvas/lineage/flush`，每个元素分配全局 `one_id`（如 `one_8e469770b8b04c98bafe75b88d04fbc1`），记录 `operation_id`、`action_id`、`parent_one_ids`、`ancestor_one_ids` 与 `step`。
- **潮汐动态定价与并发槽位**：`/api/canva/agent-cashier/pricing/timeVariantConfig` 明确配置 `peakRate: 1.4`（UTC 07:00–09:00 = 北京时间 15:00–17:00）与 `offPeakRate: 0.5`（UTC 14:00–19:00 = 北京时间 22:00–03:00），并在任务期间持续心跳调用 `agent-cashier/task/take/slot` 维持并发槽位租约。
- **67 模型目录（`lovart_live_catalog.json`）**：47 个图像工具（GPT Image 占 28 个，按 effort 拆成独立 tool ID；Nano Banana 4 个；Seedream 3 个；Flux/Ideogram/Luma/MiniMax/Qwen 各 2 个）+ 20 个视频工具（Kling 6、Seedance 5、Wan 3、MiniMax/Hailuo 3、MAGI-2/Gemini Omni/Vidu 各 1），其中视频 **85% 为付费高阶模型**，图像 **97.9% 为普惠模型**。

---

## 3. 韩国 Coupang 真实商品端到端实测与轨迹剖析 `[实测抓包]`

### 3.1 真实输入数据画像（`korea-ecommerce-product-pack-v1`）
通过读取飞书文档《Coupang公开商品采集数据使用说明》并提取真实商品 `pid-6561756988`（[coupang_pid_6561756988_product.network-response](file:///Users/zhangxiaowei/.gemini/antigravity/scratch/lovart-research/captures/coupang_pid_6561756988_product.network-response)），韩国采集数据的真实工程特征非常典型：
- **核心可用事实**：韩文标题 `엑스비지 무광 집게핀 4종 세트`、三级类目 `패션잡화 > 시계/쥬얼리 > 헤어액세서리 > 머리핀/머리끈`、结构化属性 `{색상계열: 블랙계열, 소재: 플라스틱, 계절: 봄}`、选中规格 `{색상: 블랙}`、韩元价格 `{original: 19800, sale: 6800, final: 5800, discount_percent: 70.0}`、评价 `{average: 4.4, count: 960}`、火箭配送 `ROCKET_MERCHANT`、以及 1 张 1600×1600 实拍主图（4 款不同造型哑光黑塑料抓夹）。
- **高频数据残缺（真实痛点）**：`coverage.status = "partial"`、`detail_images_found = false`、`missing_fields = ["brand", "model", "seller_sku"]`，且 `description` 仅为 Coupang 页面拼接的 SEO 营销话术——**严禁把 `description` 当商品事实源，必须优先消费 `title + attributes + selected_options + price + 本地主图`**。

### 3.2 Lovart 实战轨迹全还原（项目 `2y70h8mssidc`）

```mermaid
sequenceDiagram
    autonumber
    actor User as 采集数据包 (pid-6561756988 + 实拍图)
    participant Agent as Lovart next_agent (depth=0)
    participant Ref as Reference Ledger (/v1/ref_frame)
    participant Skill as Skill Runtime (skill_file)
    participant ImgGen as GPT Image Sunburst (I2I)
    participant VidGen as Seedance 2.5 Flash (I2V)
    participant Lin as Lineage & Cashier

    User->>Agent: Turn 1: 上传 1600x1600 原图 + product.json 事实 + 要求 JSON 文字字段 + 2 张韩系商品图
    par 并行前置准备 (4.2s)
        Agent->>Ref: curate_references() 锁定 4 款抓夹造型/齿纹/哑光黑唯一锚点
        Agent->>Skill: skill_file("references/image/prompt-rewrite.md")
    end
    Note over Agent: 思考 37s: 组装中韩双语 Prompt + 草案自检去除未证实卖点
    par 并行图像生成 (41.5s, 17x2=34 积分)
        Agent->>ImgGen: generate_media_v2 (主图: 韩系米白棚拍 + 韩文卖点标)
        Agent->>ImgGen: generate_media_v2 (场景图: 大理石梳妆台晨光无字图)
    end
    ImgGen-->>Agent: 返回 2048x2048 ×2 + VLM 验收通过
    Agent->>Lin: artifacts/consume + lineage/flush (2个 one_id)
    Agent-->>User: 输出 JSON 文字字段 + 2 张高一致性韩系 AI 商品图

    User->>Agent: Turn 2: 基于第 2 张梳妆台图生成 5s 720p 轻量展示视频
    Agent->>Skill: skill_file("references/video/prompt-rewrite.md") (14.4s)
    Note over Agent: 思考 24s: 决定仅用 start_frame_image_url，不混传 ref_urls 以保稳定
    Agent->>VidGen: generate_media_v2 (task_type=generate_video, 5s, 720p, 1:1)
    Note over VidGen,Lin: 异步渲染 86s + 并发槽位心跳 take/slot + audit_process_uuid 审核
    VidGen-->>Agent: 返回 960x960 MP4 + cover_url 封面帧 (结算扣 115 积分)
    Agent->>Lin: lineage/flush (video one_id)
    Agent-->>User: 输出 ai_video_field JSON + 坦承仅能看封面、需人工验证逐帧形变
```

| 实测交付物 | 实测视觉结果与关键观测 |
|---|---|
| **Turn 1：韩系 AI 商品主图 + 梳妆台场景图**（34 积分） | ![Turn 1 韩国 Coupang 哑光抓夹 4 件套 AI 商品图与结构化字段输出](/Users/zhangxiaowei/.gemini/antigravity/brain/758fa5c7-43d7-4fa1-b6be-904dad4c193f/korean_coupang_turn1_done.png) |
| **Turn 2：5 秒 1:1 梳妆台展示 AI 商品视频**（115 积分） | ![Turn 2 Seedance 2.5 Flash 5 秒展示视频与 Agent 验收说明](/Users/zhangxiaowei/.gemini/antigravity/brain/758fa5c7-43d7-4fa1-b6be-904dad4c193f/korean_coupang_turn2_done.png) |

### 3.3 实测暴露的 4 大关键架构盲区（自建框架必须根治！）
1. **Prompt 软护栏存在"工具调用后合规回漏" `[实测抓包]`**：
   - 在 Turn 1 `uid=45_45` / `uid=45_57` 推理中，模型明确意识到 `product.json` 没写重量和抓力，主动把 `"가벼운 착용감"`（轻盈佩戴感）和 `"안정적으로 고정"`（稳固固定）改掉；但在两张图生成返回、进入最终回复阶段（`uid=46_24`）时，`"가벼운 플라스틱 소재"` 与 `"가볍고 착 감기는 고정력"` **重新出现在最终 JSON 中**，且韩文 `missing_data_guard_notes` 里混入了中文错字 `"原标题의"`。
   - **架构启示**：文字字段的事实防幻觉与语言纯净度校验，**绝对不能依赖大模型的"自觉"**，必须由独立的确定性 Schema 校验器 + Fact-Grounding Verifier 强制拦截并重写！
2. **视频验收存在"只看封面帧"盲区 `[实测抓包]`**：
   - Turn 2 轨迹 `uid=48_8` 实证：Lovart 后端仅把 `cover_url`（单张首帧）返回给 VLM，Agent 根本看不到第 2~5 秒抓夹齿纹是否融化、数量是否变成 5 个。
   - **架构启示**：批量生产 AI 商品视频必须前置 **FFmpeg 均匀抽帧（5 帧 Contact Sheet）+ DINOv2 首尾帧主体余弦漂移检测 + 多帧 VLM 时序质检**。
3. **默认音频策略与电商静默交付错配 `[实测抓包]`**：
   - Lovart 系统规则要求“用户未提音频时留空 `sound`，默认生成带音轨视频”，导致电商主图视频可能附带不可控环境杂音。自建平台应按渠道 Skill 默认显式传 `audio=false`（或接入独立 TTS/BGM 混音轨）。
4. **单 SKU 交互耗时与吞吐瓶颈 `[实测抓包]`**：
   - 单次交互式运行耗时约 2.5 分钟（含 2 图 + 1 视频 + 多轮 CoT），总费用 149 积分（且受高峰 `1.4x` 溢价影响）。面对数千上万条 Coupang 采集 SKU，必须将**文字字段生成、图像批次生成、视频按需/分层生成**解耦为异步 DAG 流水线，而非单线程对话 Agent。

---

## 4. 开源白盒拆解与业界生产方案横评对比

### 4.1 开源项目白盒拆解 + 业界方案对比矩阵

| 维度 | **Lovart 2.0** `[实测抓包]` | **Loomic** (`fancyboi999`) `[源码白盒]` | **Jaaz** (`11cafe`) `[源码白盒]` | **Open-AI-Design-Agent** `[源码白盒]` | **业界生产标杆**（Amazon Creative Studio / PicCopilot / Photoroom / Temporal+LangGraph+ComfyUI） `[业界调研]` |
|---|---|---|---|---|---|
| **编排范式** | 自研 `next_agent` + 双执行平面（Agent vs 直连） | `deepagents` (`createDeepAgent`) + LangGraph + Fastify WS | LangGraph Swarm（Planner + Image/Video Agent） | Next.js 单体代理（直接调 MuAPI 模板） | **Brain & Muscle 分层**：Temporal/Step Functions 管万级 SKU 耐久批编排 + LangGraph 管单 SKU 认知闭环 |
| **画布引擎** | `tldraw` + WASM + `SHAKKERDATA://` + 乐观锁 `version` | Excalidraw JSONB（**缺陷：无乐观锁**，高并发写覆盖） | Excalidraw（独立画布锁，与会话锁分离） | Konva.js 双向同步 + 前端 DAG 连线血缘 | 无头（Headless）资产湖（S3/OSS）为主 + 审校端轻量画布（按需人工接管） |
| **异步队列与长任务** | 内部任务网关 + `agent-cashier/task/take/slot` 槽位租约 | Supabase PGMQ + WS Event Buffer（**缺陷：PGMQ 丢弃 `placementX/Y`**） | Python `asyncio` 内存任务（重启丢失） | 客户端轮询 MuAPI | Temporal Durable Execution / SQS + 无状态 GPU Worker（ComfyUI/推理集群） |
| **Skill / 模板机制** | 编译态 `SKILL.md` + `tool_policy` 沙箱 + 离线自进化 | 工作区目录渐进式加载（`skills/*/SKILL.md`）+ 本地 Python 沙箱 | 动态 ComfyUI JSON 节点编译为 LangChain Tool | 静态前端工具表单 | 类目化 Prompt/Workflow 模板库 + RAG 检索同类爆款视觉构图 |
| **多模态质检闭环** | 图像 VLM Critic（上限 2 次自动修正）；**视频仅看封面** | **严重 Bug**：`screenshot_canvas` 仅返回 URL 字符串，未回传图像帧，VLM 闭环失效 | 无自动视觉 Critic（仅有 `_fix_chat_history` 修复残缺工具消息） | 无自动质检 | **4 层门禁**：Tier1 CV 掩码 IoU/主体 SSIM → Tier2 VLM 忠实度与文字 OCR → Tier3 CLIP/DINOv2 跨 SKU 风格一致 → Tier4 抽样人工审核 |
| **本地精细编辑** | ComfyUI 拆图层 + VLM 语义 OCR 改字 + Touch Edit | Canvas 元素增删改 + Python Pillow/ReportLab 排版 | 画布局部重绘 + ComfyUI 工作流节点 | MuAPI 去背/扩图/局部重绘 | Photoroom API 去背/光影重打 + ComfyUI ControlNet/Inpaint 确定性换背景 |
| **适用性评分（韩国批量 AI 字段场景）** | 创意上限极高，但闭源且不适合万级无头批处理 | 适合做“交互审校端”底座，**但需先修复 4 个源码 Bug** | 动态 ComfyUI 工具编译极有参考价值，生产可靠性弱 | 仅适合快速原型或聚合代理参考 | **最契合批量 AI 字段生产**，结合 Lovart 认知/质检设计即可达成最优解 |

### 4.2 开源白盒源码"避坑清单"（工程落地必查） `[源码白盒]`
在借鉴开源项目代码时，必须规避以下已实证的真实源码缺陷：
1. **不要照搬 `Loomic` 的 `screenshot-canvas.ts:61-91`**：文档声称支持多模态回看，但代码仅返回纯文本 JSON（`{screenshotUrl}`），导致大模型根本“看不见”自己画的图。必须以真正的 Multimodal Image Content Block（Base64/URL image part）送入 VLM。
2. **不要照搬 `Loomic` 的 `sub-agents.ts:1-15`**：`createVideoSubAgent()` 漏传了 `submitVideoJob` 闭包，会绕过 PGMQ 队列、积分扣减与画布写入；子 Agent 必须共享统一的 **Job Dispatcher & Billing Interceptor**。
3. **修复 `Loomic` 的并发写与坐标丢失**：PGMQ 异步回写必须携带完整的 `layout/placement` 坐标与资产血缘，并对数据库 JSONB 写入增加 `version` 乐观锁（如 Lovart 的 `saveProject`）。
4. **借鉴 `Jaaz` 的 `_fix_chat_history` 与 ComfyUI 动态工具编译**（[notes_ecosystem_whitebox.md](file:///Users/zhangxiaowei/.gemini/antigravity/scratch/lovart-research/notes_ecosystem_whitebox.md)）：长任务中断后重放消息历史时，必须清洗悬空的 `tool_call` 以避免 LLM API 报 400；ComfyUI 工作流可注册为参数化 Tool 供 Agent 调用（复刻 Lovart 拆图层/精修工作流）。
5. **警惕 `Open-AI-Design-Agent` 的审核静默回退**：内容安全拦截不能静默返回空白或占位图，必须效仿 Lovart Skill 规则（第 12 条）——自动改写合规描述重试，超限后进入人工审校队列（DLQ）。

---

## 5. 面向韩国电商商品（`korea-ecommerce-product-pack-v1`）的 AI 字段生成框架设计

### 5.1 核心设计哲学：双模融合（Headless 批处理为主 + Canvas 审校为辅）
针对你们“采集韩国 Coupang 商品数据 → 生成 AI 商品图 / AI 商品视频 / AI 商品摘要等文字字段”的真实业务，系统不能做成纯聊天画布，也不能做成死板无脑的脚本，而应采用 **「三层分离 + 双模式运行」** 架构：
- **模式 A：Headless 批量 AI 字段生产流水线（承接 95%+ SKU）**：输入 `korea-ecommerce-product-pack-v1` 数据包，无人工干预自动产出 `ai_fields.json` + `ai_images/` + `ai_videos/` + `audit_report.json`，按置信度自动入库或打标进人工队列。
- **模式 B：Interactive Review Canvas 交互精修台（承接 Top 5% 爆款 & 质检失败 SKU）**：复用 Lovart 双平面思路，支持运营人员对不合格单品进行 `改文字`（VLM OCR + 局部重绘）、`拆分图层`（ComfyUI 分层编辑）或对话式微调，并将人工修正沉淀为品类 Skill 规则。

### 5.2 系统目标架构图

```mermaid
flowchart TD
    subgraph Ingest["1. 数据接入与事实提纯层 (Deterministic Intake)"]
        PACK["Coupang Product Pack (product.json + images/)"]
        GATE["数据完备性门禁 (Coverage Gate: partial/missing_fields)"]
        FACT["EvidenceFactSheet 事实表 (剥离营销 description + VLM 视觉客观盘点)"]
    end

    subgraph Orchestrator["2. 耐久批编排与单 SKU 认知层 (Brain & Muscle)"]
        TEMP["Temporal Batch Orchestrator (万级 SKU 分片 / 限流 / 断点续跑 / 成本熔断)"]
        GRAPH["LangGraph SKU Enrichment Agent (品类 Skill 路由 + 渐进式参考加载)"]
        SKILLS["韩国电商 Skill 仓库 (Fashion/Accessory/Beauty SKILL.md + tool_policy)"]
    end

    subgraph Generators["3. 三模态并行生成与模型路由层"]
        TXT["分支 A: AI 文字字段引擎 (Structured Output JSON + 韩语/中文双语)"]
        IMG["分支 B: AI 商品图引擎 (Reference Ledger 锚定 + 主图/场景/卖点图并行)"]
        VID["分支 C: AI 商品视频引擎 (基于质检通过的 AI 场景图 I2V 5s 无声轻量视频)"]
        GW["多模型统一网关 (Flux/NanoBanana/GPT-Image + Seedance/Wan/Kling + ComfyUI)"]
    end

    subgraph Critic["4. 确定性 + 多模态联合质检门禁 (Zero-Hallucination & Visual QA)"]
        FG["文字 Fact-Grounding Verifier (正则/NLI 拦截未证实数值、功能宣称、混语言)"]
        CV["视觉 Tier-1 CV Gate (前景掩码 IoU + 产品主体结构相似度 + 文字 OCR 校验)"]
        VLMQ["视觉 Tier-2 VLM Critic (图像畸变检测 + 视频 5 帧 Contact Sheet 时序稳定性)"]
        RETRY["有界自修正引擎 (最多 2 次局部 edit/重绘; 超限转人工队列)"]
    end

    subgraph Output["5. 血缘资产库与交互审校层"]
        OUT["标准输出包 (ai_fields.json + ai_images/ + ai_videos/ + lineage.json)"]
        CANVAS["按需交互精修画布 (tldraw/Excalidraw + 语义改字 + ComfyUI 拆图层)"]
        PIM["下游商品库 / 独立站 / 跨境 ERP 同步"]
    end

    PACK --> GATE --> FACT --> TEMP --> GRAPH
    SKILLS -.-> GRAPH
    GRAPH --> TXT
    GRAPH --> IMG
    IMG --> CV --> VLMQ
    VLMQ -->|"主图/场景图通过"| VID
    TXT --> FG
    VID --> VLMQ
    IMG --> GW
    VID --> GW

    FG -->|"未通过 (<=2次)"| RETRY --> TXT
    VLMQ -->|"未通过 (<=2次)"| RETRY --> IMG
    FG -->|"通过"| OUT
    VLMQ -->|"通过"| OUT
    RETRY -->|"超限/低置信度"| CANVAS
    CANVAS --> OUT --> PIM
```

### 5.3 核心数据契约设计（强类型 Schema，杜绝自由文本漂移）

#### 1) 事实提纯中间层：`EvidenceFactSheet`（防幻觉的唯一真相源）
```json
{
  "schema_version": "kr-ecom-evidence-v1",
  "product_key": "coupang:6561756988:14692301164",
  "verified_facts": {
    "title_raw": "엑스비지 무광 집게핀 4종 세트",
    "category_leaf": "헤어액세서리 > 머리핀/머리끈",
    "attributes": {"색상계열": "블랙계열", "소재": "플라스틱", "계절": "봄"},
    "selected_options": {"색상": "블랙"},
    "price_snapshot": {"currency": "KRW", "original": 19800, "final": 5800, "discount_percent": 70.0},
    "social_proof_snapshot": {"rating": 4.4, "review_count": 960}
  },
  "visual_inventory": {
    "anchor_image_id": "img_0000",
    "item_count": 4,
    "detected_shapes": ["scalloped_claw", "hollow_rectangle_claw", "crescent_arch_claw", "loop_slim_claw"],
    "surface_finish": "matte_black",
    "has_visible_logo": false
  },
  "forbidden_claims": {
    "missing_fields": ["brand", "model", "seller_sku", "dimensions_cm", "weight_g", "origin_country"],
    "banned_inferences": ["重量/轻便程度", "夹持力度/防滑性能", "具体材质细分如ABS/亚克力", "四季通用", "品牌中文音译"],
    "volatile_fields_excluded_from_media": ["price", "discount_percent", "rating", "review_count"]
  }
}
```
> **关键工程规则**：
> - `description` 字段默认不进入 `verified_facts`（遵循飞书采集文档警告，防止 Coupang 模板话术污染）。
> - `brand` 在 `missing_fields` 中时，标题中的 `엑스비지` 仅作为原样词元保留，禁止在卖点中构造品牌故事或编造英文/中文品牌译名。
> - `volatile_fields_excluded_from_media` 严禁烧录进图片和视频画面中（价格和评分随采集时间变化，应由前端商品页动态叠加）。

#### 2) 最终输出包契约：`AIFieldsOutput` + `LineageRecord`
每个商品目录生成标准化 AI 衍生子目录（与原始 `korea-ecommerce-product-pack-v1` 并存，不覆盖原数据）：
```text
pid-6561756988/
├── product.json                 # 原始采集包（只读）
├── images/                      # 原始采集图（只读）
└── ai_enriched/
    ├── evidence_fact_sheet.json # 事实提纯表 + 视觉盘点
    ├── ai_fields.json           # 结构化文字字段 + 媒体索引 + 置信度与合规审计
    ├── lineage.json             # 全链路血缘 DAG (one_id, parent_ids, model, prompt_hash, cost_usd)
    ├── ai_images/
    │   ├── hero_clean_1x1.webp          # 韩系极简精修主图（可选无字底图 + 矢量叠加韩文标）
    │   └── lifestyle_scene_1x1.webp     # 韩系生活场景种草图（纯图无字）
    └── ai_videos/
        ├── showcase_5s_720p_muted.mp4   # 5s 轻量无声展示视频（基于质检通过的场景图 I2V）
        └── qc_contact_sheet_5frames.jpg # 5 帧时序质检拼接图
```

### 5.4 核心模块关键工程设计

#### 1) 图像文字分层策略：能矢量叠加，绝不硬赌生图写字
在韩国电商场景中，韩文 Hangul 字符组合复杂且价格/促销文案常变：
- **默认生产流（推荐）**：AI 模型专注生成**无字高清产品精修底图 + 预留安全留白区（Negative Space）**，然后由确定性排版引擎（HTML/Playwright 或 Pillow/Skia + 思源黑体韩文 `Noto Sans KR` / `Pretendard`）叠加韩文卖点标题与角标。**收益**：韩文零错字、零重新生图即可一键切换中/韩/日/英多语言站！
- **高阶精修流（借鉴 Lovart）**：对需要艺术字/透视融合的爆款主图，允许模型原生写字，并通过 **VLM 语义 OCR 校对 + Diff Prompt 局部 `改文字`** 兜底。

#### 2) 视频多帧时序质检（填补 Lovart 封面验收盲区）
```mermaid
flowchart LR
    V["I2V 生成 5s MP4"] --> FF["FFmpeg 抽 5 帧 (0s/1.25s/2.5s/3.75s/5.0s)"]
    FF --> DINO["DINOv2 主体特征余弦相似度 (Frame_t vs Frame_0)"]
    FF --> SHEET["拼合 1x5 Contact Sheet"]
    DINO -->|"min_sim < 0.82 直接熔断"| REJ["降幅度重绘 (微动/静帧光影版)"]
    SHEET --> VLM["VLM 时序质检 (检查数量增减/齿纹融化/漂移/伪影)"]
    VLM -->|"Pass"| PASS["剥离杂音轨 (FFmpeg -an) -> 交付入库"]
    VLM -->|"Fail (<=1次重试)"| REJ
```

#### 3) 渐进式韩国电商 Skill 体系（吸收 Lovart `SKILL.md` + `tool_policy`）
按 Coupang 一级/二级类目建立模块化 Skill 包，而非单一巨型 System Prompt：
- `skills/kr-ecom-core/SKILL.md`：通用韩国电商防幻觉、韩语敬语规范（`해요체`/`합쇼체`）、价格/评分禁止入图规则；
- `skills/kr-hair-accessories/SKILL.md`（发饰/饰品类）：严格数量计数锁定（4 件套不可变 3/5 件）、哑光/金属反光质感保持、梳妆台/织物托盘布景库；
- `skills/kr-beauty-skincare/SKILL.md`（美妆护肤类）：瓶身原有韩文印刷零涂改、严禁医疗功效宣称（韩国食药处 MFDS 合规词黑名单）；
- `skills/kr-fashion-apparel/SKILL.md`（服饰箱包类）：版型褶皱一致、可选虚拟试穿（VTON）工作流路由。
- 每个 Skill 在 YAML frontmatter 中声明 `tool_policy`（允许调用的模型与预算上限）与 `output_schema_ref`，由运行时引擎硬执行。

#### 4) 多模型路由、分级成本控制与单 SKU 成本测算 `[架构推断]`
为避免万级 SKU 费用失控，采用 **SKU 价值分层路由（Tiered Generation Policy）**：

| SKU 分层 | 触发条件（基于 `product.json`） | 产出 AI 字段组合 | 路由模型选型 | 预计单 SKU API 成本（美元） |
|---|---|---|---|---:|
| **Tier C（长尾/冷启动 SKU）** | 全部采集入库商品（100%） | AI 文字字段 JSON + 1 张白底/米白精修主图 | Gemini 2.5 Flash / GPT-4o-mini + Flux Kontext / Nano Banana 2 Lite / Seedream 5 | **\$0.03 – \$0.06** |
| **Tier B（潜力/高评 SKU）** | 评分 ≥ 4.2 且评论 ≥ 100（如 `pid-6561756988`） | AI 文字字段 + 2~3 张图（主图+场景图+卖点图） | 同上 + GPT Image / Nano Banana Pro（错峰批量队列） | **\$0.12 – \$0.20** |
| **Tier A（爆款/重点投放 SKU）** | Top 10% 选品或运营手动勾选 | 全套文字 + 3~5 张图 + 1 条 5s 720p 无声展示视频 | 叠加 Seedance 2.5 Flash / Wan 2.6 / Vidu Q2（优先低价 I2V + 5 帧质检） | **\$0.35 – \$0.65** |

> **成本优化杠杆**：借鉴 Lovart `timeVariantConfig` 潮汐机制，对非实时批量任务默认走各云厂商 **Batch API（50% 折扣）** 与夜间低峰队列，可再压降 35%~50% 推理成本。

---

## 6. 分阶段工程实现计划（MVP → V1 → V2）

### 阶段 1：MVP（第 1–3 周）— 跑通韩国 Coupang 无头 AI 字段核心流水线
- **目标**：输入 `korea-ecommerce-product-pack-v1` 文件夹（先跑 100~500 个多类目 Coupang 真实 SKU），端到端自动产出高合规的 **AI 文字字段 + 2 张 AI 商品图**，零幻觉漏出率 < 1%。
- **核心交付项**：
  1. **Intake & Evidence Extractor**：解析 `product.json`，自动识别 `coverage.status` 与 `missing_fields`，过滤营销 `description`，调 VLM 生成 `evidence_fact_sheet.json`（含视觉物品数量、外观特征）。
  2. **Structured Copy Pipeline + Fact-Grounding Verifier**：基于 Pydantic/Zod 强类型 Structured Output 生成 `ai_title_ko/zh`、`ai_summary_ko`、`ai_selling_points_ko`、`ai_video_script_15s_ko`；接入独立校验器（语言纯度正则 + `forbidden_claims` 拦截 + 数值溯源检查），拦截则携带具体报错原因重写（上限 2 次）。
  3. **Image Generation + 2-Tier Visual QA**：实现 Reference Ledger 绑定 + 并行 I2I 图像生成（优先“无字精修底图 + Playwright/Skia 韩文矢量排版”，备选原生写字）；接入 CV 前景一致性检查 + VLM 视觉 Critic（必须传真实图像张量，上限 2 次自动修正）。
  4. **单机/轻量队列与血缘日志**：FastAPI + Celery/Temporal 本地集群 + Postgres + MinIO/OSS，落盘 `ai_fields.json` 与 `lineage.json`（含单 SKU 耗时与美元成本统计）。
- **MVP 验收标准**：500 SKU 批跑成功率 ≥ 97%；人工抽检 50 SKU 零编造尺寸/品牌/功能宣称；产品外观数量与形态保持率 ≥ 92%；单 SKU（文+2图）均成本 ≤ \$0.15。

### 阶段 2：V1（第 4–7 周）— 引入 AI 商品视频、Temporal 耐久编排与品类 Skill 体系
- **目标**：支持万级 SKU 稳定批处理、按需产出 **AI 商品视频（5s/1:1/9:16）**、上线多类目渐进式 Skill 与成本熔断。
- **核心交付项**：
  1. **Temporal Durable Batch Engine**：实现万级 SKU 分片调度、按模型供应商令牌桶限流、失败自动退避重试、断点续跑与每日预算硬熔断。
  2. **AI Video Worker + 5 帧时序质检**：基于 V1 已通过质检的场景图作 `start_frame_image_url` 生成 5s 轻量展示视频（默认 `audio=false` + FFmpeg 清洗音轨）；上线 FFmpeg 5 帧抽帧 + DINOv2 主体漂移阈值检测 + VLM 时序质检（最多自动降运动幅度重试 1 次）。
  3. **韩国电商 Skill 引擎**：落地 `SKILL.md` 注册中心（发饰/服饰/美妆/家居 4 大类目模板）+ `tool_policy` 权限/预算沙箱 + 韩国 MFDS/电商广告禁用词库。
  4. **多模型容灾网关**：支持 Nano Banana / GPT Image / Seedream / Flux 与 Seedance / Wan / Kling 自动健康探测、安全审核改写重试与自动降级路由。
- **V1 验收标准**：支持 5,000+ SKU/日吞吐；视频主体无明显形变通过率 ≥ 85%；安全拦截自动改写恢复率 ≥ 80%。

### 阶段 3：V2（第 8–12 周）— 交互审校画布（Review Canvas）与数据飞轮自进化
- **目标**：打通“人工接管 5% 低置信度/爆款 SKU → 局部精修 → 反向进化品类 Skill”的闭环。
- **核心交付项**：
  1. **轻量交互审校画布**：基于 `tldraw` 或修复乐观锁后的 `Excalidraw` 构建人工审校工作台，仅加载 VLM 质检打标进入审校队列的 SKU。
  2. **画布直连精修套件（复刻 Lovart 平面 B）**：
     - **语义改字**：VLM 语义位置 OCR + Diff Prompt 局部重绘；
     - **ComfyUI 分层拆图**：封装私有 ComfyUI 工作流（BiRefNet 去背 + LaMa/Flux 底图修复 + OCR 矢量文字层），导出可二次编辑的图层 Frame；
     - **血缘版本回溯**：基于 `lineage.json` 展示从原图 → 锚点图 → 场景图 → 精修图 → 视频的完整树状血缘。
  3. **反馈驱动 Skill 进化（借鉴 Arti 2.0）**：统计运营人员在审校台的高频修改动作（如某类目频繁调亮光影、修改特定韩语表述），定期离线聚合生成候选 `SKILL.md` Diff，经人工一键审批后发布新版本 Skill。

---

## 7. 推荐技术栈选型清单

| 层级 | 推荐选型 | 选型理由 |
|---|---|---|
| **批编排与耐久队列** | **Temporal**（Python/TS SDK） | 原生解决万级 SKU 长任务超时、崩溃续跑、供应商限流与人工审校 Signal 挂起，避免“LangGraph 里写 for 循环”陷阱 |
| **单 SKU Agent 编排** | **LangGraph**（Python） + **Pydantic v2** | 显式有环状态机（Generate → Critic → Fix），强类型 Schema 杜绝字段漂移 |
| **文字与 VLM Critic 模型** | **Gemini 2.5 Pro/Flash** 或 **GPT-4.1/4o** | 原生强韩语能力 + 低成本视觉理解 + 严格 JSON Schema Structured Output |
| **图像生成与精修** | **Nano Banana Pro / GPT Image / Seedream / Flux Kontext** + **自建 ComfyUI** | 商业 API 负责高审美场景/棚拍，ComfyUI 负责低成本确定性去背、拆图层、批量尺寸适配 |
| **视频生成** | **Seedance 2.5 Flash / Wan 2.6 / Vidu Q2**（主力）+ **Kling**（爆款档） | 兼顾首帧锁定稳定性与单条成本可控 |
| **矢量排版与视频处理** | **Playwright / Skia**（`Noto Sans KR`/`Pretendard`）+ **FFmpeg** + **DINOv2** | 保证韩文排版 100% 零错字与视频 5 帧时序一致性量化检测 |
| **存储与交互审校台** | **PostgreSQL**（乐观锁 + pgvector）+ **OSS/S3** + **Next.js + tldraw** | 兼顾结构化血缘查询、高并发画布防覆盖与前端矢量图层体验 |

---

## 附录：原始抓取与源码分析资产清单
- **Lovart 原始抓包目录**：[captures/](file:///Users/zhangxiaowei/.gemini/antigravity/scratch/lovart-research/captures/)（含 `korean_coupang_chat_history.network-response`、`raw_skill_shopee_vn.network-response`、`skills_plaza_feed_recall.network-response`、`layer_separation_result.network-response`、`probe2c_vision_ocr.network-response`、`probe2c_text_edit_task.network-response`、`pricing_timeVariantConfig.network-response`、`coupang_pid_6561756988_product.network-response` 等）
- **67 模型目录原文**：[lovart_live_catalog.json](file:///Users/zhangxiaowei/.gemini/antigravity/scratch/lovart-research/lovart_live_catalog.json)
- **开源白盒拆解笔记**：[notes_loomic_whitebox.md](file:///Users/zhangxiaowei/.gemini/antigravity/scratch/lovart-research/notes_loomic_whitebox.md) ｜ [notes_ecosystem_whitebox.md](file:///Users/zhangxiaowei/.gemini/antigravity/scratch/lovart-research/notes_ecosystem_whitebox.md)
- **项目目录归档副本**：[AIGC_Design_Agent_Architecture_Report.md](file:///Users/zhangxiaowei/.gemini/antigravity/scratch/lovart-research/AIGC_Design_Agent_Architecture_Report.md)
