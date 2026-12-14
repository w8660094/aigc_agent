# Lovart 2.0（`next_agent` + Arti）逆向调研与架构借鉴报告

> 本文档整理了基于生产环境抓包实测（Chrome DevTools 网络包 / DOM / 完整服务端轨迹）对 **Lovart 2.0** 核心架构的逆向拆解结论，以及 `public_agent` 对其核心设计思想的吸收、改造与针对性补强。

---

## 1. 核心逆向结论速览

Lovart 2.0 并非简单的“套壳大模型画图”，而是一套 **「双执行平面 + 强 Harness 护栏 + 编译态 Skill 权限沙箱 + 血缘画布 + 商业化潮汐网关」** 构成的工业级多模态设计 Agent 平台：

1. **双执行平面分层（Agent 编排 vs 画布直连）**：复杂跨图规划走主 Agent（`/v1/canda/*`），高频局部精修（快捷编辑、拆图层、改文字）完全绕过 Agent 推理，直接走前端 WASM 签名调用 `/v1/generator/tasks`。
2. **强 Harness 护栏与硬顺序约束**：内置 `262K` 上下文窗口、强制先读 `references/{image|video}/prompt-rewrite.md`、`curate_references` 固化参考图契约、无源图两阶段 `shared_anchor` DAG、单轮最多 `5` 路并行媒体调用、每轮最多 `2` 次 VLM Critic 自动修图上限。
3. **版本化编译态 `SKILL.md` 与 `tool_policy` 沙箱**：个人自进化 Skill 在触发 `sample_count >= 3` 复现模式后由离线定时任务自动蒸馏，并带 `allowed_tools` 强制白名单；官方行业 PGC Skill 通过 `showMarkdown: false` 全程留在服务端按需注入，防止核心商业 Prompt 泄露。
4. **实测暴露的 4 大批产盲区**：工具返回后合规提示词回漏、视频验收“只看封面帧”、默认带音轨策略错配、以及交互式画布难以支撑万级 SKU 无头批量吞吐——这四点构成了 `public_agent` 重点根治的架构目标。

---

## 2. 线上探针实测清单（累计 254 积分）

通过 6 项低成本受控线上探针（严格控制在 2,000 积分预算内，实际仅消耗 `254` 积分），覆盖了 Lovart 2.0 全链路核心能力：

| 探针编号 | 实测场景 | 触发能力与底层路由 | 积分消耗 | 核心架构发现 |
| :--- | :--- | :--- | ---: | :--- |
| **0. 零积分侦察** | 既有项目 + Skills Plaza + Arti 记忆 | `tldrawSnapshot`、67 模型目录、自进化 `SKILL.md`、潮汐定价配置 | 0 | 还原 67 模型目录、潮汐倍率（高峰 `1.4x` / 低谷 `0.5x`）与 `tool_policy` 沙箱 |
| **1. 电商成套规划** | 无源图 3 张饮品电商套图 | Stage 1 T2I 锚点（15）+ Stage 2 3×I2I 并行（17×3），`GPT Image Sunburst` | 66 | 实证无源图强制拆分为两阶段 `shared_anchor` DAG，杜绝跨图主体变脸 |
| **2A. 快捷编辑** | Touch Edit 局部元素替换 | SSE `/v1/agent/image_suggestions` + `vertex/anon-bob`（高峰 `14×1.4=20`） | 20 | 实证画布直连先做两层视觉意图分类吐建议，再直调 Nano Banana Pro |
| **2B. 拆分图层** | Edit Elements 自动分层 | ComfyUI `lovart/layer-separation`（node 300 `easy showAnything`） | 5 | **实证底层为私有 ComfyUI 工作流**，一次输出底图 + Alpha 前景 + 矢量文字层 |
| **2C. 改文字** | 标题文字局部修改 | VLM 语义 OCR `/v1/context/vision/ocr` + `vertex/anon-bob`（平峰 14） | 14 | 实证“自然语言位置描述 + 固定 Diff Prompt 模板”的高稳健改字范式 |
| **3. Coupang 实战 Turn 1** | 韩国抓夹 4 件套商品包（图+文） | `curate_references` + `skill_file` + 2×I2I 并行 + JSON 字段 | 34 | 实证 Reference Ledger 机制，同时捕获**工具返回后合规回漏**缺陷 |
| **4. Coupang 实战 Turn 2** | 基于场景图生成 5s 1:1 展示视频 | `references/video/prompt-rewrite.md` + `Seedance 2.5 Flash`（720p） | 115 | 实证 `take/slot` 并发租约、内容审核与**视频只看封面帧**盲区 |

---

## 3. Lovart 2.0 系统全景架构反推

```mermaid
flowchart TD
    subgraph Client["前端画布与签名层 (Next.js + tldraw + WASM)"]
        UI["ChatCanvas UI / 悬浮工具栏"]
        TLD["tldrawSnapshot 画布引擎 (WASM)"]
        SIG["WASM 请求签名器 (x-client-signature)"]
    end

    subgraph Edge["边缘网关与商业化计费层"]
        CF["Cloudflare CDN"]
        KONG["Kong Enterprise 3.10 + Envoy (OTel traceparent)"]
        CASH["Agent Cashier (并发槽位 take/slot + 潮汐定价 peak 1.4x / offPeak 0.5x)"]
    end

    subgraph AgentPlane["执行平面 A: next_agent 认知编排 (/v1/canda/*)"]
        LOOP["Adaptive Reasoning Agent Loop (262K ctx / 209K budget)"]
        MEM["Arti 2.0 三维记忆 + 离线自进化 Skill 引擎"]
        SKILL["Skill Runtime (YAML frontmatter + tool_policy 强制沙箱)"]
        REF["Reference Ledger (/v1/ref_frame: ref_what + ref_usage)"]
        HARNESS["Harness 护栏 (5并行上限 / VLM Critic / 2次自动修正上限)"]
    end

    subgraph DirectPlane["执行平面 B: 画布直连生成 (/v1/generator/tasks)"]
        SUG["SSE 垂直领域建议引擎 (/v1/agent/image_suggestions)"]
        OCR["VLM 语义位置 OCR (/v1/context/vision/ocr)"]
        TASK["异步生成器调度器 + 轮询网关"]
    end

    subgraph Backends["多模型与工作流执行层 (67 Catalog Tools + ComfyUI)"]
        IMG["图像路由: GPT Image Sunburst / Nano Banana Pro / Seedream / Flux"]
        VID["视频路由: Seedance 2.5 Flash / Kling 4.0 / Wan 3.0 / Vidu Q2"]
        COMFY["ComfyUI 私有工作流 (lovart/layer-separation 拆图层等)"]
        AUDIT["合规内容审核 (audit_process_uuid)"]
    end

    subgraph Storage["持久化与血缘资产层"]
        PROJ["SHAKKERDATA:// gzip+base64 画布快照 + 乐观锁 version"]
        LIN["独立血缘 DAG (/v1/canvas/lineage/flush: one_id -> parent/ancestor)"]
        OSS["对象存储 (artifacts/{user,agent,generator}/)"]
    end

    UI --> TLD
    UI --> SIG --> CF --> KONG --> CASH
    KONG --> LOOP
    KONG --> DirectPlane
    LOOP <--> MEM
    LOOP <--> SKILL
    LOOP <--> REF
    LOOP --> HARNESS --> IMG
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

---

## 4. 七大核心技术机制详解

### 4.1 双执行平面：延迟与成本分层
- **平面 A（`/v1/canda/*`）**：面向需要规划、多图一致性与多模态推理的任务。服务端维护线程状态（`/v1/canda/thread/status`）与轨迹（`/v1/canda/chat-history`），异步将产出回写画布事件流（`/v1/canvas/events`）。
- **平面 B（`POST /v1/generator/tasks`）**：面向单图高频精修，完全跳过主 Agent 推理循环：
  1. **Touch Edit（快捷编辑）**：先调 SSE `/v1/agent/image_suggestions` 识别场景类别并流式生成编辑建议，再直调 `vertex/anon-bob`（Nano Banana Pro）。
  2. **Edit Elements（拆图层，5 积分）**：响应元数据含 `node_id: "300", node_name: "easy showAnything"`，确认为私有 ComfyUI 工作流。一次调用输出干净修复底图 `bg_image`、带 `bbox` 的 Alpha 透明前景 `fg_image` 列表以及结构化矢量文字图层 `text_render_data`（字体、字号、色值、坐标）。
  3. **Edit Text（改文字，14 积分）**：不依赖脆弱的像素框，而是先由 `/v1/context/vision/ocr` 返回文字及其**自然语言空间描述**（如 `"top-left, line 1"`），再拼装固定 Diff Prompt 模板交给图像编辑模型做局部无损替换：
     ```text
     Based on this image,
     change text <old_text> to <new_text>, Position: <position_description>.
     Requirements:
     - Keep the original font style, color, size, and any effects (shadow, outline, etc.)
     - If new text is longer/shorter, scale to fit the original text area
     - Do not modify any other part of the image
     ```

### 4.2 `next_agent` 认知循环与强 Harness 护栏
- **上下文预算**：`contextWindowSize: 262,144`、`budgetTokens: 209,715`，系统提示词 + 记忆 + Skill 索引基线占用约 `51K tokens`（24.5%）。
- **硬顺序规则（`GEN-MEDIA-ROUTING`）**：调用图像或视频生成前**必须先调用 `skill_file`** 读取 `references/{image|video}/prompt-rewrite.md`，且禁止与 `generate_media_v2` 放在同一批并行请求中。
- **Reference Ledger（`/v1/ref_frame`）**：上传参考图后强制执行 `curate_references`，为每张图固化客观描述 `ref_what` 与用法约束 `ref_usage`（如“产品外观唯一锚点，严禁增删件数”），同时声明用户当前显式指令优先级高于 Ledger 缓存。
- **两阶段 `shared_anchor` DAG**：无真实源图却要生成多张同主体系列图时，Stage 1 先 T2I 生成 1 张标准白底产品锚点，Stage 2 再全部引用该锚点并行 I2I。
- **并发与重试硬封顶**：单轮最多 `5` 个并行媒体工具调用（超出自动截断至下轮）；VLM Critic 发现错字或形变后通过 `edit_media_v2(correction_of_tool_call_id=...)` 自动修复，每轮硬限制最多 `2` 次（`remaining_auto_corrections`），耗尽即停止并向用户如实报告。

### 4.3 编译态 `SKILL.md`、权限沙箱与离线自进化
抓取到的个人自进化 Skill（`Shopee越南站电商产品图生成`）为带 `sha256` 校验的编译态包（`manifestHash` / `sourceHash` / `compiledHash`），包含标准 6 段式正文（适用场景 / 步骤 / 决策规则 / 默认设置 / 执行时确认 / 交付标准）以及**强制工具白名单沙箱**：

```yaml
---
name: "shopee-vn-product-image-generation-..."
title: "Shopee越南站电商产品图生成"
namespace: "user-generated"
extended:
  tool_policy:
    allowed_tools: ["skill_file", "write_skill", "ask_human"]
    enforcement: "enforce"
    mode: "restrict"
    version: 1
---
```

- **Arti 2.0 技能自进化**：`attributes.self_evolve` 揭示其由离线 `scheduled_job` 定时扫描历史项目，累计命中 `sample_count >= 3` 个重复模式后自动蒸馏出可复用 `SKILL.md`。
- **商业 Prompt 保护**：官方 PGC（`namespace: "industry"`）与社区 UGC Skill 均设置 `showMarkdown: false`，前端仅展示标题、描述、标签与案例图，正文全程在服务端按需注入。

### 4.4 画布快照、独立血缘图与商业化网关
- **画布与血缘解耦**：画布快照以 `tldrawSnapshot` 经 gzip + base64 编码为 `SHAKKERDATA://` 存储并带乐观锁 `version`；元素血缘独立上报至 `/v1/canvas/lineage/flush`，每个资产分配全局 `one_id`，完整记录 `parent_one_ids`、`ancestor_one_ids` 与 `step`。
- **67 模型目录与潮汐定价**：47 个图像工具（GPT Image 按 effort 拆分 28 个 ID，辅以 Nano Banana / Seedream / Flux / Qwen 等）+ 20 个视频工具（Kling / Seedance / Wan / MiniMax / Vidu 等）；计费网关按时段动态调整倍率（高峰 `1.4x` / 低谷 `0.5x`），任务期间通过 `agent-cashier/task/take/slot` 心跳维持并发租约。

---

## 5. Coupang 真实商品实测暴露的 4 大盲区

在用韩国 Coupang 真实商品包（`pid-6561756988` 哑光抓夹 4 件套，具备典型的 `coverage=partial`、`detail_images_found=false`、`brand` 缺失等电商残缺数据特征）实测 Lovart 时，发现了 4 个在批量生产中必须根治的问题：

1. **工具返回后的合规提示词回漏**：模型在首轮思考中主动删除了商品资料未证实的“轻盈佩戴感 / 稳固固定”等宣称；但在两张图像工具返回、生成最终 JSON 文字字段时，这些违禁卖点重新回漏，且韩文字段混入了中文字符（`"原标题의"`）。
2. **视频验收“只看封面帧”盲区**：后端仅将单张封面帧 `cover_url` 返给 VLM，Agent 在回复中明确坦白无法校验第 2~5 秒是否出现抓夹融化或件数变化。
3. **默认音频策略与电商静默播放错配**：默认未显式关闭音轨，导致生成视频携带不可控环境杂音，不符合电商详情页静音自动播放要求。
4. **交互式画布与批处理吞吐冲突**：单 SKU 交互运行耗时约 2.5 分钟、强依赖人工确认卡，无法直接承接数千 SKU 无人值守批处理与预算控制。

---

## 6. 从 Lovart 逆向到 `public_agent` 的架构映射与超越

| Lovart 2.0 机制 / 盲区 | `public_agent` 的吸收、改造与超越 | 对应代码模块 |
| :--- | :--- | :--- |
| 编译态 `SKILL.md` + `tool_policy` 沙箱 | **扩展为统一多模态 SOP 契约**：单份 `SKILL.md` 同时承载生成规范与 `evaluation_policy`（文本/图像/视频），支持多 Skill 最小权限与最严合规自动合并 + 离线 `SOPCompiler` | [sop/spec.py](../src/public_agent/sop/spec.py), [sop/compiler.py](../src/public_agent/sop/compiler.py), [sop/skill_engine.py](../src/public_agent/sop/skill_engine.py) |
| Reference Ledger + 两阶段 `shared_anchor` DAG + 5 并行 / 2 次重试护栏 | 完整复刻并升级为无头动态拓扑 DAG + 有界 Micro-ReAct 自愈循环 + 跨轮 `one_id` 血缘追踪 | [orchestrator.py](../src/public_agent/orchestrator.py), [planner.py](../src/public_agent/planner.py), [tools/registry.py](../src/public_agent/tools/registry.py) |
| VLM 语义位置 OCR 改字 + ComfyUI 拆图层 | 完整支持 Track B 语义 OCR 局部改字与 ComfyUI 扩展，同时新增 **Track A 避让前景 Mask 的确定性韩文矢量排版**作为零幻觉兜底 | [tools/registry.py](../src/public_agent/tools/registry.py), [tools/vector_layout.py](../src/public_agent/tools/vector_layout.py), [judge/critics.py](../src/public_agent/judge/critics.py) |
| **盲区 1：工具返回后合规回漏** | **根治**：Pinned Fact Guard 上下文重注入 + L0 确定性硬否决（\$0 短路）+ L1 O(N) Aho-Corasick 合规词库 / 语义去重 / 负面评论覆盖守卫 | [memory/store.py](../src/public_agent/memory/store.py), [judge/text_judge.py](../src/public_agent/judge/text_judge.py), [judge/l1_operators.py](../src/public_agent/judge/l1_operators.py) |
| **盲区 2 & 3：视频仅看封面 + 杂音音轨** | **根治**：`generate_video` 默认 `ffmpeg -an` 强制剥离音轨；`VideoAutoJudgeEngine` 执行 L0 FFmpeg 探针/静音硬否决 → L1 5 帧抽帧/静止帧与漂移检测 → L2 1×5 时序拼图 VLM Rubric | [judge/video_judge.py](../src/public_agent/judge/video_judge.py), [judge/video_critic.py](../src/public_agent/judge/video_critic.py) |
| **盲区 4：强画布交互难批量生产** | **根治**：纯无头 `AsyncBatchRunner` 异步批处理，支持并发信号量、已通过 SKU 断点续跑、DLQ 分流与 `max_budget_usd` 硬预算熔断 | [batch_runner.py](../src/public_agent/batch_runner.py), [scripts/run_batch.py](../scripts/run_batch.py) |
| 67 模型静态路由 & 过时提示词堆积 | **超越**：数据驱动 Pareto 路由矩阵 + `HarnessGenome` 可剪枝外骨骼（Leave-One-Crutch-Out 自动卸载新底模不再需要的提示词拐杖） | [harness/genome.py](../src/public_agent/harness/genome.py), [harness/model_upgrade_adapter.py](../src/public_agent/harness/model_upgrade_adapter.py), [tools/model_router.py](../src/public_agent/tools/model_router.py) |
