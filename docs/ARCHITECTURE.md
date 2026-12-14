# `public_agent` 系统全景架构图（System Architecture）

本文档描述 `public_agent` 当前最新版本的完整系统架构，覆盖 **Coupang 电商多模态（文本 + 图像 + 视频）生成与质检**、**业务 SOP 声明式统一契约**、**三模态分层可插拔 Auto-Judge**、**Harness RSI 与低成本模型升级适配** 以及 **带预算熔断的批量编排调度**。

> **核心设计原则**
> 1. **Single Source of Truth（SOP 单一事实来源）**：一份 `SKILL.md` 同时定义「生成规范（Markdown Body）」与「评估规范（`extended.evaluation_policy`）」，避免生成与质检标准割裂。
> 2. **Cost-Tiered Hard-Veto Short-Circuit（成本分层一票否决短路）**：文本、图像、视频三大 Auto-Judge 均按 `L0（$0 确定性）→ L1（轻量算子）→ L2（大模型 Rubric）` 级联，低层硬红线命中立即短路，零浪费调用昂贵大模型。
> 3. **Judge 不可变原则（No Judge RSI）**：Auto-Judge 裁判由人工工程设计并通过离线黄金样本集校准（`calibrate_auto_judge.py` / `calibrate_text_auto_judge.py`），**禁止 Judge 自我进化**，杜绝 Goodhart 奖励黑客（Reward Hacking）。
> 4. **可插拔与面向模型升级的 Harness**：所有模型补丁以可剪枝 `CrutchModule` 形式存在，底模升级时通过 Leave-One-Crutch-Out 消融 + Pareto 路由矩阵零代码完成切换与减负。

---

## 1. 全景分层系统架构（High-Level System Architecture）

```mermaid
flowchart TB
    subgraph L1["1. 数据接入、知识库与业务 SOP 契约层 (Ingestion, kb/ & sop/)"]
        CP["Coupang 商品包接入<br/>coupang_pack.py<br/>EvidenceFactSheet + raw_reviews"]
        KB["企业知识库与数据表目录<br/>kb/store.py + knowledge_base/<br/>YAML 数据表词典(字段可信度/避坑) + 领域指南"]
        SOPDoc["人工业务 SOP 文档<br/>(生成标准 + 评估红线)"]
        SOPComp["离线 SOP 编译器<br/>sop/compiler.py / import_sop.py"]
        SkillMD["声明式 SKILL.md 资产库<br/>Markdown 生成规范 + tool_policy<br/>+ evaluation_policy (Text/Image/Video)"]
        SOPDoc --> SOPComp --> SkillMD
    end

    subgraph L2["2. 路由、记忆、画像理解与 Harness 基因层 (sop/ + agents/ + memory/ + harness/)"]
        Router["两阶段渐进式 Skill 路由与组合<br/>sop/skill_engine.py<br/>最小权限 + 最严合规并集 compose_skills"]
        ItemAg["ItemUnderstandingAgent<br/>agents/item_agent.py<br/>多模态商品理解 + 候选人群 candidate_audiences"]
        ProfAg["UserProfileAgent<br/>agents/profile_agent.py<br/>用户兴趣画像 + PersonalizationBrief 对齐"]
        Mem["四层记忆与会话管理<br/>memory/store.py + memory/session.py<br/>Working / Semantic / Episodic / Evolve / SSE"]
        Genome["HarnessGenome & Archive<br/>harness/genome.py<br/>Immutable Invariants + Scoped Crutches<br/>(model_key <-> genome_id 热加载/回滚)"]
        ModelRouter["动态模型路由与成本记账<br/>tools/model_router.py<br/>ModelCatalogRouter + CostAccumulator"]
        ItemAg --> ProfAg
    end

    subgraph L3["3. 编排、工具执行与批量调度层 (Orchestration & tools/)"]
        Batch["异步多 SKU 批处理调度器<br/>batch_runner.py / run_batch.py<br/>断点续跑 + max_budget_usd 启动前检查 + DLQ"]
        Orch["DAGReActOrchestrator & ThreadOrchestrator<br/>orchestrator.py + planner.py<br/>拓扑并行分层执行 + 有界 Micro-ReAct 自愈"]
        ToolReg["UnifiedToolRegistry 工具沙箱<br/>tools/registry.py (SkillPolicyGuard 强制校验)"]

        subgraph Tools["内置多模态工具集 (tools/)"]
            TRev["preprocess_reviews<br/>去重/PII脱敏/主题聚类/正负平衡"]
            TTxt["generate_text_artifact / generate_korean_copy<br/>title / usp / product_summary / review_summary"]
            TImg["curate_references / generate_image / edit_image<br/>touch_edit / render_vector_overlay / semantic_ocr_text_edit"]
            TVid["generate_video<br/>I2V 路由 + ffmpeg -an 强制静音剥离"]
            TExt["可扩展插件: ComfyUI / SmallModel / ask_human"]
        end

        Gateway["OpenLuxClient 多模态网关<br/>tools/media_gateway.py<br/>LLM / VLM(gpt-5.4) / Image / I2V Video"]
    end

    subgraph L4["4. 三模态可插拔分层 Auto-Judge 层 (judge/)"]
        TJ["TextAutoJudgeEngine<br/>judge/text_judge.py + judge/l1_operators.py<br/>L0确定性 -> L1(AC/去重/负面覆盖) -> L2 Rubric"]
        IJ["AutoJudgeEngine (Image)<br/>judge/image_judge.py + judge/operators.py + judge/l1_operators.py<br/>L0画幅 -> L1(曝光/NSFW/水印) -> L2(OCR防火墙+Rubric+CoVe)"]
        VJ["VideoAutoJudgeEngine<br/>judge/video_judge.py + judge/video_critic.py<br/>L0(FFmpeg探针/静音) -> L1(5帧静止/漂移) -> L2 5帧时序Rubric"]
    end

    subgraph L5["5. 离线自进化、模型升级与 Judge 校准层 (harness/ + judge/)"]
        RSI["Harness RSI 闭环 (不含 Judge)<br/>harness/rsi_proposer.py / run_rsi_cycle.py<br/>GEPA 去噪 -> Scoped Crutch 提案 -> 回归验证"]
        Upgrade["新底模低成本升级适配器<br/>harness/model_upgrade_adapter.py / adapt_new_model.py<br/>L0+L2 开发集探针 -> Pareto路由 -> Leave-One-Crutch-Out 剪枝"]
        Calib["离线 Judge 黄金校准基准<br/>calibrate_auto_judge.py (多商品标注)<br/>calibrate_text_auto_judge.py (12文)<br/>Accuracy / FPR / FNR / Spearman ρ"]
        Console["治理与审核台 (可选)<br/>review_console.py (FastAPI)"]
    end

    CP --> Batch --> Orch
    CP --> ItemAg
    KB -. "前置按角色召回" .-> ItemAg
    KB -. "前置按角色召回" .-> ProfAg
    KB -. "渐进式索引 / kb_search / kb_describe_table" .-> Orch
    ProfAg --> Orch
    SkillMD --> Router --> Orch
    Mem <--> Orch
    Genome --> Orch
    Genome --> ModelRouter
    ModelRouter --> ToolReg
    Orch <--> ToolReg
    ToolReg --> Tools --> Gateway
    Orch <--> TJ
    Orch <--> IJ
    Orch <--> VJ
    Orch --> Mem
    Mem --> RSI --> Genome
    Upgrade --> Genome
    Calib -. "人工离线校准验证" .-> TJ
    Calib -. "人工离线校准验证" .-> IJ
    Genome <--> Console
```

---

## 2. 业务 SOP 编译与多模态统一契约闭环

人工编写的业务 SOP 经 `SOPCompiler` 编译为单份 `SKILL.md`，多 Skill 叠加时通过 `compose_skills()` 自动执行**最小权限与最严合规并集**，同时驱动**生成器**与**三模态 Auto-Judge**。

```mermaid
flowchart LR
    RawSOP["人工业务 SOP 文档<br/>(Markdown / 文本)"] --> Compiler["SOPCompiler<br/>sop/compiler.py"]
    Compiler --> Draft["CompiledSOPDraft<br/>结构化拆解 + Schema 校验"]

    Draft --> Unmapped["unmappable_rules<br/>(如内部 KC API 核验)<br/>交由工程侧注册自定义 L1 算子"]
    Draft --> SkillFile["skills/<name>/SKILL.md<br/>(双向 SkillRegistry 加载校验)"]

    subgraph SkillStruct["SKILL.md 单一事实来源"]
        Body["Markdown Body<br/>(生成指令与风格规范)"]
        TPol["extended.tool_policy<br/>(工具白名单/必读文档/重试上限)"]
        EPol["extended.evaluation_policy<br/>SOPEvaluationPolicy (sop/spec.py)"]
        EPol --> TSpec["text_tasks:<br/>*, title, usp,<br/>product_summary, review_summary"]
        EPol --> VSpec["visual_archetypes:<br/>*, hero_multi_item,<br/>callout_tag, infographic, tryon"]
        EPol --> VidSpec["video_archetypes:<br/>*, product_loop,<br/>hero_motion, tryon_motion"]
    end

    SkillFile --> SkillStruct
    Body --> Gen["Planner & 多模态生成工具"]
    TPol --> Guard["SkillPolicyGuard 沙箱拦截"]
    TSpec --> TextJ["TextAutoJudgeEngine"]
    VSpec --> ImgJ["AutoJudgeEngine (Image)"]
    VidSpec --> VideoJ["VideoAutoJudgeEngine"]
```

---

## 3. 三模态可插拔分层 Auto-Judge 流水线（Cost-Tiered Short-Circuit）

三种模态共用同一套 **“角色分类（`hard_veto` / `weighted_scorer` / `advisory` / `tiebreaker`）+ 成本分层（`L0 → L1 → L2 → L3`）+ 作用域隔离”** 架构：

```mermaid
flowchart LR
    Input["待质检交付物<br/>(Text / Image / Video)<br/>+ EvidenceFactSheet<br/>+ SOP Spec"]

    subgraph Tier0["L0 确定性硬否决 ($0, 毫秒级)"]
        T0["Text: 字数/条数/语种/违禁词/正则/<br/>PII/源事实数字核验/USP Jaccard 去重"]
        I0["Image: 文件完整性/分辨率/<br/>像素方差/严格画幅比例"]
        V0["Video: FFmpeg 探针/时长上下限/<br/>画幅比例/静音音轨强制核验"]
    end

    subgraph Tier1["L1 轻量模型与确定性专项算子 ($0 ~ $0.0002)"]
        T1["Text: O(N) AC自动机合规词库 /<br/>字符n-gram语义去重 /<br/>review_summary 高频负面覆盖守卫"]
        I1["Image: 过曝纯白/欠曝纯黑CV守卫 /<br/>直方图统计 / SmallModel NSFW & 水印"]
        V1["Video: 5帧 Contact Sheet 抽帧 /<br/>静止卡顿帧检测 / 帧间漂移(余弦/DINOv2)"]
    end

    subgraph Tier2["L2 大模型深度语义裁判 ($0.002 ~ $0.006)"]
        T2["Text: 5维加权 Rubric +<br/>SOP 语义硬红线核验"]
        I2["Image: OCR 逐字合规防火墙 +<br/>5维 Rubric + Callout CoVe 空间核验 +<br/>幻觉文本拦截过滤"]
        V2["Video: 参考图 vs 1x5 时序拼图<br/>5维视频 Rubric + SOP 红线"]
    end

    subgraph Tier3["L3 对称消偏 Pairwise 盲评 (按需)"]
        P3["AB + BA 位置交换双盲裁判<br/>pairwise_compare_images()<br/>pairwise_compare_texts()"]
    end

    VetoOut["立即短路 FAIL<br/>(省去后续 L1/L2 费用)<br/>输出结构化 suggested_fix"]
    PassOut["聚合最终裁决<br/>CriticVerdict (passed, score, issues)"]

    Input --> Tier0
    Tier0 -- "Hard Veto 命中" --> VetoOut
    Tier0 -- "通过" --> Tier1
    Tier1 -- "Hard Veto 命中" --> VetoOut
    Tier1 -- "通过" --> Tier2
    Tier2 --> PassOut
    PassOut -. "模型升级/消融平局裁决" .-> Tier3
```

---

## 4. 单 SKU 多模态 DAG 执行与 Micro-ReAct 自愈时序

```mermaid
sequenceDiagram
    participant Batch as AsyncBatchRunner<br/>(Budget Cap & Resume)
    participant Orch as DAGReActOrchestrator
    participant Router as ProgressiveSkillRouter<br/>+ HarnessGenome
    participant Tools as UnifiedToolRegistry<br/>(SkillPolicyGuard)
    participant Judge as Text / Image / Video<br/>AutoJudgeEngine
    participant ReAct as ReActDecisionAgent

    Batch->>Orch: execute_complex_prompt(sku, product.json)
    Orch->>Router: 1. 渐进式路由 & 最严合并 SOP + 热加载 Genome
    Router-->>Orch: ComposedSkillBundle + Active HarnessGenome

    par Stage 0 (数据预处理与参考锚定)
        Orch->>Tools: preprocess_reviews (Coupang 评论去重/脱敏/聚类)
        Orch->>Tools: curate_references (VLM 视觉清点锁商品结构)
    end

    par Stage 1 (多模态并行生成)
        Orch->>Tools: generate_text_artifact (title / usp / review_summary)
        Orch->>Tools: generate_image (ModelCatalogRouter Pareto 路由)
        Orch->>Tools: generate_video (I2V + ffmpeg -an 静音剥离)
    end

    Orch->>Judge: 按模态与 SOP Spec 分发 L0->L1->L2 质检
    alt 质检不通过且剩余重试次数 > 0
        Judge-->>Orch: CriticVerdict(passed=False, issues, suggested_fix)
        Orch->>ReAct: decide_repair(task, verdict, fallback_models)
        ReAct-->>Orch: refine_prompt / surgical_edit / switch_strategy_to_vector / switch_model
        Orch->>Tools: 携带 critic_feedback 或切换策略重试
        Orch->>Judge: 再次质检
    else 质检通过
        Judge-->>Orch: CriticVerdict(passed=True, score)
    else 重试耗尽或 abort_to_dlq
        Orch-->>Batch: 标记 needs_human_review=True (进 DLQ)
    end

    Orch-->>Batch: orchestrator_result.json + lineage.json + cost_summary
    Batch->>Batch: 启动新 SKU 前汇总成功、失败及运行中已记录的成本，达到预算则跳过后续 SKU
```

---

## 5. 核心代码模块索引（Codebase Map）

| 领域子包 | 模块文件 | 核心职责 |
| :--- | :--- | :--- |
| **顶层编排与数据契约** | `src/public_agent/kb/schemas.py` | 全局数据契约（`EvidenceFactSheet`、`CriticVerdict`、`LineageNode`、`RunTraceEvent`） |
| | `src/public_agent/coupang_pack.py` | Coupang `product.json` 解析为 `EvidenceFactSheet`（含缺失字段防幻觉禁令与 `raw_reviews`） |
| | `src/public_agent/planner.py` | `DynamicTaskPlanner`、拓扑分层（`topological_layers`）、`ReActDecisionAgent` |
| | `src/public_agent/orchestrator.py` | `DAGReActOrchestrator` + `ThreadOrchestrator`（多模态并行 DAG、有界 Micro-ReAct 自愈、Genome 热加载） |
| | `src/public_agent/batch_runner.py` / `scripts/run_batch.py` | 异步多 SKU 批处理调度（支持断点续跑、`max_budget_usd` 预算熔断、DLQ 统计） |
| **`judge/`（三模态 Auto-Judge）** | `src/public_agent/judge/operators.py` | 视觉可插拔算子注册中心（`JudgeOperatorRegistry`：L0→L1→L2 排序、硬否决短路、加权融合） |
| | `src/public_agent/judge/l1_operators.py` | 文本/视觉 L1 算子包（$O(N)$ AC 自动机禁词库、语义去重、评论高频负面覆盖守卫、曝光/NSFW/水印拦截） |
| | `src/public_agent/judge/text_judge.py` | 文本 `TextAutoJudgeEngine`（L0 确定性 SOP 硬否决、L2 5 维 Rubric、AB/BA `pairwise_compare_texts`） |
| | `src/public_agent/judge/image_judge.py` | 视觉 `AutoJudgeEngine`（完整性/画幅、OCR 合规防火墙、5 维 Rubric + Callout CoVe、AB/BA Pairwise） |
| | `src/public_agent/judge/video_judge.py` / `video_critic.py` | 视频 `VideoAutoJudgeEngine`（L0 FFmpeg 探针/静音核验、L1 5 帧静止/漂移检测、L2 5 帧时序 Rubric） |
| | `src/public_agent/judge/critics.py` | 确定性韩文文本核验与 Track B 语义 OCR 差异检测 |
| | `src/public_agent/judge/text_eval_suite.py` / `scripts/calibrate_*.py` | 图像（按商品与探针关联人工标注）与文本（12 Coupang 样本）Auto-Judge 校准基准 |
| **`tools/`（工具与网关）** | `src/public_agent/tools/registry.py` | `UnifiedToolRegistry`（`preprocess_reviews`、`generate_text_artifact`、`generate_image`、`generate_video`、`touch_edit` 等） |
| | `src/public_agent/tools/model_router.py` | `ModelCatalogRouter`（文本/图像/I2V 视频多模型 Pareto 路由）与 `CostAccumulator` |
| | `src/public_agent/tools/media_gateway.py` | `OpenLuxClient`（多模态 LLM/VLM 自动路由、I2I/T2I、Seedance/Wan I2V）、`ComfyUIWorkflowExecutor`、`SmallModelExecutor` |
| | `src/public_agent/tools/vector_layout.py` | Track A 避让前景 Mask 的确定性韩文矢量排版渲染引擎 |
| **`memory/`（记忆与会话）** | `src/public_agent/memory/store.py` | `WorkingMemory` 与四层记忆 SQLite 存储（Semantic / Episodic / L4 Evolve Signals） |
| | `src/public_agent/memory/session.py` | 多轮会话持久化（`ThreadSessionStore`）、`ask_human` 挂起恢复、SSE 实时事件总线 |
| **`sop/`（SOP 与 Skill）** | `src/public_agent/sop/spec.py` | 统一多模态评估契约 `SOPEvaluationPolicy`（`TextTaskEvalSpec` / `VisualEvalSpec` / `VideoEvalSpec`）及最严并集合并 |
| | `src/public_agent/sop/compiler.py` / `scripts/import_sop.py` | 离线 SOP 编译器：人工 SOP 文档 → `SKILL.md` 落盘与双向校验 + `unmappable_rules` 报告 |
| | `src/public_agent/sop/skill_engine.py` | 两阶段渐进式 Skill 路由、多 Skill 最小权限组合、`SkillPolicyGuard` 沙箱 |
| | `src/public_agent/sop/skill_evolver.py` | L4 离线 Skill 演进与 Diff 审批发布 |
| **`harness/`（演进与升级）** | `src/public_agent/harness/genome.py` | 不可变安全内核 + 可剪枝 Scoped `CrutchModule` + DGM Pareto `HarnessArchive` |
| | `src/public_agent/harness/eval_suite.py` | 视觉 L0 门禁与可配置商品探针能力指纹评测 |
| | `src/public_agent/harness/dataset.py` / `benchmark.py` | [三组商品划分、跨集查重和 Baseline / Candidate 配对评测](benchmark.md) |
| | `src/public_agent/harness/model_upgrade_adapter.py` | 新底模零代码 Pareto 路由与 Leave-One-Crutch-Out 剪枝 |
| | `src/public_agent/harness/rsi_proposer.py` | GEPA 噪声过滤、Scoped Harness 补丁提案与正向工作流 Skill 蒸馏（严禁修改 Judge） |
| **`agents/`（商品与用户理解）** | `src/public_agent/agents/schemas.py` | `CandidateAudienceSegment`、`ItemUnderstandingResult`、`UserProfileResult`、`PersonalizationBrief` 数据契约 |
| | `src/public_agent/agents/item_agent.py` | `ItemUnderstandingAgent`：基于商品事实/参考图/评论产出卖点提纯与排序候选人群 |
| | `src/public_agent/agents/profile_agent.py` | `UserProfileAgent`：产出用户兴趣画像，并与候选人群对齐为下游生成条件化指令 |
| **`kb/`（知识库与数据目录）** | `src/public_agent/kb/schemas.py` | `DataColumnSpec`、`DataTableSpec`（含字段可信度等级与避坑提示）、`KnowledgeDoc`、`KBSearchHit` |
| | `src/public_agent/kb/store.py` + `knowledge_base/` | `KnowledgeBaseRegistry`：加载 YAML 数据表词典与领域指南，提供渐进式索引、中韩英检索与按角色召回 |
