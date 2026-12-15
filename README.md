# `public_agent`

面向跨境电商（Coupang）场景的无头多模态内容生产与自动化质检 Agent 引擎。支持以声明式业务 SOP 统一驱动 **文本（`title` / `usp` / `product_summary` / `review_summary`）、图像、视频** 的并行 DAG 编排、受控 ReAct 自愈、成本分层自动评估（Auto-Judge）以及低成本底模升级适配。

**个性化内容生成调研** · [在线阅读](https://w8660094.github.io/public_agent/) · [单文件版](https://w8660094.github.io/public_agent/standalone.html) · [网页文件](docs/personalized-commerce-generation/)

---

## 系统架构概览

![运行时组件和入口](docs/images/architecture/01-architecture.webp)

```mermaid
flowchart LR
    Pack["Coupang 商品包<br/>product.json + reviews"] --> Orch
    SOP["人工业务 SOP 文档"] --> Comp["SOPCompiler"] --> Skill["SKILL.md<br/>(生成规范 + 评估契约)"] --> Orch

    subgraph Core["编排与执行内核"]
        Orch["DAGReActOrchestrator<br/>+ AsyncBatchRunner (预算熔断/续跑)"]
        Tools["UnifiedToolRegistry<br/>preprocess_reviews / generate_text_artifact<br/>generate_image / generate_video / vector_overlay"]
        Genome["HarnessGenome<br/>+ ModelCatalogRouter"]
        Genome --> Orch <--> Tools
    end

    subgraph Judges["三模态分层可插拔 Auto-Judge (L0 -> L1 -> L2 -> L3)"]
        TJ["TextAutoJudgeEngine"]
        IJ["AutoJudgeEngine (Image)"]
        VJ["VideoAutoJudgeEngine"]
    end

    Orch <--> TJ
    Orch <--> IJ
    Orch <--> VJ
```

完整分层架构图、三模态 Judge 流水线、多模态 SOP 闭环与代码模块索引请参阅 **[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)**。

### 工程师版架构配图

先看 `PlanTask` 如何按依赖分层。下图中的同层任务并行执行，后续层等待前置层结束。

![任务依赖如何变成运行层](docs/images/architecture/05-dag.webp)

质检未通过时，`ReActDecisionAgent` 根据质检结论选择返修动作。用完重试次数的任务进入人工复核。

![一次质检失败后如何进入下一次尝试](docs/images/architecture/14-react.webp)

按主题展开其余配图。离线回归图中的执行层和分数来自仓库的 mock 测试。

<details>

<summary>输入契约与规则组合</summary>

![商品包如何进入事实表](docs/images/architecture/02-evidence.webp)

![一份 Skill 的三个消费方](docs/images/architecture/03-sop.webp)

![多个 Skill 的约束如何合并](docs/images/architecture/04-skill-merge.webp)

</details>

<details>

<summary>DAG、工具和生成链路</summary>

![工具分派和模型回退发生在哪里](docs/images/architecture/06-routing.webp)

![商品参考图和共享锚点](docs/images/architecture/07-reference.webp)

![评论预处理如何进入文本任务](docs/images/architecture/08-text-generation.webp)

![Track A 和 Track B 的验收差异](docs/images/architecture/09-typography.webp)

![视频产生和视频评估的接口](docs/images/architecture/10-video.webp)

</details>

<details>

<summary>评估算子、短路与返修</summary>

![先执行便宜的检查，再聚合结果](docs/images/architecture/11-judge-pipeline.webp)

![结构化规则先筛掉明确的错误](docs/images/architecture/12-text-judge.webp)

![读懂图像评估的证据和分数](docs/images/architecture/13-image-judge.webp)

</details>

<details>

<summary>批处理、持久化和人工介入</summary>

![SKU 级并发和预算检查](docs/images/architecture/15-batch.webp)

![运行目录里的五个调试入口](docs/images/architecture/16-artifacts.webp)

![工作记忆、长期记忆和会话状态](docs/images/architecture/17-memory.webp)

![人工答复以后由新提示重新规划](docs/images/architecture/18-session.webp)

![审校 API 写回哪些字段](docs/images/architecture/19-review.webp)

</details>

<details>

<summary>配置治理、模型升级和源码导航</summary>

![HarnessGenome 是带版本的执行配置](docs/images/architecture/20-harness.webp)

![黄金探针、重排路由和单项消融](docs/images/architecture/21-upgrade.webp)

![从重复失败生成候选改进](docs/images/architecture/22-rsi.webp)

![按需要定位四个核心模块](docs/images/architecture/23-module-map.webp)

</details>

<details>

<summary>动手回放一次离线回归</summary>

![从失败任务查到产物](docs/images/architecture/24-run-trace.webp)

![实际日志显示了哪四个执行层](docs/images/architecture/25-offline-run.webp)

![实际日志显示了哪两种返修](docs/images/architecture/26-offline-repair.webp)

</details>

<details>

<summary>评分和排序的计算细节</summary>

![用 Jaccard 判定列表项重复](docs/images/architecture/27-jaccard.webp)

![用首帧向量检查后续帧漂移](docs/images/architecture/28-drift.webp)

![图型模型排序如何使用成本和时延](docs/images/architecture/29-routing-rank.webp)

![质检聚合同时考虑硬否决和连续分数](docs/images/architecture/30-score-fusion.webp)

</details>

---

## 核心特性

### 1. 声明式业务 SOP 统一契约（Single Source of Truth）
- **生成与质检同源**：通过单份 `SKILL.md` 同时定义生成指令（Markdown Body）、工具权限沙箱（`extended.tool_policy`）及结构化多模态评估规范（`extended.evaluation_policy`，覆盖 `text_tasks`、`visual_archetypes`、`video_archetypes`）。
- **离线 SOP 编译器**：`SOPCompiler`（`scripts/import_sop.py`）将人工编写的业务 SOP 文档自动编译为可落盘的 `SKILL.md` 并执行双向 Schema 校验，同时显式标注无法纯声明式表达、需工程侧接入自定义算子的规则（`unmappable_rules`）。
- **渐进式路由与最小权限组合**：`ProgressiveSkillRouter` 按品类锁定合规锚点并按需叠加活动/风格 Skill；`compose_skills()` 自动对多 Skill 执行权限交集与最严合规并集。

### 2. 多模态动态 DAG 编排、OpenAI 协议兼容与受控 ReAct 自愈
- **统一工具注册中心（`UnifiedToolRegistry`）**：内置 Coupang 评论清洗/去重/PII 脱敏/主题聚类工具 `preprocess_reviews`、通用 SOP 文本生成 `generate_text_artifact`、参考图清点 `curate_references`、文生图/图生图 `generate_image`、局部精修 `touch_edit`、避让前景矢量韩文排版 `render_vector_overlay`、语义 OCR 局部改字 `semantic_ocr_text_edit`、渐进式技能加载 `load_skill`、知识库查询 `kb_search`/`kb_describe_table`、项目记忆读写 `project_memory_read`/`project_memory_write` 及 I2V 静音视频生成 `generate_video`（自动 `ffmpeg -an` 剥离音轨），支持扩展 ComfyUI 与小模型微服务。
- 异步视频的轮询、下载或去音轨中断后，可在原目录恢复。提交状态未知时请先[核对视频任务](docs/video-recovery.md)，避免重复付费。
- **Tools & Skills 全链路兼容 OpenAI API 格式**：支持直接以标准 OpenAI `{"type": "function", "function": {"name", "description", "parameters"}}` 注册工具（`register_openai_tool`）与技能（`register_openai_skill`）；自动内联展开 Pydantic `$defs`/`$ref` 并按 `SkillPolicyGuard` 导出 `tools` 数组（含渐进式 `load_skill`），提供 `execute_openai_tool_call` 与多轮 `run_openai_tool_loop`，并支持通过 `USE_OPENAI_TOOL_CALLING=true` 让技能路由、DAG 规划与 ReAct 修复走原生函数调用。
- **拓扑并行与有界自愈**：`DAGReActOrchestrator` 按依赖分层并行执行任务；质检未通过时由 `ReActDecisionAgent` 在重试上限内自主选择 `refine_prompt`、`surgical_edit`、`switch_strategy_to_vector`、`switch_model` 或转入人工复核队列（DLQ）。
- **多端点模型路由与内部 Qwen 3.5（`cfm`）原生兼容**：`OpenLuxClient` 支持按模型独立路由到多个 OpenAI 兼容端点（`OpenAIProviderEndpoint`），可将 Planner（`PLANNER_MODEL`）、文本生成（`TEXT_LLM_MODEL`）与文本质检（`TEXT_JUDGE_MODEL`）配置为内部基于 Qwen 3.5 部署的 `cfm` API（支持纯 `cfm` 免 `OPENLUX_API_KEY` 启动、`CFM_SERVED_MODEL`、`CFM_ENABLE_THINKING`、`CFM_SUPPORTS_VISION`、`<think>` 思考块隔离、`response_format`/`tool_choice`/`tools` 400/422 渐进降级与 Qwen `<tool_call>` 解析）；同时保留图像与 I2V 视频模型（Seedance 2.5 / Wan 2.6 I2V）动态路由与 `CostAccumulator` 实时记账。

### 3. 三模态可插拔分层 Auto-Judge（Immutable Judge）
文本、图像、视频三大评估引擎采用统一的角色分类（`hard_veto` / `weighted_scorer` / `advisory` / `tiebreaker`）与成本分层短路机制（低层一票否决命中即刻短路，不消耗后续大模型调用）：

| 模态引擎 | L0 确定性硬否决（\$0） | L1 轻量算子包（`judge/l1_operators.py`） | L2 大模型语义裁判 | L3 消偏盲评 |
| :--- | :--- | :--- | :--- | :--- |
| **文本** (`TextAutoJudgeEngine`) | 字数/条数、语种纯度、违禁词/正则、PII、源事实数字核验、USP Jaccard 去重 | O(N) Aho-Corasick 合规词库、字符 n-gram 语义去重、`review_summary` 高频负面覆盖守卫 | 5 维加权 Rubric + SOP 语义硬红线 | AB/BA 交换位置消偏 `pairwise_compare_texts` |
| **图像** (`AutoJudgeEngine`) | 文件完整性、分辨率、像素方差、严格画幅比例 | 过曝纯白/欠曝纯黑 CV 守卫、SmallModel NSFW 与水印拦截 | OCR 逐字合规防火墙 + 5 维 Rubric + Callout CoVe 空间核验 | AB/BA 交换位置消偏 `pairwise_compare_images` |
| **视频** (`VideoAutoJudgeEngine`) | FFmpeg 探针、时长上下限、画幅比例、静音音轨强制核验 | 5 帧 Contact Sheet 抽帧、静止卡顿帧检测、帧间漂移（结构余弦 / DINOv2） | 参考图 vs 1×5 时序拼图 5 维 Rubric + SOP 红线 | — |

> **设计原则**：Auto-Judge 仅由人工工程设计与离线黄金集校准（`calibrate_auto_judge.py` / `calibrate_text_auto_judge.py`），不参与 RSI 自我修改，避免 Reward Hacking。

### 4. Harness 演进与底模低成本升级适配
- **不可变内核 + 可剪枝外骨骼（`HarnessGenome`）**：区分不可变安全不变量与可卸载 `CrutchModule`（按图型 `applies_to_archetypes` 隔离防跨图污染），按 `(model_key ↔ genome_id)` 成对归档，支持热加载与一键回滚。
- **新模型一键适配（`adapt_new_model.py`）**：基于 L0 零成本门禁与开发集商品的视觉探针（兼容原有 6 项示例）生成 `ModelCapabilityFingerprint`，零代码重算 Pareto 路由矩阵，并通过 Leave-One-Crutch-Out 消融 + AB/BA 盲评自动卸载新模型不再需要的过时提示词补丁。
- **离线轨迹聚类与技能沉淀**：`rsi_proposer.py` 过滤基础设施噪声并提出作用域隔离的 Harness 改进候选，同时支持将高频复现规律沉淀至 `SKILL.md`。

### 5. 商品理解与用户画像个性化联动（`agents/`）
- **ItemUnderstandingAgent（`agents/item_agent.py`）**：基于 Coupang `EvidenceFactSheet`、商品参考图与评论证据，提纯已验证卖点、视觉 DNA 与合规缺口，并输出带证据支撑的排序**潜在候选人群（`candidate_audiences`）**（含场景、决策驱动点、文案调性与视觉风格偏好）。
- **UserProfileAgent（`agents/profile_agent.py`）**：基于用户点击、购买、搜索与显式偏好信号生成隐私安全的用户画像与兴趣标签（支持冷启动零消耗兜底），并将 `UserProfileResult × ItemUnderstandingResult` 对齐为 **`PersonalizationBrief`**（支持单用户个性化 `user_personalized` 与按候选人群定向 `cohort_targeted` 双模式），自动注入下游文本、图像与视频生成链路，同时严格受制于事实护栏与 Auto-Judge 合规质检。

### 6. 企业知识库与数据目录模块（`kb/` + `knowledge_base/`）
- **数据目录（`knowledge_base/data_catalog/*.yaml`）**：结构化沉淀每张核心业务/治理表的表级与列级元数据（`coupang_product_pack`、`dwd_coupang_item_reviews`、`dwd_user_behavior_events`、`dwd_aigc_assets_and_lineage`），显式标注字段可信度等级（`verified_fact` / `seo_noise_untrusted` / `volatile_no_media` / `pii_must_redact`）、主键/关联键与常见踩坑红线。
- **领域与合规指南（`knowledge_base/domain_guides/*.md`）**：沉淀 Coupang 合规红线与候选人群/视觉条件化手册。
- **三层渐进式交互机制（零上下文膨胀）**：
  1. **前置按角色精准召回**：`Planner`、`ItemUnderstandingAgent`、`UserProfileAgent` 自动通过 `KnowledgeBaseRegistry.build_role_context()` 召回本角色相关数据表契约与字段风险警示；
  2. **执行期按需查询工具**：`UnifiedToolRegistry` 内置 \$0 工具 `kb_search` 与 `kb_describe_table`，支持 DAG 按需查表结构与业务规范并自动注入下游生成 Guard；
  3. **全链路引用审计**：每次检索自动写入 `WorkingMemory.kb_citations`、`trace.json`（`kb_lookup` 事件）与 `orchestrator_result.json`。

### 7. 多项目记忆、全层明文视图与双向同步（`memory/`）
- **多项目同时读/写与权限隔离（`ProjectMemoryStore`）**：支持在单次请求或会话中同时读取多个项目（`project_ids` 按左→右「通用→具体」顺序自动解决同 `memory_key` 冲突并记录覆盖审计），并支持原子写入 1..N 个目标项目，通过 `write_project_ids` 严格隔离只读父项目防止越权污染。
- **全层明文 Markdown 视图 & 双向同步**：
  - 项目记忆在 `data/project_memories/<project_id>/` 下自动维护 `MEMORY.md` 索引 + `entries/<slug>.md`（YAML Frontmatter + 正文）+ `archived/` 目录，人工直接修改或拖入 `.md` 文件会在下次读取时自动同步回 SQLite 并递增版本号；
  - L2 语义记忆与 L3 情景案例自动导出明文视图 `data/memory_views/SEMANTIC_MEMORY.md` 与 `EPISODIC_CASES.md`；
  - `review_console.py` 内置「**记忆中心 (Memory)**」页面及 `/api/memories/*` 接口，支持在线查看明文、多项目写入、归档与合并召回测试。

### 8. 高并发批处理与预算熔断
- `AsyncBatchRunner`（`scripts/run_batch.py`）按 SKU 并发执行。同一批次的 SKU 输出目录必须唯一。续跑时只跳过当前引擎已完成且通过的商品（`skipped_passed`）。强制重跑失败或中断后，下一轮会重试该商品。
- 升级后，缺少签名或仍使用旧签名的 DAG 结果可能重新生成并产生费用。续跑会核对商品、质检配置、检查点和交付文件。交付文件完整且输入与策略不变时，已验收的人工文案可直接复用。文件缺失或为空时会重跑该 SKU。文案文件与检查点不一致时，普通续跑会停止该 SKU，留待审校台核对。强制重跑可能覆盖原有文案。
- `--max-budget-usd` 控制本次批处理是否启动新 SKU。已完成、失败和运行中的 SKU 已记录的估算费用合计达到阈值时，后续 SKU 标记为 `skipped_budget_cap`。已启动的任务会继续执行，最终费用可能超过阈值。预算必须是非负有限数值，旧版 `DesignAgentRuntime` 不支持正数预算。

---

## 目录结构

```text
public_agent/
├── docs/                            # 系统架构图与技术设计文档
│   ├── ARCHITECTURE.md              # 系统全景架构图（Mermaid）与代码模块索引
│   └── LOVART_REVERSE_ENGINEERING.md # Lovart 2.0 逆向调研拆解与架构借鉴对照
├── skills/                          # 声明式品类 / 活动 / 风格 SKILL.md 与核心参考文档
├── knowledge_base/                  # 企业知识库资产（YAML 数据表目录 + Markdown 领域指南）
│   ├── data_catalog/                # 核心数据表词典（字段类型、可信度等级、主键与避坑规范）
│   └── domain_guides/               # Coupang 合规规范与人群/视觉条件化手册
├── src/public_agent/
│   ├── schemas.py                   # 全局数据契约（EvidenceFactSheet / CriticVerdict / Lineage）
│   ├── coupang_pack.py              # Coupang 商品包与评论解析
│   ├── planner.py                   # 动态 DAG 规划、拓扑分层与 ReAct 决策器
│   ├── orchestrator.py              # DAGReActOrchestrator 与 ThreadOrchestrator
│   ├── batch_runner.py              # 多 SKU 异步批处理、断点续跑与预算熔断
│   ├── runtime.py                   # 单品运行器（兼容层）
│   ├── review_console.py            # 轻量 Web 审校台、Harness 治理与记忆中心 (/api/memories/*)
│   ├── judge/                       # 独立三模态可插拔 Auto-Judge 子系统
│   │   ├── operators.py             # 视觉算子注册与成本分层短路管线
│   │   ├── l1_operators.py          # 文本 & 视觉 L1 轻量算子包（AC词库/语义去重/负面覆盖/曝光/NSFW）
│   │   ├── text_judge.py            # 文本 Auto-Judge 与 AB/BA Pairwise 裁判
│   │   ├── image_judge.py           # 图像 Auto-Judge（OCR 防火墙 / Rubric / CoVe / Pairwise）
│   │   ├── video_judge.py           # 视频 Auto-Judge（FFmpeg 静音探针 / 5 帧漂移 / VLM Rubric）
│   │   ├── critics.py               # 确定性文本核验、OCR 语义差异检测与底层校验
│   │   ├── video_critic.py          # FFmpeg 静音剥离、5 帧 Contact Sheet 与帧间漂移
│   │   └── text_eval_suite.py       # Coupang 文本黄金校准评测集
│   ├── tools/                       # 工具沙箱、OpenAI 工具协议、模型路由与多模态网关
│   │   ├── registry.py              # UnifiedToolRegistry（OpenAI tools 注册/导出/多轮 Loop + 内置全套工具）
│   │   ├── model_router.py          # 文本(含 cfm) / 图像 / I2V 视频多模型路由与 CostAccumulator
│   │   ├── media_gateway.py         # OpenAI 兼容多端点网关（OpenLux + 内部 Qwen 3.5 cfm）与 ComfyUI/SmallModel
│   │   └── vector_layout.py         # Track A 避让前景 Mask 韩文矢量排版引擎
│   ├── memory/                      # 记忆存储、多项目明文记忆与多轮会话状态管理
│   │   ├── store.py                 # WorkingMemory 与 SQLite LongTermMemoryStore（L2/L3 明文自动导出）
│   │   ├── project_memory.py        # ProjectMemoryStore（多项目并发读写、优先级覆盖与 entries/*.md 双向同步）
│   │   └── session.py               # ThreadSessionStore、ask_human 挂起恢复与 SSE 事件总线
│   ├── sop/                         # 业务 SOP 契约、编译与 Skill 引擎
│   │   ├── spec.py                  # 统一多模态评估契约（Text / Image / Video）与最严并集合并
│   │   ├── compiler.py              # 人工 SOP 文档 -> SKILL.md 离线编译器
│   │   ├── skill_engine.py          # 渐进式 Skill 路由、OpenAI Skill 注册/导出与 SkillPolicyGuard 沙箱
│   │   └── skill_evolver.py         # L4 离线 Skill 演进与 Diff 审批
│   ├── harness/                     # Harness 演进、评测探针与底模升级适配
│   │   ├── genome.py                # 不可变内核 + 可剪枝 Crutch + DGM Pareto Archive
│   │   ├── eval_suite.py            # L0 门禁与 6 项视觉黄金探针能力指纹评测
│   │   ├── model_upgrade_adapter.py # 新底模 Pareto 路由切换与 Leave-One-Crutch-Out 剪枝
│   │   └── rsi_proposer.py          # GEPA 轨迹去噪与 Harness 演进提案器
│   ├── agents/                      # 商品理解与用户画像个性化代理
│   │   ├── schemas.py               # ItemUnderstandingResult / CandidateAudienceSegment / UserProfileResult / PersonalizationBrief
│   │   ├── item_agent.py            # ItemUnderstandingAgent（卖点提纯 + 候选目标人群产出，支持纯文本降级）
│   │   └── profile_agent.py         # UserProfileAgent（用户兴趣画像 + 人群/商品对齐条件化）
│   └── kb/                          # 企业知识库与数据目录引擎
│       ├── schemas.py               # DataColumnSpec / DataTableSpec / KnowledgeDoc / KBSearchHit
│       └── store.py                 # KnowledgeBaseRegistry（渐进式索引 / 中韩英双语检索 / 按角色召回）
├── scripts/                         # 命令行入口（批处理、SOP 编译、审校台、校准、模型适配等）
└── tests/                           # 离线单元测试与端到端回归测试，覆盖批处理记账和断点续跑
```

---

## 环境安装与模型配置

要求 Python `>= 3.9`：

```bash
cp .env.example .env
python3 -m venv .venv
.venv/bin/python -m pip install -e ".[dev]"
.venv/bin/python -c "import public_agent; print(public_agent.__file__)"
```

安装包名和 Python 导入名统一为 `public_agent`。升级时请在新虚拟环境中安装，并将下游导入改为 `from public_agent...`。例如 `from public_agent.batch_runner import AsyncBatchRunner`。

如需复用旧版五种版式的对比图，请先备份原目录，再将对应输出目录改名为 `data/outputs/head_to_head_5archetypes_public_agent/`。如果目标目录已存在，请先核对样本，避免覆盖。

### 接入内部 Qwen 3.5（`cfm`）与分角色模型配置

在 `.env` 中可将 Planner、文本生成与文本质检独立指向内部 `cfm` OpenAI 兼容服务（支持与 OpenLux 图像/视频模型混用，也支持纯 `cfm` 免 `OPENLUX_API_KEY` 启动）：

```dotenv
# 内部 Qwen 3.5 部署的 cfm API
CFM_BASE_URL=http://your-internal-cfm-host:8000/v1
CFM_API_KEY=                       # 内部免鉴权可留空
CFM_MODEL=cfm
CFM_SERVED_MODEL=cfm               # 若服务端 --served-model-name 不同可覆盖
CFM_ENABLE_THINKING=false          # 控制 Qwen 3.5 chat_template_kwargs.enable_thinking
CFM_SUPPORTS_VISION=false          # 若为多模态 VL 版本设为 true

# 分角色模型绑定（支持按需分别指定）
PLANNER_MODEL=cfm
TEXT_LLM_MODEL=cfm
TEXT_JUDGE_MODEL=cfm
USE_OPENAI_TOOL_CALLING=true       # 开启 OpenAI 原生 tools / tool_choice 路由与规划
LLM_FALLBACK_MODELS=               # 留空禁止跨网回退外部模型
```

---

## 常用命令

### 1. 运行全量单元测试（零外部 API 消耗）
```bash
.venv/bin/pytest -v
```

### 2. 启动轻量审校台与记忆中心（Web Console）
```bash
.venv/bin/python scripts/run_review_console.py --host 127.0.0.1 --port 8787
```

### 3. 编译业务 SOP 为声明式 `SKILL.md`
```bash
.venv/bin/python scripts/import_sop.py \
  --sop-file path/to/business_sop.md \
  --skill-name sop-my-category \
  --skills-root skills \
  --llm-model cfm
```

### 4. 单商品多模态执行与多 SKU 批量生产
```bash
# 单条复杂需求动态 DAG 执行（可选 --planner-model / --text-model / --use-openai-tool-calling）
.venv/bin/python scripts/run_complex_prompt.py --planner-model cfm --text-model cfm

# 多 SKU Coupang 批处理（启用 L1 算子 + 断点续跑 + 预算熔断）
.venv/bin/python scripts/run_batch.py \
  --packs-root /path/to/coupang_packs \
  --output-root data/batch_outputs \
  --concurrency 4 \
  --max-budget-usd 5.0
```

### 5. 多商品视觉评测与 Auto-Judge 校准

[多品类评测指南](docs/benchmark.md)介绍如何配置商品、划分开发集 / 回归集 / 独立保留集，以及用同一裁判比较模型或 Harness 版本。下面的命令只使用合成图片，在本地检查尺寸、画幅和像素方差。

```bash
D=data/outputs/benchmark-demo
.venv/bin/python scripts/make_benchmark_demo.py --output-dir "$D"
.venv/bin/python scripts/run_benchmark.py --dataset "$D/dataset.yaml" \
  --baseline-dir "$D/baseline" --candidate-dir "$D/candidate" \
  --output-dir "$D/regression"
```

默认评测回归集。打开 `$D/regression/report.md` 查看整体和分品类的改善、退步及配对覆盖数。每次运行请使用新的报告目录。

图像裁判校准可先用 `scripts/calibrate_auto_judge.py --dataset ... --labels ... --check-only` 离线核验标注。无参模式依赖历史 15 张本地图片。实际图像校准和文本校准（`scripts/calibrate_text_auto_judge.py --with-l1`）会调用模型。

### 6. 底模升级适配与 Harness 离线演进

下面两条命令会调用模型。使用新评测集时，给对应脚本同时传入 `--dataset dataset.yaml --sku-id 开发集商品ID`。省略这两个参数可沿用历史样本。

```bash
# 新底模能力画像、Pareto 路由更新与过时拐杖剪枝
.venv/bin/python scripts/adapt_new_model.py \
  --candidate-model gpt-image-2.6-sunburst \
  --max-budget-usd 1.50

# 离线 GEPA 轨迹聚类与 Harness 演进提案
.venv/bin/python scripts/run_rsi_cycle.py --propose-additive --min-failures 2 --min-positive 2
```

---

## 相关文档

- [核心库与下游应用的单向集成约定](docs/downstream-integration.md) · [下游 Agent 工作单](docs/downstream-agent.md)
- [系统全景架构图（docs/ARCHITECTURE.md）](docs/ARCHITECTURE.md)
- [Lovart 2.0 逆向调研与架构借鉴报告（docs/LOVART_REVERSE_ENGINEERING.md）](docs/LOVART_REVERSE_ENGINEERING.md)
- [Harness 演进与底模升级适配设计（docs/Harness_RSI_and_Model_Upgrade_Architecture.md）](docs/Harness_RSI_and_Model_Upgrade_Architecture.md)
- [无头多模态框架设计蓝图（docs/public_agent_framework_blueprint.md）](docs/public_agent_framework_blueprint.md)
- [多模态设计 Agent 架构调研报告（docs/AIGC_Design_Agent_Architecture_Report.md）](docs/AIGC_Design_Agent_Architecture_Report.md)
