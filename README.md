# aigc_agent — Headless Multimodal Design Agent Engine

去画布、纯无头、质量优先的自研多模态设计 Agent 引擎（原生 Python 异步状态机 + 动态复杂 Prompt 拆解 DAG + 受控 ReAct 自主策略切换 + 4 层长短期记忆与 L4 Skill 自进化 + 双轨韩语排版 + 轻量 Web 审校台），首发面向韩国 Coupang `korea-ecommerce-product-pack-v1` 数据包生产 **AI 商品文字字段 + AI 商品图**（可选扩展视频）。

## 核心能力（已实现并实测对标 Lovart 2.0）
- **渐进式 LLM Skill 路由 + 多 Skill 最小权限组合（`ProgressiveSkillRouter` + `compose_skills`）**：
  - 4 大主品类 Skill（`kind: category`，合规锚点确定性锁定）：`kr-coupang-hair-accessories`、`kr-coupang-beauty`（MFDS 禁词）、`kr-coupang-fashion`、`kr-coupang-home-living`。
  - 2 大可叠加 Overlay Skill（`kind: campaign | style`）：`kr-promo-campaign-poster`、`kr-minimal-editorial-lookbook`。
  - 最小权限组合：`allowed_tools` 取 `restrict` 交集，合规黑名单与必读预检取并集，并发与重试上限取最小值。
- **P0 核心引擎能力**：
  - 动态插件化工具注册中心（`UnifiedToolRegistry.register_tool` / `register_comfy_workflow` / `register_small_model_tool`）。
  - 多模型能力目录动态路由与单步成本计量（`ModelCatalogRouter` + `CostAccumulator`）。
  - 无源图两阶段纯 T2I `shared_anchor` DAG（Stage-1 `/v1/images/generations` → Stage-2 并行 I2I）与多参考图分角色绑定（`product`/`style`/`logo`/`model`）。
- **P1 多轮交互与实时可观测性**：
  - 持久化多轮会话状态机（`ThreadOrchestrator` + `ThreadSessionStore` + 跨轮 `one_id` 资产索引）。
  - 结构化 `ask_human` 挂起与人工答复恢复（Suspend & Resume）+ 无头 `touch_edit` 局部微调。
  - 实时 SSE 事件总线（`SessionEventBus`）与 FastAPI `/api/threads*` + `/api/threads/{thread_id}/events` 接口。
- **RSI 递归自我提升 Harness & 基模升级低成本快速适配**：
  - **可进化基因库 + DGM 经验 Pareto 档案（`harness_genome.py`）**：严格分层“不可变工程不变量”与“可拆卸外骨骼（`CrutchModule(prunable=True)` + `ControlKnobs`）”，按 `(model_key ↔ genome_id)` 成对绑定，模型回退时自动恢复对应最优支架。
  - **三层成本门控黄金探针评测集（`eval_suite.py`）**：L0 确定性零成本门禁（\$0）+ L2 6 项高区分度视觉能力探针（全图文零视频、硬预算熔断），自动产出 `ModelCapabilityFingerprint`。
  - **数据驱动 Pareto 路由矩阵 + 基模升级减法裁剪（`model_upgrade_adapter.py`）**：新基模上线后通过 `scripts/adapt_new_model.py` 自动完成“能力画像 → 零代码路由切换 → Leave-One-Crutch-Out 减法卸载过时拐杖”，单次完整适配 `< $1.50` / `< 5 分钟`。
  - **GEPA 噪声过滤 + Meta-Harness RSI 提案器（`rsi_proposer.py`）**：`scripts/run_rsi_cycle.py` 自动剔除 503/超时等基建噪声、聚类高频失败与正向高分轨迹（蒸馏可复用 Workflow Skill），候选基因经 L0 门禁后进入 Web 审校台人工审批/一键回滚（`/api/harness/*`）。

## 核心文档
- [ARCHITECTURE.md](docs/ARCHITECTURE.md) — **当前最新系统全景架构图**（含 4 张 GitHub 原生 Mermaid 架构/流水线/时序图与全模块代码索引）
- [AIGC_Design_Agent_Architecture_Report.md](docs/AIGC_Design_Agent_Architecture_Report.md) — Lovart 2.0 逆向调研与多模态设计 Agent 架构深度研究报告
- [AIGC_Agent_Framework_Blueprint.md](docs/AIGC_Agent_Framework_Blueprint.md) — `aigc_agent` 无头自研框架设计蓝图 v3.0
- [Harness_RSI_and_Model_Upgrade_Architecture.md](docs/Harness_RSI_and_Model_Upgrade_Architecture.md) — 递归自我提升 Harness（RSI）与基模升级低成本快速适配架构设计

## 快速开始

```bash
cp .env.example .env  # 填入 OPENLUX_API_KEY
python3 -m venv .venv
.venv/bin/pip install --no-build-isolation --no-deps -e .

# 1. 运行全部 40 项单元测试（零 API 消耗）
.venv/bin/pytest -v

# 2. 单条复杂 Prompt 动态拆解为多步并行 DAG + 自动验证与自主 ReAct 修复（纯图文，不生成视频）
.venv/bin/python scripts/run_complex_prompt.py

# 3. 多 SKU 跨类目批量运行（支持并发信号量、已通过断点跳过与 DLQ 路由）
.venv/bin/python scripts/run_batch.py --packs-root /path/to/coupang_by_category --mode track_a_vector --with-images --concurrency 4

# 4. 新基模上线一键低成本快速适配（能力指纹 -> Pareto 路由重算 -> 减法卸载过时拐杖 + Pairwise AB/BA 盲测仲裁）
.venv/bin/python scripts/adapt_new_model.py --candidate-model gpt-image-2.6-sunburst --max-budget-usd 1.50

# 5. 多模型 × 多图型大规模 RSI 基准测试 & 混合 AutoJudgeEngine 校准验证
.venv/bin/python scripts/calibrate_auto_judge.py
.venv/bin/python scripts/run_multimodel_rsi_benchmark.py

# 5. 离线 GEPA 轨迹去噪 + Meta-Harness RSI 提案与正向 Workflow Skill 蒸馏
.venv/bin/python scripts/run_rsi_cycle.py --propose-additive --min-failures 2 --min-positive 2

# 6. L4 离线 Skill 自进化 CLI（扫描累计 >=3 个 SKU 复现模式 -> 生成 SKILL.md Diff -> 审批发布）
.venv/bin/python scripts/run_skill_evolve.py scan --min-samples 3
.venv/bin/python scripts/run_skill_evolve.py list

# 7. 启动无画布轻量 Web 审校、Harness 基因治理与 L4 Skill 审批台（http://127.0.0.1:8787）
.venv/bin/python scripts/run_review_console.py --port 8787
```

## Business SOP Adaptation (Text + Image Unified Contract)

Every business vertical can define **both generation standards and evaluation standards** in a single `SKILL.md` (`extended.evaluation_policy` + Markdown body), governing both **text deliverables** (`title`, `usp`, `product_summary`, `review_summary`, etc.) and **visual archetypes** (`hero_multi_item`, `callout_tag`, `infographic`, `tryon`, etc.):

- **SOP Spec (`src/aigc_agent/sop_spec.py`)**: `SOPEvaluationPolicy` (`TextTaskEvalSpec` + `VisualEvalSpec`) with least-privilege / strictest-union merging across multi-skill compositions (`compose_skills`).
- **Text Auto-Judge (`src/aigc_agent/text_auto_judge.py`)**: Pluggable cost-tiered `TextJudgeOperatorRegistry` + `TextAutoJudgeEngine` (`L0` $0 deterministic hard-veto short-circuit for length/items/language/banned terms/PII/grounded numbers/USP Jaccard dedup -> custom `L1` operators -> `L2` 5-dim semantic Rubric + SOP semantic hard vetoes).
- **Image Auto-Judge (`src/aigc_agent/auto_judge.py` & `judge_operators.py`)**: Pluggable cost-tiered `JudgeOperatorRegistry` honoring `VisualEvalSpec` (`required_aspect_ratio`, `visual_hard_vetoes`, `rubric_criteria`, `rubric_weights`, `pass_score_threshold`).
- **Offline SOP Compiler (`scripts/import_sop.py`)**: Compiles human-authored SOP Markdown/text docs into drop-in `SKILL.md` bundles with round-trip schema validation and explicit reporting of `unmappable_rules` requiring custom Judge operators:

```bash
.venv/bin/python scripts/import_sop.py --sop-file path/to/business_sop.md --skill-name sop-my-category
```

## L1 Judge Operators, Coupang Review Tool, Video Pipeline & Batch Budget Guard

- **Coupang Review Tool (`preprocess_reviews`)**: Built-in `UnifiedToolRegistry` deterministic tool that cleans, deduplicates, PII-redacts, clusters themes, and balances positive/negative Coupang reviews from `EvidenceFactSheet.raw_reviews`.
- **L1 Lightweight Judge Operators (`src/aigc_agent/l1_judge_operators.py`)**: O(N) Aho-Corasick Coupang compliance lexicon veto, semantic char-ngram/embedding USP dedup, `review_summary` recurring negative-theme coverage veto, and visual L1 exposure & NSFW/watermark guards.
- **Text Calibration & Pairwise Judge (`scripts/calibrate_text_auto_judge.py`)**: Calibrates `TextAutoJudgeEngine` (+ L1 operators) against Coupang gold cases (`title`, `usp`, `product_summary`, `review_summary`), plus AB/BA debiased `pairwise_compare_texts()`.
- **Full Video Pipeline (`src/aigc_agent/video_auto_judge.py`, `generate_video`)**: I2V routing (Seedance 2.5 / Wan 2.6 I2V) with automatic `ffmpeg` audio stripping (`-an`), L0 probe/silent hard-veto, L1 5-frame motion/DINOv2 drift guard, and L2 5-dim VLM Temporal Rubric driven by `SOPEvaluationPolicy.video_archetypes`.
- **Orchestrator Batch Runner (`scripts/run_batch.py`)**: Runs multi-SKU Coupang batches on `DAGReActOrchestrator` with checkpoint resume and hard `--max-budget-usd` circuit breaker.
