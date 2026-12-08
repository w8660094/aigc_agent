# 递归自我提升（RSI）Harness 架构调研与 `aigc_agent` 融合设计方案

> **核心命题**：如何把 **Recursive Self-Improvement (RSI) Harness** 融入当前的 `aigc_agent`，使系统不仅能从失败与成功轨迹中持续自我进化，更能在**底层基模（LLM / VLM / 生图模型）能力升级时，以极低成本（<\$2 / <10 分钟）快速完成重标定与脚手架瘦身**，避免旧护栏变成新模型的性能牢笼。

---

## 1. 2025–2026 前沿研究共识：Harness Engineering 与 RSI 的四大支柱

当前 AI Agent 工程界已形成清晰共识：**$\text{Agent} = \text{Model} + \text{Harness}$**。同一基模在不同 Harness（提示词编译、上下文管理、工具路由、质检与重试控制流）下的表现差异可达 2–3 倍。过去一年落地最成熟的 4 条研究路线，直接决定了我们该如何设计 `aigc_agent` 的 RSI 内核：

| 前沿路线 | 核心机制 | 对 `aigc_agent` 的直接启发 |
| --- | --- | --- |
| **1. Meta-Harness**（2026） | 外环 Meta-Agent 直接拥有文件系统权限，读取完整 Harness 源码、历史执行轨迹（`trace.json`）与评测得分，进行**代码级 + 配置级**进化，而不局限于改几句 Prompt | `aigc_agent` 已经天然落盘 `trace.json` / `lineage.json` / `orchestrator_result.json`，只需把路由表、Prompt 模块、重试策略抽离成可编辑的声明式 **`HarnessGenome`** |
| **2. Darwin Gödel Machine (DGM) & Hyperagents**（Sakana / Meta, 2025–2026） | 放弃形式化数学证明，改为**经验沙箱验证 + 达尔文帕累托档案（Archive）**——保留多条历史优秀变体而非单一贪心覆盖；Hyperagents 进一步让**元进化策略本身也可被进化** | 不做危险的“原地覆盖式自改”，而是建立版本化 `HarnessArchive`，按 **`(质量分, 成本 USD, 延迟, 合规=100%)`** 维护帕累托前沿，零回归风险 |
| **3. GEPA / GEPA-Curator**（2025–2026） | 对历史轨迹做**因果去噪筛选**后再喂给外环进化器，防止把偶发网络抖动或单次样本噪声固化成永久规则 | 补齐我们现有 [skill_evolver.py](file:///Users/zhangxiaowei/.gemini/antigravity/scratch/aigc_agent/src/aigc_agent/skill_evolver.py) 的“仅按计数聚合负样本”局限，加入正向高分蒸馏与噪声过滤 |
| **4. Freehand: The Bitter Lesson Comes to Agent Harnesses**（MSR 等, 2026.12） | **最关键的基模升级法则——“从拐杖到牢笼（From Crutch to Cage）”**：为弱模型硬编码的繁琐规则、拆步串联与上下文强压缩，在基模变强后会沦为限制模型上限、浪费 49% Token 的牢笼 | **RSI 绝不能只做“加法进化”（不断堆规则）！必须内置“减法消融（Scaffolding Pruning）”**：每当新基模上线，自动逐项拆掉旧拐杖做消融测试，能删则删 |

> [!IMPORTANT]
> **面向基模升级的第一性原理**：
> 传统自进化系统最大的死穴是 **“只增不减”**——运行半年、跨越两代模型后，Skill 和代码里堆满了几千行针对旧模型缺陷写的补丁（例如“提醒 Gemini 别漏画第 4 只抓夹”“强制锁 1:1 比例”“强制 Track A 矢量降级”）。当更强的下一代基模到来时，系统不仅没享受到新模型红利，反而被旧补丁拖慢、变贵甚至降质。
> 因此，**兼容基模升级的 RSI = 永久硬不变量锁定 + 声明式可淘汰脚手架 + 自动化能力指纹标定 + 减法消融修剪**。

---

## 2. 架构核心：把 Harness 拆成「永久不变量」与「可淘汰脚手架」

要让基模升级时低成本快速适配，第一步不是写复杂的进化算法，而是先给 `aigc_agent` 的 Harness 做一次**清晰边界切分**：

### 2.1 永久硬不变量（Immutable Invariants — 永不随模型升级删除）
无论底层模型进化到多强，商业合规与系统工程底线永远由确定性代码守住，**禁止 RSI 自动修改或裁剪**：
1. **业务合规与事实防幻觉门禁**（[critics.py](file:///Users/zhangxiaowei/.gemini/antigravity/scratch/aigc_agent/src/aigc_agent/critics.py)）：韩国 MFDS 美妆黑名单、纯韩语防中文回漏、零编造尺寸/克重/价格、品牌防胡乱音译。
2. **最小权限沙箱**（[skill_engine.py](file:///Users/zhangxiaowei/.gemini/antigravity/scratch/aigc_agent/src/aigc_agent/skill_engine.py)）：多 Skill 组合的 `restrict` 交集防越权、必读安全检查。
3. **资产血缘与审计契约**（[schemas.py](file:///Users/zhangxiaowei/.gemini/antigravity/scratch/aigc_agent/src/aigc_agent/schemas.py) / [session.py](file:///Users/zhangxiaowei/.gemini/antigravity/scratch/aigc_agent/src/aigc_agent/session.py)）：`one_id` 全链路血缘、成本计量与人工 DLQ 兜底。
4. **评测集与 Critic 评分标准本身**：严禁 Meta-Agent 篡改评测题与评分器（杜绝 Goodhart / Reward Hacking）。

### 2.2 可淘汰脚手架（Disposable Crutches — 全部声明式外置，供 RSI 增删改）
把当前散落在 Python 代码和 Markdown 中、本质上是在“弥补当前一代基模短板”的策略，全部抽离为一份版本化的 **`HarnessGenome`（`harness/genome.yaml`）**，并且每一条都带上 **`introduced_for_model`** 与 **`prunable: true`** 标签：

| 当前 `aigc_agent` 中的脚手架 | 所属文件 | 为什么它是“可淘汰拐杖”？ | 基模升级后如何自动适配？ |
| --- | --- | --- | --- |
| **多件套强制路由 `gpt-image-2.5-sunburst`** | [model_router.py](file:///Users/zhangxiaowei/.gemini/antigravity/scratch/aigc_agent/src/aigc_agent/model_router.py) | 源于实测 `gemini-3.1-flash-image` 4 件套易漏件 | 新模型跑能力指纹通过 `multi_item_count >= 0.95` 后，路由表自动切换至更快更便宜的新模型 |
| **200–350 字 Visual Director 强制扩写蓝图** | [prompt-rewrite.md](file:///Users/zhangxiaowei/.gemini/antigravity/scratch/aigc_agent/skills/_core/references/image/prompt-rewrite.md) | 弥补当前模型对简短指令版式理解不足 | 新基模原生理解力增强后，消融测试“精简版 80 字蓝图 vs 350 字蓝图”，若得分持平则自动瘦身省 Token |
| **故事线强制串行 Scene 1 → Scene 2** | [planner.py](file:///Users/zhangxiaowei/.gemini/antigravity/scratch/aigc_agent/src/aigc_agent/planner.py) | 防止并行出图人物换衣/换脸 | 若未来模型支持原生单次多帧一致性套图生成，自动切换并行/批量原语，延迟减半 |
| **Track B 失败强制降级 Track A 矢量排版** | [orchestrator.py](file:///Users/zhangxiaowei/.gemini/antigravity/scratch/aigc_agent/src/aigc_agent/orchestrator.py) | 弥补扩散模型韩文小字偶尔拼错 | 当新基模韩文 OCR 一次通过率达到 99%+，自动把默认重试阈值下调、减少额外 OCR 耗时 |
| **L4 历史避坑补丁条款** | `skills/*/SKILL.md` | 针对旧模型频繁幻觉词加的额外 Prompt 警告 | 每条 L4 规则标注 `added_under_model`，基模升级时逐条消融：若删掉后依然 0 违规，**自动归档删除**！ |

---

## 3. 三环 RSI + 基模升级快速适配全景架构

```mermaid
flowchart TD
    subgraph Invariants["不可变底座 (Immutable Invariants)"]
        INV1["合规确定性校验器 (韩语纯度/MFDS/防幻觉)"]
        INV2["Skill 最小权限沙箱 + one_id 血缘审计"]
        INV3["隔离的黄金评测集 (Golden Probe Suite: L0/L1/L2)"]
    end

    subgraph Genome["声明式可进化基因组 (HarnessGenome · YAML/MD)"]
        G1["Model Routing Matrix (能力指纹 -> 帕累托路由)"]
        G2["Prompt & Blueprint Modules (带 prunable 标签)"]
        G3["Control Flow Knobs (并发/重试/串行锚点/降级策略)"]
        G4["Skill Policy & L4 Rules (带 introduced_for_model 标签)"]
    end

    subgraph Loop1["Inner Loop: 在线生产执行 (现有 aigc_agent)"]
        EXEC["DAGReActOrchestrator / ThreadOrchestrator"]
        LOG["落盘 trace.json + lineage.json + cost_summary + 人工审校修改"]
    end

    subgraph Loop2["Middle Loop: 离线因果去噪与实证评估"]
        CUR["GEPA-Curator 轨迹去噪 (过滤网络抖动，聚类真共性正/负模式)"]
        EVAL["分层评测器 (L0 离线单测 $0 -> L1 文本合规 $0.01 -> L2 核心图型 $0.40)"]
    end

    subgraph Loop3["Outer Loop: 双向 Meta-Harness RSI 引擎"]
        ADD["加法进化 Proposer (修补新失败模式 + 正向爆款蒸馏新 Skill)"]
        PRUNE["减法修剪 Pruner (Leave-One-Crutch-Out 消融删除过时拐杖)"]
        ADAPT["基模升级一键适配器 (新模型能力指纹探测 -> 路由重算 -> 批量瘦身)"]
        ARCH["DGM 帕累托档案库 (HarnessArchive: 按 Model 绑定最佳 Genome)"]
    end

    Genome --> EXEC --> LOG --> CUR
    CUR --> ADD
    NEWM["新基模上线 (如 Gemini 4 / GPT-Image 3)"] --> ADAPT
    ADAPT --> PRUNE
    ADD -->|"候选 Genome Diff"| EVAL
    PRUNE -->|"瘦身 Genome Diff"| EVAL
    INV3 -.-> EVAL
    EVAL -->|"仅帕累托支配 & 合规=100%"| ARCH
    ARCH -->|"Review Console 人工审批 / 灰度发布"| Genome
```

---

## 4. 基模升级时的「低成本快速适配协议」（<\$2 / <10 分钟）

当 OpenLux 或其他网关上线新基模（例如 `gpt-image-3.0`、`gemini-4-pro-image`、`claude-sonnet-6`）时，**不需要人工重读文档、不需要肉眼盲猜、也不需要修改 Python 代码**，直接触发一条标准化的 4 步自动化适配流水线：

### Step 1：自动化能力指纹探测（Capability Fingerprinting，耗时 ~2 分钟，成本 ~\$0.40）
对新模型自动运行 **8 条微缩高区分度探针（Golden Probe Suite，零视频）**，构建结构化能力向量 `ModelCapabilityFingerprint`：
1. `single_hero_fidelity`（单品棚拍保真）
2. `multi_item_count_lock`（4 件套抓夹零漏件计数锁定——最能拉模型差距的探针！）
3. `verbatim_ko_copy_compliance`（指定 2 行韩文主副标 + 零编造价格/尺寸）
4. `callout_anchor_precision`（画线 Tag 锚点精准命中黑色主体）
5. `grid_2x2_infographic_ar`（2×2 信息图 1:1 比例锁定 + 5 处韩文 OCR 准确度）
6. `tryon_physical_scale`（模特佩戴比例与发丝自然度）
7. `multi_ref_person_continuity`（双图输入 `[商品图, 场景1人物图]` 跨场景同模特锁定）
8. `latency_and_cost`（P50 延迟 + 单张美元成本）

### Step 2：路由矩阵帕累托自动重算（0 成本，耗时 <1 秒）
- 不再靠工程师手写 `if "callout" in hint: return "gpt-image-2.5-sunburst"`！
- `ModelCatalogRouter` 改为**读取 `harness/model_fingerprints.json`**：对每个图型维度，在满足 `score >= threshold` 的所有模型中自动选择 **Pareto 最优（质量最高或同质量下成本/延迟最低）** 的模型作为 Primary，次优为 Fallback。
- **结果**：新模型上线 2 分钟后，如果它连 4 件套画线图都能拿 `0.95` 且单价更低，系统自动把 `callout_tag` 和 `hero_selling_point` 切换过去，**0 行代码改动**！

### Step 3：自动化脚手架减法消融（Leave-One-Crutch-Out Pruning，耗时 ~5 分钟，成本 ~\$0.80）
针对标记了 `prunable: true` 的高开销脚手架（例如冗长的 Blueprint 段落、历史 L4 避坑条款、多余的重试/预读步骤），按 **单因子消融 + 早停（Early Stopping）** 批量测试：
- 若某条旧拐杖移除后，在 Golden Probe 上 **`Δscore >= -0.01`** 且 **Token 或延迟下降 ≥ 10%** → 标记为 **`OBSOLETE_FOR_MODEL`**，生成**减法清理 Diff**！
- 若移除后得分明显下降（如去掉人物串行锚点后跨场景人物一致性从 `0.92` 跌到 `0.65`）→ 保留该脚手架并刷新其 `verified_needed_on: [new_model]` 有效期。

### Step 4：DGM 帕累托档案归档与一键灰度/回滚（耗时 <1 分钟）
- 每个通过验证的 `(model_set, harness_genome)` 组合作为一个不可变快照存入 `harness_archive/<genome_id>/`（记录完整指纹得分、单 SKU 成本、延迟、Diff 来源）。
- 线上切流支持 **Shadow / 10% Canary 灰度**；如果新模型遭遇供应商降级或波动（比如之前遇到的 Seedream 503），网关自动回落到档案库中对应旧模型的最佳 `HarnessGenome` 快照——**连带恢复当时最适配旧模型的脚手架**，避免“新精简 Harness 跑在旧弱模型上翻车”！

> [!TIP]
> **为什么“Model ↔ Harness 绑定快照”极其关键？**
> 当线上发生模型降级回退（例如新模型限流回退到 `gpt-image-2.5-sunburst` 或 `gpt-image-1.5`）时，普通系统只会换模型但继续用新精简 Prompt，导致旧模型效果骤降；而 **DGM Archive 按 `(Model, Genome)` 成对绑定**，回退模型时同步切回该模型对应的历史最优 Genome，彻底消除降级失真。

---

## 5. 最小改动落地到 `aigc_agent`（精确到代码模块）

好消息是：`aigc_agent` 目前的架构天然为 RSI 做好了 70% 的地基（已有 `trace.json`、`lineage.json`、`CostAccumulator`、动态 `vlm_critique_image`、`SkillSelfEvolver`、FastAPI `review_console.py` 审批台）。只需新增 **4 个轻量模块** + **3 处小改造**：

### 5.1 新增 4 个核心模块
1. **`src/aigc_agent/harness_genome.py`**（约 180 行）
   - 定义 Pydantic 模型 `HarnessGenome`（`genome_id`, `parent_genome_id`, `target_models`, `routing_overrides`, `blueprint_modules: Dict[str, PrunableModule]`, `control_knobs`, `active_skill_patches`）。
   - 定义 `HarnessArchive`（SQLite/JSON 文件化档案库，支持按帕累托前沿查询与一键加载特定 `model_id` 的最优快照）。
2. **`src/aigc_agent/eval_suite.py`**（约 220 行）
   - 内置 **3 级低成本评测漏斗**（严防 RSI 烧钱）：
     - **L0（\$0，1s）**：跑全部 `pytest` 单元测试 + 合规正则回归集（筛选掉 80% 坏改动）。
     - **L1（~\$0.01，15s）**：跑 10 条代表性韩语/多类目文案合规 + Planner DAG 合理性测试。
     - **L2（~\$0.40，90s，零视频）**：跑 6–8 条黄金视觉探针（Try-On / 4件套画线 / 2×2信息图 / 4件套卖点主图 / 跨场景人物连贯 / 色卡对比），用独立固定版本的 VLM Critic + OCR 产出 `ModelCapabilityFingerprint`。
3. **`src/aigc_agent/rsi_proposer.py`**（约 250 行）
   - **GEPA 轨迹去噪器**：扫描 `data/outputs/` 和 `memory.db`，过滤网络超时等非能力噪声，同时提取 **高频失败归因（加法）** 与 **连续高分爆款模式（正向蒸馏）**。
   - **双向 Meta-Proposer**：
     - **加法提议**：针对复现失败，提议更新 `blueprint_modules`、新增 `SKILL.md` 条款、或调整 `control_knobs`；
     - **减法修剪**：定期对 `prunable=True` 模块发起 Leave-One-Crutch-Out 消融，产出瘦身 Diff；
   - **实证验收门禁**：所有提议必须在独立沙箱通过 `L0 → L1 → L2` 且 **Holdout 留出集零退化、合规=100%**，才会推送到 `review_console.py` 的审批列表。
4. **`src/aigc_agent/model_upgrade_adapter.py`** + **`scripts/adapt_new_model.py`**（约 180 行）
   - 一键命令行：`python scripts/adapt_new_model.py --candidate-image-model <new_id> --max-budget-usd 1.5`
   - 自动跑完「能力指纹测试 → 更新路由矩阵 → 对现有可淘汰脚手架执行减法消融 → 生成 Markdown 对比报告与 `HarnessArchive` 候选快照」。

### 5.2 现有 3 个模块的轻量配合改造
- **[model_router.py](file:///Users/zhangxiaowei/.gemini/antigravity/scratch/aigc_agent/src/aigc_agent/model_router.py)**：支持从 `HarnessGenome` + `model_fingerprints.json` 动态加载各图型路由优先级，不再把模型名写死在 `if/elif` 里。
- **[skill_evolver.py](file:///Users/zhangxiaowei/.gemini/antigravity/scratch/aigc_agent/src/aigc_agent/skill_evolver.py)**：升级为双向进化——每条自动写入 `SKILL.md` 的规则都带注释标签 `<!-- crutch:id=... model=... added=... -->`，支持后续自动减法移除；同时补充“正向成功项目 `sample_count >= 3` 自动蒸馏新 Skill”（完整对齐 Lovart Arti 2.0）。
- **[review_console.py](file:///Users/zhangxiaowei/.gemini/antigravity/scratch/aigc_agent/src/aigc_agent/review_console.py)**：新增 `Harness Archive & Model Upgrade` 审批页签，可视化查看新旧模型的能力指纹雷达、每次 RSI 加法/减法 Diff 以及成本/得分变化，一键 Approve / Rollback。

---

## 6. RSI 防失控安全护栏（工程落地必守 5 条红线）

1. **读写隔离（Eval & Invariant Freeze）**：RSI Proposer 只能编辑 `HarnessGenome`（配置/Prompt 模块/Skill 规则/路由权重），**绝对没有权限修改 `critics.py` 合规校验代码、`eval_suite.py` 评测集与 `ToolPolicy` 权限引擎**。
2. **Train / Holdout 物理切分**：外环提议只看线上运行日志与 Train 集；候选 Genome 必须在未见过的 Holdout 黄金探针上实证提分（防止“背题式过拟合”）。
3. **固定裁判锚定（Judge Calibration）**：当更换更强的 LLM/VLM 作为 Critic 时，先用一批人工已标定过好/坏的基准样本（例如我们刚才目检过的 14+6 张真实对照图）校准新裁判与人类的一致率（Cohen's κ / Agreement ≥ 90%），避免“裁判变松导致虚高假进化”。
4. **单次进化硬预算熔断**：每个 RSI 周期或新模型适配任务配置硬上限 `max_budget_usd = 2.0`（结合 `CostAccumulator` 实时中断），彻底杜绝死循环烧 API。
5. **渐进式自治（HITL → Semi-Auto）**：初期所有代码/Skill/路由变更必须经过 `review_console.py` 人工点 Approve 生效；仅在连续 10 次人工采纳率 ≥ 90% 后，才对低风险纯配置类变更（如路由权重与延迟降级）开放自动灰度发布。

---

## 7. 建议分阶段实施路线图

| 阶段 | 核心交付 | 预计改动量 | 验收标准 |
| --- | --- | --- | --- |
| **Phase 1：配置基因组化 + 能力指纹评测器** | `harness_genome.py` + `eval_suite.py`（L0/L1/L2）+ `model_router.py` 改为数据驱动 | ~450 行 | 运行一次 `eval_suite` 在 <\$0.50 内自动输出当前双模型（`gpt-image-2.5-sunburst` / `gemini-3.1-flash-image`）能力指纹与帕累托路由表 |
| **Phase 2：一键基模升级适配器 + 减法消融修剪** | `model_upgrade_adapter.py` + `scripts/adapt_new_model.py` + `HarnessArchive`（Model↔Genome 绑定） | ~350 行 | 模拟接入一个新图像/文本模型，在 <\$1.50 内自动完成指纹标定、路由切换与至少 1 条冗余脚手架消融修剪报告 |
| **Phase 3：双向 Meta-Harness RSI 闭环 + 审校台可视化** | `rsi_proposer.py`（GEPA 去噪 + 加法修复 + 正向蒸馏 + 减法修剪）+ `review_console.py` 审批 UI | ~450 行 | 离线扫描历史失败与高分运行日志，自动产出带 L0/L1/L2 实证得分的候选 Genome Diff，支持一键 Approve / Rollback |

---

> **核心结论**：将 **Meta-Harness + DGM 帕累托档案 + Freehand 减法修剪** 融入 `aigc_agent` 后，我们的系统会从“需要工程师手工调 Prompt 和路由表的静态 Agent”，进化为**“每次基模升级只需花 \$1 跑一遍 8 题指纹与减法消融，就能自动卸载旧拐杖、释放新基模全部上限的自进化引擎”**。
