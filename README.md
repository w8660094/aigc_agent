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

## 核心文档
- [AIGC_Design_Agent_Architecture_Report.md](docs/AIGC_Design_Agent_Architecture_Report.md) — Lovart 2.0 逆向调研与多模态设计 Agent 架构深度研究报告
- [AIGC_Agent_Framework_Blueprint.md](docs/AIGC_Agent_Framework_Blueprint.md) — `aigc_agent` 无头自研框架设计蓝图 v3.0

## 快速开始

```bash
cp .env.example .env  # 填入 OPENLUX_API_KEY
python3 -m venv .venv
.venv/bin/pip install --no-build-isolation --no-deps -e .

# 1. 运行全部 22 项单元测试（零 API 消耗）
.venv/bin/pytest -v

# 2. 单条复杂 Prompt 动态拆解为多步并行 DAG + 自动验证与自主 ReAct 修复（纯图文，不生成视频）
.venv/bin/python scripts/run_complex_prompt.py

# 3. 多 SKU 跨类目批量运行（支持并发信号量、已通过断点跳过与 DLQ 路由）
.venv/bin/python scripts/run_batch.py --packs-root /path/to/coupang_by_category --mode track_a_vector --with-images --concurrency 4

# 4. L4 离线 Skill 自进化 CLI（扫描累计 >=3 个 SKU 复现模式 -> 生成 SKILL.md Diff -> 审批发布）
.venv/bin/python scripts/run_skill_evolve.py scan --min-samples 3
.venv/bin/python scripts/run_skill_evolve.py list

# 5. 启动无画布轻量 Web 审校与 L4 Skill 审批台（http://127.0.0.1:8787）
.venv/bin/python scripts/run_review_console.py --port 8787
```
