# Lovart Replica — Headless Multimodal Design Agent Engine

去画布、纯无头、质量优先的自研多模态设计 Agent 引擎（原生 Python 异步状态机 + 动态复杂 Prompt 拆解 DAG + 受控 ReAct 自主策略切换 + 4 层长短期记忆与 L4 Skill 自进化 + 双轨韩语排版 + 轻量 Web 审校台），首发面向韩国 Coupang `korea-ecommerce-product-pack-v1` 数据包生产 **AI 商品文字字段 + AI 商品图**（可选扩展视频）。

## 渐进式 LLM Skill 路由 + 多 Skill 安全组合（Progressive Disclosure + Multi-Skill Composition）
- **4 大主品类 Skill（`kind: category`，合规锚点确定性锁定）**：
  - `skills/kr-coupang-hair-accessories/SKILL.md`（发饰/抓夹类目）
  - `skills/kr-coupang-beauty/SKILL.md`（美妆护肤类目，内置韩国 MFDS 禁用功效词黑名单）
  - `skills/kr-coupang-fashion/SKILL.md`（服饰箱包类目，严禁编造尺码表/面料比例/产地）
  - `skills/kr-coupang-home-living/SKILL.md`（家居日用类目，严禁编造承重/耐温/KC 与抗菌认证）
- **2 大可叠加 Overlay Skill（`kind: campaign | style`，由 `ProgressiveSkillRouter` 按需路由组合）**：
  - `skills/kr-promo-campaign-poster/SKILL.md`（大促/促销高转化主视觉与绝对化促销禁词拦截）
  - `skills/kr-minimal-editorial-lookbook/SKILL.md`（韩系极简杂志感生活方式/梳妆台视觉规范）
- **最小权限组合策略（`compose_skills`）**：`allowed_tools` 取 `restrict` 技能交集（不可越权），`mandatory_prereads` 与 `category_banned_ko_terms` 取并集，`max_parallel_media` / `max_auto_corrections` 取最小值。

## 核心文档
- [AIGC_Design_Agent_Architecture_Report.md](docs/AIGC_Design_Agent_Architecture_Report.md) — Lovart 2.0 逆向调研与多模态设计 Agent 架构深度研究报告
- [Lovart_Replica_Framework_Blueprint.md](docs/Lovart_Replica_Framework_Blueprint.md) — `lovart-replica` 无头自研框架设计蓝图 v3.0

## 快速开始

```bash
cp .env.example .env  # 填入 OPENLUX_API_KEY
python3 -m venv .venv
.venv/bin/pip install --no-build-isolation --no-deps -e .

# 1. 运行全部 18 项单元测试（零 API 消耗）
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
