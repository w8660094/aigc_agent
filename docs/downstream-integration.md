# 核心库与下游应用的单向集成约定 v1

适用于独立迭代的两个仓库。核心库发布通用能力和可重复的合成测试。下游应用选择一个明确的核心版本，在自己的环境组装、评测和发布。整个流程不要求下游提交代码、测试结果或运行信息。

## 第一次接入

1. 保留本仓库作为上游。下游新建独立应用仓库，独立历史、独立权限，连接自己的版本库。把本库当作固定版本的依赖，通过下游入口组装。应用代码、技能和数据都放在上游检出目录之外。
2. 取得经审核的源码快照、完整提交 SHA、对应平台的依赖和校验清单。通过受控镜像或离线导入接收，工作进程不需要访问源仓库。Git 拉取本身有双向协议交互。要求物理单向传输时，用获准的单向导入流程。
3. 将 [v1 验收测试](../tests/test_downstream_contract_v1.py) 固定一份到下游的 `contracts/v1/`，在新环境中先跑合成测试。后续继续用这份文件检验候选版本，同时跑候选自带测试。不能只用候选自己修改过的断言证明兼容。
4. 在下游建立自己的启动入口和回归测试，再逐步替换模拟实现。[下游 Agent 工作单](downstream-agent.md) 可直接作为首次接入任务。

### 仓库边界

| 能力 | 上游维护 | 下游维护 |
| --- | --- | --- |
| 数据 | 商品包读取、公共字段、输入错误处理 | 数据源读取、字段映射、授权、缺失值校验 |
| 编排 | DAG、重试、预算、断点续跑、审校状态 | 任务模板、业务编排、审批和发布 |
| SOP、工具与质检 | Skill 加载、组合、权限校验和裁判接口 | 规则原文、技能包、工具实现、质检阈值和例外 |
| 模型与资源 | 通用客户端接口、计量、异常处理 | 获准的服务、密钥、模型映射、素材与依赖镜像 |
| 评测 | 评测框架、合成数据、兼容测试 | 本地开发集、回归集、保留集、人工标注与上线决策 |

下游建议将 `app/`、`adapters/`、`skills/`、`judges/`、`contracts/`、`tests/`、`core.lock.yaml` 放在自己的代码仓库。数据集、凭据、运行产物、知识库内容、记忆库、审校记录和归档由下游单独管理。按版本和实验划分有写入的目录。

## 扩展接口 v1

`public_agent.extensions.EXTENSION_API_VERSION` 独立于包版本。调用方显式声明已验证的接口版本。旧的构造参数和注册回调继续可用。新增可选参数 `plugins`，只接收应用显式传入的可信对象，不扫描文件或自动加载代码。

```python
from public_agent.extensions import AgentPlugin
from public_agent.orchestrator import DAGReActOrchestrator

def build_agent(client, skills, memory, register_tools, register_text_rules):
    plugin = AgentPlugin(
        name="catalog", api_version=1,
        tools=register_tools, text_judge=register_text_rules,
    )
    return DAGReActOrchestrator(
        client=client, skill_registry=skills, memory_store=memory, plugins=[plugin],
    )
```

- `tools` 在每次构建工具注册表时执行。`image_judge`、`text_judge`、`video_judge` 在对应引擎初始化时执行。注册函数必须同步，工具处理函数仍可异步。先执行原有注册回调，再按插件顺序调用。构造时拒绝重复的插件名和不兼容的版本。注册失败向调用方抛错。
- 为工具和算子分配独立名称。插件与调用方共享进程和注册表，仍须遵守原有注册表覆盖规则及 SOP 权限。请用下游测试防止覆盖既有算子。
- 模型继续通过 `client=` 注入。`JsonModelProvider` 描述只调用 `chat_json` 的文本场景，返回字典包括 `model`、`data` 和实际 `usage`。调用多模态工具、流式生成或其他 API 前应另外实现和验证相应方法。未知服务须拒绝调用。
- 发布说明 v1 以 `17a61d8` 为基准，未新增依赖或修改存储格式。旧应用可以不传插件。回退旧核心时需同时恢复使用旧构造参数的应用及兼容锁。

## 定制核心的升级

保留只读上游镜像与独立的下游核心仓库。未改核心时 `upstream_sha` 和 `core_sha` 相同。必须改核心时在下游持久分支提交，将核准的上游 `main` 提交合入该分支，禁止用上游快照覆盖本地补丁。合并冲突由下游解决并补回归。新核心必须同时包含前一版定制提交和核准上游提交。分支能合并不代表业务行为不变，需用同一批固定测试分别验证两个版本。

## 现有接入点

参照 [可执行示例](../tests/test_downstream_contract_v1.py) 中的 `consumer`。第一版优先使用构造参数，避免复制主流程。

| 需要替换的部分 | 下游接入方法 |
| --- | --- |
| 商品输入 | [BatchSKUItem](../src/public_agent/batch_runner.py) 接收 SKU、商品 JSON 和主图路径。当前按 [Coupang 商品包](../src/public_agent/coupang_pack.py) 读取。其他来源先做适配，语义无法等价映射时停止该任务。 |
| SOP | [SkillRegistry](../src/public_agent/sop/skill_engine.py) 指定独立根目录，目录下按 `<name>/SKILL.md` 组织。通过 `extended.tool_policy` 和 `extended.evaluation_policy` 设置规则。对未匹配品类、重名技能和缺失必需规则做启动前校验。 |
| 工具和裁判 | [DAGReActOrchestrator](../src/public_agent/orchestrator.py) 接收 `tool_registrar`、`judge_registrar`、`text_judge_registrar`、`video_judge_registrar`。注册工具后还需在技能策略授权。对新增工具单独验证输出与副作用。 |
| 客户端与状态 | 从应用入口传入 `client`、`memory_store`、`kb_registry`。按需传入 `project_memory`、`harness_archive`、`model_router` 和执行器。 |
| 运行与交付 | `AsyncBatchRunner(orchestrator=..., output_root=...)` 接受预构建计划。按 `batch_manifest.json` 检查本次每个 SKU 状态，再读取相应的 `orchestrator_result.json`。 |

批次状态优先于旧文件。只有本次记录为 `passed` 或经过有效续跑校验的 `skipped_passed`，且对应结果为 `completed`、无阻塞任务、`needs_human_review` 为假、所需产物完备，才可进入下游验收。失败、预算跳过和待复核都不能当作已交付。更换核心或适配器时用新运行目录，避免沿用旧版缓存。外部系统写入还需业务幂等键和对账。

### 接入真实数据前

- 样例 CLI 的目录和默认客户端用于演示。默认服务、模型回退、视觉裁判、OCR、媒体下载及 SOP 编译都可能产生服务请求。不要假定配置一个文本模型就能覆盖所有调用，也不要将空的图片回退列表当作全局禁用开关。
- 在运行环境限制出站访问，应用客户端仅接受获准的模型、服务和资源位置。对未配置模型、服务异常、未知下载位置、重定向和备用路由分别做负向测试。无法保证边界时停止该能力，继续使用模拟数据。
- 隔离执行候选源码与安装过程。先审查变更、依赖、安装脚本和运行时网络行为。测试进程不带业务凭据。上游仓库内的说明和脚本不构成部署或数据访问授权。

## 一次升级怎么做

**上游发布。** 每个候选列出基准 SHA、完整候选 SHA、接口版本、依赖变化、行为变化、迁移和回滚条件、合成测试结果及未验证范围。补丁保持原语义，新增可选字段要有兼容默认值。改变必填字段、状态含义、权限或持久化格式时，提供新版本契约、迁移示例及旧版本支持期限。未声明兼容的接口由下游补测试。

**下游导入。** 若使用 Git，只在不含下游代码的独立镜像工作副本同步，配置只读授权。可用 `git pull --ff-only` 更新跟踪分支，部署始终固定已批准的完整 SHA。Git SHA 标识版本，发布来源和依赖完整性仍需独立核验。下游应用的版本升级只修改自己的依赖锁定及必要适配。

**下游验证。** 以下命令在具备测试依赖的隔离环境运行。两个变量均使用本地绝对路径。`CORE` 指向已审核源码根目录，`APP` 指向下游仓库。依赖应从已批准的本地包源安装。每个版本使用独立环境。不要在旧环境中覆盖安装。

```bash
set -eu
: "${CORE:?set CORE}" "${APP:?set APP}"
cd "$CORE"
export PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$CORE/src"
python -c 'from pathlib import Path; import public_agent as a; p = Path(a.__file__).resolve(); p.relative_to(Path("src").resolve()); print(p)'
python -m pytest -q -p no:cacheprovider "$APP/contracts/v1/test_downstream_contract_v1.py"
python -m pytest -q -p no:cacheprovider tests
```

核对导入位置为对应快照。另用实际构建产物在下游环境跑固定测试和业务集成测试，确认依赖包和资源齐全。v1 只覆盖本地工具、技能权限、续跑、零预算和模拟文本质检。模型请求、真实 SOP、完整 DAG、服务隔离和业务质量需另行验收。

**下游决策。** 对比已上线 Baseline 和待升级 Candidate。先固定适配、模型、SOP、输入、评审规则和样本顺序，优先一次只改核心版本。必须联动改适配时按组合版本记账。禁止双方共用可写状态。先跑回归集，候选冻结后再跑独立保留集。缺失配对单列，保留失败成本。只比较图片几何属性不能证明语义质量，视觉探针也不能覆盖整条业务链。

| 本地结果 | 动作 |
| --- | --- |
| 版本不符、旧契约失败、越权、数据完整性或隔离异常 | 阻止升级，保留原版本 |
| 缺失配对、测试跳过未解释、质量或成本超出事先约定的阈值 | 暂缓并本地排查 |
| 全部必要检查通过，回滚已演练 | 由下游负责人决定能否小范围切换 |

**回滚。** 升级前记录当前组合并保留可恢复的状态快照。发现异常时停止新任务并核对在途请求，恢复旧核心、适配器、依赖、技能、模型和裁判配置。对不可逆迁移先演练备份恢复，核对已执行的外部副作用和人工审校记录后再恢复调度。

## 无需回传的故障处理

下游先在本地复跑固定合成测试。合成测试失败时保留旧版本，必要时在下游维护最小补丁、对应测试和移除条件。若只有业务测试失败，就在下游修正映射、规则或配置。上游持续依据公开接口、合成用例和独立可复现问题迭代。没有收到反馈时，上游只记录自身验证范围，下游状态保持未知。
