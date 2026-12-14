# 多商品视觉对照评测

先用开发集试验，再用固定回归集检查退步。模型、提示词与判定标准冻结后，再打开保留集做最终评估。评测入口只写本次报告和允许保留的图片，既不修改模型路由，也不激活候选版本。

## 在本地跑通一次

在仓库根目录、已激活的虚拟环境中执行。首次安装项目可用 `python -m pip install -e '.[dev]'`。以下示例不需要模型凭据。

```bash
D=data/outputs/benchmark-demo
python scripts/make_benchmark_demo.py --output-dir "$D"
python scripts/run_benchmark.py --dataset "$D/dataset.yaml" \
  --baseline-dir "$D/baseline" --candidate-dir "$D/candidate" \
  --output-dir "$D/regression"
```

示例包含家居、宠物、汽摩配各 3 个合成商品。每个集合各有 3 个不同商品，方便检查分组。查看 `$D/regression/report.md`，应看到 3 对有效结果，家居和宠物各改善 1 项，汽摩配退步 1 项。差异由脚本故意改变画幅产生，仅验证配对和统计。

离线模式只检查出图可读性、尺寸、画幅和像素方差，得分为 0 或 1。它无法判断商品保真度、文字或语义。已有出图按以下相对路径放在两侧目录，文件名大小写应和清单一致。

| 次数 | 每侧的路径示例 |
| --- | --- |
| 默认 1 次 | `demo-bowl/hero.png` |
| `--repeats 2` | `demo-bowl/r1/hero.png`、`demo-bowl/r2/hero.png` |

## 换成自己的商品

复制示例中的 `dataset.yaml`，或建立 YAML / JSON 清单。下方是一个**未分组**的商品片段，自动划分前请补到至少 3 个不同商品族。使用完整的已分组清单时，给每个商品添加 `split` 即可跳过划分步骤。

```yaml
version: "catalog-v1"
products:
  - sku_id: bowl-blue
    family_id: bowl-15cm
    category: pet
    product_json: products/bowl-blue/product.json
    image: products/bowl-blue/reference.png
    visual_inventory:
      item_count: 1
      dominant_colors: [blue]
    probes:
      - probe_id: hero
        archetype: studio_hero
        goal: 单只蓝色宠物碗的方形白底图
        prompt_template: 居中展示参考图中的蓝色碗，保留碗沿和颜色，不添加文字。
        expected_aspect_ratio: "1:1"
        expected_lines: []
        acceptance_criteria:
          - 数量为一只
          - 碗沿形状和颜色与参考图一致
```

- `product_json` 使用现有 Coupang 商品包格式，必须有有效的 `product_id`。文件相对清单定位。商品、图片和标注建议放在仓库外或已忽略的 `data/outputs/`。
- `sku_id` 在整份清单内唯一。每个商品至少有一个探针，`probe_id` 只需在商品内唯一。两类 ID 都会用于文件名。探针继承商品的集合。
- `visual_inventory` 可选，参考图由商品的 `image` 绑定。多参考图任务在探针中设置 `requires_multi_ref: true`，并在商品上提供内容不同的 `extra_person_anchor`。比例请用带引号的字符串。空的 `expected_lines` 表示禁止出现文字。
- 使用同一 `family_id` 标记同款不同色、尺寸和近重复素材。加载时会拒绝商品族、同平台商品 ID、解码后完全相同的参考图或人物图跨集出现。裁切或有损重编码等近重复仍需人工归族。
- 报告中的 `dataset_sha256` 覆盖清单版本、分组、探针和输入文件内容。仅移动目录不影响摘要。更新素材或评测标准时请升级版本并重新跑两侧。

## 划分并冻结三个集合

```bash
python scripts/split_benchmark.py --input catalog.yaml --output dataset.yaml --seed 42
```

脚本按品类组织商品族，用固定种子排序，按商品族数约 60% / 20% / 20% 分配。同一批数据换行序不影响结果。小样本和跨品类商品族可能使各品类的比例偏离目标，请核对覆盖量。输出必须与输入同目录，已有分组或已有目标文件都会被拒绝。首次划分后保存清单，新增商品时保留旧分组，避免把已看过的商品移到保留集。

| 集合 | 用途 | 访问方式 |
| --- | --- | --- |
| `dev` | 迭代提示词、适配底模、分析失败 | `--split dev` |
| `regression` | 以固定商品和标准检查版本变化 | 对照命令默认选择 |
| `holdout` | 版本确定后独立验收 | 必须同时提供 `--split holdout --allow-holdout` |

保留集仅输出整体及分品类汇总，在线生成的临时图片在正常退出时清理。离线输入由使用者保管。分组和显式开关用于防止误用，清单和素材仍在本地可读。不要拿保留集结果反复调参，样本很少的品类还可能从汇总推断出单件结果。

## 比较两套模型或 Harness 配置

只有明确选择 `--live` 才会生成图片并调用 OCR 和视觉裁判，会产生费用。以下命令使用环境中设置的模型名和预算。请确认服务配置、素材授权及预算后再执行。

```bash
python scripts/run_benchmark.py --live --dataset dataset.yaml --split regression \
  --baseline-model "$BASELINE_MODEL" --candidate-model "$CANDIDATE_MODEL" \
  --judge-model "$JUDGE_MODEL" --max-budget-usd "$BUDGET_USD" \
  --output-dir data/outputs/benchmark-live-01
```

两侧默认使用同一基准 Harness。可分别传 `--baseline-genome` 和 `--candidate-genome` 指定 HarnessGenome JSON。比较提示词时保持出图模型相同，比较底模时保持 Harness 相同。评测覆盖 L2 探针生成和对应图型的蓝图提示词，未运行完整业务 DAG。两侧共用参考图、探针目标、评判标准和固定的 OCR / 视觉裁判，禁用模型回退，逐对交替先后顺序。可用 `--repeats N` 观察随机波动。

预算由双方共享。开跑一对前检查两次出图估价，每次出图前再检查剩余额度。裁判实际消耗只能在调用后估算，最终金额可能超过阈值。报告的费用来自本地价目及已返回用量，结算以服务商为准。

## 解读结果

每次运行使用新目录。先看 `report.md` 的有效配对覆盖数和各品类退步，再查 `report.json` 的 `overall`、`by_category` 和非保留集的 `details`。

- 每对由 SKU、探针和重复序号确定。通过率和均分按有效配对等权统计。整单通过率只统计所有配对都完整的 SKU，并要求该侧所有探针和重复次数都通过。
- `delta` 为 Candidate 减 Baseline。通过率在 JSON 中使用 0 到 1 的比例，Markdown 中的变化用百分点表示。`improved` 和 `regressed` 分别统计失败变通过、通过变失败的次数。
- 缺图、无法解码的离线出图、调用异常、裁判证据不完整或预算不足会导致配对不完整。两侧的质量统计一起排除该对，没有配对时返回 `null`。线上模式仍统计已知费用和有耗时记录的尝试，包括失败项，离线费用与耗时留空。
- 退出码 0 表示配对完整，候选仍可能退步。退出码 2 表示参数或数据错误，或报告中 `complete=false`。先处理缺失和异常，再下结论。

## 适配、轨迹分析与人工校准

使用清单时，`scripts/adapt_new_model.py` 和 `scripts/run_rsi_cycle.py` 均需同时传入 `--dataset dataset.yaml --sku-id <开发集商品ID>`。适配和轨迹分析只使用选中的开发集商品，归档按数据集摘要和 SKU 隔离。

图像裁判校准使用独立的人工标注文件，图片路径相对标注文件所在目录。标注只引用所选集合的 SKU 与探针。`gt_tier` 取 1 到 4，`pairs` 可省略，成对偏好可选 `A`、`B`、`tie` 或 `A_or_tie`。以下仅为格式示例。

```json
{
  "cases": [
    {"id": "one", "sku_id": "bowl-blue", "probe_id": "hero", "path": "gold/a.png", "gt_pass": true, "gt_tier": 4}
  ],
  "pairs": [
    {"pair_id": "two", "sku_id": "bowl-blue", "probe_id": "hero", "a": "gold/a.png", "b": "gold/b.png", "gt_winner": "A"}
  ]
}
```

```bash
python scripts/calibrate_auto_judge.py --dataset dataset.yaml --labels labels.json --split dev --check-only
```

`--check-only` 只在本地核验输入。移除该参数会调用模型，校准支持开发集和回归集。旧版抓夹的 6 个探针保留为开发示例，无参校准仍需要本地历史图片和原有标注。
