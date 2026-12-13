---
name: "kr-coupang-hair-accessories"
title: "韩国 Coupang 发饰类目 AI 商品字段与多模态素材生成"
description: "面向 korea-ecommerce-product-pack-v1 发饰/抓夹/头饰数据包，生成零幻觉韩语商品文字字段、双轨 AI 商品图（支持 Track A 无字底图+矢量韩文与 Track B 原生艺术字）及 5 秒轻量展示视频。"
version: "1.0.0"
namespace: "industry"
category_match:
  - "헤어액세서리"
  - "머리핀"
  - "집게핀"
extended:
  typography_modes_supported:
    - "track_a_vector"
    - "track_b_native"
  default_typography_mode: "track_a_vector"
  tool_policy:
    allowed_tools:
      - "read_skill_file"
      - "load_skill"
      - "kb_search"
      - "kb_describe_table"
      - "project_memory_read"
      - "project_memory_write"
      - "curate_references"
      - "preprocess_reviews"
      - "understand_item"
      - "build_user_profile"
      - "align_personalization_brief"
      - "generate_korean_copy"
      - "generate_text_artifact"
      - "generate_image"
      - "edit_image"
      - "touch_edit"
      - "render_vector_overlay"
      - "semantic_ocr_text_edit"
      - "generate_video"
      - "comfy_layer_separation"
    mandatory_prereads:
      generate_image: "references/image/prompt-rewrite.md"
      edit_image: "references/image/prompt-rewrite.md"
      generate_video: "references/video/prompt-rewrite.md"
    enforcement: "enforce"
    mode: "restrict"
    max_parallel_media: 5
    max_auto_corrections: 2
---

# 韩国 Coupang 发饰类目 AI 字段生成规范

## 适用场景
输入 `korea-ecommerce-product-pack-v1` 发饰类目采集包（常见特征：`coverage.status=partial`、缺失 `brand/model/seller_sku`、无详情图、仅 1 张实拍主图），全自动输出可直接入库的韩语文字字段、高转化韩系 AI 商品图与 AI 商品视频。

## 步骤
1. 解析 `product.json`，忽略 Coupang SEO 营销 `description`，仅以 `title + attributes + selected_options + price + 本地主图` 构建 `EvidenceFactSheet`。
2. 调用 `curate_references` 盘点参考图中发饰的准确件数、造型种类、表面工艺（如哑光/亮面）与配色，锁定为唯一视觉锚点。
3. 生成结构化韩语文字字段（`ai_title_ko`, `ai_title_zh`, `ai_summary_ko`, `ai_selling_points_ko`, `ai_video_script_15s_ko`, `missing_data_guard_notes`），严格使用自然 `해요체` 韩语，严禁混入中文或编造未证实参数。
4. 先读 `references/image/prompt-rewrite.md`，再按指定排版轨道（Track A 矢量叠加 / Track B 原生字）并行生成 1:1 极简棚拍主图与韩系梳妆台生活场景图。
5. 经由 VLM 视觉 Critic 验收通过后，先读 `references/video/prompt-rewrite.md`，基于生活场景图生成 5 秒静音展示短视频并执行多帧稳定性检查。

## 决策规则
- 严禁编造缺失字段：不得臆测尺寸（cm/mm）、克重（g）、夹持力度（강력한 고정력）、轻便程度（가벼운 착용감）、材质细分（ABS/아크릴）或四季通用（사계절）。
- `brand` 为空时，原标题中的词元仅作原样保留，不得擅自音译英文或中文品牌名。
- 价格、折扣率、评分与评价数属于实时变动指标，严禁写入图片与视频画面。
- 发饰多件套（如 4 件套）必须严格保持参考图件数与每一件的轮廓/齿纹，增删件数即判质检不通过。

## 默认设置
<!-- skill:defaults -->
- 文案语言: ko-KR
- 敬语风格: 해요체
- 默认出图比例: 1:1
- 默认视频时长: 5s (720p, audio=false)

## 交付标准
- 文字字段 100% 通过 Pydantic Schema、韩语纯净度正则及 Fact-Grounding 终检。
- 主图与场景图均保持 100% 主体件数与造型一致，文字清晰无遮挡。
- 全量产物绑定 `one_id` 血缘并落盘至 `ai_enriched/` 目录。
