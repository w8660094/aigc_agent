---
name: "kr-coupang-fashion"
title: "韩国 Coupang 服饰箱包类目 AI 商品字段与多模态素材生成"
description: "面向 korea-ecommerce-product-pack-v1 服饰/鞋包/时尚配饰数据包，锁定版型、面料纹理与色彩，禁止编造尺码表与面料比例，输出韩系极简主图与穿搭场景图。"
version: "1.0.0"
namespace: "industry"
category_match:
  - "패션의류"
  - "여성의류"
  - "남성의류"
  - "가방"
  - "신발"
  - "모자"
  - "지갑"
  - "양말"
  - "티셔츠"
  - "원피스"
  - "팬츠"
  - "자켓"
  - "패션잡화"
extended:
  typography_modes_supported:
    - "track_a_vector"
    - "track_b_native"
  default_typography_mode: "track_a_vector"
  category_banned_ko_terms:
    - "100% 면"
    - "천연 가죽"
    - "방수 기능"
    - "구김 없는"
    - "보풀 안 생기는"
    - "체형 완벽 보정"
    - "국내 제작"
    - "프리사이즈 44-77"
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
    enforcement: "enforce"
    mode: "restrict"
    max_parallel_media: 5
    max_auto_corrections: 2
---

# 韩国 Coupang 服饰箱包类目 AI 字段生成规范

## 适用场景
输入 `korea-ecommerce-product-pack-v1` 服饰、鞋包、帽饰等时尚单品包，保持产品版型、车线、五金件与面料肌理完全不变，输出韩系高转化电商文案与棚拍/穿搭陈列图。

## 步骤
1. 解析 `title + attributes + selected_options`，仅引用已证实的颜色、季节、材质与版型字段。
2. 调用 `curate_references` 锁定廓形、领口/口袋/拉链/扣具位置、图案与色彩。
3. 生成结构化韩语文字字段（自然 `해요체`），严禁臆测具体尺码厘米数、身高体重推荐、未证实的面料百分比（如 100% 棉/真皮）或产地（국내 제작）。
4. 先读 `references/image/prompt-rewrite.md`，再并行生成韩系干净浅灰/米白棚拍主图与自然光衣帽间/出行搭配陈列图。

## 决策规则
- 严禁改变服饰/箱包的剪裁轮廓、扣具五金数量、颜色深浅与印花图案。
- `country_of_origin` 为空时严禁写入韩国制造（국내 제작 / Made in Korea）。
- 未提供尺码表时严禁输出 44-77、S/M/L 身高体重推荐或具体衣长肩宽。

## 默认设置
<!-- skill:defaults -->
- 文案语言: ko-KR
- 敬语风格: 해요체
- 默认出图比例: 1:1
- 默认排版轨道: track_a_vector

## 交付标准
- 零面料/尺码/产地幻觉，服饰箱包版型与五金细节与参考图 100% 一致。
