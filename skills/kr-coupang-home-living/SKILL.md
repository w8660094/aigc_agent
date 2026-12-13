---
name: "kr-coupang-home-living"
title: "韩国 Coupang 家居日用类目 AI 商品字段与多模态素材生成"
description: "面向 korea-ecommerce-product-pack-v1 家居/收纳/厨具/生活百货数据包，锁定外观结构与件数，严禁编造承重/耐温/尺寸/抗菌认证，输出韩系暖木极简主图与居家场景图。"
version: "1.0.0"
namespace: "industry"
category_match:
  - "생활용품"
  - "홈인테리어"
  - "주방용품"
  - "수납"
  - "정리"
  - "욕실"
  - "청소"
  - "침구"
  - "조명"
  - "가전"
  - "문구"
extended:
  typography_modes_supported:
    - "track_a_vector"
    - "track_b_native"
  default_typography_mode: "track_a_vector"
  category_banned_ko_terms:
    - "99.9% 항균"
    - "KC 인증"
    - "식약처 인증"
    - "내열 온도"
    - "최대 하중"
    - "BPA 프리"
    - "영구 사용"
    - "방수 100%"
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

# 韩国 Coupang 家居日用类目 AI 字段生成规范

## 适用场景
输入 `korea-ecommerce-product-pack-v1` 家居收纳、厨具、卫浴、文具日用单品包，生成自然可信的韩语家居卖点文案与韩系原木/暖白质感产品主图与居家使用场景图。

## 步骤
1. 仅从 `title + attributes + selected_options + 本地主图` 提取客观事实。
2. 调用 `curate_references` 锁定外观结构、组件件数、表面材质质感与配色。
3. 生成结构化韩语文字字段（自然 `해요체`），严禁编造尺寸（cm/mm）、容量（ml/L）、承重（kg）、耐温范围及未证实的安全认证（KC 인증 / BPA 프리 / 99.9% 항균）。
4. 先读 `references/image/prompt-rewrite.md`，再并行生成干净明亮棚拍主图与韩系暖光原木家居生活场景图。

## 决策规则
- 产品几何结构、开孔/卡扣/组件数量与配色必须与参考图严格一致。
- 缺失详情图时严禁编造任何数值型规格、承重或安全认证。

## 默认设置
<!-- skill:defaults -->
- 文案语言: ko-KR
- 敬语风格: 해요체
- 默认出图比例: 1:1
- 默认排版轨道: track_a_vector

## 交付标准
- 零安全认证/数值规格幻觉，家居场景光影自然、产品主体突出且零变形。
