---
name: "kr-coupang-beauty"
title: "韩国 Coupang 美妆护肤类目 AI 商品字段与多模态素材生成"
description: "面向 korea-ecommerce-product-pack-v1 美妆/护肤/个护数据包，严格遵循韩国 MFDS 化妆品合规要求，生成零幻觉韩语文字字段与双轨韩系美妆主图/场景图。"
version: "1.0.0"
namespace: "industry"
category_match:
  - "뷰티"
  - "스킨케어"
  - "메이크업"
  - "화장품"
  - "선크림"
  - "클렌징"
  - "로션"
  - "크림"
  - "세럼"
  - "립"
  - "헤어케어"
  - "바디"
extended:
  typography_modes_supported:
    - "track_a_vector"
    - "track_b_native"
  default_typography_mode: "track_a_vector"
  category_banned_ko_terms:
    - "치료"
    - "완치"
    - "의약품"
    - "재생"
    - "아토피 개선"
    - "여드름 치료"
    - "피부과 테스트 완료"
    - "저자극 인증"
    - "무자극"
    - "비건 인증"
    - "100% 천연"
    - "주름 완전 제거"
    - "미백 효과 보장"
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

# 韩国 Coupang 美妆护肤类目 AI 字段生成规范

## 适用场景
输入 `korea-ecommerce-product-pack-v1` 美妆/护肤/个护单品数据包，产出严格符合韩国食药处（MFDS）化妆品标示广告规范的韩语文字字段与高质感韩系美妆视觉素材。

## 步骤
1. 仅从 `title + attributes + selected_options + 本地主图` 提取客观事实，忽略营销 `description`。
2. 调用 `curate_references` 锁定瓶身/管体形状、盖子颜色、包装印刷文字与容量形态，**严禁改写或篡改瓶身原有韩文/英文标签**。
3. 生成结构化韩语文字字段（自然 `해요체`），严禁出现医疗治疗宣称、未经证实的临床测试/低刺激/纯素认证或未在属性中列出的具体成分百分比。
4. 先读 `references/image/prompt-rewrite.md`，再并行生成韩系极简水光/柔光棚拍主图与浴室/梳妆台清爽护肤场景图。

## 决策规则
- 瓶身原有印刷文字与 Logo 必须 100% 保持原样，禁止重绘或拼写变形。
- 未在属性中明确写明容量（ml/g）时，严禁臆测净含量数值。
- 严禁使用任何韩国 MFDS 禁用医药级功效词（치료、완치、재생、아토피 개선、피부과 테스트 완료 等）。
- 价格、折扣率与评分严禁烧录进图片画面。

## 默认设置
<!-- skill:defaults -->
- 文案语言: ko-KR
- 敬语风格: 해요체
- 默认出图比例: 1:1
- 默认排版轨道: track_a_vector

## 交付标准
- 100% 通过 MFDS 美妆黑名单词库校验、韩语纯度校验与 VLM 瓶身保真度校验。
