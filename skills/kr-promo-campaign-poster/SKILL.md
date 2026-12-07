---
name: "kr-promo-campaign-poster"
title: "韩国电商大促促销主视觉与活动卖点规范"
description: "适用于 Coupang 火箭大促、季节折扣、套装礼赠等促销主图与活动海报场景，强调高转化视觉层级与促销氛围营造，同时严守实时价格不写入底图的合规边界。"
version: "1.0.0"
namespace: "industry"
kind: "campaign"
category_match: []
triggers:
  - "大促"
  - "促销"
  - "活动"
  - "折扣"
  - "海报"
  - "高转化"
  - "프로모션"
  - "특가"
  - "이벤트"
extended:
  typography_modes_supported:
    - "track_a_vector"
    - "track_b_native"
  default_typography_mode: "track_a_vector"
  category_banned_ko_terms:
    - "최저가 보장"
    - "역대급 1위"
    - "무조건 환불"
    - "오늘만 한정 90%"
  tool_policy:
    allowed_tools: []
    mandatory_prereads:
      generate_image: "references/image/prompt-rewrite.md"
    enforcement: "enforce"
    mode: "permissive"
    max_parallel_media: 5
    max_auto_corrections: 2
---

# 韩国电商大促促销视觉叠加规范（Campaign Overlay Skill）

## 适用场景
与主品类 Skill（发饰/美妆/服饰/家居）叠加组合使用，在保持产品本体 100% 不变形与品类合规底线的前提下，提升主图的点击转化率与促销活动氛围。

## 叠加规则
- 构图预留清晰的主标题与活动副标留白区（优先左上角 30% 安全负空间），避免在留白区堆叠花朵/杂物。
- 主视觉可增强光影对比与节庆氛围道具（如丝带、礼盒一角、暖阳氛围），但不得喧宾夺主或遮挡产品本体。
- 严禁使用夸大/绝对化促销禁用词（`최저가 보장`、`역대급 1위`、`무조건 환불` 等），且具体韩元价格/实时折扣率严禁烧录进底图。
