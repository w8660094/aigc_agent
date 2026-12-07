---
name: "kr-minimal-editorial-lookbook"
title: "韩系极简杂志感生活方式视觉风格规范"
description: "适用于追求圣水洞/韩系独立设计师品牌质感的种草场景图与 Lookbook，强调柔和自然窗光、低饱和奶油木质色调、浅景深与克制留白。"
version: "1.0.0"
namespace: "industry"
kind: "style"
category_match: []
triggers:
  - "极简"
  - "杂志感"
  - "韩系"
  - "生活方式"
  - "种草"
  - "梳妆台"
  - "미니멀"
  - "무드"
  - "감성"
extended:
  typography_modes_supported:
    - "track_a_vector"
    - "track_b_native"
  default_typography_mode: "track_a_vector"
  category_banned_ko_terms: []
  tool_policy:
    allowed_tools: []
    mandatory_prereads:
      generate_image: "references/image/prompt-rewrite.md"
    enforcement: "enforce"
    mode: "permissive"
    max_parallel_media: 5
    max_auto_corrections: 2
---

# 韩系极简杂志感生活方式视觉叠加规范（Style Overlay Skill）

## 适用场景
与主品类 Skill 叠加使用，为场景图与详情图注入统一的韩系高审美视觉语言。

## 叠加规则
- 色调基线：奶油米白、浅原木、暖灰石材与低饱和阴影，突出产品主体轮廓与材质反差。
- 光线控制：单侧柔化晨光/窗影光斑，低对比柔和过渡，避免高饱和霓虹色或生硬闪光灯。
- 场景图原则上保持纯画面无杂乱贴纸与文字，确保产品为唯一视觉焦点。
