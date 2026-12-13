---
name: "core-general-visual-design"
title: "通用多模态视觉设计与任意图型编排基底规范"
description: "适用于任意开放式设计需求（虚拟试穿 Try-On、参数对比信息图 Infographic、卖点画线标注图 Callout Tag、品牌海报、包装视觉、社媒种草图、创意概念图等），无特定电商类目硬偏置，专注高质量视觉导演级构图与主体一致性。"
version: "1.0.0"
namespace: "core"
kind: "category"
category_match:
  - "creative"
  - "general"
  - "visual"
  - "design"
  - "tryon"
  - "infographic"
  - "callout"
  - "poster"
  - "ecommerce"
triggers:
  - "tryon"
  - "试穿"
  - "佩戴"
  - "上身"
  - "infographic"
  - "信息图"
  - "参数"
  - "对比图"
  - "画线"
  - "标注"
  - "tag"
  - "callout"
  - "海报"
  - "包装"
default_typography_mode: "track_b_native"
extended:
  typography_modes_supported:
    - "track_a_vector"
    - "track_b_native"
  default_typography_mode: "track_b_native"
  category_banned_ko_terms: []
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
      - "comfy_layer_separation"
    mandatory_prereads:
      generate_image: "references/image/prompt-rewrite.md"
      edit_image: "references/image/prompt-rewrite.md"
    enforcement: "enforce"
    mode: "restrict"
    max_parallel_media: 5
    max_auto_corrections: 2
---

# 通用多模态视觉设计基底规范（Core General Visual Design）

## 适用场景
覆盖任意开放式图文设计 Query：虚拟试穿/佩戴（Try-On）、卖点画线标注图（Callout Tag Diagram）、参数讲解与对比信息图（Infographic）、品牌海报、包装设计、多图套系等。

## 核心视觉导演原则
1. **强制先编译视觉蓝图**：调用生图前必须先读 `references/image/prompt-rewrite.md`，按图型（Try-On / Callout / Infographic / Lifestyle）把用户的简短需求扩写为包含「构图网格、主体锚定、标注/版式细节、精确文案、光影色调、负面约束」的完整导演级 Prompt。
2. **多参考图严格分角色**：存在商品图（`product`）、模特图（`model`）、版式/风格图（`style`）时，明确区分各自职责——产品本体造型/材质/配色 100% 锁定，绝不偷换外观。
3. **无原图先建锚点**：生成多张同产品图且无上传商品图时，必须执行两阶段 `shared_anchor`（Stage-1 纯 T2I 锚点 → Stage-2 并行 I2I）。
4. **精准文字与零编造**：信息图与画线标注图中的所有文字（中文/韩文/英文）必须清晰锐利、对齐规范，且仅展示用户提供或客观可见的事实，严禁编造虚假尺寸、克重或认证。
5. **动态质检闭环**：每个生成任务必须附带与该图型强相关的 `acceptance_criteria`（例如 Try-On 校验人体比例与穿模、画线图校验引线指向准确与不穿主体、信息图校验表格对齐与零错字），由 VLM Critic 动态验收并在必要时触发局部修补。
