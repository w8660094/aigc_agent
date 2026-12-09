---
doc_id: domain_audience_and_visual_playbook
title: Coupang 候选人群分层与个性化视觉/文案条件化手册
namespace: playbook
tags:
  - audience
  - personalization
  - visual_style
  - copy_tone
  - item_agent
  - profile_agent
applies_to_agents:
  - item_agent
  - profile_agent
  - planner
summary: 指导 ItemUnderstandingAgent 识别事实锚定的候选人群，以及 UserProfileAgent 将兴趣画像转化为安全、差异化的文案与视觉条件化策略。
---

# Coupang 候选人群与个性化生成手册

## 1. 候选人群识别原则（ItemUnderstandingAgent）
- 每个商品应拆解出 **2~4 组差异清晰、场景具体** 的候选目标人群（例如：通勤极简职场女性 vs 学生党高性价比日常 vs 居家收纳实用派）。
- 每一组候选人群的 `key_decision_drivers` 必须直接锚定 `coupang_product_pack.attributes`、`images` 视觉特征或 `dwd_coupang_item_reviews` 真实买家反馈，严禁脱离事实编造卖点。

## 2. 用户画像对齐与视觉/文案条件化原则（UserProfileAgent）
- **文本条件化（`copy_conditioning`）**：仅调整卖点排序、场景切入点和表达语气（如“极简克制” vs “多件套实惠直观”），不得修改事实规格或触发违禁词。
- **视觉条件化（`visual_conditioning`）**：仅调整背景材质（暖调大理石 / 原木书桌）、光影氛围（晨间自然光 / 明亮棚拍）与构图留白，**严格服从 `PRODUCT LOCK`**（严禁改变商品件数、形状与表面材质）。
- **冷启动策略**：当 `dwd_user_behavior_events` 行为稀疏时，优先回退到商品 `priority_rank = 1` 的核心大众人群，保证转化基线稳定。
