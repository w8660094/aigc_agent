---
doc_id: domain_coupang_compliance_guide
title: Coupang 韩国电商类目合规与多模态内容红线指南
namespace: compliance
tags:
  - coupang
  - compliance
  - mfds
  - korean
  - beauty
  - hair
  - video
applies_to_agents:
  - planner
  - item_agent
  - text_generator
  - judge
summary: Coupang 平台韩语纯净度、美妆/发饰类目禁词、事实锚定与静音自动播放视频规范。
---

# Coupang 韩国电商内容合规核心规范

## 1. 语言与文字红线
- 面向韩国 Coupang 买家的文本交付物（`title`、`usp`、`product_summary`、`review_summary`）必须保持 **100% 纯自然韩语**，严禁夹杂中文汉字或未证实英文品牌音译。
- 严禁出现绝对化与医疗/食药处（MFDS）违禁宣称：`최고`、`1위`、`100% 보장`、`완벽`、`치료 효과`、`탈모 치료`、`의료용`、`식약처 인증`（除非已核验认证编号）。

## 2. 残缺数据防幻觉铁律
- 当 `coupang_product_pack.coverage.detail_images_found = false` 时，严禁凭空捏造长度（`cm/mm`）、重量（`g`）、夹持力/防滑功效（`고정력`、`가벼운`）或未列出的具体塑料子类（`ABS/아크릴/레진`）。
- 价格（`원`）、折扣率（`%`）、评分（`★`）属于高波动快照字段，严禁烧录进商品图或视频画面中。

## 3. 评论总结与静音视频规范
- `review_summary` 必须如实反映原始评论中反复出现的负面吐槽（如发货慢、包装破损），严禁把差评歪曲为好评；严禁泄露任何买家手机号/邮箱 PII。
- 详情页自动播放展示视频必须经 `ffmpeg -an` 强制剥离音轨（`require_silent = true`），并经 5 帧 Contact Sheet 检查防止商品融化或件数变化。
