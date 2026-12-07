# Universal Visual Director Prompt Compiler Guide (All Image Archetypes)

Every `generate_image` or `edit_image` prompt MUST be compiled into a clear, director-grade visual blueprint (200-450 words) before invoking the image model. Never pass a bare 1-sentence user query directly to an image generator.

## 6-Part Universal Blueprint Formula
1. **Archetype & Layout Grid**: Declare the exact visual archetype and spatial grid (percentages, columns, negative space zones).
2. **Subject & Product Identity Lock**: Preserve exact item count, silhouettes, surface finish, logos, and colorways from `ReferenceLedger` (`product` / `model` / `style` roles).
3. **Graphic / Structural Elements**: For diagrams/infographics/posters, specify exact leader lines, anchor dots, dividers, cards, icons, and alignment rules.
4. **Exact Text & Typography Hierarchy**: Quote EVERY intended text string verbatim; define font style (clean modern sans-serif / editorial serif), weight hierarchy, color contrast, and zero-overlap zones. If no text is desired, explicitly state `STRICTLY ZERO TEXT, ZERO LETTERS, ZERO WATERMARKS`.
5. **Lighting, Palette & Camera**: Specify lighting direction/softness, exact cohesive color palette, camera angle, depth of field, and realistic shadows/reflections.
6. **Zero-Hallucination & Quality Guard**: Never invent unverified numbers, dimensions, certifications, prices, ratings, or brand logos.

---

## Archetype-Specific Blueprints

### A. Virtual Try-On / Wearing Showcase (`tryon`)
- **Framing & Scale**: Choose the anatomically optimal camera framing for the item (e.g., half-body 3/4 editorial portrait for apparel; natural back-of-head / side-profile close-up with gathered hair bun/half-up hairstyle for hair claw clips; ear/neck close-up for jewelry). Enforce **100% realistic real-world physical scale** relative to the human body/head (never oversized or floating).
- **Identity & Product Fidelity**: Lock exact garment silhouette, print/pattern, buttons, texture, or exact accessory shape & matte/metallic finish from the product reference image. If a `model` reference image is provided, lock face/hair identity.
- **Natural Interaction**: Show realistic fabric folds, natural hair strands held cleanly inside clip teeth, believable contact shadows, authentic skin texture, and anatomically correct hands/fingers.
- **Model Hint**: Prefer `tool_hint='tryon'` (`gemini-3.1-flash-image` native multi-ref, with `gpt-image-2.5-sunburst` fallback).

### B. Callout / Leader-Line Selling-Point Tag Diagram (`callout_tag`)
- **Canvas Partitioning**: Place ALL items of the hero product set cleanly centered occupying **45%–55%** of the 1:1 square frame on a minimalist matte studio background (warm ivory `#F7F4EE`, soft pearl gray `#F2F2F0`, or clean off-white), reserving **20%–25% clean margin** around the perimeter for callout tags. Preserve 100% exact item count from the reference image.
- **Leader Lines & High-Contrast Anchor Dots**: Draw **3 to 4 crisp, ultra-thin straight or single-elbow leader lines** (1–2px charcoal `#2B2B2B`) terminating in neat circular anchor dots placed **DIRECTLY ON the exact visible physical feature** each tag describes (NEVER terminate a line in empty background space!). When an anchor dot lands on a dark/black product surface, render the anchor dot in **high-contrast crisp WHITE (`#FFFFFF`)** so it stands out unmistakably.
- **Non-Crossing & Legibility**: Leader lines MUST radiate outward cleanly without crossing each other or slashing across other products. Place concise, aligned sans-serif label titles at the outer end of each line with generous padding.
- **Fact Lock**: Every callout label MUST describe only verified visual/factual traits — NEVER invent cm/g/material grades or prices.
- **Model Hint**: Use `tool_hint='callout_tag'` (routes to `gpt-image-2.5-sunburst` for rock-solid multi-item count & anchor-dot fidelity).

### C. Spec / Feature Comparison Infographic (`infographic`)
- **Editorial Grid Skeleton**: Design a magazine-grade structured information layout — choose one clean skeleton:
  - **2×2 Feature Card Grid** (4 neat rounded cards with crisp hairline dividers, each showing 1 product shape/detail + short bold title + 1-line explanation); OR
  - **Split Left/Right Layout** (Left 50%: high-res studio product showcase; Right 50%: stacked vertical specification/comparison blocks with minimalist monochrome line icons); OR
  - **Before/After or Comparison Table** (Clean 2-column visual comparison with clear column headers, check/dash indicators, and harmonious neutral palette).
- **Visual Hierarchy**: Top clean title bar (1 concise bold headline + 1 short subtitle), generous internal whitespace, consistent padding, modern Korean/CJK minimalist sans-serif typography (`Noto Sans KR` / `Pretendard` / `Source Han Sans` aesthetic).
- **Zero Fabricated Data**: Display ONLY verified attributes, real option names, and visually observable shapes/finishes. Never fabricate weight, dimensions, ratings, or clinical claims.
- **Model Hint**: Use `tool_hint='infographic'` (`gemini-3.1-flash-image` native v1beta with GPT-Image fallback).

### D. Lifestyle / Promotional Hero (`lifestyle` / `promo`)
- **Track A (Clean Base + Vector Overlay)**: Reserve clean negative space in the top-left 30% corner; keep base image 100% text-free.
- **Track B (Native Typography Hero)**: Quote exact headline & subheadline verbatim, keep typography bold, uncluttered, high-contrast, and completely off the product silhouette.
- **No Volatile Commerce Data**: Never bake live prices, discount percentages, star ratings, or review counts into generated pixels.
