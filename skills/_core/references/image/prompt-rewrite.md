# Image Prompt Rewrite Reference (Mandatory Pre-Read Before Image Generation)

1. **Product Identity Lock**: Always copy the exact visual description from `ReferenceLedger.ref_what` and hard constraints from `ReferenceLedger.ref_usage` (item count, geometry, surface texture, finish, exact color). Never alter count, proportions, or material finish.
2. **Track A (Clean Base + Vector Overlay)**:
   - Explicitly reserve clean negative space (e.g., top-left 28% area) for deterministic vector Korean typography.
   - Explicitly forbid any rendered text, logos, watermarks, price badges, or borders.
3. **Track B (Native Rendered Typography)**:
   - Wrap exact target Korean strings verbatim in quotes.
   - Specify font weight, color contrast, alignment, and non-overlapping placement relative to the product.
   - Exclude volatile metrics (price, discount %, rating, review count) from rendered pixels.
4. **Lighting & E-Commerce Aesthetic**:
   - Use bright, soft, studio-diffused lighting for hero shots and warm natural window light for Korean lifestyle scenes.
   - Never inject unverified accessories, brand logos, or dimension callouts when `missing_fields` flags them absent.
