# Video Prompt Rewrite Reference (Mandatory Pre-Read Before Video Generation)

1. **Single Start-Frame Lock**: Prefer passing a verified high-resolution AI lifestyle/hero image as `start_frame_image_url` (avoid mixing conflicting reference images unless multi-reference composition is required).
2. **Micro-Motion Stability**: Use slow, continuous, single-take camera movements (gentle push-in or subtle 10–15 degree arc) to preserve rigid product geometry, teeth/textures, and exact item counts across all 5 seconds.
3. **Silent E-Commerce Default**: Set `audio=false` (or strip audio via FFmpeg) unless voiceover/BGM is explicitly requested.
4. **Clean Frame**: Strictly forbid on-screen text, price tags, watermarks, or sudden jump cuts.
5. **Retry Degradation Rule**: If 5-frame temporal critic detects geometry warping or item-count drift, automatically downgrade camera motion to subtle lighting/shadow shift with near-static framing on retry.
