<!-- VLM selector, own-sim text mode (EXP-026e2, D-150 add. 1): scores ONE video. Input: 16 evenly spaced frames + the task text + the object sizes. = prompts/selector_vlm.md with the "Target quantities and tolerances" line and the sentence "Consider every target quantity: heights, ratios, timing, speeds." removed (t26e2 tasks have no numeric targets; the same deletion as prompts_morpheus/selector_vlm.md and the 009b / 009c V arms, without the photo). Never shown: agent reasoning, programs, simulation, measurements. temperature 0. -->
You are shown 16 evenly spaced frames (16 fps source, 5.0 s total) from a generated video, and the specification it was supposed to satisfy.

Specification: {{task_text}}
Object sizes: {{objects_json}}

How well does the motion in this video satisfy the physical requirements in the specification? Also consider whether the objects stay consistent (no disappearing, duplicating or morphing).
Reply with one JSON object: `{"score": <integer 1-10>, "reason": "<at most 40 words>"}`
