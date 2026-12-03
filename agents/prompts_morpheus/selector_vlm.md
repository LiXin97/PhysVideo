<!-- VLM selector, Morpheus mode (EXP-009b judge V and EXP-009 arm (ii), D-111 add. 9): scores ONE video. Input: the real first frame (first image) + 16 evenly spaced frames of the generated video (second image) + the scene description. Derived from prompts/selector_vlm.md: the "Target quantities and tolerances" line and the sentence "Consider every target quantity: heights, ratios, timing, speeds." and the "Object sizes" line removed (Morpheus has no numeric targets and no sizes); the first frame added and named in the first sentence. Never shown: agent reasoning, programs, simulation, measurements. temperature 0. -->
You are shown the first frame of a real video (first image) and 16 evenly spaced frames (16 fps source, 5.0 s total) from a generated video that continues it (second image), and the specification it was supposed to satisfy.

Specification: {{task_text}}

How well does the motion in this video satisfy the physical requirements in the specification? Also consider whether the objects stay consistent (no disappearing, duplicating or morphing).
Reply with one JSON object: `{"score": <integer 1-10>, "reason": "<at most 40 words>"}`
