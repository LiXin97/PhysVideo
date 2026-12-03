<!-- VLM selector: scores ONE video. Input: 16 evenly spaced frames + the task text + targets with tolerances. Never shown: agent reasoning, programs, simulation, measurements. temperature 0. -->
You are shown 16 evenly spaced frames (16 fps source, 5.0 s total) from a generated video, and the specification it was supposed to satisfy.

Specification: {{task_text}}
Target quantities and tolerances: {{targets_with_tolerances}}
Object sizes: {{objects_json}}

How well does the motion in this video satisfy the physical requirements in the specification? Consider every target quantity: heights, ratios, timing, speeds. Also consider whether the objects stay consistent (no disappearing, duplicating or morphing).
Reply with one JSON object: `{"score": <integer 1-10>, "reason": "<at most 40 words>"}`
