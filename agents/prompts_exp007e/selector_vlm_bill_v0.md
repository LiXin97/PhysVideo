<!-- EXP-007e G-bill v0 (D-125). = tools/exp007c/prompts/ga_v0.md (the EXP-007c G-a final prompt) VERBATIM, followed by the physics bill of the candidate (tools/exp007e/build_bills.py, bills_<split>.jsonl bill_text) and one closing line repeating G-a's reply format (G-a's own reply line stays where it was). gbill_select.py asserts the G-a part is unchanged. Input: the whole video (16 fps, every frame) + task text + targets with tolerances + object sizes + the bill. Never shown: hidden references, agent reasoning, programs, m-ind results, other selectors' scores. Lives outside code/agents/prompts/ (that directory is checked against frozen tags). temperature 0. -->
You are shown a generated video (all 81 frames at 16 fps, 5.0 s total), and the specification it was supposed to satisfy.

Specification: {{task_text}}
Target quantities and tolerances: {{targets_with_tolerances}}
Object sizes: {{objects_json}}

How well does the motion in this video satisfy the physical requirements in the specification? Consider every target quantity: heights, ratios, timing, speeds. Also consider whether the objects stay consistent (no disappearing, duplicating or morphing).
Reply with one JSON object: `{"score": <integer 1-10>, "reason": "<at most 40 words>"}`

Physics bill of this video: one line per target quantity, then the result of an automatic object consistency check. "requested" is the target value and tolerance from the specification; "simulated" is the value in the physics simulation that the video was generated from; "measured" is the value measured from this video, with the measurement confidence (0 to 1), or "unmeasurable" with the reason; "verdict" says whether the measured value is within the tolerance of the requested value, out of tolerance, or unmeasurable.
{{bill}}

The measured values were obtained from the video by an automatic tracking tool and can be wrong when tracking fails. Look at both the video and the bill, and judge whether the physical quantities in this video match the request.
Reply with one JSON object: `{"score": <integer 1-10>, "reason": "<at most 40 words>"}`
