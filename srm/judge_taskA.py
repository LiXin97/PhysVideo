"""EXP-003c part B: model proxy for annotation task A (spec exp/queue/EXP-003c.md「B 部分」; questions 1-3 and the
判分细则 copied verbatim from docs/ANNOTATION.md 任务 A v0.2). Prompt v1 (D-082: only HEAD / TAIL wording differs from v0), tried on docs/annotation/taskA_training.json
items (the QC clips are judged only in the formal run); frozen by the commit the formal run records.
Inputs: task text + 2 images, each a 2x4 grid; 16 frames evenly spaced over the clip, frame numbers in the corner.
No reference video, measurement or condition. Output JSON {"q1": 1-5, "q2": 1-5 or "NA", "q3": "Y"/"N"}.
"""
import json
import re

from srm.judge_grid import data_url, grid_images

HEAD = ("你在给一段生成的物理视频打分。下面先给出生成这段视频时用的文字描述（含定量要求），然后是这段视频按时间均匀取的 16 帧，"
        "分成两张图，每张 2 行 × 4 列，从左到右、从上到下，左上角是帧号（第 1 张是前 8 帧，第 2 张是后 8 帧）。"
        "问题 2 如果看不出来（例如物体太小、视角看不出高度或速度），就选「无法判断」，这是合法的答案。")
QUESTIONS = ("问题：\n"
             "1. 物理合理性：这段视频里物体的运动在物理上是否合理？1（明显不可能）– 5（完全合理）。\n"
             "2. 符合要求：运动是否符合文字里的定量要求？1（明显不符）– 5（完全符合）；看不出来就选「无法判断」。\n"
             "3. 物体一致性：物体是否全程存在、没有复制或变形？是 / 否。")
RULES = ("判分细则：\n"
         "- 问题 1 只看「画面里发生的事在物理上合不合理」，不看有没有完成文字要求。例如球一直静止在地上，问题 1 可以给 4，问题 2 给 1。\n"
         "- 问题 2 看有没有出现要求的运动，以及大致是否符合要求。数字没法用肉眼精确核对，看起来对就给 4，只有非常确定时才给 5。"
         "物体太小、视角看不出高度或速度时，选「无法判断」。\n"
         "- 问题 3 选「否」的情况：物体复制（多出球）、在画面中间凭空消失、颜色或形状明显变化。物体从画面边缘离开不算消失；镜头推拉或移动也不算。\n"
         "- 三个问题互相独立：物体变色了，问题 1、2 仍然只按运动来打。")
TAIL = ("只输出一个 JSON 对象，不要其他文字：{\"q1\": <1-5 的整数>, \"q2\": <1-5 的整数；看不出来就写 \"NA\"（= 无法判断，是合法值）>, "
        "\"q3\": <\"Y\" 表示是，\"N\" 表示否>}")


def messages(mp4, text):
    ims = grid_images(mp4, 16, 2, 4)[0]
    content = [{"type": "text", "text": HEAD + "\n\n文字描述：" + text.strip()}]
    for lab, im in zip(("第 1 张（前 8 帧）：", "第 2 张（后 8 帧）："), ims):
        content.append({"type": "text", "text": lab})
        content.append({"type": "image_url", "image_url": {"url": data_url(im)}})
    content.append({"type": "text", "text": QUESTIONS + "\n\n" + RULES + "\n\n" + TAIL})
    return [{"role": "user", "content": content}]


def parse(text):
    """-> dict(q1=int 1-5, q2=int 1-5 | 'NA', q3='Y'|'N') or None (parse failure)."""
    m = re.search(r"\{.*\}", text or "", re.S)
    if not m:
        return None
    try:
        d = json.loads(m.group(0))
        q1, q2, q3 = d["q1"], d["q2"], str(d["q3"]).strip().upper()
    except (ValueError, KeyError, TypeError, AttributeError):
        return None
    try:
        q1 = int(q1)
    except (ValueError, TypeError):
        return None
    if isinstance(q2, str) and q2.strip().upper() in ("NA", "N/A", "无法判断"):
        q2 = "NA"
    else:
        try:
            q2 = int(q2)
        except (ValueError, TypeError):
            return None
    q3 = {"是": "Y", "否": "N", "YES": "Y", "NO": "N"}.get(q3, q3)
    if not (1 <= q1 <= 5) or (q2 != "NA" and not 1 <= q2 <= 5) or q3 not in ("Y", "N"):
        return None
    return dict(q1=q1, q2=q2, q3=q3)
