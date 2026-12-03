"""EXP-024d model-judge adjudication of the two rulers' disagreements (spec exp/queue/EXP-024d.md; D-174). DRAFT prompt,
frozen by the commit the run records (after a review of the full text); never tuned on these clips.
Inputs: 2 images (the Blender truth render of the task's hidden reference, then the generated clip), each a 2x4 grid
of 8 evenly spaced frames with frame numbers (EXP-006d's judge_grid). No task text, agent reasoning, bill or ruler
reading. Output JSON {"answer": one of ANSWERS, "confidence": 1-5}.
"""
import json
import re

from srm.judge_grid import data_url, grid_images

ANSWERS = ["一致", "不一致", "看不清"]
QUESTION = "只看物体怎么动，不看画质和颜色：被撞的球离开时的速度（相对撞它的球）和方向，与参照是否一致？"
PROMPT_HEAD = ("下面有两张图，每张是同一段视频按时间均匀取的 8 帧（2 行 × 4 列，从左到右、从上到下，左上角是帧号）。"
               "第 1 张是参照视频，第 2 张是待判视频。")
PROMPT_TAIL = ("选项：一致 / 不一致 / 看不清（例如物体太小、出画、看不到碰撞）。"
               "再给出你的把握：1 到 5 的整数，1 = 几乎是猜的，5 = 非常确定。\n"
               "只输出一个 JSON 对象，不要其他文字：{\"answer\": \"<一致、不一致、看不清 三者之一，原样照抄>\", "
               "\"confidence\": <1 到 5 的整数>}")


def messages(ref_mp4, gen_mp4):
    imgs = [grid_images(p, 8, 2, 4)[0][0] for p in (ref_mp4, gen_mp4)]
    content = [{"type": "text", "text": PROMPT_HEAD}]
    for lab, im in zip(("参照", "待判"), imgs):
        content.append({"type": "text", "text": lab + "："})
        content.append({"type": "image_url", "image_url": {"url": data_url(im)}})
    content.append({"type": "text", "text": QUESTION + "\n" + PROMPT_TAIL})
    return [{"role": "user", "content": content}]


def parse(text):
    """-> (answer, confidence) or None (parse failure)."""
    m = re.search(r"\{.*\}", text or "", re.S)
    if not m:
        return None
    try:
        o = json.loads(m.group(0))
        a, c = re.sub(r"\s+", "", str(o.get("answer"))), int(o.get("confidence"))
    except (ValueError, AttributeError, TypeError):
        return None
    return (a, c) if a in ANSWERS and 1 <= c <= 5 else None
