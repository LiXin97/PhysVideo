"""EXP-006d model-judge A/B against the reference video (spec exp/queue/EXP-006d.md「判官和输入」). DRAFT prompt,
tried only on the 20 QC pairs and selection-set pairs; frozen by the commit that the test run records.
Inputs: 3 images (reference, A, B), each a 2x4 grid of 8 evenly spaced frames with frame numbers. No task text,
measurements or arm names. Output JSON {"choice": one of CHOICES}.
"""
import json
import re

from srm.judge_grid import data_url, grid_images

CHOICES = ["A 明显更像", "A 略像", "差不多", "B 略像", "B 明显更像", "看不出"]
QUESTION = "只看物体怎么动（时间、快慢、落点、弹多高、撞完怎么走），不看画质和颜色：A 和 B 哪个更像上面的参照？"
PROMPT_HEAD = ("下面有三张图，每张是同一段视频按时间均匀取的 8 帧（2 行 × 4 列，从左到右、从上到下，左上角是帧号）。"
               "第 1 张是参照视频，第 2 张是视频 A，第 3 张是视频 B。")
PROMPT_TAIL = ("选项：A 明显更像 / A 略像 / 差不多 / B 略像 / B 明显更像 / 看不出（例如物体太小、出画）。\n"
               "只输出一个 JSON 对象，不要其他文字：{\"choice\": \"<上面六个选项之一，原样照抄>\"}")


def messages(ref_mp4, a_mp4, b_mp4):
    imgs = [grid_images(p, 8, 2, 4)[0][0] for p in (ref_mp4, a_mp4, b_mp4)]
    content = [{"type": "text", "text": PROMPT_HEAD}]
    for lab, im in zip(("参照", "A", "B"), imgs):
        content.append({"type": "text", "text": lab + "："})
        content.append({"type": "image_url", "image_url": {"url": data_url(im)}})
    content.append({"type": "text", "text": QUESTION + "\n" + PROMPT_TAIL})
    return [{"role": "user", "content": content}]


def parse(text):
    """-> one of CHOICES or None (parse failure)."""
    m = re.search(r"\{.*\}", text or "", re.S)
    if not m:
        return None
    try:
        c = json.loads(m.group(0)).get("choice")
    except (ValueError, AttributeError):
        return None
    c = re.sub(r"\s+", " ", str(c)).strip()
    for k in CHOICES:
        if c == k or c.replace(" ", "") == k.replace(" ", ""):
            return k
    return None
