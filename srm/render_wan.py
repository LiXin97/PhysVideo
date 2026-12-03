"""T-render worker (PLAN §1.3): Wan2.2-Fun-A14B-Control via VideoX-Fun, one persistent process per GPU.

Knobs (feasibility: tools/KNOBS_REPORT.md, VideoX-Fun 4b7b640):
- channel: depth | edges | depth+first_frame | trajectory. The control video is prepared by the caller (T-sim assets);
  depth+first_frame = depth control + first frame kept through the trained inpaint mask (frame 0 kept).
- strength s, step_window [a,b], region_mask: one control weight S(step, x) applied as control-CFG:
      eps = eps_0 + S * (eps_c - eps_0),   eps_0 = same call with the 16 control channels of y zeroed
  (zero control is a trained condition: 10% control dropout in VideoX-Fun training). S = s inside the window
  (fraction i/N of denoising steps), 0 outside; region_mask multiplies S by (1 + (s_region-1)*M) with M the
  dilated object mask at latent resolution. S == 1 everywhere -> native single pass (no extra cost).
- segment [f0,f1] + base_video: regenerate frames f0..f1 through the trained inpaint mask (255 = generate),
  then composite base frames back in pixel space outside [f0,f1]. f0 is aligned down to 0 or 1 mod 4, f1 up to 0 mod 4.
- ctrl_K (EXP-008f): control only on pixel frames 0..K (S = 1 on latent frames 0..K//4, 0 after; K >= 81 = native). Exclusive with region_mask.
- preview: 672x384 (in the trained pixel budget; 416x240 is out of distribution), same steps.

Mode i2v (EXP-013 C, uncontrolled Wan2.2-I2V-A14B; model dir /tmp/models/Wan2.2-I2V-A14B): Wan2_2I2VPipeline (= VideoX-Fun
Wan2_2FunInpaintPipeline), config wan_civitai_i2v.yaml (MoE, boundary 0.900, in_dim 36 = 16 noise + 4 mask + 16 first-frame
latent, no ref_conv, no control channels, no ControlWeight wrap). First frame j["first_frame"] (path) through the trained
inpaint mask (frame 0 kept), prompt j["prompt"], 832x480, 81 frames, 16 fps, NEG, 20 steps, guidance 6.0, shift 5.0.
Sampler = FlowMatchEulerDiscreteScheduler from the yaml scheduler_kwargs, the same class and schedule as the control path
(and as VideoX-Fun LoRA training): the pipeline calls retrieve_timesteps(..., mu=1) with use_dynamic_shifting false, so the
shift is the yaml 5.0 and the call's shift= is not used. examples/wan2.2/predict_i2v.py defaults to Flow_Unipc (50 steps,
guidance 6.0) but offers "Flow" as a sampler, so nothing there requires UniPC. tools/exp013/r13_render.py --kind i2v (R3:
UniPC, guidance 3.5) is a different, older setting and is not changed. Control and t2v behave exactly as before.

usage (on a node): CUDA_VISIBLE_DEVICES=i python -m srm.render_wan --model /tmp/models/Wan2.2-Fun-A14B-Control \
    --jobs jobs.jsonl --shard i/8 --out OUT_DIR [--mode control|t2v|i2v]
job: {"job_id","prompt","seed","steps"(20),"channel","control_video","first_frame"?, "strength"(1.0),"step_window"([0,1]),
      "region_mask"? (npz path, key "mask": [81,H,W] bool), "region_strength"?(1.5), "segment"?[f0,f1], "base_video"?,
      "preview"?(false), "guidance"?(6.0)}
i2v job: {"job_id","prompt","seed","first_frame","steps"?(20),"guidance"?(6.0),"shift"?(5.0),"negative_prompt"?(NEG)}
Writes OUT_DIR/<job_id>.mp4 (atomic) and OUT_DIR/timing_<k>of<n>.jsonl. Resumable (existing mp4 skipped).
Importable: ctx = load_pipeline(model, mode, videox, lora, lora_high); rec = render_one(ctx, job, out_dir) (used by worker.py).
"""
import argparse
import json
import os
import sys
import time

import numpy as np

NEG = ("色调艳丽，过曝，静态，细节模糊不清，字幕，风格，作品，画作，画面，静止，整体发灰，最差质量，低质量，JPEG压缩残留，丑陋的，残缺的，"
       "多余的手指，画得不好的手部，画得不好的脸部，畸形的，毁容的，形态畸形的肢体，手指融合，静止不动的画面，杂乱的背景，三条腿，背景人很多，倒着走")
PREVIEW_WH = (672, 384)
N_CTRL = 16          # control channels at the front of y = cat([control 16, mask 4, masked video 16])


class ControlWeight:
    """Holds S(step, x) for the current job and counts transformer calls (= denoising steps)."""

    def __init__(self):
        self.reset(1.0, (0.0, 1.0), None, 20)

    def reset(self, s, window, region, n_steps):
        self.s, self.window, self.region, self.n, self.i = float(s), tuple(window), region, int(n_steps), 0

    def current(self):
        frac = self.i / self.n
        a, b = self.window
        if not (a <= frac < b or (b >= 1.0 and frac >= a)):
            return 0.0
        if self.region is None:
            return self.s
        return self.s * self.region       # tensor broadcast to the latent shape


def wrap_transformer(model, cw, torch):
    orig = model.forward

    def fwd(*args, **kw):
        S = cw.current()
        y = kw.get("y")
        native = (not torch.is_tensor(S)) and S == 1.0
        if native or y is None:
            out = orig(*args, **kw)
        else:
            y0 = y.clone()
            y0[:, :N_CTRL] = 0
            out0 = orig(*args, **{**kw, "y": y0})
            if (not torch.is_tensor(S)) and S == 0.0:
                out = out0
            else:
                outc = orig(*args, **kw)
                out = out0 + S.to(out0.dtype) * (outc - out0) if torch.is_tensor(S) else out0 + S * (outc - out0)
        return out
    model.forward = fwd


def align_segment(f0, f1, frames=81):
    f0 = 0 if f0 <= 0 else max(1, f0 - ((f0 - 1) % 4))      # 0 or 1 mod 4, rounded down
    f1 = min(frames - 1, f1 + ((-f1) % 4))                  # 0 mod 4, rounded up
    return f0, f1


def region_weight(mask_npz, s_region, lat_shape, torch, device, dilate_px=16):
    """per-frame pixel masks [81,H,W] -> [1,1,F',H/8,W/8] weight (1 + (s_region-1)*M)."""
    import cv2
    m = (np.load(mask_npz)["mask"] > 0).astype(np.uint8)     # bool masks or the renderer's label map (_seg.npz)
    k = np.ones((2 * dilate_px + 1, 2 * dilate_px + 1), np.uint8)
    m = np.stack([cv2.dilate(f, k) for f in m])
    F_, H_, W_ = lat_shape
    lat = np.zeros((F_, H_, W_), np.float32)
    for j in range(F_):
        fr = [0] if j == 0 else list(range(4 * j - 3, 4 * j + 1))
        mm = m[[min(f, len(m) - 1) for f in fr]].max(0)
        lat[j] = cv2.resize(mm.astype(np.float32), (W_, H_), interpolation=cv2.INTER_AREA) > 0
    w = 1.0 + (s_region - 1.0) * lat
    return torch.from_numpy(w)[None, None].to(device)


def merge_lora_with_diffs(transformer, path, multiplier, torch, dev):
    """LoRA files that also carry full-weight `.diff`, bias `.diff_b` and norm `.diff` tensors (lightx2v Distill-Loras
    1022) crash VideoX-Fun merge_lora (it assumes every key ends in lora_up/lora_down/alpha). Applies the same maths
    as merge_lora for lora_up/down (scale = alpha/rank, or 1 without alpha) and adds the diffs directly. Modules the
    Fun-Control transformer does not have (e.g. the I2V img_emb) are skipped and counted."""
    from collections import defaultdict
    from safetensors.torch import load_file
    sd = load_file(path)
    groups = defaultdict(dict)
    for k, v in sd.items():
        k = k.replace("diffusion_model.", "")
        for suf in (".lora_up.weight", ".lora_down.weight", ".alpha", ".diff_b", ".diff"):
            if k.endswith(suf):
                groups[k[:-len(suf)]][suf] = v
                break
    n = {"lora": 0, "diff": 0, "diff_b": 0, "missing_module": 0, "shape_mismatch": 0}
    for mod_path, e in groups.items():
        try:
            m = transformer.get_submodule(mod_path)
        except AttributeError:
            n["missing_module"] += 1
            continue
        W = m.weight
        with torch.no_grad():
            if ".lora_up.weight" in e:
                up = e[".lora_up.weight"].to(dev, torch.float32)
                down = e[".lora_down.weight"].to(dev, torch.float32)
                sc = float(e[".alpha"]) / up.shape[1] if ".alpha" in e else 1.0
                delta = (up.reshape(up.shape[0], -1) @ down.reshape(down.shape[0], -1)).reshape(W.shape)
                W.data = (W.data.float() + multiplier * sc * delta).to(W.dtype)
                n["lora"] += 1
            if ".diff" in e:
                d = e[".diff"].to(dev, torch.float32)
                if d.shape != W.shape:
                    n["shape_mismatch"] += 1
                else:
                    W.data = (W.data.float() + multiplier * d).to(W.dtype)
                    n["diff"] += 1
            if ".diff_b" in e and getattr(m, "bias", None) is not None:
                d = e[".diff_b"].to(dev, torch.float32)
                if d.shape != m.bias.shape:
                    n["shape_mismatch"] += 1
                else:
                    m.bias.data = (m.bias.data.float() + multiplier * d).to(m.bias.dtype)
                    n["diff_b"] += 1
    print(f"[merge_lora_with_diffs] {os.path.basename(path)}: {n}", flush=True)
    return n


def _has_diff_keys(path):
    import struct
    with open(path, "rb") as f:
        hdr = json.loads(f.read(struct.unpack("<Q", f.read(8))[0]))
    return any(k.endswith(".diff") or k.endswith(".diff_b") for k in hdr)


def load_pipeline(model, mode="control", videox="/tmp/srm/third_party/VideoX-Fun", lora=None, lora_high=None):
    """load Wan2.2 (Fun-Control, T2V or I2V-A14B) once; returns a context dict for render_one()."""
    if videox not in sys.path:
        sys.path.insert(0, videox)
    import torch
    from diffusers import FlowMatchEulerDiscreteScheduler
    from omegaconf import OmegaConf
    from videox_fun.models import AutoencoderKLWan, AutoTokenizer, Wan2_2Transformer3DModel, WanT5EncoderModel
    from videox_fun.pipeline import Wan2_2FunControlPipeline, Wan2_2I2VPipeline, Wan2_2Pipeline
    from videox_fun.utils import (FlowUniPCMultistepScheduler, filter_kwargs, get_image_to_video_latent,
                                  get_video_to_video_latent, save_videos_grid)

    dtype, dev = torch.bfloat16, "cuda"
    T2V = mode == "t2v"
    cfg = OmegaConf.load(os.path.join(videox, "config/wan2.2/" + ("wan_civitai_t2v.yaml" if T2V else "wan_civitai_i2v.yaml")))
    tk = OmegaConf.to_container(cfg["transformer_additional_kwargs"])
    t_load = time.time()
    tr = Wan2_2Transformer3DModel.from_pretrained(os.path.join(model, tk["transformer_low_noise_model_subpath"]),
                                                  transformer_additional_kwargs=tk, low_cpu_mem_usage=True, torch_dtype=dtype)
    tr2 = Wan2_2Transformer3DModel.from_pretrained(os.path.join(model, tk["transformer_high_noise_model_subpath"]),
                                                   transformer_additional_kwargs=tk, low_cpu_mem_usage=True, torch_dtype=dtype)
    vae = AutoencoderKLWan.from_pretrained(os.path.join(model, cfg["vae_kwargs"]["vae_subpath"]),
                                           additional_kwargs=OmegaConf.to_container(cfg["vae_kwargs"])).to(dtype)
    tok = AutoTokenizer.from_pretrained(os.path.join(model, cfg["text_encoder_kwargs"]["tokenizer_subpath"]))
    te = WanT5EncoderModel.from_pretrained(os.path.join(model, cfg["text_encoder_kwargs"]["text_encoder_subpath"]),
                                           additional_kwargs=OmegaConf.to_container(cfg["text_encoder_kwargs"]),
                                           low_cpu_mem_usage=True, torch_dtype=dtype).eval()
    if T2V:
        sk = OmegaConf.to_container(cfg["scheduler_kwargs"])
        sk["shift"] = 1
        sch = FlowUniPCMultistepScheduler(**filter_kwargs(FlowUniPCMultistepScheduler, sk))
        pipe = Wan2_2Pipeline(transformer=tr, transformer_2=tr2, vae=vae, tokenizer=tok, text_encoder=te, scheduler=sch).to(dev)
    elif mode == "i2v":
        for t_ in (tr, tr2):      # I2V-A14B: in_dim 36 (16 + mask 4 + first frame 16), no ref_conv
            assert t_.patch_embedding.weight.shape[1] == 36 and getattr(t_, "ref_conv", None) is None, (
                model, tuple(t_.patch_embedding.weight.shape))
        sch = FlowMatchEulerDiscreteScheduler(**filter_kwargs(FlowMatchEulerDiscreteScheduler,
                                                              OmegaConf.to_container(cfg["scheduler_kwargs"])))
        pipe = Wan2_2I2VPipeline(transformer=tr, transformer_2=tr2, vae=vae, tokenizer=tok, text_encoder=te,
                                 scheduler=sch).to(dev)
    else:
        sch = FlowMatchEulerDiscreteScheduler(**filter_kwargs(FlowMatchEulerDiscreteScheduler,
                                                              OmegaConf.to_container(cfg["scheduler_kwargs"])))
        pipe = Wan2_2FunControlPipeline(transformer=tr, transformer_2=tr2, vae=vae, tokenizer=tok, text_encoder=te,
                                        scheduler=sch).to(dev)
    if lora or lora_high:
        from videox_fun.utils.lora_utils import merge_lora
        for path, sub in ((lora, "transformer"), (lora_high, "transformer_2")):
            if not path:
                continue
            if _has_diff_keys(path):      # lightx2v Distill-Loras format (diff / diff_b tensors)
                merge_lora_with_diffs(getattr(pipe, sub), path, 1.0, torch, dev)
            else:
                pipe = merge_lora(pipe, path, 1.0, device=dev, sub_transformer_name=sub)
    cw = ControlWeight()
    if not T2V and mode != "i2v":
        wrap_transformer(pipe.transformer, cw, torch)
        wrap_transformer(pipe.transformer_2, cw, torch)
    print(f"loaded in {time.time() - t_load:.0f}s", flush=True)
    return {"pipe": pipe, "cw": cw, "torch": torch, "T2V": T2V, "mode": mode, "dev": dev,
            "boundary": tk.get("boundary", 0.875), "lora": bool(lora or lora_high),
            "get_image_to_video_latent": get_image_to_video_latent,
            "get_video_to_video_latent": get_video_to_video_latent, "save_videos_grid": save_videos_grid}


def i2v_video(ctx, j, neg=NEG):
    """mode i2v: one I2V-A14B render of job j (first frame + prompt, settings in the module docstring) -> video tensor
    [1, 3, 81, 480, 832] in [0, 1]. Call under torch.no_grad(). Used by render_one and tools/exp013/r13_render.py."""
    assert ctx["mode"] == "i2v" and not j.get("preview"), (ctx["mode"], j.get("job_id"))
    torch, pipe = ctx["torch"], ctx["pipe"]
    W, H = 832, 480
    # VideoX-Fun takes a path (opened + resized there) or a LIST of PIL images; a bare PIL image crashes
    inp, inp_mask, _ = ctx["get_image_to_video_latent"](str(j["first_frame"]), None, video_length=81, sample_size=[H, W])
    g = torch.Generator(device=ctx["dev"]).manual_seed(int(j["seed"]))
    return pipe(j["prompt"], num_frames=81, negative_prompt=j.get("negative_prompt", neg), height=H, width=W,
                generator=g, guidance_scale=j.get("guidance", 6.0), num_inference_steps=int(j.get("steps", 20)),
                boundary=ctx["boundary"], video=inp, mask_video=inp_mask, shift=j.get("shift", 5.0)).videos


def _render_one_i2v(ctx, j, out_dir):
    torch = ctx["torch"]
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    t0 = time.time()
    with torch.no_grad():
        vid = i2v_video(ctx, j)
    torch.cuda.synchronize()
    sec = time.time() - t0
    path = os.path.join(out_dir, j["job_id"] + ".mp4")
    ctx["save_videos_grid"](vid, path + ".part.mp4", fps=16)
    os.replace(path + ".part.mp4", path)
    return {"job_id": j["job_id"], "steps": int(j.get("steps", 20)), "sec": round(sec, 1), "gpu_s": round(sec, 1),
            "control_cfg_2x": False, "lora": ctx["lora"],
            "peak_gib": round(torch.cuda.max_memory_allocated() / 2 ** 30, 1), "size": "832x480", "mode": "i2v",
            "first_frame": str(j["first_frame"]), "gpu": os.environ.get("CUDA_VISIBLE_DEVICES"),
            "t_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}


def render_one(ctx, j, out_dir):
    """render one job dict (format in the module docstring) to out_dir/<job_id>.mp4 (atomic); returns the timing record."""
    if ctx.get("mode") == "i2v":
        return _render_one_i2v(ctx, j, out_dir)
    torch, pipe, cw, T2V, dev = ctx["torch"], ctx["pipe"], ctx["cw"], ctx["T2V"], ctx["dev"]
    get_image_to_video_latent, get_video_to_video_latent = ctx["get_image_to_video_latent"], ctx["get_video_to_video_latent"]
    boundary = ctx["boundary"]
    W, H = PREVIEW_WH if j.get("preview") else (832, 480)
    size = [H, W]
    steps = int(j.get("steps", 20))
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    t0 = time.time()
    vlen = 81
    seg = None
    with torch.no_grad():
        g = torch.Generator(device=dev).manual_seed(int(j["seed"]))
        if T2V:
            vid = pipe(j["prompt"], num_frames=vlen, negative_prompt=j.get("negative_prompt", NEG), height=H, width=W,
                       generator=g, guidance_scale=j.get("guidance", 6.0), num_inference_steps=steps,
                       boundary=boundary, shift=j.get("shift", 12.0)).videos
        else:
            ch = j.get("channel", "depth")
            if j.get("segment"):
                seg = align_segment(*j["segment"], frames=vlen)
                base, _, _, _ = get_video_to_video_latent(j["base_video"], video_length=vlen, sample_size=size, fps=16)
                mask = torch.zeros_like(base[:, :1])
                mask[:, :, seg[0]:seg[1] + 1] = 255
                inpaint, inpaint_mask = base, mask
            elif ch == "depth+first_frame":
                # VideoX-Fun takes a path (opened + resized there) or a LIST of PIL images; a bare PIL image crashes
                inpaint, inpaint_mask, _ = get_image_to_video_latent(str(j["first_frame"]), None,
                                                                     video_length=vlen, sample_size=size)
            else:
                inpaint, inpaint_mask, _ = get_image_to_video_latent(None, None, video_length=vlen, sample_size=size)
            ctrl, _, _, _ = get_video_to_video_latent(j["control_video"], video_length=vlen, sample_size=size, fps=16)
            region = None
            if j.get("region_mask"):
                region = region_weight(j["region_mask"], float(j.get("region_strength", 1.5)),
                                       ((vlen - 1) // 4 + 1, H // 8, W // 8), torch, dev)
            if j.get("ctrl_K") is not None and int(j["ctrl_K"]) < vlen:
                # EXP-008f: partial control, S = 1 on latent frames 0..K//4 and 0 after (= tools/exp013/r13_render.py fc)
                assert region is None, "ctrl_K and region_mask are exclusive"
                region = torch.zeros((1, 1, (vlen - 1) // 4 + 1, H // 8, W // 8), dtype=torch.float32, device=dev)
                region[:, :, :int(j["ctrl_K"]) // 4 + 1] = 1.0
            cw.reset(j.get("strength", 1.0), j.get("step_window", [0.0, 1.0]), region, steps)

            def on_step(pipe_, i, t, kw, _cw=cw):
                _cw.i = i + 1
                return kw
            vid = pipe(j["prompt"], num_frames=vlen, negative_prompt=j.get("negative_prompt", NEG), height=H, width=W,
                       generator=g, guidance_scale=j.get("guidance", 6.0), num_inference_steps=steps,
                       video=inpaint, mask_video=inpaint_mask, control_video=ctrl, control_camera_video=None,
                       ref_image=None, boundary=boundary, shift=j.get("shift", 5.0),
                       callback_on_step_end=on_step).videos
            if seg is not None:      # composite base frames back outside the regenerated segment
                keep = torch.ones(vlen, dtype=torch.bool)
                keep[seg[0]:seg[1] + 1] = False
                vid[:, :, keep] = ((base[:, :, keep].to(vid.device, vid.dtype)))
    torch.cuda.synchronize()
    sec = time.time() - t0
    path = os.path.join(out_dir, j["job_id"] + ".mp4")
    ctx["save_videos_grid"](vid, path + ".part.mp4", fps=16)
    os.replace(path + ".part.mp4", path)
    ccfg = (not T2V) and (j.get("strength", 1.0) != 1.0 or bool(j.get("region_mask")))
    return {"job_id": j["job_id"], "steps": steps, "sec": round(sec, 1), "gpu_s": round(sec, 1),
            "control_cfg_2x": ccfg, "lora": ctx["lora"],
            "peak_gib": round(torch.cuda.max_memory_allocated() / 2 ** 30, 1), "size": f"{W}x{H}", "mode": ctx["mode"],
            "channel": j.get("channel"), "strength": j.get("strength", 1.0), "step_window": j.get("step_window"),
            "region": bool(j.get("region_mask")), "ctrl_K": j.get("ctrl_K"), "segment": seg, "gpu": os.environ.get("CUDA_VISIBLE_DEVICES"),
            "t_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--jobs", required=True)
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--out", required=True)
    ap.add_argument("--mode", default="control", choices=["control", "t2v", "i2v"])
    ap.add_argument("--videox", default="/tmp/srm/third_party/VideoX-Fun")
    ap.add_argument("--lora", default=None, help="low-noise LoRA (4-step distill)")
    ap.add_argument("--lora_high", default=None)
    a = ap.parse_args()
    k, n = map(int, a.shard.split("/"))
    os.makedirs(a.out, exist_ok=True)
    jobs = [json.loads(l) for i, l in enumerate(open(a.jobs)) if l.strip() and i % n == k]
    jobs = [j for j in jobs if not os.path.exists(os.path.join(a.out, j["job_id"] + ".mp4"))]
    if not jobs:
        print("nothing to do", flush=True)
        return
    ctx = load_pipeline(a.model, a.mode, a.videox, a.lora, a.lora_high)
    tlog = open(os.path.join(a.out, f"timing_{k}of{n}.jsonl"), "a")
    for j in jobs:
        rec = render_one(ctx, j, a.out)
        tlog.write(json.dumps(rec) + "\n")
        tlog.flush()
        print(json.dumps(rec), flush=True)
    print("WORKER_DONE", flush=True)


if __name__ == "__main__":
    main()
