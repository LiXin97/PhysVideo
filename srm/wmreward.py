"""WMReward selector (EXP-002), reproduced from arXiv 2601.10553 (Yuan et al., "Inference-time Physics Alignment of
Video Generative Models with Latent World Models"); there is no official code.

Paper (Sec. 2.3, Eq. 4-6; App. A.1; Table 7):
  slide a window of C+M frames over the video with stride s; at each position k
    z_hat_k = P(Delta_m, E(x[k-C+1 : k]))        predictor output for the M masked future positions, encoder sees
                                                   ONLY the C context frames
    z_k     = E(x[k-C+1 : k+M])                   encoder output on the full window, future positions C+1..C+M
    r(x)    = 1/|K| sum_k (1 - cos(z_hat_k^fut, z_k^fut))
  ViT-giant, 256x256 input, window/context/stride = 16/8/8 (Table 7 lists 16/8/8 at 16 fps as a tested row).

Implemented here (choices the paper does not state are marked [ours]):
  - weights: V-JEPA 2 ViT-L fpc64-256 (HF transformers VJEPA2Model incl. predictor). [deviation: paper uses ViT-g]
  - frames: all frames at the video's native fps (16 fps for our clips); no temporal resampling. [ours]
  - windows: starts 0, 8, 16, ... while start+16 <= T (81 frames -> 9 windows; trailing frame unused). [ours]
  - spatial: full frame resized (anisotropic, bilinear, antialias) to 256x256, no crop; ImageNet mean/std from the
    checkpoint's video_preprocessor_config. [ours; HF default is resize-292 + centre-crop, which drops ~half the width]
  - tokens: tubelet 2 x patch 16 -> 8 temporal x 16 x 16 = 2048 tokens per window; context = first 1024 tokens
    (frames 1-8), future = last 1024 (frames 9-16). z^fut = encoder last_hidden_state (incl. its final layernorm).
  - distance: cosine per token over the 1024-d feature, 1-cos averaged over the 1024 future tokens, then averaged
    over windows. [ours: paper does not say per-token vs flattened]
  - sign: score = r(x) as in Eq. 6 (a distance, "surprise"); lower = more plausible. The paper's prose calls the
    reward higher when futures match, i.e. it uses -r or similar; selection = argmin score either way.
  - precision: fp32, TF32 off, no stochastic masking anywhere (the mask is the fixed future block), seed 0.

score(video_path) -> float.   Batch CLI (resumable, sharded):
  python -m srm.wmreward --items items.jsonl --out out.jsonl --shard k/n [--variant L|g]
  items.jsonl lines: {"video_id", "path"}; output adds "wmr_score", "wmr_windows" (per-window), "sec".
"""
import argparse
import json
import os
import time

import numpy as np

WMR_VERSION = "wmr0.1"          # wmr0.1 = ViT-L variant (first run); ViT-g rows are tagged "wmr0.1-g"
MODEL = "/tmp/models/vjepa2-vitl-fpc64-256"
VARIANTS = {"L": ("/tmp/models/vjepa2-vitl-fpc64-256", "wmr0.1"),          # facebook/vjepa2-vitl-fpc64-256
            "g": ("/tmp/models/vjepa2-vitg-fpc64-256", "wmr0.1-g")}        # facebook/vjepa2-vitg-fpc64-256 (paper)
WINDOW, CONTEXT, STRIDE = 16, 8, 8
SIZE = 256
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)
MEM_GB = 20.0


def read_video(path):
    import imageio.v3 as iio
    return np.asarray(iio.imread(path, plugin="pyav"))[..., :3]


class WMReward:
    def __init__(self, model=MODEL, device="cuda", mem_gb=MEM_GB):
        import torch
        from transformers import AutoModel
        torch.manual_seed(0)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        if device.startswith("cuda") and mem_gb:
            tot = torch.cuda.get_device_properties(0).total_memory / 2**30
            torch.cuda.set_per_process_memory_fraction(min(1.0, mem_gb / tot))
        self.torch, self.device = torch, device
        self.model = AutoModel.from_pretrained(model, torch_dtype=torch.float32).to(device).eval()
        cfg = self.model.config
        assert cfg.tubelet_size == 2 and cfg.patch_size == 16 and cfg.crop_size == SIZE
        g = SIZE // cfg.patch_size
        self.n_ctx = (CONTEXT // cfg.tubelet_size) * g * g          # 1024
        self.n_win = (WINDOW // cfg.tubelet_size) * g * g           # 2048

    def preprocess(self, frames):
        """uint8 [T,H,W,3] -> float [T,3,256,256] normalised, on device."""
        t = self.torch
        x = t.from_numpy(np.ascontiguousarray(frames)).to(self.device).permute(0, 3, 1, 2).float() / 255.0
        x = t.nn.functional.interpolate(x, size=(SIZE, SIZE), mode="bilinear", antialias=True, align_corners=False)
        m = t.tensor(MEAN, device=self.device).view(1, 3, 1, 1)
        s = t.tensor(STD, device=self.device).view(1, 3, 1, 1)
        return (x - m) / s

    def window_starts(self, T):
        return list(range(0, T - WINDOW + 1, STRIDE))

    def score_frames(self, frames):
        t = self.torch
        x = self.preprocess(frames)
        starts = self.window_starts(len(x))
        if not starts:
            raise ValueError(f"video has {len(x)} frames < window {WINDOW}")
        full = t.stack([x[s:s + WINDOW] for s in starts])               # [K,16,3,256,256]
        ctx = full[:, :CONTEXT]                                          # [K,8,3,256,256]
        K = len(starts)
        with t.inference_mode():
            z = self.model.encoder(pixel_values_videos=full).last_hidden_state       # [K,2048,D]
            z_fut = z[:, self.n_ctx:self.n_win]
            h_ctx = self.model.encoder(pixel_values_videos=ctx).last_hidden_state    # [K,1024,D], sees context only
            assert h_ctx.shape[1] == self.n_ctx and z.shape[1] == self.n_win
            cm = [t.arange(self.n_ctx, device=self.device).unsqueeze(0).repeat(K, 1)]
            tm = [t.arange(self.n_ctx, self.n_win, device=self.device).unsqueeze(0).repeat(K, 1)]
            z_hat = self.model.predictor(encoder_hidden_states=h_ctx, context_mask=cm,
                                         target_mask=tm).last_hidden_state          # [K,1024,D]
            cos = t.nn.functional.cosine_similarity(z_hat.float(), z_fut.float(), dim=-1)  # [K,1024]
            per_win = (1.0 - cos).mean(dim=1)
        per_win = per_win.cpu().numpy().astype(float)
        return float(per_win.mean()), per_win.tolist(), starts

    def score(self, video_path):
        return self.score_frames(read_video(video_path))[0]


_SCORER = None


def score(video_path):
    """lower = more physically plausible (less V-JEPA 2 surprise)."""
    global _SCORER
    if _SCORER is None:
        _SCORER = WMReward()
    return _SCORER.score(video_path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--items", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--variant", choices=sorted(VARIANTS), default="L")
    ap.add_argument("--model", default=None, help="override the variant's checkpoint path")
    ap.add_argument("--mem_gb", type=float, default=MEM_GB)
    a = ap.parse_args()
    model, version = VARIANTS[a.variant]
    model = a.model or model
    k, n = map(int, a.shard.split("/"))
    items = [json.loads(l) for i, l in enumerate(open(a.items)) if l.strip() and i % n == k]
    done = set()
    if os.path.exists(a.out):
        done = {json.loads(l)["video_id"] for l in open(a.out) if l.strip()}
    items = [it for it in items if it["video_id"] not in done]
    w = WMReward(model=model, mem_gb=a.mem_gb)
    with open(a.out, "a") as f:
        for it in items:
            t0 = time.time()
            fr = read_video(it["path"])
            t1 = time.time()
            s, per_win, starts = w.score_frames(fr)
            w.torch.cuda.synchronize()
            r = dict(it, wmr_score=s, wmr_windows=per_win, wmr_starts=starts, n_frames=int(len(fr)),
                     sec=round(time.time() - t0, 3), sec_model=round(time.time() - t1, 3), wmr_version=version,
                     wmr_model=os.path.basename(model.rstrip("/")),
                     gpu_peak_gb=round(w.torch.cuda.max_memory_allocated() / 2**30, 2))
            f.write(json.dumps(r) + "\n")
            f.flush()
    print("WMR_DONE", flush=True)


if __name__ == "__main__":
    main()
