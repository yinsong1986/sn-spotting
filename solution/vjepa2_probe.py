"""
V-JEPA 2 (video SSL backbone) on the SAME V3 frames, as an appearance-only LOWER
BOUND. V-JEPA 2 ingests 64-frame clips; V3 has only still frames, so we tile each
frame x64 -> static "clip". This removes all motion, which is exactly V-JEPA 2's
strength, so this UNDERSELLS it: a fair test needs real video clips around the
action timestamps (NDA video). Still useful to (a) prove the extraction pipeline
and (b) compare its spatial features to DINOv2/ResNet on league/ball.
"""
import sys, os, time
import numpy as np
import torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dinov2_probe import build_records, probe
from huggingface_hub import hf_hub_download
from PIL import Image

REPO = "Voxel51/SoccerNet-V3"
MODEL = "facebook/vjepa2-vitl-fpc64-256"


@torch.no_grad()
def extract_vjepa2(records):
    from transformers import AutoModel, AutoVideoProcessor
    proc = AutoVideoProcessor.from_pretrained(MODEL)
    model = AutoModel.from_pretrained(MODEL, dtype=torch.float16).cuda().eval()
    T = model.config.frames_per_clip
    feats = []; t0 = time.time(); B = 4; gpu_t = 0.0
    for i in range(0, len(records), B):
        batch = records[i:i + B]
        clips = []
        for r in batch:
            p = hf_hub_download(REPO, r["filepath"], repo_type="dataset")
            img = np.array(Image.open(p).convert("RGB"))
            clips.append(np.repeat(img[None], T, axis=0))   # [T,H,W,3] static clip
        inp = proc(clips, return_tensors="pt").to("cuda")
        g0 = time.time()
        out = model(**{k: v.half() if v.dtype == torch.float32 else v for k, v in inp.items()})
        emb = out.last_hidden_state.float().mean(1)         # mean-pool spatiotemporal tokens
        torch.cuda.synchronize(); gpu_t += time.time() - g0
        feats.append(emb.cpu().numpy())
    X = np.concatenate(feats)
    print(f"vjepa2: dim={X.shape[1]} | {len(records)} clips, GPU {gpu_t:.1f}s "
          f"({len(records)/gpu_t:.1f} clip/s GPU-only), wall {time.time()-t0:.0f}s")
    return X


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 600
    recs = build_records(n)
    leagues = sorted(set(r["league"] for r in recs)); lg2i = {l: i for i, l in enumerate(leagues)}
    y_ball = np.array([r["ball"] for r in recs])
    y_lg = np.array([lg2i[r["league"]] for r in recs])
    X = extract_vjepa2(recs)
    a_ball, e_ball = probe(X, y_ball, "vjepa2", "binary")
    a_lg, _ = probe(X, y_lg, "vjepa2", "multi")
    print(f"\n==== V-JEPA2 (STATIC-FRAME, appearance-only lower bound) ====")
    print(f"vjepa2  dim={X.shape[1]}  ball_present acc={a_ball*100:.1f}{e_ball}  league acc={a_lg*100:.1f}")
    print("prior: resnet152 ball-AP=85.4 league=83.9 | dinov2 ball-AP=86.0 league=92.2")


if __name__ == "__main__":
    main()
