"""
Per-frame image-backbone feature extractor (DINOv3 / DINOv2) for SoccerNet.

Decodes each half at --fps (default 2, to align with ResNet/Baidu) at --image_size,
runs a frozen ViT, and saves <half>_<feature>.npy of shape [L, D] in the SoccerNet
layout -> consumable unchanged by dense_run.py (--features ... --framerate 2) and
fusable via the fusion script.

DINOv3 (facebook/dinov3-*) is gated: set HF_TOKEN. Falls back to DINOv2 otherwise.

Modes:
  self-test : synthesise a clip and extract (no creds)  -> --self_test
  single    : one video file                            -> --video PATH --out OUT.npy
  batch     : all games in a split                      -> --split test --video_name 224p.mkv
"""
import os, sys, time, argparse
import numpy as np
import torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from video_utils import decode_all, wh_for_height, games_with_video, make_synthetic_video, DATA_ROOT


def build_model(model_id, image_size):
    from transformers import AutoModel, AutoImageProcessor
    proc = AutoImageProcessor.from_pretrained(model_id)
    # raise the working resolution (small-object / ball sensitivity lever)
    if hasattr(proc, "size") and isinstance(proc.size, dict):
        if "shortest_edge" in proc.size:
            proc.size = {"shortest_edge": image_size}
        else:
            proc.size = {"height": image_size, "width": image_size}
    if hasattr(proc, "crop_size"):
        proc.crop_size = {"height": image_size, "width": image_size}
    model = AutoModel.from_pretrained(model_id, dtype=torch.float16).cuda().eval()
    return proc, model


@torch.no_grad()
def extract_video(proc, model, path, fps, dec_h, batch=64, pool="cls"):
    from PIL import Image
    w, h = wh_for_height(dec_h)
    arr = decode_all(path, fps, w, h)             # [N,h,w,3] uint8
    feats = []
    for i in range(0, len(arr), batch):
        imgs = [Image.fromarray(a) for a in arr[i:i + batch]]
        inp = proc(images=imgs, return_tensors="pt").to("cuda")
        out = model(**inp).last_hidden_state       # [B,T,D]
        emb = out[:, 0] if pool == "cls" else out.mean(1)
        feats.append(emb.float().cpu().numpy())
    return np.concatenate(feats) if feats else np.zeros((0, model.config.hidden_size), np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="facebook/dinov3-vitb16-pretrain-lvd1689m")
    ap.add_argument("--feature", default="dinov3.npy")
    ap.add_argument("--fps", type=float, default=2.0)
    ap.add_argument("--image_size", type=int, default=512)
    ap.add_argument("--decode_height", type=int, default=512)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--pool", default="cls", choices=["cls", "mean"])
    ap.add_argument("--self_test", action="store_true")
    ap.add_argument("--video", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--split", default="test")
    ap.add_argument("--video_name", default="224p.mkv")
    args = ap.parse_args()

    if args.self_test:
        import tempfile
        vid = make_synthetic_video(os.path.join(tempfile.gettempdir(), "sn_selftest.mkv"), seconds=12)
        # tiny model so the test runs without DINOv3 access
        proc, model = build_model("facebook/dinov2-small", 224)
        t = time.time(); X = extract_video(proc, model, vid, args.fps, 224, batch=16, pool=args.pool)
        print(f"[SELF-TEST] dinov2-small features {X.shape} from 12s@{args.fps}fps in {time.time()-t:.1f}s")
        assert X.ndim == 2 and X.shape[0] == int(12 * args.fps) and X.shape[1] == model.config.hidden_size
        print("[SELF-TEST] OK: shape/layout valid -> ready for real videos")
        return

    proc, model = build_model(args.model, args.image_size)
    print(f"model={args.model} dim={model.config.hidden_size} fps={args.fps} img={args.image_size}")

    if args.video:
        X = extract_video(proc, model, args.video, args.fps, args.decode_height, args.batch, args.pool)
        np.save(args.out, X); print(f"saved {args.out} {X.shape}")
        return

    todo = games_with_video(args.split, args.video_name, args.feature)
    print(f"{len(todo)} games to process")
    for gi, (g, halves) in enumerate(todo):
        for h in halves:
            t = time.time()
            X = extract_video(proc, model, os.path.join(DATA_ROOT, g, f"{h}_{args.video_name}"),
                              args.fps, args.decode_height, args.batch, args.pool)
            np.save(os.path.join(DATA_ROOT, g, f"{h}_{args.feature}"), X)
            print(f"[{gi+1}/{len(todo)}] {g[:40]} h{h} -> {X.shape} ({time.time()-t:.0f}s)", flush=True)
    print("DINOV3-EXTRACT-COMPLETE")


if __name__ == "__main__":
    main()
