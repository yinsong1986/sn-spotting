"""
V-JEPA 2 (video SSL) clip-feature extractor for SoccerNet.

For each output timestep (at --fps), builds a centred 64-frame clip sampled at
--clip_fps, runs frozen V-JEPA 2, mean-pools spatiotemporal tokens, and saves
<half>_<feature>.npy of shape [L, D] in the SoccerNet layout (alignable/fusable
like the other features). Unlike per-frame backbones, this captures MOTION -- the
signal that matters for the tight metric.

NOTE ON COST: dense clips are expensive (~7 clips/s for 64-frame ViT-L). Lower
--fps (e.g. 1.0) and upsample later, or extract only around candidates, for full
matches. The self-test (--self_test) runs creds-free on a synthesised clip.
"""
import os, sys, time, argparse
import numpy as np
import torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from video_utils import decode_all, games_with_video, make_synthetic_video, ffprobe_meta, DATA_ROOT

MODEL = "facebook/vjepa2-vitl-fpc64-256"


def build_model(model_id):
    from transformers import AutoModel, AutoVideoProcessor
    proc = AutoVideoProcessor.from_pretrained(model_id)
    model = AutoModel.from_pretrained(model_id, dtype=torch.float16).cuda().eval()
    return proc, model


@torch.no_grad()
def extract_video(proc, model, path, fps, clip_fps, batch=4):
    T = model.config.frames_per_clip                       # 64
    dur, _ = ffprobe_meta(path)
    frames = decode_all(path, clip_fps, 256, 256)          # [N,256,256,3] @clip_fps
    N = len(frames)
    if N == 0:
        return np.zeros((0, model.config.hidden_size), np.float32)
    n_steps = max(1, int(dur * fps))
    # centre native-frame index (in clip_fps units) for each output step
    centers = [int(round((k / fps) * clip_fps)) for k in range(n_steps)]
    feats = []
    for i in range(0, len(centers), batch):
        clips = []
        for c in centers[i:i + batch]:
            idx = np.clip(np.arange(c - T // 2, c + T // 2), 0, N - 1)
            clips.append(frames[idx])                      # [T,256,256,3]
        inp = proc(clips, return_tensors="pt").to("cuda")
        inp = {k: (v.half() if v.dtype == torch.float32 else v) for k, v in inp.items()}
        out = model(**inp).last_hidden_state               # [B,tokens,D]
        feats.append(out.float().mean(1).cpu().numpy())
    return np.concatenate(feats)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--feature", default="vjepa2.npy")
    ap.add_argument("--fps", type=float, default=2.0, help="output timesteps/sec")
    ap.add_argument("--clip_fps", type=float, default=16.0, help="frame rate within a 64-frame clip")
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--self_test", action="store_true")
    ap.add_argument("--video", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--split", default="test")
    ap.add_argument("--video_name", default="224p.mkv")
    args = ap.parse_args()

    if args.self_test:
        import tempfile
        vid = make_synthetic_video(os.path.join(tempfile.gettempdir(), "sn_selftest.mkv"),
                                   seconds=12, width=256, height=256)
        proc, model = build_model(args.model)
        t = time.time(); X = extract_video(proc, model, vid, args.fps, args.clip_fps, args.batch)
        print(f"[SELF-TEST] vjepa2 features {X.shape} from 12s@{args.fps}fps in {time.time()-t:.1f}s")
        assert X.ndim == 2 and X.shape[1] == model.config.hidden_size and X.shape[0] == int(12 * args.fps)
        print("[SELF-TEST] OK: shape/layout valid -> ready for real videos")
        return

    proc, model = build_model(args.model)
    print(f"model={args.model} dim={model.config.hidden_size} fps={args.fps} clip_fps={args.clip_fps}")

    if args.video:
        X = extract_video(proc, model, args.video, args.fps, args.clip_fps, args.batch)
        np.save(args.out, X); print(f"saved {args.out} {X.shape}")
        return

    todo = games_with_video(args.split, args.video_name, args.feature)
    print(f"{len(todo)} games to process")
    for gi, (g, halves) in enumerate(todo):
        for h in halves:
            t = time.time()
            X = extract_video(proc, model, os.path.join(DATA_ROOT, g, f"{h}_{args.video_name}"),
                              args.fps, args.clip_fps, args.batch)
            np.save(os.path.join(DATA_ROOT, g, f"{h}_{args.feature}"), X)
            print(f"[{gi+1}/{len(todo)}] {g[:40]} h{h} -> {X.shape} ({time.time()-t:.0f}s)", flush=True)
    print("VJEPA2-EXTRACT-COMPLETE")


if __name__ == "__main__":
    main()
