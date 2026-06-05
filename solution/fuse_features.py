"""
Generalised multi-stream feature fusion.

Fuse an arbitrary list of feature streams (ResNet/Baidu/DINOv3/V-JEPA2/...), each
with its own native fps and an optional per-stream PCA reduction, aligned to a
common target fps (default 2), concatenated, and saved as <half>_<out>.npy in the
SoccerNet layout -> train with dense_run.py --features <out> --framerate <target>.

Stream spec: "feature_name.npy:native_fps:pca_dim"  (pca_dim=0 -> no reduction)
Examples:
  --streams "ResNET_TF2_PCA512.npy:2:0" "baidu_soccer_embeddings.npy:1:512"
  --streams "dinov3.npy:2:0" "baidu_soccer_embeddings.npy:1:512" "vjepa2.npy:2:0"

PCA is fit once per stream on a train subsample and cached to disk (reused for
test/valid). Mirrors the validated fuse_reduced.py logic, generalised.
"""
import os, sys, time, argparse
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from spotting import DATA_ROOT, npy_complete
from SoccerNet.utils import getListGames


def parse_stream(spec):
    name, fps, pca = spec.split(":")
    return {"name": name, "fps": float(fps), "pca": int(pca)}


def load_feat(game, half, name):
    return np.load(os.path.join(DATA_ROOT, game, f"{half}_{name}")).reshape(
        -1, np.load(os.path.join(DATA_ROOT, game, f"{half}_{name}"), mmap_mode="r").shape[-1]).astype(np.float32)


def fit_pca(name, dim, fit_games, n_per=300, seed=0):
    cpath = os.path.join(DATA_ROOT, f"{name}.pca{dim}.comp.npy")
    mpath = os.path.join(DATA_ROOT, f"{name}.pca{dim}.mean.npy")
    if os.path.exists(cpath) and os.path.exists(mpath):
        return np.load(cpath), np.load(mpath)
    from sklearn.decomposition import PCA
    rng = np.random.RandomState(seed); samples = []
    for g in fit_games:
        p = os.path.join(DATA_ROOT, g, f"1_{name}")
        if npy_complete(p):
            a = np.load(p).reshape(-1, np.load(p, mmap_mode="r").shape[-1])
            idx = rng.choice(len(a), min(len(a), n_per), replace=False)
            samples.append(a[idx].astype(np.float32))
    X = np.concatenate(samples)
    print(f"[PCA {name}] fit {X.shape} -> {dim}", flush=True)
    pca = PCA(n_components=dim, svd_solver="randomized", random_state=seed).fit(X)
    np.save(cpath, pca.components_.astype(np.float32)); np.save(mpath, pca.mean_.astype(np.float32))
    return pca.components_.astype(np.float32), pca.mean_.astype(np.float32)


def align(arr, native_fps, target_fps, L_t):
    """Resample [L_s, D] from native_fps to target grid of length L_t (nearest)."""
    idx = np.clip(np.floor(np.arange(L_t) * native_fps / target_fps).astype(int), 0, len(arr) - 1)
    return arr[idx]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--streams", nargs="+", required=True)
    ap.add_argument("--out", required=True, help="output feature filename, e.g. fused_dino_baidu.npy")
    ap.add_argument("--target_fps", type=float, default=2.0)
    ap.add_argument("--splits", nargs="+", default=["test", "train"])
    ap.add_argument("--pca_fit_games", type=int, default=120)
    ap.add_argument("--max_games", type=int, default=None)
    args = ap.parse_args()

    streams = [parse_stream(s) for s in args.streams]
    print("streams:", streams)

    # fit PCA where requested (on train subsample)
    fit_games = getListGames("train")[:args.pca_fit_games]
    for s in streams:
        s["P"] = s["M"] = None
        if s["pca"] > 0:
            s["P"], s["M"] = fit_pca(s["name"], s["pca"], fit_games)

    done = 0; t0 = time.time()
    for split in args.splits:
        games = getListGames(split)
        if args.max_games:
            games = games[:args.max_games]
        for g in games:
            for h in (1, 2):
                outp = os.path.join(DATA_ROOT, g, f"{h}_{args.out}")
                if os.path.exists(outp):
                    done += 1; continue
                paths = [os.path.join(DATA_ROOT, g, f"{h}_{s['name']}") for s in streams]
                if not all(npy_complete(p) for p in paths):
                    continue
                arrs = []
                for s, p in zip(streams, paths):
                    a = np.load(p).reshape(-1, np.load(p, mmap_mode="r").shape[-1]).astype(np.float32)
                    if s["P"] is not None:
                        a = (a - s["M"]) @ s["P"].T
                    arrs.append((a, s["fps"]))
                L_t = min(int(len(a) * args.target_fps / fps) for a, fps in arrs)
                fused = np.concatenate([align(a, fps, args.target_fps, L_t) for a, fps in arrs], axis=1)
                np.save(outp, fused.astype(np.float32)); done += 1
        print(f"[{split}] saved so far={done} dim={fused.shape[1] if done else '?'} ({time.time()-t0:.0f}s)", flush=True)
    print(f"FUSE-COMPLETE out={args.out} halves={done} ({time.time()-t0:.0f}s)")


if __name__ == "__main__":
    main()
