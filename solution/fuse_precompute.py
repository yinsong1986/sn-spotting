"""
Precompute fused features = ResNET_TF2_PCA512 (2 fps, 512d) concatenated with
baidu_soccer_embeddings (1 fps, 8576d) upsampled to 2 fps -> 9088d @ 2 fps.

This gives the dense model Baidu's rich semantics AT the 2 fps temporal
resolution that the tight metric needs (Baidu alone is only 1 fps). Saves
{half}_fused_pca_baidu.npy per game so the existing dense_run.py can train on it
unchanged via --features fused_pca_baidu.npy --framerate 2.
"""
import os, sys, time
import numpy as np
from SoccerNet.utils import getListGames
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from spotting import npy_complete

DATA = "/home/ubuntu/SoccerNet"
PCA = "ResNET_TF2_PCA512.npy"
BAIDU = "baidu_soccer_embeddings.npy"
OUT = "fused_pca_baidu.npy"
splits = sys.argv[1:] or ["test", "train"]

games = []
for s in splits:
    games += getListGames(s)

t0 = time.time(); done = 0; skipped = 0
for gi, g in enumerate(games):
    for half in (1, 2):
        outp = os.path.join(DATA, g, f"{half}_{OUT}")
        if os.path.exists(outp):
            skipped += 1; continue
        pp = os.path.join(DATA, g, f"{half}_{PCA}")
        bp = os.path.join(DATA, g, f"{half}_{BAIDU}")
        if not (npy_complete(pp) and npy_complete(bp)):
            continue
        try:
            p = np.load(pp).reshape(-1, 512).astype(np.float32)          # [L2,512] @2fps
            b = np.load(bp).reshape(-1, 8576).astype(np.float32)         # [L1,8576] @1fps
            b2 = np.repeat(b, 2, axis=0)                                 # ->2fps
            L = min(len(p), len(b2))
            fused = np.concatenate([p[:L], b2[:L]], axis=1)              # [L,9088]
            np.save(outp, fused)
            done += 1
        except Exception as e:
            print(f"[ERR] {g} h{half}: {e}", flush=True)
    if (gi + 1) % 50 == 0:
        print(f"[{gi+1}/{len(games)}] done={done} skipped={skipped} elapsed={time.time()-t0:.0f}s", flush=True)
print(f"FUSE-COMPLETE done={done} skipped={skipped} elapsed={time.time()-t0:.0f}s", flush=True)
