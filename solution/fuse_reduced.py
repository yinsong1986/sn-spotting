"""
Build a low-dim fused feature that is fast to train on:
  1. Fit PCA(512) on a subsample of train Baidu frames (8576 -> 512).
  2. For every train+test half: PCA-reduce Baidu (1 fps) -> 512d, upsample to 2 fps,
     concatenate with ResNet_TF2_PCA512 (2 fps, 512d) -> 1024d @ 2 fps.
Result (~18 GB total) fits in page cache => fast epochs, while keeping Baidu's
semantics at the 2 fps resolution the tight metric needs.
Saves {half}_fused1024.npy ; train with dense_run.py --features fused1024.npy --framerate 2.
"""
import os, sys, time
import numpy as np
from sklearn.decomposition import PCA
from SoccerNet.utils import getListGames
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from spotting import npy_complete

DATA = "/home/ubuntu/SoccerNet"
RESNET = "ResNET_TF2_PCA512.npy"
BAIDU = "baidu_soccer_embeddings.npy"
OUT = "fused1024.npy"
np.random.seed(0)

# 1. Fit PCA(512) on a subsample of train Baidu
t0 = time.time()
samples = []
for g in getListGames("train")[:150]:
    bp = os.path.join(DATA, g, f"1_{BAIDU}")
    if npy_complete(bp):
        b = np.load(bp).reshape(-1, 8576)
        idx = np.random.choice(len(b), min(len(b), 400), replace=False)
        samples.append(b[idx].astype(np.float32))
X = np.concatenate(samples)
print(f"[PCA] fitting on {X.shape} ({time.time()-t0:.0f}s)", flush=True)
pca = PCA(n_components=512, svd_solver="randomized", random_state=0).fit(X)
print(f"[PCA] fitted, explained var={pca.explained_variance_ratio_.sum():.3f} ({time.time()-t0:.0f}s)", flush=True)
np.save(os.path.join(DATA, "baidu_pca512_components.npy"), pca.components_.astype(np.float32))
np.save(os.path.join(DATA, "baidu_pca512_mean.npy"), pca.mean_.astype(np.float32))

# 2. Transform + fuse all
done = 0
for split in ["test", "train"]:
    for g in getListGames(split):
        for h in (1, 2):
            outp = os.path.join(DATA, g, f"{h}_{OUT}")
            if os.path.exists(outp):
                done += 1; continue
            rp = os.path.join(DATA, g, f"{h}_{RESNET}")
            bp = os.path.join(DATA, g, f"{h}_{BAIDU}")
            if not (npy_complete(rp) and npy_complete(bp)):
                continue
            try:
                r = np.load(rp).reshape(-1, 512).astype(np.float32)        # 2fps
                b = np.load(bp).reshape(-1, 8576).astype(np.float32)       # 1fps
                br = pca.transform(b).astype(np.float32)                   # [L1,512]
                br2 = np.repeat(br, 2, axis=0)                             # ->2fps
                L = min(len(r), len(br2))
                fused = np.concatenate([r[:L], br2[:L]], axis=1)           # [L,1024]
                np.save(outp, fused); done += 1
            except Exception as e:
                print(f"[ERR] {g} h{h}: {e}", flush=True)
    print(f"[{split}] done so far={done} ({time.time()-t0:.0f}s)", flush=True)
print(f"FUSE1024-COMPLETE done={done} ({time.time()-t0:.0f}s)", flush=True)
