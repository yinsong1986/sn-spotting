"""
SoccerNet Action Spotting - experiment harness (Phase 0/1).

Self-contained training + dense spotting inference + official tight Average-mAP
evaluation that operates ONLY on games already present on local disk. This lets us
validate the full pipeline and iterate while the (slow) dataset download continues
in the background, and scales to the full split once everything is downloaded.

Reuses the proven NetVLAD++ architecture from
Benchmarks/TemporallyAwarePooling/src/model.py and supports arbitrary feature sets
(ResNET_TF2_PCA512.npy -> 512d, baidu_soccer_embeddings.npy -> 8576d, ...).
"""
import os, sys, json, time, argparse, glob, logging
import numpy as np
from numpy.lib import format as npf
import torch


def npy_complete(path):
    """True iff `path` is a fully-written .npy file (header + all data bytes).
    Guards against reading feature files still being downloaded in background."""
    try:
        with open(path, "rb") as f:
            major, _ = npf.read_magic(f)
            if major == 1:
                shape, _, dtype = npf.read_array_header_1_0(f)
            else:
                shape, _, dtype = npf.read_array_header_2_0(f)
            hdr_end = f.tell()
        return os.path.getsize(path) == hdr_end + int(np.prod(shape)) * dtype.itemsize
    except Exception:
        return False

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "Benchmarks", "TemporallyAwarePooling", "src"))
from model import Model            # NetVLAD++ etc.
from loss import NLLLoss

from SoccerNet.utils import getListGames
from SoccerNet.Evaluation.ActionSpotting import label2vector, predictions2vector, average_mAP
from SoccerNet.Evaluation.utils import EVENT_DICTIONARY_V2, INVERSE_EVENT_DICTIONARY_V2

DATA_ROOT = os.environ.get("SN_DATA", "/home/ubuntu/SoccerNet")
NUM_CLASSES = 17
LABELS = "Labels-v2.json"


# --------------------------------------------------------------------------- #
# Local-subset helpers
# --------------------------------------------------------------------------- #
def local_games(split, feature, need_labels=True, max_games=None):
    """Games in the official `split` whose feature halves (and labels) are on disk."""
    out = []
    for g in getListGames(split):
        ok = all(npy_complete(os.path.join(DATA_ROOT, g, f"{h}_{feature}")) for h in (1, 2))
        if need_labels:
            ok = ok and os.path.exists(os.path.join(DATA_ROOT, g, LABELS))
        if ok:
            out.append(g)
    if max_games is not None:
        out = out[:max_games]
    return out


def feats2clip(feats, stride, clip_length, off=0):
    idx = torch.arange(start=0, end=feats.shape[0] - 1, step=stride)
    idxs = []
    for i in torch.arange(-off, clip_length - off):
        idxs.append(idx + i)
    idx = torch.stack(idxs, dim=1).clamp(0, feats.shape[0] - 1)
    return feats[idx, ...]


class FeatureStore:
    """Per-process cache of memmapped feature halves: lazy, low-RAM loading so
    8576-d Baidu features don't have to fit in memory all at once."""
    def __init__(self, feature):
        self.feature = feature
        self.cache = {}

    def half(self, game, h):
        key = (game, h)
        mm = self.cache.get(key)
        if mm is None:
            mm = np.load(os.path.join(DATA_ROOT, game, f"{h}_{self.feature}"), mmap_mode="r")
            mm = mm.reshape(-1, mm.shape[-1])
            self.cache[key] = mm
        return mm


# --------------------------------------------------------------------------- #
# Datasets (chunk-level for train, dense for test) - mirrors the benchmark
# --------------------------------------------------------------------------- #
class ClipDataset(torch.utils.data.Dataset):
    """Chunk-level clips for NetVLAD++. Lazy memmap loading: stores only the
    (game, half, chunk) index and precomputed chunk labels; features are read
    on demand in __getitem__ (per-worker memmap cache)."""
    def __init__(self, games, feature, framerate=2, window_size=15):
        self.wsf = window_size * framerate
        self.feature = feature
        self.store = None
        self.index = []          # (game, half, chunk_i)
        self.labels = []         # list of [C+1] vectors
        for game in games:
            half_labels = {}
            for half in (1, 2):
                mm = np.load(os.path.join(DATA_ROOT, game, f"{half}_{feature}"), mmap_mode="r")
                L = mm.reshape(-1, mm.shape[-1]).shape[0]
                n_chunks = len(range(0, L - 1, self.wsf))
                lab = np.zeros((n_chunks, NUM_CLASSES + 1), np.float32); lab[:, 0] = 1
                half_labels[half] = lab
            ann = json.load(open(os.path.join(DATA_ROOT, game, LABELS)))
            for a in ann["annotations"]:
                t = a["gameTime"]; ev = a["label"]
                half = int(t[0]); mins = int(t[-5:-3]); secs = int(t[-2:])
                frame = framerate * (secs + 60 * mins)
                if ev not in EVENT_DICTIONARY_V2:
                    continue
                lbl = EVENT_DICTIONARY_V2[ev]; ci = frame // self.wsf
                lab = half_labels[half]
                if ci >= lab.shape[0]:
                    continue
                lab[ci, 0] = 0; lab[ci, lbl + 1] = 1
            for half in (1, 2):
                lab = half_labels[half]
                for ci in range(lab.shape[0]):
                    self.index.append((game, half, ci)); self.labels.append(lab[ci])
        self.labels = np.stack(self.labels)

    def __getitem__(self, i):
        if self.store is None:
            self.store = FeatureStore(self.feature)
        game, half, ci = self.index[i]
        mm = self.store.half(game, half)
        s = ci * self.wsf
        clip = np.asarray(mm[s:s + self.wsf], dtype=np.float32)
        if len(clip) < self.wsf:
            clip = np.concatenate([clip, np.repeat(clip[-1:], self.wsf - len(clip), 0)])
        return clip, self.labels[i]

    def __len__(self):
        return len(self.index)


class GameDataset(torch.utils.data.Dataset):
    """Dense per-frame clips for spotting inference."""
    def __init__(self, games, feature, framerate=2, window_size=15):
        self.games = games; self.feature = feature
        self.framerate = framerate; self.wsf = window_size * framerate

    def __getitem__(self, i):
        game = self.games[i]
        clips = []
        for half in (1, 2):
            f = np.load(os.path.join(DATA_ROOT, game, f"{half}_{self.feature}"))
            f = f.reshape(-1, f.shape[-1])
            f = feats2clip(torch.from_numpy(f), stride=1, off=int(self.wsf / 2), clip_length=self.wsf)
            clips.append(f)
        return game, clips[0], clips[1]

    def __len__(self):
        return len(self.games)


# --------------------------------------------------------------------------- #
# NMS + spotting JSON
# --------------------------------------------------------------------------- #
def nms(scores, window, thresh):
    tmp = np.copy(scores); idxs, vals = [], []
    while np.max(tmp) >= thresh:
        v = np.max(tmp); m = int(np.argmax(tmp))
        vals.append(v); idxs.append(m)
        a = max(0, m - window // 2); b = min(len(tmp), m + window // 2)
        tmp[a:b] = -1
    return list(zip(idxs, vals))


@torch.no_grad()
def predict_game(model, feat_h1, feat_h2, framerate, nms_window, nms_thresh):
    preds = []
    halves = []
    for feat in (feat_h1, feat_h2):
        out = []
        for b in range(int(np.ceil(len(feat) / 256))):
            chunk = feat[256 * b: 256 * (b + 1)].cuda()
            out.append(model(chunk).cpu().numpy())
        halves.append(np.concatenate(out)[:, 1:])  # drop background col
    for half, ts in enumerate(halves):
        for l in range(NUM_CLASSES):
            for fi, conf in nms(ts[:, l], nms_window * framerate, nms_thresh):
                secs = int((fi // framerate) % 60); mins = int((fi // framerate) // 60)
                preds.append({
                    "gameTime": f"{half+1} - {mins}:{secs}",
                    "label": INVERSE_EVENT_DICTIONARY_V2[l],
                    "position": str(int((fi / framerate) * 1000)),
                    "half": str(half + 1),
                    "confidence": str(conf),
                })
    return preds


# --------------------------------------------------------------------------- #
# Subset-safe official tight evaluation
# --------------------------------------------------------------------------- #
def evaluate_tight(games, preds_dir, framerate=2, metric="tight"):
    deltas = {"tight": np.arange(5) + 1, "loose": np.arange(12) * 5 + 5}[metric]
    targets, detections, closests = [], [], []
    for game in games:
        labels = json.load(open(os.path.join(DATA_ROOT, game, LABELS)))
        l1, l2 = label2vector(labels, num_classes=NUM_CLASSES, version=2,
                              EVENT_DICTIONARY=EVENT_DICTIONARY_V2, framerate=framerate)
        pj = json.load(open(os.path.join(preds_dir, game, "results_spotting.json")))
        p1, p2 = predictions2vector(pj, num_classes=NUM_CLASSES, version=2,
                                    EVENT_DICTIONARY=EVENT_DICTIONARY_V2, framerate=framerate)
        for lab, pred in ((l1, p1), (l2, p2)):
            targets.append(lab); detections.append(pred)
            closest = np.zeros(lab.shape) - 1
            for c in range(lab.shape[-1]):
                idx = np.where(lab[:, c] != 0)[0].tolist()
                if not idx:
                    continue
                idx.insert(0, -idx[0]); idx.append(2 * closest.shape[0])
                for i in range(1, len(idx) - 1):
                    s = max(0, (idx[i - 1] + idx[i]) // 2)
                    e = min(closest.shape[0], (idx[i] + idx[i + 1]) // 2)
                    closest[s:e, c] = lab[idx[i], c]
            closests.append(closest)
    a_mAP, per_class, a_vis, _, a_unshown, _ = average_mAP(targets, detections, closests, framerate, deltas=deltas)
    return {"a_mAP": a_mAP, "a_mAP_visible": a_vis, "a_mAP_unshown": a_unshown, "per_class": per_class}


# --------------------------------------------------------------------------- #
# Driver
# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", default="ResNET_TF2_PCA512.npy")
    ap.add_argument("--split_train", nargs="+", default=["train"])
    ap.add_argument("--split_test", nargs="+", default=["test"])
    ap.add_argument("--pool", default="NetVLAD++")
    ap.add_argument("--window_size", type=int, default=15)
    ap.add_argument("--vocab_size", type=int, default=64)
    ap.add_argument("--framerate", type=int, default=2)
    ap.add_argument("--batch_size", type=int, default=256)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--patience", type=int, default=10)
    ap.add_argument("--max_train_games", type=int, default=None)
    ap.add_argument("--max_test_games", type=int, default=None)
    ap.add_argument("--nms_window", type=int, default=30)
    ap.add_argument("--nms_threshold", type=float, default=0.0)
    ap.add_argument("--model_dir", default=os.path.join(REPO, "solution", "runs", "exp"))
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    torch.manual_seed(args.seed); np.random.seed(args.seed)
    os.makedirs(args.model_dir, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s",
                        handlers=[logging.FileHandler(os.path.join(args.model_dir, "log.txt")),
                                  logging.StreamHandler()])
    log = logging.info

    train_games = []
    for s in args.split_train:
        train_games += local_games(s, args.features, max_games=None)
    if args.max_train_games:
        train_games = train_games[:args.max_train_games]
    test_games = []
    for s in args.split_test:
        test_games += local_games(s, args.features, max_games=None)
    if args.max_test_games:
        test_games = test_games[:args.max_test_games]
    log(f"features={args.features} pool={args.pool} | train_games={len(train_games)} test_games={len(test_games)}")
    if not train_games or not test_games:
        log("Not enough local data yet; exiting."); return

    train_ds = ClipDataset(train_games, args.features, args.framerate, args.window_size)
    feat_dim = train_ds[0][0].shape[-1]
    log(f"feature_dim={feat_dim} | train clips={len(train_ds)}")
    train_loader = torch.utils.data.DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                                               num_workers=4, pin_memory=True)

    model = Model(input_size=feat_dim, num_classes=NUM_CLASSES, window_size=args.window_size,
                  vocab_size=args.vocab_size, framerate=args.framerate, pool=args.pool).cuda()
    nparams = sum(p.numel() for p in model.parameters() if p.requires_grad)
    log(f"model params={nparams/1e6:.2f}M")
    crit = NLLLoss()
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, "min", patience=args.patience)

    best = 9e9
    for epoch in range(args.epochs):
        model.train(); t0 = time.time(); tot = 0.0; n = 0
        for feats, labels in train_loader:
            feats = feats.cuda().float(); labels = labels.cuda().float()
            out = model(feats); loss = crit(labels, out)
            opt.zero_grad(); loss.backward(); opt.step()
            tot += loss.item() * feats.size(0); n += feats.size(0)
        avg = tot / max(n, 1); sched.step(avg)
        if avg < best:
            best = avg
            torch.save({"state_dict": model.state_dict(), "epoch": epoch}, os.path.join(args.model_dir, "model.pth.tar"))
        log(f"epoch {epoch+1}/{args.epochs} loss={avg:.4e} lr={opt.param_groups[0]['lr']:.1e} ({time.time()-t0:.1f}s)")

    # ---- inference + tight eval ----
    ckpt = torch.load(os.path.join(args.model_dir, "model.pth.tar"), weights_only=False)
    model.load_state_dict(ckpt["state_dict"]); model.eval()
    preds_dir = os.path.join(args.model_dir, "preds")
    test_ds = GameDataset(test_games, args.features, args.framerate, args.window_size)
    t0 = time.time()
    for i in range(len(test_ds)):
        game, fh1, fh2 = test_ds[i]
        preds = predict_game(model, fh1, fh2, args.framerate, args.nms_window, args.nms_threshold)
        gd = os.path.join(preds_dir, game); os.makedirs(gd, exist_ok=True)
        json.dump({"UrlLocal": game, "predictions": preds}, open(os.path.join(gd, "results_spotting.json"), "w"))
    log(f"inference on {len(test_games)} games done ({time.time()-t0:.1f}s)")

    # Official tight metric is always computed at 2 fps regardless of feature fps;
    # prediction positions are stored in ms (real time) so this stays comparable.
    res = evaluate_tight(test_games, preds_dir, 2, metric="tight")
    log(f"==== TIGHT Average-mAP = {res['a_mAP']*100:.2f}  (visible={res['a_mAP_visible']*100:.2f} "
        f"unshown={res['a_mAP_unshown']*100:.2f}) on {len(test_games)} games ====")
    res_loose = evaluate_tight(test_games, preds_dir, 2, metric="loose")
    log(f"==== LOOSE Average-mAP = {res_loose['a_mAP']*100:.2f} on {len(test_games)} games ====")
    json.dump({"tight": res["a_mAP"], "loose": res_loose["a_mAP"], "n_test": len(test_games),
               "n_train": len(train_games)}, open(os.path.join(args.model_dir, "metrics.json"), "w"))


if __name__ == "__main__":
    main()
