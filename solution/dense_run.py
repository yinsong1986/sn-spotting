"""
Phase-2 driver: train/evaluate the DenseSpotter (per-frame prediction) for precise
action spotting, reusing the data + tight-metric plumbing from spotting.py.

Key differences vs the NetVLAD++ baseline:
  * dense per-frame targets (event labelled positive within +-radius frames)
  * focal loss to handle extreme positive sparsity
  * fully-convolutional inference over a whole half, then per-class peak NMS
This is the architecture aimed at the *tight* Average-mAP that tops the leaderboard.
"""
import os, sys, json, time, argparse, logging
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from spotting import (DATA_ROOT, NUM_CLASSES, LABELS, local_games, npy_complete,
                      nms, evaluate_tight, FeatureStore)
from dense import DenseSpotter, focal_bce
from SoccerNet.utils import getListGames
from SoccerNet.Evaluation.utils import EVENT_DICTIONARY_V2, INVERSE_EVENT_DICTIONARY_V2


def load_half(game, half, feature):
    f = np.load(os.path.join(DATA_ROOT, game, f"{half}_{feature}"))
    return f.reshape(-1, f.shape[-1]).astype(np.float32)


def dense_targets(game, half, length, framerate, radius, disp_radius=4):
    """Returns (cls, disp, mask), each [length, NUM_CLASSES]:
      cls  : 1 within +-radius frames of each event (classification target)
      disp : signed offset (event_frame - f) within +-disp_radius (regression target)
      mask : 1 where disp is defined (within +-disp_radius of an event)."""
    cls = np.zeros((length, NUM_CLASSES), np.float32)
    disp = np.zeros((length, NUM_CLASSES), np.float32)
    mask = np.zeros((length, NUM_CLASSES), np.float32)
    ann = json.load(open(os.path.join(DATA_ROOT, game, LABELS)))
    for a in ann["annotations"]:
        t = a["gameTime"]
        if int(t[0]) != half:
            continue
        ev = a["label"]
        if ev not in EVENT_DICTIONARY_V2:
            continue
        if "position" in a:
            frame = int(framerate * (int(a["position"]) / 1000))
        else:
            frame = framerate * (int(t[-2:]) + 60 * int(t[-5:-3]))
        c = EVENT_DICTIONARY_V2[ev]
        for d in range(-radius, radius + 1):
            fi = frame + d
            if 0 <= fi < length:
                cls[fi, c] = 1.0
        for d in range(-disp_radius, disp_radius + 1):
            fi = frame + d
            if 0 <= fi < length:
                disp[fi, c] = frame - fi   # offset toward the event
                mask[fi, c] = 1.0
    return cls, disp, mask


class DenseWindows(torch.utils.data.Dataset):
    """Fixed-length windows across all train halves (batchable), lazy memmap so
    8576-d Baidu features stay on disk. Only window indices + small per-half
    target arrays are held in RAM. Returns (feat, cls, disp, mask)."""
    def __init__(self, games, feature, framerate=2, window=256, stride=128, radius=1, disp_radius=4):
        self.feature = feature; self.window = window
        self.store = None
        self.index = []          # (game, half, start)
        self.cls = {}; self.disp = {}; self.mask = {}
        for g in games:
            for h in (1, 2):
                mm = np.load(os.path.join(DATA_ROOT, g, f"{h}_{feature}"), mmap_mode="r")
                L = mm.reshape(-1, mm.shape[-1]).shape[0]
                c, d, m = dense_targets(g, h, L, framerate, radius, disp_radius)
                self.cls[(g, h)] = c; self.disp[(g, h)] = d; self.mask[(g, h)] = m
                for s in range(0, max(1, L - window + 1), stride):
                    self.index.append((g, h, s))
                if L >= window and (L - window) % stride != 0:
                    self.index.append((g, h, L - window))

    def __getitem__(self, i):
        if self.store is None:
            self.store = FeatureStore(self.feature)
        g, h, s = self.index[i]
        mm = self.store.half(g, h)
        f = np.asarray(mm[s:s + self.window], dtype=np.float32)
        c = self.cls[(g, h)][s:s + self.window]
        d = self.disp[(g, h)][s:s + self.window]
        m = self.mask[(g, h)][s:s + self.window]
        if len(f) < self.window:
            pad = self.window - len(f)
            f = np.concatenate([f, np.repeat(f[-1:], pad, 0)])
            z = np.zeros((pad, NUM_CLASSES), np.float32)
            c = np.concatenate([c, z]); d = np.concatenate([d, z]); m = np.concatenate([m, z])
        return (torch.from_numpy(f), torch.from_numpy(np.ascontiguousarray(c)),
                torch.from_numpy(np.ascontiguousarray(d)), torch.from_numpy(np.ascontiguousarray(m)))

    def __len__(self):
        return len(self.index)


def soft_nms(scores, window, sigma, thresh):
    """Gaussian Soft-NMS over a 1-D score sequence: instead of zeroing the
    neighbourhood of each detected peak, decay neighbours by a Gaussian of the
    distance. Keeps nearby distinct events and typically improves mAP."""
    tmp = np.copy(scores).astype(np.float64)
    out = []
    idx = np.arange(len(tmp))
    while True:
        m = int(np.argmax(tmp)); v = tmp[m]
        if v < thresh:
            break
        out.append((m, float(scores[m])))
        d = idx - m
        decay = 1.0 - np.exp(-(d * d) / (2.0 * sigma * sigma))
        # only decay within +-window, leave far away untouched
        decay[np.abs(d) > window] = 1.0
        tmp = tmp * decay
        tmp[m] = -1
    return out


@torch.no_grad()
def infer_game(model, game, feature, framerate, nms_window, nms_thresh, peak_thresh,
               nms_mode="hard", soft_sigma=None):
    preds = []
    for half in (1, 2):
        feat = torch.from_numpy(load_half(game, half, feature)).unsqueeze(0).cuda()
        out = model(feat)
        if isinstance(out, tuple):
            logits, disp = out
            scores = torch.sigmoid(logits)[0].cpu().numpy()   # [L, C]
            disp = disp[0].cpu().numpy()                      # [L, C] offset in frames
        else:
            scores = torch.sigmoid(out)[0].cpu().numpy(); disp = None
        L = len(scores)
        for c in range(NUM_CLASSES):
            seq = scores[:, c].copy()
            seq[seq < peak_thresh] = -1  # restrict NMS to plausible peaks (speed)
            w = nms_window * framerate
            if nms_mode == "soft":
                sig = soft_sigma if soft_sigma else (w / 2.0)
                spots = soft_nms(seq, w, sig, max(nms_thresh, peak_thresh))
            else:
                spots = nms(seq, w, max(nms_thresh, peak_thresh))
            for fi, conf in spots:
                # refine sub-frame position using the displacement head
                rf = fi + float(np.clip(disp[fi, c], -8, 8)) if disp is not None else fi
                rf = min(max(rf, 0), L - 1)
                secs = int((fi // framerate) % 60); mins = int((fi // framerate) // 60)
                preds.append({
                    "gameTime": f"{half} - {mins}:{secs}",
                    "label": INVERSE_EVENT_DICTIONARY_V2[c],
                    "position": str(int((rf / framerate) * 1000)),
                    "half": str(half),
                    "confidence": str(conf),
                })
    return preds


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", default="ResNET_TF2_PCA512.npy")
    ap.add_argument("--split_train", nargs="+", default=["train"])
    ap.add_argument("--split_test", nargs="+", default=["test"])
    ap.add_argument("--framerate", type=int, default=2)
    ap.add_argument("--window", type=int, default=256)
    ap.add_argument("--stride", type=int, default=128)
    ap.add_argument("--radius", type=int, default=1)
    ap.add_argument("--disp_radius", type=int, default=4)
    ap.add_argument("--predict_disp", action="store_true")
    ap.add_argument("--disp_weight", type=float, default=0.2)
    ap.add_argument("--hidden", type=int, default=256)
    ap.add_argument("--n_blocks", type=int, default=8)
    ap.add_argument("--dropout", type=float, default=0.2)
    ap.add_argument("--use_gru", action="store_true")
    ap.add_argument("--mixup", type=float, default=0.0, help="Beta(alpha,alpha) mixup; 0=off")
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--max_train_games", type=int, default=None)
    ap.add_argument("--max_test_games", type=int, default=None)
    ap.add_argument("--nms_window", type=int, default=10)
    ap.add_argument("--nms_threshold", type=float, default=0.0)
    ap.add_argument("--peak_threshold", type=float, default=0.01)
    ap.add_argument("--nms_mode", default="hard", choices=["hard", "soft"])
    ap.add_argument("--soft_sigma", type=float, default=None)
    ap.add_argument("--eval_only", action="store_true")
    ap.add_argument("--model_dir", default=os.path.join(HERE, "runs", "dense"))
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    torch.manual_seed(args.seed); np.random.seed(args.seed)
    os.makedirs(args.model_dir, exist_ok=True)
    json.dump(vars(args), open(os.path.join(args.model_dir, "config.json"), "w"), indent=2)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s",
                        handlers=[logging.FileHandler(os.path.join(args.model_dir, "log.txt")),
                                  logging.StreamHandler()])
    log = logging.info

    train_games = [g for s in args.split_train for g in local_games(s, args.features)]
    test_games = [g for s in args.split_test for g in local_games(s, args.features)]
    if args.max_train_games: train_games = train_games[:args.max_train_games]
    if args.max_test_games: test_games = test_games[:args.max_test_games]
    log(f"DENSE features={args.features} | train_games={len(train_games)} test_games={len(test_games)}")
    if not train_games or not test_games:
        log("Not enough local data yet; exiting."); return

    ds = DenseWindows(train_games, args.features, args.framerate, args.window, args.stride,
                      args.radius, args.disp_radius)
    feat_dim = ds[0][0].shape[-1]
    log(f"feature_dim={feat_dim} | train windows={len(ds)}")
    loader = torch.utils.data.DataLoader(ds, batch_size=args.batch_size, shuffle=True,
                                         num_workers=4, pin_memory=True, drop_last=True)

    model = DenseSpotter(feat_dim, NUM_CLASSES, args.hidden, args.n_blocks, args.dropout,
                         use_gru=args.use_gru, predict_disp=args.predict_disp).cuda()
    log(f"model params={sum(p.numel() for p in model.parameters())/1e6:.2f}M use_gru={args.use_gru} "
        f"mixup={args.mixup} predict_disp={args.predict_disp}")
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)

    if not args.eval_only:
        best = 9e9
        for epoch in range(args.epochs):
            model.train(); t0 = time.time(); tot = 0.0; n = 0
            for feats, cls_t, disp_t, mask_t in loader:
                feats = feats.cuda(non_blocking=True); cls_t = cls_t.cuda(non_blocking=True)
                disp_t = disp_t.cuda(non_blocking=True); mask_t = mask_t.cuda(non_blocking=True)
                if args.mixup > 0:
                    lam = np.random.beta(args.mixup, args.mixup)
                    perm = torch.randperm(feats.size(0), device=feats.device)
                    feats = lam * feats + (1 - lam) * feats[perm]
                    cls_t = lam * cls_t + (1 - lam) * cls_t[perm]
                out = model(feats)
                if args.predict_disp:
                    logits, disp = out
                    loss = focal_bce(logits, cls_t)
                    if mask_t.sum() > 0:
                        dl = torch.nn.functional.smooth_l1_loss(disp * mask_t, disp_t * mask_t, reduction="sum") / mask_t.sum()
                        loss = loss + args.disp_weight * dl
                else:
                    loss = focal_bce(out, cls_t)
                opt.zero_grad(); loss.backward(); opt.step()
                tot += loss.item() * feats.size(0); n += feats.size(0)
            sched.step(); avg = tot / max(n, 1)
            if avg < best:
                best = avg; torch.save({"state_dict": model.state_dict(), "epoch": epoch},
                                       os.path.join(args.model_dir, "model.pth.tar"))
            log(f"epoch {epoch+1}/{args.epochs} focal_loss={avg:.5e} lr={opt.param_groups[0]['lr']:.2e} ({time.time()-t0:.1f}s)")

    ckpt = torch.load(os.path.join(args.model_dir, "model.pth.tar"), weights_only=False)
    model.load_state_dict(ckpt["state_dict"]); model.eval()
    preds_dir = os.path.join(args.model_dir, "preds")
    t0 = time.time()
    for g in test_games:
        preds = infer_game(model, g, args.features, args.framerate,
                           args.nms_window, args.nms_threshold, args.peak_threshold,
                           nms_mode=args.nms_mode, soft_sigma=args.soft_sigma)
        gd = os.path.join(preds_dir, g); os.makedirs(gd, exist_ok=True)
        json.dump({"UrlLocal": g, "predictions": preds}, open(os.path.join(gd, "results_spotting.json"), "w"))
    log(f"inference on {len(test_games)} games done ({time.time()-t0:.1f}s)")

    # Official tight metric always at 2 fps (positions stored in ms -> comparable).
    res = evaluate_tight(test_games, preds_dir, 2, "tight")
    res_l = evaluate_tight(test_games, preds_dir, 2, "loose")
    log(f"==== DENSE TIGHT Average-mAP = {res['a_mAP']*100:.2f} (vis={res['a_mAP_visible']*100:.2f} "
        f"unshown={res['a_mAP_unshown']*100:.2f}) | LOOSE = {res_l['a_mAP']*100:.2f} on {len(test_games)} games ====")
    json.dump({"tight": res["a_mAP"], "loose": res_l["a_mAP"], "n_test": len(test_games),
               "n_train": len(train_games)}, open(os.path.join(args.model_dir, "metrics.json"), "w"))


if __name__ == "__main__":
    main()
