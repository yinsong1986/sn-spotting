"""
Ensemble inference for DenseSpotter models: averages per-frame sigmoid score maps
from several trained models (different seeds / features / configs that share the
output frame grid), then applies Soft-NMS and the official tight evaluation.
Averaging dense score maps before NMS is a reliable late-fusion booster.

Each model_dir must contain config.json (written by dense_run.py) and model.pth.tar.
All models must use the same feature framerate and test on the same games.
"""
import os, sys, json, argparse
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from spotting import (DATA_ROOT, NUM_CLASSES, local_games, evaluate_tight, nms)
from dense import DenseSpotter
from dense_run import load_half, soft_nms
from SoccerNet.Evaluation.utils import INVERSE_EVENT_DICTIONARY_V2


def load_model(mdir):
    cfg = json.load(open(os.path.join(mdir, "config.json")))
    # infer feature dim from a test feature file
    import glob
    feat = cfg["features"]
    sample = None
    for g in local_games(cfg["split_test"][0] if isinstance(cfg["split_test"], list) else "test", feat):
        sample = g; break
    fdim = np.load(os.path.join(DATA_ROOT, sample, f"1_{feat}"), mmap_mode="r").shape[-1]
    model = DenseSpotter(fdim, NUM_CLASSES, cfg.get("hidden", 256), cfg.get("n_blocks", 8),
                         cfg.get("dropout", 0.2), use_gru=cfg.get("use_gru", False)).cuda()
    ckpt = torch.load(os.path.join(mdir, "model.pth.tar"), weights_only=False)
    model.load_state_dict(ckpt["state_dict"]); model.eval()
    return model, cfg


@torch.no_grad()
def ensemble_scores(models, game, feature, framerate):
    """Mean sigmoid score map [L, C] over all models, per half."""
    out = {}
    for half in (1, 2):
        feat = torch.from_numpy(load_half(game, half, feature)).unsqueeze(0).cuda()
        acc = None
        for m in models:
            s = torch.sigmoid(m(feat))[0]
            acc = s if acc is None else acc + s
        out[half] = (acc / len(models)).cpu().numpy()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_dirs", nargs="+", required=True)
    ap.add_argument("--features", default="ResNET_TF2_PCA512.npy")
    ap.add_argument("--framerate", type=int, default=2)
    ap.add_argument("--split_test", nargs="+", default=["test"])
    ap.add_argument("--nms_window", type=int, default=10)
    ap.add_argument("--nms_mode", default="soft", choices=["hard", "soft"])
    ap.add_argument("--peak_threshold", type=float, default=0.01)
    ap.add_argument("--refine", type=int, default=0, help="soft-argmax half-window (frames); 0=off")
    ap.add_argument("--out_dir", default=os.path.join(HERE, "runs", "ensemble"))
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    models = [load_model(d)[0] for d in args.model_dirs]
    print(f"ensembling {len(models)} models on features={args.features} fr={args.framerate}")
    test_games = [g for s in args.split_test for g in local_games(s, args.features)]
    preds_dir = os.path.join(args.out_dir, "preds")

    for g in test_games:
        scores = ensemble_scores(models, g, args.features, args.framerate)
        preds = []
        for half in (1, 2):
            sc = scores[half]
            L = len(sc)
            for c in range(NUM_CLASSES):
                seq = sc[:, c].copy(); seq[seq < args.peak_threshold] = -1
                w = args.nms_window * args.framerate
                spots = (soft_nms(seq, w, w / 2.0, args.peak_threshold) if args.nms_mode == "soft"
                         else nms(seq, w, args.peak_threshold))
                for fi, conf in spots:
                    rf = fi
                    if args.refine > 0:  # training-free soft-argmax sub-frame refinement
                        a = max(0, fi - args.refine); b = min(L, fi + args.refine + 1)
                        wsum = sc[a:b, c].sum()
                        if wsum > 1e-6:
                            rf = float((np.arange(a, b) * sc[a:b, c]).sum() / wsum)
                    secs = int((fi // args.framerate) % 60); mins = int((fi // args.framerate) // 60)
                    preds.append({"gameTime": f"{half} - {mins}:{secs}",
                                  "label": INVERSE_EVENT_DICTIONARY_V2[c],
                                  "position": str(int((rf / args.framerate) * 1000)),
                                  "half": str(half), "confidence": str(conf)})
        gd = os.path.join(preds_dir, g); os.makedirs(gd, exist_ok=True)
        json.dump({"UrlLocal": g, "predictions": preds}, open(os.path.join(gd, "results_spotting.json"), "w"))

    res = evaluate_tight(test_games, preds_dir, 2, "tight")
    res_l = evaluate_tight(test_games, preds_dir, 2, "loose")
    print(f"==== ENSEMBLE ({len(models)} models) TIGHT = {res['a_mAP']*100:.2f} "
          f"(vis={res['a_mAP_visible']*100:.2f} unshown={res['a_mAP_unshown']*100:.2f}) "
          f"| LOOSE = {res_l['a_mAP']*100:.2f} on {len(test_games)} games ====")
    json.dump({"tight": res["a_mAP"], "loose": res_l["a_mAP"], "n_models": len(models),
               "n_test": len(test_games), "n_train": -1},
              open(os.path.join(args.out_dir, "metrics.json"), "w"))


if __name__ == "__main__":
    main()
