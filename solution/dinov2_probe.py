"""
NDA-free sanity check for the SOTA-backbone idea, on Voxel51/SoccerNet-V3 frames.

V3 has no action-class labels, so we use the best available *soccer-perception*
proxies derivable from its object-detection + metadata:
  - ball_present : is a 'Ball' box in the frame  (tests small-object perception)
  - league       : 6-way broadcast/scene classification (tests global semantics)
We compare FROZEN features from a modern SSL backbone (DINOv2; DINOv3 is gated)
vs the legacy ResNet-152 (the backbone behind our current SoccerNet features),
with an identical logistic-regression probe + split. Also reports extraction
throughput for full-match cost estimation.
"""
import os, json, time, argparse
import numpy as np
import torch
from PIL import Image
from huggingface_hub import hf_hub_download
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, average_precision_score

REPO = "Voxel51/SoccerNet-V3"
CACHE = "/home/ubuntu/snv3_probe"
os.makedirs(CACHE, exist_ok=True)


def build_records(n, seed=0):
    sp = hf_hub_download(REPO, "samples.json", repo_type="dataset")
    samples = json.load(open(sp))["samples"]
    recs = []
    for s in samples:
        g = s.get("group", {})
        if not (isinstance(g, dict) and g.get("name") == "action"):
            continue  # primary action frames only
        dets = s.get("ground_truth", {}).get("detections", []) if isinstance(s.get("ground_truth"), dict) else []
        ball = int(any(d.get("label") == "Ball" for d in dets))
        recs.append({"filepath": s["filepath"], "league": s.get("league", "NA"),
                     "ball": ball, "nplayers": sum(d.get("label", "").startswith("Player") for d in dets)})
    rng = np.random.RandomState(seed); rng.shuffle(recs)
    return recs[:n]


@torch.no_grad()
def extract(records, backbone):
    dev = "cuda"
    if backbone == "dinov2":
        from transformers import AutoModel, AutoImageProcessor
        name = "facebook/dinov2-base"
        proc = AutoImageProcessor.from_pretrained(name)
        model = AutoModel.from_pretrained(name).to(dev).eval()
        def embed(imgs):
            inp = proc(images=imgs, return_tensors="pt").to(dev)
            out = model(**inp).last_hidden_state          # [B,T,768]
            return out[:, 0].float().cpu().numpy()         # CLS token
    else:  # resnet152 (ImageNet) - analog of our SoccerNet ResNet features
        import torchvision as tv
        from torchvision.transforms import functional as TF
        model = tv.models.resnet152(weights=tv.models.ResNet152_Weights.IMAGENET1K_V2)
        model.fc = torch.nn.Identity(); model = model.to(dev).eval()
        mean = [0.485, 0.456, 0.406]; std = [0.229, 0.224, 0.225]
        def embed(imgs):
            x = torch.stack([TF.normalize(TF.to_tensor(TF.resize(i, [224, 224])), mean, std) for i in imgs]).to(dev)
            return model(x).float().cpu().numpy()          # [B,2048]

    feats = []; t0 = time.time(); B = 32; imgs_done = 0
    for i in range(0, len(records), B):
        batch = records[i:i + B]
        imgs = []
        for r in batch:
            p = hf_hub_download(REPO, r["filepath"], repo_type="dataset")
            imgs.append(Image.open(p).convert("RGB"))
        feats.append(embed(imgs)); imgs_done += len(imgs)
    fps = imgs_done / (time.time() - t0)
    return np.concatenate(feats), fps


def probe(X, y, name, task, seed=0):
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, random_state=seed,
                                          stratify=y if task != "reg" else None)
    sc = StandardScaler().fit(Xtr); Xtr = sc.transform(Xtr); Xte = sc.transform(Xte)
    clf = LogisticRegression(max_iter=2000, C=1.0).fit(Xtr, ytr)
    pred = clf.predict(Xte); acc = accuracy_score(yte, pred)
    extra = ""
    if task == "binary":
        ap = average_precision_score(yte, clf.predict_proba(Xte)[:, 1]); extra = f" AP={ap*100:.1f}"
    return acc, extra


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=600)
    args = ap.parse_args()

    recs = build_records(args.n)
    leagues = sorted(set(r["league"] for r in recs))
    lg2i = {l: i for i, l in enumerate(leagues)}
    y_ball = np.array([r["ball"] for r in recs])
    y_lg = np.array([lg2i[r["league"]] for r in recs])
    print(f"n={len(recs)} | ball_present={y_ball.mean()*100:.0f}% | leagues({len(leagues)})={leagues}")

    results = {}
    for bk in ["resnet152", "dinov2"]:
        print(f"\n--- extracting {bk} ---", flush=True)
        X, fps = extract(recs, bk)
        print(f"{bk}: dim={X.shape[1]} throughput={fps:.1f} img/s")
        a_ball, e_ball = probe(X, y_ball, bk, "binary")
        a_lg, _ = probe(X, y_lg, bk, "multi")
        results[bk] = (X.shape[1], fps, a_ball, e_ball, a_lg)
        print(f"{bk}: ball_present acc={a_ball*100:.1f}{e_ball} | league acc={a_lg*100:.1f}")

    print("\n==== VERDICT (frozen linear probe, higher=better) ====")
    print(f"{'backbone':10} {'dim':>5} {'img/s':>7} {'ball_acc':>9} {'league_acc':>11}")
    for bk, (d, fps, ab, eb, al) in results.items():
        print(f"{bk:10} {d:>5} {fps:>7.1f} {ab*100:>8.1f}% {al*100:>10.1f}%")


if __name__ == "__main__":
    main()
