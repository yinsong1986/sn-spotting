"""
Phase 3 (final push): once Phase 2b (Baidu dense) is done, train 2 more seeds of
the same recipe and ensemble all 3 (averaged score maps) for the strongest result.
Decoupled from the main orchestrator; waits on phase2b's metrics.json, then uses
the GPU (free by then). Appends the ensemble result to RESULTS.md.
"""
import os, sys, time, subprocess, json, datetime
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

BAIDU = "baidu_soccer_embeddings.npy"
NV_LIB = "/home/ubuntu/snenv/lib/python3.12/site-packages/nvidia/cu13/lib"
PY = "/home/ubuntu/snenv/bin/python"
RESULTS = os.path.join(HERE, "RESULTS.md")
PHASE2B = os.path.join(HERE, "runs", "phase2b_dense_baidu")
DENSE_ARGS = ["--framerate", "1", "--epochs", "40", "--batch_size", "32", "--window", "256",
              "--stride", "128", "--radius", "1", "--n_blocks", "8", "--use_gru", "--mixup", "0.2",
              "--nms_window", "10", "--nms_mode", "soft", "--peak_threshold", "0.01"]


def logline(m):
    print(datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S") + " " + m, flush=True)


def env():
    e = dict(os.environ); e["LD_LIBRARY_PATH"] = NV_LIB; return e


# wait for Phase 2b to complete
while not os.path.exists(os.path.join(PHASE2B, "metrics.json")):
    logline("[WAIT] phase2b not done yet")
    time.sleep(120)
logline("[GO] phase2b done; training extra seeds for ensemble")

seed_dirs = [PHASE2B]
for seed in (1, 2):
    mdir = os.path.join(HERE, "runs", f"phase3_baidu_seed{seed}")
    seed_dirs.append(mdir)
    if os.path.exists(os.path.join(mdir, "metrics.json")):
        logline(f"[SKIP] seed{seed} already done"); continue
    cmd = [PY, os.path.join(HERE, "dense_run.py"), "--features", BAIDU,
           "--split_train", "train", "--split_test", "test", "--model_dir", mdir,
           "--seed", str(seed)] + DENSE_ARGS
    logline(f"[RUN] seed{seed}")
    subprocess.run(cmd, env=env())

# ensemble all available members
members = [d for d in seed_dirs if os.path.exists(os.path.join(d, "model.pth.tar"))]
out_dir = os.path.join(HERE, "runs", "phase3_ensemble_baidu")
cmd = [PY, os.path.join(HERE, "ensemble.py"), "--features", BAIDU, "--framerate", "1",
       "--nms_mode", "soft", "--nms_window", "10", "--out_dir", out_dir,
       "--model_dirs"] + members
logline(f"[RUN] ensemble of {len(members)} models")
subprocess.run(cmd, env=env())

mp = os.path.join(out_dir, "metrics.json")
if os.path.exists(mp):
    m = json.load(open(mp))
    with open(RESULTS, "a") as f:
        f.write(f"| Phase3_Ensemble_Baidu (x{m['n_models']}) | {BAIDU} | "
                f"{m['tight']*100:.2f} | {m['loose']*100:.2f} | 300 | {m['n_test']} |\n")
    logline(f"[RESULT] ensemble tight={m['tight']*100:.2f} loose={m['loose']*100:.2f}")
logline("[ALL-DONE phase3]")
