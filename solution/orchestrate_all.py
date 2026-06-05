"""
Master orchestrator. Runs unattended as the background download progresses,
on a single GPU, sequentially (no contention). Writes results to RESULTS.md.

  Phase 0  : NetVLAD++  on ResNET_TF2_PCA512 (512d)    train -> test
  Phase 2a : DenseSpotter on ResNET_TF2_PCA512         train -> test
  Phase 1  : NetVLAD++  on baidu_soccer_embeddings(8576d) train -> test
  Phase 2b : DenseSpotter on baidu_soccer_embeddings    train -> test

Each phase waits until its feature set has train>=298 and test>=99 games on disk.
"""
import os, sys, time, subprocess, json, datetime
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from spotting import local_games

PCA = "ResNET_TF2_PCA512.npy"
BAIDU = "baidu_soccer_embeddings.npy"
NV_LIB = "/home/ubuntu/snenv/lib/python3.12/site-packages/nvidia/cu13/lib"
PY = "/home/ubuntu/snenv/bin/python"
RESULTS = os.path.join(HERE, "RESULTS.md")
NEED_TRAIN, NEED_TEST = 298, 99


def logline(msg):
    stamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"{stamp} {msg}", flush=True)


def wait_for(feature):
    while True:
        ntr, nte = len(local_games("train", feature)), len(local_games("test", feature))
        logline(f"[WAIT {feature}] train={ntr}/300 test={nte}/100")
        if ntr >= NEED_TRAIN and nte >= NEED_TEST:
            return
        time.sleep(120)


def append_results(tag, feature, mdir):
    mp = os.path.join(mdir, "metrics.json")
    line = f"| {tag} | {feature} | "
    if os.path.exists(mp):
        m = json.load(open(mp))
        line += f"{m['tight']*100:.2f} | {m['loose']*100:.2f} | {m['n_train']} | {m['n_test']} |"
    else:
        line += "FAILED | - | - | - |"
    with open(RESULTS, "a") as f:
        f.write(line + "\n")
    logline(f"[RESULT] {line}")


def run(tag, feature, cmd, mdir):
    if os.path.exists(os.path.join(mdir, "metrics.json")):
        logline(f"[SKIP] {tag} already complete (see RESULTS.md)")
        return
    env = dict(os.environ); env["LD_LIBRARY_PATH"] = NV_LIB
    logline(f"[RUN] {tag}")
    t = time.time()
    subprocess.run(cmd, env=env)
    logline(f"[END] {tag} in {time.time()-t:.0f}s")
    append_results(tag, feature, mdir)


if not os.path.exists(RESULTS):
    with open(RESULTS, "w") as f:
        f.write("# SoccerNet Action Spotting - results (test split, train->test)\n\n")
        f.write("Target to beat (2023 challenge, tight Avg-mAP): SDU_VSISLAB 71.31\n\n")
        f.write("| Phase | Features | tight mAP | loose mAP | n_train | n_test |\n")
        f.write("|---|---|---|---|---|---|\n")

logline("[BOOT] master orchestrator started")

PHASES = [
    ("Phase0_NetVLAD++_PCA512", PCA, "spotting.py", "phase0_netvladpp_pca512",
     ["--pool", "NetVLAD++", "--epochs", "60", "--batch_size", "256", "--window_size", "15",
      "--nms_window", "30", "--nms_threshold", "0.0"]),
    ("Phase2a_Dense_PCA512", PCA, "dense_run.py", "phase2a_dense_pca512",
     ["--epochs", "40", "--batch_size", "64", "--window", "256", "--stride", "128",
      "--radius", "1", "--n_blocks", "8", "--nms_window", "10", "--peak_threshold", "0.01"]),
    ("Phase1_NetVLAD++_Baidu", BAIDU, "spotting.py", "phase1_netvladpp_baidu",
     ["--pool", "NetVLAD++", "--framerate", "1", "--epochs", "60", "--batch_size", "256",
      "--window_size", "15", "--nms_window", "30", "--nms_threshold", "0.0"]),
    ("Phase2b_Dense_Baidu", BAIDU, "dense_run.py", "phase2b_dense_baidu",
     ["--framerate", "1", "--epochs", "40", "--batch_size", "32", "--window", "256", "--stride", "128",
      "--radius", "1", "--n_blocks", "8", "--use_gru", "--mixup", "0.2",
      "--nms_window", "10", "--nms_mode", "soft", "--peak_threshold", "0.01"]),
]

last_feature = None
for tag, feature, script, run_name, extra in PHASES:
    if feature != last_feature:
        wait_for(feature)
        last_feature = feature
    mdir = os.path.join(HERE, "runs", run_name)
    cmd = [PY, os.path.join(HERE, script), "--features", feature,
           "--split_train", "train", "--split_test", "test", "--model_dir", mdir] + extra
    run(tag, feature, cmd, mdir)

logline("[ALL-DONE]")
