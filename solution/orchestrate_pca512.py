"""Run the PCA512 experiments automatically once train+test are downloaded:
   Phase 0  : NetVLAD++ baseline (clip pooling)         -> tight/loose mAP
   Phase 2a : DenseSpotter (per-frame)                  -> tight/loose mAP
Both train on `train`, evaluate on `test`. Sequential (one GPU). Detached."""
import os, sys, time, subprocess, json
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from spotting import local_games

FEAT = "ResNET_TF2_PCA512.npy"
NV_LIB = "/home/ubuntu/snenv/lib/python3.12/site-packages/nvidia/cu13/lib"
PY = "/home/ubuntu/snenv/bin/python"
NEED_TRAIN, NEED_TEST = 298, 99


def wait():
    while True:
        ntr, nte = len(local_games("train", FEAT)), len(local_games("test", FEAT))
        print(f"[WAIT] train={ntr}/300 test={nte}/100", flush=True)
        if ntr >= NEED_TRAIN and nte >= NEED_TEST:
            return
        time.sleep(60)


def run(tag, cmd):
    env = dict(os.environ); env["LD_LIBRARY_PATH"] = NV_LIB
    print(f"[RUN] {tag}: {' '.join(cmd)}", flush=True)
    t = time.time()
    subprocess.run(cmd, env=env)
    mdir = cmd[cmd.index("--model_dir") + 1]
    mp = os.path.join(mdir, "metrics.json")
    if os.path.exists(mp):
        m = json.load(open(mp))
        print(f"[RESULT] {tag}: tight={m['tight']*100:.2f} loose={m['loose']*100:.2f} "
              f"(n_train={m['n_train']} n_test={m['n_test']}) in {time.time()-t:.0f}s", flush=True)
    else:
        print(f"[RESULT] {tag}: no metrics.json (failed?) in {time.time()-t:.0f}s", flush=True)


wait()
run("phase0_netvladpp_pca512", [
    PY, os.path.join(HERE, "spotting.py"), "--features", FEAT, "--pool", "NetVLAD++",
    "--split_train", "train", "--split_test", "test", "--epochs", "60", "--batch_size", "256",
    "--window_size", "15", "--nms_window", "30", "--nms_threshold", "0.0",
    "--model_dir", os.path.join(HERE, "runs", "phase0_netvladpp_pca512")])
run("phase2a_dense_pca512", [
    PY, os.path.join(HERE, "dense_run.py"), "--features", FEAT,
    "--split_train", "train", "--split_test", "test", "--epochs", "40", "--batch_size", "64",
    "--window", "256", "--stride", "128", "--radius", "1", "--n_blocks", "8",
    "--nms_window", "10", "--peak_threshold", "0.01",
    "--model_dir", os.path.join(HERE, "runs", "phase2a_dense_pca512")])
print("[ALL-DONE] PCA512 phases complete", flush=True)
