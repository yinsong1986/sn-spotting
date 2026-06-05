"""Wait until the PCA512 train+test features are fully downloaded, then run the
full Phase-0 NetVLAD++ baseline (train -> test) and report tight/loose mAP.
Runs detached; logs to runs/phase0/orchestrator.log via the launcher."""
import os, time, subprocess, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from spotting import local_games

FEAT = "ResNET_TF2_PCA512.npy"
NEED_TRAIN, NEED_TEST = 298, 99   # allow a couple of stragglers

while True:
    ntr = len(local_games("train", FEAT))
    nte = len(local_games("test", FEAT))
    print(f"[WAIT] train={ntr}/300 test={nte}/100", flush=True)
    if ntr >= NEED_TRAIN and nte >= NEED_TEST:
        break
    time.sleep(60)

print("[RUN] launching Phase-0 full baseline", flush=True)
NV_LIB = "/home/ubuntu/snenv/lib/python3.12/site-packages/nvidia/cu13/lib"
env = dict(os.environ); env["LD_LIBRARY_PATH"] = NV_LIB
cmd = [
    "/home/ubuntu/snenv/bin/python",
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "spotting.py"),
    "--features", FEAT, "--pool", "NetVLAD++",
    "--split_train", "train", "--split_test", "test",
    "--epochs", "60", "--batch_size", "256", "--window_size", "15",
    "--nms_window", "30", "--nms_threshold", "0.0",
    "--model_dir", os.path.join(os.path.dirname(os.path.abspath(__file__)), "runs", "phase0_netvladpp_pca512"),
]
subprocess.run(cmd, env=env)
print("[DONE] Phase-0 complete", flush=True)
