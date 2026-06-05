"""
Download SoccerNet broadcast videos (NDA-gated) for backbone feature extraction.

Needs the NDA password (https://www.soccer-net.org/ -> sign NDA). Without it,
use --dry_run to see exactly what would be fetched (no password required).

Examples:
  python download_videos.py --dry_run --splits test
  python download_videos.py --password "<NDA_PW>" --resolution 224p --splits test valid train
"""
import os, argparse


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset_dir", default=os.environ.get("SN_DATA", "/home/ubuntu/SoccerNet"))
    ap.add_argument("--password", default=None, help="NDA password for videos")
    ap.add_argument("--resolution", default="224p", choices=["224p", "720p"])
    ap.add_argument("--splits", nargs="+", default=["test", "valid", "train"])
    ap.add_argument("--dry_run", action="store_true")
    args = ap.parse_args()

    from SoccerNet.Downloader import SoccerNetDownloader, getListGames

    files = [f"1_{args.resolution}.mkv", f"2_{args.resolution}.mkv"]
    if args.resolution == "720p":
        files.append("video.ini")  # 720p needs start/duration metadata

    if args.dry_run:
        total = 0
        for s in args.splits:
            n = len(getListGames(s)); total += n
            print(f"  {s}: {n} games  ({n*len(files)} files: {files})")
        gb = total * (0.6 if args.resolution == "224p" else 4.0)  # rough per-game estimate
        print(f"DRY-RUN: {total} games -> ~{gb:.0f} GB at {args.resolution} (no download performed)")
        return

    if not args.password:
        raise SystemExit("Provide --password (NDA) or use --dry_run")

    d = SoccerNetDownloader(LocalDirectory=args.dataset_dir)
    d.password = args.password
    for s in args.splits:
        print(f"[DL] {s}: {files}", flush=True)
        d.downloadGames(files=files, split=[s], verbose=False)
    print("VIDEO-DOWNLOAD-COMPLETE")


if __name__ == "__main__":
    main()
