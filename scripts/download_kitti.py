"""Download a subset of KITTI raw (left colour camera + LiDAR for test drives).

KITTI is © Andreas Geiger et al., licensed CC BY-NC-SA 3.0 (non-commercial).
By downloading you agree to the terms at https://www.cvlibs.net/datasets/kitti/.

Usage:  python scripts/download_kitti.py --preset small --out data/kitti
"""
import argparse
import shutil
import sys
import urllib.request
import zipfile
from pathlib import Path

BASE = "https://s3.eu-central-1.amazonaws.com/avg-kitti/raw_data"

# Test drives are taken from the Eigen test split's drives and never used for training.
PRESETS = {
    "small": {
        "train": ["0001", "0005", "0011", "0015", "0019", "0022", "0039", "0051"],
        "test": ["0002", "0013", "0020", "0036"],
    },
    "medium": {
        "train": ["0001", "0005", "0011", "0014", "0015", "0018", "0019", "0022", "0028", "0035",
                  "0039", "0051", "0061", "0070", "0079", "0087", "0091", "0095", "0104", "0113"],
        "test": ["0002", "0009", "0013", "0020", "0023", "0027", "0029", "0036"],
    },
}
DATE = "2011_09_26"


def fetch(url: str, dest: Path) -> bool:
    try:
        with urllib.request.urlopen(url) as r, open(dest, "wb") as f:
            total = int(r.headers.get("Content-Length", 0))
            done = 0
            while chunk := r.read(1 << 20):
                f.write(chunk)
                done += len(chunk)
                if total:
                    print(f"\r  {dest.name}: {done / total:6.1%} of {total / 1e9:.2f} GB", end="", flush=True)
        print()
        return True
    except Exception as e:  # noqa: BLE001
        print(f"\n  failed: {url} ({e})")
        dest.unlink(missing_ok=True)
        return False


def extract(zip_path: Path, out: Path, keep: tuple) -> None:
    with zipfile.ZipFile(zip_path) as z:
        members = [m for m in z.namelist() if any(k in m for k in keep)]
        z.extractall(out, members)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", choices=PRESETS, default="small")
    ap.add_argument("--out", default="data/kitti")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    tmp = out / "_zips"
    tmp.mkdir(exist_ok=True)

    calib = out / DATE / "calib_cam_to_cam.txt"
    if not calib.exists():
        z = tmp / f"{DATE}_calib.zip"
        if not fetch(f"{BASE}/{DATE}_calib.zip", z):
            print("Could not download calibration. Register at cvlibs.net and download manually.")
            return 1
        extract(z, out, ("calib_",))
        z.unlink()

    preset = PRESETS[a.preset]
    jobs = [(d, False) for d in preset["train"]] + [(d, True) for d in preset["test"]]
    for num, is_test in jobs:
        drive = f"{DATE}_drive_{num}"
        target = out / DATE / f"{drive}_sync" / "image_02" / "data"
        if target.is_dir() and any(target.iterdir()):
            print(f"{drive}: already present")
            continue
        print(f"{drive} ({'test' if is_test else 'train'})")
        z = tmp / f"{drive}_sync.zip"
        if fetch(f"{BASE}/{drive}/{drive}_sync.zip", z):
            keep = ("image_02/", "velodyne_points/") if is_test else ("image_02/",)
            extract(z, out, keep)
            z.unlink()
    shutil.rmtree(tmp, ignore_errors=True)
    print(f"Done. Data in {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
