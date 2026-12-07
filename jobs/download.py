"""Gets the open data. Files already downloaded are not fetched again.

Optional Kaggle data (IEEE-CIS) needs you to sign in to Kaggle and accept the competition rules.
Put train_transaction.csv and train_identity.csv in data/raw/ieee/, or set up the Kaggle
command line tool and this step will try to fetch them.
"""
import shutil
import subprocess
import urllib.request
import zipfile

from src.common import RAW, SAMPLE, config, write_status
from src.simulate import make_sample_files


def fetch(url, target):
    if target.exists() and target.stat().st_size > 0:
        print(f"Already downloaded: {target.name}")
        return
    print(f"Downloading {target.name} ...", flush=True)
    request = urllib.request.Request(url, headers={"User-Agent": "fraud-investigator-assistant"})
    part = target.parent / (target.name + ".part")
    with urllib.request.urlopen(request, timeout=300) as response, open(part, "wb") as file:
        shutil.copyfileobj(response, file)
    part.rename(target)


def try_kaggle(folder):
    """Best effort. Any problem just means the IEEE-CIS source is skipped."""
    if not shutil.which("kaggle"):
        return
    folder.mkdir(parents=True, exist_ok=True)
    for name in ["train_transaction.csv", "train_identity.csv"]:
        if (folder / name).exists():
            continue
        result = subprocess.run(["kaggle", "competitions", "download", "-c", "ieee-fraud-detection",
                                 "-f", name, "-p", str(folder)], capture_output=True, text=True)
        archive = folder / (name + ".zip")
        if result.returncode == 0 and archive.exists():
            with zipfile.ZipFile(archive) as z:
                z.extractall(folder)
            archive.unlink()
        else:
            print(f"Kaggle download of {name} did not work: {result.stderr.strip()[:200]}")
            return


def main():
    settings = config()["data"]
    RAW.mkdir(parents=True, exist_ok=True)
    if SAMPLE:
        make_sample_files(RAW)
    else:
        fetch(settings["ulb_url"], RAW / "creditcard.csv")
        fetch(settings["sdn_url"], RAW / "sdn.csv")
        try_kaggle(RAW / "ieee")
    if not (RAW / "ieee" / "train_transaction.csv").exists():
        print("IEEE-CIS files not found: that source will be skipped (see README).")
    write_status("download", f"files in {RAW.name}: {sorted(p.name for p in RAW.iterdir())}")


if __name__ == "__main__":
    main()
