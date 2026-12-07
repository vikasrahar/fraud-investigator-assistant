"""Folders, settings and a few shared helpers."""
import os
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
SAMPLE = os.getenv("SAMPLE", "0") == "1"
MODE = "sample" if SAMPLE else "full"
DATA = Path(os.getenv("DATA_DIR", str(ROOT / "data")))
RAW = DATA / ("sample" if SAMPLE else "raw")
WORK = DATA / "work" / MODE
REPORTS = Path(os.getenv("REPORTS_DIR", str(ROOT / "reports")))
SOURCES = ["ulb", "ieee", "transfers"]


def config():
    with open(ROOT / "config.yml") as file:
        return yaml.safe_load(file)


def write_status(name, text):
    """Each step leaves a short line in the log folder, so a run can be checked later."""
    WORK.mkdir(parents=True, exist_ok=True)
    with open(WORK / "run_log.txt", "a") as file:
        file.write(f"{name}: {text}\n")
    print(f"[{name}] {text}", flush=True)
