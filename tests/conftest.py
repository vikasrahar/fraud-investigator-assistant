"""Builds a small sample run once, so the tests use real pipeline output."""
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
FOLDER = Path(tempfile.gettempdir()) / "fia_test_run"
os.environ["SAMPLE"] = "1"
os.environ["DATA_DIR"] = str(FOLDER / "data")
os.environ["REPORTS_DIR"] = str(FOLDER / "reports")
sys.path.insert(0, str(ROOT))


@pytest.fixture(scope="session")
def pipeline_ready():
    marker = FOLDER / "data" / "work" / "sample" / "queue.parquet"
    if not marker.exists():
        for job in ["download", "prepare", "train", "queue"]:
            subprocess.run([sys.executable, "-m", f"jobs.{job}"], cwd=ROOT, check=True, env=os.environ.copy())
    return True


@pytest.fixture(scope="session")
def cfg(pipeline_ready):
    from src.common import config
    value = config()
    value["evaluation"]["cases_flagged_per_source"] = 15
    value["evaluation"]["cases_approved_per_source"] = 10
    value["evaluation"]["attack_cases"] = 4
    return value


@pytest.fixture(scope="session")
def toolbox(cfg):
    from src.tools import Toolbox
    return Toolbox(cfg)
