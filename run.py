"""Run this one file to run the whole project.

  python run.py              full run with the real open data
  python run.py --sample     quick check with small made-up data
  python run.py --reset      delete the stored results (not the downloads)
  python ask.py "Summarise case T00012345"      talk to the assistant afterwards

The first run creates a private Python environment in .venv and installs what is needed.
"""
import argparse
import hashlib
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
VENV = ROOT / ".venv"


def venv_python():
    return VENV / ("Scripts/python.exe" if os.name == "nt" else "bin/python")


def ensure_environment():
    """Make .venv and install requirements. Done again only when requirements.txt changes."""
    stamp = VENV / "requirements.stamp"
    wanted = hashlib.sha256((ROOT / "requirements.txt").read_bytes()).hexdigest()
    if venv_python().exists() and stamp.exists() and stamp.read_text() == wanted:
        return
    print("Setting up the Python environment (the first time takes a few minutes) ...", flush=True)
    subprocess.run([sys.executable, "-m", "venv", str(VENV)], check=True)
    command = [str(venv_python()), "-m", "pip", "install", "-q", "-r", "requirements.txt"]
    if sys.platform.startswith("linux"):        # smaller CPU-only PyTorch on Linux
        command += ["--extra-index-url", "https://download.pytorch.org/whl/cpu"]
    subprocess.run(command, cwd=ROOT, check=True)
    stamp.write_text(wanted)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--sample", action="store_true")
    parser.add_argument("--reset", action="store_true")
    args = parser.parse_args()

    if args.reset:
        target = ROOT / "data" / "work"
        shutil.rmtree(target, ignore_errors=True)
        print(f"Deleted {target}")
        return
    ensure_environment()
    env = dict(os.environ, SAMPLE="1" if args.sample else "0", PYTHONPATH=str(ROOT))
    result = subprocess.run([str(venv_python()), "-m", "jobs.orchestrate"], cwd=ROOT, env=env)
    if result.returncode == 0:
        print('\nTry the assistant:  python ask.py "show the top 5 cases in the queue"'
              + ("  (add --sample for a sample run)" if args.sample else ""))
    sys.exit(result.returncode)


if __name__ == "__main__":
    main()
