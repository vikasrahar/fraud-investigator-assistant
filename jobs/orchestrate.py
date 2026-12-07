"""Runs every step in pipeline.yml in dependency order."""
import subprocess
import sys
import time

import yaml

from src.common import ROOT


def load_pipeline(path=ROOT / "pipeline.yml"):
    with open(path) as file:
        return yaml.safe_load(file)


def in_order(steps):
    """Sort steps so each one comes after everything it needs."""
    done, ordered = set(), []
    while len(ordered) < len(steps):
        ready = [s for s in steps if s["id"] not in done and set(s["needs"]) <= done]
        if not ready:
            raise ValueError("pipeline.yml has a missing or circular 'needs'")
        for s in ready:
            ordered.append(s)
            done.add(s["id"])
    return ordered


def main():
    pipeline = load_pipeline()
    steps = in_order(pipeline["steps"])
    started = time.time()
    for number, s in enumerate(steps, start=1):
        print(f"\n=== {number}/{len(steps)}  {s['id']} ===", flush=True)
        for attempt in range(pipeline["retries"] + 1):
            if subprocess.run([sys.executable, "-m", s["job"]], cwd=ROOT).returncode == 0:
                break
            if attempt == pipeline["retries"]:
                sys.exit(f"Pipeline stopped: step '{s['id']}' failed")
    print(f"\nPipeline finished in {time.time() - started:,.0f} seconds. See the reports folder.")


if __name__ == "__main__":
    main()
