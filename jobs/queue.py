"""Builds the review queue: flagged payments, ranked by probability times amount."""
import pandas as pd

from src.common import REPORTS, SOURCES, SAMPLE, WORK, write_status


def main():
    REPORTS.mkdir(parents=True, exist_ok=True)
    parts = []
    for source in SOURCES:
        path = WORK / f"{source}_scored.parquet"
        if not path.exists():
            continue
        scored = pd.read_parquet(path)
        flagged = scored[scored["action"] != "approve"].copy()
        flagged["priority"] = flagged["score"] * flagged["amount"]
        flagged = flagged.sort_values("priority", ascending=False).reset_index(drop=True)
        flagged["queue_rank"] = flagged.index + 1
        flagged["queue_size"] = len(flagged)
        parts.append(flagged[["txn_id", "source", "queue_rank", "queue_size", "priority"]])
        suffix = "_sample" if SAMPLE else ""
        flagged.head(50)[["queue_rank", "txn_id", "event_time", "amount", "currency", "score", "action"]] \
            .to_csv(REPORTS / f"review_queue_{source}{suffix}.csv", index=False)
    pd.concat(parts).to_parquet(WORK / "queue.parquet", index=False)
    write_status("queue", f"{sum(len(p) for p in parts):,} cases waiting for review")


if __name__ == "__main__":
    main()
