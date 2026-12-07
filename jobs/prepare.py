"""Loads every source, builds the clues, and saves one table per source."""
from src.common import SOURCES, WORK, config, write_status
from src.sources import LOADERS


def main():
    cfg = config()
    WORK.mkdir(parents=True, exist_ok=True)
    for source in SOURCES:
        table = LOADERS[source](cfg)
        if table is None:
            write_status("prepare", f"{source}: skipped (no files)")
            continue
        table.to_parquet(WORK / f"{source}.parquet", index=False)
        write_status("prepare", f"{source}: {len(table):,} payments, {int(table['is_fraud'].sum()):,} fraud")


if __name__ == "__main__":
    main()
