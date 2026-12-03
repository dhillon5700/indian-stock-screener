"""Audit ``index_changes.csv`` (research tool; not used at runtime).

    python -m swing.data.reference.validate_change_log [--snapshots DIR] [--log CSV]

Checks, using the constituent lists and symbol changes saved by the last update run:

1. the log replays backwards from today's constituents without contradictions;
2. index sizes are exact (500 / 50 / 50 / 150 / 250) on every date since
   ``history.start_date`` — a missed or mis-parsed change breaks the count;
3. reconstructed membership equals archived constituent snapshots
   (``<index>_<YYYYMMDD>.csv`` files, e.g. from the Wayback Machine).
"""
from __future__ import annotations

import argparse
import sys
from datetime import date, timedelta
from pathlib import Path

import pandas as pd

from swing.common.config import load_config
from swing.data.nse_misc import parse_constituents
from swing.data.store import Store
from swing.data.universe import build_membership, load_change_log, make_canonicalizer, members_on

SIZES = {"nifty500": 500, "nifty50": 50, "niftynext50": 50, "niftymidcap150": 150, "niftysmallcap250": 250}
# Second share classes counted as extra securities (the index holds 500 companies, not 500 symbols).
# TATAMTRDVR: Tata Motors 'A' (DVR) shares, a Nifty 500 member alongside TATAMOTORS until 2024-08-30;
# confirmed by archived Nifty 500 lists of 2019-02-01 and 2024-02-07 (501 rows).
SECONDARY_SHARE_CLASSES = {"TATAMTRDVR"}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--snapshots", type=Path)
    ap.add_argument("--log", type=Path)
    args = ap.parse_args()
    cfg = load_config()
    store = Store(cfg)
    indices = list(cfg["universe"]["indices"])
    log_path = args.log or cfg.path("paths.index_changes_csv")
    change_log = load_change_log(log_path, indices)
    raw = cfg.path("paths.raw_cache_dir") / "constituents"
    prefixes = tuple(cfg["universe"]["placeholder_symbol_prefixes"])
    current = {}
    for idx in indices:
        latest = sorted((raw / idx).glob("*.csv"))[-1]
        as_of = date.fromisoformat(latest.stem)
        current[idx] = [s for s in parse_constituents(latest.read_bytes())["symbol"] if not s.startswith(prefixes)]
    from swing.data.update import load_extra_symbol_changes

    changes = pd.concat([store.query("SELECT old_symbol, new_symbol, change_date FROM symbol_changes"),
                         load_extra_symbol_changes(cfg)[["old_symbol", "new_symbol", "change_date"]]],
                        ignore_index=True).drop_duplicates()
    canon = make_canonicalizer(changes)
    start = pd.Timestamp(cfg["history"]["start_date"]).date()
    m = build_membership(current, change_log, start, canon, current_as_of=as_of)   # raises on contradictions
    print(f"1. replay OK: {len(change_log)} changes, {len(m)} intervals")

    bad = 0
    days = pd.bdate_range(start, date.today())
    for idx, size in SIZES.items():
        wrong = []
        for d in days:
            n = len(members_on(m, idx, d.date()) - SECONDARY_SHARE_CLASSES)
            if n != size:
                wrong.append((d.date(), n))
        if wrong:
            bad += 1
            runs, prev = [], None
            for d, n in wrong:
                if prev and runs and runs[-1][2] == n and (d - prev).days <= 4:
                    runs[-1][1] = d
                else:
                    runs.append([d, d, n])
                prev = d
            print(f"2. {idx}: size != {size} on {len(wrong)} weekdays: "
                  + "; ".join(f"{a}..{b}: {n}" for a, b, n in runs[:12]))
        else:
            print(f"2. {idx}: size == {size} on every weekday since {start}")

    if args.snapshots:
        for f in sorted(args.snapshots.glob("*.csv")):
            idx, stamp = f.stem.rsplit("_", 1)
            d = date(int(stamp[:4]), int(stamp[4:6]), int(stamp[6:]))
            if idx not in SIZES or d < start:
                continue
            snap = {canon(s, d) for s in parse_constituents(f.read_bytes())["symbol"] if not s.startswith(prefixes)}
            # a snapshot taken on day d may show the list before or after a change effective that day
            rebuilt = members_on(m, idx, d)
            rebuilt_prev = members_on(m, idx, d - timedelta(days=1))
            diff = min((rebuilt ^ snap), (rebuilt_prev ^ snap), key=len)
            status = "OK" if not diff else f"MISMATCH missing={sorted(snap - rebuilt)} extra={sorted(rebuilt - snap)}"
            if diff:
                bad += 1
            print(f"3. {idx} {d}: {status}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
