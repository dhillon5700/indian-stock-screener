"""Point-in-time index membership (survivorship-bias control).

NSE publishes only today's constituents. History is rebuilt by walking the
hand-audited change log (``swing/data/reference/index_changes.csv``,
columns ``effective_date,index_name,action,symbol,note``) *backwards* from
today's lists:

* ``add`` on date E   -> the stock was not a member before E;
* ``remove`` on date E -> the stock was a member up to (not including) E.

Membership is stored as ``[start, end)`` intervals. When a start is only known
to be "before the history window", ``start_before_window`` is set.

Symbols are canonicalised to their latest NSE symbol by following the NSE
symbol-change file date-aware, so a symbol that was later reused by a
different company is not merged with the old one.
"""
from __future__ import annotations

import logging
from datetime import date, timedelta
from pathlib import Path
from typing import Callable, Optional

import pandas as pd

from swing.common.config import Config

log = logging.getLogger("swing.data.universe")

CHANGE_LOG_COLUMNS = ["effective_date", "index_name", "action", "symbol", "note"]
MEMBERSHIP_COLUMNS = ["index_name", "symbol", "start_date", "end_date", "start_before_window"]


class ChangeLogError(ValueError):
    """The index change log is malformed or inconsistent with current constituents."""


def load_change_log(path: Path, known_indices: list[str]) -> pd.DataFrame:
    if not path.exists():
        raise ChangeLogError(f"index change log not found: {path}")
    df = pd.read_csv(path, dtype=str, comment="#").fillna("")
    missing = [c for c in CHANGE_LOG_COLUMNS if c not in df.columns]
    if missing:
        raise ChangeLogError(f"{path.name}: missing columns {missing}")
    df = df[CHANGE_LOG_COLUMNS].copy()
    for c in ("index_name", "action", "symbol"):
        df[c] = df[c].str.strip()
    df["action"] = df["action"].str.lower()
    df["symbol"] = df["symbol"].str.upper()
    bad_action = df[~df["action"].isin(["add", "remove"])]
    if not bad_action.empty:
        raise ChangeLogError(f"{path.name}: unknown actions {bad_action['action'].unique().tolist()}")
    bad_index = df[~df["index_name"].isin(known_indices)]
    if not bad_index.empty:
        raise ChangeLogError(f"{path.name}: unknown index names {bad_index['index_name'].unique().tolist()}")
    blank = df[df["effective_date"].str.strip() == ""]
    if not blank.empty:
        raise ChangeLogError(f"{path.name}: {len(blank)} row(s) without effective_date, e.g. {blank.head(3).to_dict('records')}")
    try:
        df["effective_date"] = pd.to_datetime(df["effective_date"], format="%Y-%m-%d").dt.date
    except Exception as exc:
        raise ChangeLogError(f"{path.name}: bad effective_date (use YYYY-MM-DD): {exc}") from exc
    dup = df[df.duplicated(["effective_date", "index_name", "symbol"], keep=False)]
    if not dup.empty:
        raise ChangeLogError(f"{path.name}: duplicate rows {dup.to_dict('records')[:5]}")
    return df.reset_index(drop=True)


# ---------------------------------------------------------------- renames
def make_canonicalizer(changes: pd.DataFrame) -> Callable[[str, date], str]:
    """Return ``canon(symbol, as_of)``: the symbol this listing trades under today.

    ``changes`` has ``old_symbol, new_symbol, change_date``. A rename on date D
    applies to uses of ``old_symbol`` dated before D. Chains are followed.
    """
    by_old: dict[str, list[tuple[date, str]]] = {}
    if changes is not None and not changes.empty:
        for r in changes.itertuples(index=False):
            by_old.setdefault(str(r.old_symbol).upper(), []).append(
                (pd.Timestamp(r.change_date).date(), str(r.new_symbol).upper())
            )
        for v in by_old.values():
            v.sort()

    def canon(symbol: str, as_of: date) -> str:
        sym, when = symbol.upper(), as_of
        for _ in range(20):  # chain guard
            nxt = [(d, n) for d, n in by_old.get(sym, []) if d > when]
            if not nxt:
                return sym
            when, sym = nxt[0]
        raise ChangeLogError(f"symbol change chain too long / cyclic starting at {symbol}")

    return canon


# ---------------------------------------------------------------- membership
def _pending_batches(log_i: pd.DataFrame, members: set[str], as_of: date,
                     canon: Callable[[str, date], str], index_name: str, errors: list[str]) -> set[date]:
    """Effective dates of recent change batches that today's list does not reflect yet.

    NSE updates a constituent file on (or after) the effective date, so a list fetched
    around a review can still be the pre-change list. A recent batch is "pending" when
    none of its adds and all of its removes are in the list; pending batches are applied
    forward instead of being walked backwards.
    """
    pending: set[date] = set()
    for eff in sorted(set(log_i["effective_date"]), reverse=True):
        if eff < as_of - timedelta(days=_PENDING_LOOKBACK_DAYS):
            break
        g = log_i[log_i["effective_date"] == eff]
        adds = {canon(s, eff) for s in g.loc[g["action"] == "add", "symbol"]}
        removes = {canon(s, eff - timedelta(days=1)) for s in g.loc[g["action"] == "remove", "symbol"]}
        applied = adds <= members and not (removes & members)
        not_applied = not (adds & members) and removes <= members
        if applied and not not_applied:
            break
        if not_applied and not applied:
            pending.add(eff)
            continue
        if not applied:
            errors.append(f"{index_name}: batch effective {eff} is only partly reflected in the current list")
            break
    return pending


_PENDING_LOOKBACK_DAYS = 10


def build_membership(
    current: dict[str, list[str]],
    change_log: pd.DataFrame,
    window_start: date,
    canon: Callable[[str, date], str],
    current_as_of: Optional[date] = None,
) -> pd.DataFrame:
    """Rebuild ``[start, end)`` membership intervals for each index.

    ``current_as_of`` is the date the constituent lists were fetched; recent batches the
    lists do not reflect yet are applied forward (see ``_pending_batches``).
    """
    rows: list[dict] = []
    errors: list[str] = []
    for index_name, members in current.items():
        open_end: dict[str, Optional[date]] = {canon(s, date.max - timedelta(days=1)): None for s in members}
        log_i = change_log[change_log["index_name"] == index_name]
        if current_as_of is not None and not log_i.empty:
            pending = _pending_batches(log_i, set(open_end), current_as_of, canon, index_name, errors)
            for eff in sorted(pending):
                g = log_i[log_i["effective_date"] == eff]
                for sym in g.loc[g["action"] == "remove", "symbol"]:
                    open_end[canon(sym, eff - timedelta(days=1))] = eff
                for sym in g.loc[g["action"] == "add", "symbol"]:
                    rows.append({"index_name": index_name, "symbol": canon(sym, eff), "start_date": eff,
                                 "end_date": None, "start_before_window": 0})
            log_i = log_i[~log_i["effective_date"].isin(pending)]
        # newest first; on the same day process removes before adds (walking backwards)
        log_i = log_i.assign(_o=log_i["action"].map({"remove": 0, "add": 1}))
        log_i = log_i.sort_values(["effective_date", "_o"], ascending=[False, True])
        for r in log_i.itertuples(index=False):
            eff: date = r.effective_date
            sym = canon(r.symbol, eff - timedelta(days=1))
            if r.action == "add":
                if sym not in open_end:
                    errors.append(f"{index_name}: add {sym} on {eff} but it is not a member after that date")
                    continue
                rows.append({"index_name": index_name, "symbol": sym, "start_date": eff,
                             "end_date": open_end.pop(sym), "start_before_window": 0})
            else:
                if sym in open_end:
                    errors.append(f"{index_name}: remove {sym} on {eff} but it is still a member after that date")
                    continue
                open_end[sym] = eff
        for sym, end in open_end.items():
            rows.append({"index_name": index_name, "symbol": sym, "start_date": window_start,
                         "end_date": end, "start_before_window": 1})
    if errors:
        raise ChangeLogError("index change log inconsistent:\n  " + "\n  ".join(errors[:50]))
    df = pd.DataFrame(rows, columns=MEMBERSHIP_COLUMNS)
    # intervals that end before the window starts are irrelevant
    df = df[df["end_date"].isna() | (df["end_date"].map(lambda x: x or date.max) > window_start)]
    return df.sort_values(["index_name", "symbol", "start_date"]).reset_index(drop=True)


def members_on(membership: pd.DataFrame, index_name: str, d: date) -> set[str]:
    m = membership[membership["index_name"] == index_name]
    start = pd.to_datetime(m["start_date"]).dt.date
    end = pd.to_datetime(m["end_date"]).dt.date
    mask = (start <= d) & (end.isna() | (end.map(lambda x: x if pd.notna(x) else date.max) > d))
    return set(m.loc[mask, "symbol"])


def universe_on(membership: pd.DataFrame, symbols_meta: pd.DataFrame, d: date, cfg: Config) -> pd.DataFrame:
    """Point-in-time Nifty 500 on ``d`` with cap bucket and sector."""
    u = cfg["universe"]
    base = members_on(membership, u["base_index"], d)
    bucket_of: dict[str, str] = {}
    for spec in u["cap_buckets"]:
        for s in members_on(membership, spec["index"], d):
            bucket_of.setdefault(s, spec["bucket"])
    meta = symbols_meta.set_index("symbol") if not symbols_meta.empty else pd.DataFrame()
    unknown = u["unknown_sector_label"]
    rows = []
    for s in sorted(base):
        industry = meta.at[s, "industry"] if s in meta.index and pd.notna(meta.at[s, "industry"]) else unknown
        company = meta.at[s, "company_name"] if s in meta.index else None
        rows.append({"symbol": s, "company_name": company,
                     "cap_bucket": bucket_of.get(s, u["outside_bucket_label"]), "sector": industry})
    return pd.DataFrame(rows, columns=["symbol", "company_name", "cap_bucket", "sector"])


def price_universe(membership: pd.DataFrame, cfg: Config, window_start: date) -> list[str]:
    """Every symbol that was in the base index at any time in the window."""
    m = membership[membership["index_name"] == cfg["universe"]["base_index"]]
    return sorted(set(m["symbol"]))


def survivorship_status(cfg: Config, change_log: Optional[pd.DataFrame]) -> dict:
    """Is the point-in-time history trustworthy back to ``history.start_date``?"""
    audited = cfg["universe"]["change_log_audited_from"]
    start = pd.Timestamp(cfg["history"]["start_date"]).date()
    n = 0 if change_log is None else len(change_log)
    earliest = None if change_log is None or change_log.empty else change_log["effective_date"].min()
    ok = audited is not None and pd.Timestamp(audited).date() <= start
    warning = None
    if not ok:
        warning = (
            "SURVIVORSHIP-BIAS WARNING: the index change log is not audited back to "
            f"{start} (universe.change_log_audited_from={audited}, {n} changes, earliest={earliest}). "
            "Point-in-time membership before the audited date falls back to today's constituents; "
            "backtests over that period are biased towards survivors."
        )
    return {"ok": ok, "audited_from": audited, "history_start": str(start), "n_changes": n,
            "earliest_change": str(earliest) if earliest else None, "warning": warning}


def membership_mask(membership: pd.DataFrame, index_name: str, dates: pd.DatetimeIndex,
                    symbols: list[str]) -> pd.DataFrame:
    """Boolean date x symbol frame: was the symbol a member of ``index_name`` on each date?

    Open-ended intervals (current members) have a missing ``end_date`` (None or NaN).
    """
    out = pd.DataFrame(False, index=dates, columns=symbols)
    m = membership[membership["index_name"] == index_name]
    ends = pd.to_datetime(m["end_date"]).fillna(pd.Timestamp("2100-01-01"))
    for sym, start, end in zip(m["symbol"], pd.to_datetime(m["start_date"]), ends):
        if sym in out.columns:
            out.loc[(dates >= start) & (dates < end), sym] = True
    return out
