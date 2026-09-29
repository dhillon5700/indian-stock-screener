"""Build ``index_changes.csv`` candidates from NSE Indices press releases.

Research tool (not used at runtime). Reproduce the change log with::

    pip install pdfplumber
    python -m swing.data.reference.extract_press_releases <dir with ind_prs*.pdf> \
        [swing/data/reference/change_log_overrides.csv] > index_changes.csv

Press releases live at ``https://www.niftyindices.com/Press_Release/ind_prsDDMMYYYY[_N].pdf``.
Each equity replacement release states "These changes shall become effective from
<date> (close of <date>)" and lists, per index, "The following companies are being
excluded/included" tables of ``Sr. No. | Company Name | Symbol``. The effective date
(not the announcement date) is used. Releases whose text has more than one effective
date, or tables that cannot be parsed, are reported on stderr for manual review.
"""
from __future__ import annotations

import csv
import re
import sys
from datetime import datetime
from pathlib import Path

TARGETS = {
    "nifty 50": "nifty50",
    "nifty 500": "nifty500",
    "nifty next 50": "niftynext50",
    "nifty midcap 150": "niftymidcap150",
    "nifty smallcap 250": "niftysmallcap250",
}
_EFFECTIVE = re.compile(
    r"(?:effective\s+from|with\s+effect\s+from)\s+([A-Z][a-z]+\s+\d{1,2},?\s+\d{4})", re.IGNORECASE)
_HEADING = re.compile(r"^\s*(?:[A-Z]\.\s*)?(?:\d+|[a-z]|[ivx]+)\)\s*(.+?)\s*$")
_ROW = re.compile(r"^\s*(\d+)\s+(.+)$")
_SYMBOL = re.compile(r"^[A-Z0-9][A-Z0-9&\-]*$")
_PART = re.compile(r"^\s*[A-Z]\.\s+\S")
_STOP = re.compile(r"^\s*(note|the above|about national|no inclusion|no exclusion|[a-z]\.\s)", re.IGNORECASE)


def _date(text: str) -> str:
    text = re.sub(r"\s+", " ", text.replace(",", ", ")).replace(" ,", ",")
    for fmt in ("%B %d, %Y", "%b %d, %Y"):
        try:
            return datetime.strptime(text.replace(",,", ","), fmt).date().isoformat()
        except ValueError:
            continue
    raise ValueError(f"bad date {text!r}")


def _norm_heading(h: str) -> str:
    h = re.sub(r"\s+index$", "", h.strip(), flags=re.IGNORECASE)
    return re.sub(r"\s+", " ", h).lower()


def parse_release(text: str) -> tuple[list[str], list[dict], list[str]]:
    """Return (effective_dates, rows, problems) for one press release's text.

    Each row carries ``effective_date`` from its own lettered part of the release.
    """
    problems: list[str] = []
    lines = text.splitlines()
    offsets, pos = [], 0
    for line in lines:
        offsets.append(pos)
        pos += len(line) + 1
    part_of_line: list[int] = []
    part = 0
    for line in lines:
        if _PART.match(line) and not _ROW.match(line):
            part += 1
        part_of_line.append(part)
    # (offset, part, date) of every effective-date statement
    stmts = []
    for m in _EFFECTIVE.finditer(text):
        li = max(i for i, o in enumerate(offsets) if o <= m.start())
        stmts.append((m.start(), part_of_line[li], _date(m.group(1))))
    all_dates = sorted({d for _, _, d in stmts})

    def date_for(line_idx: int) -> list[str]:
        p, off = part_of_line[line_idx], offsets[line_idx]
        before = [d for o, q, d in stmts if q == p and o < off]
        if before:
            return [before[-1]]
        after = [d for o, q, d in stmts if q == p and o > off]
        if after:
            return [after[0]]
        return all_dates if len(all_dates) == 1 else sorted(set(all_dates))

    rows: list[dict] = []
    index: str | None = None
    action: str | None = None
    pending = ""
    for li, line in enumerate(lines):
        h = _HEADING.match(line)
        if h and not _ROW.match(line):
            index = TARGETS.get(_norm_heading(h.group(1)))
            action, pending = None, ""
            continue
        low = line.lower()
        if "being excluded" in low:
            action, pending = "remove", ""
            continue
        if "being included" in low:
            action, pending = "add", ""
            continue
        if index is None or action is None:
            continue
        if line.strip().lower().startswith("sr. no"):
            continue
        if _STOP.match(line) or _PART.match(line):
            action = None
            continue
        m = _ROW.match(line)
        if m:
            pending = m.group(2)
        elif pending:
            pending += " " + line.strip()
        else:
            continue
        last = pending.split()[-1] if pending.split() else ""
        # a lone symbol-shaped token is a row whose company name wrapped onto another line
        if _SYMBOL.match(last) and (len(pending.split()) >= 2 or len(last) >= 2):
            dates = date_for(li)
            if len(dates) != 1:
                problems.append(f"{index} {action} {last}: part has effective dates {dates}")
            rows.append({"index_name": index, "action": action, "symbol": last,
                         "company": " ".join(pending.split()[:-1]),
                         "effective_date": dates[0] if len(dates) == 1 else ""})
            pending = ""
    return all_dates, rows, problems


def net_reversals(rows: list[dict]) -> tuple[list[dict], list[str]]:
    """Cancel add/remove pairs for the same (effective_date, index, symbol); drop exact duplicates."""
    seen: dict[tuple, dict] = {}
    notes: list[str] = []
    for r in rows:
        key = (r["effective_date"], r["index_name"], r["symbol"])
        prev = seen.get(key)
        if prev is None:
            seen[key] = r
        elif prev["action"] == r["action"]:
            notes.append(f"duplicate {key} {r['action']} ({prev['note']} / {r['note']})")
        else:
            notes.append(f"netted {key}: {prev['action']} ({prev['note']}) vs {r['action']} ({r['note']})")
            seen[key] = None  # type: ignore[assignment]
    return [r for r in seen.values() if r is not None], notes


def apply_overrides(rows: list[dict], path: Path) -> tuple[list[dict], list[str]]:
    """Apply ``change_log_overrides.csv`` (drop / redate / add); every override must match something."""
    ovr = list(csv.DictReader(line for line in path.read_text().splitlines() if line and not line.startswith("#")))
    notes: list[str] = []
    fields = ("effective_date", "index_name", "action", "symbol")

    def hit(r: dict, o: dict) -> bool:
        return all(o[f] in ("*", r[f]) for f in fields)

    for o in ovr:
        if o["op"] == "add":
            if "*" in (o[f] for f in fields):
                raise ValueError(f"wildcard not allowed in add override: {o}")
            rows.append({**{f: o[f] for f in fields}, "note": f"override: {o['reason']}"})
            notes.append(f"added {o}")
            continue
        matched = [r for r in rows if hit(r, o)]
        if not matched:
            raise ValueError(f"override matches nothing: {o}")
        if o["op"] == "drop":
            rows = [r for r in rows if not hit(r, o)]
        elif o["op"] == "redate":
            for r in matched:
                r["effective_date"] = o["new_effective_date"]
                r["note"] += f" [redated: {o['reason']}]"
        else:
            raise ValueError(f"unknown override op {o['op']!r}")
        notes.append(f"{o['op']} {len(matched)} row(s): {o['reason']}")
    return rows, notes


def main(pdf_dir: str, overrides: str | None = None) -> None:
    import pdfplumber

    all_rows: list[dict] = []
    for pdf_path in sorted(Path(pdf_dir).glob("ind_prs*.pdf")):
        with pdfplumber.open(pdf_path) as pdf:
            text = "\n".join(p.extract_text() or "" for p in pdf.pages)
        _dates, rows, problems = parse_release(text)
        for p in problems:
            print(f"REVIEW {pdf_path.name}: {p}", file=sys.stderr)
        for r in rows:
            r["note"] = f"{pdf_path.name}: {r['company']}"
        all_rows += rows
    kept, notes = net_reversals(all_rows)
    for n in notes:
        print(f"NET {n}", file=sys.stderr)
    if overrides:
        kept, notes = apply_overrides(kept, Path(overrides))
        for n in notes:
            print(f"OVERRIDE {n}", file=sys.stderr)
    out = csv.writer(sys.stdout)
    out.writerow(["effective_date", "index_name", "action", "symbol", "note"])
    for r in sorted(kept, key=lambda r: (r["effective_date"], r["index_name"], r["action"], r["symbol"])):
        out.writerow([r["effective_date"], r["index_name"], r["action"], r["symbol"], r["note"]])


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else None)
