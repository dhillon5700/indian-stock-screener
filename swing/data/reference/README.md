# Reference data: the point-in-time index change log

`index_changes.csv` records every addition to and removal from the Nifty 500, Nifty 50, Nifty Next 50, Nifty Midcap 150 and Nifty Smallcap 250 since 2019. Walking it backwards from today's constituent lists gives the membership of each index on any past date. That is how the swing module avoids survivorship bias.

**Status:** audited on 2026-09-30, and complete from **2019-01-01** (`universe.change_log_audited_from`).

## How it was sourced

1. **Collecting the press releases.** NSE Indices publishes every index change at `https://www.niftyindices.com/Press_Release/ind_prsDDMMYYYY[_N].pdf`. The Wayback Machine only has a small fraction of these (for example, 2 of 2019's releases). So every date from 2018-11-15 to 2026-09-30 was probed directly, along with its `_1`, `_2`, … variants. A missing file comes back as an HTML page, so a PDF is recognised by its content type. This found **1,021 releases**. Most are bond-index or thematic-index notices and are ignored.

2. **Extraction** (`extract_press_releases.py`). Releases that change stocks follow one pattern: "These changes shall become effective from `<date>` (close of `<date>`)", then per-index tables headed "The following companies are being excluded / included". The extractor handles the following:
   - Rows use the **effective date**, never the announcement date.
   - Each row takes the date stated in its own lettered part of the release. If one is stated before the row, that one is used. Otherwise the first one stated after it is used.
   - An add and a remove of the same stock in the same index on the same date cancel out. This happens when a later release reverses an earlier one.
   - A company name that wraps onto the next line still yields the symbol.
   - Section headings may be numbered `1)`, `a)` or `i)`.

3. **Overrides** (`change_log_overrides.csv`, 34 rows). Every row cites the release it comes from.
   - **The March 2020 review was voided.** Release `ind_prs13052020` declared the changes due on 2020-03-27 "null and void" because of COVID-19. Only the 2020-03-19 Nifty 50 changes, made for the Yes Bank crisis, stood.
   - **Revocations published as a different table layout:**
     - `ind_prs19032024`: IREDA's inclusion revoked, V-Guard's exclusion revoked, BSE moved from Smallcap 250 to Midcap 150.
     - `ind_prs25092024`: Vodafone Idea's exclusion revoked, Prism Johnson excluded instead, Central Bank of India's move revoked.
   - **One image-only PDF.** `ind_prs23082021` has no text layer. Its Nifty Next 50 changes were transcribed by hand. Its other lists were replaced in full by `ind_prs15092021`, which also revoked the REIT/InvIT inclusions.
   - **Tata Motors DVR shares.** They were excluded on 2024-08-30 (`ind_prs23082024_1`). That release lists index names rather than a table, so the extractor couldn't read it.

4. **Missing renames** (`symbol_changes_extra.csv`). NSE's `symbolchange.csv` lacks three renames: BURGERKING → RBA, WABCOINDIA → ZFCVINDIA and PHILIPCARB → PCBL. Each one's source is recorded.

5. **Placeholders.** Constituent lists sometimes contain `DUMMY*` symbols, which NSE inserts for a demerged entity until its shares list. They can't be traded and are ignored (`universe.placeholder_symbol_prefixes`).

## How it was verified (`validate_change_log.py`)

Run `python -m swing.data.reference.validate_change_log --snapshots swing/data/reference/snapshots`. On 2026-09-30 every check passed:

| Check | Result |
|---|---|
| The log replays backwards from today's lists without contradictions | OK (2,685 changes, 2,331 membership intervals) |
| Index sizes on every weekday since 2019-01-01 | Exactly 500 / 50 / 50 / 150 / 250. The Nifty 500 held 501 securities until 2024-08-30 because it included both TATAMOTORS and TATAMTRDVR, and the archived 501-row lists confirm this. |
| Reconstructed membership equals archived constituent lists (Wayback Machine snapshots in `snapshots/`) | **25 of 25 match exactly**: Nifty 500 ×8 (2019-02-01 to 2026-09-21), Nifty 50 ×5, Next 50 ×7, Midcap 150 ×1, Smallcap 250 ×4 |

The size check is the strongest of the three. A single missed or mis-dated change would put an index at 499 or 501 on every day until the next change, so any error shows up at once.

## Maintenance

After each review, around late February and late August, download the new press release. Then re-run the extractor with the overrides file and the validator:

```bash
python -m swing.data.reference.extract_press_releases <pdf dir> swing/data/reference/change_log_overrides.csv > new.csv
python -m swing.data.reference.validate_change_log --log new.csv --snapshots swing/data/reference/snapshots
```

A review that has been announced but hasn't taken effect yet is applied forward automatically. So the log can be updated as soon as the release is out.
