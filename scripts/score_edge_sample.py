"""Score a filled citation-edge precision sheet.

Reads the CSV written by ``build_edge_sample.py`` after the ``verdict`` column has
been filled with ``true``, ``false`` or ``unclear``, and reports the proportion with
a Wilson 95 % interval. Unclear rows are excluded from the proportion and counted
separately; a second figure treats them as false so the two readings bracket the
answer.

The main sample and the arXiv-channel control are reported apart. A blank verdict in
the main sample makes the script fail: a partly rated sheet is not an estimate, and
scoring it would produce a number nobody should quote.

Run:
    .\\.venv\\Scripts\\python.exe scripts/score_edge_sample.py --sheet <dir>/edges.csv
"""

from __future__ import annotations

import argparse
import csv
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Sequence

from lens.kg_gold import wilson_ci

VERDICTS = {"true", "false", "unclear"}
MAX_FALSE_LISTED = 20


def _int(value: str) -> int | None:
    """Parse an integer cell, or ``None`` when it is blank or not a number."""
    text = (value or "").strip()

    return int(text) if text.isdigit() else None


def _tally(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Count verdicts and compute the two proportions for one group of rows."""
    votes = Counter((row.get("verdict") or "").strip().lower() for row in rows)
    true = votes.get("true", 0)
    false = votes.get("false", 0)
    unclear = votes.get("unclear", 0)
    decided = true + false
    total = len(rows)
    low, high = wilson_ci(true, decided) if decided else (0.0, 0.0)

    return {
        "rows": total,
        "true": true,
        "false": false,
        "unclear": unclear,
        "blank": votes.get("", 0),
        "decided": decided,
        "precision": (true / decided) if decided else None,
        "interval": (low, high),
        "unclear_as_false": (true / total) if total else None,
    }


def _print_group(label: str, tally: dict[str, Any]) -> None:
    """Print one group's counts, proportion and interval."""
    if tally["precision"] is None:
        print(f"{label}: {tally['rows']} rows, none decided")
        return

    low, high = tally["interval"]
    print(
        f"{label}: {tally['rows']} rows · true {tally['true']}, false {tally['false']}, "
        f"unclear {tally['unclear']}"
    )
    print(
        f"  precision {tally['precision']:.3f} "
        f"[Wilson {low:.3f}, {high:.3f}] over {tally['decided']} decided"
    )
    if tally["unclear"]:
        print(f"  if unclear counted as false: {tally['unclear_as_false']:.3f}")


def main(argv: Sequence[str] | None = None) -> int:
    """Load the sheet, validate it, print the precision block."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--sheet", required=True, help="the filled edges.csv")
    args = parser.parse_args(argv)

    path = Path(args.sheet)
    if not path.is_file():
        print(f"no such sheet: {path}", file=sys.stderr)
        return 2

    with path.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))

    unknown = sorted({(row.get("verdict") or "").strip().lower() for row in rows} - VERDICTS - {""})
    if unknown:
        print(
            f"unknown verdict(s): {', '.join(unknown)} (use true / false / unclear)",
            file=sys.stderr,
        )
        return 2

    main_rows = [row for row in rows if (row.get("channel") or "") == "title"]
    control_rows = [row for row in rows if (row.get("channel") or "") == "arxiv"]

    blank = sum(1 for row in main_rows if not (row.get("verdict") or "").strip())
    if blank:
        print(
            f"refusing to score: {blank} of {len(main_rows)} main rows have no verdict",
            file=sys.stderr,
        )
        return 1

    print(f"sheet: {path}")
    _print_group("title channel", _tally(main_rows))

    tolerated = [
        row
        for row in main_rows
        if _int(row.get("ref_year")) is not None
        and _int(row.get("target_year")) is not None
        and _int(row.get("ref_year")) == _int(row.get("target_year")) - 1
    ]
    if tolerated:
        if len(tolerated) >= 10:
            _print_group("  tolerated-year subset", _tally(tolerated))
        else:
            print(f"  tolerated-year subset: {len(tolerated)} row(s), too few to read")

    if control_rows:
        _print_group("arXiv control", _tally(control_rows))

    false_rows = [row for row in main_rows if (row.get("verdict") or "").strip().lower() == "false"]
    if false_rows:
        print(f"false rows ({len(false_rows)}):")
        for row in false_rows[:MAX_FALSE_LISTED]:
            print(
                f"  row {row.get('row_id')}: {row.get('source_id')} "
                f"ref={row.get('ref_title')!r} -> {row.get('target_id')} "
                f"{row.get('target_title')!r}"
            )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
