# -*- coding: utf-8 -*-
"""Spread the lesson `date` values so that same-batch uploads don't all share
the same timestamp / land on a single homepage page.

* Every lesson category gets its own time window (so a category is still
  "published" in one stage, in sequence order).
* Inside the window, lessons get consecutive days (seq 1 = latest day of the
  window, so the category list still shows the lessons in studying order).
* Windows are laid out chronologically along the learning path.
"""
import io
import json
import re
import sys
from datetime import date, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MAN = json.loads((ROOT / "tools" / "lesson_manifest.json").read_text(encoding="utf-8"))

# chronological order old -> new (learning path then exam prep)
ORDER = ["cpp-syntax", "basic-algorithms", "data-structures", "math-foundation",
         "computer-basics", "csp-preliminary-mock", "gesp-objective", "gesp-programming",
         "tianti-guojiang", "enrollment-workflow"]

START = date(2026, 3, 1)
GAP = 3       # days between category windows


def main():
    by = {}
    for e in MAN["summary"]:
        by.setdefault(e["slug"], []).append(e)
    cur = START
    for slug in ORDER:
        items = by.get(slug, [])
        if not items:
            continue
        # seq order (numeric nn), ascending
        items.sort(key=lambda e: e.get("nn") or "")
        n = len(items)
        end = cur + timedelta(days=n - 1)
        for i, e in enumerate(items):
            d = end - timedelta(days=i)
            p = ROOT / e["file"]
            t = p.read_text(encoding="utf-8")
            newdate = d.strftime("%Y-%m-%d") + " 10:00:00"
            t2 = re.sub(r"(?m)^date:.*$", "date: " + newdate, t, count=1)
            if t2 != t:
                p.write_text(t2, encoding="utf-8", newline="\n")
            e["date"] = newdate
        print("%-22s %3d  %s .. %s" % (slug, n, cur, end))
        cur = end + timedelta(days=GAP + 1)
    (ROOT / "tools" / "lesson_manifest.json").write_text(
        json.dumps(MAN, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
    main()
