# -*- coding: utf-8 -*-
"""Make every lesson's `categories:` front-matter match tools/lesson_manifest.json."""
import io
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
man = json.loads((ROOT / "tools" / "lesson_manifest.json").read_text(encoding="utf-8"))
n = 0
for e in man["summary"]:
    p = ROOT / e["file"]
    if not p.exists():
        print("missing", p)
        continue
    t = p.read_text(encoding="utf-8")
    m = re.match(r"\A---\n(.*?)\n---\n", t, re.S)
    if not m:
        print("no fm", p)
        continue
    fm = m.group(1)
    block = "categories:\n" + "\n".join("  - " + json.dumps(c, ensure_ascii=False) for c in e["cats"])
    fm2 = re.sub(r"(?m)^categories:\n(?:  - .*\n?)+", block + "\n", fm)
    new = "---\n" + fm2 + "\n---\n" + t[m.end():]
    if new != t:
        p.write_text(new, encoding="utf-8", newline="\n")
        n += 1
print("categories synced:", n, "of", len(man["summary"]))
