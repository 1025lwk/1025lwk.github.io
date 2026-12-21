# -*- coding: utf-8 -*-
"""Fix the malformed **bold** markup that Yuque produced.

The export often wrote things like `**最高次数为 **$ 2 $` (bold delimiter followed
by a space) or `**❓****题目描述：**` (two bold runs glued together) or
`**### ****💭**** 递推分析：**` (bold around a heading).  markdown-it leaves those
``**`` visible instead of rendering emphasis, which is what the screenshots show.

Approach: for the affected lines, pair up the `**` markers (they are evenly
matched) and emit `<strong>...</strong>` HTML, which renders regardless of the
neighbouring punctuation / CJK / math.  Protected spans (inline code and math)
are never touched.  The `**### ... **` line is turned into a proper heading.
"""
import io
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
POSTS = ROOT / "source" / "_posts"
BADLIST = ROOT / ".dsh-tmp" / "badlines.json"

INLINE_CODE = re.compile(r"`[^`\n]*`")
MATH = re.compile(r"\$\$?[^$\n]+?\$\$?|\$\$[\s\S]*?\$\$")


def convert_line(l):
    stripped = l.strip()
    if stripped.startswith("**###"):
        return re.sub(r"\*\*", "", stripped).strip()
    # protect inline code and math
    prot = []

    def stash(m):
        prot.append(m.group(0))
        return "\x00%d\x00" % (len(prot) - 1)

    s = INLINE_CODE.sub(stash, l)
    s = MATH.sub(stash, s)
    parts = s.split("**")
    if len(parts) < 3:
        return l
    out = [parts[0]]
    i = 1
    while i < len(parts):
        if i + 1 < len(parts):
            content = parts[i].strip()
            if content:
                out.append("<strong>" + content + "</strong>")
            out.append(parts[i + 1])
        else:
            # unmatched trailing ** -> drop it
            pass
        i += 2
    s = "".join(out)
    for i, v in enumerate(prot):
        s = s.replace("\x00%d\x00" % i, v)
    return s


def main():
    bad = json.loads(BADLIST.read_text(encoding="utf-8"))
    by = {}
    for b in bad:
        by.setdefault((b["d"], b["f"]), []).append(b["i"])
    n = 0
    for (d, f), nos in by.items():
        p = POSTS / d / f
        lines = p.read_text(encoding="utf-8").split("\n")
        for no in nos:
            old = lines[no - 1]
            new = convert_line(old)
            if new != old:
                lines[no - 1] = new
                n += 1
        p.write_text("\n".join(lines), encoding="utf-8", newline="\n")
    print("fixed lines", n, "files", len(by))


if __name__ == "__main__":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
    main()
