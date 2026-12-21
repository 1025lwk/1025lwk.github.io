# -*- coding: utf-8 -*-
"""Second pass: fix remaining broken bold lines in the new GESP 编程题 files,
the 数据结构 files, and a handful of root posts (with special cases where the
asterisks are Python operators and must NOT become <strong>)."""
import io
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from fix_malformed_emphasis import convert_line

BAD = json.loads((ROOT / ".dsh-tmp" / "badlines.json").read_text(encoding="utf-8"))

PY = ROOT / "source" / "_posts" / "Python语法基础.md"
PY2 = ROOT / "source" / "_posts" / "Python项目基础.md"


def main():
    # ---- 1. auto convert: GESP 编程题 + 数据结构 ----
    by = {}
    for b in BAD:
        if "GESP 1~8编程题知识点大全" in b["file"] or "C++ 竞赛算法" in b["file"]:
            by.setdefault(b["file"], []).append(b["i"])
    n = 0
    for f, nos in by.items():
        p = ROOT / f
        lines = p.read_text(encoding="utf-8").split("\n")
        for no in nos:
            old = lines[no - 1]
            new = convert_line(old)
            if new != old:
                lines[no - 1] = new
                n += 1
        p.write_text("\n".join(lines), encoding="utf-8", newline="\n")
    print("auto-converted lines:", n, "files:", len(by))

    # ---- 2. root posts ----
    # 2a. lines that are plain malformed bold → same conversion
    for fname, nos in {"C++竞赛语法基础.md": [40], "CSP-J初赛知识点速览.md": [452]}.items():
        p = ROOT / "source" / "_posts" / fname
        lines = p.read_text(encoding="utf-8").split("\n")
        for no in nos:
            lines[no - 1] = convert_line(lines[no - 1])
        p.write_text("\n".join(lines), encoding="utf-8", newline="\n")
        print("root converted", fname, nos)

    # 2b. Python语法基础.md special cases
    t = PY.read_text(encoding="utf-8")
    lines = t.split("\n")
    for no in (60, 385, 794, 1470):
        old = lines[no - 1]
        old = old.replace("\u200b\t", "").replace("\t", "")
        lines[no - 1] = convert_line(old)
    lines[211 - 1] = "|  幂  |  `**`  |  `2**3`  |"
    lines[215 - 1] = "- 在编程语法中，乘法用 `*` 号表示，除法用 `/` 号表示。"
    lines[217 - 1] = "- 幂运算中：`2**3`，2 为底数，3 为指数，换算成乘法为：2 x 2 x 2。"
    lines[2638 - 1] = lines[2638 - 1].replace("还有一种**args的传参方式", "还有一种 `**args` 的传参方式")
    # strip zero-width+tab prefixes that made whole lines into code blocks
    for i, l in enumerate(lines):
        if l.startswith("\u200b\t") or l.startswith("\u200b "):
            lines[i] = l[2:].lstrip("\t ")
    PY.write_text("\n".join(lines), encoding="utf-8", newline="\n")

    # 2c. Python项目基础.md
    lines = PY2.read_text(encoding="utf-8").split("\n")
    for no in (33, 168):
        lines[no - 1] = convert_line(lines[no - 1])
    PY2.write_text("\n".join(lines), encoding="utf-8", newline="\n")
    print("python files patched")


if __name__ == "__main__":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
    main()
