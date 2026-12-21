# -*- coding: utf-8 -*-
"""Fix the code blocks that Yuque exported inside one-cell markdown tables.

The export turned a fenced code block into a single table row, e.g.

    | ```cpp #include <iostream> ... all code on ONE line ... ``` |
    | --- |

which renders as a table cell containing plain text (no code block, no line breaks).

This script:
  * extracts the code from such rows,
  * recovers the line breaks (the export replaced newlines with spaces while
    keeping the indentation, so runs of 2+ spaces mark a line break),
  * re-formats the C++ with clang-format (bundled binary from the clang_format
    Python package) to get proper indentation,
  * writes a normal fenced code block and removes the orphan `| --- |` row.
"""
import io
import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
POSTS = ROOT / "source" / "_posts"

FOLDERS = ["C++ 信奥数学基础", "C++ 语法基础", "C++ 基础算法", "CSP 初赛模拟卷",
           "GESP 1~8级客观题知识点归纳", "计算机基础知识", "C++ 招生标准化流程步骤"]

ROW_RE = re.compile(r'^\|\s*```(\w+)\s(.*?)```\s*\|\s*$')
SEP_RE = re.compile(r'^\|\s*:?-{3,}:?\s*\|\s*$')

CF = os.path.join(os.path.dirname(__import__("clang_format").__file__),
                  "data", "bin", "clang-format.exe")

CODE_START = re.compile(
    r"(?:^|(?<=[\s，。；：、\)\]）】,;]))(?=(?:#\s*include\b|using\s+namespace\b|for\s*\(|while\s*\(|"
    r"if\s*\(|switch\s*\(|return\b|break\b|continue\b|cout\b|cin\b|printf\b|scanf\b|"
    r"int\s|long\s|double\s|float\s|char\s|bool\s|void\s|const\s|static\s|unsigned\s|"
    r"signed\s|short\s|size_t\s|auto\s|string\s|vector\s*<|struct\s|class\s|template\s*<|"
    r"namespace\s|//|/\*|\}\s*(?:else\b|$|\n)))"
)


def split_comment_line(ln):
    res = []
    while True:
        i = ln.find("//")
        if i < 0:
            break
        m = None
        for mm in CODE_START.finditer(ln, i + 2):
            if mm.start() <= i + 2:
                continue
            m = mm
            break
        if not m:
            break
        res.append(ln[:m.start()].rstrip())
        ln = ln[m.start():].lstrip()
    res.append(ln.rstrip())
    return res


def split_code(s):
    s = s.strip()
    if not s:
        return s
    strs = []

    def stash(m):
        strs.append(m.group(0))
        return "\x01%d\x01" % (len(strs) - 1)

    s = re.sub(r'"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\'', stash, s)
    s = re.sub(r'(?<=\S)[ \t]+(?=#\s*include\b)', "\n", s)
    s = re.sub(r'(?<=\S)[ \t]+(?=using\s+namespace\b)', "\n", s)
    s = re.sub(r' {2,}', "\n", s)          # newline + indentation -> "\n" + spaces
    s = re.sub(r'\*/[ \t]+(?=\S)', "*/\n", s)
    out = []
    for ln in s.split("\n"):
        out.extend(split_comment_line(ln))
    s = "\n".join(out)
    for i, v in enumerate(strs):
        s = s.replace("\x01%d\x01" % i, v)
    return s


CF_STYLE = ("{BasedOnStyle: Google, ColumnLimit: 96, IndentWidth: 4, "
            "SortIncludes: false, AllowShortFunctionsOnASingleLine: None}")


def clang_format(src):
    try:
        p = subprocess.run([CF, "--style=" + CF_STYLE, "--assume-filename=x.cpp"],
                           input=src.encode("utf-8"), capture_output=True, timeout=60)
        if p.returncode == 0:
            return p.stdout.decode("utf-8", "replace").rstrip("\n")
    except Exception as e:  # noqa
        print("clang-format error", e)
    return src


def main():
    n = 0
    files = 0
    for folder in FOLDERS:
        d = POSTS / folder
        for f in os.listdir(d):
            if not f.lower().endswith(".md"):
                continue
            p = d / f
            t = p.read_text(encoding="utf-8")
            if "```" not in t or "|" not in t:
                continue
            lines = t.split("\n")
            out = []
            i = 0
            changed = 0
            while i < len(lines):
                ln = lines[i]
                m = ROW_RE.match(ln)
                if m:
                    lang, code = m.group(1), m.group(2)
                    fixed = split_code(code)
                    if lang.lower() in ("cpp", "c", "c++"):
                        fixed = clang_format(fixed)
                    out.append("```" + lang)
                    out.extend(fixed.split("\n"))
                    out.append("```")
                    i += 1
                    if i < len(lines) and SEP_RE.match(lines[i]):
                        i += 1
                    changed += 1
                    n += 1
                    continue
                out.append(ln)
                i += 1
            if changed:
                p.write_text("\n".join(out), encoding="utf-8", newline="\n")
                files += 1
                print("fixed", changed, f)
    print("total blocks", n, "files", files)


if __name__ == "__main__":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
    main()
