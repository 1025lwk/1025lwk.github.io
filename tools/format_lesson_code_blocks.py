# -*- coding: utf-8 -*-
"""Normalise indentation in every lesson code block.

* tabs are replaced by spaces (tabs render as 8 columns and looked 'too wide')
* C/C++ blocks are passed through clang-format for a consistent 4-space indent
* other blocks just get tabs expanded
"""
import io
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
POSTS = ROOT / "source" / "_posts"
FOLDERS = ["C++ 信奥数学基础", "C++ 语法基础", "基础算法", "CSP 初赛模拟卷",
           "GESP 1~8级客观题知识点归纳", "计算机基础知识", "C++ 招生标准化流程步骤", "GESP 1~8编程题知识点大全", "基础算法"]

CF = os.path.join(os.path.dirname(__import__("clang_format").__file__), "data", "bin", "clang-format.exe")
STYLE = ("{BasedOnStyle: Google, IndentWidth: 4, TabWidth: 4, UseTab: Never, "
         "ColumnLimit: 100, SortIncludes: false, AllowShortFunctionsOnASingleLine: None}")


def cf(src):
    try:
        p = subprocess.run([CF, "--style=" + STYLE, "--assume-filename=x.cpp"],
                           input=src.encode("utf-8"), capture_output=True, timeout=60)
        if p.returncode == 0:
            out = p.stdout.decode("utf-8", "replace").replace("\r\n", "\n").rstrip("\n")
            if out.strip():
                return out
    except Exception as e:  # noqa
        print("cf err", e)
    return src.replace("\t", "    ")


def main():
    n_cf = n_tab = n_files = 0
    for dp, ds, fs in os.walk(POSTS):
        for fn in fs:
            if not fn.endswith(".md"):
                continue
            p = Path(dp) / fn
            lines = p.read_text(encoding="utf-8").split("\n")
            out = []
            i = 0
            changed = False
            while i < len(lines):
                ln = lines[i]
                if ln.startswith("```") and len(ln.strip()) > 3:
                    lang = ln.strip()[3:].strip().lower()
                    j = i + 1
                    while j < len(lines) and not lines[j].startswith("```"):
                        j += 1
                    body = "\n".join(lines[i + 1:j])
                    if "cpp" in lang or lang in ("c", "c++"):
                        new = cf(body)
                        if new != body:
                            n_cf += 1
                            changed = True
                    else:
                        new = body.replace("\t", "    ")
                        if new != body:
                            n_tab += 1
                            changed = True
                    out.append(ln)
                    out.extend(new.split("\n"))
                    if j < len(lines):
                        out.append(lines[j])
                    i = j + 1
                    continue
                out.append(ln)
                i += 1
            if changed:
                p.write_text("\n".join(out), encoding="utf-8", newline="\n")
                n_files += 1
    print("clang-formatted blocks:", n_cf, "tab-expanded blocks:", n_tab, "files changed:", n_files)


if __name__ == "__main__":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
    main()
