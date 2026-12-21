# -*- coding: utf-8 -*-
"""Redesign the category taxonomy of the 479 course posts.

Old taxonomy = raw source folder hierarchy (98 nodes incl. 源代码/课件PDF noise).
New taxonomy = 6 top-level study areas, at most one sub-level:

  语法入门            -> C++ 基础语法 | 数学基础
  算法与数据结构      -> 基础算法 | 搜索 | 动态规划 | 数据结构 | 图论 | 数论 | 思维训练
  CSP-J/S 备考        -> 初赛知识点 | 复赛知识点 | 初赛模拟与真题 | CSP-J 复赛题解 | CSP-S 复赛题解
  GESP 备考           -> 客观题知识点 | 编程题知识点 | 编程题真题解析 | 往期真题
  蓝桥杯与白名单赛事  -> 蓝桥等级考 | 信息素养大赛
  学习路线            -> 算法竞赛入门攻略
"""
import io
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
COURSE = ROOT / "source" / "_posts" / "course"
MANIFEST = ROOT / "tools" / "course_import_manifest.json"

TOPIC_SUBS = {"基础算法", "搜索", "动态规划", "数据结构", "图论", "数论", "思维训练"}

MAP = {
    "C++基础语法": ("语法入门", "C++ 基础语法"),
    "C++数学知识点大全": ("语法入门", "数学基础"),
    "CSP-J-S初赛知识点大全（md）": ("CSP-J/S 备考", "初赛知识点"),
    "CSP-J-S复赛知识点大全（md）": ("CSP-J/S 备考", "复赛知识点"),
    "CSP-J初赛训练+真题题解": ("CSP-J/S 备考", "初赛模拟与真题"),
    "CSP-J复赛真题题解": ("CSP-J/S 备考", "CSP-J 复赛题解"),
    "CSP-S复赛真题题解": ("CSP-J/S 备考", "CSP-S 复赛题解"),
    "GESP1~2级客观题知识点大全": ("GESP 备考", "客观题知识点"),
    "GESP1~8级客观题知识点大全": ("GESP 备考", "客观题知识点"),
    "GESP1~6级编程题知识点大全": ("GESP 备考", "编程题知识点"),
    "GESP1~6级编程题真题解析": ("GESP 备考", "编程题真题解析"),
    "GESP往期真题": ("GESP 备考", "往期真题"),
    "蓝桥等级考前置知识": ("蓝桥杯与白名单赛事", "蓝桥等级考"),
    "全国青少年信息素养大赛（CIE）": ("蓝桥杯与白名单赛事", "信息素养大赛"),
    "C++算法之路攻略": ("学习路线", "算法竞赛入门攻略"),
}


def new_cats(top, old_cats):
    if top == "C++算法阶段知识大纲":
        if len(old_cats) >= 2 and old_cats[1] in TOPIC_SUBS:
            return ["算法与数据结构", old_cats[1]]
        return ["算法与数据结构", "综合题单"]
    return list(MAP[top]) if top in MAP else old_cats


def main():
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    for x in manifest["summary"]:
        nc = new_cats(x["top"], x["cats"])
        x["cats"] = nc
        p = COURSE / x["slug"] / ("%03d.md" % x["seq"])
        t = p.read_text(encoding="utf-8")
        m = re.match(r"\A---\n(.*?)\n---\n", t, re.S)
        if not m:
            print("no fm", p); continue
        fm = m.group(1)
        lines = fm.split("\n")
        # rebuild categories block
        out, i = [], 0
        while i < len(lines):
            if lines[i].strip() == "categories:":
                i += 1
                while i < len(lines) and lines[i].startswith("  - "):
                    i += 1
                out.append("categories:")
                for c in nc:
                    out.append("  - " + json.dumps(c, ensure_ascii=False))
                continue
            out.append(lines[i]); i += 1
        newfm = "\n".join(out)
        if newfm != fm:
            p.write_text("---\n" + newfm + "\n---\n" + t[m.end():], encoding="utf-8", newline="\n")

    MANIFEST.write_text(json.dumps(manifest, ensure_ascii=False, indent=1), encoding="utf-8")
    from collections import Counter
    cnt = Counter(tuple(x["cats"]) for x in manifest["summary"])
    for k, v in sorted(cnt.items()):
        print(v, " / ".join(k))


if __name__ == "__main__":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
    main()
