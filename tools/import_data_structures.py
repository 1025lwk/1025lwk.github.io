# -*- coding: utf-8 -*-
"""Import the new `C++ 竞赛算法/数据结构` folder (5 markdown files) and update
the categories of the 基础算法 folder after the user's reorganisation:

    C++ 竞赛算法
      ├─ 基础算法 (9)
      └─ 数据结构 (5)
"""
import io
import json
import os
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
POSTS = ROOT / "source" / "_posts"
TOP = "C++ 竞赛算法"
SUB = "数据结构"
SLUG = "data-structures"
MANIFEST = ROOT / "tools" / "lesson_manifest.json"
COVERS = ROOT / "source" / "images" / "covers"
BANNERS = ROOT / "source" / "images" / "banners"
PALETTE = ("#312e81", "#4f46e5", "#a5b4fc")

ORDER = ["1. 栈 & 单调栈.md", "队列 & 单调队列.md", "链表 & 树和图的存储.md",
         "优先队列（堆）.md", "并查集.md"]


def clean(t):
    t = re.sub(r"</?font\b[^>]*>", "", t)
    t = re.sub(r"</?span\b[^>]*>", "", t)
    return t.replace("&nbsp;", " ")


def main():
    d = POSTS / TOP / SUB
    files = [f for f in os.listdir(d) if f.endswith(".md")]
    files.sort(key=lambda f: ORDER.index(f) if f in ORDER else 99)
    man = json.loads(MANIFEST.read_text(encoding="utf-8"))
    for i, f in enumerate(files):
        t = (d / f).read_text(encoding="utf-8")
        t = clean(t)
        title = f[:-3].strip()
        title = re.sub(r"^\d+\.\s*", "", title)
        nn = "%02d" % (i + 1)
        permalink = "lesson/%s/%s/" % (SLUG, nn)
        cover = "lesson-%s-%s.jpg" % (SLUG, nn)
        fm = ["---", "title: " + json.dumps(title, ensure_ascii=False),
              "date: 2026-12-20 23:44:%02d" % (30 - i),
              "description: " + json.dumps("%s · %s · %s" % (TOP, SUB, title), ensure_ascii=False),
              "categories:", '  - "C++ 竞赛算法"', '  - "数据结构"',
              "tags:", '  - "C++"', '  - "数据结构"',
              'top_img: "/images/banners/lesson-%s.jpg"' % SLUG,
              'cover: "/images/covers/%s"' % cover,
              "permalink: " + json.dumps(permalink),
              "mathjax: true", "---", ""]
        (d / f).write_text("\n".join(fm) + t.lstrip("\n"), encoding="utf-8", newline="\n")
        man["summary"].append({"folder": TOP + "/" + SUB, "slug": SLUG, "seq": i + 1, "nn": nn,
                               "title": title,
                               "file": str((d / f).relative_to(ROOT)).replace("\\", "/"),
                               "permalink": permalink, "cover": "/images/covers/" + cover,
                               "cats": [TOP, SUB]})
        print("imported", nn, title)

    # 基础算法 posts now live under C++ 竞赛算法 → categories
    for e in man["summary"]:
        if e["slug"] == "basic-algorithms":
            e["cats"] = [TOP, "基础算法"]
            e["folder"] = TOP + "/基础算法"
    MANIFEST.write_text(json.dumps(man, ensure_ascii=False, indent=1), encoding="utf-8")

    # covers / banner
    import make_course_covers as cc
    cc.PALETTES[SLUG] = PALETTE
    for e in man["summary"]:
        if e["slug"] != SLUG:
            continue
        img = cc.make_cover(e["title"], "C++ 竞赛算法 · 数据结构", SLUG, "数据结构")
        img.save(COVERS / e["cover"].rsplit("/", 1)[1], "JPEG", quality=80, optimize=True, progressive=True)
    w, h = 1600, 600
    cc.make_bg(*PALETTE[:2]).resize((w, w)).crop((0, (w - h) // 2, w, (w + h) // 2)).save(
        BANNERS / ("lesson-%s.jpg" % SLUG), "JPEG", quality=82, optimize=True)
    print("done", len(man["summary"]))


if __name__ == "__main__":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
    main()
