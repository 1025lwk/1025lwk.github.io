# -*- coding: utf-8 -*-
"""Import the newly supplied folder-based markdown lessons (Yuque export).

* Each folder under source/_posts becomes a sub-category of "课程讲义".
* Files keep their place on disk; we only prepend Hexo front-matter.
* Yuque CDN images are downloaded to source/images/yuque/<slug>/ and rewritten.
* Font/span tags from Yuque are stripped to keep the content clean.
* A square title cover is generated per article (same design as covers for the
  previous course set).
"""
import hashlib
import io
import json
import os
import re
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
POSTS = ROOT / "source" / "_posts"
COVERS = ROOT / "source" / "images" / "covers"
YUQUE_IMG = ROOT / "source" / "images" / "yuque"
MANIFEST = ROOT / "tools" / "lesson_manifest.json"
IMG_MAP = ROOT / "tools" / "yuque_image_map.json"

FOLDERS = [
    ("C++ 语法基础", "cpp-syntax"),
    ("C++ 信奥数学基础", "math-foundation"),
    ("C++ 基础算法", "basic-algorithms"),
    ("CSP 初赛模拟卷", "csp-preliminary-mock"),
    ("GESP 1~8级客观题知识点归纳", "gesp-objective"),
    ("计算机基础知识", "computer-basics"),
    ("C++ 招生标准化流程步骤", "enrollment-workflow"),
]

PALETTES = {
    "cpp-syntax": ("#12275e", "#2563eb", "#60a5fa"),
    "math-foundation": ("#2b1055", "#6d28d9", "#a78bfa"),
    "basic-algorithms": ("#064e3b", "#047857", "#34d399"),
    "csp-preliminary-mock": ("#6b1d0f", "#c2410c", "#fb923c"),
    "gesp-objective": ("#0b3b24", "#15803d", "#86efac"),
    "computer-basics": ("#0c4a6e", "#0369a1", "#38bdf8"),
    "enrollment-workflow": ("#500724", "#be185d", "#f472b6"),
}

LEVELS = ["一级", "二级", "三级", "四级", "五级", "六级", "七级", "八级"]

IMG_MD = re.compile(r"!\[([^\]]*)\]\((https?://[^)\s]+)\)")


def parse_name(fn):
    base = fn[:-3].strip()
    m = re.match(r"^(\d+)\.\s*(.+)$", base)
    if m:
        seq = int(m.group(1))
        title = m.group(2).strip()
    else:
        seq = 0
        title = base
    title = title.replace(" _ ", " · ")
    return seq, title


def clean_body(t):
    # strip Yuque font / span wrapper tags but keep the text
    t = re.sub(r"</?font\b[^>]*>", "", t)
    t = re.sub(r"</?span\b[^>]*>", "", t)
    t = t.replace("&nbsp;", " ")
    return t


def download(url, tries=3):
    for i in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"})
            with urllib.request.urlopen(req, timeout=40) as r:
                return r.read()
        except Exception as e:  # noqa
            print("  retry", i + 1, url[:90], e)
            time.sleep(1.5)
    return None


def has_fm(t):
    return t.startswith("---\ntitle: ")


def strip_fm(t):
    if has_fm(t):
        m = re.match(r"\A---\n.*?\n---\n", t, re.S)
        if m:
            return t[m.end():].lstrip("\n")
    return t


def q(s):
    return json.dumps(s, ensure_ascii=False)


def main():
    COVERS.mkdir(parents=True, exist_ok=True)
    YUQUE_IMG.mkdir(parents=True, exist_ok=True)
    manifest = {"summary": []}
    old_map = {}
    if IMG_MAP.exists():
        old_map = json.loads(IMG_MAP.read_text(encoding="utf-8"))
    img_map = dict(old_map)

    for fi, (folder, slug) in enumerate(FOLDERS):
        d = POSTS / folder
        files = sorted([f for f in os.listdir(d) if f.lower().endswith(".md")])
        entries = []
        for f in files:
            seq, title = parse_name(f)
            t = (d / f).read_text(encoding="utf-8")
            t = strip_fm(t)
            t = clean_body(t)
            entries.append((seq, title, f, t))
        # sort by seq; files without number go last
        entries.sort(key=lambda e: (e[0] == 0, e[0], e[2]))

        for i, (seq, title, fname, body) in enumerate(entries):
            # download images
            def repl(m):
                alt, url = m.group(1), m.group(2)
                key = slug + "/" + hashlib.md5(url.encode()).hexdigest()[:12]
                if url in img_map:
                    local = img_map[url]
                else:
                    ext = os.path.splitext(url.split("?")[0])[1] or ".png"
                    name = key.split("/")[1] + ext
                    data = download(url)
                    if data is None:
                        return m.group(0)
                    (YUQUE_IMG / slug).mkdir(parents=True, exist_ok=True)
                    (YUQUE_IMG / slug / name).write_bytes(data)
                    local = "/images/yuque/%s/%s" % (slug, name)
                    img_map[url] = local
                return "![%s](%s)" % (alt, local)

            body = IMG_MD.sub(repl, body)

            # level sub-category for GESP objective posts
            cats = ["课程讲义", folder]
            level = None
            if slug == "gesp-objective":
                for lv in LEVELS:
                    if lv in title:
                        level = lv
                        break
                if level:
                    cats.append(level)

            nn = str(seq).zfill(2) if seq else ("g%02d" % (i + 1))
            permalink = "lesson/%s/%s/" % (slug, nn)
            cover = "lesson-%s-%s.jpg" % (slug, nn)
            desc = "%s · %s" % (folder, title)
            tags = ["C++"]
            if slug == "gesp-objective":
                tags.append("GESP")
            if slug == "csp-preliminary-mock":
                tags.append("CSP-J/S")
            if slug == "enrollment-workflow":
                tags = ["招生", "教学"]

            fm = ["---", "title: " + q(title), "date: 2026-12-18 23:35:%02d" % min(59, i % 60),
                  "description: " + q(desc), "categories:"]
            fm += ["  - " + q(c) for c in cats]
            fm += ["tags:"] + ["  - " + q(x) for x in tags]
            fm += ["cover: " + q("/images/covers/" + cover),
                   "permalink: " + q(permalink),
                   "mathjax: true",
                   "---", ""]
            out = "\n".join(fm) + body.lstrip("\n")
            (d / fname).write_text(out, encoding="utf-8", newline="\n")
            manifest["summary"].append({
                "folder": folder, "slug": slug, "seq": seq, "nn": nn, "title": title,
                "file": str((d / fname).relative_to(ROOT)).replace("\\", "/"),
                "permalink": permalink, "cover": "/images/covers/" + cover,
                "cats": cats,
            })
            print("ok", slug, nn, title[:50])

    MANIFEST.write_text(json.dumps(manifest, ensure_ascii=False, indent=1), encoding="utf-8")
    IMG_MAP.write_text(json.dumps(img_map, ensure_ascii=False, indent=1), encoding="utf-8")
    print("done", len(manifest["summary"]), "posts;", len(img_map), "images")


if __name__ == "__main__":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
    main()
