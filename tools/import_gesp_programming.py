# -*- coding: utf-8 -*-
"""Import the newly added `GESP 1~8编程题知识点大全` folder (35 markdown files).

Same treatment as the other lesson folders:
  * front matter (title/date/categories/tags/cover/top_img/permalink/mathjax)
  * categories: top-level = folder name, sub = 一级…八级
  * localise the 12 Yuque CDN images
  * strip Yuque <font>/<span> wrappers
  * square cover + gradient banner (palette 'gesp-programming')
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
sys.path.insert(0, str(ROOT / "tools"))
POSTS = ROOT / "source" / "_posts"
FOLDER = "GESP 1~8编程题知识点大全"
SLUG = "gesp-programming"
MANIFEST = ROOT / "tools" / "lesson_manifest.json"
IMG_MAP = ROOT / "tools" / "yuque_image_map.json"
YUQUE_IMG = ROOT / "source" / "images" / "yuque"
COVERS = ROOT / "source" / "images" / "covers"
BANNERS = ROOT / "source" / "images" / "banners"

LEVELS = ["一级", "二级", "三级", "四级", "五级", "六级", "七级", "八级"]
IMG_MD = re.compile(r"!\[([^\]]*)\]\((https?://[^)\s]+)\)")
PALETTE = ("#0f3d3e", "#0f766e", "#5eead4")


def clean_body(t):
    t = re.sub(r"</?font\b[^>]*>", "", t)
    t = re.sub(r"</?span\b[^>]*>", "", t)
    return t.replace("&nbsp;", " ")


def download(url, tries=3):
    for i in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"})
            with urllib.request.urlopen(req, timeout=40) as r:
                return r.read()
        except Exception as e:  # noqa
            print("retry", i + 1, url[:90], e)
            time.sleep(1.5)
    return None


def main():
    d = POSTS / FOLDER
    files = [f for f in os.listdir(d) if f.lower().endswith(".md")]
    entries = []
    for f in files:
        t = clean_body((d / f).read_text(encoding="utf-8"))
        m = re.search(r"GESP(一|二|三|四|五|六|七|八)级", f)
        lvl = (m.group(1) + "级") if m else ""
        entries.append([LEVELS.index(lvl) if lvl in LEVELS else 99, f, lvl, f[:-3].strip()])
    entries.sort(key=lambda e: (e[0], e[1]))

    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    img_map = json.loads(IMG_MAP.read_text(encoding="utf-8")) if IMG_MAP.exists() else {}

    for i, (lv, fname, lvl, title) in enumerate(entries):
        seq = "p%02d" % (i + 1)
        body = (d / fname).read_text(encoding="utf-8")
        body = clean_body(body)

        def repl(m):
            alt, url = m.group(1), m.group(2)
            if url in img_map:
                local = img_map[url]
            else:
                ext = os.path.splitext(url.split("?")[0])[1] or ".png"
                name = hashlib.md5(url.encode()).hexdigest()[:12] + ext
                data = download(url)
                if data is None:
                    return m.group(0)
                (YUQUE_IMG / SLUG).mkdir(parents=True, exist_ok=True)
                (YUQUE_IMG / SLUG / name).write_bytes(data)
                local = "/images/yuque/%s/%s" % (SLUG, name)
                img_map[url] = local
            return "![%s](%s)" % (alt, local)

        body = IMG_MD.sub(repl, body)
        body = body.replace("{{", "{\u200b{").replace("{%", "{\u200b%").replace("{#", "{\u200b#")

        cats = [FOLDER] + ([lvl] if lvl else [])
        tags = ["C++", "GESP"]
        cover = "lesson-%s-%s.jpg" % (SLUG, seq)
        permalink = "lesson/%s/%s/" % (SLUG, seq)
        fm = ["---", "title: " + json.dumps(title, ensure_ascii=False),
              'date: 2026-12-20 23:44:%02d' % (59 - i),
              "description: " + json.dumps("%s · %s" % (FOLDER, title), ensure_ascii=False),
              "categories:"] + ["  - " + json.dumps(c, ensure_ascii=False) for c in cats] + \
             ["tags:"] + ["  - " + json.dumps(x, ensure_ascii=False) for x in tags] + \
             ['top_img: "/images/banners/lesson-%s.jpg"' % SLUG,
              'cover: "/images/covers/%s"' % cover,
              "permalink: " + json.dumps(permalink),
              "mathjax: true", "---", ""]
        (d / fname).write_text("\n".join(fm) + body.lstrip("\n"), encoding="utf-8", newline="\n")
        manifest["summary"].append({
            "folder": FOLDER, "slug": SLUG, "seq": 0, "nn": seq, "title": title,
            "file": str((d / fname).relative_to(ROOT)).replace("\\", "/"),
            "permalink": permalink, "cover": "/images/covers/" + cover, "cats": cats,
            "level": lvl,
        })
        print("imported", seq, title)

    MANIFEST.write_text(json.dumps(manifest, ensure_ascii=False, indent=1), encoding="utf-8")
    IMG_MAP.write_text(json.dumps(img_map, ensure_ascii=False, indent=1), encoding="utf-8")

    # covers + banner
    import make_course_covers as cc
    cc.PALETTES[SLUG] = PALETTE
    for e in manifest["summary"]:
        if e["slug"] != SLUG:
            continue
        lvl = e.get("level", "")
        t = e["title"]
        m = re.match(r"GESP(一|二|三|四|五|六|七|八)级", t)
        if m:
            t = m.group(1) + "级 · " + t[m.end():].strip()
        img = cc.make_cover(t, "GESP 编程题", SLUG, FOLDER + (" · " + lvl if lvl else ""))
        img.save(COVERS / e["cover"].rsplit("/", 1)[1], "JPEG", quality=80, optimize=True, progressive=True)

    w, h = 1600, 600
    bg = cc.make_bg(*PALETTE[:2]).resize((w, w)).crop((0, (w - h) // 2, w, (w + h) // 2))
    bg.save(BANNERS / ("lesson-%s.jpg" % SLUG), "JPEG", quality=82, optimize=True)
    print("done; manifest entries", len(manifest["summary"]))


if __name__ == "__main__":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
    main()
