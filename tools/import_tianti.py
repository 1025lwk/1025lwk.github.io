# -*- coding: utf-8 -*-
"""Import the new `天梯赛国奖冲刺篇` folder (21 markdown files, 4 subfolders)."""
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
TOP = "天梯赛国奖冲刺篇"
SLUG = "tianti-guojiang"
MANIFEST = ROOT / "tools" / "lesson_manifest.json"
COVERS = ROOT / "source" / "images" / "covers"
BANNERS = ROOT / "source" / "images" / "banners"
YUQUE = ROOT / "source" / "images" / "yuque" / SLUG
PALETTE = ("#4c1d1d", "#b91c1c", "#fbbf24")
IMG_RE = re.compile(r"!\[([^\]]*)\]\((https?://[^)\s]+)\)")


def subcat(name):
    return re.sub(r"^\d+\.\s*", "", name).strip()


def clean(t):
    t = re.sub(r"</?span\b[^>]*>", "", t)
    t = re.sub(r"</?font\b[^>]*>", "", t)
    m = re.match(r"\A---\n.*?\n---\n", t, re.S)
    if m:
        t = t[m.end():]
    return t.replace("&nbsp;", " ")


def download(url):
    for i in range(3):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=40) as r:
                data = r.read()
                ct = r.headers.get("content-type", "")
            ext = ".png" if "png" in ct else ".jpg" if "jpeg" in ct or "jpg" in ct else ".webp" if "webp" in ct else ".png"
            name = hashlib.md5(url.encode()).hexdigest()[:12] + ext
            YUQUE.mkdir(parents=True, exist_ok=True)
            (YUQUE / name).write_bytes(data)
            return "/images/yuque/%s/%s" % (SLUG, name)
        except Exception as e:  # noqa
            print("retry", i + 1, url[:90], e)
            time.sleep(1.5)
    return None


def main():
    d = POSTS / TOP
    subs = sorted([x for x in os.listdir(d) if os.path.isdir(d / x)])
    entries = []
    for si, s in enumerate(subs):
        files = sorted([f for f in os.listdir(d / s) if f.endswith(".md")])
        for f in files:
            entries.append((si, s, f))

    man = json.loads(MANIFEST.read_text(encoding="utf-8"))
    n = 0
    for i, (si, s, f) in enumerate(entries):
        seq = "t%02d" % (i + 1)
        p = d / s / f
        t = clean(p.read_text(encoding="utf-8"))
        t = IMG_RE.sub(lambda m: "![%s](%s)" % (m.group(1), download(m.group(2)) or m.group(2)), t)
        t = t.replace("{{", "{\u200b{").replace("{%", "{\u200b%").replace("{#", "{\u200b#")
        title = re.sub(r"^\d+\.\s*", "", f[:-3].strip())
        sub = subcat(s)
        cats = [TOP, sub]
        permalink = "lesson/%s/%s/" % (SLUG, seq)
        cover = "lesson-%s-%s.jpg" % (SLUG, seq)
        fm = ["---", "title: " + json.dumps(title, ensure_ascii=False),
              "date: 2026-12-21 00:05:%02d" % (59 - i),
              "description: " + json.dumps("%s · %s · %s" % (TOP, sub, title), ensure_ascii=False),
              "categories:"] + ["  - " + json.dumps(c, ensure_ascii=False) for c in cats] + [
              "tags:", '  - "C++"', '  - "天梯赛"',
              'top_img: "/images/banners/lesson-%s.jpg"' % SLUG,
              'cover: "/images/covers/%s"' % cover,
              "permalink: " + json.dumps(permalink),
              "mathjax: true", "---", ""]
        p.write_text("\n".join(fm) + t.lstrip("\n"), encoding="utf-8", newline="\n")
        man["summary"].append({"folder": TOP + "/" + s, "slug": SLUG, "seq": 0, "nn": seq, "title": title,
                               "file": str(p.relative_to(ROOT)).replace("\\", "/"),
                               "permalink": permalink, "cover": "/images/covers/" + cover, "cats": cats})
        n += 1
        print(seq, title)

    MANIFEST.write_text(json.dumps(man, ensure_ascii=False, indent=1), encoding="utf-8")

    import make_course_covers as cc
    cc.PALETTES[SLUG] = PALETTE
    for e in man["summary"]:
        if e["slug"] == SLUG:
            img = cc.make_cover(e["title"], TOP, SLUG, e["cats"][1] if len(e["cats"]) > 1 else "")
            img.save(COVERS / e["cover"].rsplit("/", 1)[1], "JPEG", quality=80, optimize=True, progressive=True)
    w, h = 1600, 600
    cc.make_bg(*PALETTE[:2]).resize((w, w)).crop((0, (w - h) // 2, w, (w + h) // 2)).save(
        BANNERS / ("lesson-%s.jpg" % SLUG), "JPEG", quality=82, optimize=True)
    print("done", n, "entries; manifest", len(man["summary"]))


if __name__ == "__main__":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
    main()
