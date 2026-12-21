# -*- coding: utf-8 -*-
"""Generate title-matched square covers for the imported lesson folders."""
import io
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import make_course_covers as cc
from import_lesson_folders import FOLDERS, PALETTES, LEVELS

OUT = ROOT / "source" / "images" / "covers"
MANIFEST = ROOT / "tools" / "lesson_manifest.json"

# palette keyed by folder slug (make_cover uses PALETTES[top])
cc.PALETTES.update(PALETTES)


def cover_title(title, slug):
    if slug == "gesp-objective":
        m = re.match(r"【GESP】C\+\+(一|二|三|四|五|六|七|八)级考试大纲知识点梳理\s*", title)
        if m:
            lv = m.group(1) + "级"
            rest = title[m.end():].strip()
            rest = rest.lstrip("（").replace("（", "(").replace("）", ")")
            return lv + " · " + rest
    return title


def main():
    man = json.loads(MANIFEST.read_text(encoding="utf-8"))
    n = 0
    for x in man["summary"]:
        slug = x["slug"]
        t = cover_title(x["title"], slug)
        lv = next((l for l in LEVELS if l in x["title"]), "") if slug == "gesp-objective" else ""
        sub = (x["folder"] + (" · " + lv if lv else "")) if slug == "gesp-objective" else x["folder"]
        img = cc.make_cover(t, "课程讲义", slug, sub)
        name = x["cover"].rsplit("/", 1)[1]
        img.save(OUT / name, "JPEG", quality=80, optimize=True, progressive=True)
        n += 1
    print("lesson covers", n)


if __name__ == "__main__":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
    main()
