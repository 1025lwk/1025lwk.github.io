# -*- coding: utf-8 -*-
"""Fix images in generated course posts that were skipped by the importer:
  * HTML `<img src="...">` tags (relative paths) -> copied + markdown image
  * remote yuque latex/mermaid SVG images -> downloaded locally
"""
import hashlib
import io
import json
import os
import re
import shutil
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
POSTS = ROOT / "source" / "_posts"
COURSE = POSTS / "course"
IMGROOT = ROOT / "source" / "images" / "course"
MANIFEST = ROOT / ".dsh-tmp" / "course_import_manifest.json"

try:
    from PIL import Image
except Exception:
    Image = None

FM = re.compile(r"\A(---\s*\n.*?\n---\s*\n)", re.S)
IMG_TAG = re.compile(r"<img\b[^>]*>", re.I)
SRC_ATTR = re.compile(r"""src\s*=\s*["']([^"']+)["']""", re.I)
ALT_ATTR = re.compile(r"""alt\s*=\s*["']([^"']*)["']""", re.I)
REMOTE = re.compile(r"https?://[^\s)\"'<>]+")


def save_pic(src: Path, dest: Path):
    dest.parent.mkdir(parents=True, exist_ok=True)
    try:
        if Image is not None and src.suffix.lower() in (".png", ".jpg", ".jpeg", ".gif", ".webp", ".bmp"):
            im = Image.open(src)
            if im.mode not in ("RGB",):
                im = im.convert("RGB")
            if max(im.size) > 1600:
                s = 1600 / max(im.size)
                im = im.resize((int(im.width * s), int(im.height * s)), Image.LANCZOS)
            dest = dest.with_suffix(".jpg")
            im.save(dest, "JPEG", quality=82, optimize=True)
            return dest
    except Exception:
        pass
    shutil.copy2(src, dest)
    return dest


def main():
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    by_key = {(x["slug"], x["seq"]): x for x in manifest["summary"]}
    changed_img = 0
    n_remote = 0
    for p in sorted(COURSE.rglob("*.md")):
        try:
            seq = int(p.stem)
        except ValueError:
            continue
        slug = p.parent.name
        info = by_key.get((slug, seq))
        if not info:
            continue
        t = p.read_text(encoding="utf-8")
        m = FM.match(t)
        if not m:
            continue
        fm, body = m.group(1), t[m.end():]
        new = body

        # ---- local HTML img tags -----------------------------------------
        if "<img" in new.lower():
            srcdir = POSTS / info["top"] / Path(info["rel"]).parent
            destdir = IMGROOT / slug / str(seq).zfill(3)
            cnt = {"n": 0}

            def repl_tag(mt):
                tag = mt.group(0)
                sm = SRC_ATTR.search(tag)
                if not sm:
                    return tag
                src = sm.group(1)
                if src.startswith(("http://", "https://", "data:", "//")):
                    return tag
                fp = (srcdir / src).resolve()
                if not fp.exists():
                    fp = (srcdir / os.path.basename(src)).resolve()
                if not fp.exists():
                    return tag
                cnt["n"] += 1
                dest = destdir / ("html-%02d%s" % (cnt["n"], fp.suffix.lower() or ".png"))
                dest = save_pic(fp, dest)
                alt = (ALT_ATTR.search(tag).group(1) if ALT_ATTR.search(tag) else "") or "插图"
                return "![%s](/images/course/%s/%s/%s)" % (alt, slug, str(seq).zfill(3), dest.name)

            new = IMG_TAG.sub(repl_tag, new)
            changed_img += 1

        # ---- remote images ------------------------------------------------
        urls = sorted(set(u for u in REMOTE.findall(new) if "cdn.nlark.com" in u))
        for u in urls:
            try:
                req = urllib.request.Request(u, headers={"User-Agent": "Mozilla/5.0"})
                data = urllib.request.urlopen(req, timeout=30).read()
                ext = ".svg" if ".svg" in u.lower() or data.lstrip().startswith(b"<svg") or b"<svg" in data[:200] else ".png"
                name = "remote-%s%s" % (hashlib.md5(u.encode()).hexdigest()[:10], ext)
                dest = IMGROOT / slug / str(seq).zfill(3) / name
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_bytes(data)
                new = new.replace(u, "/images/course/%s/%s/%s" % (slug, str(seq).zfill(3), name))
                n_remote += 1
                print("downloaded", len(data), name)
            except Exception as e:
                print("fail download", u[:90], e)

        if new != body:
            p.write_text(fm + "\n" + new, encoding="utf-8", newline="\n")

    print("html-img posts", changed_img, "remote downloaded", n_remote)


if __name__ == "__main__":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
    main()
