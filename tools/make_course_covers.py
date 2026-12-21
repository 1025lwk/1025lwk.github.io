# -*- coding: utf-8 -*-
"""Generate a title-based cover for every course post and point `cover:` at it.

Design notes (round 5): the previous 1200x630 covers were cut off in the
listing cards (the card crops the image to roughly 1.19:1, and the article
header crops to a central band).  The new covers are 1000x1000 squares:
all important content (title) sits in the central 60% so it survives *both*
the card crop and the wide header crop.
"""
import io
import json
import re
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
COURSE = ROOT / "source" / "_posts" / "course"
OUT = ROOT / "source" / "images" / "covers"
MANIFEST = ROOT / "tools" / "course_import_manifest.json"

W = H = 1000
FONT_BOLD = r"C:\Windows\Fonts\msyhbd.ttc"
FONT_REG = r"C:\Windows\Fonts\msyh.ttc"

PALETTES = {
    "语法入门": ("#12275e", "#2563eb", "#60a5fa"),
    "算法与数据结构": ("#2b1055", "#6d28d9", "#a78bfa"),
    "CSP-J/S 备考": ("#6b1d0f", "#c2410c", "#fb923c"),
    "GESP 备考": ("#064e3b", "#047857", "#34d399"),
    "蓝桥杯与白名单赛事": ("#0c4a6e", "#0369a1", "#38bdf8"),
    "学习路线": ("#500724", "#be185d", "#f472b6"),
    "游戏开发": ("#1e1b4b", "#4338ca", "#818cf8"),
    "深度学习": ("#3b0764", "#9333ea", "#d8b4fe"),
}


def hex2rgb(h):
    h = h.lstrip("#")
    return tuple(int(h[i:i + 2], 16) for i in (0, 2, 4))


def make_bg(c1, c2):
    c1, c2 = hex2rgb(c1), hex2rgb(c2)
    img = Image.new("RGB", (W, H))
    px = img.load()
    for y in range(H):
        t = y / (H - 1)
        row = tuple(int(c1[i] + (c2[i] - c1[i]) * t) for i in range(3))
        for x in range(W):
            px[x, y] = row
    return img


def wrap_text(draw, text, font, max_width):
    lines, cur = [], ""
    for ch in text:
        if draw.textlength(cur + ch, font=font) <= max_width:
            cur += ch
        else:
            if cur:
                lines.append(cur)
            cur = ch
    if cur:
        lines.append(cur)
    return lines


def make_cover(title, series, top, sub):
    c1, c2, accent = PALETTES.get(top, ("#1f2937", "#374151", "#9ca3af"))
    a = hex2rgb(accent)
    img = make_bg(c1, c2).convert("RGBA")
    overlay = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(overlay)
    # decorative translucent circles (kept near the corners so the centre stays clean)
    d.ellipse((W - 330, -170, W + 170, 330), fill=a + (46,))
    d.ellipse((-170, H - 330, 170, H + 170), fill=a + (40,))
    d.ellipse((W - 120, H - 120, W + 60, H + 60), fill=a + (34,))
    img = Image.alpha_composite(img, overlay)
    d = ImageDraw.Draw(img)

    fbrand = ImageFont.truetype(FONT_REG, 26)
    d.text((62, 96), "1025's Blog  ·  " + series, font=fbrand, fill=(255, 255, 255, 200))

    maxw = int(W * 0.82)
    for size in (78, 70, 62, 56, 50, 44, 38, 34):
        ft = ImageFont.truetype(FONT_BOLD, size)
        lines = wrap_text(d, title, ft, maxw)
        if len(lines) <= 2:
            break
    line_h = int(size * 1.3)
    total_h = line_h * len(lines)
    y = (H - total_h) // 2 - 10
    for ln in lines:
        tw = d.textlength(ln, font=ft)
        x = (W - tw) // 2
        d.text((x + 2, y + 4), ln, font=ft, fill=(0, 0, 0, 80))
        d.text((x, y), ln, font=ft, fill=(255, 255, 255, 255))
        y += line_h

    # underline accent in the centre zone
    d.rounded_rectangle((W // 2 - 46, (H + total_h) // 2 + 2, W // 2 + 46, (H + total_h) // 2 + 8),
                        radius=3, fill=a + (235,))

    if sub:
        fsub = ImageFont.truetype(FONT_REG, 26)
        tw = d.textlength(sub, font=fsub)
        d.text(((W - tw) // 2, H - 88), sub, font=fsub, fill=(255, 255, 255, 190))

    return img.convert("RGB")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    n = 0
    for x in manifest["summary"]:
        cats = x["cats"]
        top = cats[0] if cats else "学习资料"
        sub = cats[1] if len(cats) > 1 else ""
        img = make_cover(x["title"], top, top, sub)
        name = "%s-%03d.jpg" % (x["slug"], x["seq"])
        img.save(OUT / name, "JPEG", quality=80, optimize=True, progressive=True)
        x["cover"] = "/images/covers/" + name
        n += 1
    MANIFEST.write_text(json.dumps(manifest, ensure_ascii=False, indent=1), encoding="utf-8")
    total = sum(p.stat().st_size for p in OUT.glob("*.jpg"))
    print("covers", n, "total MB", round(total / 1048576, 1))


if __name__ == "__main__":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
    main()
