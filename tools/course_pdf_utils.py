#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""PDF page -> Markdown helpers used by import_course_materials.py.

Heuristics tuned for the course handouts / slides in source/_posts:
  * text layer exists -> headings from font size, code blocks from line numbers,
    bullet glyphs normalised, large figures cropped out as images;
  * no text layer (scanned pages) -> render the page as a JPEG and embed it.
"""
import io
import re
import unicodedata

BULLETS = "●•·▪◦◆■□▶►♦"


def fix_cjk(s):
    """PDF text layers often use Kangxi radicals (U+2F00 block) instead of the
    normal CJK ideographs. Convert only those (NFKC everywhere would also turn
    full-width Chinese punctuation into ASCII)."""
    out = []
    for ch in s:
        o = ord(ch)
        if 0x2E80 <= o <= 0x2FDF or 0xF900 <= o <= 0xFAFF:
            n = unicodedata.normalize("NFKC", ch)
            out.append(n if len(n) == 1 else ch)
        else:
            out.append(ch)
    return "".join(out)


PAGE_NUM_RE = re.compile(r"^[\s\-–—]*\d{1,3}[\s\-–—]*$|^\s*\d{1,3}\s*/\s*\d{1,3}\s*$")


def _median(vals):
    vals = sorted(vals)
    if not vals:
        return 0
    return vals[len(vals) // 2]


def line_info(line):
    """Return (text, size) for a pdfplumber text-line dict."""
    chars = line.get("chars") or []
    sizes = [c.get("size", 0) or 0 for c in chars]
    return (line.get("text", "") or "").strip(), (_median(sizes) if sizes else 0)


def detect_body_size(pdf):
    """Most common font size in the document (weighted by char count)."""
    hist = {}
    for page in pdf.pages[:40]:
        for c in page.chars:
            sz = round(c.get("size", 0) or 0, 1)
            hist[sz] = hist.get(sz, 0) + 1
    if not hist:
        return 11.0
    return max(hist.items(), key=lambda kv: kv[1])[0]


def line_to_heading_level(text, size, body_size):
    if not text or len(text) > 60:
        return 0
    ratio = size / body_size if body_size else 1
    if ratio >= 2.4:
        return 2
    if ratio >= 1.55:
        return 3
    if ratio >= 1.28 and len(text) <= 30 and not text.endswith(("。", "；", ";", ".")):
        return 4
    return 0


def _looks_like_code(text):
    """Heuristic: does a short piece of text look like source code?"""
    pats = (r"#include", r"\busing\s+namespace\b", r"\bcout\b", r"\bcin\b", r"\bprintf\b",
            r"\bscanf\b", r"\breturn\b", r"\bfor\s*\(", r"\bwhile\s*\(", r"\bif\s*\(",
            r"\bint\s+\w", r"\bvoid\s+\w", r"\bstruct\s+\w", r"\bclass\s+\w", r"\{\s*$",
            r";\s*$", r"\bend\s*$", r"->", r"[{}]")
    return any(re.search(p, text) for p in pats)


def page_to_markdown(page, page_no, body_size, image_writer):
    """Convert one page. `image_writer(pil_image) -> markdown_url` is called for
    every image that should be embedded.  Returns markdown string."""
    lines = []
    for ln in page.extract_text_lines(strip=True, return_chars=True):
        text, size = line_info(ln)
        if not text:
            continue
        lines.append((text, size, ln.get("top", 0)))

    if not lines:
        return ""

    # ---- split code blocks: consecutive numbered lines -------------------
    def is_numbered(t):
        return bool(re.match(r"^\s*\d{1,3}\s+\S", t)) and not re.match(r"^\s*\d{1,3}[.、．)]\s*", t)

    i = 0
    pieces = []  # ("code", [lines]) or ("text", [t, size])
    while i < len(lines):
        j = i
        while j < len(lines) and is_numbered(lines[j][0]):
            j += 1
        if j - i >= 3:
            arr = [re.sub(r"^\s*\d{1,3}\s+", "", lines[k][0], count=1) for k in range(i, j)]
            pieces.append(["code", arr])
            i = j
            continue
        pieces.append(["text", [lines[i][0], lines[i][1]]])
        i += 1

    # bullet glyphs are often extracted as a separate line *after* the text
    def is_bullet_line(t):
        ts = t.strip()
        return bool(ts) and all(c in BULLETS for c in ts)

    for idx, item in enumerate(pieces):
        if item[0] == "text" and is_bullet_line(item[1][0]):
            item[0], item[1] = "skip", item[1]
            for k in range(idx - 1, -1, -1):
                if pieces[k][0] == "text":
                    tt = pieces[k][1][0].lstrip()
                    if tt[:2] not in ("- ", "* ", "• "):
                        pieces[k][1][0] = "- " + tt
                    break

    # ---- render pieces ----------------------------------------------------
    res = []
    for kind, val in pieces:
        if kind == "skip":
            continue
        if kind == "code":
            code = "\n".join(val)
            lang = "cpp" if _looks_like_code(code) else "text"
            res.append("```" + lang + "\n" + code + "\n```")
            continue
        t, sz = val[0], val[1]
        tn = fix_cjk(t).strip()
        if not tn:
            continue
        if PAGE_NUM_RE.match(tn):
            continue
        if re.match(r"^\d{1,3}\s*/\s*\d{1,3}$", tn):
            continue
        if all(c in BULLETS for c in tn):
            continue
        head = line_to_heading_level(tn, sz, body_size)
        if head:
            res.append("#" * head + " " + tn.lstrip("# ").strip())
        else:
            if tn[0] in BULLETS:
                tn = "- " + tn[1:].strip()
            res.append(tn)

    # ---- figures -----------------------------------------------------------
    imgs_md = []
    pw, ph = (page.width or 1), (page.height or 1)
    for im in page.images:
        try:
            x0, top, x1, bottom = im["x0"], im["top"], im["x1"], im["bottom"]
        except Exception:
            continue
        w, h = (x1 - x0), (bottom - top)
        if w <= 0 or h <= 0:
            continue
        if w < 36 or h < 36:
            continue
        if (w * h) / (pw * ph) < 0.045:
            continue
        try:
            cropped = page.crop((max(0, x0), max(0, top), min(pw, x1), min(ph, bottom)), strict=False)
            pil = cropped.to_image(resolution=130).original.convert("RGB")
            url = image_writer(pil)
            if url:
                imgs_md.append("![讲义插图](%s)" % url)
        except Exception:
            continue

    parts = []
    if res:
        parts.append("\n\n".join(res))
    if imgs_md:
        parts.append("\n\n".join(imgs_md))
    return "\n\n".join([p for p in parts if p.strip()])


def render_page_jpeg(page, resolution=120):
    pil = page.to_image(resolution=resolution).original.convert("RGB")
    return pil
