# -*- coding: utf-8 -*-
"""Restore the "mixed" PDF posts.

The OCR pass in round 4 (apply_ocr_markdown.py) replaced the *whole* body of
every post that contained at least one page image — including text pages of
mixed text+scan PDFs.  These 16 posts lost their (text-layer) content.
This script converts them again from the original PDF: text pages with
pdfplumber, image-only pages with RapidOCR.
"""
import io
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import pdfplumber
import course_pdf_utils as U
from apply_ocr_markdown import build_markdown, dedupe_headings
from merge_pdf_paragraphs import process_body
from fix_merged_blanklines import split_blocks
from wrap_pdf_code_blocks import transform as wrap_code

POSTS = ROOT / "source" / "_posts"
COURSE = POSTS / "course"
IMG = ROOT / "source" / "images" / "course"
MANIFEST = ROOT / "tools" / "course_import_manifest.json"
FM = re.compile(r"\A(---\n.*?\n---\n)", re.S)

MIXED = [
    ("cpp-basic", 23), ("cpp-math", 8), ("cpp-math", 25), ("cpp-math", 47),
    ("cpp-math", 50), ("cpp-math", 53), ("cpp-math", 54), ("cpp-math", 56),
    ("cpp-roadmap", 3), ("csp-j-prelim-training", 9), ("csp-j-prelim-training", 11),
    ("gesp-1-6-solutions", 15), ("gesp-1-6-solutions", 20), ("gesp-1-6-solutions", 22),
    ("gesp-1-8-objective", 38), ("gesp-past-papers", 52),
]


def main():
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    by = {(x["slug"], x["seq"]): x for x in manifest["summary"]}
    ocr = None
    for slug, seq in MIXED:
        info = by[(slug, seq)]
        src = POSTS / info["top"] / info["rel"]
        imgdir = IMG / slug / str(seq).zfill(3)
        imgdir.mkdir(parents=True, exist_ok=True)
        parts = []
        with pdfplumber.open(src) as pdf:
            body_size = U.detect_body_size(pdf)
            for i, page in enumerate(pdf.pages):
                pno = i + 1
                nchars = len(page.chars)
                if nchars > 30:
                    n = {"k": 0}

                    def writer(pil):
                        n["k"] += 1
                        name = "p%02d-%d.jpg" % (pno, n["k"])
                        pil.save(imgdir / name, "JPEG", quality=80, optimize=True)
                        return "/images/course/%s/%s/%s" % (slug, str(seq).zfill(3), name)

                    try:
                        txt = U.page_to_markdown(page, pno, body_size, writer)
                    except Exception as e:
                        print("page err", slug, seq, pno, e)
                        txt = ""
                    parts.append(txt)
                else:
                    if ocr is None:
                        from rapidocr_onnxruntime import RapidOCR
                        ocr = RapidOCR()
                    pil = U.render_page_jpeg(page, 200)
                    import numpy as np
                    res, _ = ocr(np.array(pil)[:, :, ::-1].copy())
                    items = []
                    for r in res or []:
                        box, text, score = r[0], r[1], r[2]
                        xs = [float(p[0]) for p in box]; ys = [float(p[1]) for p in box]
                        items.append({"text": text, "score": float(score),
                                      "x0": min(xs), "y0": min(ys), "x1": max(xs), "y1": max(ys)})
                    items.sort(key=lambda it: (round(it["y0"] / 8), it["x0"]))
                    parts.append(build_markdown([{"items": items}]))
        body = "\n\n".join(p for p in parts if p and p.strip())
        # the same cleanup chain the first import used
        body = transform_body(body)
        body = dedupe_headings(body)
        body = body.replace("{{", "{\u200b{").replace("{%", "{\u200b%").replace("{#", "{\u200b#")
        md = COURSE / slug / ("%03d.md" % seq)
        t = md.read_text(encoding="utf-8")
        m = FM.match(t)
        fm = m.group(1) if m else ""
        note = "> 本文由《%s》的课件 PDF 转换而来。" % info["rel"]
        md.write_text(fm + "\n" + note + "\n\n" + body.strip() + "\n", encoding="utf-8", newline="\n")
        print("restored", slug, seq, len(body), "chars")


def transform_body(body):
    b = process_body(body)
    b = split_blocks(b.strip("\n"))
    b = wrap_code(b.strip("\n"))
    return b


if __name__ == "__main__":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
    main()
