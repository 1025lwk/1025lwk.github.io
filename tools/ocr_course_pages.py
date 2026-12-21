# -*- coding: utf-8 -*-
"""OCR the 66 page-image posts (460 pages) with RapidOCR.

Writes one json per post: list of pages -> list of OCR lines with geometry.
"""
import glob
import io
import json
import os
import sys
from multiprocessing import Pool

ROOT = r"C:\Users\Administrator\blog"
COURSE = os.path.join(ROOT, "source", "_posts", "course")
OUT = os.path.join(ROOT, ".dsh-tmp", "ocr_output")
os.makedirs(OUT, exist_ok=True)

_ocr = None


def init_worker():
    global _ocr
    from rapidocr_onnxruntime import RapidOCR
    _ocr = RapidOCR()


def ocr_one(args):
    slug, seq, page, path = args
    try:
        res, _ = _ocr(path)
        items = []
        for r in res or []:
            box, text, score = r[0], r[1], r[2]
            xs = [float(p[0]) for p in box]
            ys = [float(p[1]) for p in box]
            items.append({"text": text, "score": float(score),
                          "x0": min(xs), "y0": min(ys), "x1": max(xs), "y1": max(ys)})
        items.sort(key=lambda it: (round(it["y0"] / 6), it["x0"]))
        return (slug, seq, page, items, None)
    except Exception as e:  # noqa
        return (slug, seq, page, [], repr(e))


def main():
    jobs = []
    for md in glob.glob(os.path.join(COURSE, "**", "*.md"), recursive=True):
        try:
            seq = int(os.path.basename(md)[:-3])
        except ValueError:
            continue
        slug = os.path.basename(os.path.dirname(md))
        imgdir = os.path.join(ROOT, "source", "images", "course", slug, str(seq).zfill(3))
        pages = sorted(glob.glob(os.path.join(imgdir, "page-*.jpg")))
        for i, p in enumerate(pages, 1):
            jobs.append((slug, seq, i, p))
    print("pages", len(jobs))

    from collections import defaultdict
    results = defaultdict(list)
    with Pool(processes=8, initializer=init_worker) as pool:
        for k, (slug, seq, page, items, err) in enumerate(pool.imap_unordered(ocr_one, jobs)):
            if err:
                print("ERR", slug, seq, page, err)
            results[(slug, seq)].append((page, items))
            if k % 20 == 0:
                print("done", k, flush=True)

    for (slug, seq), pages in results.items():
        pages.sort()
        out = os.path.join(OUT, "%s_%03d.json" % (slug, seq))
        with open(out, "w", encoding="utf-8") as fh:
            json.dump([{"page": p, "items": items} for p, items in pages], fh, ensure_ascii=False)
    print("wrote", len(results))


if __name__ == "__main__":
    main()
