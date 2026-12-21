# -*- coding: utf-8 -*-
"""Apply the RapidOCR results to the 66 page-image posts.

Reads .dsh-tmp/ocr_output/<slug>_<seq>.json (written by ocr_course_pages.py),
rebuilds a readable Markdown body (headings / bullets / paragraphs) and
replaces the old image-only body.  Posts that have a hand-transcribed file in
tools/manual_markdown/ use that instead (proper LaTeX formulas).
"""
import io
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
COURSE = ROOT / "source" / "_posts" / "course"
OCR = ROOT / ".dsh-tmp" / "ocr_output"
MANUAL = ROOT / "tools" / "manual_markdown"
FM = re.compile(r"\A(---\n.*?\n---\n)", re.S)

BULLET_CHARS = "·•●▪◦"
CN_NUM = "一二三四五六七八九十"


def heading_level(t):
    t = t.strip()
    if re.match(r"^[%s]{1,3}[、，,．.]" % CN_NUM, t) and len(t) <= 42:
        return 2
    if re.match(r"^（[%s]{1,3}）" % CN_NUM, t) and len(t) <= 42:
        return 2
    if re.match(r"^\d{1,2}[、．.]\s*\S", t) and len(t) <= 32 and not t.endswith(("。", "；", ";", "：", ":")):
        return 3
    if re.match(r"^[（(]\d{1,2}[)）]" , t) and len(t) <= 32 and not t.endswith(("。", "；", ";", "：", ":")):
        return 3
    return 0


def norm_line(t):
    t = t.strip().replace("\u00a0", " ")
    # OCR often puts stray spaces between CJK chars
    t = re.sub(r"(?<=[\u4e00-\u9fff]) +(?=[\u4e00-\u9fff])", "", t)
    return t


def build_markdown(pages):
    blocks = []
    cur = None  # plain paragraph or bullet text
    in_bullet = False

    def flush():
        nonlocal cur, in_bullet
        if cur is not None and cur.strip():
            blocks.append(cur.strip())
        cur = None
        in_bullet = False

    for pg in pages:
        items = sorted(pg["items"], key=lambda it: (round(it["y0"] / 8), it["x0"]))
        for it in items:
            t = norm_line(it.get("text", ""))
            if not t:
                continue
            # skip pure page numbers
            if re.fullmatch(r"[-–—\s]*\d{1,3}[-–—\s]*", t):
                continue
            h = heading_level(t)
            if h:
                flush()
                blocks.append("#" * h + " " + t.strip("# ").strip())
                continue
            if t[0] in BULLET_CHARS:
                flush()
                cur = "- " + t[1:].strip()
                in_bullet = True
                continue
            if cur is None:
                cur = t
            elif in_bullet:
                # 列表项换行的续行，仍属于同一个列表项
                cur = cur + t
            elif re.search(r"[。！？：:；;]$", cur) or len(cur) > 200:
                flush()
                cur = t
            else:
                prev = cur
                cur = prev + ("" if not (re.search(r"[A-Za-z0-9]$", prev) and re.match(r"[A-Za-z0-9]", t)) else " ") + t
    flush()
    return "\n\n".join(blocks)


def dedupe_headings(md):
    """书页开头的目录会把同一标题列两遍：只保留最后一次出现（真正的小节）。"""
    from collections import Counter
    blocks = md.split("\n\n")
    cnt = Counter(b for b in blocks if b.startswith("#"))
    seen = Counter()
    out = []
    for b in blocks:
        if b.startswith("#") and cnt[b] > 1:
            seen[b] += 1
            if seen[b] < cnt[b]:
                continue
        out.append(b)
    return "\n\n".join(out)


def main():
    files = sorted(OCR.glob("*.json"))
    print("ocr files", len(files))
    done = 0
    for f in files:
        m = re.match(r"(.+)_(\d{3})\.json$", f.name)
        if not m:
            continue
        slug, seq = m.group(1), int(m.group(2))
        pages = json.loads(f.read_text(encoding="utf-8"))
        md = COURSE / slug / ("%03d.md" % seq)

        manual = MANUAL / ("%s-%03d.md" % (slug, seq))
        if manual.exists():
            body = manual.read_text(encoding="utf-8").strip()
            note = "> 说明：原文为扫描版 PDF，本文已按原内容重新排版并用 `$...$` 的 LaTeX 公式重写。"
        else:
            body = dedupe_headings(build_markdown(pages))
            note = "> 说明：原文为扫描版 PDF，以下内容由 OCR 识别后整理为 Markdown（公式处可能有识别误差，可对照原图）。"

        t = md.read_text(encoding="utf-8")
        mm = FM.match(t)
        if not mm:
            print("no fm", md); continue
        fm = mm.group(1)
        md.write_text(fm + "\n" + note + "\n\n" + body.rstrip() + "\n", encoding="utf-8", newline="\n")
        done += 1

    print("updated posts", done)


if __name__ == "__main__":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
    main()
