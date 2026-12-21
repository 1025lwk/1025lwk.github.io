# -*- coding: utf-8 -*-
"""Merge hard-wrapped lines of PDF-derived posts into proper paragraphs.

pdfplumber returns one entry per visual line (PDF wraps at ~40 CJK characters),
which otherwise leaves every line as its own paragraph.  This pass only touches
posts that came from PDFs (kind == "pdf" in the import manifest) and leaves
headings, lists, code fences, blockquotes and images untouched.
"""
import io
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
POSTS = ROOT / "source" / "_posts" / "course"
MANIFEST = ROOT / ".dsh-tmp" / "course_import_manifest.json"

FM_RE = re.compile(r"\A(---\s*\n.*?\n---\s*\n)", re.S)
FOOTER_RE = re.compile(r"\d{1,3}\s*/\s*\d{1,3}\s*$")


def join(a, b):
    if not a:
        return b
    if re.search(r"[A-Za-z0-9,.;:\)\]\}%]$", a) and re.match(r"[A-Za-z0-9\(\[\{\"'`]", b):
        return a + " " + b
    return a + b


def process_body(body):
    lines = body.splitlines()
    out = []
    buf = []
    in_fence = False

    def flush():
        if buf:
            s = ""
            for x in buf:
                s = join(s, x.strip())
            out.append(s)
            buf.clear()

    for raw in lines:
        line = raw.rstrip()
        st = line.strip()
        if in_fence:
            out.append(line)
            if st.startswith("```"):
                in_fence = False
            continue
        if st.startswith("```"):
            flush()
            in_fence = not in_fence
            out.append(line)
            continue
        if not st:
            flush()
            continue
        if st.startswith("{%") or st.startswith("{{"):
            flush()
            out.append(line)
            continue
        if st.startswith("#") or st.startswith(">") or st.startswith("![") or st.startswith("|") or st.startswith("---"):
            flush()
            out.append(line)
            continue
        if st.startswith("- ") or st.startswith("* "):
            flush()
            buf.append(st)
            continue
        if re.match(r"^\d+\.\s", st):
            flush()
            buf.append(st)
            continue
        # footer like "2025-1025xp 3 / 15"
        if len(st) < 48 and FOOTER_RE.search(st) and "/" in st and re.search(r"\s\d+\s*/\s*\d+\s*$", st):
            flush()
            continue
        if st in ("-", "—", "–"):
            flush()
            continue
        buf.append(st)
    flush()
    return "\n".join(out)


def main():
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    pdf_keys = {(x["slug"], x["seq"]) for x in manifest["summary"] if x["kind"] == "pdf"}
    changed = 0
    for p in POSTS.rglob("*.md"):
        slug = p.parent.name
        try:
            seq = int(p.stem)
        except ValueError:
            continue
        if (slug, seq) not in pdf_keys:
            continue
        text = p.read_text(encoding="utf-8")
        m = FM_RE.match(text)
        if not m:
            continue
        fm, body = m.group(1), text[m.end():]
        new_body = process_body(body)
        # process_body emits blocks separated by single newlines; restore the
        # blank lines so Markdown actually sees separate paragraphs/blocks
        try:
            from fix_merged_blanklines import split_blocks
            new_body = split_blocks(new_body.strip("\n"))
        except Exception:
            pass
        if new_body != body:
            p.write_text(fm + new_body + "\n", encoding="utf-8", newline="\n")
            changed += 1
    print("processed", changed, "pdf posts")


if __name__ == "__main__":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
    main()
