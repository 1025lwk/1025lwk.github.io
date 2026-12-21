# -*- coding: utf-8 -*-
"""After merge_pdf_paragraphs the blocks were joined with single newlines,
which made Markdown treat the whole post as one paragraph.  This pass puts
blank lines back between blocks (keeps code fences and tight lists intact)."""
import io
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
POSTS = ROOT / "source" / "_posts" / "course"
MANIFEST = ROOT / ".dsh-tmp" / "course_import_manifest.json"
FM = re.compile(r"\A(---\s*\n.*?\n---\s*\n)", re.S)
LIST_RE = re.compile(r"^(?:[-*+] |\d+\.\s|>)")


def split_blocks(body):
    lines = body.splitlines()
    blocks = []
    i = 0
    n = len(lines)
    while i < n:
        line = lines[i]
        st = line.strip()
        if not st:
            i += 1
            continue
        if st.startswith("```"):
            fence = [line]
            i += 1
            while i < n:
                fence.append(lines[i])
                if lines[i].strip().startswith("```"):
                    i += 1
                    break
                i += 1
            blocks.append("\n".join(fence))
            continue
        blocks.append(line)
        i += 1
    # merge consecutive list-ish blocks back into one tight block
    out = []
    for b in blocks:
        if out and LIST_RE.match(b.strip()) and LIST_RE.match(out[-1].strip()) \
                and not out[-1].lstrip().startswith("```"):
            out[-1] = out[-1] + "\n" + b
        else:
            out.append(b)
    return "\n\n".join(out) + "\n"


def main():
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    keys = {(x["slug"], x["seq"]) for x in manifest["summary"] if x["kind"] == "pdf"}
    changed = 0
    for p in POSTS.rglob("*.md"):
        try:
            seq = int(p.stem)
        except ValueError:
            continue
        if (p.parent.name, seq) not in keys:
            continue
        t = p.read_text(encoding="utf-8")
        m = FM.match(t)
        if not m:
            continue
        fm, body = m.group(1), t[m.end():]
        nb = split_blocks(body.strip("\n"))
        if nb != body:
            p.write_text(fm + "\n" + nb, encoding="utf-8", newline="\n")
            changed += 1
    print("fixed", changed, "pdf posts")


if __name__ == "__main__":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
    main()
