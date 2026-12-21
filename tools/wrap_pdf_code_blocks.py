# -*- coding: utf-8 -*-
"""Wrap code-looking paragraphs of PDF-derived posts in fenced code blocks.

Without fences Markdown treats `<iostream>` / `cout << ...` as HTML and the
text disappears in the browser.  Chinese trailing comments are allowed.
The first version of this pass could produce one-line fences; this version
also unwraps those (round-trip) and re-classifies everything in one go.
"""
import io
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
POSTS = ROOT / "source" / "_posts" / "course"
MANIFEST = ROOT / ".dsh-tmp" / "course_import_manifest.json"
FM = re.compile(r"\A(---\s*\n.*?\n---\s*\n)", re.S)

CJK = re.compile(r"[\u4e00-\u9fff]")
START_RE = re.compile(
    r"^(#\s*include|#define|using\s+namespace|typedef\b|"
    r"(int|long|short|double|float|char|bool|string|auto|void|const|static|struct|class|unsigned)\b|"
    r"(if|else|for|while|do\s*\{?|switch|case|break|continue|return|cout|cin|printf|scanf)\b)"
)
CALL_RE = re.compile(r"^[A-Za-z_][\w:<>]*\s*\(.*\)\s*[;{]?\s*$")


def looks_like_code_old(s):
    """the overly strict first-pass classifier (for un-wrapping)."""
    s = s.strip()
    if not s or CJK.search(s):
        return False
    if s in ("{", "}", "};", ")"):
        return True
    if START_RE.match(s):
        return True
    if s.startswith(("//", "/*", "*")):
        return True
    if CALL_RE.match(s):
        return True
    if s.endswith((";", "{", "}")) and ("=" in s or "<<" in s or ">>" in s or "(" in s or "[" in s):
        return True
    if "<<" in s or ">>" in s:
        return True
    return False


def looks_like_code(s):
    s = s.strip()
    if not s:
        return False
    if s in ("{", "}", "};", ")"):
        return True
    if START_RE.match(s):
        return True
    if s.startswith(("//", "/*", "*")):
        return True
    code = s.split("//")[0].strip()
    if not code or CJK.search(code):
        return False
    if CALL_RE.match(code):
        return True
    if "<<" in code or ">>" in code:
        return True
    if code.endswith((";", "{", "}")) and ("=" in code or "(" in code or "[" in code or "+" in code
                                             or "-" in code or "*" in code or "/" in code):
        return True
    return False


def split_blocks(body):
    lines = body.splitlines()
    blocks, cur, i, n = [], [], 0, len(lines)
    while i < n:
        line = lines[i]
        if line.strip().startswith("```"):
            if cur:
                blocks.append("\n".join(cur).strip("\n")); cur = []
            fence = [line]; i += 1
            while i < n:
                fence.append(lines[i])
                if lines[i].strip().startswith("```"):
                    i += 1
                    break
                i += 1
            blocks.append("\n".join(fence))
            continue
        if not line.strip():
            if cur:
                blocks.append("\n".join(cur).strip("\n")); cur = []
            i += 1
            continue
        cur.append(line); i += 1
    if cur:
        blocks.append("\n".join(cur).strip("\n"))
    return blocks


def transform(body):
    blocks = split_blocks(body)
    # step 1: unwrap fences that the first-pass script created
    norm = []
    for b in blocks:
        if b.startswith("```"):
            lines = b.split("\n")
            inner = lines[1:-1] if lines[-1].strip().startswith("```") else lines[1:]
            if inner and all(looks_like_code_old(x) for x in inner):
                norm.extend(inner)   # plain lines again
                continue
            norm.append(b)
        else:
            norm.append(b)

    out, code_buf = [], []

    def flush_code():
        if code_buf:
            out.append("```cpp\n" + "\n".join(code_buf) + "\n```")
            code_buf.clear()

    for b in norm:
        if b.startswith("```"):
            flush_code(); out.append(b); continue
        lines = b.split("\n")
        if all(looks_like_code(x) for x in lines):
            code_buf.extend(lines)
            continue
        # mixed paragraph: keep, but peel off pure code lines at start/end
        flush_code()
        out.append(b)
    flush_code()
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
        nb = transform(body.strip("\n"))
        if nb != body:
            p.write_text(fm + "\n" + nb, encoding="utf-8", newline="\n")
            changed += 1
    print("processed", changed, "pdf posts")


if __name__ == "__main__":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
    main()
