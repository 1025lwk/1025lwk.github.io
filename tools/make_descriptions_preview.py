# -*- coding: utf-8 -*-
"""Generate candidate descriptions (≤2 sentences) from headings + intro text."""
import io, json, os, random, re, sys
from pathlib import Path

ROOT = Path(r"C:\Users\Administrator\blog")
POSTS = ROOT / "source" / "_posts"


def clean_heading(h):
    h = h.strip()
    h = re.sub(r"^#+\s*", "", h)
    h = h.replace("**", "").replace("`", "").replace("*", "")
    h = re.sub(r"^[（(]?[0-9一二三四五六七八九十]+[)）、.．:：]\s*", "", h)
    h = h.replace("？", "").replace("?", "")
    h = re.sub(r"^什么是\s*", "", h)
    h = re.split(r"—+", h)[0].strip()
    h = re.sub(r"^(了解|理解|掌握|知道|熟悉|学会)", "", h).strip()
    h = re.sub(r"\s+", " ", h).strip(" ：:。")
    return h


GENERIC = ("目录", "前言", "总结", "小结", "练习", "习题", "本节概要", "参考资料", "本文", "附录", "后记", "序言", "导读", "回顾")


def candidate(path):
    t = path.read_text(encoding="utf-8")
    m = re.match(r"\A---\n.*?\n---\n", t, re.S)
    fm = m.group(0) if m else ""
    body = t[m.end():] if m else t
    title = (re.search(r'^title:\s*"?([^"\n]+)', fm, re.M) or [None, path.stem])[1]
    hs = []
    for line in body.split("\n"):
        mm = re.match(r"^##\s+(.*)$", line)
        if mm:
            h = clean_heading(mm.group(1))
            if not h or len(h) < 2 or any(g in h for g in GENERIC):
                continue
            if h in title or title in h:
                continue
            if h in hs:
                continue
            hs.append(h)
    topics = hs[:3]
    if len(topics) >= 1:
        topics = [x if len(x) <= 22 else x[:22].rstrip() + "…" for x in topics]
        s = "本文讲解" + "、".join(topics) + ("等知识。" if len(hs) >= 3 else "。")
        return s
    return None


def main():
    random.seed(8)
    files = sorted(POSTS.rglob("*.md"))
    lessons = [p for p in files if p.stat().st_size > 5000]
    for p in random.sample(lessons, 20):
        print("■", p.stem[:46], "\n   ", candidate(p))
    print("none:", sum(1 for p in lessons if not candidate(p)))


if __name__ == "__main__":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
    main()
