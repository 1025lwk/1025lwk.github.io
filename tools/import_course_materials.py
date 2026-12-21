# -*- coding: utf-8 -*-
"""Import the course folders in source/_posts into blog posts.

For every folder shown in the user's screenshot:
  * PDFs are converted to Markdown (text layer -> headings/bullets/code/figures;
    scanned pages or LaTeX-beamer style decks are embedded as page images);
  * existing Markdown is normalised (Marp slide decks, relative images);
  * posts are written to source/_posts/course/<slug>/<NNN>.md with
    categories = the folder hierarchy and a cover image like the old posts.

Run with the system Python 3.10 (it has pdfplumber / pypdfium2 / Pillow):

    python tools/import_course_materials.py
"""
import io
import json
import os
import re
import shutil
import sys
import unicodedata
from datetime import datetime, timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from course_fix_notes import FIX_NOTES  # noqa: E402
import course_pdf_utils as PDFU  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
POSTS = ROOT / "source" / "_posts"
OUT_DIR = POSTS / "course"
IMG_DIR = ROOT / "source" / "images" / "course"
MANIFEST = ROOT / ".dsh-tmp" / "course_import_manifest.json"

# (folder, slug, cover, tag)
FOLDERS = [
    ("C++基础语法", "cpp-basic", "/img/posts/cpp-syntax.jpg", "C++"),
    ("C++数学知识点大全", "cpp-math", "/img/posts/cpp-algorithm.jpg", "C++"),
    ("C++算法阶段知识大纲", "cpp-outline", "/img/posts/algorithms.jpg", "C++"),
    ("C++算法之路攻略", "cpp-roadmap", "/img/posts/algorithms.jpg", "C++"),
    ("CSP-J-S初赛知识点大全（md）", "csp-preliminary", "/img/posts/csp-j1.jpg", "CSP-J/S"),
    ("CSP-J-S复赛知识点大全（md）", "csp-semifinal", "/img/posts/csp-j1.jpg", "CSP-J/S"),
    ("CSP-J初赛训练+真题题解", "csp-j-prelim-training", "/img/posts/csp-j1.jpg", "CSP-J/S"),
    ("CSP-J复赛真题题解", "csp-j-solutions", "/img/posts/codeforces.jpg", "CSP-J/S"),
    ("CSP-S复赛真题题解", "csp-s-solutions", "/img/posts/codeforces.jpg", "CSP-J/S"),
    ("GESP1~2级客观题知识点大全", "gesp-1-2-objective", "/images/site/default-cover-1.jpg", "GESP"),
    ("GESP1~6级编程题真题解析", "gesp-1-6-solutions", "/images/site/default-cover-2.jpg", "GESP"),
    ("GESP1~6级编程题知识点大全", "gesp-1-6-knowledge", "/images/site/default-cover-1.jpg", "GESP"),
    ("GESP1~8级客观题知识点大全", "gesp-1-8-objective", "/images/site/default-cover-2.jpg", "GESP"),
    ("GESP往期真题", "gesp-past-papers", "/images/site/default-cover-1.jpg", "GESP"),
    ("蓝桥等级考前置知识", "lanqiao-preliminary", "/images/site/default-cover-2.jpg", "蓝桥"),
    ("全国青少年信息素养大赛（CIE）", "cie", "/images/site/default-cover-1.jpg", "信息素养"),
]

SKIP_PARTS = {"题库数据"}
IMAGE_MODE_HINTS = ("C++算法阶段知识大纲", "课件PDF")

MAX_PER_FOLDER = 1000


def natural_key(s):
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", s)]


FM_RE = re.compile(r"\A\ufeff?---\s*\n(.*?)\n---\s*\n", re.S)
HEADING_RE = re.compile(r"^(#{1,6})\s+(.*)$")


def demote_headings(body):
    out = []
    in_code = False
    for line in body.splitlines():
        if line.lstrip().startswith("```"):
            in_code = not in_code
            out.append(line)
            continue
        if not in_code:
            m = re.match(r"^(#{1,5})(\s+.*)$", line)
            if m:
                line = "#" + m.group(1) + m.group(2)
        out.append(line)
    return "\n".join(out)


def marp_to_markdown(body):
    slides = re.split(r"(?m)^---\s*$", body)
    kept = []
    last_title = None
    for slide in slides:
        lines = slide.strip("\n").splitlines()
        # drop leading blank lines
        while lines and not lines[0].strip():
            lines.pop(0)
        if not lines:
            continue
        if lines[0].startswith("# "):
            title = lines[0][2:].strip()
            if title == last_title:
                lines = lines[1:]
            else:
                last_title = title
        # remove html comments
        txt = "\n".join(lines)
        txt = re.sub(r"<!--.*?-->", "", txt, flags=re.S)
        if txt.strip():
            kept.append(txt.strip())
    return "\n\n".join(kept)


def clean_plain_md(body):
    body = re.sub(r"<!--.*?-->", "", body, flags=re.S)
    return body.strip()


def md_description(body):
    """First real sentence of a markdown body (no markdown syntax)."""
    for line in body.splitlines():
        t = line.strip()
        if not t or t.startswith(("#", "```", "|", ">", "![", "<", "-", "*", "---")):
            continue
        if re.match(r"^\d+[.、]", t) and len(t) < 4:
            continue
        t = re.sub(r"!\[[^\]]*\]\([^)]*\)", "", t)
        t = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", t)
        t = re.sub(r"[`*_>#]", "", t).strip()
        if len(t) >= 6:
            return t[:60] + ("…" if len(t) > 60 else "")
    return ""


def pdf_description(body):
    for line in body.splitlines():
        t = line.strip()
        if not t or t.startswith(("!", "#", "```", "|", "---", ">")):
            continue
        t = re.sub(r"[`*_]", "", t).strip()
        if len(t) >= 6:
            return t[:60] + ("…" if len(t) > 60 else "")
    return ""


def safe_name(name):
    name = name.replace("\\", "_").replace("/", "_").replace(":", "_")
    return name


class DocConverter:
    def __init__(self):
        self.stats = {"pdf": 0, "md": 0, "fixed": 0, "images": 0,
                      "bytes_images": 0, "missing_image_refs": [],
                      "pdf_image_mode_docs": []}
        self._img_seq = 0

    def _save_image(self, pil_img, img_root, name):
        img_root.mkdir(parents=True, exist_ok=True)
        dest = img_root / name
        pil_img.save(dest, "JPEG", quality=80, optimize=True)
        self.stats["images"] += 1
        self.stats["bytes_images"] += dest.stat().st_size
        return dest

    def convert_md(self, src_file, rel, slug, seq, titles, categories):
        text = src_file.read_text(encoding="utf-8", errors="replace")
        m = FM_RE.match(text)
        fm = m.group(1) if m else ""
        body = text[m.end():] if m else text
        is_marp = "marp: true" in fm
        if is_marp:
            body = marp_to_markdown(body)
        body = clean_plain_md(body)
        body = demote_headings(body)

        # ---- rewrite local images --------------------------------------
        img_out = IMG_DIR / slug / str(seq).zfill(3)
        doc_dir = src_file.parent
        counter = {"n": 0}

        def replace_ref(match):
            whole, alt, target = match.group(0), match.group(1), match.group(2).strip()
            if not target or target.startswith(("http://", "https://", "data:", "//")):
                return whole
            target_clean = target.split()[0].strip("<>")
            p = (doc_dir / target_clean).resolve()
            if not p.exists():
                # try same name in the doc folder only (basename)
                p2 = (doc_dir / os.path.basename(target_clean)).resolve()
                if p2.exists():
                    p = p2
                else:
                    self.stats["missing_image_refs"].append((rel, target))
                    return whole
            counter["n"] += 1
            ext = p.suffix.lower() or ".png"
            newname = "%02d-%s" % (counter["n"], safe_name(p.name))
            dest_dir = img_out
            dest_dir.mkdir(parents=True, exist_ok=True)
            dest = dest_dir / newname
            try:
                from PIL import Image as PILImage
                im = PILImage.open(p)
                dest = dest_dir / (Path(newname).stem + ".jpg")
                if im.mode != "RGB":
                    im = im.convert("RGB")
                if max(im.size) > 1600:
                    s = 1600 / max(im.size)
                    im = im.resize((int(im.width * s), int(im.height * s)), PILImage.LANCZOS)
                im.save(dest, "JPEG", quality=82, optimize=True)
                self.stats["bytes_images"] += dest.stat().st_size
                self.stats["images"] += 1
            except Exception:
                shutil.copy2(p, dest)
                self.stats["bytes_images"] += dest.stat().st_size
                self.stats["images"] += 1
            return "![%s](/images/course/%s/%s/%s)" % (alt, slug, str(seq).zfill(3), dest.name)

        body = re.sub(r"!\[([^\]]*)\]\(([^)\s]+)(?:\s+\"[^\"]*\")?\)", replace_ref, body)
        # html <img src="...">
        def html_img(match):
            return match.group(0)
        body = re.sub(r"<img[^>]+src=[\"']([^\"']+)[\"'][^>]*>", html_img, body)

        return body

    def convert_pdf(self, src_file, rel, slug, seq, top=""):
        import pdfplumber
        img_out = IMG_DIR / slug / str(seq).zfill(3)
        img_out.mkdir(parents=True, exist_ok=True)
        image_mode = (top == "C++算法阶段知识大纲" and "课件PDF" in rel)
        parts = []
        with pdfplumber.open(src_file) as pdf:
            body_size = PDFU.detect_body_size(pdf)
            npages = len(pdf.pages)
            if image_mode:
                self.stats["pdf_image_mode_docs"].append(str(rel))
            for i, page in enumerate(pdf.pages):
                pno = i + 1
                if image_mode:
                    pil = PDFU.render_page_jpeg(page, 125)
                    name = "page-%02d.jpg" % pno
                    self._save_image(pil, img_out, name)
                    parts.append("![第 %d 页](/images/course/%s/%s/%s)" % (pno, slug, str(seq).zfill(3), name))
                    continue

                def writer(pil):
                    self._img_seq += 1
                    name = "p%02d-%d.jpg" % (pno, self._img_seq)
                    self._save_image(pil, img_out, name)
                    return "/images/course/%s/%s/%s" % (slug, str(seq).zfill(3), name)

                try:
                    txt = PDFU.page_to_markdown(page, pno, body_size, writer)
                except Exception as e:  # fall back to page image
                    txt = ""
                if txt and txt.strip():
                    parts.append(txt)
                else:
                    pil = PDFU.render_page_jpeg(page, 120)
                    name = "page-%02d.jpg" % pno
                    self._save_image(pil, img_out, name)
                    parts.append("![第 %d 页](/images/course/%s/%s/%s)" % (pno, slug, str(seq).zfill(3), name))
        head = "> 本文由《%s》的课件 PDF 转换而来。" % rel
        if image_mode:
            head = ("> 本课件公式与版式较复杂，为保证可读性，以下按 **PDF 原页** 展示"
                    "（点击图片可放大查看）。")
        return head + "\n\n" + "\n\n".join(parts)

    def run(self, only=None):
        only = set(only or [])
        prev = {"summary": []}
        if only:
            for slug in only:
                for d in (OUT_DIR / slug, IMG_DIR / slug):
                    if d.exists():
                        shutil.rmtree(d)
            OUT_DIR.mkdir(parents=True, exist_ok=True)
            IMG_DIR.mkdir(parents=True, exist_ok=True)
            if MANIFEST.exists():
                prev = json.loads(MANIFEST.read_text(encoding="utf-8"))
        else:
            if OUT_DIR.exists():
                shutil.rmtree(OUT_DIR)
            if IMG_DIR.exists():
                shutil.rmtree(IMG_DIR)
            OUT_DIR.mkdir(parents=True)
            IMG_DIR.mkdir(parents=True)

        base_dt = datetime(2026, 12, 16, 8, 0, 0)
        idx = 0
        summary = []
        for top, slug, cover, tag in FOLDERS:
            if only and slug not in only:
                continue
            base = POSTS / top
            if not base.exists():
                print("!! folder missing:", top)
                continue
            files = []
            for d, dirs, fns in os.walk(base):
                dirs[:] = [x for x in dirs if x not in SKIP_PARTS]
                for fn in fns:
                    low = fn.lower()
                    if low.endswith(".pdf") or low.endswith(".md"):
                        p = Path(d) / fn
                        rel = p.relative_to(base).as_posix()
                        files.append((p, rel))
            files.sort(key=lambda x: natural_key(x[1]))
            cnt = len(files)
            out_dir = OUT_DIR / slug
            out_dir.mkdir(parents=True, exist_ok=True)
            for seq, (p, rel) in enumerate(files, start=1):
                idx += 1
                rel_noext = rel.rsplit(".", 1)[0]
                stem = p.stem

                cats = [top] + [x for x in Path(rel).parent.parts if x not in ("", ".")]
                # fix category "CSP-J-S初赛知识点大全（md）" keep as-is
                title = re.sub(r"\s+_\s+", " · ", stem).strip()
                dt = base_dt + timedelta(minutes=idx)

                fixed = FIX_NOTES.get(top + "/" + rel)
                if fixed is None:
                    fixed = FIX_NOTES.get(rel)
                if fixed is not None:
                    body = fixed.strip()
                    self.stats["fixed"] += 1
                    kind = "md-fix"
                elif p.suffix.lower() == ".md":
                    body = self.convert_md(p, rel, slug, str(seq).zfill(3), None, None)
                    self.stats["md"] += 1
                    kind = "md"
                else:
                    body = self.convert_pdf(p, rel, slug, str(seq).zfill(3), top)
                    self.stats["pdf"] += 1
                    kind = "pdf"

                # description
                if kind == "pdf":
                    desc = pdf_description(body)
                else:
                    desc = md_description(body)
                if not desc:
                    desc = "%s · %s" % (top, title)
                # strip front matter-like lines (e.g. from md fixing)
                desc = desc.replace("---", "").strip() or (top + " · " + title)

                fm_lines = [
                    "---",
                    "title: " + json.dumps(title, ensure_ascii=False),
                    "date: " + dt.strftime("%Y-%m-%d %H:%M:%S"),
                    "description: " + json.dumps(desc, ensure_ascii=False),
                    "categories:",
                ]
                for c in cats:
                    fm_lines.append("  - " + json.dumps(c, ensure_ascii=False))
                fm_lines.append("tags:")
                fm_lines.append("  - " + json.dumps(tag, ensure_ascii=False))
                fm_lines.append("cover: " + json.dumps(cover, ensure_ascii=False))
                fm_lines.append("permalink: " + json.dumps("course/%s/%03d/" % (slug, seq), ensure_ascii=False))
                fm_lines.append("---")
                fm_text = "\n".join(fm_lines) + "\n"

                out_md = out_dir / ("%03d.md" % seq)
                # 代码/讲义里可能出现 {{ 或 {%（Hexo 会用 Nunjucks 解析），用 raw 包住正文
                wrapped = "{% raw %}\n" + body.rstrip() + "\n{% endraw %}\n"
                out_md.write_text(fm_text + "\n" + wrapped, encoding="utf-8", newline="\n")
                summary.append({"top": top, "slug": slug, "seq": seq, "rel": rel,
                                "title": title, "kind": kind, "cats": cats,
                                "permalink": "/course/%s/%03d/" % (slug, seq),
                                "size": len(body)})
            print("%-30s docs=%d" % (top, cnt))

        if only:
            kept = [x for x in prev.get("summary", []) if x.get("slug") not in only]
            summary = kept + summary
        summary.sort(key=lambda x: (x["slug"], x["seq"]))
        os.makedirs(MANIFEST.parent, exist_ok=True)
        MANIFEST.write_text(json.dumps({"stats": {k: v for k, v in self.stats.items() if k != "missing_image_refs"},
                                        "missing_image_refs": self.stats["missing_image_refs"],
                                        "summary": summary}, ensure_ascii=False, indent=1), encoding="utf-8")
        print("TOTAL", idx)
        print("STATS", {k: v for k, v in self.stats.items() if k not in ("missing_image_refs", "pdf_image_mode_docs")})
        print("PDF image-mode docs:", len(self.stats["pdf_image_mode_docs"]))
        print("missing image refs:", len(self.stats["missing_image_refs"]))
        for x in self.stats["missing_image_refs"][:30]:
            print("   ", x)


if __name__ == "__main__":
    only = None
    for a in sys.argv[1:]:
        if a.startswith("--only="):
            only = [s for s in a.split("=", 1)[1].split(",") if s]
    DocConverter().run(only=only)
