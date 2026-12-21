# -*- coding: utf-8 -*-
"""Rewrite every post's `description` into a short (≤2 sentence) summary.

Lessons: a one-sentence summary built from their main section headings
("本文讲解 …、…、… 等知识。").
Root posts: hand-written summaries (ROOT_DESC below).
"""
import io, json, re, sys
from pathlib import Path

ROOT = Path(r"C:\Users\Administrator\blog")
POSTS = ROOT / "source" / "_posts"

ROOT_DESC = {
    "C++ 竞赛语法速览": "C++ 竞赛语法速览：从变量、分支循环、数组到函数、结构体与指针，一篇快速串起 C++ 竞赛常用语法。",
    "Codeforces 题解（1）": "几道 Codeforces 题目的题解与思路分析，含组合数学、期望等做法。",
    "CSP-J 初赛知识点速览": "CSP-J 第一轮初赛知识点速览：计算机基础、进制与编码、位运算、数据结构、算法、数学与程序阅读等考点总结。",
    "Python 语法基础": "Python 语法入门笔记：变量、数据类型、分支循环、函数、列表、字典等基础知识。",
    "Python 项目基础": "Python 项目实践：用 turtle 绘图、小游戏等案例巩固语法，适合学完基础后上手练习。",
    "UE5 场景制作": "用虚幻引擎 5 的 Lumen 全局光照与 Nanite 网格优化制作写实场景的过程记录。",
    "Unity 游戏控制基础脚本": "Unity 入门：最基础的物体控制脚本，学习如何让游戏对象动起来。",
    "基于Pytorch框架的深度学习入门基础": "PyTorch 深度学习入门笔记：张量、自动求导与模型训练的基础流程。",
    "基于Pytorch框架的深度学习图像分类模型": "用 PyTorch 搭建图像分类模型的实践：数据集、经典模型与训练模板。",
    "基于Pytorch框架的深度学习语言对话模型": "用 PyTorch 训练语言对话模型的实践记录：数据、模型与训练过程。",
    "算法竞赛模板": "算法竞赛常用代码模板合集：快读、STL、二分、前缀和、排序等，比赛时可直接套用。",
    "经验 & 小技巧": "算法竞赛的学习经验与实用小技巧：学习方法、调试技巧、考场策略等。",
}

GENERIC = ("目录", "前言", "总结", "小结", "练习", "习题", "本节概要", "参考资料", "附录", "后记", "序言", "导读", "回顾", "声明")


def clean_heading(h):
    h = re.sub(r"^#+\s*", "", h).strip()
    h = h.replace("**", "").replace("`", "").replace("*", "")
    h = re.sub(r"^[（(]?[0-9一二三四五六七八九十]+[)）、.．:：]\s*", "", h)
    h = h.replace("？", "").replace("?", "")
    h = re.sub(r"^什么是\s*", "", h)
    h = re.split(r"—+", h)[0].strip()
    h = re.sub(r"^(了解|理解|掌握|知道|熟悉|学会)", "", h).strip()
    h = re.sub(r"\s*\([A-Za-z][^)]*\)", "", h)          # drop English gloss
    h = re.sub(r"\s+", " ", h).strip(" ：:。")
    return h


def lesson_desc(path, title):
    t = path.read_text(encoding="utf-8")
    m = re.match(r"\A---\n.*?\n---\n", t, re.S)
    body = t[m.end():] if m else t
    hs = []
    for line in body.split("\n"):
        mm = re.match(r"^##\s+(.*)$", line)
        if not mm:
            continue
        h = clean_heading(mm.group(1))
        if not h or len(h) < 2 or any(g in h for g in GENERIC):
            continue
        if h in title or title in h:
            continue
        if "+" in h or "＋" in h or h.startswith(("先", "本人")):
            continue
        if h in hs:
            continue
        hs.append(h)
    topics = hs[:3]
    if topics:
        topics = [x if len(x) <= 22 else x[:22].rstrip() + "…" for x in topics]
        tail = "等知识。" if len(hs) >= 3 else "。"
        return "本文讲解" + "、".join(topics) + tail
    # fallback: first plain-text sentence
    text = re.sub(r"```[\s\S]*?```|<[^>]+>|!\[[^\]]*\]\([^)]*\)|[#*`>]", " ", body)
    text = re.sub(r"\$[^$]*\$", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return (text.split("。")[0][:60] + "。") if text else (title + "。")


def main():
    files = sorted(POSTS.rglob("*.md"))
    n = 0
    for p in files:
        t = p.read_text(encoding="utf-8")
        m = re.match(r"\A---\n.*?\n---\n", t, re.S)
        if not m:
            continue
        fm = m.group(0)
        mt = re.search(r'^title:\s*"?([^"\n]+)', fm, re.M)
        title = mt.group(1).strip() if mt else p.stem

        if p.parent == POSTS:
            d = ROOT_DESC.get(title)
            if not d:
                for k, v in ROOT_DESC.items():
                    if k in title or title in k:
                        d = v
                        break
            if not d:
                print("no root desc for", p.name)
                continue
        else:
            d = lesson_desc(p, title)

        d = d.replace('"', "＂").replace("\n", " ")
        new = re.sub(r"(?m)^description:.*$", "description: " + json.dumps(d, ensure_ascii=False), fm, count=1)
        if new == fm:
            # no description field -> insert after title line
            new = re.sub(r"(?m)^title:.*\n", lambda mm: mm.group(0) + "description: " + json.dumps(d, ensure_ascii=False) + "\n", fm, count=1)
        if new != fm:
            p.write_text(new + t[m.end():], encoding="utf-8", newline="\n")
            n += 1
    print("descriptions updated:", n, "of", len(files))


if __name__ == "__main__":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
    main()
