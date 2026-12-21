# -*- coding: utf-8 -*-
import sys, io
from pathlib import Path

ROOT = Path(r"C:\Users\Administrator\blog")
p = ROOT / "_config.butterfly.yml"
t = p.read_text(encoding="utf-8")

reps = [
    ("menu:\n  Home: / || fas fa-home\n  Archives: /archives/ || fas fa-archive\n  # Tags: /tags/ || fas fa-tags\n  Categories: /categories/ || fas fa-folder-open\n  List||fas fa-list||hide:\n    Gallery: /pictures/ || fas fa-images\n    Music: /music/ || fas fa-music\n    Movie: /movie/ || fas fa-video\n  # Link: /link/ || fas fa-link\n  学习导航: /guide/ || fas fa-book-open\n  About: /about/ || fas fa-heart",
     "menu:\n  首页: / || fas fa-home\n  归档: /archives/ || fas fa-archive\n  # Tags: /tags/ || fas fa-tags\n  分类: /categories/ || fas fa-folder-open\n  列表||fas fa-list||hide:\n    相册: /pictures/ || fas fa-images\n    音乐: /music/ || fas fa-music\n    影视: /movie/ || fas fa-video\n  # Link: /link/ || fas fa-link\n  学习导航: /guide/ || fas fa-book-open\n  关于: /about/ || fas fa-heart"),
    ("  head:\n    # - <link rel=\"stylesheet\" href=\"/xxx.css\">\n  bottom:",
     "  head:\n    # - <link rel=\"stylesheet\" href=\"/xxx.css\">\n    - <meta name=\"google\" content=\"notranslate\">\n  bottom:"),
]
for a, b in reps:
    if a not in t:
        print("NOT FOUND:", a[:60])
    t = t.replace(a, b, 1)

# announcement
import re
new_ann = ("    content: '<b>📌 使用指南</b><br>推荐路线：<a href=\"/guide/\">学习导航</a> → "
           "<b>C++ 语法基础 → C++ 竞赛算法（基础算法 → 数据结构）→ CSP / GESP 备考</b>。<br>"
           "「C++ 信奥数学基础」是<b>拓展内容</b>，不作为主线——学有余力，或做题遇到数学知识点时再查。"
           "<br>文章公式较多，建议用电脑浏览；发现错误欢迎留言指正。'")
t = re.sub(r"(?m)^    content: '<b>📌 使用指南</b>.*$", new_ann.replace("\\", "\\\\"), t, count=1)
p.write_text(t, encoding="utf-8", newline="\n")
print("config updated")
