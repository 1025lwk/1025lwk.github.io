# -*- coding: utf-8 -*-
from pathlib import Path

ROOT = Path(r"C:\Users\Administrator\blog")

# ---------- announcement ----------
p = ROOT / "_config.butterfly.yml"
t = p.read_text(encoding="utf-8")
import re
new = ("    content: '<b>📌 使用指南</b><br>本站主线：<b>C++ 语法基础 → C++ 竞赛算法（基础算法 / 数据结构）</b>；"
       "后续会持续更新竞赛算法方向的内容。<br>备考资料：CSP 初赛模拟卷、GESP 客观题 / 编程题、天梯赛冲刺篇，"
       "都在 <a href=\"/guide/\">学习导航</a> 里可直达。<br>「C++ 信奥数学基础」属于拓展内容，按需查阅。"
       "文章公式较多，建议用电脑浏览；发现错误欢迎留言指正。'")
t2 = re.sub(r"(?m)^    content: '<b>📌 使用指南</b>.*$", new, t, count=1)
assert t2 != t
p.write_text(t2, encoding="utf-8", newline="\n")

# ---------- guide ----------
g = ROOT / "source" / "guide" / "index.md"
s = g.read_text(encoding="utf-8")
old = "> 不知道从哪里开始？跟着下面的路线走就行。每一站都标了篇数，点击可直接进入对应分类。"
newg = ("> 不知道从哪里开始？跟着下面的路线走就行。每一站都标了篇数，点击可直接进入对应分类。\n>\n"
        "> 📌 **本站接下来主要更新 C++ 竞赛算法方向的内容（基础算法、数据结构……）**，备考和其他资料也会持续补充。")
assert old in s
s = s.replace(old, newg, 1)
s = s.replace("### ② 算法进阶 — **C++ 竞赛算法**（14 讲）",
              "### ② 算法进阶（主线 · 持续更新）— **C++ 竞赛算法**（14 讲）\n\n> 下面是本站接下来主要更新的内容：基础算法 9 讲 + 数据结构 5 讲。", 1)
g.write_text(s, encoding="utf-8", newline="\n")
print("announcement + guide updated")
