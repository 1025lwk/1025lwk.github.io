# -*- coding: utf-8 -*-
"""Manual overrides for the descriptions that the heading-based generator made
awkward (short / '本文讲解作业。' / exam-paper subsection names etc.)."""
import io, json, re, sys
from pathlib import Path

ROOT = Path(r"C:\Users\Administrator\blog")
POSTS = ROOT / "source" / "_posts"

ROOT_BY_STEM = {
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

OVERRIDE = {
    "5. 前缀和 _ 差分": "前缀和与差分：一维/二维前缀和、差分数组与区间修改的思想、公式及例题代码。",
    "1. 栈 & 单调栈": "栈与单调栈：栈的基本操作，用单调栈维护单调性，解决「下一个更大元素」、滑动窗口等问题。",
    "并查集": "并查集：集合的合并与查询，路径压缩与按秩合并优化及典型例题。",
    "链表 & 树和图的存储": "链表与树、图的存储：链式前向星、邻接表等常见存图方式。",
    "【GESP】C++三级考试大纲知识点梳理（5）一维数组": "一维数组：定义与初始化、下标访问与遍历，以及枚举、计数、打表等典型应用。",
    "【GESP】C++六级考试大纲知识点梳理（7）栈与队列": "栈与队列：栈、队列与循环队列的原理、实现和常见应用。",
    "【GESP】C++四级考试大纲知识点梳理（10）文件读写和重定向": "文件读写与重定向：freopen/文件流的基本用法与常见考法。",
    "【GESP一级】知识点大全": "GESP C++ 一级知识点大全：考试结构、核心能力要求、备考策略与各章考点梳理。",
    "【GESP四级】文件读写和重定向 & 异常处理机制（try-catch）": "文件读写与异常处理：freopen、文件流以及 try-catch 异常处理机制。",
    "4. 多分支、分支嵌套": "条件分支的进阶：switch-case 语句、分支嵌套（if 里套 if）以及常见易错点。",
    "10. 一元二次方程": "一元二次方程：判别式、韦达定理、解方程的常用技巧及典型应用题。",
    "35. 乘法原理": "乘法原理：分步计数思想、与加法原理的区别及经典例题。",
    "【GESP二级】二维字符画专题": "二维字符画：读取二维字符、按规律遍历与输出图形的方法与模板。",
    "C++零基础体验课": "C++ 零基础体验课：计算机如何工作、什么是编译器、第一个 C++ 程序与四则运算。",
    "GESP 认证大纲": "CCF 编程能力等级认证（GESP）C++ & Python 认证标准：各级别知识内容与考核目标。",
    "3. 计算机软件（电脑的灵魂）": "计算机软件：系统软件与应用软件的作用、常见类型与例子。",
    "6. 进制与转换（数字的不同表示法）": "进制与转换：二进制、八进制、十进制、十六进制及其相互转换方法。",
    "7. 信息编码（让电脑认识字）": "信息编码：ASCII 等字符编码，电脑如何用数字表示文字。",
}

MOCK_RE = re.compile(r"^(\d{4}) CSP初赛模拟 ([JS]) 组（带答案）$")


def set_desc(p, d):
    t = p.read_text(encoding="utf-8")
    m = re.match(r"\A---\n.*?\n---\n", t, re.S)
    fm = m.group(0)
    new = re.sub(r"(?m)^description:.*$", "description: " + json.dumps(d, ensure_ascii=False), fm, count=1)
    if new != fm:
        p.write_text(new + t[m.end():], encoding="utf-8", newline="\n")


def main():
    n = 0
    for p in POSTS.rglob("*.md"):
        stem = p.stem
        d = None
        if p.parent == POSTS:
            d = ROOT_BY_STEM.get(stem)
        elif stem in OVERRIDE:
            d = OVERRIDE[stem]
        else:
            mm = MOCK_RE.match(stem)
            if mm:
                d = "%s 年 CSP 初赛模拟 %s 组（带答案）：初赛全真模拟卷，含选择题、阅读程序与完善程序题及参考答案。" % (mm.group(1), mm.group(2))
        if d:
            set_desc(p, d)
            n += 1
    print("manual descriptions set:", n)


if __name__ == "__main__":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
    main()
