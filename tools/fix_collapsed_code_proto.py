# -*- coding: utf-8 -*-
"""Prototype: recover a collapsed (newline-stripped) C++ snippet and format it
with clang-format."""
import os, re, subprocess, sys

CF = os.path.join(os.path.dirname(__import__("clang_format").__file__), "data", "bin", "clang-format.exe")

CODE_START = re.compile(
    r"(?:^|(?<=[\s，。；：、\)\]）】,;]))(?=(?:#\s*include\b|using\s+namespace\b|for\s*\(|while\s*\(|if\s*\(|switch\s*\(|return\b|break\b|continue\b|cout\b|cin\b|printf\b|scanf\b|int\s|long\s|double\s|float\s|char\s|bool\s|void\s|const\s|static\s|unsigned\s|signed\s|short\s|size_t\s|auto\s|string\s|vector\s*<|struct\s|class\s|template\s*<|namespace\s|//|/\*|\}\s*(?:else\b|$|\n)))"
)


def split_code(s):
    s = s.strip()
    if not s:
        return s
    # protect string / char literals
    strs = []

    def stash(m):
        strs.append(m.group(0))
        return "\x01%d\x01" % (len(strs) - 1)

    s = re.sub(r'"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\'', stash, s)
    # split before preprocessor directives / using namespace
    s = re.sub(r'(?<=\S)[ \t]+(?=#\s*include\b)', "\n", s)
    s = re.sub(r'(?<=\S)[ \t]+(?=using\s+namespace\b)', "\n", s)
    # the main signal: a newline + indentation became 2+ spaces
    s = re.sub(r' {2,}', "\n", s)
    s = re.sub(r'\*/[ \t]+(?=\S)', "*/\n", s)
    lines = s.split("\n")
    out = []
    for ln in lines:
        out.extend(split_comment_line(ln))
    s = "\n".join(out)
    # restore strings
    for i, v in enumerate(strs):
        s = s.replace("\x01%d\x01" % i, v)
    return s


def split_comment_line(ln):
    """A '// comment' line that got glued to code that followed it (because the
    newline turned into a single space).  Cut the comment where code-looking
    content starts."""
    res = []
    while True:
        i = ln.find("//")
        if i < 0:
            break
        # find a code-start keyword after the //
        m = None
        for mm in CODE_START.finditer(ln, i + 2):
            if mm.start() <= i + 2:
                continue
            m = mm
            break
        if not m:
            break
        res.append(ln[:m.start()].rstrip())
        ln = ln[m.start():].lstrip()
    res.append(ln.rstrip())
    return res


def clang_format(src):
    try:
        p = subprocess.run([CF, "--style={BasedOnStyle: Google, ColumnLimit: 96, IndentWidth: 4, AllowShortFunctionsOnASingleLine: None}", "--assume-filename=x.cpp"],
                           input=src.encode("utf-8"), capture_output=True, timeout=60)
        if p.returncode == 0:
            return p.stdout.decode("utf-8", "replace").rstrip("\n")
    except Exception as e:
        print("CF err", e)
    return src


if __name__ == "__main__":
    tests = [
        "#include <iostream> #include <cmath> #include <iomanip> // 用于 setprecision using namespace std;  int main() {     double pi = acos(-1.0); // 获取 pi     double angle = 60.0;    // 60度      // 错误示范：直接传角度     cout << \"sin(60) = \" << sin(angle) << \" (这是错的！)\" << endl;      // 正确示范：转弧度     double radian = angle * (pi / 180.0);     cout << \"sin(60°) = \" << sin(radian) << endl; // 应该是 0.866...     cout << \"cos(60°) = \" << cos(radian) << endl; // 应该是 0.5      return 0; }",
        "// 假设 A 和 B 从下标 1 开始存储，长度分别为 n, m for (int i = 1; i <= n; i++) {     for (int j = 1; j <= m; j++) {         if (A[i] == B[j]) {             dp[i][j] = dp[i-1][j-1] + 1;         } else {",
        "/**  * 在循环链表指定位置插入新节点  * @param head 循环链表的头节点引用  * @param pos 要插入的位置，从0开始  * @param val 要插入的值  */ void insertAtPosition(CNode*& head, int pos, int val) {     // 创建新节点     CNode* newNode = new CNode(val);      if (!head) { // 空链表情况处理         head = newNode;        // 新节点作为头节点         head->next = head;     // 指向自身形成循环         return;     } }",
    ]
    for t in tests:
        print("=" * 30)
        s = split_code(t)
        print(s[:800])
        print("- - - clang - - -")
        print(clang_format(s)[:1500])
