---
title: "C++ 算法竞赛经验 & 小技巧"
date: 2025/10/1 20:23:56 
description: "算法竞赛的学习经验与实用小技巧：学习方法、调试技巧、考场策略等。"

sticky: 1
categories:
  - "学习路线"
  - "经验与技巧"
tags:
  - 算法
  - C++
cover: /img/posts/algorithms.jpg
---

## 首先声明！！！

---

* 1、这是个人学习和比赛经验，大家可以结合自己的习惯选用。
* 2、如有使用或转载请注明出处。
* 3、如有不足，欢迎批评指正。

---


> **比赛时怎么查？** 先看下面的现象，找到最可能出错的那一行。平时练习时，先预测代码的输出，再运行验证。

| 遇到的情况 | 先做什么 | 对应章节 |
| --- | --- | --- |
| 刚读完题，想知道暴力能拿多少分 | 算循环总次数，再算数组占用 | [时间和空间](#cost) · [考场策略](#exam) |
| 样例正确，大数据却出现负数 | 检查乘法在哪种类型中进行 | [数值计算](#number) |
| 只过第一组，或者第一行字符串读空了 | 检查变量重置、换行和输入结束条件 | [初始板子](#start) · [输入输出](#io) |
| 排序后编号乱了，或堆顶刚好相反 | 保存原下标，用两个元素手算顺序 | [自定义排序](#sort) |
| 数组越界、删错重复值、队列取错端 | 检查容器是否为空，确认删除的是值还是位置 | [STL 容器](#stl) · [网格](#grid) |
| 问第一个、最后一个、至少几个 | 在纸上标出第一个满足条件的位置 | [二分查找](#bs) · [常用函数](#algo) |
| 值域很大，操作却很少 | 判断只需要大小关系，还是需要原来的距离 | [离散化](#rank) |
| 反复求区间和、修改区间或统计连续段 | 看修改和查询是否交错，检查有没有负数 | [区间技巧](#range) · [双指针](#window) |
| 想枚举所有选法，或把数学式子写成代码 | 检查位数、约数配对和重复计数 | [位运算](#bit) · [数学](#math) · [枚举](#enum) |
| 想不到优化办法 | 找重复计算，判断哪些信息必须保留 | [图与搜索](#graph) · [贪心与动态规划](#dp) · [综合例题](#case) |
| 找不到错在哪 | 先造最小反例，再用暴力核对 | [调试与对拍](#debug) · [交卷清单](#exam) |

**代码约定**　使用 GNU C++17。带 `main` 的程序可以独立运行。其余代码按小节独立使用，默认已有 `#include <bits/stdc++.h>` 和 `using namespace std;`。独立的函数或类型定义放在 `main` 外。混合了局部类型和演示语句的示例，整段放在 `solve()` 内。除特别注明外，容器从下标 $0$ 开始，区间 $[l,r)$ 包含 $l$，不包含 $r$。

---

<a id="cost"></a>

## 时间复杂度

### 1、拿到数据范围，先估算做了多少次操作

假设有 $2\times 10^5$ 个数，要统计有多少对下标满足 $i<j$ 且 $a_i=a_j$。枚举每一对需要 $n(n-1)/2=19\,999\,900\,000$ 次比较。先排序，再把每段相同的数合并计数，排序规模约为 $n\log_2 n\approx 3.5\times10^6$。差距主要来自少枚举了大量数对。

| 数据规模 | 先试的复杂度 | 对应的工作量或做法 |
| --- | --- | --- |
| $n=10$ | $O(n!)$ | $10!=3\,628\,800$ 个排列，另算检查每个排列的代价 |
| $n=20$ | $O(2^n)$ 或 $O(n2^n)$ | 约一百万个子集，逐位检查约两千万次 |
| $n=300$ | $O(n^3)$ | 约两千七百万次内层操作 |
| $n=5000$ | $O(n^2)$ | 约两千五百万次内层操作 |
| $n=2\times10^5$ | $O(n\log n)$ 或 $O(n)$ | 排序、二分、前缀和、双指针 |
| $n=10^6$ | 优先考虑 $O(n)$ | 先估算读入、扫描和输出量，简单排序也可能可行 |
| 单个数 $x\le 10^{12}$ | $O(\sqrt x)$ | 试除至多一百万次，若有很多次询问需要重新估算 |
| 上界达 $10^{18}$ | $O(\log x)$ 或推公式 | 在整数范围内二分约 60 次，另算每次判断的代价 |

> 这张表用于挑选思路。时限、机器、编译选项、常数和数据组数都会影响结果。不要把“每秒一定能跑多少次”当作保证。

### 2、别只数有几层循环

| 循环特征 | 如何估算 | 复杂度 |
| --- | --- | --- |
| 内层每次从 $1$ 跑到 $i$ | $1+2+\cdots+n$ | $O(n^2)$ |
| 对每个 $i$ 枚举 $i,2i,3i,\ldots$，不超过 $n$ | 总次数为 $\sum_{i=1}^{n}\lfloor n/i\rfloor$ | $O(n\log n)$ |
| 每次将正整数 $x$ 除以 $2$ 直到 $0$ | 数二进制位数 | $O(\log x)$ |
| 外层枚举右端点，内层左端点只向右走 | 两个指针各走至多 $n$ 步，单步为常数时间 | $O(n)$ |
| 遍历所有点，再遍历各点的出边 | 每条有向边只访问一次 | $O(n+m)$ |

**多组数据要看总和。** 若有 $100$ 组、每组 $n\le 2000$，每组做 $n^2$ 次，最坏可达 $4\times10^8$ 次。若另有 $\sum n\le 2000$，则 $\sum n^2\le(\sum n)^2\le 4\times10^6$，结论就不一样了。

## 空间复杂度

### 1、开数组之前先算字节

常见评测环境下，`char` 占 1 字节，`int` 占 4 字节，`long long` 和 `double` 占 8 字节。实际以 `sizeof` 为准。$1\ \mathrm{MiB}=1024^2$ 字节。

| 数据 | 按上述字节数计算 | 约占空间 |
| --- | --- | --- |
| `int a[1000000]` | $10^6\times4$ | 3.81 MiB |
| `long long a[1000000]` | $10^6\times8$ | 7.63 MiB |
| `int f[5000][5000]` | $5000^2\times4$ | 95.37 MiB |
| `long long f[5000][5000]` | $5000^2\times8$ | 190.73 MiB |
| `int f[1 << 20][20]` | $2^{20}\times20\times4$ | 80 MiB |

**试一试**　空间限制 128 MiB，能开两个 `int[5000][5000]` 吗？两个数组合计约 190.73 MiB，已经超限。若第 $i$ 行只用到上一行和本行，改成两行，主体数据只要 $2\times5000\times4=40\,000$ 字节。

### 2、容易漏算的空间

* **下标与边界**　从 $1$ 存到 $n$ 至少要开 $n+1$ 个位置。差分还会写到 $r+1$，通常开 $n+2$。
* **容器**　`sizeof(v)` 只得到 `vector` 对象自身的大小。估算普通 `vector<int>` 的元素缓冲区可用 `v.capacity() * sizeof(int)`。二维容器还要计入每行的对象和分配开销。
* **函数传参**　只读用 `const vector<int>& a`，需要改原数组用 `vector<int>& a`。按值传入一个已有的大数组会复制元素，递归时尤其要留心。
* **栈空间**　大局部数组或长链递归可能导致运行错误。大数组可改用动态容器，深层搜索可改用显式栈。移到全局仍占总内存。
* **图的边数**　无向图每条边若存两次，容量按 $2m$ 计算。若要存反向图，也要把它算进去。

---

## 补充 1　ASCII 码表与字符处理

最常用的三段是数字 `0` 到 `9`（48 到 57）、大写字母 `A` 到 `Z`（65 到 90）、小写字母 `a` 到 `z`（97 到 122）。空格是 32，换行 `\n` 是 10，回车 `\r` 是 13。

```cpp
string s = "a0Z9";
array<int, 26> cnt{};                 // 花括号把每项初始化为 0
int sum = 0;
for (char c : s) {
    if ('0' <= c && c <= '9') sum += c - '0';  // '9' 转成整数 9
    if ('a' <= c && c <= 'z') ++cnt[c - 'a'];  // 'a' 映射到下标 0
}
cout << sum << ' ' << cnt[0] << '\n';          // 9 1
```

* `'0'` 是数字字符，`0` 是整数零，`"0"` 是字符串。`char('0' + d)` 只适合把 $0$ 到 $9$ 的单个数字转成字符。
* 调用 `isdigit`、`tolower` 等函数处理普通 `char c` 时，可先转成 `static_cast<unsigned char>(c)`。以下表格针对 ASCII，UTF-8 中文字符通常占多个字节。

<details>
<summary>展开完整 ASCII 表（十进制 0 到 127）</summary>

| 十进制 | 字符 | 十进制 | 字符 | 十进制 | 字符 | 十进制 | 字符 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | NUL | 32 | 空格 | 64 | `@` | 96 | &#96; |
| 1 | SOH | 33 | `!` | 65 | `A` | 97 | `a` |
| 2 | STX | 34 | `"` | 66 | `B` | 98 | `b` |
| 3 | ETX | 35 | `#` | 67 | `C` | 99 | `c` |
| 4 | EOT | 36 | &#36; | 68 | `D` | 100 | `d` |
| 5 | ENQ | 37 | `%` | 69 | `E` | 101 | `e` |
| 6 | ACK | 38 | `&` | 70 | `F` | 102 | `f` |
| 7 | BEL | 39 | `'` | 71 | `G` | 103 | `g` |
| 8 | BS | 40 | `(` | 72 | `H` | 104 | `h` |
| 9 | HT | 41 | `)` | 73 | `I` | 105 | `i` |
| 10 | LF | 42 | `*` | 74 | `J` | 106 | `j` |
| 11 | VT | 43 | `+` | 75 | `K` | 107 | `k` |
| 12 | FF | 44 | `,` | 76 | `L` | 108 | `l` |
| 13 | CR | 45 | `-` | 77 | `M` | 109 | `m` |
| 14 | SO | 46 | `.` | 78 | `N` | 110 | `n` |
| 15 | SI | 47 | `/` | 79 | `O` | 111 | `o` |
| 16 | DLE | 48 | `0` | 80 | `P` | 112 | `p` |
| 17 | DC1 | 49 | `1` | 81 | `Q` | 113 | `q` |
| 18 | DC2 | 50 | `2` | 82 | `R` | 114 | `r` |
| 19 | DC3 | 51 | `3` | 83 | `S` | 115 | `s` |
| 20 | DC4 | 52 | `4` | 84 | `T` | 116 | `t` |
| 21 | NAK | 53 | `5` | 85 | `U` | 117 | `u` |
| 22 | SYN | 54 | `6` | 86 | `V` | 118 | `v` |
| 23 | ETB | 55 | `7` | 87 | `W` | 119 | `w` |
| 24 | CAN | 56 | `8` | 88 | `X` | 120 | `x` |
| 25 | EM | 57 | `9` | 89 | `Y` | 121 | `y` |
| 26 | SUB | 58 | `:` | 90 | `Z` | 122 | `z` |
| 27 | ESC | 59 | `;` | 91 | `[` | 123 | `{` |
| 28 | FS | 60 | `<` | 92 | &#92; | 124 | &#124; |
| 29 | GS | 61 | `=` | 93 | `]` | 125 | `}` |
| 30 | RS | 62 | `>` | 94 | `^` | 126 | `~` |
| 31 | US | 63 | `?` | 95 | `_` | 127 | DEL |

</details>

## 补充 2　C++ 运算符优先级速查

原稿参考 OI Wiki《C++ 运算符优先级》，这里按 C++17 常用表达式整理。同一行优先级相同，越靠上越先结合。结合方向决定怎样加括号，不能用来推断所有子表达式的求值顺序。

| 级别 | 常用符号 | 含义 | 结合方向 |
| --- | --- | --- | --- |
| 1 | `::` | 作用域解析 | 左到右 |
| 2 | `a++` `a--` `()` `[]` `.` `->` `T()` `T{}` | 后置自增减、调用、下标、成员访问、函数式转换 | 左到右 |
| 3 | `++a` `--a` `+` `-` `!` `~` `(T)` `*` `&` `sizeof` `new` `delete` | 前置自增减、正负、取反、转换、解引用、取址等 | 右到左 |
| 4 | `.*` `->*` | 成员指针访问 | 左到右 |
| 5 | `*` `/` `%` | 乘、除、取余 | 左到右 |
| 6 | `+` `-` | 加、减 | 左到右 |
| 7 | `<<` `>>` | 移位、输入输出流常用符号 | 左到右 |
| 8 | `<` `<=` `>` `>=` | 关系比较 | 左到右 |
| 9 | `==` `!=` | 相等性比较 | 左到右 |
| 10 | `&` | 按位与 | 左到右 |
| 11 | `^` | 按位异或 | 左到右 |
| 12 | &#124; | 按位或 | 左到右 |
| 13 | `&&` | 逻辑与，短路求值 | 左到右 |
| 14 | &#124;&#124; | 逻辑或，短路求值 | 左到右 |
| 15 | `?:` `=` `+=` `-=` `*=` `/=` `%=` `<<=` `>>=` `&=` `^=` &#124;= `throw` | 条件、赋值、复合赋值、抛出异常 | 右到左 |
| 16 | `,` | 逗号运算符 | 左到右 |

| 容易写错 | 实际含义或后果 | 推荐写法 |
| --- | --- | --- |
| `0 <= x < n` | 先得到 `true` 或 `false`，再和 `n` 比较 | `0 <= x && x < n` |
| `x & 1 == 0` | 先算 `1 == 0`，结果始终为零 | `(x & 1) == 0` |
| `1 << k - 1` | 左移 $k-1$ 位 | 若要低 $k$ 位全为 1，写 `(1ULL << k) - 1`，要求 $0\le k<64$ |
| `if (x = 0)` | 把 $x$ 改为 0，条件为假 | `if (x == 0)` |
| `a[i] == x && i < n` | 可能先访问越界位置 | 已知 $i\ge 0$ 时写 `i < n && a[i] == x` |

---

# 小技巧

<a id="start"></a>

## 一、初始板子

### 1、先写一份能跑样例的程序

下面用“读入 $n$ 个整数，输出它们的和”演示。假设每个元素能用 `int` 保存，总和能用 `long long` 保存。题目只求总和时，边读边加就可以了。

```cpp
#include <bits/stdc++.h>          // GNU 环境常用。其他编译器可按需包含标准头文件
using namespace std;
using ll = long long;
using PII = pair<int, int>;

void solve() {
    int n;
    cin >> n;
    ll sum = 0;                   // 写在 solve 内，每组从 0 开始
    for (int i = 0; i < n; ++i) {
        int x;
        cin >> x;
        sum += x;
    }
    cout << sum << '\n';
}

int main() {
    ios::sync_with_stdio(false);  // 放在第一次读写之前
    cin.tie(nullptr);
    int T = 1;                    // 单组数据
    // cin >> T;                  // 题目明确给出组数时，取消这一行的注释
    while (T--) solve();
    return 0;
}
```

### 2、原来常用的几个简写，什么时候会出问题？

* `#define int long long` 会连下标、数组元素和函数签名一起替换。把大数放进 `ll`，下标和编号按范围选类型，保留标准的 `int main()`。
* `#define x first` 会把代码里其他同名的 `x` 也替换掉。推荐直接写 `p.first`、`p.second`，或者用 `auto [x, y] = p;`。
* 数组上限看题目。变量名 `N` 可以统一，数值需要按题修改。`1'000'000` 是整数常量，`1e6` 的类型是 `double`。
* 多组清空大数组时，先考虑每组只创建需要的长度。如果值域很大、每组只访问少量下标，可以记录这些下标，结束时只清空访问过的位置。

### 3、多组数据只访问少量下标，怎样避免反复清空？

**例**　每组最多出现一百个编号，编号却可以到一百万。只需要知道本组有几个不同编号。开一次标记数组，用组号记录“最近在哪一组出现过”。

```cpp
vector<vector<int>> tests = {{7, 7, 2}, {7, 9, 2}, {2, 2}};
vector<int> seen(1'000'001, 0);              // 所有编号在 0 到 1000000 之间
for (int t = 1; t <= (int)tests.size(); ++t) {
    int distinct = 0;
    for (int x : tests[t-1]) {
        if (seen[x] == t) continue;          // 本组已经统计过
        seen[x] = t;
        ++distinct;
    }
    cout << distinct << '\n';                // 三组依次输出 2、3、1
}
```

组号从 1 开始，避免与初始标记 0 冲突。若还要记录本组频次，就在首次发现 `seen[x] != t` 时先把 `cnt[x]` 清零。这个办法省去了每组扫描整个值域的时间，仍然要为值域分配空间。

<a id="stl"></a>

## 二、常用 STL 容器

### 1、vector（变长数组）

```cpp
vector<int> a;
a.reserve(10);                     // 预留容量，此时 size() 仍是 0，不能写 a[0]
a.push_back(3);
a.push_back(7);
if (!a.empty()) {
    int x = a.back();              // 先读取 7
    a.pop_back();                  // 再删除末尾元素，无参数、无返回值
    cout << x << '\n';
}
a.resize(4, 0);                    // 现在是 3 0 0 0
for (int& x : a) ++x;              // 引用会改动原数组，变成 4 1 1 1
for (int x : a) cout << x << ' ';  // 按值遍历，修改 x 不会写回
cout << '\n';
vector<vector<int>> grid(3, vector<int>(5, -1));  // 3 行 5 列，初值为 -1
```

**两个易错点**　空数组的 `size() - 1` 会发生无符号回绕。长度能放进 `int` 时，倒序可写 `for (int i = (int)a.size() - 1; i >= 0; --i)`。另外，`push_back` 扩容后，原来的指针、引用和迭代器可能失效。需要继续访问时，保存下标并重新取值。

**用 vector 存邻接表**　每个点维护一串邻居。读到一条从 $u$ 到 $v$ 的边，直接执行 `g[u].push_back(v)`。点编号从 $1$ 开始。

```cpp
int n = 4;
vector<vector<int>> g(n + 1);
g[1].push_back(3);
g[1].push_back(2);
for (int v : g[1]) cout << v << ' ';  // 按加入顺序输出 3 2
cout << '\n';

vector<vector<pair<int, int>>> edges(n + 1);
edges[1].push_back({3, 8});           // 终点 3，边权 8
for (auto [v, w] : edges[1]) cout << v << ' ' << w << '\n';
```

无向边再写一次 `g[v].push_back(u)`。若题目要求按编号从小到大访问邻居，建图后分别给每个点的邻接表排序。

### 2、string（字符串）

```cpp
string s = "abcdef";
cout << s.substr(2, 3) << '\n';          // cde，第二个参数是长度
s.erase(1, 2);                           // adef，从下标 1 起删除两个字符
s.insert(1, "bc");                       // abcdef
auto pos = s.find("cd");
if (pos != string::npos) cout << pos << '\n';  // 2，找不到时先判断 npos
reverse(s.begin(), s.end());             // fedcba
s = " " + s;                             // 在开头补一个空格，原字符从 1 开始
vector<string> rows = {"abc", "def"};    // rows[1][2] 是 'f'
cout << to_string(12) + "3" << ' ' << stoi("123") + 1 << '\n';  // 123 124
```

`substr` 会复制子串。若内层循环只想比较一段，可用 `s.compare(i, len, t) == 0`，仍需计入比较字符的时间。`stoi`、`stoll` 要注意输入合法性和范围。保留前导零或处理超长整数时，先按字符串读入。

### 3、map 与 unordered_map（映射）

```cpp
map<int, int> freq;
for (int x : {4, 2, 4}) ++freq[x];       // 首次访问默认插入 0，再加 1
if (freq.find(3) == freq.end()) cout << "missing\n";
for (const auto& [x, c] : freq) cout << x << ' ' << c << '\n';  // 按键递增
map<string, vector<string>> groups;
groups["A"].push_back("Tom");             // 一个键可以对应一组数据
map<pair<int, int>, int> hits;
++hits[{2, 3}];                           // 记录坐标出现次数
```

* `map` 按键有序，单次按键查找、插入通常为 $O(\log n)$ 次比较。只查存在性用 `find` 或 `count`，写 `freq[3]` 会把不存在的键插入。
* `unordered_map` 使用哈希表，查找平均 $O(1)$，最坏 $O(n)$，遍历不保证键序。已知大致元素数可提前 `reserve`。键是字符串时还要算读取、比较或计算哈希的代价。
* 值域小且连续时，优先用计数数组。例如只统计 $0$ 到 $100$ 的成绩，`int cnt[101]{};` 即可。

### 4、set 与 multiset（集合与多重集合）

```cpp
set<int> st = {2, 2, 5};
cout << st.count(2) << '\n';              // 1，set 自动去重
multiset<int> bag = {2, 2, 5};
auto it = bag.find(2);
if (it != bag.end()) bag.erase(it);       // 只删一个 2
cout << bag.count(2) << '\n';             // 1
bag.erase(2);                             // 删除所有剩下的 2
auto p = st.lower_bound(4);               // 第一个 >= 4 的元素
if (p != st.end()) cout << *p << '\n';    // 5
if (p != st.begin()) cout << *prev(p) << '\n';  // 严格小于 4 的最大值，2
```

用集合自己的 `lower_bound` 做有序查找。通用的 `lower_bound(st.begin(), st.end(), x)` 虽然比较次数少，但在集合迭代器上移动可能需要线性时间。`multiset::count` 还要计入相等元素的个数。

### 5、stack（栈）、queue（队列）与 deque（双端队列）

```cpp
stack<int> stk;
queue<int> q;
deque<int> dq;
for (int x : {3, 5, 1}) {
    stk.push(x);
    q.push(x);
    dq.push_back(x);
}
cout << stk.top() << ' ' << q.front() << ' ' << q.back() << '\n';  // 1 3 1
stk.pop();                               // 删除最后进入的 1
q.pop();                                 // 删除最先进入的 3
dq.push_front(8);                        // 8 3 5 1
dq.pop_back();                           // 8 3 5
cout << dq.front() << ' ' << dq.back() << '\n';  // 8 5
```

括号匹配、撤销操作常用栈。按到达顺序处理任务、无权图分层搜索常用队列。需要从两端删除时用 `deque`。这些容器都可以用 `empty()` 判空、`size()` 查数量，取值和弹出前要保证非空。

### 6、priority_queue（优先队列）

```cpp
priority_queue<int> big;                              // 大根堆
priority_queue<int, vector<int>, greater<int>> small; // 小根堆
for (int x : {3, 5, 1}) {
    big.push(x);
    small.push(x);
}
cout << big.top() << ' ' << small.top() << '\n';       // 5 1
big.pop();
cout << big.top() << '\n';                            // 3
```

查看堆顶 `top()` 为 $O(1)$，插入和弹出堆顶的堆调整为 $O(\log n)$。若要频繁删除任意指定值，可以考虑 `multiset`。若只要保留最大的 $k$ 个数，维护一个大小不超过 $k$ 的**小根堆**，超出时弹出最小值。

### 7、pair、tuple 和 array

```cpp
pair<int, int> point = {2, 5};
auto [x, y] = point;                         // 复制出 x、y
auto& [u, v] = point;                        // 引用原来的两个成员
++u;
cout << x << ' ' << point.first << '\n';     // 2 3
vector<tuple<int, int, int>> e = {{4, 1, 2}, {2, 3, 4}};
sort(e.begin(), e.end());                    // 依次按权值、起点、终点升序
for (auto [w, a, b] : e) cout << a << ' ' << b << ' ' << w << '\n';
array<int, 3> score = {91, 85, 97};
sort(score.begin(), score.end());
```

结构化绑定 `auto [x, y]` 需要 C++17。若元素只是单个 `int`，直接写 `for (int x : a)` 即可。

### 8、常用容器操作耗时速查

以下假设元素是普通整数，$n$ 表示容器当前长度。均摊常数时间表示连续做很多次时，每次平均代价为常数，个别操作仍可能较慢。

| 容器 | 通常很快的操作 | 容易低估的操作 |
| --- | --- | --- |
| `vector` | 随机访问 $O(1)$，尾插均摊 $O(1)$ | 在开头插入或删除要移动后面的元素，$O(n)$ |
| `deque` | 首尾增删、按下标访问 $O(1)$ | 在中间插入或删除最坏 $O(n)$ |
| `stack`、`queue` | 默认容器下压入、弹出、查看端点 $O(1)$ | 无法直接按下标访问中间元素 |
| `priority_queue` | 堆顶 $O(1)$，堆调整 $O(\log n)$ | 依次弹完所有元素需要 $O(n\log n)$ |
| `map`、`set` | 按键查找 $O(\log n)$ | 用 `distance(st.begin(), it)` 求排名最坏 $O(n)$ |
| `unordered_map` | 按键查找平均 $O(1)$ | 最坏 $O(n)$，也不能直接找有序前驱 |
| `string` | 下标访问 $O(1)$ | 每轮复制长度为 $k$ 的子串需要 $O(k)$ |

**边遍历边删除**　删除后旧迭代器不再指向有效元素。对 `set`，可接住 `erase` 返回的下一个位置，只有保留该元素时才执行 `++it`。

```cpp
set<int> st = {1, 2, 4, 7, 8};
for (auto it = st.begin(); it != st.end(); ) {
    if (*it % 2 == 0) it = st.erase(it);     // 连续的 2、4 都能删掉
    else ++it;
}
for (int x : st) cout << x << ' ';           // 1 7
cout << '\n';
```

对 `vector` 反复在中间删除可能退化成 $O(n^2)$。批量筛掉偶数时，可写 `a.erase(remove_if(a.begin(), a.end(), [](int x){ return x % 2 == 0; }), a.end());`，只需线性时间。

<a id="sort"></a>

## 三、自定义排序

### 1、sort 多关键字排序，顺便保留原编号

**例**　成绩高的排前面，同分时用时短的排前面，再相同按原编号升序。

```cpp
struct Student { int score, time, id; };
vector<Student> a = {{90, 8, 1}, {95, 9, 2}, {90, 5, 3}, {90, 5, 4}};
sort(a.begin(), a.end(), [](const Student& x, const Student& y) {
    if (x.score != y.score) return x.score > y.score;
    if (x.time != y.time) return x.time < y.time;
    return x.id < y.id;
});
for (const auto& s : a) cout << s.id << ' ';  // 2 3 4 1
cout << '\n';
```

* 比较函数返回 `true` 表示第一个参数排在前面。两个完全相同的对象应返回 `false`，别用 `<=` 或 `>=`。避免用减法比较大整数，差值可能溢出。
* 若题目要求并列时保持输入顺序，可用 `stable_sort`，比较器只判断题目规定的关键字。
* 普通数组从 $1$ 开始时，用 `sort(a + 1, a + n + 1)`。降序可加第三个参数 `greater<int>()`。结束迭代器指向最后一个元素的下一位。

### 2、priority_queue 自定义优先级

**例**　先处理时间小的任务，时间相同先处理编号大的任务。堆里的比较器返回 `true`，表示左边元素的优先级更低。

```cpp
struct Node {
    int t, id;
    friend bool operator<(const Node& a, const Node& b) {
        if (a.t != b.t) return a.t > b.t;  // 时间大，优先级低
        return a.id < b.id;                // 编号小，优先级低
    }
};
```

把上面的结构体放在 `main` 外，再在函数中试三个元素。

```cpp
priority_queue<Node> q;
q.push({5, 1});
q.push({2, 3});
q.push({2, 7});
while (!q.empty()) {
    cout << q.top().id << ' ';             // 7 3 1
    q.pop();
}
cout << '\n';
```

### 3、按第一项升序、第二项降序，比较器怎样复用？

同一条排序规则需要反复使用时，可以把它写成带 `operator()` 的结构体。先用一组第一项相同的数据验证第二项的顺序。

```cpp
struct ByXY {
    bool operator()(const pair<int,int>& a, const pair<int,int>& b) const {
        if (a.first != b.first) return a.first < b.first;
        return a.second > b.second;
    }
};
vector<pair<int,int>> p = {{2,7}, {1,3}, {1,8}};
sort(p.begin(), p.end(), ByXY{});
for (auto [x, y] : p) cout << x << ' ' << y << '\n'; // (1,8)、(1,3)、(2,7)
```

把同一个比较器传给 `priority_queue` 时，堆顶是按该规则排序后排在最后面的元素。以上例来说就是 $(2,7)$。若希望 $(1,8)$ 优先出堆，两层比较方向都要翻转。

**运算符重载提醒**　原表里常用的 `+`、`<`、`==`、`[]` 和 `()` 等可以为自定义类型重载。`::`、`.`、`.*`、`?:` 和 `sizeof` 不能重载。重载不会改变优先级或结合方向。

<a id="grid"></a>

## 四、方向数组与网格边界

把行号记作 $x$，列号记作 $y$。向上是行号减一，向右是列号加一。四方向按上、右、下、左排列，后四项补上斜方向。

```cpp
vector<string> g = {"...", ".#.", "..."};
int n = (int)g.size(), m = (int)g[0].size();
int x = 0, y = 0;
const int dx[8] = {-1, 0, 1, 0, -1, 1, 1, -1};
const int dy[8] = {0, 1, 0, -1, 1, 1, -1, -1};
for (int d = 0; d < 8; ++d) {             // 四方向只要把 8 改成 4
    int nx = x + dx[d], ny = y + dy[d];
    if (nx < 0 || nx >= n || ny < 0 || ny >= m) continue;
    if (g[nx][ny] == '#') continue;        // 先判越界，再访问地图
    cout << nx << ' ' << ny << '\n';       // (0,1)、(1,0)
}
```

**三个小技巧**

* 四方向按上面的顺序排列时，右转是 `(d + 1) % 4`，左转是 `(d + 3) % 4`，掉头是 `(d + 2) % 4`。
* 用一维数组记录网格时，编号为 `id = x * m + y`，还原时 `x = id / m`、`y = id % m`。乘的是列数，矩形网格最容易测出写反的问题。
* 也可以开 $(n+2)\times(m+2)$ 的网格，最外圈填墙，内部从 $(1,1)$ 开始。只有保证每次从内部走一步，且不会从墙继续走时，才可以省掉这一步的越界判断。

---

<a id="io"></a>

## 五、输入输出，先分清题目给的是哪种格式

### 1、单组、多组和读到文件末尾

| 题目描述 | 对应写法 | 常见错误 |
| --- | --- | --- |
| 第一行是 $n$，后面有 $n$ 个数 | `solve();` | 把 $n$ 误读成组数 |
| 第一行是组数 $T$ | `cin >> T; while (T--) solve();` | 总和、答案或队列没有重置 |
| 每组两个数，读到文件末尾 | `while (cin >> a >> b) { ... }` | `while (!cin.eof())` 可能重复处理旧数据 |
| 读到两个零结束 | `while (cin >> a >> b && !(a == 0 && b == 0))` | 把 `0 7` 也当成结束 |
| 读入每一整行，空行也有效 | `while (getline(cin, s))` | `cin >> s` 遇到空格就停止 |

### 2、先读数字，再读包含空格的整行

```cpp
int n;
cin >> n;                                          // 第一行只有 n
cin.ignore(numeric_limits<streamsize>::max(), '\n'); // 丢弃这一行剩余内容
for (int i = 0; i < n; ++i) {
    string line;
    getline(cin, line);                            // 保留行首空格，也能读空行
    cout << line.size() << '\n';
}
```

若输入依次是 `2`、`a b` 和一个空行，应输出 `3` 和 `0`。`getline(cin >> ws, line)` 会跳过所有前导空白，适用于空行和行首空格都无意义的题。数字后面同一行还有有效内容时，别把那一行丢掉。

### 3、拆分一行、补零和保留小数

```cpp
string line = "12  7  9";
istringstream in(line);                 // 连续空格不影响按数读取
int x, sum = 0;
while (in >> x) sum += x;
cout << sum << '\n';                    // 28
cout << setfill('0') << setw(4) << 7 << setfill(' ') << '\n';  // 0007
cout << fixed << setprecision(2) << 1.0 / 4 << '\n'; // 0.25，保留两位小数
```

`setw` 通常只影响下一项，`fixed`、`setprecision` 和 `setfill` 会改变流的后续格式。输出数组时可先判断 `if (i) cout << ' ';`，再输出第 $i$ 项，避免末尾多空格。

### 4、什么时候要刷新输出？

普通题用 `'\n'`。关闭流同步后，避免混用 `cin/cout` 和 `scanf/printf`。交互题严格按题面协议，在发出询问后用 `endl` 或 `flush` 刷新，再等回复。若题面规定文件输入输出，按要求核对文件名、扩展名和大小写。

<a id="number"></a>

## 六、整数、浮点数和取模

### 1、为什么答案开了 long long 还会错？

```cpp
int a = 100000, b = 100000;
// long long bad = a * b;     // 两个 int 先相乘，超出 32 位有符号整数范围
long long good = 1LL * a * b; // 从第一次乘法就使用 long long
cout << good << '\n';         // 10000000000
vector<int> v = {2000000000, 2000000000};
cout << accumulate(v.begin(), v.end(), 0LL) << '\n'; // 初值决定累加类型
```

先估算最大中间值。若 $n=2\times10^5$，每个数的绝对值不超过 $10^9$，前缀和的绝对值就可能达到 $2\times10^{14}$。比较两个乘积时，若 `long long` 也放不下，在支持 GNU 扩展的环境可写 `(__int128)a * b < (__int128)c * d`。强制转换要放在可能溢出的运算之前。

### 2、向上取整、负数余数和循环下标

```cpp
long long a = 17, b = 5;            // a >= 0，b > 0
long long pages = a / b + (a % b != 0);  // 4，避免 a + b - 1 溢出
int x = -7, m = 5;                  // 模数必须为正
int r = x % m;                      // C++ 结果是 -2
if (r < 0) r += m;                  // 调整到 [0, m)，结果为 3
cout << pages << ' ' << r << '\n';
```

* `-7 / 3` 等于 `-2`，整数除法向零截断。要得到小数，用 `1.0 * a / b`。判断负奇数用 `x % 2 != 0`。
* 一个长度为 $n>0$ 的环从 $0$ 开始编号。向前走一步用 `(i + 1) % n`，向后可写 `i == 0 ? n - 1 : i - 1`。
* 取模可以穿过加、减、乘，普通整数除法不能直接这样做。例如 $8/2\bmod 5=4$，而先把 $8$ 对 $5$ 取余再整除 $2$ 只得到 $1$。

### 3、初值和无穷大

```cpp
vector<int> a = {-8, -3, -5};
int mx = a.front();                         // 已知非空，不能随意初始化为 0
for (int x : a) mx = max(mx, x);
const long long INF = numeric_limits<long long>::max() / 4;
vector<long long> dist(6, INF);
fill(dist.begin(), dist.end(), INF);        // 重新初始化整段
cout << mx << '\n';                         // -3
```

`memset(a, 1, sizeof a)` 会把每个**字节**填成 1。常见 4 字节 `int` 得到的是 16843009。给整数数组统一赋值推荐 `fill`。选择 `INF` 时保证它大于所有合法答案，转移前先跳过不可达状态，并检查加法是否会溢出。

### 4、浮点误差能避就避

* 单价精确到分，优先按整数分计算。输入 `"12.30"` 可以拆成 12 元和 30 分。若小数只有一位，`"12.3"` 应补成 `"12.30"`。
* 比较分母为正的 $\frac{a}{b}$ 与 $\frac{c}{d}$，可比较 $ad$ 与 $bc$，事先检查乘积范围。
* 确实需要浮点比较时，按题目的绝对或相对误差要求选容差。不要把“差小于某个数就相等”直接塞入 `sort` 比较器，可能破坏排序所需的传递性。
* 求整数平方用 `1LL * x * x`。`pow` 常用于浮点计算，整数幂需要精确值时优先用乘法或快速幂。

<a id="algo"></a>

## 七、常用算法函数，一行代码能省掉哪些循环？

```cpp
vector<int> a = {4, 2, 4, 1};
vector<int> id(a.size());
iota(id.begin(), id.end(), 0);           // 0 1 2 3
int p = (int)(max_element(a.begin(), a.end()) - a.begin());
cout << p << '\n';                       // 第一个最大值下标 0
cout << count(a.begin(), a.end(), 4) << '\n';   // 2
rotate(a.begin(), a.begin() + 1, a.end());      // 左移一位，2 4 1 4
sort(a.begin(), a.end());
a.erase(unique(a.begin(), a.end()), a.end());   // 1 2 4
a.erase(remove(a.begin(), a.end(), 2), a.end()); // 1 4
for (int x : a) cout << x << ' ';
cout << '\n';
```

**先想顺序要不要保留。** `unique` 只合并连续相等的元素，返回新逻辑末尾，`erase` 才真正改变长度。若要求保留第一次出现的顺序，例如 `4 2 4 1` 变成 `4 2 1`，可以边读边判断 `if (seen.insert(x).second) ans.push_back(x);`，其中 `seen` 是集合。

| 需求 | 写法 | 提醒 |
| --- | --- | --- |
| 最小值和最大值的位置 | `auto [lo, hi] = minmax_element(a.begin(), a.end());` | 非空时再解引用 |
| 是否已有序 | `is_sorted(a.begin(), a.end())` | 默认检查非降序 |
| 找第 $k$ 小的数 | `nth_element(a.begin(), a.begin()+k-1, a.end())` | $1\le k\le n$，读取 `a[k-1]`，两边不保证各自有序 |
| 最小的 $k$ 个数按升序输出 | `partial_sort(a.begin(), a.begin()+k, a.end())` | $0\le k\le n$，只保证前 $k$ 个有序 |
| 统计正数个数 | `count_if(a.begin(), a.end(), [](int x){ return x > 0; })` | 遍历一遍 |
| 判断两个区间是否有交集 | `max(l1, l2) <= min(r1, r2)` | 这里是闭区间，半开区间用严格小于 |

<a id="bs"></a>

## 八、二分查找与二分答案

### 1、先在有序数组上画两条线

对升序数组 `1 2 2 2 5` 查找 $2$。`lower_bound` 找到第一个大于等于 $2$ 的位置，`upper_bound` 找到第一个严格大于 $2$ 的位置。两下标之间恰好全是 $2$。

```cpp
vector<int> a = {1, 2, 2, 2, 5};
int x = 2;
auto L = lower_bound(a.begin(), a.end(), x);
auto R = upper_bound(a.begin(), a.end(), x);
cout << L - a.begin() << ' ' << R - a.begin() << '\n'; // 1 4
cout << R - L << '\n';                                // 出现 3 次
if (L != a.end() && *L == x) cout << "found\n";
```

| 要统计的数 | 数量 |
| --- | --- |
| $<x$ | `L - a.begin()` |
| $\le x$ | `R - a.begin()` |
| $>x$ | `a.end() - R` |
| $\ge x$ | `a.end() - L` |
| 落在 $[u,v]$，其中 $u\le v$ | `upper_bound(a.begin(), a.end(), v) - lower_bound(a.begin(), a.end(), u)` |

找不到时，返回值可能等于 `end()`，不要直接解引用。若没有 $x$，则 `L == R`。降序排列时，查找也要传入相同的比较规则。

### 2、二分答案，先写清楚 true 在哪一边

**例**　包裹重量依次为 `3 2 2 4 1`，按顺序分成至多 $3$ 天运完，每天容量相同。最少需要多大的容量？

容量为 $4$ 时，最少也要分成 `[3] [2,2] [4] [1]` 四天。容量为 $5$ 时，可分成 `[3,2] [2] [4,1]` 三天。能用 $5$ 运完，就一定能用更大的容量运完。因此要找第一个可行值。

```cpp
// 前提：重量非负，数组非空，days >= 1，总重量能用 long long 保存
long long minCapacity(const vector<int>& w, int days) {
    long long l = *max_element(w.begin(), w.end()); // 至少装得下最重的一件
    long long r = accumulate(w.begin(), w.end(), 0LL); // 一天全装下，保证可行
    auto ok = [&](long long cap) {
        int used = 1;
        long long load = 0;
        for (int x : w) {
            if (load + x > cap) {            // 当天装不下，再开新的一天
                ++used;
                load = 0;
            }
            load += x;                        // 换天后别漏掉这一件
        }
        return used <= days;
    };
    while (l < r) {
        long long mid = l + (r - l) / 2;
        if (ok(mid)) r = mid;                 // mid 本身可能就是答案
        else l = mid + 1;
    }
    return l;
}
```

**为什么尽量装满？** 第一天尽量装，可以运走最长的前缀。其他方案第一天运走的包裹不会更多。以后每天都这样做，运走的前缀长度也不会落后。每次判断 $O(n)$，二分次数取决于搜索区间长度。

**找最后一个可行值**　若可行性从真变假，且左端保证可行，非负闭区间内可用 `mid = r - (r - l) / 2` 向上取中点。可行就令 `l = mid`，否则令 `r = mid - 1`。只剩两个数时手算一轮，检查区间有没有缩小。

<a id="rank"></a>

## 九、离散化与原下标

**例**　$n$ 很小，数值却可能达到 $10^9$。如果只关心出现次数和大小关系，把出现过的值重新编号即可。

```cpp
vector<int> a = {1000000000, -7, 20, -7};
vector<int> vals = a;                        // 保留 a 的原顺序
sort(vals.begin(), vals.end());
vals.erase(unique(vals.begin(), vals.end()), vals.end()); // -7 20 1000000000
vector<int> cnt(vals.size());
for (int x : a) {
    int id = (int)(lower_bound(vals.begin(), vals.end(), x) - vals.begin());
    ++cnt[id];
    cout << id << ' ';                       // 2 0 1 0
}
cout << '\n';
```

根据编号用 `vals[id]` 取回原值。$-7$ 和 $20$ 的排名差是 $1$，实际距离是 $27$。求线段覆盖长度时用原坐标作差。若询问值可能没有出现过，`lower_bound` 得到的是插入位置，要先检查是否真的相等。

<a id="range"></a>

## 十、区间问题，少做重复计算

### 1、先把下标统一

| 题目中的区间 | 长度 | 对应操作 |
| --- | --- | --- |
| 从 1 开始的闭区间 $[l,r]$ | $r-l+1$ | `s[r] - s[l-1]`，其中 `s[i]` 表示前 $i$ 项之和 |
| 从 0 开始的闭区间 $[l,r]$ | $r-l+1$ | `s[r+1] - s[l]` |
| 从 0 开始的半开区间 $[l,r)$ | $r-l$ | `s[r] - s[l]` |

**下面两个例子都按题面从 1 开始的闭区间操作。**

```cpp
vector<int> a = {0, 3, 1, 4, 1, 5};          // a[0] 占位
int n = (int)a.size() - 1;
vector<long long> s(n + 1), d(n + 2);
for (int i = 1; i <= n; ++i) s[i] = s[i-1] + a[i];
int l = 2, r = 4;
cout << s[r] - s[l-1] << '\n';               // 1 + 4 + 1 = 6

d[l] += 3;                                    // 从 l 开始增加 3
d[r+1] -= 3;                                  // 从 r+1 开始取消这次增加
long long add = 0;
for (int i = 1; i <= n; ++i) {
    add += d[i];
    cout << a[i] + add << ' ';                // 3 4 7 4 5
}
cout << '\n';
```

这里的差分数组只记录**新增量**。若初始化成原数组的相邻差，前缀还原后就是最终值，不能再加一遍原数组。若修改和查询频繁交错，可根据操作选择树状数组或线段树。

### 2、二维前缀和，先减两条边，再补回重叠的角

设 $S_{i,j}$ 表示从 $(1,1)$ 到 $(i,j)$ 的矩形和，第 $0$ 行和第 $0$ 列补零。

* 建表用 $S_{i,j}=S_{i-1,j}+S_{i,j-1}-S_{i-1,j-1}+a_{i,j}$。
* 查询左上角 $(x_1,y_1)$ 到右下角 $(x_2,y_2)$ 的闭矩形，答案为 $S_{x_2,y_2}-S_{x_1-1,y_2}-S_{x_2,y_1-1}+S_{x_1-1,y_1-1}$。
* 二维差分给同一矩形加 $v$，依次在 $(x_1,y_1)$、$(x_2+1,y_1)$、$(x_1,y_2+1)$、$(x_2+1,y_2+1)$ 写入增量 $+v,-v,-v,+v$，最后做二维前缀和。

### 3、只删一个元素，试试前后缀合并

**例**　删掉一个正整数，使剩余数的最大公约数尽量大。每次删除后重扫一遍要重复计算很多次。先把左边和右边分别算好，删除中间元素时合并两段即可。

```cpp
vector<int> a = {6, 10, 15};                  // 本例改用 0 下标，至少两个数
int n = (int)a.size();
vector<int> pre(n + 1, 0), suf(n + 1, 0);
for (int i = 0; i < n; ++i) pre[i+1] = gcd(pre[i], a[i]);
for (int i = n-1; i >= 0; --i) suf[i] = gcd(suf[i+1], a[i]);
int ans = 0;
for (int i = 0; i < n; ++i) ans = max(ans, gcd(pre[i], suf[i+1]));
cout << ans << '\n';                          // 5，删掉 6
```

空段用 $0$，因为 $\gcd(0,x)=x$。同样的思路也适合“除了自己以外的乘积”，空段初值要改成 $1$。

<a id="window"></a>

## 十一、双指针、滑动窗口与单调结构

### 1、最长连续段的和不超过 K

前提是数组元素非负，且 $K\ge0$。右端向右移动，和不会变小。若超出上限，左端右移直到合法。每个元素最多进出窗口各一次。

```cpp
int longest(const vector<int>& a, long long K) {
    int l = 0, ans = 0;
    long long sum = 0;
    for (int r = 0; r < (int)a.size(); ++r) {
        sum += a[r];
        while (sum > K) sum -= a[l++];
        ans = max(ans, r - l + 1);
    }
    return ans;
}
```

**反例**　`a = {5, -3}, K = 2`。读到 5 就把它扔掉，会错过总和恰好为 2 的整段。含负数时，先改写成前缀和的关系，再判断能否用有序结构或其他方法。

**换个问法**　满足上述非负条件时，若要求合法非空子段的**个数**，每次把 `r - l + 1` 加到 `long long` 答案中。原因是以 $r$ 结尾时，从 $l$ 到 $r$ 的每个起点都合法，更早的起点都不合法。

### 2、固定长度窗口的最大值

```cpp
// 约定 1 <= k <= a.size()
vector<int> windowMax(const vector<int>& a, int k) {
    deque<int> q;                               // 存下标，队首到队尾的值严格递减
    vector<int> ans;
    for (int i = 0; i < (int)a.size(); ++i) {
        while (!q.empty() && q.front() <= i-k) q.pop_front(); // 已过期
        while (!q.empty() && a[q.back()] <= a[i]) q.pop_back(); // 更小或相等且更早
        q.push_back(i);
        if (i >= k-1) ans.push_back(a[q.front()]);
    }
    return ans;
}
```

`a = {4, 4, 2, 5}, k = 2` 的答案是 `4 4 5`。相等时保留新的 4，它更晚过期。如果要输出最靠左的最大值下标，队尾比较应改为严格小于。

### 3、找右边第一个严格更大的数

```cpp
vector<int> a = {2, 2, 5, 1};
vector<int> ans(a.size(), -1), stk;             // -1 代表右边没有更大值
for (int i = 0; i < (int)a.size(); ++i) {
    while (!stk.empty() && a[stk.back()] < a[i]) {
        ans[stk.back()] = i;                    // i 第一次解决这个位置
        stk.pop_back();
    }
    stk.push_back(i);
}
for (int x : ans) cout << x << ' ';             // 2 2 -1 -1，输出的是下标
cout << '\n';
```

栈里放的是还没找到答案的位置。这个从左向右的写法中，若要求“右边第一个大于等于它的数”，改成 `<=`。不要脱离遍历方向死记比较符号。

<a id="bit"></a>

## 十二、位运算与状态压缩

### 1、把一个整数当作集合

约定从最低位开始，第 $k$ 位代表编号为 $k$ 的元素。下面用 `unsigned long long`，要求 $0\le k<64$。

```cpp
unsigned long long s = 0;
int k = 3;
s |= 1ULL << k;                             // 加入 3，s 变成 8
bool has = ((s >> k) & 1ULL) != 0;          // 判断 3 是否在集合中
s ^= 1ULL << 1;                             // 翻转第 1 位，s 变成 10
cout << has << ' ' << __builtin_popcountll(s) << '\n'; // 1 2
if (s != 0) cout << __builtin_ctzll(s) << '\n';       // 最低的 1 位于第 1 位
s &= ~(1ULL << k);                          // 删除 3，s 只剩 2
```

* `1 << 40` 在常见 32 位 `int` 下移位越界，改用 `1ULL << 40`。移位数必须非负且小于左操作数的位宽。
* `s & (s - 1)` 去掉最低的一个 1。判断正整数是否为 2 的幂，可写 `s != 0 && (s & (s - 1)) == 0`。
* `s & -s` 取最低位的 1 所代表的数值，常叫 `lowbit`。例如 $12=(1100)_2$，结果是 $4$。这里使用无符号类型。
* `__builtin_popcountll` 与 `__builtin_ctzll` 是 GNU 环境常用内建函数。后者不能传入 0。
* 异或满足 $x\oplus x=0$、$x\oplus0=x$。若只有一个数出现奇数次，其余数都出现偶数次，全部异或就能找到它。

### 2、枚举一个集合的所有子集

```cpp
unsigned mask = 0b1010;                    // 集合 {1, 3}
for (unsigned sub = mask; ; sub = (sub - 1) & mask) {
    cout << sub << ' ';                     // 10 8 2 0，含空集
    if (sub == 0) break;                    // 否则又回到 mask
}
cout << '\n';
```

若集合中有 $k$ 个元素，就有 $2^k$ 个子集。若外层还枚举 $n$ 个元素的所有集合，内层再枚举各自子集，总次数为 $3^n$。每个元素有三种去处，分别是集合外、只在外层集合中、也在内层子集中。

### 3、bitset 一次更新一批可达状态

```cpp
bitset<101> can;                            // 只记录总和 0 到 100
can[0] = 1;                                 // 一个数也不选
for (int w : {2, 3, 7}) can |= can << w;    // 保留不选的状态，合并选 w 的状态
cout << can[5] << ' ' << can[6] << '\n';    // 1 0
```

只适合这里的非负整数重量。左移超出位数的部分会被丢弃。这个方法回答“能否凑出”，无法从一个布尔位直接得到方案数。

<a id="math"></a>

## 十三、数学题的常用化简

### 1、枚举约数时只枚举较小的一个

```cpp
vector<long long> divisors(long long n) {   // n > 0
    vector<long long> d;
    for (long long i = 1; i <= n / i; ++i) { // 等价于 i*i <= n，避免乘法溢出
        if (n % i != 0) continue;
        d.push_back(i);
        if (i != n / i) d.push_back(n / i); // 完全平方数的平方根只加一次
    }
    sort(d.begin(), d.end());
    return d;
}
```

用 $1$、$13$、$36$ 三个数测试，约数个数依次为 $1,2,9$。判断素数时，先排除 $n<2$，从 $2$ 开始试除。若要对同一上界内的大量数字判素，可以预处理筛表。

### 2、最大公约数、最小公倍数与分数约分

```cpp
long long a = 12, b = 18;                   // 这里假设 a、b 非负
long long g = gcd(a, b);
long long l = (g == 0 ? 0 : a / g * b);    // 先除再乘，结果仍须能放下
cout << g << ' ' << l << '\n';              // 6 36
if (b != 0) cout << a/g << '/' << b/g << '\n'; // 2/3
```

C++17 也可用 `std::lcm`，要确保结果能被相应类型表示。多个数的最大公约数可以从 $0$ 开始逐个合并。

### 3、快速幂，把指数拆成二进制

```cpp
// e >= 0，1 <= mod <= 2,000,000,000，故两个余数相乘可用 long long
long long modPow(long long a, long long e, long long mod) {
    a %= mod;
    if (a < 0) a += mod;
    long long ans = 1 % mod;                 // 照顾 e=0、mod=1
    while (e > 0) {
        if (e & 1LL) ans = ans * a % mod;    // 当前二进制位是 1
        a = a * a % mod;                     // 下一位对应的幂翻倍
        e >>= 1;
    }
    return ans;
}
```

例如 $3^{13}=3^8\times3^4\times3^1$。每一轮指数减半，正指数时需要 $O(\log(e+1))$ 次乘法，指数为零时直接返回。

### 4、遇到“所有数对”，试试按贡献计数

**例**　数组 `1 3 6` 中，两两绝对差之和为 $2+5+3=10$。升序排列后，处理 $a_i$ 时，左边的 $i$ 个数都不大于它。它与左侧所有数的差之和就是 $i\cdot a_i-\sum_{j<i}a_j$。

```cpp
vector<int> a = {6, 1, 3};
sort(a.begin(), a.end());
long long pre = 0, ans = 0;
for (int i = 0; i < (int)a.size(); ++i) {
    ans += 1LL * i * a[i] - pre;             // 先算贡献
    pre += a[i];                             // 再加入当前数
}
cout << ans << '\n';                         // 10
```

另一种常见贡献是“所有连续子数组的和”。从 $1$ 开始编号时，第 $i$ 项有 $i$ 个左端点和 $n-i+1$ 个右端点可选，所以它共出现 $i(n-i+1)$ 次。要估算**最终总和**是否超出 `long long`。

### 5、坐标题的小技巧

* 只许上下左右走，空旷网格上两点的最少步数为 $\lvert x_1-x_2\rvert+\lvert y_1-y_2\rvert$。若允许八方向且每步代价相同，取两个坐标差绝对值的较大者。有障碍时需另外考虑绕行。
* 比较欧氏距离可比较平方和，省掉开平方。先提升类型再做减法，平方和仍要单独估算范围。
* 两个闭整数区间的交集点数为 $\max(0,\min(r_1,r_2)-\max(l_1,l_2)+1)$。求连续线段的交集**长度**时去掉 $+1$。

<a id="enum"></a>

## 十四、暴力枚举也有技巧

### 1、全排列从最小排列开始

```cpp
vector<int> a = {2, 1, 1};
sort(a.begin(), a.end());
do {
    for (int x : a) cout << x;
    cout << '\n';                            // 112、121、211
} while (next_permutation(a.begin(), a.end()));
```

先排序可以从最小字典序开始。用 `do ... while` 保证第一个排列也被处理。重复值会自然合并成不同的值排列。若同值物品带有不同身份，就要枚举编号。

### 2、少枚举一重循环

| 原来想怎么做 | 可以利用的条件 | 改法 |
| --- | --- | --- |
| 枚举 $x,y,z$，要求 $x+y+z=S$ | 前两项决定第三项 | 算出 $z=S-x-y$，再验证其取值范围和出现次数 |
| 枚举无序数对 | $(i,j)$ 与 $(j,i)$ 等价 | 只枚举 $i<j$，同时排除自己与自己配对 |
| 每次从头统计某个值出现几次 | 只关心次数 | 先用数组或映射记录频率，$c$ 个相同元素贡献 $c(c-1)/2$ 对 |
| 一条环形序列跨越末尾 | 跨界段可写成连续段 | 复制一份接在后面，只枚举前 $n$ 个起点，长度不超过 $n$ |
| 约 40 个物品，每件选或不选 | 两半的和可以合并 | 分成两组，各枚举约 $2^{20}$ 个子集和，再排序和二分匹配 |

### 3、搜索剪枝前先找反例

若剩下的数都非负，当前和已超过目标，继续选也不能降下来。若后面可能有负数，这条剪枝就不成立。回溯时把“做选择”和“撤销选择”写成对，防止上一条路径影响下一条路径。

```cpp
// a 非负，每个位置最多选一次。判断能否选出总和为 rest 的子集
bool pick(const vector<int>& a, int i, long long rest, vector<int>& path) {
    if (rest == 0) return true;               // 成功时保留所选下标
    if (rest < 0 || i == (int)a.size()) return false;
    path.push_back(i);
    if (pick(a, i + 1, rest - a[i], path)) return true;
    path.pop_back();                          // 选择失败，恢复现场
    return pick(a, i + 1, rest, path);        // 不选第 i 个
}
```

初次调用时 `i = 0`，`path` 为空。若两个不同方案到达相同的 $(i,rest)$，后续能否成功只取决于这两个量，可以记录已失败的状态。状态空间很大时先估内存。

<a id="graph"></a>

## 十五、图与搜索，先看边权再选队列

| 题目特征 | 首先考虑 | 关键检查 |
| --- | --- | --- |
| 求连通块或判断能否到达 | DFS / BFS | 非连通图要从每个未访问点重新开始 |
| 不断连边，并查询是否连通 | 并查集 | 普通并查集不能直接处理任意删边 |
| 每条边代价都为 1 | BFS | 入队即标记，避免重复入队 |
| 边权只有 0 和 1 | 0-1 BFS | 松弛成功后，0 权边放队首，1 权边放队尾 |
| 边权非负，单源最短路 | Dijkstra | 用小根堆，发现过期的距离就跳过 |
| 有向无环图上的依赖关系 | 拓扑排序 | 每次删除入度为 0 的点，处理数不足说明存在环 |
| 有负权边的一般图 | 视规模考虑 Bellman–Ford 等 | 先判断相关负环是否导致最短路不存在 |

### 1、BFS 同时还原最短路径

```cpp
// 邻接表 g 的顶点下标合法，s 是起点，t 是终点
vector<int> shortestPath(const vector<vector<int>>& g, int s, int t) {
    vector<int> dist(g.size(), -1), parent(g.size(), -1);
    queue<int> q;
    dist[s] = 0;
    q.push(s);
    while (!q.empty()) {
        int u = q.front();
        q.pop();
        if (u == t) break;
        for (int v : g[u]) {
            if (dist[v] != -1) continue;
            dist[v] = dist[u] + 1;            // 发现时就标记
            parent[v] = u;                   // 记住从谁走过来
            q.push(v);
        }
    }
    if (dist[t] == -1) return {};            // 空路径代表不可达
    vector<int> path;
    for (int v = t; v != -1; v = parent[v]) path.push_back(v);
    reverse(path.begin(), path.end());
    return path;                             // 点数减一才是边数
}
```

### 2、同一个 BFS，换一种建图方式

* **到最近的出口**　无向网格中，把所有出口同时设为距离 0 并入队。一次多源 BFS 就能算出所有格子到最近出口的步数。有向图求到终点的距离时，需先反向建边。
* **允许破墙一次**　同一个坐标，已经破墙和还没破墙的后续选择不同。要把状态扩成 `dist[x][y][used]`。用一个二维 `vis` 可能误删有用路径。
* **判断树的父子关系**　在无向树中从根出发，跳过父亲即可避免走回头路。普通无向图可能有环，还需要访问标记。
* **找最短路和最小生成树**　前者关注从起点到各点的距离，后者关注连通所有点所选边的总权值。读题时在“从哪里出发”和“总造价”下面画线。

### 3、堆里不能直接改距离怎么办？

把更新后的距离和点号重新压入堆。旧记录取出时，用当前的 `dist[u]` 判断是否仍有效。

```cpp
// 所有边权非负，合法最短距离小于 INF。g[u] 中每条边是 {终点, 权值}
vector<long long> dijkstra(const vector<vector<pair<int, int>>>& g, int s) {
    using State = pair<long long, int>;
    const long long INF = numeric_limits<long long>::max() / 4;
    vector<long long> dist(g.size(), INF);
    priority_queue<State, vector<State>, greater<State>> q;
    dist[s] = 0;
    q.push({0, s});
    while (!q.empty()) {
        auto [d, u] = q.top();                // 先复制，再弹出
        q.pop();
        if (d != dist[u]) continue;           // 已有更短的路，跳过旧记录
        for (auto [v, w] : g[u]) {
            if (d + w >= dist[v]) continue;
            dist[v] = d + w;
            q.push({dist[v], v});
        }
    }
    return dist;                              // 输出时按题意处理不可达点
}
```

<a id="dp"></a>

## 十六、贪心与动态规划

### 1、贪心想法怎么验证？

要在一间教室安排尽量多的活动。活动占用半开区间 $[l,r)$，上一场结束就可以开始下一场。

**先找反例。** 按开始时间最早选，遇到 $[1,10)$、$[2,3)$、$[3,4)$ 就只能选第一场。按结束时间最早选，可以安排后两场。

**再说理由。** 把一个最优方案的第一场换成结束最早的那场，后面的活动仍然放得下，活动数量也没减少。对剩下的时间重复同样的选择即可。若每场活动有不同收益，目标变成总收益最大，这个证明就失效了。

```cpp
vector<pair<int,int>> a = {{1,10}, {2,3}, {3,4}};
sort(a.begin(), a.end(), [](auto x, auto y) { return x.second < y.second; });
int last = numeric_limits<int>::lowest(), ans = 0;
for (auto [l, r] : a) {
    if (l < last) continue;
    last = r;
    ++ans;
}
cout << ans << '\n';                         // 2
```

### 2、动态规划先写四句话

1. **状态**　`dp[j]` 表示容量不超过 $j$ 时，最多能获得多少价值。
2. **初值**　允许什么都不选，所以每个位置初值为 0。
3. **转移**　不选保留原值。选一件重量 $w$、价值 $v$ 的物品，就从容量 $j-w$ 的答案加上 $v$ 转移过来。
4. **顺序与答案**　每件最多选一次，容量倒序。最后读取 `dp[V]`。

```cpp
int V = 4;
vector<pair<int, int>> items = {{2, 3}};     // 每件重量为正，格式为 {重量, 价值}
vector<long long> dp(V + 1, 0);
for (auto [w, v] : items) {
    for (int j = V; j >= w; --j) {
        dp[j] = max(dp[j], dp[j-w] + v);
    }
}
cout << dp[V] << '\n';                       // 只有一件，最多拿到 3
```

| 遍历方向 | 手算容量 2 和容量 4 | 对应模型 |
| --- | --- | --- |
| 从 4 到 2 | 算 `dp[4]` 时，`dp[2]` 还是 0，因此得到 3 | 0/1 背包，每件至多一次 |
| 从 2 到 4 | 先得到 `dp[2]=3`，再得到 `dp[4]=6` | 完全背包，每件可重复选 |

**若要求恰好装满**，改成只有 `dp[0]=0`，其他位置先设为不可达，转移前跳过不可达的来源。重量只有 2、容量为 3 时，应该报告无解。

### 3、组合数和排列数，为什么交换循环顺序会变？

用面值 $1,2$ 凑出 $3$，每种硬币数量不限。令 `f[0]=1`，其余初值为 0。

* 外层枚举硬币，内层金额递增，按固定面值顺序加入硬币。组合有 $1+1+1$、$1+2$，共 2 种。
* 外层枚举金额，内层枚举最后加入的硬币。顺序有区别，额外多出 $2+1$，共 3 种。

如果题目要求对方案数取模，每轮累加都要注意中间值范围。

---

<a id="case"></a>

## 十七、综合例题，从暴力到优化，再写一份对拍

### 1、题目与样例

给出 $n$ 个整数和一个整数 $K$，求有多少个**非空连续子数组**的和恰好等于 $K$。设 $1\le n\le 2\times10^5$，每个数以及 $K$ 的绝对值不超过 $10^9$。第一行输入 $n,K$，第二行输入 $n$ 个整数。

**样例输入**

```text
4 0
1 -1 1 -1
```

**样例输出**

```text
4
```

按 $1$ 开始编号，四个区间为 $[1,2]$、$[2,3]$、$[3,4]$、$[1,4]$。先手算，确认自己没有把“连续子数组”理解成“随意挑一些数”。

### 2、怎样一步步想到优化？

1. 枚举左右端点，每次重新求和会到 $O(n^3)$。固定左端点后，让右端点每伸长一步就累加一个数，可以降到 $O(n^2)$。把这个版本留下来，当作小数据的参考答案。
2. 有负数，窗口扩大时总和可能变小。改看前缀和，令 $S_0=0$，$S_r$ 表示前 $r$ 个数的和。
3. $S_r-S_{l-1}=K$ 等价于 $S_{l-1}=S_r-K$。固定右端点，就只需要知道前面出现过多少次 $S_r-K$。
4. 用 `map` 统计出现次数。每个右端点只查一次、更新一次，时间 $O(n\log n)$，额外空间 $O(n)$。

| 右端点 $r$ | 读入 | 当前前缀和 $S_r$ | 前面有几个 $S_r-K$ | 累计答案 |
| --- | --- | --- | --- | --- |
| 0 | 暂未读入 | 0 | 先记录一次空前缀 | 0 |
| 1 | 1 | 1 | 0 | 0 |
| 2 | −1 | 0 | 1 | 1 |
| 3 | 1 | 1 | 1 | 2 |
| 4 | −1 | 0 | 2 | 4 |

**为什么先查再加？** 若先把 $S_r$ 加入记录，$K=0$ 时就会把当前前缀与自己配对，算进一个空区间。最小反例是只有一个数 $0$，正确答案为 1，错误写法会得到 2。

### 3、可以直接运行的程序

下面一份代码有两种用法。正常编译时读入题目数据。练习时定义 `LOCAL`，改为运行固定用例和 10000 组随机对拍。出现不一致时，标准输出直接给出可复制的输入，诊断信息写入 `cerr`。

```cpp
#include <bits/stdc++.h>
using namespace std;
using ll = long long;

ll fast(const vector<int>& a, ll k) {
    map<ll, int> cnt;
    cnt[0] = 1;                              // 空前缀，照顾从第一项开始的区间
    ll s = 0, ans = 0;
    for (int x : a) {
        s += x;
        auto it = cnt.find(s - k);           // 先统计此前的所有合法起点
        if (it != cnt.end()) ans += it->second;
        ++cnt[s];                            // 再让当前前缀参与以后的匹配
    }
    return ans;
}

#ifdef LOCAL
ll slow(const vector<int>& a, ll k) {
    ll ans = 0;
    for (int l = 0; l < (int)a.size(); ++l) {
        ll sum = 0;
        for (int r = l; r < (int)a.size(); ++r) {
            sum += a[r];
            if (sum == k) ++ans;
        }
    }
    return ans;
}
#endif

int main() {
    ios::sync_with_stdio(false);
    cin.tie(nullptr);
#ifdef LOCAL
    assert(fast({0}, 0) == 1);
    assert(fast({1, -1, 1, -1}, 0) == 4);
    assert(fast({3, 3, 3}, 4) == 0);
    assert(fast(vector<int>(200000, 0), 0) == 20000100000LL);
    mt19937 rng(2026);                       // 固定种子，方便复现
    uniform_int_distribution<int> len(1, 12), val(-4, 4);
    for (int t = 1; t <= 10000; ++t) {
        int n = len(rng), k = val(rng);
        vector<int> a(n);
        for (int& x : a) x = val(rng);
        ll expected = slow(a, k), got = fast(a, k);
        if (expected != got) {
            cout << n << ' ' << k << '\n';
            for (int x : a) cout << x << ' ';
            cout << '\n';
            cerr << "round=" << t << " slow=" << expected
                 << " fast=" << got << '\n';
            return 1;
        }
    }
    cout << "OK\n";
#else
    int n;
    ll k;
    if (!(cin >> n >> k)) return 0;
    vector<int> a(n);
    for (int& x : a) cin >> x;
    cout << fast(a, k) << '\n';
#endif
    return 0;
}
```

### 4、怎么对拍？

把上面整个代码块保存为 `main.cpp`。以下命令适用于装有 GNU 编译器的 Linux 终端。使用 IDE 时，可在本地临时把 `#define LOCAL` 写在代码第一行，提交前去掉。

```bash
g++ -std=gnu++17 -O2 -DLOCAL main.cpp -o check
./check
```

输出 `OK` 表示这些测试中两种写法一致。可以把 `++cnt[s]` 移到查找之前试一次，观察哪条断言最先失败，再恢复正确顺序。对拍能帮你找反例，正确性还要靠前面的推导。

<a id="debug"></a>

## 十八、调试技巧，先找到第一个出错的位置

### 1、不同结果从哪里查起？

| 评测结果 | 优先检查 | 可以立刻做的事 |
| --- | --- | --- |
| CE 编译错误 | 第一条报错、括号、分号、编译标准 | 从第一处报错及其上一行看起，确认结构化绑定使用 C++17 |
| WA 答案错误 | 题意、相等时的处理、下标、溢出、多组清空 | 先造一个最小样例，手算每轮状态 |
| RE 运行错误 | 数组越界、空容器取值、除零、递归过深 | 在访问前写断言，尝试一条很长的链 |
| TLE 超时 | 死循环、总体复杂度、重复复制、反复清空 | 检查指针是否移动、二分是否缩小、函数参数是否按值复制 |
| MLE 超内存 | 大数组、状态数、节点总数、队列重复入队 | 按字节算峰值，再检查是否忘记标记已访问 |
| OLE 输出超限 | 调试输出、无限循环、重复输出 | 对照题面数输出行数，清理过程信息 |

### 2、只在本地打印关键变量

```cpp
vector<int> a = {4, 8, 2};
int i = 1;
#ifdef LOCAL
assert(0 <= i && i < (int)a.size());         // 先验证下标
cerr << "i=" << i << " a[i]=" << a[i] << '\n';
#endif
cout << a[i] << '\n';
```

* 二分打印 `l, mid, r, ok(mid)`，看哪一步丢失答案。若判断函数有副作用，先保存返回值，只调用一次。
* 动态规划打印小表，定位第一个与手算不同的格子。先看它依赖的几个状态是否正确。
* 搜索打印进入和退出时的路径长度，检查回溯后是否恢复。不要在 `assert` 里完成读入或修改变量，关闭断言后这些操作可能消失。
* 检查越界时，可以暂时把 `a[i]` 换成 `a.at(i)`。前提是 `a` 为 `vector` 等支持 `at` 的容器。

### 3、本地打开警告和运行时检查

在支持相应检查工具的 GNU 环境下，可以用下面的命令调试普通输入模式。保存样例到 `sample.in` 后运行。

```bash
g++ -std=gnu++17 -O1 -g -Wall -Wextra -Wshadow -D_GLIBCXX_ASSERTIONS -fsanitize=address,undefined -fno-omit-frame-pointer main.cpp -o debug
./debug < sample.in
```

警告能提示同名变量遮蔽、可疑比较等问题。运行时检查可帮助定位部分越界和有符号溢出。调试编译会增加时间或内存开销，估算提交性能时要使用接近评测环境的普通编译设置。

### 4、样例过了，再自己造这些数据

| 数据 | 专门检查什么 |
| --- | --- |
| 一个元素、一个点、区间 $l=r$ | 初值、循环是否执行、起点等于终点 |
| 全零、全负、全部相等 | 最大值初值、重复统计、严格与非严格比较 |
| 递增、递减、交替高低 | 单调栈连续弹出、边界始终在同一端 |
| 答案恰好在首项、末项、无解 | 二分左右边界、`end()` 和无解输出 |
| 第一组很大，第二组很小，再重复第一组 | 全局变量、容器和数组残留 |
| $1\times m$、$n\times1$、非正方形地图 | 行列写反、方向和越界 |
| 图不连通、重边、自环、长链 | 访问标记、不可达处理、递归深度，按题意选择合法情形 |
| 全部取允许的最大值，询问也取上限 | 溢出、内存、真实运行量 |

**找不到标准答案也能测。** 给数组每项加 $c$，区间和应增加“区间长度乘 $c$”。反转数组，连续子数组和为 $K$ 的个数应保持不变。给无向图新增一条非负权边，原本可达的两点最短距离不会增加。先确认变化后仍满足题目约束。

<a id="exam"></a>

## 十九、考场策略与交卷清单

### 1、读题时在草稿上写五行

| 写什么 | 以第十七节为例 |
| --- | --- |
| 输入与输出 | 给一个数组和 $K$，输出符合要求的连续子数组个数 |
| 关键词 | 连续、非空、恰好等于、允许负数 |
| 极限范围 | $n\le2\times10^5$，答案最多 $n(n+1)/2$，用 64 位整数 |
| 先能写出的办法 | 固定左端点，向右累加，$O(n^2)$ |
| 优化的依据 | 前缀和相减，统计之前出现的 $S_r-K$ |

**读题时特别注意**　子串通常要求连续，子序列通常只要求相对顺序不变。至少是 $\ge$，至多是 $\le$。方案数、最优值、输出一种方案是三个不同的要求。

### 2、卡住时的检查顺序

1. 看计分方式、子任务约束和提交规则。允许部分分时，先保留一份自己能验证的小范围正确程序。
2. 把暴力写成几重循环，圈出被重复计算的部分。重复求和试前缀和，重复找最值试堆或单调队列，重复访问相同状态试记忆化。
3. 正推难就从结果倒推。遇到多次删边且可离线处理，可以尝试倒序加边。离线排序询问时记下原编号，最后按原顺序输出。
4. 一道题长时间没有新进展，先记下当前结论和卡点，换一道能推进的题。回头时用最小样例重新验证假设。

### 3、交卷前最后一分钟

- [ ] 题号、文件名、语言标准、输入输出方式与题面一致。
- [ ] 单组和多组没有读反。每组答案、数组、邻接表和队列都正确初始化。
- [ ] 边界位置 $0$、$1$、$n$、$n+1$ 都有合理含义。取堆顶、栈顶和队首前保证非空。
- [ ] 乘法、前缀和、距离和计数的**中间结果**没有溢出。除数和模数合法。
- [ ] 比较符号和题意一致。无解、并列、重复、不可达时的输出已检查。
- [ ] 去掉本地重定向和调试开关，重新编译当前文件，跑一遍样例和自造边界数据。
- [ ] 确认最终提交的是刚测试过的版本，保留必要的换行、空格和小数位。

### 4、赛后复盘，一道错题留下一条能复用的经验

| 记录项 | 示例 |
| --- | --- |
| 当时是怎么想的 | 以为统计前缀和时，先插入还是先查询都一样 |
| 能复现的最小数据 | $n=1$，$K=0$，数组只有一个 $0$ |
| 正确答案与错误答案 | 应为 1，程序输出 2 |
| 错在哪里 | 当前前缀和与自己配对，多算了长度为 0 的区间 |
| 下次怎样提前发现 | 写清楚容器存的是哪些下标，专门测一次 $K=0$ |

> **练习建议**　先自己写出第十七节的暴力版本，再关掉讲义写优化版。最后把“求个数”改成“求最长长度”，想一想每个前缀和值应该保留哪一次出现的位置。要让右端点固定时长度最大，就要保留最早的那个位置。

