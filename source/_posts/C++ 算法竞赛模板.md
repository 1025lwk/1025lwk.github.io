---
title: C++ 算法竞赛模板
date: 2025/11/1 19:56:26 
description: "算法竞赛常用代码模板合集：快读、STL、二分、前缀和、排序等，比赛时可直接套用。"

sticky: 1
categories:
  - "算法与数据结构"
  - "算法模板"
tags:
  - 算法
cover: /img/posts/algorithms.jpg
---


## 首先声明！！！
---

* 1、内容为本人常使用的算法竞赛模板；
* 2、如有使用注明出处；
* 3、如有改进地方欢迎批评指正；

---



# * 常用竞赛模板

> 本文将原稿中的所有算法模板与新增模板统一编排；能对应洛谷“【模板】”题目的，优先给出题号与链接。原稿中的每类代码均补充注释，发现原代码存在边界、类型或语法问题时一并修正。
>
> **难度说明：** 按洛谷现行难度档次排序：普及− → 普及 → 普及+/提高− → 提高 → 提高+/省选−。本次最高收录到“提高+/省选−”（蓝色档），不收录“省选/NOI−”及以上题目。洛谷难度属于训练参考，题目难度可能调整，实际学习时以题目页面显示为准。
>
> **代码说明：** 以下代码以 C++17 为标准，尽量提供可独立运行的模板。数组大小、字符集、模数和数据范围需要根据具体题目调整。涉及递归的图论模板，若数据可能形成极深链，需留意递归栈空间。

### 本节目录

| 难度 | 算法知识点 | 洛谷模板题 |
|---|---|---|
| 普及− | 快速幂、字符串哈希、线性筛素数 | [P1226](https://www.luogu.com.cn/problem/P1226)、[P3370](https://www.luogu.com.cn/problem/P3370)、[P3383](https://www.luogu.com.cn/problem/P3383) |
| 普及 | 并查集、堆、单调栈、Trie、最小生成树、Dijkstra、负环、乘法逆元、ST 表、LCA | [P3367](https://www.luogu.com.cn/problem/P3367)、[P3378](https://www.luogu.com.cn/problem/P3378)、[P5788](https://www.luogu.com.cn/problem/P5788)、[P8306](https://www.luogu.com.cn/problem/P8306)、[P3366](https://www.luogu.com.cn/problem/P3366)、[P4779](https://www.luogu.com.cn/problem/P4779)、[P3385](https://www.luogu.com.cn/problem/P3385)、[P3811](https://www.luogu.com.cn/problem/P3811)、[P3865](https://www.luogu.com.cn/problem/P3865)、[P3379](https://www.luogu.com.cn/problem/P3379) |
| 普及+/提高− | 树状数组、KMP、线段树、强连通分量、割点、二分图匹配、矩阵快速幂、Nim 游戏 | [P3374](https://www.luogu.com.cn/problem/P3374)、[P3368](https://www.luogu.com.cn/problem/P3368)、[P3375](https://www.luogu.com.cn/problem/P3375)、[P3372](https://www.luogu.com.cn/problem/P3372)、[P3373](https://www.luogu.com.cn/problem/P3373)、[P3387](https://www.luogu.com.cn/problem/P3387)、[P3388](https://www.luogu.com.cn/problem/P3388)、[P3386](https://www.luogu.com.cn/problem/P3386)、[P3390](https://www.luogu.com.cn/problem/P3390)、[P2197](https://www.luogu.com.cn/problem/P2197) |
| 提高 | Manacher、组合数/Lucas、exgcd、扩展欧拉、二维凸包与计算几何、欧拉/莫比乌斯函数、整数分块、容斥、期望记忆化搜索 | [P3805](https://www.luogu.com.cn/problem/P3805)、[P3807](https://www.luogu.com.cn/problem/P3807)、[P5656](https://www.luogu.com.cn/problem/P5656)、[P5091](https://www.luogu.com.cn/problem/P5091)、[P2742](https://www.luogu.com.cn/problem/P2742)、[P4316](https://www.luogu.com.cn/problem/P4316) |
| 提高+/省选− | AC 自动机、自适应辛普森积分 | [P3808](https://www.luogu.com.cn/problem/P3808)、[P4525](https://www.luogu.com.cn/problem/P4525) |

---

# 一、普及−：基础数论与字符串算法

## 1. 快速幂（P1226）

题目：[P1226 【模板】快速幂](https://www.luogu.com.cn/problem/P1226)

**算法用途：** 快速计算 $a^b\bmod p$，适用于指数很大的幂运算。

**核心思想：** 将指数 $b$ 进行二进制拆分。若当前二进制位为 $1$，就把当前的底数乘入答案；每次循环将底数平方，并将指数右移一位。

普通连乘需要 $O(b)$ 次乘法，快速幂只需要 $O(\log b)$ 次乘法。

```cpp
#include <bits/stdc++.h>
using namespace std;
using ll = long long;

// 计算 a^b mod p
ll qpow(ll a, ll b, ll p) {
    ll ans = 1 % p;          // 任何数的 0 次幂为 1
    a %= p;                  // 先把底数缩小到模数范围内

    while (b > 0) {
        if (b & 1) ans = ans * a % p; // 当前二进制位为 1，乘入答案
        a = a * a % p;                // 底数平方，准备处理下一位
        b >>= 1;                      // 指数除以 2
    }
    return ans;
}

int main() {
    ios::sync_with_stdio(false);
    cin.tie(nullptr);

    ll a, b, p;
    cin >> a >> b >> p;
    cout << a << "^" << b << " mod " << p << "=" << qpow(a, b, p) << '\n';
    return 0;
}
```

**注意事项：** 当 $p$ 接近 $2^{31}$ 时，两个模数范围内的数相乘可能超过 `int`，应使用 `long long`。若模数更大，乘法可能仍会溢出，需要使用 `__int128`。

---

## 2. 字符串哈希（P3370）

题目：[P3370 【模板】字符串哈希](https://www.luogu.com.cn/problem/P3370)

**算法用途：** 将字符串映射成整数，快速比较字符串是否相同，常用于子串比较和去重。

**核心思想：** 将字符串看成一个多项式，逐字符计算哈希值。哈希存在碰撞风险，下面使用双模数降低碰撞概率。

```cpp
#include <bits/stdc++.h>
using namespace std;
using ll = long long;
using Hash = pair<ll, ll>;

const ll MOD1 = 1000000007;
const ll MOD2 = 1000000009;
const ll BASE = 131;

Hash get_hash(const string &s) {
    ll h1 = 0, h2 = 0;
    for (unsigned char c : s) {
        h1 = (h1 * BASE + c + 1) % MOD1;
        h2 = (h2 * BASE + c + 1) % MOD2;
    }
    return {h1, h2}; // 两个模数下的哈希值组成一对
}

int main() {
    ios::sync_with_stdio(false);
    cin.tie(nullptr);

    int n;
    cin >> n;
    vector<Hash> h(n);
    for (int i = 0; i < n; i++) {
        string s;
        cin >> s;
        h[i] = get_hash(s);
    }

    sort(h.begin(), h.end());
    cout << unique(h.begin(), h.end()) - h.begin() << '\n';
    return 0;
}
```

**注意事项：** 双哈希只能大幅降低碰撞概率，不能从数学上保证绝不碰撞。若题目允许直接使用 `set<string>` 且效率足够，也可以使用字符串本身去重。

## 3. 线性筛素数（P3383）

题目：[P3383 【模板】线性筛素数](https://www.luogu.com.cn/problem/P3383)

**算法用途：** 在较大范围内快速筛出所有素数。

**核心思想：** 每个合数只由它的最小质因子筛掉一次，因此整体复杂度为 $O(n)$。

```cpp
#include <bits/stdc++.h>
using namespace std;

int main() {
    ios::sync_with_stdio(false);
    cin.tie(nullptr);

    int n, q;
    cin >> n >> q;

    vector<bool> is_composite(n + 1, false); // true 表示合数
    vector<int> primes;

    for (int i = 2; i <= n; i++) {
        if (!is_composite[i]) primes.push_back(i); // i 没被筛掉，说明是质数

        // 用已经找到的质数筛掉 i 的合数
        for (int p : primes) {
            if (1LL * i * p > n) break; // 防止乘法越界，并且不超过筛选范围
            is_composite[i * p] = true;
            if (i % p == 0) break;      // 保证每个合数只被最小质因子筛一次
        }
    }

    while (q--) {
        int k;
        cin >> k;
        cout << primes[k - 1] << '\n'; // 第 k 小的素数，数组下标从 0 开始
    }
    return 0;
}
```

**时间复杂度：** $O(n)$。注意该模板需要保存筛出的素数，空间复杂度为 $O(n)$。

# 二、普及：基础数据结构、图论与数论

## 1. 并查集（P3367）

题目：[P3367 【模板】并查集](https://www.luogu.com.cn/problem/P3367)

**算法用途：** 维护若干个互不相交的集合，支持合并两个集合、查询两个元素是否属于同一集合。

**核心思想：** `fa[x]` 表示节点 $x$ 的父节点。若 `fa[x] == x`，说明 $x$ 是所在集合的代表元。路径压缩可以让查找经过的节点直接指向代表元；按大小合并可以减少树高。

```cpp
#include <bits/stdc++.h>
using namespace std;
const int N = 100010;

int fa[N], sz[N];

// 初始化：每个元素单独属于一个集合
void init(int n) {
    for (int i = 1; i <= n; i++) {
        fa[i] = i;
        sz[i] = 1;
    }
}

// 查找 x 所在集合的代表元，同时进行路径压缩
int find(int x) {
    if (fa[x] != x) fa[x] = find(fa[x]);
    return fa[x];
}

// 合并 x、y 所在的两个集合
void merge_set(int x, int y) {
    x = find(x);
    y = find(y);
    if (x == y) return;      // 已经属于同一集合，不需要合并

    if (sz[x] < sz[y]) swap(x, y); // 小集合挂到大集合下面
    fa[y] = x;
    sz[x] += sz[y];
}

int main() {
    ios::sync_with_stdio(false);
    cin.tie(nullptr);

    int n, m;
    cin >> n >> m;
    init(n);

    while (m--) {
        int op, x, y;
        cin >> op >> x >> y;
        if (op == 1) {
            merge_set(x, y);
        } else {
            cout << (find(x) == find(y) ? "Y" : "N") << '\n';
        }
    }
    return 0;
}
```

**时间复杂度：** 路径压缩 + 按大小合并后，单次操作的均摊复杂度近似为 $O(1)$，严格表示为 $O(\alpha(n))$。

## 2. 堆 / 优先队列（P3378）

题目：[P3378 【模板】堆](https://www.luogu.com.cn/problem/P3378)

**算法用途：** 动态维护集合中的最大值或最小值，常用于贪心、任务调度、最短路和多路归并。

**核心思想：** C++ STL 的 `priority_queue` 默认是大根堆，堆顶是最大值；使用 `greater<int>` 可以得到小根堆，堆顶是最小值。

```cpp
#include <bits/stdc++.h>
using namespace std;

int main() {
    ios::sync_with_stdio(false);
    cin.tie(nullptr);

    // greater<int> 表示小根堆：堆顶始终是当前最小值
    priority_queue<int, vector<int>, greater<int>> q;

    int n;
    cin >> n;
    while (n--) {
        int op;
        cin >> op;

        if (op == 1) {
            int x;
            cin >> x;
            q.push(x);       // 插入元素，复杂度 O(log n)
        } else if (op == 2) {
            if (!q.empty()) q.pop(); // 删除堆顶最小值
        } else if (op == 3) {
            if (!q.empty()) cout << q.top() << '\n'; // 查询最小值
        }
    }
    return 0;
}
```

**常用写法（下面是声明片段，需放在包含 `<bits/stdc++.h>` 和 `using namespace std;` 的程序中）：**

```cpp
#include <bits/stdc++.h>
using namespace std;

priority_queue<int> big; // 大根堆，默认写法：top() 返回最大值
priority_queue<int, vector<int>, greater<int>> small; // 小根堆：top() 返回最小值

// 使用示例：
// big.push(5); big.push(2); cout << big.top();   // 输出 5
// small.push(5); small.push(2); cout << small.top(); // 输出 2
```

**注意事项：** `top()` 只负责查看堆顶，不会删除元素；删除需要调用 `pop()`。调用 `top()` 或 `pop()` 前应确认队列非空。

## 3. 单调栈（P5788）

题目：[P5788 【模板】单调栈](https://www.luogu.com.cn/problem/P5788)

**算法用途：** 快速求每个元素左侧或右侧第一个比它大（或小）的元素。

**核心思想：** 栈中只保留仍然可能成为答案的下标，并维护栈内对应数值的单调性。对于“右边第一个更大元素”，从右向左扫描，弹出所有小于等于当前值的元素，剩余栈顶就是答案。

```cpp
#include <bits/stdc++.h>
using namespace std;
const int N = 3000010;

int a[N], ans[N];
int main() {
    ios::sync_with_stdio(false);
    cin.tie(nullptr);

    int n;
    cin >> n;
    for (int i = 1; i <= n; i++) cin >> a[i];

    stack<int> st; // 保存下标，而不是直接保存数值
    for (int i = n; i >= 1; i--) {
        // 栈顶对应的值 <= a[i]，它不可能成为 i 的“右侧第一个更大值”
        while (!st.empty() && a[st.top()] <= a[i]) st.pop();

        // 此时栈顶就是右侧第一个比 a[i] 大的元素下标
        ans[i] = st.empty() ? 0 : st.top();
        st.push(i); // 当前下标加入栈，供左侧元素使用
    }

    for (int i = 1; i <= n; i++) cout << ans[i] << ' ';
    cout << '\n';
    return 0;
}
```

**时间复杂度：** $O(n)$。每个下标最多入栈一次、出栈一次。

**变化：** 若求“右侧第一个更小值”，将弹出条件改为 `a[st.top()] >= a[i]`。若求左侧答案，可改为从左向右扫描。

## 4. 字典树 / Trie（P8306）

题目：[P8306 【模板】字典树 / Trie](https://www.luogu.com.cn/problem/P8306)

**算法用途：** 高效存储大量字符串，支持字符串前缀查询、单词查询等操作。

**核心思想：** 每个节点代表一个字符串前缀，从根节点出发，沿字符边向下走。节点 `pass` 记录有多少个插入的字符串经过该节点，因此查询字符串是否为多少个单词的前缀时，返回对应节点的 `pass`。

P8306 字符集包含数字、大写字母和小写字母。为了避免每个节点固定开 62 个整数造成较大的空间浪费，下面使用有序边表存储每个节点的子节点。

```cpp
#include <bits/stdc++.h>
using namespace std;

// 将数字、大写字母、小写字母映射为 0~61
int code(char c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'A' && c <= 'Z') return c - 'A' + 10;
    return c - 'a' + 36;
}

struct Node {
    // first：字符编号；second：对应子节点编号。按字符编号递增保存
    vector<pair<int, int>> son;
    int pass = 0; // 有多少个已插入字符串经过该节点
};

vector<Node> tr;

// 找到节点 u 的字符 c 对应的子节点；不存在时创建
int get_child(int u, int c) {
    auto &v = tr[u].son;
    auto it = lower_bound(v.begin(), v.end(), make_pair(c, -1));
    if (it != v.end() && it->first == c) return it->second;

    int id = (int)tr.size();
    v.insert(it, {c, id});
    tr.emplace_back(); // 调用前需 reserve 足够容量，避免 tr 扩容导致引用失效
    return id;
}

void insert_word(const string &s) {
    int u = 0;
    for (char c : s) {
        u = get_child(u, code(c));
        tr[u].pass++;
    }
}

int query_prefix(const string &s) {
    int u = 0;
    for (char c : s) {
        int x = code(c);
        auto &v = tr[u].son;
        auto it = lower_bound(v.begin(), v.end(), make_pair(x, -1));
        if (it == v.end() || it->first != x) return 0;
        u = it->second;
    }
    return tr[u].pass;
}

int main() {
    ios::sync_with_stdio(false);
    cin.tie(nullptr);

    int T;
    cin >> T;
    while (T--) {
        int n, q;
        cin >> n >> q;
        vector<string> words(n);
        size_t total_len = 0;
        for (string &s : words) {
            cin >> s;
            total_len += s.size();
        }

        tr.clear();
        tr.reserve(total_len + 1); // 最多创建“总字符数 + 根节点”个节点
        tr.emplace_back();
        for (const string &s : words) insert_word(s);

        while (q--) {
            string s;
            cin >> s;
            cout << query_prefix(s) << '\n';
        }
    }
    return 0;
}
```

**时间复杂度：** 每个字符在对应节点的子边中二分查找，单次字符操作为 $O(\log 62)$，总复杂度近似 $O(L\log 62)$，其中 $L$ 为字符串总长度。

## 5. 最小生成树——Kruskal（P3366）

题目：[P3366 【模板】最小生成树](https://www.luogu.com.cn/problem/P3366)

**算法用途：** 在一个连通无向带权图中，选择若干条边连接所有点，使总边权最小。

**核心思想：** 将边按权值从小到大排序，依次考虑每条边。如果边的两个端点当前不在同一个连通块，就选择这条边并合并两个集合；否则跳过，避免形成环。

```cpp
#include <bits/stdc++.h>
using namespace std;
using ll = long long;
const int N = 5010;

struct Edge {
    int u, v, w;
    bool operator<(const Edge &other) const {
        return w < other.w; // 按边权从小到大排序
    }
};

int fa[N];
int find(int x) {
    return fa[x] == x ? x : fa[x] = find(fa[x]); // 路径压缩
}

int main() {
    ios::sync_with_stdio(false);
    cin.tie(nullptr);

    int n, m;
    cin >> n >> m;
    vector<Edge> edges(m);
    for (auto &e : edges) cin >> e.u >> e.v >> e.w;

    sort(edges.begin(), edges.end()); // 贪心：优先考虑权值较小的边
    iota(fa + 1, fa + n + 1, 1);      // fa[i] = i

    ll ans = 0;
    int cnt = 0; // 已选择的边数
    for (const auto &e : edges) {
        int x = find(e.u), y = find(e.v);
        if (x == y) continue;         // 加入后会形成环，不能选
        fa[x] = y;
        ans += e.w;
        cnt++;
        if (cnt == n - 1) break;      // n 个点的生成树恰有 n-1 条边
    }

    if (cnt == n - 1) cout << ans << '\n';
    else cout << "orz\n";             // 边不够 n-1 条，图不连通
    return 0;
}
```

**时间复杂度：** $O(m\log m)$，主要来自边排序。

## 6. 单源最短路——Dijkstra（P4779）

题目：[P4779 【模板】单源最短路径（标准版）](https://www.luogu.com.cn/problem/P4779)

**算法用途：** 求一个源点到图中其他所有点的最短距离。

**适用条件：** 所有边权必须非负。若存在负权边，不能使用 Dijkstra。

**核心思想：** 每次从小根堆中取出当前距离最小的节点，用它尝试更新相邻节点的距离，这个过程称为松弛。

```cpp
#include <bits/stdc++.h>
using namespace std;
using ll = long long;
const ll INF = (1LL << 62);

struct Edge {
    int to, w;
};

int main() {
    ios::sync_with_stdio(false);
    cin.tie(nullptr);

    int n, m, s;
    cin >> n >> m >> s;
    vector<vector<Edge>> g(n + 1);
    for (int i = 1; i <= m; i++) {
        int u, v, w;
        cin >> u >> v >> w;
        g[u].push_back({v, w}); // 本题为有向图
    }

    vector<ll> dist(n + 1, INF);
    // 小根堆保存 {当前距离, 节点编号}
    priority_queue<pair<ll, int>, vector<pair<ll, int>>, greater<pair<ll, int>>> pq;
    dist[s] = 0;
    pq.push({0, s});

    while (!pq.empty()) {
        auto [d, u] = pq.top();
        pq.pop();

        if (d != dist[u]) continue; // 丢弃堆中的过期状态

        for (const auto &e : g[u]) {
            int v = e.to;
            ll nd = d + e.w;
            if (nd < dist[v]) {
                dist[v] = nd;       // 更新更短的距离
                pq.push({nd, v});   // 新状态入堆
            }
        }
    }

    for (int i = 1; i <= n; i++) cout << dist[i] << ' ';
    cout << '\n';
    return 0;
}
```

**时间复杂度：** $O((n+m)\log n)$。不可达节点在本模板中会保留为 `INF`；若题目要求特定输出格式，应按题面转换。

## 7. 负环检测（P3385）

题目：[P3385 【模板】负环](https://www.luogu.com.cn/problem/P3385)

**算法用途：** 判断有向图中是否存在总边权为负数的环。

**核心思想：** 使用 SPFA 思想进行松弛。P3385 的判定从 1 号点出发，因此只把 1 号点加入队列；若负环与 1 号点不连通，就不应影响本题答案。松弛时记录当前改进路径的边数，达到 $n$ 条边时说明存在可达负环。

```cpp
#include <bits/stdc++.h>
using namespace std;
using ll = long long;

struct Edge {
    int to, w;
};

bool has_negative_cycle(int n, const vector<vector<Edge>> &g) {
    const ll INF = (1LL << 60);
    vector<ll> dist(n + 1, INF); // 只有源点 1 的初始距离为 0
    vector<int> cnt(n + 1, 0);   // 记录当前改进路径经过的边数
    vector<bool> inq(n + 1, false); // 标记节点是否已经在队列中
    queue<int> q;

    dist[1] = 0;
    q.push(1);                  // 从题目指定的起点 1 开始检测
    inq[1] = true;

    while (!q.empty()) {
        int u = q.front();
        q.pop();
        inq[u] = false;

        for (const auto &e : g[u]) {
            int v = e.to;
            if (dist[v] > dist[u] + e.w) { // 找到一条更短的路径
                dist[v] = dist[u] + e.w;
                cnt[v] = cnt[u] + 1;      // 新路径比到 u 的路径多经过一条边
                if (cnt[v] >= n) return true; // 可达路径包含至少 n 条边，判定存在负环

                if (!inq[v]) {             // 避免同一节点重复入队
                    q.push(v);
                    inq[v] = true;
                }
            }
        }
    }
    return false;
}

int main() {
    ios::sync_with_stdio(false);
    cin.tie(nullptr);

    int T;
    cin >> T;
    while (T--) {
        int n, m;
        cin >> n >> m;
        vector<vector<Edge>> g(n + 1);
        for (int i = 0; i < m; i++) {
            int u, v, w;
            cin >> u >> v >> w;
            g[u].push_back({v, w});
            if (w >= 0) g[v].push_back({u, w}); // 非负边按无向边处理；负边按有向边处理
        }
        cout << (has_negative_cycle(n, g) ? "YES" : "NO") << '\n';
    }
    return 0;
}
```

**注意事项：** 本题只检测从 1 号点可达的负环，不能把所有点初始化为 0 并全部入队，否则会把不可达区域中的负环也计入答案。SPFA 在最坏情况下可能达到 $O(nm)$，不能把它当作所有最短路问题的高效通用算法。

## 8. 模意义下的乘法逆元（P3811）

题目：[P3811 【模板】模意义下的乘法逆元](https://www.luogu.com.cn/problem/P3811)

**算法用途：** 求 $a^{-1}$，使得 $a\times a^{-1}\equiv 1\pmod p$。

**适用条件：** 本题保证 $p$ 是质数，且 $1\le i\le n<p$，因此每个 $i$ 都存在模 $p$ 的乘法逆元。

**递推公式：**

$$inv[1]=1$$

$$inv[i]=\left(p-\left\lfloor\frac{p}{i}\right\rfloor\right)inv[p\bmod i]\bmod p$$

```cpp
#include <bits/stdc++.h>
using namespace std;
using ll = long long;

int main() {
    ios::sync_with_stdio(false);
    cin.tie(nullptr);

    int n, p;
    cin >> n >> p;

    vector<ll> inv(n + 1);
    inv[1] = 1; // 1 的逆元仍然是 1

    for (int i = 2; i <= n; i++) {
        // 递推求出 i 在模 p 意义下的逆元
        inv[i] = (p - p / i) * inv[p % i] % p;
    }

    for (int i = 1; i <= n; i++) cout << inv[i] << '\n';
    return 0;
}
```

**注意事项：** 该递推依赖 $p$ 为质数且 $i<p$。若模数不是质数，不能直接使用这个公式；一般需要扩展欧几里得等方法，并且只有当 $\gcd(a,p)=1$ 时逆元才存在。

---

## 9. ST 表（P3865）

> 原稿 ST 表模板已整合到本节，并补充了 `lg2_` 的初始化解释、倍增状态定义和重叠区间查询原理；采用此版本替换原稿中未注释的 `f[i][j]` 写法。

题目：[P3865 【模板】ST 表 & RMQ 问题](https://www.luogu.com.cn/problem/P3865)

**算法用途：** 静态数组的区间最大值或最小值查询。

**核心思想：** `st[i][j]` 表示从位置 $i$ 开始、长度为 $2^j$ 的区间最大值。查询时将目标区间覆盖成两个长度为 $2^k$ 的区间，利用最大值运算的幂等性合并。

```cpp
#include <bits/stdc++.h>
using namespace std;
const int N = 100010;
const int LOG = 18;

int n, m;
int st[N][LOG + 1];
int lg2_[N];

int main() {
    ios::sync_with_stdio(false);
    cin.tie(nullptr);

    cin >> n >> m;
    for (int i = 1; i <= n; i++) cin >> st[i][0];

    // 预处理 log2，避免每次查询调用 log 函数
    lg2_[1] = 0;
    for (int i = 2; i <= n; i++) lg2_[i] = lg2_[i / 2] + 1;

    // 倍增预处理：由两个长度为 2^(j-1) 的区间合并得到 2^j 区间
    for (int j = 1; j <= LOG; j++) {
        for (int i = 1; i + (1 << j) - 1 <= n; i++) {
            st[i][j] = max(st[i][j - 1], st[i + (1 << (j - 1))][j - 1]);
        }
    }

    while (m--) {
        int l, r;
        cin >> l >> r;
        int k = lg2_[r - l + 1];
        // 两个区间可以重叠，因为 max(max(A), max(B)) 不受重复覆盖影响
        cout << max(st[l][k], st[r - (1 << k) + 1][k]) << '\n';
    }
    return 0;
}
```

**复杂度：** 预处理 $O(n\log n)$，每次查询 $O(1)$。

**注意事项：** ST 表适用于静态区间最值，不支持高效修改。区间和不能直接使用这种重叠查询方式。

## 10. 最近公共祖先 LCA（P3379）

> 原稿 LCA 模板已整合到本节：保留倍增思想，并将递归 DFS 改成 BFS 建立深度和祖先表，减少链形树导致递归栈溢出的风险。`fa[u][j]` 的含义和两步查询过程均已在代码中注释。

题目：[P3379 【模板】最近公共祖先（LCA）](https://www.luogu.com.cn/problem/P3379)

**算法用途：** 在一棵有根树中，查询两个节点最近的公共祖先。

**核心思想：** 倍增预处理 `fa[u][j]`，表示节点 $u$ 向上跳 $2^j$ 步到达的祖先。查询时先把深度较大的节点跳到同一深度，再让两个节点同时向上跳。

```cpp
#include <bits/stdc++.h>
using namespace std;
const int N = 500010;
const int LOG = 20; // 2^19 > 5e5，下面开到 20 层足够

vector<int> g[N];
int dep[N], fa[N][LOG + 1];

int main() {
    ios::sync_with_stdio(false);
    cin.tie(nullptr);

    int n, m, root;
    cin >> n >> m >> root;
    for (int i = 1; i < n; i++) {
        int u, v;
        cin >> u >> v;
        g[u].push_back(v);
        g[v].push_back(u);
    }

    // 用队列迭代遍历树，避免链形树上递归 DFS 过深
    queue<int> q;
    q.push(root);
    dep[root] = 1;
    fa[root][0] = 0;

    while (!q.empty()) {
        int u = q.front();
        q.pop();
        for (int v : g[u]) {
            if (v == fa[u][0]) continue; // 不返回父节点
            fa[v][0] = u;
            dep[v] = dep[u] + 1;
            for (int j = 1; j <= LOG; j++) {
                fa[v][j] = fa[fa[v][j - 1]][j - 1];
            }
            q.push(v);
        }
    }

    auto lca = [&](int x, int y) {
        if (dep[x] < dep[y]) swap(x, y);
        // 先将较深节点跳到与较浅节点同一深度
        for (int j = LOG; j >= 0; j--) {
            if (dep[fa[x][j]] >= dep[y]) x = fa[x][j];
        }
        if (x == y) return x;

        // 从大步长到小步长同时向上跳，直到二者父节点相同
        for (int j = LOG; j >= 0; j--) {
            if (fa[x][j] != fa[y][j]) {
                x = fa[x][j];
                y = fa[y][j];
            }
        }
        return fa[x][0];
    };

    while (m--) {
        int x, y;
        cin >> x >> y;
        cout << lca(x, y) << '\n';
    }
    return 0;
}
```

**复杂度：** 预处理 $O(n\log n)$，单次查询 $O(\log n)$。

## 原稿模板补充：整数三分与小数三分（P3382）

题目：[P3382 三分](https://www.luogu.com.cn/problem/P3382)（洛谷难度：普及；题目标题不是“【模板】”，这里作为原稿三分代码的对应练习。）

**适用场景：** 当函数在给定区间内先单调上升后单调下降（单峰），可以用三分查找最大值位置；先下降后上升（单谷）时可调整比较方向。

### 1. 整数三分

整数三分不能只反复把区间端点设为两个三分点，否则在区间很短时可能无法继续缩小。下面先将区间缩小到长度不超过 3，再枚举剩余位置。

```cpp
#include <bits/stdc++.h>
using namespace std;
using ll = long long;

// 示例：待最大化的函数。实际题目中替换为题目给出的 check(x)。
ll f(ll x) {
    // return ...;
    return -(x - 7) * (x - 7); // 示例：最大值在 x=7
}

ll integer_ternary_max(ll l, ll r) {
    // 单峰最大化：每轮保留函数值较大的那一侧
    while (r - l > 3) {
        ll mid1 = l + (r - l) / 3;
        ll mid2 = r - (r - l) / 3;
        if (f(mid1) < f(mid2)) l = mid1 + 1;
        else r = mid2 - 1;
    }

    // 区间足够小，直接枚举，保证整数答案不丢失
    ll ans = l;
    for (ll x = l + 1; x <= r; x++) {
        if (f(x) > f(ans)) ans = x;
    }
    return ans;
}
```

### 2. 小数三分

```cpp
#include <bits/stdc++.h>
using namespace std;
using ld = long double;

const ld EPS = 1e-10L;

// 示例：实际使用时替换成题目给出的函数
ld f(ld x) {
    return -(x - 2.5L) * (x - 2.5L);
}

ld real_ternary_max(ld l, ld r) {
    // 小数区间不断缩小，直到达到精度要求
    while (r - l > EPS) {
        ld mid1 = l + (r - l) / 3;
        ld mid2 = r - (r - l) / 3;
        if (f(mid1) < f(mid2)) l = mid1;
        else r = mid2;
    }
    return (l + r) / 2;
}
```

**复杂度：** 每轮区间长度约缩小为原来的 $2/3$，迭代次数为 $O(\log((r-l)/\varepsilon))$。

**注意：** 必须确认函数在搜索区间内单峰/单谷。三分不是对任意函数都适用。整数版应在最后小区间枚举，避免精确整数最优点被丢掉。

## 原稿模板补充：卡特兰数

相关练习：[P1044 栈](https://www.luogu.com.cn/problem/P1044)（这是卡特兰数的经典应用题，并非洛谷标题带“【模板】”的题目。）

卡特兰数常用于合法括号序列、出栈序列、二叉树形态等计数问题：

$$
Cat_n=\frac{1}{n+1}\binom{2n}{n}=\binom{2n}{n}-\binom{2n}{n+1}.
$$

**适用条件：** 若用模意义下的逆元计算 $\binom{2n}{n}/(n+1)$，需要 $n+1$ 在模数下可逆；若模数是质数，还需 $n+1$ 不被模数整除。若模数可能为合数，不能直接套用费马小定理求逆元。

```cpp
#include <bits/stdc++.h>
using namespace std;
using ll = long long;
const ll MOD = 1000000007LL;
const int N = 2000005;

ll fac[N], ifac[N];

// 快速幂：计算 a^b mod MOD
ll qpow(ll a, ll b) {
    ll ans = 1;
    while (b) {
        if (b & 1) ans = ans * a % MOD;
        a = a * a % MOD;
        b >>= 1;
    }
    return ans;
}

// 预处理阶乘与逆阶乘；要求预处理范围小于 MOD
void init(int n) {
    fac[0] = 1;
    for (int i = 1; i <= n; i++) fac[i] = fac[i - 1] * i % MOD;

    // 只对 fac[n] 做一次快速幂，再倒推所有逆阶乘
    ifac[n] = qpow(fac[n], MOD - 2);
    for (int i = n; i >= 1; i--) ifac[i - 1] = ifac[i] * i % MOD;
}

// 组合数 C(n,m)
ll C(int n, int m) {
    if (m < 0 || m > n) return 0;
    return fac[n] * ifac[m] % MOD * ifac[n - m] % MOD;
}

// 卡特兰数 Cat[n]；调用前需 init(2*n)
ll catalan(int n) {
    return (C(2 * n, n) - C(2 * n, n + 1) + MOD) % MOD;
}

int main() {
    ios::sync_with_stdio(false);
    cin.tie(nullptr);

    int n;
    cin >> n;
    init(2 * n);
    cout << catalan(n) << '\n';
    return 0;
}
```

**原稿修正说明：** 原稿将卡特兰数放在“分解质因数求组合数”一节，思路可以用于更一般的模数，但筛选范围必须覆盖 $2n$，且模幂乘法需避免溢出。本节先给出竞赛中更常用、条件更明确的质数模数版本。

---

# 三、普及+/提高−：常见进阶数据结构与图论

## 原稿模板补充：SG 函数与 Nim 游戏（P2197）

题目：[P2197 【模板】Nim 游戏](https://www.luogu.com.cn/problem/P2197)（洛谷难度：普及+/提高−）。

**算法用途：** 分析公平组合游戏（Impartial Combinatorial Game）的必胜态与必败态。

**核心概念：** SG 值是一个状态所有后继状态 SG 值的 mex（最小未出现的非负整数）。对于多堆独立 Nim 游戏，所有堆的 SG 值异或和不为 $0$ 时先手必胜。

```cpp
#include <bits/stdc++.h>
using namespace std;

vector<vector<int>> g; // g[u] 存储状态 u 能一步到达的所有状态
vector<int> sg;        // sg[u]：状态 u 的 SG 值，-1 表示尚未计算

int get_sg(int u) {
    if (sg[u] != -1) return sg[u]; // 记忆化：每个状态只计算一次

    // 一个状态的 SG 值等于所有后继状态 SG 值的 mex
    vector<char> used(g[u].size() + 2, false);
    for (int v : g[u]) {
        int t = get_sg(v); // 递归求后继状态的 SG 值
        if (t < (int)used.size()) used[t] = true;
    }

    int mex = 0;
    while (mex < (int)used.size() && used[mex]) mex++;
    return sg[u] = mex;
}

int main() {
    ios::sync_with_stdio(false);
    cin.tie(nullptr);

    // P2197 本身是标准 Nim 游戏，不需要显式建状态图：直接异或每堆石子数
    int T;
    cin >> T;
    while (T--) {
        int n;
        cin >> n;
        int xr = 0;
        for (int i = 1; i <= n; i++) {
            int x;
            cin >> x;
            xr ^= x; // Nim 和：所有堆大小异或
        }
        cout << (xr ? "Yes" : "No") << '\n';
    }
    return 0;
}
```

**复杂度：** 对一般 SG 图，记忆化 DFS 的复杂度取决于状态数和转移数；P2197 的 Nim 模板只需 $O(n)$ 异或运算。

**注意：** `get_sg()` 适用于无环状态图（或已能保证递归终止的状态转移图）。若状态图有环，不能直接使用普通 DFS 记忆化，需要根据游戏模型另行处理。


## 1. 树状数组（P3374）

题目：[P3374 【模板】树状数组 1](https://www.luogu.com.cn/problem/P3374)

**算法用途：** 维护数组的单点修改和前缀和查询，能够在 $O(\log n)$ 时间内完成操作。

**核心思想：** `lowbit(x) = x & -x` 表示二进制中最低位的 $1$ 所代表的数值。树状数组将一个前缀拆成若干个不相交的小区间进行求和。

```cpp
#include <bits/stdc++.h>
using namespace std;
using ll = long long;
const int N = 500010;

int n, m;
ll a[N];

// 取出 x 二进制最低位的 1
int lowbit(int x) {
    return x & -x;
}

// 单点增加：将 a[x] 增加 k
void add(int x, ll k) {
    while (x <= n) {
        a[x] += k;
        x += lowbit(x); // 跳到下一个负责该位置的节点
    }
}

// 查询区间 [1,x] 的前缀和
ll sum(int x) {
    ll res = 0;
    while (x > 0) {
        res += a[x];
        x -= lowbit(x); // 逐段向前合并
    }
    return res;
}

int main() {
    ios::sync_with_stdio(false);
    cin.tie(nullptr);

    cin >> n >> m;
    for (int i = 1; i <= n; i++) {
        ll x;
        cin >> x;
        add(i, x); // 初始化树状数组
    }

    while (m--) {
        int op, x, y;
        cin >> op >> x >> y;
        if (op == 1) add(x, y);                // 单点加 y
        else cout << sum(y) - sum(x - 1) << '\n'; // 区间和 = 两个前缀和之差
    }
    return 0;
}
```

**时间复杂度：** 单点修改和前缀查询均为 $O(\log n)$。

## 2. 树状数组 + 差分（P3368）

题目：[P3368 【模板】树状数组 2](https://www.luogu.com.cn/problem/P3368)

**算法用途：** 区间整体加上一个数，查询某个位置的值。

**核心思想：** 对原数组建立差分数组 $d$。给区间 $[l,r]$ 加上 $k$，只需执行 $d[l]+=k$、$d[r+1]-=k$。原数组第 $x$ 位等于差分数组前缀和，因此用树状数组维护差分数组即可。

```cpp
#include <bits/stdc++.h>
using namespace std;
using ll = long long;
const int N = 500010;

int n, m;
ll bit[N];

int lowbit(int x) { return x & -x; }

// 在差分数组 d 的 x 位置增加 k
void add(int x, ll k) {
    while (x <= n) {
        bit[x] += k;
        x += lowbit(x);
    }
}

// 差分数组 [1,x] 的和，就是原数组 a[x]
ll query(int x) {
    ll res = 0;
    while (x > 0) {
        res += bit[x];
        x -= lowbit(x);
    }
    return res;
}

int main() {
    ios::sync_with_stdio(false);
    cin.tie(nullptr);

    cin >> n >> m;
    ll last = 0;
    for (int i = 1; i <= n; i++) {
        ll x;
        cin >> x;
        add(i, x - last); // 读入原数组时顺便构造差分数组
        last = x;
    }

    while (m--) {
        int op, x;
        cin >> op >> x;
        if (op == 1) {
            int y;
            ll k;
            cin >> y >> k;
            add(x, k);       // 区间左端点 +k
            if (y + 1 <= n) add(y + 1, -k); // 区间右端点后一位 -k
        } else {
            cout << query(x) << '\n'; // 还原出原数组第 x 个数
        }
    }
    return 0;
}
```

## 3. KMP 字符串匹配（P3375）

题目：[P3375 【模板】KMP 字符串匹配](https://www.luogu.com.cn/problem/P3375)

**算法用途：** 在文本串中查找模式串的所有出现位置，并求模式串每个前缀的最长真前后缀长度。

**核心思想：** `nxt[i]`（也叫 `pi[i]`）表示模式串前 $i$ 个字符组成的字符串，其最长相等真前缀与真后缀的长度。当失配时，利用这个信息跳过无需重复比较的字符。

```cpp
#include <bits/stdc++.h>
using namespace std;

int main() {
    ios::sync_with_stdio(false);
    cin.tie(nullptr);

    string text, pat;
    cin >> text >> pat;
    int n = (int)text.size();
    int m = (int)pat.size();

    // pi[i]：模式串前 i 个字符的最长相等真前缀/真后缀长度
    vector<int> pi(m + 1, 0);
    for (int i = 2; i <= m; i++) {
        int j = pi[i - 1];
        while (j > 0 && pat[i - 1] != pat[j]) j = pi[j];
        if (pat[i - 1] == pat[j]) j++;
        pi[i] = j;
    }

    // 在文本串中进行匹配
    int j = 0;
    for (int i = 0; i < n; i++) {
        while (j > 0 && text[i] != pat[j]) j = pi[j];
        if (text[i] == pat[j]) j++;

        if (j == m) {
            cout << i - m + 2 << '\n'; // 输出 1-based 起始位置
            j = pi[j];                // 继续寻找可能重叠的下一次匹配
        }
    }

    // 输出模式串每个前缀的 pi 值，符合 P3375 的输出要求
    for (int i = 1; i <= m; i++) cout << pi[i] << ' ';
    cout << '\n';
    return 0;
}
```

**时间复杂度：** $O(n+m)$。

## 4. 线段树 1：区间加、区间求和（P3372）

题目：[P3372 【模板】线段树 1](https://www.luogu.com.cn/problem/P3372)

**算法用途：** 支持区间修改和区间查询。这里维护区间和，支持区间加。

**核心思想：** 每个节点维护一个区间的和。若一次修改完整覆盖当前区间，就不再向下递归，而是记录懒标记，等后续访问子区间时再下传。

```cpp
#include <bits/stdc++.h>
using namespace std;
using ll = long long;
const int N = 100010;

struct Node {
    ll sum = 0;  // 当前区间元素之和
    ll lazy = 0; // 当前区间尚未下传的统一增加值
} tr[N * 4];

ll a[N];

// 建树
void build(int u, int l, int r) {
    if (l == r) {
        tr[u].sum = a[l];
        return;
    }
    int mid = (l + r) >> 1;
    build(u << 1, l, mid);
    build(u << 1 | 1, mid + 1, r);
    tr[u].sum = tr[u << 1].sum + tr[u << 1 | 1].sum;
}

// 将当前区间整体增加 k
void apply(int u, int l, int r, ll k) {
    tr[u].sum += (r - l + 1) * k; // 区间内有 r-l+1 个数
    tr[u].lazy += k;
}

// 把当前节点的懒标记下传给左右孩子
void push_down(int u, int l, int r) {
    if (tr[u].lazy == 0 || l == r) return;
    int mid = (l + r) >> 1;
    apply(u << 1, l, mid, tr[u].lazy);
    apply(u << 1 | 1, mid + 1, r, tr[u].lazy);
    tr[u].lazy = 0; // 标记已下传，清空当前节点标记
}

// 将区间 [L,R] 整体增加 k
void update(int u, int l, int r, int L, int R, ll k) {
    if (L <= l && r <= R) {
        apply(u, l, r, k);
        return;
    }
    push_down(u, l, r);
    int mid = (l + r) >> 1;
    if (L <= mid) update(u << 1, l, mid, L, R, k);
    if (R > mid) update(u << 1 | 1, mid + 1, r, L, R, k);
    tr[u].sum = tr[u << 1].sum + tr[u << 1 | 1].sum;
}

// 查询区间 [L,R] 的和
ll query(int u, int l, int r, int L, int R) {
    if (L <= l && r <= R) return tr[u].sum;
    push_down(u, l, r);
    int mid = (l + r) >> 1;
    ll ans = 0;
    if (L <= mid) ans += query(u << 1, l, mid, L, R);
    if (R > mid) ans += query(u << 1 | 1, mid + 1, r, L, R);
    return ans;
}

int main() {
    ios::sync_with_stdio(false);
    cin.tie(nullptr);

    int n, m;
    cin >> n >> m;
    for (int i = 1; i <= n; i++) cin >> a[i];
    build(1, 1, n);

    while (m--) {
        int op, x, y;
        cin >> op >> x >> y;
        if (op == 1) {
            ll k;
            cin >> k;
            update(1, 1, n, x, y, k);
        } else {
            cout << query(1, 1, n, x, y) << '\n';
        }
    }
    return 0;
}
```

**时间复杂度：** 建树 $O(n)$，单次区间修改和查询 $O(\log n)$。

## 5. 线段树 2：区间乘、区间加、区间求和（P3373）

题目：[P3373 【模板】线段树 2](https://www.luogu.com.cn/problem/P3373)

**算法用途：** 在线段树上同时支持区间乘、区间加和区间求和，并对给定模数取模。

**核心思想：** 使用两个懒标记 `mul` 和 `add`，表示一个区间内每个数都要进行变换：

$$x\rightarrow x\times mul+add$$

先乘后加。若又执行一次变换 $x\rightarrow x\times k+c$，则新标记应合成为：

$$mul'=mul\times k,\qquad add'=add\times k+c$$

```cpp
#include <bits/stdc++.h>
using namespace std;
using ll = long long;
const int N = 100010;

struct Node {
    ll sum = 0;       // 当前区间和
    ll mul = 1, add = 0; // 尚未下传的变换：x -> x*mul+add
} tr[N * 4];

ll a[N], mod;

void pull(int u) {
    tr[u].sum = (tr[u << 1].sum + tr[u << 1 | 1].sum) % mod;
}

void build(int u, int l, int r) {
    tr[u].mul = 1; // 乘法懒标记的初始值必须为 1
    tr[u].add = 0;
    if (l == r) {
        tr[u].sum = a[l] % mod;
        return;
    }
    int mid = (l + r) >> 1;
    build(u << 1, l, mid);
    build(u << 1 | 1, mid + 1, r);
    pull(u);
}

// 给当前区间整体执行 x -> x*k+c
void apply(int u, int l, int r, ll k, ll c) {
    tr[u].sum = (tr[u].sum * k + c * (r - l + 1)) % mod;
    tr[u].mul = tr[u].mul * k % mod;
    tr[u].add = (tr[u].add * k + c) % mod;
}

void push_down(int u, int l, int r) {
    if (l == r) return;
    if (tr[u].mul == 1 && tr[u].add == 0) return;
    int mid = (l + r) >> 1;
    // 子区间先执行自己的旧标记，再执行父节点尚未下传的新变换
    apply(u << 1, l, mid, tr[u].mul, tr[u].add);
    apply(u << 1 | 1, mid + 1, r, tr[u].mul, tr[u].add);
    tr[u].mul = 1;
    tr[u].add = 0;
}

// 区间 [L,R] 乘 k 并加 c；乘法操作时 c=0，加法操作时 k=1
void update(int u, int l, int r, int L, int R, ll k, ll c) {
    if (L <= l && r <= R) {
        apply(u, l, r, k, c);
        return;
    }
    push_down(u, l, r);
    int mid = (l + r) >> 1;
    if (L <= mid) update(u << 1, l, mid, L, R, k, c);
    if (R > mid) update(u << 1 | 1, mid + 1, r, L, R, k, c);
    pull(u);
}

ll query(int u, int l, int r, int L, int R) {
    if (L <= l && r <= R) return tr[u].sum;
    push_down(u, l, r);
    int mid = (l + r) >> 1;
    ll ans = 0;
    if (L <= mid) ans = (ans + query(u << 1, l, mid, L, R)) % mod;
    if (R > mid) ans = (ans + query(u << 1 | 1, mid + 1, r, L, R)) % mod;
    return ans;
}

int main() {
    ios::sync_with_stdio(false);
    cin.tie(nullptr);

    int n, q;
    cin >> n >> q >> mod;
    for (int i = 1; i <= n; i++) cin >> a[i];
    build(1, 1, n);

    while (q--) {
        int op, x, y;
        cin >> op >> x >> y;
        if (op == 1) {
            ll k;
            cin >> k;
            update(1, 1, n, x, y, k % mod, 0); // 区间乘法
        } else if (op == 2) {
            ll k;
            cin >> k;
            update(1, 1, n, x, y, 1, k % mod); // 区间加法
        } else {
            cout << query(1, 1, n, x, y) % mod << '\n';
        }
    }
    return 0;
}
```

**注意事项：** 这是懒标记组合最容易出错的模板。父节点新变换下传时，必须按“先执行子节点已有变换，再执行父节点变换”的顺序合并。模数和输入范围较大时，应确认乘法中间值不会溢出 `long long`。

## 6. 强连通分量 / Tarjan 缩点（P3387）

题目：[P3387 【模板】缩点 / 强连通分量](https://www.luogu.com.cn/problem/P3387)

**算法用途：** 将有向图划分成若干强连通分量。同一强连通分量内任意两点互相可达。将每个强连通分量缩成一个点后，得到有向无环图（DAG）。

**核心思想：** `dfn[u]` 表示首次访问时间，`low[u]` 表示通过 DFS 树边和返祖边能够到达的最早时间戳。若 `dfn[u] == low[u]`，则 $u$ 是一个强连通分量的根。

```cpp
#include <bits/stdc++.h>
using namespace std;
using ll = long long;

int n, m, timer_, scc_cnt;
vector<vector<int>> g, dag;
vector<int> dfn, low, stk, comp, in_stk, val, sum_scc;

void tarjan(int u) {
    dfn[u] = low[u] = ++timer_;
    stk.push_back(u);
    in_stk[u] = 1;

    for (int v : g[u]) {
        if (!dfn[v]) {
            tarjan(v);
            low[u] = min(low[u], low[v]);
        } else if (in_stk[v]) {
            low[u] = min(low[u], dfn[v]); // 返祖边只能更新到 dfn[v]
        }
    }

    if (dfn[u] == low[u]) {
        ++scc_cnt;
        while (true) {
            int x = stk.back();
            stk.pop_back();
            in_stk[x] = 0;
            comp[x] = scc_cnt;
            sum_scc[scc_cnt] += val[x]; // 合并分量内点权
            if (x == u) break;
        }
    }
}

int main() {
    ios::sync_with_stdio(false);
    cin.tie(nullptr);

    cin >> n >> m;
    g.resize(n + 1);
    val.resize(n + 1);
    for (int i = 1; i <= n; i++) cin >> val[i];
    for (int i = 0; i < m; i++) {
        int u, v;
        cin >> u >> v;
        g[u].push_back(v);
    }

    dfn.assign(n + 1, 0);
    low.assign(n + 1, 0);
    comp.assign(n + 1, 0);
    in_stk.assign(n + 1, 0);
    sum_scc.assign(n + 1, 0);
    for (int i = 1; i <= n; i++) if (!dfn[i]) tarjan(i);

    // 建立缩点后的 DAG
    dag.resize(scc_cnt + 1);
    vector<int> indeg(scc_cnt + 1, 0);
    for (int u = 1; u <= n; u++) {
        for (int v : g[u]) {
            int x = comp[u], y = comp[v];
            if (x != y) {
                dag[x].push_back(y);
                indeg[y]++;
            }
        }
    }

    // 在 DAG 上拓扑排序 + DP，求最大点权路径和
    queue<int> q;
    vector<ll> dp(scc_cnt + 1);
    for (int i = 1; i <= scc_cnt; i++) {
        dp[i] = sum_scc[i];
        if (indeg[i] == 0) q.push(i);
    }

    ll ans = LLONG_MIN;
    while (!q.empty()) {
        int u = q.front();
        q.pop();
        ans = max(ans, dp[u]);
        for (int v : dag[u]) {
            dp[v] = max(dp[v], dp[u] + sum_scc[v]);
            if (--indeg[v] == 0) q.push(v);
        }
    }
    cout << ans << '\n';
    return 0;
}
```

**时间复杂度：** $O(n+m)$。Tarjan 使用递归 DFS，若节点数极大且图可能形成很深的 DFS 树，应关注栈空间。

## 7. 割点（P3388）

题目：[P3388 【模板】割点（割顶）](https://www.luogu.com.cn/problem/P3388)

**算法用途：** 找出无向图中的割点。删除某个点及其关联边后，若连通块数量增加，该点就是割点。

**判断条件：** 对于 DFS 树上的非根节点 $u$，若存在一个子节点 $v$ 满足 $low[v]\ge dfn[u]$，则 $u$ 是割点。对于 DFS 根节点，若其 DFS 树子节点数量不少于 $2$，则它是割点。

```cpp
#include <bits/stdc++.h>
using namespace std;
const int N = 20010;

int n, m, timer_;
vector<pair<int, int>> g[N]; // {邻点, 边编号}
int dfn[N], low[N];
bool cut[N];

void tarjan(int u, int parent_edge) {
    dfn[u] = low[u] = ++timer_;
    int child = 0; // DFS 树中 u 的子节点数量

    for (auto [v, id] : g[u]) {
        if (id == parent_edge) continue; // 只跳过当前树边，正确处理重边

        if (!dfn[v]) {
            child++;
            tarjan(v, id);
            low[u] = min(low[u], low[v]);

            // 子树 v 无法到达 u 的祖先，u 就是割点（根节点另行判断）
            if (parent_edge != -1 && low[v] >= dfn[u]) cut[u] = true;
        } else {
            low[u] = min(low[u], dfn[v]); // 更新返祖边
        }
    }

    if (parent_edge == -1 && child >= 2) cut[u] = true; // DFS 根节点特判
}

int main() {
    ios::sync_with_stdio(false);
    cin.tie(nullptr);

    cin >> n >> m;
    for (int i = 1; i <= m; i++) {
        int u, v;
        cin >> u >> v;
        g[u].push_back({v, i});
        g[v].push_back({u, i});
    }

    for (int i = 1; i <= n; i++) {
        if (!dfn[i]) tarjan(i, -1); // 图可能不连通，需要从每个未访问点开始
    }

    int cnt = 0;
    for (int i = 1; i <= n; i++) if (cut[i]) cnt++;
    cout << cnt << '\n';
    for (int i = 1; i <= n; i++) if (cut[i]) cout << i << ' ';
    cout << '\n';
    return 0;
}
```

## 8. 二分图最大匹配（P3386）

题目：[P3386 【模板】二分图最大匹配](https://www.luogu.com.cn/problem/P3386)

**算法用途：** 在二分图中选择尽可能多条边，使任意两条所选边不共享端点。

**核心思想：** 使用匈牙利算法。尝试为每个左部点寻找一个右部点；若该右部点已被占用，就递归尝试为原匹配者寻找其他位置，这个过程称为增广。

```cpp
#include <bits/stdc++.h>
using namespace std;

int n, m, e;
vector<vector<int>> g;
vector<int> match_right;
vector<int> vis;
int stamp = 0;

// 尝试为左部点 u 找到一个未冲突的右部点
bool dfs(int u) {
    for (int v : g[u]) {
        if (vis[v] == stamp) continue; // 本轮搜索已尝试过该右部点
        vis[v] = stamp;

        // v 尚未匹配，或者原来匹配 v 的左点可以改配其他右点
        if (match_right[v] == 0 || dfs(match_right[v])) {
            match_right[v] = u;
            return true;
        }
    }
    return false;
}

int main() {
    ios::sync_with_stdio(false);
    cin.tie(nullptr);

    cin >> n >> m >> e;
    g.resize(n + 1);
    match_right.assign(m + 1, 0);
    vis.assign(m + 1, 0);
    for (int i = 0; i < e; i++) {
        int u, v;
        cin >> u >> v;
        g[u].push_back(v);
    }

    int ans = 0;
    for (int u = 1; u <= n; u++) {
        ++stamp; // 每轮 DFS 使用新的时间戳，避免反复清空 vis 数组
        if (dfs(u)) ans++;
    }
    cout << ans << '\n';
    return 0;
}
```

**适用范围：** 本模板为匈牙利算法，适合 P3386 的数据范围。更大规模的二分图匹配通常使用 Hopcroft–Karp 算法。

## 9. 矩阵快速幂（P3390）

> 原稿矩阵快速幂片段依赖特定的三阶递推矩阵，但没有给出递推式，且原 `mul` 使用固定二维数组并存在中间乘法溢出风险。本节提供可复用的通用矩阵快速幂；具体题目只需按递推关系构造转移矩阵。

题目：[P3390 【模板】矩阵快速幂](https://www.luogu.com.cn/problem/P3390)

**算法用途：** 快速计算矩阵的高次幂，常用于线性递推、状态转移和图路径计数。

**核心思想：** 矩阵乘法满足结合律，因此可以将普通快速幂中的“数乘”替换为“矩阵乘法”。指数为 $0$ 时结果为单位矩阵。

```cpp
#include <bits/stdc++.h>
using namespace std;
using ll = long long;
const ll MOD = 1000000007;

struct Matrix {
    int n;
    vector<vector<ll>> a;

    Matrix(int n = 0, bool identity = false) : n(n), a(n, vector<ll>(n, 0)) {
        if (identity) {
            for (int i = 0; i < n; i++) a[i][i] = 1; // 单位矩阵主对角线为 1
        }
    }
};

// 矩阵乘法：返回 A * B
Matrix operator*(const Matrix &A, const Matrix &B) {
    Matrix C(A.n);
    for (int i = 0; i < A.n; i++) {
        for (int k = 0; k < A.n; k++) {
            if (A.a[i][k] == 0) continue; // 小优化：跳过 0 项
            for (int j = 0; j < A.n; j++) {
                C.a[i][j] = (C.a[i][j] + A.a[i][k] * B.a[k][j]) % MOD;
            }
        }
    }
    return C;
}

// 矩阵快速幂，计算 A^k
Matrix qpow(Matrix A, long long k) {
    Matrix ans(A.n, true); // 初始答案为单位矩阵
    while (k > 0) {
        if (k & 1) ans = ans * A;
        A = A * A;
        k >>= 1;
    }
    return ans;
}

int main() {
    ios::sync_with_stdio(false);
    cin.tie(nullptr);

    int n;
    long long k;
    cin >> n >> k;
    Matrix A(n);
    for (int i = 0; i < n; i++)
        for (int j = 0; j < n; j++) {
            cin >> A.a[i][j];
            A.a[i][j] = (A.a[i][j] % MOD + MOD) % MOD;
        }

    Matrix ans = qpow(A, k);
    for (int i = 0; i < n; i++) {
        for (int j = 0; j < n; j++) cout << ans.a[i][j] << ' ';
        cout << '\n';
    }
    return 0;
}
```

**时间复杂度：** $O(n^3\log k)$。

---

# 四、提高：数论、计算几何与字符串算法

## 模板补充：组合数（阶乘 / 逆阶乘）与 Lucas 定理（P3807）

题目：[P3807 【模板】卢卡斯定理 / Lucas 定理](https://www.luogu.com.cn/problem/P3807)（洛谷难度：提高）。

原稿中的“组合数（常规）”和“组合数（优化）”本质都是通过阶乘、逆阶乘计算组合数。本节合并为推荐写法，并补充 Lucas 定理，以对应洛谷模板题。

### 1. 阶乘与逆阶乘

$$
\binom{n}{m}=\frac{n!}{m!(n-m)!}\pmod p.
$$

要求模数 $p$ 为质数，且预处理范围小于 $p$。

```cpp
#include <bits/stdc++.h>
using namespace std;
using ll = long long;

ll mod;
vector<ll> fac, ifac;

ll qpow(ll a, ll b) {
    ll ans = 1 % mod;
    a %= mod;
    while (b) {
        if (b & 1) ans = ans * a % mod;
        a = a * a % mod;
        b >>= 1;
    }
    return ans;
}

// 预处理 0..n 的阶乘和逆阶乘；mod 必须为质数且 n < mod
void init_comb(int n, ll p) {
    mod = p;
    fac.assign(n + 1, 1);
    ifac.assign(n + 1, 1);

    for (int i = 1; i <= n; i++) fac[i] = fac[i - 1] * i % mod;

    // 先求最大阶乘的逆元，再从大到小递推，避免对每个数单独快速幂
    ifac[n] = qpow(fac[n], mod - 2);
    for (int i = n; i >= 1; i--) ifac[i - 1] = ifac[i] * i % mod;
}

ll C(int n, int m) {
    if (m < 0 || m > n) return 0;
    return fac[n] * ifac[m] % mod * ifac[n - m] % mod;
}

ll A(int n, int m) { // 排列数 A(n,m)=n!/(n-m)!
    if (m < 0 || m > n) return 0;
    return fac[n] * ifac[n - m] % mod;
}
```

### 2. Lucas 定理

当 $n,m$ 可能大于 $p$ 时，可将组合数按 $p$ 进制拆分：

$$
\binom{n}{m}\equiv\binom{n\bmod p}{m\bmod p}\binom{\lfloor n/p\rfloor}{\lfloor m/p\rfloor}\pmod p.
$$

```cpp
#include <bits/stdc++.h>
using namespace std;
using ll = long long;

ll p;
vector<ll> fac, ifac;

ll qpow(ll a, ll b) {
    ll ans = 1;
    while (b) {
        if (b & 1) ans = ans * a % p;
        a = a * a % p;
        b >>= 1;
    }
    return ans;
}

// Lucas 的单层组合数：此处 n,m 均小于 p
ll C_small(ll n, ll m) {
    if (m < 0 || m > n) return 0;
    return fac[n] * ifac[m] % p * ifac[n - m] % p;
}

ll lucas(ll n, ll m) {
    if (m == 0) return 1;
    // 按 p 进制拆分当前位，并递归处理高位
    return C_small(n % p, m % p) * lucas(n / p, m / p) % p;
}

int main() {
    ios::sync_with_stdio(false);
    cin.tie(nullptr);

    int T;
    cin >> T;
    while (T--) {
        ll n, m;
        cin >> n >> m >> p;

        // P3807 中 p 为质数且不大，预处理到 p-1
        fac.assign(p, 1);
        ifac.assign(p, 1);
        for (ll i = 1; i < p; i++) fac[i] = fac[i - 1] * i % p;
        ifac[p - 1] = qpow(fac[p - 1], p - 2);
        for (ll i = p - 1; i >= 1; i--) ifac[i - 1] = ifac[i] * i % p;

        cout << lucas(n + m, n) << '\n';
    }
    return 0;
}
```


### 3. 原稿中另外两个计数公式

下面是可独立使用的版本。圆排列部分假设模数为质数，且 $m$ 小于模数；错位排列部分只需要递推，不需要求逆元。

```cpp
#include <bits/stdc++.h>
using namespace std;
using ll = long long;

ll MOD_COMB;
vector<ll> fac_circle, ifac_circle;

ll qpow_circle(ll a, ll b) { // 在 MOD_COMB 意义下快速幂
    ll ans = 1;
    while (b) {
        if (b & 1) ans = ans * a % MOD_COMB;
        a = a * a % MOD_COMB;
        b >>= 1;
    }
    return ans;
}

void init_circle(int n, ll mod) { // 预处理排列数所需的阶乘与逆阶乘
    MOD_COMB = mod;
    fac_circle.assign(n + 1, 1);
    ifac_circle.assign(n + 1, 1);
    for (int i = 1; i <= n; i++) fac_circle[i] = fac_circle[i - 1] * i % MOD_COMB;
    ifac_circle[n] = qpow_circle(fac_circle[n], MOD_COMB - 2);
    for (int i = n; i >= 1; i--) ifac_circle[i - 1] = ifac_circle[i] * i % MOD_COMB;
}

ll A_circle(int n, int m) { // 排列数 A(n,m)=n!/(n-m)!
    if (m < 0 || m > n) return 0;
    return fac_circle[n] * ifac_circle[n - m] % MOD_COMB;
}

// 有方向的圆排列：从 n 个不同元素中选 m 个排成圆环，旋转视为相同、翻转视为不同。
// Q(n,m)=A(n,m)/m；要求 1<=m<=n，且 gcd(m,MOD_COMB)=1（质数模数时即 m%MOD_COMB!=0）。
ll Q_circle(int n, int m) {
    if (m <= 0 || m > n) return 0;
    // 这里依赖上面的可逆条件；若 m 没有模逆元，不能用本公式直接计算。
    return A_circle(n, m) * qpow_circle(m, MOD_COMB - 2) % MOD_COMB;
}

// 错位排列：D[i] 表示 i 个元素全部不在原位置的排列数。
// D[0]=1，D[1]=0，D[n]=(n-1)*(D[n-1]+D[n-2])。
void init_derangement(int n, vector<ll> &D, ll mod) {
    D.assign(n + 1, 0);
    D[0] = 1;
    if (n >= 1) D[1] = 0;
    for (int i = 2; i <= n; i++)
        D[i] = (i - 1LL) * (D[i - 1] + D[i - 2]) % mod;
}
```

> 圆排列公式要先明确“旋转是否视为相同、翻转是否视为相同”；若翻转也视为相同，不能直接使用 `A(n,m)/m`。错位排列需要从 `D[0]=1` 开始初始化。

**原稿“优化”思路说明：** 原稿中逐个计算 `qmi(i, mod-2)` 会做很多次快速幂；推荐写法只对 `fac[n]` 做一次快速幂，再倒推全部逆阶乘，预处理从 $O(n\log p)$ 优化为 $O(n+\log p)$。

**注意：** Lucas 模板要求模数为质数。若模数为合数，需要使用扩展 Lucas 等方法，不能直接套用本模板。

## 模板补充：扩展欧几里得 exgcd（P5656）

题目：[P5656 【模板】二元一次不定方程 (exgcd)](https://www.luogu.com.cn/problem/P5656)（洛谷难度：提高）。

**算法用途：** 求解 $ax+by=\gcd(a,b)$ 的一组整数解，并进一步求解 $ax+by=c$。

```cpp
#include <bits/stdc++.h>
using namespace std;
using ll = long long;

// 返回 gcd(a,b)，同时求出一组 x,y，使 a*x+b*y=gcd(a,b)
ll exgcd(ll a, ll b, ll &x, ll &y) {
    if (b == 0) {
        x = 1;      // a*1 + 0*0 = a
        y = 0;
        return a;
    }

    ll x1, y1;
    ll d = exgcd(b, a % b, x1, y1); // 递归求 b*x1+(a%b)*y1=d
    x = y1;                         // 回代得到原方程的 x
    y = x1 - (a / b) * y1;         // 回代得到原方程的 y
    return d;
}

// 求 ax ≡ b (mod m) 的一个解；要求 gcd(a,m) 能整除 b
ll solve_congruence(ll a, ll b, ll m) {
    ll x, y;
    ll d = exgcd(a, m, x, y);
    if (b % d != 0) return -1; // 裴蜀定理：无整数解
    ll mod2 = m / d;
    // 将特解缩放 b/d，并规范到 [0,mod2-1]
    return ( (__int128)x * (b / d) % mod2 + mod2 ) % mod2;
}

int main() {
    ios::sync_with_stdio(false);
    cin.tie(nullptr);

    ll a, b, c;
    cin >> a >> b >> c;
    ll x, y;
    ll d = exgcd(a, b, x, y);
    if (c % d != 0) {
        cout << "No solution\n";
    } else {
        // 将 ax+by=d 的一组解按 c/d 倍缩放
        __int128 xx = (__int128)x * (c / d);
        __int128 yy = (__int128)y * (c / d);
        cout << (ll)xx << ' ' << (ll)yy << '\n';
    }
    return 0;
}
```

**时间复杂度：** $O(\log\min(a,b))$。

**注意：** 若输入允许负数，要统一处理 gcd 的正负号；如果要输出特别大的特解，需使用 `__int128` 或进一步约束结果范围。`P5656` 还涉及通解和正整数解范围分析，本代码展示 exgcd 核心及线性同余方程用法。

## 模板补充：扩展欧拉定理（P5091）

题目：[P5091 【模板】扩展欧拉定理](https://www.luogu.com.cn/problem/P5091)（洛谷难度：提高）。

**算法用途：** 当指数 $b$ 是很长的十进制整数时，求 $a^b\bmod m$。

若 $\gcd(a,m)=1$，可直接用欧拉定理将指数对 $\varphi(m)$ 取模。若不互质，使用扩展欧拉定理：当原指数足够大时，可将指数化为 $b\bmod\varphi(m)+\varphi(m)$。

```cpp
#include <bits/stdc++.h>
using namespace std;
using ll = long long;
using i128 = __int128_t;

// 计算欧拉函数 phi(m)
ll get_phi(ll m) {
    ll x = m, res = m;
    for (ll p = 2; p * p <= x; p++) {
        if (x % p == 0) {
            res = res / p * (p - 1); // 每发现一个质因子 p，乘上 (1-1/p)
            while (x % p == 0) x /= p;
        }
    }
    if (x > 1) res = res / x * (x - 1); // 剩余的大质因子
    return res;
}

// 安全乘法取模：避免 a*b 在 long long 中溢出
ll mul_mod(ll a, ll b, ll mod) {
    return (ll)((i128)a * b % mod);
}

ll qpow(ll a, ll b, ll mod) {
    ll ans = 1 % mod;
    a %= mod;
    while (b) {
        if (b & 1) ans = mul_mod(ans, a, mod);
        a = mul_mod(a, a, mod);
        b >>= 1;
    }
    return ans;
}

// 将十进制大整数指数读成 b mod phi，并判断原指数是否 >= phi
pair<ll, bool> read_exp_mod(const string &s, ll phi) {
    ll x = 0;
    bool large = false;
    for (char c : s) {
        x = x * 10 + (c - '0');
        if (x >= phi) {
            large = true;
            x %= phi;
        }
    }
    return {x, large};
}

int main() {
    ios::sync_with_stdio(false);
    cin.tie(nullptr);

    ll a, m;
    string b;
    cin >> a >> m >> b;

    ll phi = get_phi(m);
    auto [e, large] = read_exp_mod(b, phi);
    if (large) e += phi; // 扩展欧拉降幂：大指数补回一个 phi

    cout << qpow(a, e, m) << '\n';
    return 0;
}
```

**注意：** `read_exp_mod` 中 `x*10` 的中间值要与题目范围匹配；P5091 的数据范围允许该写法。若模数极大，应保留 `__int128` 乘法保护。

## 模板补充：计算几何基础——向量、叉积、极角排序与线段相交（P2742）

题目：[P2742 【模板】二维凸包](https://www.luogu.com.cn/problem/P2742)（洛谷难度：提高）。P2742 直接对应凸包；本节的点积、叉积、极角排序和线段判交是原稿保留的几何基础工具，并非每个小函数都有单独的“【模板】”题。

**向量叉积：** 对向量 $\vec a=(a_x,a_y)$、$\vec b=(b_x,b_y)$：

$$
\operatorname{cross}(a,b)=a_xb_y-a_yb_x.
$$

叉积大于 $0$ 表示从 $a$ 转向 $b$ 为逆时针，小于 $0$ 表示顺时针，等于 $0$ 表示共线。

```cpp
#include <bits/stdc++.h>
using namespace std;
using ll = long long;
const double EPS = 1e-10;

struct Point {
    double x, y;
    Point(double x = 0, double y = 0) : x(x), y(y) {}

    Point operator+(const Point &b) const { return {x + b.x, y + b.y}; }
    Point operator-(const Point &b) const { return {x - b.x, y - b.y}; }
    Point operator*(double k) const { return {x * k, y * k}; }
    Point operator/(double k) const { return {x / k, y / k}; }
    bool operator==(const Point &b) const { return fabs(x - b.x) <= EPS && fabs(y - b.y) <= EPS; } // 浮点坐标相等判断
};

int sign(double x) { // 浮点数符号判断，避免直接比较微小误差
    if (fabs(x) < EPS) return 0;
    return x < 0 ? -1 : 1;
}

double dot(Point a, Point b) { // 点积：用于投影、夹角和距离判断
    return a.x * b.x + a.y * b.y;
}

double cross(Point a, Point b) { // 向量叉积
    return a.x * b.y - a.y * b.x;
}

double norm2(Point a) { return dot(a, a); } // 向量长度平方

double length(Point a) { return sqrt(norm2(a)); } // 向量长度

int cmp(double x, double y) { return sign(x - y); } // 带 EPS 的比较：小于/等于/大于对应 -1/0/1

double get_angle(Point a, Point b) { // 求两向量夹角（弧度），需保证向量非零
    double cs = dot(a, b) / (length(a) * length(b));
    cs = max(-1.0, min(1.0, cs)); // 防止浮点误差使 acos 的参数略超 [-1,1]
    return acos(cs);
}

double cross(Point a, Point b, Point c) { // 三点叉积，判断 a->b 到 a->c 的转向
    return cross(b - a, c - a);
}

Point line_projection(Point p, Point a, Point b) { // 点 p 在直线 AB 上的投影，要求 a!=b
    Point v = b - a;
    return a + v * (dot(v, p - a) / dot(v, v));
}

double triangle_area2(Point a, Point b, Point c) { // 三角形有向面积的 2 倍
    return cross(a, b, c);
}

double polygon_area(const vector<Point> &p) { // 多边形有向面积；点按环绕顺序给出
    double s = 0;
    int n = (int)p.size();
    for (int i = 0; i < n; i++) s += cross(p[i], p[(i + 1) % n]);
    return s / 2.0;
}

bool on_segment(Point p, Point a, Point b) {
    // p 与 a、b 共线，且 p 位于线段的包围范围内
    return sign(cross(a, b, p)) == 0 && sign(dot(p - a, p - b)) <= 0;
}

bool segment_intersection(Point a, Point b, Point c, Point d) {
    // 包含端点接触和共线重叠的情况
    int c1 = sign(cross(a, b, c));
    int c2 = sign(cross(a, b, d));
    int c3 = sign(cross(c, d, a));
    int c4 = sign(cross(c, d, b));
    if (c1 == 0 && on_segment(c, a, b)) return true;
    if (c2 == 0 && on_segment(d, a, b)) return true;
    if (c3 == 0 && on_segment(a, c, d)) return true;
    if (c4 == 0 && on_segment(b, c, d)) return true;
    return c1 * c2 < 0 && c3 * c4 < 0;
}

double distance_to_line(Point p, Point a, Point b) {
    // 点到直线距离 = |叉积| / 直线方向向量长度；要求 a != b
    return fabs(cross(b - a, p - a)) / length(b - a);
}

double distance_to_segment(Point p, Point a, Point b) {
    if (sign(length(b - a)) == 0) return length(p - a); // 退化线段
    Point ab = b - a;
    if (dot(p - a, ab) < 0) return length(p - a); // 垂足在线段 a 左侧
    if (dot(p - b, ab) > 0) return length(p - b); // 垂足在线段 b 右侧
    return distance_to_line(p, a, b); // 垂足在线段内部
}

Point line_intersection(Point p, Point v, Point q, Point w) {
    // 直线 p+t*v 与 q+s*w 的交点；调用前需保证 cross(v,w) != 0
    double t = cross(q - p, w) / cross(v, w);
    return p + v * t;
}

Point rotate_clockwise(Point a, double rad) {
    // 将向量顺时针旋转 rad 弧度（不是角度）
    return {a.x * cos(rad) + a.y * sin(rad),
            -a.x * sin(rad) + a.y * cos(rad)};
}

// 极角排序：适用于整数坐标，先按半平面分组，再用叉积比较角度
struct IPoint { ll x, y; };

int half(const IPoint &p) {
    // 上半平面（含正 x 轴）排在前面，避免 atan2 浮点误差
    return (p.y > 0 || (p.y == 0 && p.x >= 0)) ? 0 : 1;
}

__int128 cross128(IPoint a, IPoint b) {
    return (__int128)a.x * b.y - (__int128)a.y * b.x;
}

bool polar_cmp(IPoint a, IPoint b) {
    if (half(a) != half(b)) return half(a) < half(b);
    __int128 c = cross128(a, b);
    if (c != 0) return c > 0; // 叉积为正，a 的极角小于 b
    // 共线时按距离由近到远，保证比较器满足严格弱序
    __int128 da = (__int128)a.x * a.x + (__int128)a.y * a.y;
    __int128 db = (__int128)b.x * b.x + (__int128)b.y * b.y;
    return da < db;
}

int main() {
    ios::sync_with_stdio(false);
    cin.tie(nullptr);

    // 示例：读入向量并按极角排序。实际题目可将点减去指定极点后再排序。
    int n;
    cin >> n;
    vector<IPoint> p(n);
    for (auto &v : p) cin >> v.x >> v.y;
    sort(p.begin(), p.end(), polar_cmp);
    for (auto v : p) cout << v.x << ' ' << v.y << '\n';
    return 0;
}
```

**原稿修正说明：** 原稿中 `atan2cmp` 的最后一行误写成 `a.angle < a.angle`，应为 `a.angle < b.angle`；浮点比较器使用 EPS 时还可能破坏严格弱序。本节改用整数坐标 + `__int128` 叉积完成稳定的极角比较。若题目坐标为实数，可先计算 `atan2(y,x)` 后排序，并用距离处理共线方向。

## 模板补充：凸包 Andrew 算法与旋转卡壳（P2742）

题目：[P2742 【模板】二维凸包](https://www.luogu.com.cn/problem/P2742)（洛谷难度：提高）。P2742 对应 Andrew 求凸包。旋转卡壳是凸包直径的进一步应用；经典洛谷题 P1452 的难度高于本资料的收录上限，因此这里只保留算法模板，不将 P1452 列为本资料的练习题。

```cpp
#include <bits/stdc++.h>
using namespace std;
using ll = long long;
using i128 = __int128_t;

struct Point {
    ll x, y;
    bool operator<(const Point &b) const {
        if (x != b.x) return x < b.x; // 先按 x 排序
        return y < b.y;               // x 相同时按 y 排序
    }
    bool operator==(const Point &b) const {
        return x == b.x && y == b.y;
    }
};

// 叉积：判断 a->b 再到 a->c 的转向
 i128 cross(Point a, Point b, Point c) {
    return ((i128)b.x - a.x) * ((i128)c.y - a.y)
         - ((i128)b.y - a.y) * ((i128)c.x - a.x);
}

// 两点距离平方；比较距离时不必开方
 i128 abs128(i128 x) { return x < 0 ? -x : x; }

i128 dist2(Point a, Point b) {
    i128 dx = (i128)a.x - b.x;
    i128 dy = (i128)a.y - b.y;
    return dx * dx + dy * dy;
}

vector<Point> convex_hull(vector<Point> p) {
    sort(p.begin(), p.end());
    p.erase(unique(p.begin(), p.end()), p.end()); // 去除重复点
    int n = (int)p.size();
    if (n <= 1) return p;

    vector<Point> h;
    // 构造下凸壳：遇到非左转（叉积 <= 0）就弹出中间点
    for (auto v : p) {
        while (h.size() >= 2 && cross(h[h.size() - 2], h.back(), v) <= 0)
            h.pop_back();
        h.push_back(v);
    }

    // 构造上凸壳：反向扫描，避免重复加入两端点
    int lower_size = (int)h.size();
    for (int i = n - 2; i >= 0; i--) {
        while ((int)h.size() > lower_size &&
               cross(h[h.size() - 2], h.back(), p[i]) <= 0)
            h.pop_back();
        h.push_back(p[i]);
    }
    h.pop_back(); // 首尾点重复，删除最后一个
    return h;
}

// 旋转卡壳：在凸包上求直径平方；h 中点按逆时针排列且不重复首点
 i128 rotating_calipers(const vector<Point> &h) {
    int n = (int)h.size();
    if (n <= 1) return 0;
    if (n == 2) return dist2(h[0], h[1]);

    int j = 1;
    i128 ans = 0;
    for (int i = 0; i < n; i++) {
        int ni = (i + 1) % n;
        // j 是与边 h[i]-h[ni] 对应的最远对踵点
        while (abs128(cross(h[i], h[ni], h[(j + 1) % n])) >
               abs128(cross(h[i], h[ni], h[j]))) {
            j = (j + 1) % n;
        }
        ans = max(ans, dist2(h[i], h[j]));
        ans = max(ans, dist2(h[ni], h[j]));
        int nj = (j + 1) % n;
        // 若两条边平行，下一对踵点也可能达到同样面积，需一并更新直径候选
        if (abs128(cross(h[i], h[ni], h[nj])) ==
            abs128(cross(h[i], h[ni], h[j]))) {
            ans = max(ans, dist2(h[i], h[nj]));
            ans = max(ans, dist2(h[ni], h[nj]));
        }
    }
    return ans;
}

int main() {
    ios::sync_with_stdio(false);
    cin.tie(nullptr);

    int n;
    cin >> n;
    vector<Point> p(n);
    for (auto &v : p) {
        long double x, y;
        cin >> x >> y;                 // P2742 坐标最多有两位小数
        v.x = llround(x * 100);        // 放大 100 倍转为整数，避免浮点叉积误差
        v.y = llround(y * 100);
    }

    vector<Point> h = convex_hull(p);
    // 计算凸包周长：坐标放大了 100 倍，边长最后要除以 100
    long double perimeter = 0;
    for (int i = 0; i < (int)h.size(); i++) {
        int j = (i + 1) % h.size();
        perimeter += sqrtl((long double)dist2(h[i], h[j])) / 100.0L;
    }
    cout << fixed << setprecision(2) << perimeter << '\n';

    // 若题目要求凸包直径平方，可使用：i128 d2 = rotating_calipers(h);
    // 当前坐标放大 100 倍，真实直径平方应为 d2 / 10000。
    return 0;
}
```

**时间复杂度：** Andrew 凸包 $O(n\log n)$；凸包上的旋转卡壳 $O(h)$，其中 $h$ 为凸包顶点数。

**注意：** 叉积和距离平方可能远超 `int`，整数坐标题建议使用 `long long` 或 `__int128`。旋转卡壳要求凸包点按环绕顺序排列；点数很少或全部共线时要特别处理。

## 模板补充：记忆化搜索求期望（P4316）

相关题目：[P4316 绿豆蛙的归宿](https://www.luogu.com.cn/problem/P4316)（本题是期望 DP 应用题，不是标题带“【模板】”的模板题）。

**算法用途：** 在有向无环图中，若每个点等概率选择一条出边，可以通过记忆化搜索求从起点到终点的期望路径长度。

设 $f[u]$ 为从 $u$ 到终点的期望代价，$deg[u]$ 为出度，则：

$$
f[u]=\frac{1}{deg[u]}\sum_{(u,v,w)}(w+f[v]).
$$

```cpp
#include <bits/stdc++.h>
using namespace std;

struct Edge { int to, w; };
vector<vector<Edge>> g;
vector<int> vis;
vector<long double> dp;

long double dfs(int u, int target) {
    if (u == target) return 0; // 到达终点后，不再产生额外代价
    if (vis[u]) return dp[u]; // 记忆化：避免重复计算
    vis[u] = 1;

    long double sum = 0;
    for (auto e : g[u]) {
        // 选择边 (u -> v) 的概率相同，边权加上后继状态期望
        sum += e.w + dfs(e.to, target);
    }
    dp[u] = sum / g[u].size(); // 对所有出边取平均
    return dp[u];
}

int main() {
    ios::sync_with_stdio(false);
    cin.tie(nullptr);

    int n, m;
    cin >> n >> m;
    g.resize(n + 1);
    for (int i = 0; i < m; i++) {
        int u, v, w;
        cin >> u >> v >> w;
        g[u].push_back({v, w});
    }

    vis.assign(n + 1, 0);
    dp.assign(n + 1, 0);
    cout << fixed << setprecision(2) << (double)dfs(1, n) << '\n';
    return 0;
}
```

**适用条件：** 该递归写法要求状态转移图无环，并保证从起点可到达终点且非终点节点有出边。原稿中使用 `f[u] > 0` 判断是否计算过是不稳妥的，因为期望可能恰好等于 $0$；应使用单独的 `vis` 数组。

## 模板补充：欧拉函数、莫比乌斯函数与整数分块

**模板说明：** 原稿把线性筛求欧拉函数、线性筛求莫比乌斯函数与整数分块放在同一节。它们是经典数论工具，但并没有一个完全一一对应的洛谷“【模板】”题目；素数筛基础可参考 [P3383 【模板】线性筛素数](https://www.luogu.com.cn/problem/P3383)。本节保留原算法方向，并将缺失的数组、类型和初始化补齐。

### 1. 线性筛同时求欧拉函数和莫比乌斯函数

```cpp
#include <bits/stdc++.h>
using namespace std;

vector<int> primes, phi, mu;
vector<bool> is_comp;

void linear_sieve(int n) {
    primes.clear();
    phi.assign(n + 1, 0);
    mu.assign(n + 1, 0);
    is_comp.assign(n + 1, false);

    phi[1] = 1;
    mu[1] = 1;
    for (int i = 2; i <= n; i++) {
        if (!is_comp[i]) {
            primes.push_back(i); // i 没被筛掉，说明是质数
            phi[i] = i - 1;      // phi(p)=p-1
            mu[i] = -1;           // 质数含一个不同质因子
        }

        for (int p : primes) {
            if (1LL * i * p > n) break;
            int x = i * p;
            is_comp[x] = true;
            if (i % p == 0) {
                // p 已经是 i 的质因子：phi(ip)=p*phi(i)，mu(ip)=0
                phi[x] = phi[i] * p;
                mu[x] = 0;
                break; // 线性筛关键：每个合数只被最小质因子筛一次
            }
            // p 不整除 i：phi(ip)=phi(i)*(p-1)，mu(ip)=-mu(i)
            phi[x] = phi[i] * (p - 1);
            mu[x] = -mu[i];
        }
    }
}
```

### 2. 莫比乌斯前缀和 + 整数分块

莫比乌斯反演中常出现：

$$
\sum_{i=1}^{n}\mu(i)\left\lfloor\frac{A}{i}\right\rfloor\left\lfloor\frac{B}{i}\right\rfloor.
$$

因为 $\lfloor A/i\rfloor$ 和 $\lfloor B/i\rfloor$ 在一段连续区间上保持不变，可以把相同商值的区间合并，降低枚举次数。

```cpp
#include <bits/stdc++.h>
using namespace std;
using ll = long long;

vector<int> mu, primes;
vector<bool> is_comp;
vector<ll> prefix_mu;

void init_mu(int n) {
    mu.assign(n + 1, 0);
    is_comp.assign(n + 1, false);
    primes.clear();
    mu[1] = 1;

    for (int i = 2; i <= n; i++) {
        if (!is_comp[i]) {
            primes.push_back(i);
            mu[i] = -1;
        }
        for (int p : primes) {
            if (1LL * i * p > n) break;
            is_comp[i * p] = true;
            if (i % p == 0) {
                mu[i * p] = 0;
                break;
            }
            mu[i * p] = -mu[i];
        }
    }

    prefix_mu.assign(n + 1, 0);
    for (int i = 1; i <= n; i++) prefix_mu[i] = prefix_mu[i - 1] + mu[i];
}

// 统计 1<=x<=A、1<=y<=B 且 gcd(x,y)=1 的有序数对数量
ll coprime_pairs(ll A, ll B) {
    ll n = min(A, B), ans = 0;
    for (ll l = 1, r; l <= n; l = r + 1) {
        ll qa = A / l, qb = B / l;
        // 找到两个整除商同时不变的最大右端点
        r = min(A / qa, B / qb);
        ans += (prefix_mu[r] - prefix_mu[l - 1]) * qa * qb;
    }
    return ans;
}

int main() {
    ios::sync_with_stdio(false);
    cin.tie(nullptr);

    ll A, B;
    cin >> A >> B;
    int lim = (int)min(A, B); // 需保证可在内存中筛到该范围
    init_mu(lim);
    cout << coprime_pairs(A, B) << '\n';
    return 0;
}
```

**注意：** 整数分块的 `r=min(A/(A/l),B/(B/l))` 依赖当前 `l` 所对应的商非零。本模板的 `l` 最大不超过 `min(A,B)`，因此两个商均至少为 1。若题目数据范围太大，不能直接筛到 $\min(A,B)$，需要结合题目进一步预处理或使用杜教筛等方法。

## 模板补充：容斥原理

**算法用途：** 计算多个集合并集的元素个数，或统计至少满足一个整除条件的整数个数。

若 $A_i$ 表示能被第 $i$ 个质数整除的数，则：

$$
\left|\bigcup A_i\right|=\sum|A_i|-\sum|A_i\cap A_j|+\sum|A_i\cap A_j\cap A_k|-\cdots.
$$

原稿使用二进制枚举子集，适用于条件数量较少（例如 $m\le 20$）的情况。下面代码统计 $[1,n]$ 中至少能被给定一个质数整除的数的数量。

```cpp
#include <bits/stdc++.h>
using namespace std;
using ll = long long;

ll count_divisible_by_any(ll n, const vector<ll> &p) {
    int m = (int)p.size();
    ll ans = 0;

    // 枚举所有非空子集；每个子集对应若干整除条件的交集
    for (int mask = 1; mask < (1 << m); mask++) {
        ll product = 1;
        int bits = 0;
        bool too_large = false;

        for (int j = 0; j < m; j++) {
            if (mask & (1 << j)) {
                bits++;
                // 先判断再相乘，避免 product*p[j] 溢出
                if (product > n / p[j]) {
                    too_large = true;
                    break;
                }
                product *= p[j];
            }
        }
        if (too_large) continue; // 乘积大于 n，交集里没有正整数

        ll cnt = n / product; // 同时被该子集所有质数整除的个数
        if (bits & 1) ans += cnt; // 奇数个集合：加
        else ans -= cnt;          // 偶数个集合：减
    }
    return ans;
}

int main() {
    ios::sync_with_stdio(false);
    cin.tie(nullptr);

    ll n;
    int m;
    cin >> n >> m;
    vector<ll> p(m);
    for (auto &x : p) cin >> x;
    cout << count_divisible_by_any(n, p) << '\n';
    return 0;
}
```

**注意：** 输入的 `p[i]` 需为互不相同的质数，或者至少保证所用交集计数 `n/product` 正确；若是一般集合/一般倍数条件，需要重新定义交集的计数方式。复杂度为 $O(m2^m)$。


## 1. Manacher（P3805）

题目：[P3805 【模板】Manacher](https://www.luogu.com.cn/problem/P3805)

**算法用途：** 在线性时间内求字符串中的最长回文子串长度。

**核心思想：** 对每个中心位置维护已经求出的最长回文半径。利用当前最右回文串的对称性，初始化新位置的半径，再向两侧尝试扩展。

下面使用奇数回文半径 `d1[i]` 和偶数回文半径 `d2[i]` 的写法，不需要插入特殊字符。

```cpp
#include <bits/stdc++.h>
using namespace std;

int main() {
    ios::sync_with_stdio(false);
    cin.tie(nullptr);

    string s;
    cin >> s;
    int n = (int)s.size();
    vector<int> d1(n), d2(n);
    int ans = 0;

    // 奇数长度回文：中心为 i，d1[i] 表示包含中心的半径长度
    for (int i = 0, l = 0, r = -1; i < n; i++) {
        int k = (i > r) ? 1 : min(d1[l + r - i], r - i + 1);
        while (i - k >= 0 && i + k < n && s[i - k] == s[i + k]) k++;
        d1[i] = k;
        ans = max(ans, 2 * k - 1);
        if (i + k - 1 > r) {
            l = i - k + 1;
            r = i + k - 1;
        }
    }

    // 偶数长度回文：中心位于 i-1 与 i 之间，d2[i] 为半径长度
    for (int i = 0, l = 0, r = -1; i < n; i++) {
        int k = (i > r) ? 0 : min(d2[l + r - i + 1], r - i + 1);
        while (i - k - 1 >= 0 && i + k < n && s[i - k - 1] == s[i + k]) k++;
        d2[i] = k;
        ans = max(ans, 2 * k);
        if (i + k - 1 > r) {
            l = i - k;
            r = i + k - 1;
        }
    }

    cout << ans << '\n';
    return 0;
}
```

**时间复杂度：** $O(n)$。

---

# 五、提高+/省选−：高级字符串与数值计算

## 模板补充：自适应辛普森积分（P4525）

题目：[P4525 【模板】自适应辛普森法 1](https://www.luogu.com.cn/problem/P4525)（洛谷难度：提高+/省选−）。

**算法用途：** 近似计算定积分，适用于函数在区间内较平滑、能够通过细分区间逼近积分值的场景。

**核心思想：** 用抛物线近似一段曲线的积分；若把区间分成两半后的辛普森结果与整段辛普森结果差异足够小，就认为近似精度达标，否则递归细分。

```cpp
#include <bits/stdc++.h>
using namespace std;
using ld = long double;

const ld EPS = 1e-8L;
ld A, B, C, D;

// 被积函数。P4525 的题面为 (c*x+d)/(a*x+b)
ld f(ld x) {
    return (C * x + D) / (A * x + B);
}

// 对区间 [l,r] 使用一次辛普森公式近似积分
ld simpson(ld l, ld r) {
    ld mid = (l + r) / 2;
    return (r - l) * (f(l) + 4 * f(mid) + f(r)) / 6;
}

// 自适应辛普森：whole 是整个 [l,r] 的一次辛普森近似值
ld adaptive_simpson(ld l, ld r, ld whole) {
    ld mid = (l + r) / 2;
    ld left = simpson(l, mid);  // 左半段的近似积分
    ld right = simpson(mid, r); // 右半段的近似积分

    // 两半之和与整段近似足够接近，接受细分结果并加上误差修正
    if (fabsl(left + right - whole) <= 15 * EPS)
        return left + right + (left + right - whole) / 15;

    // 误差还较大，继续对左右两段递归细分
    return adaptive_simpson(l, mid, left) + adaptive_simpson(mid, r, right);
}

int main() {
    ios::sync_with_stdio(false);
    cin.tie(nullptr);

    ld L, R;
    cin >> A >> B >> C >> D >> L >> R;
    ld whole = simpson(L, R); // 先计算整段的一次近似
    cout << fixed << setprecision(6) << adaptive_simpson(L, R, whole) << '\n';
    return 0;
}
```

**原稿修正说明：** 原代码的 `asr(a,b,ans)` 内部错误地使用了全局 `l,r`，并且局部变量名与函数参数冲突；上面统一使用函数参数传递区间，并加入误差修正项。

**注意：** EPS 需要根据题目精度和函数性质调整。递归版要求积分区间内函数可积且没有未处理的奇点；题目保证分母不为 0 且积分收敛。

## 模板补充：旋转卡壳进阶说明

旋转卡壳代码已放在“凸包 Andrew 算法”一节中，和凸包放在一起学习更容易理解。需要注意：洛谷经典凸包直径题 P1452 属于“省选/NOI−”，超过本资料的难度上限，因此不在本模板题索引中作为练习推荐。学习时先掌握 P2742 的 Andrew 凸包，再将旋转卡壳作为拓展阅读。


## 1. AC 自动机（P3808）

题目：[P3808 【模板】AC 自动机（简单版）](https://www.luogu.com.cn/problem/P3808)

**算法用途：** 同时在一个文本串中匹配多个模式串，适用于多关键词检索。

**核心思想：** AC 自动机 = Trie 树 + 失配指针（Fail 指针）。Fail 指针表示当前匹配失败后，应该跳转到哪个仍可能匹配的前缀状态。

```cpp
#include <bits/stdc++.h>
using namespace std;

const int SIGMA = 26;

struct Node {
    int ch[SIGMA]{}; // Trie 的子节点编号，0 表示不存在
    int fail = 0;    // 失配指针
    int cnt = 0;     // 以当前节点为结尾的模式串数量（允许重复串）
    bool vis = false; // 当前终止节点是否已经统计过
};

vector<Node> tr;

void insert_word(const string &s) {
    int u = 0;
    for (char c : s) {
        int x = c - 'a';
        if (!tr[u].ch[x]) {
            tr[u].ch[x] = (int)tr.size();
            tr.emplace_back();
        }
        u = tr[u].ch[x];
    }
    tr[u].cnt++; // 相同模式串可能出现多次，按题意保留数量
}

// BFS 建立所有节点的 fail 指针，并补全自动机转移
void build() {
    queue<int> q;
    for (int c = 0; c < SIGMA; c++) {
        int v = tr[0].ch[c];
        if (v) q.push(v); // 根节点的儿子 fail 默认为 0
    }

    while (!q.empty()) {
        int u = q.front();
        q.pop();

        for (int c = 0; c < SIGMA; c++) {
            int v = tr[u].ch[c];
            if (v) {
                // fail[v] 是 fail[u] 沿字符 c 转移到的状态
                tr[v].fail = tr[tr[u].fail].ch[c];
                q.push(v);
            } else {
                // 若没有真实儿子，直接使用 fail 状态的转移，避免匹配时反复跳 fail
                tr[u].ch[c] = tr[tr[u].fail].ch[c];
            }
        }
    }
}

int query_text(const string &text) {
    int u = 0, ans = 0;
    for (char c : text) {
        u = tr[u].ch[c - 'a']; // 自动机转移到下一个状态

        // 沿 fail 链统计本次新出现的模式串终止节点
        int j = u;
        while (j != 0 && !tr[j].vis) {
            ans += tr[j].cnt;
            tr[j].vis = true; // 每个模式串只统计一次
            j = tr[j].fail;
        }
    }
    return ans;
}

int main() {
    ios::sync_with_stdio(false);
    cin.tie(nullptr);

    int n;
    cin >> n;
    tr.reserve(1000005); // 本题模式串总长度不超过 1e6
    tr.emplace_back();   // 0 号节点作为根节点

    for (int i = 1; i <= n; i++) {
        string s;
        cin >> s;
        insert_word(s);
    }

    string text;
    cin >> text;
    build();
    cout << query_text(text) << '\n';
    return 0;
}
```

**复杂度：** 建树和构建 Fail 指针为模式串总长度的线性复杂度；文本扫描的自动机转移为 $O(|text|)$。上述去重统计通过 `vis` 保证每个终止节点只沿 Fail 链统计一次。

**注意事项：** 该代码对应 P3808 的小写英文字母字符集。若字符集、输出要求或“重复模式串是否分别计数”的规则发生变化，需要相应调整。

---

# 六、统一难度目录与模板使用说明

## 1. 本文档内所有模板的难度顺序

本文以洛谷题目页面当前展示的难度档次作为排序基准。算法本身没有绝对固定的难度，表格中的难度主要依据对应洛谷模板题；标注“相关应用题”或“原稿扩展”的内容，不伪称为洛谷同名模板题。

| 难度 | 算法模板 / 原稿内容 | 对应洛谷题目 |
|---|---|---|
| 普及− | 快速幂 | [P1226](https://www.luogu.com.cn/problem/P1226) |
| 普及− | 字符串哈希 | [P3370](https://www.luogu.com.cn/problem/P3370) |
| 普及− | 线性筛素数 | [P3383](https://www.luogu.com.cn/problem/P3383) |
| 普及 | 堆、并查集、单调栈、Trie | [P3378](https://www.luogu.com.cn/problem/P3378)、[P3367](https://www.luogu.com.cn/problem/P3367)、[P5788](https://www.luogu.com.cn/problem/P5788)、[P8306](https://www.luogu.com.cn/problem/P8306) |
| 普及 | 最小生成树、Dijkstra、负环、乘法逆元、ST 表、LCA | [P3366](https://www.luogu.com.cn/problem/P3366)、[P4779](https://www.luogu.com.cn/problem/P4779)、[P3385](https://www.luogu.com.cn/problem/P3385)、[P3811](https://www.luogu.com.cn/problem/P3811)、[P3865](https://www.luogu.com.cn/problem/P3865)、[P3379](https://www.luogu.com.cn/problem/P3379) |
| 普及 | 整数/小数三分（原稿扩展）、卡特兰数（相关应用） | [P3382](https://www.luogu.com.cn/problem/P3382)、[P1044](https://www.luogu.com.cn/problem/P1044) |
| 普及+/提高− | 树状数组、KMP、线段树、Tarjan 缩点、割点、二分图匹配、矩阵快速幂、Nim 游戏 | [P3374](https://www.luogu.com.cn/problem/P3374)、[P3368](https://www.luogu.com.cn/problem/P3368)、[P3375](https://www.luogu.com.cn/problem/P3375)、[P3372](https://www.luogu.com.cn/problem/P3372)、[P3373](https://www.luogu.com.cn/problem/P3373)、[P3387](https://www.luogu.com.cn/problem/P3387)、[P3388](https://www.luogu.com.cn/problem/P3388)、[P3386](https://www.luogu.com.cn/problem/P3386)、[P3390](https://www.luogu.com.cn/problem/P3390)、[P2197](https://www.luogu.com.cn/problem/P2197) |
| 提高 | Manacher、组合数/Lucas、exgcd、扩展欧拉、二维凸包/计算几何 | [P3805](https://www.luogu.com.cn/problem/P3805)、[P3807](https://www.luogu.com.cn/problem/P3807)、[P5656](https://www.luogu.com.cn/problem/P5656)、[P5091](https://www.luogu.com.cn/problem/P5091)、[P2742](https://www.luogu.com.cn/problem/P2742) |
| 提高（相关应用题） | 记忆化搜索求期望 | [P4316](https://www.luogu.com.cn/problem/P4316)（非模板题） |
| 提高+/省选− | AC 自动机、自适应辛普森积分 | [P3808](https://www.luogu.com.cn/problem/P3808)、[P4525](https://www.luogu.com.cn/problem/P4525) |
| 提高+/省选−（原稿扩展，无同难度内同名模板题） | 欧拉/莫比乌斯函数 + 整数分块、容斥原理、旋转卡壳扩展 | 原稿保留；旋转卡壳经典题 P1452 超出本文难度上限，故不列为练习 |

## 2. 对原稿代码的整理说明

- **计算几何常规模板：** 保留点、向量、点积、叉积、夹角、顺时针旋转、线段距离、直线交点、投影和多边形面积等工具；修正线段相交判断，增加共线端点检查，并补回浮点点相等判断。
- **极角排序 / 向量叉积：** 将重复代码合并为一套清晰的点积、叉积和极角排序工具；修正原 `atan2cmp` 中 `a.angle < a.angle` 的笔误，并避免使用可能破坏严格弱序的 EPS 比较器。
- **凸包与旋转卡壳：** 修正原 Andrew 代码中的栈顶更新语句、上下凸壳边界和距离溢出问题；将叉积和距离平方提升到 `__int128`。P2742 坐标最多两位小数，代码将坐标放大 100 倍后转整数计算，输出周长时再除以 100。
- **自适应辛普森：** 修正原递归中误用全局 `l,r`、局部变量与参数重名的问题，并补上常用误差修正项。
- **组合数：** 将原逐个快速幂求逆阶乘的慢写法改为“一次快速幂 + 逆向递推”；补充 Lucas 定理模板。
- **卡特兰数：** 保留原公式，说明逆元法的模数条件；给出质数模数下可直接使用的版本。
- **欧拉函数 / 莫比乌斯函数：** 补齐原稿中未声明的 `phi`、`mu` 等数组，并将两种线性筛统一为可复用版本；修正整数分块边界和 `long long` 类型。
- **矩阵快速幂：** 原稿的三阶矩阵示例缺少对应递推式，故改为通用 `Matrix` 结构体版本，避免固定维度与变量缺失问题。
- **记忆化搜索求期望：** 将原来通过 `f[u] > 0` 判断是否访问过的写法改成 `vis[]`，因为合法期望值可能是 0 或负数。
- **exgcd / 扩展欧拉：** 将中间计算改为 `long long` / `__int128`，修正原欧拉函数中的乘除笔误，补上大整数指数读入和是否达到 `phi` 的判断。
- **容斥 / SG / 三分：** 增加子集奇偶符号、乘积溢出保护、SG 的 `mex` 计算与整数三分末尾枚举说明。
- **LCA / ST 表：** 原稿代码合并进对应模板章节，逐项解释 `fa[u][j]`、`dep[]`、`st[i][j]` 和 `lg[]`，不再在文末重复放置未注释副本。

## 3. 使用模板前的检查清单

1. 先核对洛谷题面当前难度、数据范围和输入输出格式，模板题本身可能更新数据或调整难度。
2. 数组长度、字符集、模数、根节点编号、是否有负权边等，必须按题目修改。
3. 递归 DFS、Tarjan、SG、记忆化搜索要考虑递归深度与状态图是否有环。
4. 区间求和、最短路、组合数乘法和几何叉积都要核对数值范围，必要时使用 `long long` 或 `__int128`。
5. 不能只背模板，应能解释关键数组的含义、转移公式、循环不变量和算法适用条件。

## 4. 洛谷难度说明

洛谷现行难度由易到难分为：入门、普及−、普及、普及+/提高−、提高、提高+/省选−、省选/NOI−、NOI/NOI+/CTS。本文将新增与重排的重点模板控制在“提高+/省选−”及以下；原稿中旋转卡壳的经典题 P1452 属于更高档，因此只保留代码拓展，不作为推荐练习。

难度会根据洛谷页面调整，建议正式布置练习前再查看题目页面。

---
