---
title: "【GESP八级】图论算法及综合应用"
date: 2026-08-13 10:00:00
description: "本文讲解图的最小生成树（Kruskal、Prim）和最短路径（Dijkstra、Floyd）算法，以及它们在真题建模中的应用。"
categories:
  - "GESP 1~8编程题知识点大全"
  - "八级"
tags:
  - "C++"
  - "GESP"
top_img: "/images/banners/lesson-gesp-programming.jpg"
cover: "/images/covers/lesson-gesp-programming-p43.jpg"
permalink: "lesson/gesp-programming/p43/"
mathjax: true
---
> 四个地点之间有五条候选道路。若每修一条路只付一次费用，目标是选一组总价最低的道路连通全网。若道路已经修好，目标是找到从某地出发到各地的最短路线。两者可以使用完全相同的输入，却得到不同的树。
>

---

## 一、同一张图的两种答案
图有 $n$ 个顶点、$m$ 条边。带权边 $(u,v,w)$ 的权值 $w$ 可表示距离、时间或造价。无向边允许双向通行，有向边只允许从 $u$ 到 $v$。下面是一张无向图，边上的数字为权值。

<!-- 这是一个文本绘图，源码为：graph LR
    A((1)) ---|2| B((2))
    A ---|3| C((3))
    B ---|2| C
    B ---|6| D((4))
    C ---|1| D -->
![](/images/yuque/gesp-programming/45aa8946def3.svg)

四个程序都可以用以下输入复算。默认顶点编号为 $1$ 至 $n$，第一行给出 $n,m$，随后每行一条无向边。Dijkstra 程序在第一行还需加上起点 $s$，本例取 1。

```latex
4 5
1 2 2
1 3 3
2 3 2
2 4 6
3 4 1
```

| 比较项 | 最小生成树 | 从 1 出发的最短路径树 |
| --- | --- | --- |
| 选取的边 | $(1,2),(2,3),(3,4)$ | $(1,2),(1,3),(3,4)$ |
| 所选边的总权值 | $2+2+1=5$ | $2+3+1=6$ |
| 从 1 到 3 | 经 2，路长 4 | 直接到 3，路长 3 |
| 从 1 到 4 | 经 2、3，路长 5 | 经 3，路长 4 |
| 优化目标 | 所选边只算一次，总和最小 | 从源点到每个可达点都走最短路 |


**路径长度**　一条路径的长度等于沿途各边的权值之和。两点间所有可行路径的长度最小值称为最短距离。最短路可以有多条，最短距离相同。

**读题时的判断**　“让所有站点相互连通，铺设总长度最小”对应最小生成树。“从仓库到各站分别需要多久”对应单源最短路。“任意两站之间的最小费用”对应多源或全源最短路，还要看规模能否保存所有点对的答案。

---

## 二、表示方法与算法选择
| 表示 | 主要操作 | 存储量 | 适合的情况 |
| --- | --- | --- | --- |
| 边集数组 | 按权值对所有边排序 | $O(m)$ | Kruskal |
| 邻接表 | 枚举某点连出的边 | $O(n+m)$ | 稀疏图、BFS、堆优化 Dijkstra |
| 邻接矩阵 | 直接访问两点之间的权值 | $O(n^2)$ | 朴素 Prim、Floyd |
| 只存坐标 | 需要时计算两点距离 | $O(n)$ | 点对很多、边权可由坐标算出的 Prim |


邻接表可用 `vector<vector<pair<int,int>>>` 表示。插入从 $u$ 到 $v$ 的边时写 `g[u].push_back({v, w})`。无向图还要反向插入。边集数组中一条无向边存一次就够了。

| 问题与限制 | 方法 | 典型时间开销 |
| --- | --- | --- |
| 无向图，求连接全图的最小树权 | Kruskal | $O(n+m\log(m+1))$ |
| 无向稠密图，或由坐标给出完整网络 | 朴素 Prim | $O(n^2)$，另计读边 |
| 各边均为 1，求单源最少边数 | BFS | $O(n+m)$ |
| 边权非负，单源、稀疏图 | 堆优化 Dijkstra | $O(n+m\log(m+1))$ |
| 点数较少，查询许多不同点对，无负环 | Floyd | $O(n^3)$，另计读边 |


以下整数模板中，假设 $1\le n\le 2\times10^5$，单边权值绝对值不超过 $10^9$。使用矩阵或立方时间的算法还要把 $n$ 限制在更小范围。`INF` 代表不可达，必须明显大于所有合法路径长度。不存在的边与权值为 0 的边要分开表示。

---

## 三、最小生成树与 Kruskal
### 1. 树的条件与选边依据
无向图的一棵生成树包含全部顶点、连通且无环，恰有 $n-1$ 条边。原图不连通时没有生成树。只有一个点时，空边集就是生成树，总权值为 0。最小生成树允许负权，权值相同时可能有多种最优方案。

**割与安全边**　把顶点分成两个非空集合，跨越两侧的边叫跨割边。假设已经选好的边都没有跨越这个割，并且可以扩展为某棵最小生成树。取一条最轻的跨割边 $e$。若那棵树中没有 $e$，加上它会形成一个环，环上必有另一条跨割边 $f$。删去 $f$ 仍然连通，且 $w(e)\le w(f)$，也没有删掉已选边。因此总能找到一棵包含 $e$ 和已有选择的最小生成树。

### 2. 按权值合并连通块
开始时每个顶点各自成块，按边权从小到大处理边。若两端已在同一块，选这条边就会成环。否则这条边正是其中一块通向外部的最轻候选边之一，可以合并两块。

| 处理的边 | 权值 | 连通块变化 | 已选总权值 |
| --- | --- | --- | --- |
| $(3,4)$ | 1 | 3、4 合并 | 1 |
| $(1,2)$ | 2 | 1、2 合并 | 3 |
| $(2,3)$ | 2 | 两个连通块合并，已有 3 条边 | 5 |


并查集用根代表连通块。路径压缩让查找经过的点直接指向根，按大小合并让小树接到大树下面。并查集的父子关系表示集合归属，若要输出原图中选中的边，需要另存每次合并成功的那条边。

```cpp
#include <iostream>
#include <vector>
#include <algorithm>
#include <numeric>
using namespace std;

struct Edge { int u, v, w; };
struct DSU {
    vector<int> p, sz;
    explicit DSU(int n) : p(n + 1), sz(n + 1, 1) {
        iota(p.begin(), p.end(), 0);
    }
    int find(int x) {
        if (p[x] != x) p[x] = find(p[x]);
        return p[x];
    }
    bool join(int x, int y) {
        x = find(x);
        y = find(y);
        if (x == y) return false;           // 自环和形成环的边都会跳过
        if (sz[x] < sz[y]) swap(x, y);
        p[y] = x;
        sz[x] += sz[y];
        return true;
    }
};

int main() {
    int n, m;
    cin >> n >> m;
    vector<Edge> edges(m);
    for (Edge &e : edges) cin >> e.u >> e.v >> e.w;
    sort(edges.begin(), edges.end(), [](const Edge &a, const Edge &b) {
        return a.w < b.w;
    });
    DSU dsu(n);
    long long ans = 0;
    int used = 0;
    for (const Edge &e : edges) {
        if (!dsu.join(e.u, e.v)) continue;
        ans += e.w;
        if (++used == n - 1) break;         // 已经连成一棵树
    }
    if (used == n - 1) cout << ans << '\n';
    else cout << "orz\n";
}
```

开头样例输出 `5`。若删去所有与 4 相连的边，输出 `orz`。排序是主要开销，存图和并查集合计 $O(n+m)$ 空间。

---

## 四、Prim 从一个顶点扩展
已加入的点组成集合 $S$。对每个未加入的点 $v$，维护 $key[v]$ 为从 $S$ 到 $v$ 的最轻**单条边**的权值。每轮选择最小的候选值，连接对应的点，再用新点的出边更新其余候选。起点设为 0 代价，只表示它不需要接入边。

| 新加入的点 | 加入后 2 的候选 | 加入后 3 的候选 | 加入后 4 的候选 | 总权值 |
| --- | --- | --- | --- | --- |
| 1 | 2 | 3 | $\infty$ | 0 |
| 2 | 已加入 | 2 | 6 | 2 |
| 3 | 已加入 | 已加入 | 1 | 4 |
| 4 | 已加入 | 已加入 | 已加入 | 5 |


```cpp
#include <iostream>
#include <vector>
#include <algorithm>
using namespace std;

int main() {
    int n, m;
    cin >> n >> m;
    const long long INF = 1LL << 60;
    vector<vector<long long>> w(n + 1, vector<long long>(n + 1, INF));
    for (int i = 0; i < m; ++i) {
        int u, v;
        long long c;
        cin >> u >> v >> c;
        w[u][v] = w[v][u] = min(w[u][v], c); // 重边只保留最轻的
    }
    vector<long long> key(n + 1, INF);
    vector<bool> used(n + 1, false);
    key[1] = 0;
    long long ans = 0;
    for (int i = 0; i < n; ++i) {
        int u = -1;
        for (int v = 1; v <= n; ++v)
            if (!used[v] && (u == -1 || key[v] < key[u])) u = v;
        if (u == -1 || key[u] == INF) {
            cout << "orz\n";                // 剩余顶点与已选集合之间没有边
            return 0;
        }
        used[u] = true;
        ans += key[u];
        for (int v = 1; v <= n; ++v)
            if (!used[v]) key[v] = min(key[v], w[u][v]);
    }
    cout << ans << '\n';
}
```

输出同样为 `5`。每轮扫描两次顶点，共 $n$ 轮，含读入的时间为 $O(n^2+m)$，矩阵占 $O(n^2)$ 空间。若只给坐标，可按需算距离并省去矩阵。

---

## 五、Dijkstra 求非负权单源最短路
### 1. 松弛与确定最短距离
令 $dist[v]$ 是目前已找到的从起点 $s$ 到 $v$ 的最短路长。初始只有 $dist[s]=0$，其余为无穷大。若经 $u$ 到达 $v$ 更短，就令 $dist[v]=dist[u]+w(u,v)$。这一改进称为松弛。

**为何可以确定当前最小值**　取未确定点中距离最小的 $u$。若存在一条更短的路，沿着它找出第一个未确定的点 $x$。它的前驱已经处理过，因此 $dist[x]$ 不会大于这条路走到 $x$ 的长度。由于后续边非负，这个长度不超过整条路的长度，便有 $dist[x]<dist[u]$，与选取 $u$ 的条件矛盾。

**负边反例**　有向边 $1\to2$ 权 2，$1\to3$ 权 5，$3\to2$ 权 $-6$。若在点 2 第一次出堆时就确定答案，会得到 2，实际最短路为 $-1$。非负条件是上述证明的关键。

| 本轮确定的点 | $dist[1]$ | $dist[2]$ | $dist[3]$ | $dist[4]$ |
| --- | --- | --- | --- | --- |
| 初始 | 0 | $\infty$ | $\infty$ | $\infty$ |
| 1 | 0 | 2 | 3 | $\infty$ |
| 2 | 0 | 2 | 3 | 8 |
| 3 | 0 | 2 | 3 | 4 |
| 4 | 0 | 2 | 3 | 4 |


点 2 处理完时，Prim 会把 3 的候选从 3 降到 2。Dijkstra 比较的是 $2+2$ 与 $3$，所以到 3 的距离保持为 3。

### 2. 用小根堆取最小距离
下面的程序处理**无向非负权图**，首行输入 `n m s`。若使用前面的路网，第一行改为 `4 5 1`，其余五行不变。不可达点输出 `-1`。

```cpp
#include <iostream>
#include <vector>
#include <queue>
#include <functional>
#include <utility>
using namespace std;

int main() {
    int n, m, s;
    cin >> n >> m >> s;
    vector<vector<pair<int, int>>> g(n + 1);
    for (int i = 0; i < m; ++i) {
        int u, v, w;
        cin >> u >> v >> w;
        g[u].push_back({v, w});
        g[v].push_back({u, w});            // 有向图只保留上一行
    }
    const long long INF = 1LL << 60;
    vector<long long> dist(n + 1, INF);
    using State = pair<long long, int>;    // 第一项是距离，第二项是点号
    priority_queue<State, vector<State>, greater<State>> pq;
    dist[s] = 0;
    pq.push({0, s});
    while (!pq.empty()) {
        State cur = pq.top();
        pq.pop();
        long long du = cur.first;
        int u = cur.second;
        if (du != dist[u]) continue;       // 更短的记录已经入堆
        for (const auto &edge : g[u]) {
            int v = edge.first, w = edge.second;
            if (du + w < dist[v]) {
                dist[v] = du + w;
                pq.push({dist[v], v});
            }
        }
    }
    for (int v = 1; v <= n; ++v)
        cout << (dist[v] == INF ? -1 : dist[v]) << (v == n ? '\n' : ' ');
}
```

输出 `0 2 3 4`。点 4 曾以距离 8 入堆，后来又以距离 4 入堆。取出旧记录时，`8 != dist[4]`，直接跳过。入堆即标记为最终答案会丢失这次改进。松弛要用严格小于，避免在零权环上反复插入同距离的记录。

总空间 $O(n+m)$。小根堆最多保存 $O(m+1)$ 条记录，每次操作耗时 $O(\log(m+2))$。若只查一个终点，可在跳过过期记录后、该终点第一次有效出堆时结束。若还需输出路线，在每次成功松弛时记录 `pre[v] = u`，确认终点可达后沿前驱反向走到起点，再逆序输出。

---

## 六、Floyd 求任意两点之间的最短路
令 $D_k[i][j]$ 表示只允许编号 $1$ 到 $k$ 的点充当中间点时，$i$ 到 $j$ 的最短距离。起点和终点不受这一限制。考虑新开放的中间点 $k$，最短路可以沿用原路，也可以经 $k$ 中转。

$D_k[i][j]=\min(D_{k-1}[i][j],D_{k-1}[i][k]+D_{k-1}[k][j])$。

初始时允许零条边留在原地，故 $d[i][i]=0$。其他位置先置为无穷大，读边时重边取最小值。没有负环时，当前轮的 $d[i][k]$ 和 $d[k][j]$ 不会因绕过 $k$ 自己而变小，可以原地更新。

```cpp
#include <iostream>
#include <vector>
#include <algorithm>
using namespace std;

int main() {
    int n, m;
    cin >> n >> m;
    const long long INF = 1LL << 60;
    vector<vector<long long>> d(n + 1, vector<long long>(n + 1, INF));
    for (int i = 1; i <= n; ++i) d[i][i] = 0;
    for (int i = 0; i < m; ++i) {
        int u, v;
        long long w;
        cin >> u >> v >> w;
        d[u][v] = d[v][u] = min(d[u][v], w); // 无向、非负边权
    }
    for (int k = 1; k <= n; ++k) {          // 先完成整轮，再开放下一个点
        for (int i = 1; i <= n; ++i) {
            if (d[i][k] == INF) continue;
            for (int j = 1; j <= n; ++j) {
                if (d[k][j] == INF) continue;
                d[i][j] = min(d[i][j], d[i][k] + d[k][j]);
            }
        }
    }
    for (int i = 1; i <= n; ++i)
        for (int j = 1; j <= n; ++j)
            cout << (d[i][j] == INF ? -1 : d[i][j]) << (j == n ? '\n' : ' ');
}
```

开头样例的输出如下。先允许 2 中转时，$d[1][4]$ 变为 $2+6=8$。再允许 3 中转时降为 $3+1=4$。第一行恰好是单源算法的输出。

```latex
0 2 3 4
2 0 2 3
3 2 0 1
4 3 1 0
```

**循环次序**　若把 $k$ 放到最内层，只扫一轮，计算某个点对时需要的两个子问题可能还未处理。例如有向链 $1\to4\to3\to2$，按 $i,j,k$ 从小到大循环，计算 $d[1][2]$ 时仍未知 $d[1][3]$ 和 $d[4][2]$，之后也没有机会重算。

**负权与负环**　有向图中 Floyd 可处理无负环的负边，读入只更新正向，此时不可达的输出标记要与合法负距离区分。若某负环能从起点到达且还能通向终点，反复绕环可使代价无限下降，该点对没有有限最短距离。无向负边可以往返形成负权闭合路线。

---

## 七、八级真题中的建模
### 1. 上学　多次询问共享一个终点
P11966 中道路双向、边权为正，所有询问都指向同一所学校。把每条路径反向，路长保持不变。因此从学校只运行一次 Dijkstra，之后每个住址查询一次数组。总时间为 $O(n+m\log(m+1)+q)$。若道路单向，要先把每条边反向，再从共同终点出发。原题首行还有询问数 $q$，输出按询问顺序逐行给出。

### 2. 线网建设　坐标、阈值和最小生成树
P17016 中两站间仅当 $(x_i-x_j)^2+(y_i-y_j)^2\le L^2$ 时才可直连。目标是所有站点连通且线路总长最小。可用 Prim，维护最小的**距离平方**，每次确定接入边后把它的平方根累加到答案。平方在非负数上严格递增，选边的先后关系不变。

例如三点 $(0,0),(3,0),(3,4)$，两两距离为 3、4、5。若 $L=4$，答案为 `7.00`。若 $L=3$，第三个点无法接入，输出 `Impossible`。点数最多 500，按需计算距离耗时 $O(n^2)$，空间 $O(n)$。

---

## 八、洛谷练习索引
| 层次 | 题目 | 对应方法 |
| --- | --- | --- |
| 模板 | <!-- 这是一个链接，标题为：P3366 最小生成树 -->
[P3366 最小生成树](https://www.luogu.com.cn/problem/P3366) | 先用 Kruskal，对小图可与 Prim 互相核对 |
| 模板 | <!-- 这是一个链接，标题为：B3647 Floyd -->
[B3647 Floyd](https://www.luogu.com.cn/problem/B3647) | 无向连通图，处理重边，输出完整矩阵 |
| 模板 | <!-- 这是一个链接，标题为：P4779 单源最短路径（标准版） -->
[P4779 单源最短路径（标准版）](https://www.luogu.com.cn/problem/P4779) | 有向图，保留一条正向邻接记录 |
| 八级真题 | <!-- 这是一个链接，标题为：P11966 上学 -->
[P11966 上学](https://www.luogu.com.cn/problem/P11966) · 2025 年 3 月 | 共同终点转为共同起点 |
| 八级真题 | <!-- 这是一个链接，标题为：P17016 线网建设 -->
[P17016 线网建设](https://www.luogu.com.cn/problem/P17016) · 2026 年 6 月 | 距离阈值、不连通判定、实数总长 |
| 应用 | <!-- 这是一个链接，标题为：P1265 公路修建 -->
[P1265 公路修建](https://www.luogu.com.cn/problem/P1265) | 几何图按需算边，减少内存消耗 |
| 应用 | <!-- 这是一个链接，标题为：P1629 邮递员送信 -->
[P1629 邮递员送信](https://www.luogu.com.cn/problem/P1629) | 正图与反图各跑一次单源最短路 |
| 拓展 | <!-- 这是一个链接，标题为：P1119 灾后重建 -->
[P1119 灾后重建](https://www.luogu.com.cn/problem/P1119) | 按时间开放中间点，还要检验端点是否可用 |


## 九、自测与答案
| 问题 | 结果与依据 |
| --- | --- |
| 5 个点的无向图有 4 条边，一定是树吗？ | 不一定，可能有 3 个点形成环，另 2 个点单独相连 |
| 一条负权边能否用于最小生成树？ | 可以。跨割选轻边的依据不依赖非负性 |
| 同一张图的最小生成树一定唯一吗？ | 不一定。三角形三条边同权，任取两条都是最小生成树 |
| 单源最短路中某点第一次入堆就能确定答案吗？ | 不能。样例中的点 4 先得到 8，再降为 4 |
| 只有一个顶点、没有边时，生成树权值和到自身的距离各是多少？ | 都是 0 |
| $n=10^5$，能否直接开全源距离矩阵？ | 通常不能。仅 $10^{10}$ 个 8 字节元素就需约 $74.5$ GiB |


---
