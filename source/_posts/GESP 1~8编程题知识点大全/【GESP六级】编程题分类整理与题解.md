---
title: "【GESP六级】编程题分类整理与题解"
date: 2026-08-21 10:00:00
description: "本文讲解总分类与推荐训练顺序、P10250 [GESP样题 六级] 下楼梯、P10376 [GESP202403 六级]…等知识。"
categories:
  - "GESP 1~8编程题知识点大全"
  - "六级"
tags:
  - "C++"
  - "GESP"
top_img: "/images/banners/lesson-gesp-programming.jpg"
cover: "/images/covers/lesson-gesp-programming-p35.jpg"
permalink: "lesson/gesp-programming/p35/"
mathjax: true
---
---

## 一、总分类与推荐训练顺序
### 1. 线性 DP 与背包 DP
| 顺序 | 题号 | 题目 | 核心能力 |
| --- | --- | --- | --- |
| 1 | P10250 | [GESP样题 六级] 下楼梯 | 递推、斐波那契扩展 |
| 2 | P10376 | [GESP202403 六级] 游戏 | 线性 DP、计数取模 |
| 3 | P10108 | [GESP202312 六级] 闯关游戏 | DAG 动态规划 |
| 4 | P13015 | [GESP202506 六级] 学习小组 | 完全背包、整数划分 |
| 5 | P11246 | [GESP202409 六级] 小杨和整数拆分 | 完全平方数 DP |
| 6 | B3873 | [GESP202309 六级] 小杨买饮料 | 0/1 背包、容量截断 |
| 7 | P14920 | [GESP202512 六级] 道具商店 | 价值维度背包 |
| 8 | P15800 | [GESP202603 六级] 选数 | 后缀 DP、区间跳转 |
| 9 | P14075 | [GESP202509 六级] 划分字符串 | 字符串 DP、滑动限制 |
| 10 | P10721 | [GESP202406 六级] 计算得分 | 字符串分段、完全背包预处理 |


### 2. 树、图与结构性质
| 顺序 | 题号 | 题目 | 核心能力 |
| --- | --- | --- | --- |
| 11 | P10109 | [GESP202312 六级] 工作沟通 | 树上公共祖先、倍增或暴力爬父 |
| 12 | P11962 | [GESP202503 六级] 树上漫步 | 树的二分染色、奇偶距离 |
| 13 | P10722 | [GESP202406 六级] 二叉树 | DFS 序、子树操作、差分 |
| 14 | P11375 | [GESP202412 六级] 树上游走 | 完全二叉树编号、路径字符串 |
| 15 | P14076 | [GESP202509 六级] 货物运输 | 树上遍历代价、最长根路径 |
| 16 | P14919 | [GESP202512 六级] 路径覆盖 | 树形 DP、叶根路径覆盖 |
| 17 | P15801 | [GESP202603 六级] 完全二叉树 | 二叉树递归判定 |
| 18 | P13016 | [GESP202506 六级] 最大因数 | 因数树、最小质因子、LCA 思想 |


### 3. 贪心、排序与状态压缩
| 顺序 | 题号 | 题目 | 核心能力 |
| --- | --- | --- | --- |
| 19 | P11376 | [GESP202412 六级] 运送物资 | 排序贪心、交换论证 |
| 20 | P11247 | [GESP202409 六级] 算法学习 | 排序取前缀、可重排判定 |
| 21 | P11963 | [GESP202503 六级] 环线 | 环形最大子段和、单调队列 |
| 22 | P10377 | [GESP202403 六级] 好斗的牛 | 状压 DP、最短排列 |
| 23 | P10262 | [GESP样题 六级] 亲朋数 | 模数 DP、子串计数 |


---

# 第一类：线性 DP 与背包 DP
---

## 1. P10250 [GESP样题 六级] 下楼梯
题目链接：<!-- 这是一个链接，标题为：https://www.luogu.com.cn/problem/P10250 -->
[https://www.luogu.com.cn/problem/P10250](https://www.luogu.com.cn/problem/P10250)

### 题意简述
有 `N` 个台阶，每一步可以走 `1`、`2` 或 `3` 个台阶，求走完所有台阶的方案数。

### 样例
#### 输入 #1
```latex
4
```

#### 输出 #1
```latex
7
```

#### 输入 #2
```latex
10
```

#### 输出 #2
```latex
274
```

### 样例解释
样例 1 中，输入 `4`，输出 `7`。走到第 4 个台阶的方案共有 7 种：

```latex
1+1+1+1
1+1+2
1+2+1
2+1+1
2+2
1+3
3+1
```

因为每一步可以走 1、2、3 级，所以要统计所有和为 4 的走法。样例 2 中，按同样递推方式计算到第 10 级，方案数为 `274`。

### 考察知识点
+ 线性递推；
+ 动态规划入门；
+ long long 范围。

### 核心思路
设 `dp[i]` 表示走到第 `i` 个台阶的方案数。

最后一步可能来自：

+ `i - 1`；
+ `i - 2`；
+ `i - 3`。

所以：

```latex
dp[i] = dp[i-1] + dp[i-2] + dp[i-3]
```

令 `dp[0] = 1`，表示“什么都不走”也是一种构造起点的方案。

### 易错提醒
`N <= 60`，答案会超过 `int`，应使用 `long long`。

### 复杂度
+ 时间复杂度：`O(N)`；
+ 空间复杂度：`O(N)`。

### 标准 C++17 代码
```cpp
#include <bits/stdc++.h>
using namespace std;

int main() {
    ios::sync_with_stdio(false);
    cin.tie(nullptr);

    int n;
    cin >> n;

    vector<long long> dp(n + 1, 0);
    dp[0] = 1;

    for (int i = 1; i <= n; i++) {
        if (i >= 1) dp[i] += dp[i - 1];
        if (i >= 2) dp[i] += dp[i - 2];
        if (i >= 3) dp[i] += dp[i - 3];
    }

    cout << dp[n] << '\n';
    return 0;
}
```

---

## 2. P10376 [GESP202403 六级] 游戏
题目链接：<!-- 这是一个链接，标题为：https://www.luogu.com.cn/problem/P10376 -->
[https://www.luogu.com.cn/problem/P10376](https://www.luogu.com.cn/problem/P10376)

### 题意简述
初始有整数 `n`，每轮可以选择减去 `a` 或 `b`。当当前数 `<= c` 时游戏结束。问不同操作序列数量，对 `1e9+7` 取模。

即使 `a == b`，选择“减去 a”和“减去 b”也视为不同操作。

### 样例
#### 输入 #1
```latex
1 1 1 1
```

#### 输出 #1
```latex
1
```

#### 输入 #2
```latex
114 51 4 1
```

#### 输出 #2
```latex
176
```

#### 输入 #3
```latex
114514 191 9 810
```

#### 输出 #3
```latex
384178446
```

### 样例解释
样例 1 中，`n=1`，`c=1`，一开始当前数已经满足 `n <= c`，游戏直接结束。因此只有“不进行任何操作”这一种序列，输出 `1`。

样例 2 和样例 3 中，每次都只能选择减去 `a` 或 `b`。从当前数字出发，所有可能序列可以拆成“第一步减 `a` 后的方案数”和“第一步减 `b` 后的方案数”，逐步递推后分别得到 `176` 和 `384178446`。

### 考察知识点
+ 线性 DP；
+ 计数问题；
+ 取模。

### 核心思路
设 `dp[x]` 表示当前数字为 `x` 时，到游戏结束的操作序列数。

如果 `x <= c`，游戏已经结束，只有空操作序列一种：

```latex
dp[x] = 1
```

如果 `x > c`，第一步有两种选择：

```latex
dp[x] = dp[x-a] + dp[x-b]
```

当 `x-a <= c` 或 `x-b <= c` 时，也应视为进入终止状态，贡献为 `1`。

### 复杂度
+ 时间复杂度：`O(n)`；
+ 空间复杂度：`O(n)`。

### 标准 C++17 代码
```cpp
#include <bits/stdc++.h>
using namespace std;

const long long MOD = 1000000007LL;

int main() {
    ios::sync_with_stdio(false);
    cin.tie(nullptr);

    int n, a, b, c;
    cin >> n >> a >> b >> c;

    vector<long long> dp(n + 1, 0);

    auto get = [&](int x) -> long long {
        if (x <= c) return 1;
        return dp[x];
    };

    for (int x = 1; x <= n; x++) {
        if (x <= c)
            dp[x] = 1;
        else
            dp[x] = (get(x - a) + get(x - b)) % MOD;
    }

    cout << dp[n] << '\n';
    return 0;
}
```

---

## 3. P10108 [GESP202312 六级] 闯关游戏
题目链接：<!-- 这是一个链接，标题为：https://www.luogu.com.cn/problem/P10108 -->
[https://www.luogu.com.cn/problem/P10108](https://www.luogu.com.cn/problem/P10108)

### 题意简述
游戏有 `N` 关，当前在第 `x` 关时，可以选择一种通道前进 `a_i` 关。若 `x + a_i >= N`，则通关。离开第 `x` 关时可获得 `b_x` 分。求通关最大得分。

### 样例
#### 输入 #1
```latex
6 2
2 3
1 0 30 100 30 30
```

#### 输出 #1
```latex
131
```

#### 输入 #2
```latex
6 2
2 3
1 0 30 100 30 -1
```

#### 输出 #2
```latex
101
```

### 样例解释
样例 1 中，`N=6`，两种通道分别可以前进 2 关或 3 关。若从第 0 关出发，可以选择路径：

```latex
0 -> 3 -> 5 -> 通关
```

获得分数为 `1 + 100 + 30 = 131`，这是所有可行走法中的最大值，所以输出 `131`。

样例 2 中，最后一关分数变为 `-1`，经过它反而会降低总分，所以最优路线会避开高负收益路线，最终最大得分为 `101`。

### 考察知识点
+ 动态规划；
+ 有向无环图上的最长路；
+ 负权得分处理。

### 核心思路
由于每次只能向后跳，状态不会形成环。

设 `dp[i]` 表示到达第 `i` 关时，已经获得的最大分数。

从第 `i` 关离开时获得 `b[i]`，然后选择任意通道：

+ 如果跳出关卡范围，更新答案；
+ 否则更新目标关卡的 `dp`。

注意 `b[i]` 可能为负数，所以不可把初值设为 `0`，应设为负无穷。

### 复杂度
+ 时间复杂度：`O(NM)`；
+ 空间复杂度：`O(N)`。

### 标准 C++17 代码
```cpp
#include <bits/stdc++.h>
using namespace std;

const long long NEG = -(1LL << 60);

int main() {
    ios::sync_with_stdio(false);
    cin.tie(nullptr);

    int N, M;
    cin >> N >> M;

    vector<int> a(M);
    for (int i = 0; i < M; i++) cin >> a[i];

    vector<long long> b(N);
    for (int i = 0; i < N; i++) cin >> b[i];

    vector<long long> dp(N, NEG);
    dp[0] = 0;

    long long ans = NEG;

    for (int i = 0; i < N; i++) {
        if (dp[i] == NEG) continue;

        for (int step : a) {
            long long val = dp[i] + b[i];
            if (i + step >= N) {
                ans = max(ans, val);
            } else {
                dp[i + step] = max(dp[i + step], val);
            }
        }
    }

    cout << ans << '\n';
    return 0;
}
```

---

## 4. P13015 [GESP202506 六级] 学习小组
题目链接：<!-- 这是一个链接，标题为：https://www.luogu.com.cn/problem/P13015 -->
[https://www.luogu.com.cn/problem/P13015](https://www.luogu.com.cn/problem/P13015)

### 题意简述
将 `n` 名同学划分成若干个学习小组。若一个小组恰好有 `k` 人，其积极度为 `a_k`。求所有小组积极度之和的最大值。

### 样例
#### 输入 #1
```latex
4
1 5 6 3
```

#### 输出 #1
```latex
10
```

#### 输入 #2
```latex
8
0 2 5 6 4 3 3 4
```

#### 输出 #2
```latex
12
```

### 样例解释
样例 1 中，`n=4`，不同小组大小的积极度为：1 人得 1 分，2 人得 5 分，3 人得 6 分，4 人得 3 分。最优划分是分成两个 2 人小组：

```latex
2 + 2
```

总积极度为 `5 + 5 = 10`，所以输出 `10`。

样例 2 中，需要在所有可能的小组大小组合中选择总人数为 8 的方案，动态规划比较所有拆分后最大积极度为 `12`。

### 考察知识点
+ 完全背包；
+ 整数划分；
+ 动态规划。

### 核心思路
设 `dp[i]` 表示已经分配 `i` 名同学时的最大积极度。

最后一个小组大小可以是 `k`，于是：

```latex
dp[i] = max(dp[i-k] + a[k])
```

其中 `1 <= k <= i`。

本题中小组数量不限，每种小组大小也可以反复使用，因此本质是完全背包 / 整数划分 DP。

### 复杂度
+ 时间复杂度：`O(n^2)`；
+ 空间复杂度：`O(n)`。

### 标准 C++17 代码
```cpp
#include <bits/stdc++.h>
using namespace std;

int main() {
    ios::sync_with_stdio(false);
    cin.tie(nullptr);

    int n;
    cin >> n;

    vector<long long> a(n + 1);
    for (int i = 1; i <= n; i++) cin >> a[i];

    vector<long long> dp(n + 1, 0);

    for (int i = 1; i <= n; i++) {
        for (int k = 1; k <= i; k++) {
            dp[i] = max(dp[i], dp[i - k] + a[k]);
        }
    }

    cout << dp[n] << '\n';
    return 0;
}
```

---

## 5. P11246 [GESP202409 六级] 小杨和整数拆分
题目链接：<!-- 这是一个链接，标题为：https://www.luogu.com.cn/problem/P11246 -->
[https://www.luogu.com.cn/problem/P11246](https://www.luogu.com.cn/problem/P11246)

### 题意简述
给定正整数 `n`，将它拆成若干完全平方数之和，要求使用的完全平方数数量最少。

### 样例
#### 输入 #1
```latex
18
```

#### 输出 #1
```latex
2
```

### 样例解释
样例中，输入 `18`，输出 `2`。因为：

```latex
18 = 9 + 9 = 3^2 + 3^2
```

只需要 2 个完全平方数。18 本身不是完全平方数，因此不可能只用 1 个数完成拆分，所以答案是 `2`。

### 考察知识点
+ 完全背包；
+ 最短拆分；
+ 完全平方数预处理。

### 核心思路
设 `dp[i]` 表示凑出整数 `i` 所需的最少完全平方数数量。

枚举每个平方数 `s = j*j`，进行完全背包转移：

```latex
dp[i] = min(dp[i], dp[i-s] + 1)
```

### 复杂度
+ 平方数个数约为 `sqrt(n)`；
+ 时间复杂度：`O(n sqrt n)`；
+ 空间复杂度：`O(n)`。

### 标准 C++17 代码
```cpp
#include <bits/stdc++.h>
using namespace std;

int main() {
    ios::sync_with_stdio(false);
    cin.tie(nullptr);

    int n;
    cin >> n;

    const int INF = 1e9;
    vector<int> dp(n + 1, INF);
    dp[0] = 0;

    for (int x = 1; x * x <= n; x++) {
        int s = x * x;
        for (int i = s; i <= n; i++) {
            dp[i] = min(dp[i], dp[i - s] + 1);
        }
    }

    cout << dp[n] << '\n';
    return 0;
}
```

---

## 6. B3873 [GESP202309 六级] 小杨买饮料
题目链接：<!-- 这是一个链接，标题为：https://www.luogu.com.cn/problem/B3873 -->
[https://www.luogu.com.cn/problem/B3873](https://www.luogu.com.cn/problem/B3873)

### 题意简述
有 `N` 种饮料，每种最多买一瓶。第 `i` 种饮料花费 `c_i`，容量 `l_i`。要求购买总容量不少于 `L`，并最小化花费；若无法满足，输出 `no solution`。

### 样例
#### 输入 #1
```latex
5 100
100 2000
2 50
4 40
5 30
3 20
```

#### 输出 #1
```latex
9
```

#### 输入 #2
```latex
5 141
100 2000
2 50
4 40
5 30
3 20
```

#### 输出 #2
```latex
100
```

#### 输入 #3
```latex
4 141
2 50
4 40
5 30
3 20
```

#### 输出 #3
```latex
no solution
```

### 样例解释
样例 1 中，需要总容量至少为 `100`。可以选择容量为 `50`、`40`、`20` 的三种饮料，总容量 `110`，总花费 `2 + 4 + 3 = 9`，这是最小花费，所以输出 `9`。

样例 2 中，需要容量至少为 `141`。除了第一种容量 `2000`、花费 `100` 的饮料外，其余饮料最多只能凑到 `140`，因此必须选择第一种，输出 `100`。

样例 3 中，没有第一种大容量饮料，所有饮料总容量也只有 `140`，达不到 `141`，所以输出 `no solution`。

### 考察知识点
+ 0/1 背包；
+ 最小花费；
+ 容量截断。

### 核心思路
由于只关心容量是否达到 `L`，容量超过 `L` 的部分可以统一截断为 `L`。

设 `dp[j]` 表示凑出容量至少为 `j` 的最小花费。

每种饮料最多选一次，所以倒序转移：

```latex
newCap = min(L, j + l_i)
dp[newCap] = min(dp[newCap], dp[j] + c_i)
```

### 复杂度
+ 时间复杂度：`O(NL)`；
+ 空间复杂度：`O(L)`。

### 标准 C++17 代码
```cpp
#include <bits/stdc++.h>
using namespace std;

int main() {
    ios::sync_with_stdio(false);
    cin.tie(nullptr);

    int N, L;
    cin >> N >> L;

    const long long INF = (1LL << 60);
    vector<long long> dp(L + 1, INF);
    dp[0] = 0;

    for (int i = 0; i < N; i++) {
        long long c, l;
        cin >> c >> l;

        vector<long long> ndp = dp;
        for (int j = 0; j <= L; j++) {
            if (dp[j] == INF) continue;
            int nj = min<long long>(L, j + l);
            ndp[nj] = min(ndp[nj], dp[j] + c);
        }
        dp.swap(ndp);
    }

    if (dp[L] == INF)
        cout << "no solution\n";
    else
        cout << dp[L] << '\n';

    return 0;
}
```

---

## 7. P14920 [GESP202512 六级] 道具商店
题目链接：<!-- 这是一个链接，标题为：https://www.luogu.com.cn/problem/P14920 -->
[https://www.luogu.com.cn/problem/P14920](https://www.luogu.com.cn/problem/P14920)

### 题意简述
有 `n` 件道具，每件道具可提升 `a_i` 点攻击力，花费 `c_i` 金币，每件最多买一次。现有 `k` 枚金币，求最大攻击力提升。

### 样例
#### 输入 #1
```latex
3 5
99 1
33 2
11 3
```

#### 输出 #1
```latex
132
```

#### 输入 #2
```latex
4 100
10 1
20 11
40 33
100 99
```

#### 输出 #2
```latex
110
```

### 样例解释
样例 1 中，金币数为 `5`。选择前两件道具，花费 `1 + 2 = 3`，攻击力提升 `99 + 33 = 132`；如果三件都买，花费为 `6`，超过预算。因此最大攻击力提升为 `132`。

样例 2 中，最优选择是第 1 件和第 4 件道具，总花费 `1 + 99 = 100`，总攻击力提升 `10 + 100 = 110`，所以输出 `110`。

### 考察知识点
+ 0/1 背包；
+ 大容量小价值；
+ 价值维度 DP。

### 核心思路
本题 `k` 可达 `1e9`，不能按金币容量做背包。

但 `a_i <= 500`，`n <= 500`，总攻击力最多为 `250000`。因此可以按攻击力做 DP。

设 `dp[v]` 表示获得攻击力 `v` 至少需要多少金币。

转移：

```latex
dp[v + a_i] = min(dp[v + a_i], dp[v] + c_i)
```

最后找最大的 `v`，满足 `dp[v] <= k`。

### 复杂度
+ 时间复杂度：`O(n * sumA)`；
+ 空间复杂度：`O(sumA)`。

### 标准 C++17 代码
```cpp
#include <bits/stdc++.h>
using namespace std;

int main() {
    ios::sync_with_stdio(false);
    cin.tie(nullptr);

    int n;
    long long k;
    cin >> n >> k;

    vector<int> a(n);
    vector<long long> c(n);
    int sumA = 0;

    for (int i = 0; i < n; i++) {
        cin >> a[i] >> c[i];
        sumA += a[i];
    }

    const long long INF = (1LL << 60);
    vector<long long> dp(sumA + 1, INF);
    dp[0] = 0;

    for (int i = 0; i < n; i++) {
        for (int v = sumA - a[i]; v >= 0; v--) {
            if (dp[v] == INF) continue;
            dp[v + a[i]] = min(dp[v + a[i]], dp[v] + c[i]);
        }
    }

    int ans = 0;
    for (int v = 0; v <= sumA; v++) {
        if (dp[v] <= k) ans = v;
    }

    cout << ans << '\n';
    return 0;
}
```

---

## 8. P15800 [GESP202603 六级] 选数
题目链接：<!-- 这是一个链接，标题为：https://www.luogu.com.cn/problem/P15800 -->
[https://www.luogu.com.cn/problem/P15800](https://www.luogu.com.cn/problem/P15800)

### 题意简述
给定数组 `a` 和 `b`。选择若干下标 `p1 < p2 < ... < pk`，要求：

```latex
p_{i+1} >= p_i + b[p_i]
```

最大化所选下标对应的 `a` 值之和。

### 样例
#### 输入 #1
```latex
4
1 2 3 4
3 3 1 1
```

#### 输出 #1
```latex
7
```

#### 输入 #2
```latex
6
1 1 4 5 1 4
1 2 3 2 1 0
```

#### 输出 #2
```latex
11
```

### 样例解释
样例 1 中，可以选择第 3 个数和第 4 个数。第 3 个数的限制是下一个下标至少为 `3 + b[3] = 4`，所以第 4 个数可以接在后面，总和为：

```latex
3 + 4 = 7
```

这是最大值，所以输出 `7`。

样例 2 中，可以选择下标 `1, 2, 4, 6`，它们依次满足跳转限制，总和为：

```latex
1 + 1 + 5 + 4 = 11
```

因此输出 `11`。

### 考察知识点
+ 后缀 DP；
+ 选或不选；
+ 跳转状态。

### 核心思路
从后往前做 DP。

设 `dp[i]` 表示只考虑下标 `i..n` 时能获得的最大和。

对于位置 `i`：

+ 不选它：得到 `dp[i+1]`；
+ 选它：得到 `a[i] + dp[next]`。

其中：

```latex
next = max(i + 1, i + b[i])
```

因为下标必须严格递增；当 `b[i] = 0` 时，下一个可选位置至少是 `i+1`。

### 复杂度
+ 时间复杂度：`O(n)`；
+ 空间复杂度：`O(n)`。

### 标准 C++17 代码
```cpp
#include <bits/stdc++.h>
using namespace std;

int main() {
    ios::sync_with_stdio(false);
    cin.tie(nullptr);

    int n;
    cin >> n;

    vector<long long> a(n + 2), b(n + 2);
    for (int i = 1; i <= n; i++) cin >> a[i];
    for (int i = 1; i <= n; i++) cin >> b[i];

    vector<long long> dp(n + 3, 0);

    for (int i = n; i >= 1; i--) {
        int nxt = max<long long>(i + 1, i + b[i]);
        long long choose = a[i];
        if (nxt <= n) choose += dp[nxt];
        dp[i] = max(dp[i + 1], choose);
    }

    cout << dp[1] << '\n';
    return 0;
}
```

---

## 9. P14075 [GESP202509 六级] 划分字符串
题目链接：<!-- 这是一个链接，标题为：https://www.luogu.com.cn/problem/P14075 -->
[https://www.luogu.com.cn/problem/P14075](https://www.luogu.com.cn/problem/P14075)

### 题意简述
给定小写字符串 `s` 和价值数组 `a`。需要把字符串划分为若干子串，每个子串中任意字母最多出现一次。长度为 `i` 的子串价值为 `a_i`。求最大总价值。

### 样例
#### 输入 #1
```latex
6
street
2 1 7 4 3 3
```

#### 输出 #1
```latex
13
```

#### 输入 #2
```latex
8
blossoms
1 1 2 3 5 8 13 21
```

#### 输出 #2
```latex
8
```

### 样例解释
样例 1 中，字符串为 `street`。一个子串中不能出现重复字母，因此像 `street` 这样同时含有两个 `t`、两个 `e` 的整段不能作为一个合法子串。需要把字符串拆成若干个合法片段，再按片段长度取价值。动态规划会枚举每个位置作为最后一段的结尾，比较所有合法拆分，最大总价值为 `13`。

样例 2 中，字符串 `blossoms` 也需要避开同一段内重复的 `s`、`o` 等字母，逐段比较后最大总价值为 `8`。

### 考察知识点
+ 字符串 DP；
+ 最近重复字符；
+ 状态转移优化。

### 核心思路
设 `dp[i]` 表示划分前 `i` 个字符的最大价值。

考虑最后一个子串为 `s[j..i]`，要求其中没有重复字母。

由于只有 26 个小写字母，一个合法子串长度最多为 26。因此对每个右端点 `i`，最多向左枚举 26 个位置。

转移：

```latex
dp[i] = max(dp[j-1] + a[i-j+1])
```

### 复杂度
+ 每个位置最多向左枚举 26 次；
+ 时间复杂度：`O(26n)`；
+ 空间复杂度：`O(n)`。

### 标准 C++17 代码
```cpp
#include <bits/stdc++.h>
using namespace std;

int main() {
    ios::sync_with_stdio(false);
    cin.tie(nullptr);

    int n;
    cin >> n;

    string s;
    cin >> s;
    s = " " + s;

    vector<long long> a(n + 1);
    for (int i = 1; i <= n; i++) cin >> a[i];

    vector<long long> dp(n + 1, 0);

    for (int i = 1; i <= n; i++) {
        vector<int> used(26, 0);
        for (int j = i; j >= 1 && i - j + 1 <= 26; j--) {
            int ch = s[j] - 'a';
            if (used[ch]) break;
            used[ch] = 1;
            int len = i - j + 1;
            dp[i] = max(dp[i], dp[j - 1] + a[len]);
        }
    }

    cout << dp[n] << '\n';
    return 0;
}
```

---

## 10. P10721 [GESP202406 六级] 计算得分
题目链接：<!-- 这是一个链接，标题为：https://www.luogu.com.cn/problem/P10721 -->
[https://www.luogu.com.cn/problem/P10721](https://www.luogu.com.cn/problem/P10721)

### 题意简述
给定计分数组 `a[1..n]`。如果字符串中的一个子串由 `k` 个 `abc` 首尾相接组成，则可获得 `a[k]` 分。每个字符不能重复计分。求最大得分。

### 样例
#### 输入 #1
```latex
3
3 1 2
13
dabcabcabcabz
```

#### 输出 #1
```latex
9
```

### 样例解释
样例中，字符串 `dabcabcabcabz` 中间包含连续的：

```latex
abcabcabc
```

这可以看作 3 个连续的 `abc` 块。虽然整段作为长度 3 的块只能得 `a[3]=2` 分，但可以拆成 3 个单独的 `abc`，每个得 `a[1]=3` 分，总分为：

```latex
3 + 3 + 3 = 9
```

所以输出 `9`。

### 考察知识点
+ 字符串扫描；
+ 连续块分解；
+ 完全背包预处理。

### 核心思路
先把字符串分解成若干段连续的 `abc` 块。

例如：

```latex
abcabcabc
```

是一段长度为 `3` 的块。对于长度为 `t` 的块，可以切成若干段，每段长度为 `k`，获得 `a[k]` 分。因此先预处理：

```latex
best[t] = 长度为 t 的 abc 块最多能得多少分
```

转移为：

```latex
best[t] = max(best[t-k] + a[k])
```

最后把每个连续块的 `best[t]` 相加。

### 复杂度
+ 预处理：`O(n * m/3)`，其中题目中 `n <= 20`；
+ 扫描字符串：`O(m)`。

### 标准 C++17 代码
```cpp
#include <bits/stdc++.h>
using namespace std;

int main() {
    ios::sync_with_stdio(false);
    cin.tie(nullptr);

    int n;
    cin >> n;

    vector<long long> a(n + 1);
    for (int i = 1; i <= n; i++) cin >> a[i];

    int m;
    string s;
    cin >> m >> s;

    int maxBlock = m / 3;
    vector<long long> best(maxBlock + 1, 0);

    for (int i = 1; i <= maxBlock; i++) {
        for (int k = 1; k <= n && k <= i; k++) {
            best[i] = max(best[i], best[i - k] + a[k]);
        }
    }

    long long ans = 0;
    int cnt = 0;

    for (int i = 0; i < m;) {
        if (i + 2 < m && s[i] == 'a' && s[i + 1] == 'b' && s[i + 2] == 'c') {
            cnt++;
            i += 3;
        } else {
            ans += best[cnt];
            cnt = 0;
            i++;
        }
    }

    ans += best[cnt];
    cout << ans << '\n';
    return 0;
}
```

---

# 第二类：树、图与结构性质
---

## 11. P10109 [GESP202312 六级] 工作沟通
题目链接：<!-- 这是一个链接，标题为：https://www.luogu.com.cn/problem/P10109 -->
[https://www.luogu.com.cn/problem/P10109](https://www.luogu.com.cn/problem/P10109)

### 题意简述
公司结构是一棵以 `0` 为根的树。每次给出若干员工，要求找到能管理所有这些员工、且编号最大的员工。

这个员工就是这些员工在树上的最近公共祖先。

### 样例
#### 输入 #1
```latex
5
0 0 2 2
3
2 3 4
3 2 3 4
2 1 4
```

#### 输出 #1
```latex
2
2
0
```

#### 输入 #2
```latex
7
0 1 0 2 1 2
5
2 4 6
2 4 5
3 4 5 6
4 2 4 5 6
2 3 4
```

#### 输出 #2
```latex
2
1
1
1
0
```

### 样例解释
样例 1 中，公司关系形成一棵树。查询 `2 3 4` 时，需要找能同时管理员工 3 和 4、且编号最大的员工，这个员工是它们的最近公共祖先 `2`，所以输出 `2`。

查询 `3 2 3 4` 时，员工 2 本身也在集合中，且 2 能管理 3 和 4，所以答案仍是 `2`。查询 `2 1 4` 时，1 和 4 的最近公共祖先是根节点 `0`，所以输出 `0`。

### 考察知识点
+ 树；
+ 最近公共祖先 LCA；
+ 父指针向上跳。

### 核心思路
由于 `N <= 300`，可以不用倍增，直接暴力求 LCA。

对两个节点求 LCA：

1. 先把深度较大的节点向上爬；
2. 再让两个节点一起向上爬，直到相等。

一场合作有多个员工，依次合并即可：

```latex
ans = LCA(ans, next_person)
```

### 复杂度
+ 单次 LCA：`O(N)`；
+ 每次询问：`O(mN)`；
+ 数据范围内可以通过。

### 标准 C++17 代码
```cpp
#include <bits/stdc++.h>
using namespace std;

int main() {
    ios::sync_with_stdio(false);
    cin.tie(nullptr);

    int N;
    cin >> N;

    vector<int> fa(N, -1), dep(N, 0);
    fa[0] = 0;

    for (int i = 1; i < N; i++) {
        cin >> fa[i];
        dep[i] = dep[fa[i]] + 1;
    }

    auto lca = [&](int x, int y) {
        while (dep[x] > dep[y]) x = fa[x];
        while (dep[y] > dep[x]) y = fa[y];
        while (x != y) {
            x = fa[x];
            y = fa[y];
        }
        return x;
    };

    int Q;
    cin >> Q;

    while (Q--) {
        int m;
        cin >> m;

        int ans;
        cin >> ans;
        for (int i = 2; i <= m; i++) {
            int x;
            cin >> x;
            ans = lca(ans, x);
        }

        cout << ans << '\n';
    }

    return 0;
}
```

---

## 12. P11962 [GESP202503 六级] 树上漫步
题目链接：<!-- 这是一个链接，标题为：https://www.luogu.com.cn/problem/P11962 -->
[https://www.luogu.com.cn/problem/P11962](https://www.luogu.com.cn/problem/P11962)

### 题意简述
给定一棵树。对于每个起点，问经过偶数步后可能停在哪些节点，输出可达节点数量。

允许重复经过节点，也允许走 `0` 步。

### 样例
#### 输入 #1
```latex
3
1 3
2 3
```

#### 输出 #1
```latex
2 2 1
```

### 样例解释
样例中，树的边为 `1-3` 和 `2-3`。若从节点 1 出发，走 0 步可以停在 1，走 2 步可以经过 `1 -> 3 -> 2` 停在 2，因此偶数步可达节点为 1 和 2，共 2 个。

节点 2 同理也能到达 1 和 2，共 2 个；节点 3 经过偶数步只能停在与它同一深度奇偶类的节点，也就是它自己，共 1 个，所以输出：

```latex
2 2 1
```

### 考察知识点
+ 树的二分图性质；
+ DFS 染色；
+ 距离奇偶性。

### 核心思路
树是二分图。任选根，将节点按深度奇偶分为两类。

在树上，每走一步，所在点的颜色奇偶都会改变。因此：

+ 走偶数步后，一定回到和起点同色的节点；
+ 对于任意同色节点，它和起点之间的简单路径长度为偶数，可以直接走过去。

所以答案就是起点所在颜色类的大小。

### 复杂度
+ 时间复杂度：`O(n)`；
+ 空间复杂度：`O(n)`。

### 标准 C++17 代码
```cpp
#include <bits/stdc++.h>
using namespace std;

int main() {
    ios::sync_with_stdio(false);
    cin.tie(nullptr);

    int n;
    cin >> n;

    vector<vector<int>> g(n + 1);
    for (int i = 1; i < n; i++) {
        int u, v;
        cin >> u >> v;
        g[u].push_back(v);
        g[v].push_back(u);
    }

    vector<int> color(n + 1, -1);
    int cnt[2] = {0, 0};

    queue<int> q;
    q.push(1);
    color[1] = 0;

    while (!q.empty()) {
        int u = q.front();
        q.pop();
        cnt[color[u]]++;

        for (int v : g[u]) {
            if (color[v] == -1) {
                color[v] = color[u] ^ 1;
                q.push(v);
            }
        }
    }

    for (int i = 1; i <= n; i++) {
        if (i > 1) cout << ' ';
        cout << cnt[color[i]];
    }
    cout << '\n';

    return 0;
}
```

---

## 13. P10722 [GESP202406 六级] 二叉树
题目链接：<!-- 这是一个链接，标题为：https://www.luogu.com.cn/problem/P10722 -->
[https://www.luogu.com.cn/problem/P10722](https://www.luogu.com.cn/problem/P10722)

### 题意简述
给定一棵二叉树初始黑白颜色。每次操作选择一个节点，将其子树内所有节点颜色翻转。求所有操作后的颜色。

### 样例
#### 输入 #1
```latex
6
3 1 1 3 4
100101
3
1
3
2
```

#### 输出 #1
```latex
010000
```

### 样例解释
样例中，初始颜色为 `100101`，共有 3 次操作，依次选择节点 `1`、`3`、`2`。每次操作都会把所选节点的整棵子树颜色取反。

把每个子树看成 DFS 序上的一个连续区间后，三次区间翻转叠加起来，某个节点被翻转奇数次就变色，被翻转偶数次就保持不变。最终颜色为：

```latex
010000
```

### 考察知识点
+ DFS 序；
+ 子树转区间；
+ 差分或前缀异或。

### 核心思路
一棵树的子树在 DFS 序中对应一个连续区间 `[tin[u], tout[u]]`。

对子树翻转一次，相当于对这个区间异或 `1`。

可使用差分数组：

```latex
diff[tin[u]] ^= 1
diff[tout[u] + 1] ^= 1
```

最后按 DFS 序做前缀异或，得到每个节点被翻转了奇数次还是偶数次。

### 复杂度
+ DFS：`O(n)`；
+ 处理操作：`O(q)`；
+ 总复杂度：`O(n + q)`。

### 标准 C++17 代码
```cpp
#include <bits/stdc++.h>
using namespace std;

int main() {
    ios::sync_with_stdio(false);
    cin.tie(nullptr);

    int n;
    cin >> n;

    vector<vector<int>> child(n + 1);
    for (int i = 2; i <= n; i++) {
        int f;
        cin >> f;
        child[f].push_back(i);
    }

    string s;
    cin >> s;
    s = " " + s;

    vector<int> tin(n + 1), tout(n + 1), id(n + 1);
    int timer = 0;

    function<void(int)> dfs = [&](int u) {
        tin[u] = ++timer;
        id[timer] = u;
        for (int v : child[u]) dfs(v);
        tout[u] = timer;
    };

    dfs(1);

    vector<int> diff(n + 3, 0);

    int q;
    cin >> q;
    while (q--) {
        int x;
        cin >> x;
        diff[tin[x]] ^= 1;
        diff[tout[x] + 1] ^= 1;
    }

    vector<char> ans(n + 1);
    int cur = 0;
    for (int i = 1; i <= n; i++) {
        cur ^= diff[i];
        int u = id[i];
        char c = s[u];
        if (cur) c = (c == '0' ? '1' : '0');
        ans[u] = c;
    }

    for (int i = 1; i <= n; i++) cout << ans[i];
    cout << '\n';

    return 0;
}
```

---

## 14. P11375 [GESP202412 六级] 树上游走
题目链接：<!-- 这是一个链接，标题为：https://www.luogu.com.cn/problem/P11375 -->
[https://www.luogu.com.cn/problem/P11375](https://www.luogu.com.cn/problem/P11375)

### 题意简述
在无限完全二叉树上，节点 `i` 的左儿子为 `2i`，右儿子为 `2i+1`。从节点 `s` 出发，根据字符串中的 `U/L/R` 移动，求最终节点编号。

### 样例
#### 输入 #1
```latex
3 2
URR
```

#### 输出 #1
```latex
7
```

### 样例解释
样例中，从节点 `3` 出发，操作串为 `URR`。在完全二叉树中：

```latex
3 --U--> 1
1 --R--> 3
3 --R--> 7
```

所以最终停在节点 `7`，输出 `7`。

### 考察知识点
+ 完全二叉树编号；
+ 二进制路径；
+ 栈思想。

### 核心思路
节点编号的二进制表示可以看作从根到该节点的路径：

+ 去掉最高位 `1`；
+ 后续每一位 `0` 表示走左儿子，`1` 表示走右儿子。

因此可以用一个字符串维护当前路径：

+ `U`：如果不是根，删除最后一位；
+ `L`：追加 `0`；
+ `R`：追加 `1`。

最后把二进制路径还原为整数。

### 复杂度
+ 时间复杂度：`O(n + log s)`；
+ 空间复杂度：`O(n + log s)`。

### 标准 C++17 代码
```cpp
#include <bits/stdc++.h>
using namespace std;

int main() {
    ios::sync_with_stdio(false);
    cin.tie(nullptr);

    int n;
    long long s;
    cin >> n >> s;

    string op;
    cin >> op;

    string path;
    while (s > 1) {
        path.push_back(char('0' + (s & 1)));
        s >>= 1;
    }
    reverse(path.begin(), path.end());

    for (char c : op) {
        if (c == 'U') {
            if (!path.empty()) path.pop_back();
        } else if (c == 'L') {
            path.push_back('0');
        } else {
            path.push_back('1');
        }
    }

    long long ans = 1;
    for (char c : path) {
        ans = ans * 2 + (c - '0');
    }

    cout << ans << '\n';
    return 0;
}
```

---

## 15. P14076 [GESP202509 六级] 货物运输
题目链接：<!-- 这是一个链接，标题为：https://www.luogu.com.cn/problem/P14076 -->
[https://www.luogu.com.cn/problem/P14076](https://www.luogu.com.cn/problem/P14076)

### 题意简述
给定一棵以 `1` 为首都的树，车队从首都出发，需要经过所有城市，可以重复经过城市和道路，最后不必回到首都。求最短总路程。

### 样例
#### 输入 #1
```latex
4
1 2 6
1 3 1
3 4 5
```

#### 输出 #1
```latex
18
```

#### 输入 #2
```latex
7
1 2 1
2 3 1
3 4 1
7 6 1
6 5 1
5 1 1
```

#### 输出 #2
```latex
9
```

### 样例解释
样例 1 中，所有边权之和为：

```latex
6 + 1 + 5 = 12
```

如果最后必须回到首都，每条边都要走两次，总路程为 `24`。但题目允许最后不回首都，因此可以把终点放在离首都最远的城市。最远距离为 `6`，所以答案是：

```latex
2 * 12 - 6 = 18
```

样例 2 中同理，所有边权和为 `6`，最远根路径长度为 `3`，答案为 `2 * 6 - 3 = 9`。

### 考察知识点
+ 树的遍历；
+ 根到节点最长距离；
+ 贪心理解。

### 核心思路
如果要求最后回到首都，那么每条边都必须走两次，总路程是：

```latex
2 * 所有边权之和
```

现在最后可以不回到首都。假设最终停在某个城市，那么从这个城市回首都的那段路径可以少走一次。

为了省得最多，应选择离首都最远的城市作为终点。

所以答案为：

```latex
2 * sumEdge - maxDistFromRoot
```

### 复杂度
+ 时间复杂度：`O(n)`；
+ 空间复杂度：`O(n)`。

### 标准 C++17 代码
```cpp
#include <bits/stdc++.h>
using namespace std;

int main() {
    ios::sync_with_stdio(false);
    cin.tie(nullptr);

    int n;
    cin >> n;

    vector<vector<pair<int, long long>>> g(n + 1);
    long long sum = 0;

    for (int i = 1; i < n; i++) {
        int u, v;
        long long w;
        cin >> u >> v >> w;
        g[u].push_back({v, w});
        g[v].push_back({u, w});
        sum += w;
    }

    long long maxDist = 0;

    function<void(int, int, long long)> dfs = [&](int u, int fa, long long dist) {
        maxDist = max(maxDist, dist);
        for (auto [v, w] : g[u]) {
            if (v == fa) continue;
            dfs(v, u, dist + w);
        }
    };

    dfs(1, 0, 0);

    cout << 2 * sum - maxDist << '\n';
    return 0;
}
```

---

## 16. P14919 [GESP202512 六级] 路径覆盖
题目链接：<!-- 这是一个链接，标题为：https://www.luogu.com.cn/problem/P14919 -->
[https://www.luogu.com.cn/problem/P14919](https://www.luogu.com.cn/problem/P14919)

### 题意简述
给定一棵有根树，每个节点染黑有代价。要求每条从叶子到根的路径上至少有一个黑点，求最小代价。

### 样例
#### 输入 #1
```latex
4
1 2 3
5 6 2 3
```

#### 输出 #1
```latex
2
```

#### 输入 #2
```latex
7
1 1 2 2 3 3
64 16 15 4 3 2 1
```

#### 输出 #2
```latex
10
```

### 样例解释
样例 1 中，整棵树是一条链，所有叶子到根的路径只有一条。只要在这条路径上选择一个节点染黑即可，最小代价是节点 3 的代价 `2`，所以输出 `2`。

样例 2 中，需要保证每一条叶子到根的路径上都有黑点。直接染根代价为 `64`，不划算；分别在子树中选择更便宜的节点覆盖所有根叶路径，最小总代价为 `10`。

### 考察知识点
+ 树形 DP；
+ 路径覆盖；
+ 子问题合并。

### 核心思路
设 `dp[u]` 表示在以 `u` 为根的子树中，覆盖所有“叶子到 u”的路径的最小代价。

对于节点 `u`：

1. 直接染黑 `u`，代价为 `c[u]`，其子树内所有叶子到 `u` 的路径都被覆盖；
2. 不染 `u`，则必须分别覆盖每个儿子子树，代价为 `sum(dp[v])`。

因此：

```latex
如果 u 是叶子：dp[u] = c[u]
否则：dp[u] = min(c[u], sum(dp[v]))
```

### 复杂度
+ 时间复杂度：`O(n)`；
+ 空间复杂度：`O(n)`。

### 标准 C++17 代码
```cpp
#include <bits/stdc++.h>
using namespace std;

int main() {
    ios::sync_with_stdio(false);
    cin.tie(nullptr);

    int n;
    cin >> n;

    vector<vector<int>> child(n + 1);
    for (int i = 2; i <= n; i++) {
        int f;
        cin >> f;
        child[f].push_back(i);
    }

    vector<long long> c(n + 1), dp(n + 1);
    for (int i = 1; i <= n; i++) cin >> c[i];

    for (int u = n; u >= 1; u--) {
        if (child[u].empty()) {
            dp[u] = c[u];
        } else {
            long long sum = 0;
            for (int v : child[u]) sum += dp[v];
            dp[u] = min(c[u], sum);
        }
    }

    cout << dp[1] << '\n';
    return 0;
}
```

---

## 17. P15801 [GESP202603 六级] 完全二叉树
题目链接：<!-- 这是一个链接，标题为：https://www.luogu.com.cn/problem/P15801 -->
[https://www.luogu.com.cn/problem/P15801](https://www.luogu.com.cn/problem/P15801)

### 题意简述
给定一棵有根二叉树，问所有以某个节点为根的子树中，有多少棵是完全二叉树。

### 样例
#### 输入 #1
```latex
4
2 3
4 0
0 0
0 0
```

#### 输出 #1
```latex
4
```

#### 输入 #2
```latex
4
2 3
0 0
4 0
0 0
```

#### 输出 #2
```latex
3
```

### 样例解释
样例 1 中，给出的二叉树中，每个节点作为根的子树都满足完全二叉树的定义，因此共有 `4` 棵完全二叉树，输出 `4`。

样例 2 中，根节点的左子树为空而右子树非空，不满足完全二叉树“从左到右填充”的性质，所以以根为根的整棵树不是完全二叉树；其余 3 个节点对应的子树满足条件，因此输出 `3`。

### 考察知识点
+ 二叉树递归；
+ 完全二叉树性质；
+ 完美二叉树辅助判断。

### 核心思路
对子树同时维护：

+ `height`：高度；
+ `perfect`：是否为满二叉树；
+ `complete`：是否为完全二叉树。

完全二叉树递归判定有两种情况：

1. 左子树是完全二叉树，右子树是满二叉树，且 `height(left) = height(right) + 1`；
2. 左子树是满二叉树，右子树是完全二叉树，且 `height(left) = height(right)`。

满二叉树判定：

```latex
left 和 right 都是满二叉树，且高度相同
```

空树视为高度 `0`，既是满二叉树，也是完全二叉树。

### 复杂度
+ 时间复杂度：`O(n)`；
+ 空间复杂度：`O(n)`。

### 标准 C++17 代码
```cpp
#include <bits/stdc++.h>
using namespace std;

struct Info {
    int h;
    bool perfect;
    bool complete;
};

int main() {
    ios::sync_with_stdio(false);
    cin.tie(nullptr);

    int n;
    cin >> n;

    vector<int> L(n + 1), R(n + 1);
    for (int i = 1; i <= n; i++) cin >> L[i] >> R[i];

    vector<Info> info(n + 1);
    long long ans = 0;

    function<Info(int)> dfs = [&](int u) -> Info {
        if (u == 0) return {0, true, true};

        Info a = dfs(L[u]);
        Info b = dfs(R[u]);

        Info cur;
        cur.h = max(a.h, b.h) + 1;
        cur.perfect = a.perfect && b.perfect && (a.h == b.h);
        cur.complete = false;

        if (a.complete && b.perfect && a.h == b.h + 1) cur.complete = true;
        if (a.perfect && b.complete && a.h == b.h) cur.complete = true;

        if (cur.complete) ans++;
        return cur;
    };

    dfs(1);

    cout << ans << '\n';
    return 0;
}
```

---

## 18. P13016 [GESP202506 六级] 最大因数
题目链接：<!-- 这是一个链接，标题为：https://www.luogu.com.cn/problem/P13016 -->
[https://www.luogu.com.cn/problem/P13016](https://www.luogu.com.cn/problem/P13016)

### 题意简述
有一棵编号从 `1` 到 `1e9` 的树。对节点 `k`，它的父节点是 `k` 的最大真因数。多次询问两个节点之间的距离。

### 样例
#### 输入 #1
```latex
3
1 3
2 5
4 8
```

#### 输出 #1
```latex
1
2
1
```

#### 输入 #2
```latex
1
120 650
```

#### 输出 #2
```latex
9
```

### 样例解释
样例 1 中，节点的父亲是它的最大真因数。比如 `3` 的父亲是 `1`，所以 `1` 到 `3` 的距离是 `1`；`2` 和 `5` 都直接连到 `1`，所以距离是 `2`；`8` 的父亲是 `4`，所以 `4` 到 `8` 的距离是 `1`。

样例 2 中：

```latex
120 -> 60 -> 30 -> 15 -> 5 -> 1
650 -> 325 -> 65 -> 13 -> 1
```

最近公共祖先是 `1`，两边距离分别为 5 和 4，总距离为 `9`。

### 考察知识点
+ 因数性质；
+ 最小质因子；
+ 最近公共祖先思想。

### 核心思路
`k` 的最大真因数等于：

```latex
k / k 的最小质因子
```

例如 `12` 的最小质因子是 `2`，父节点是 `6`。

每次向父节点移动都会至少除掉一个质因子，因此从一个数爬到根的步数不会太多。

做法：

1. 记录 `x` 到根的所有祖先及距离；
2. 从 `y` 向上爬，遇到第一个已在 `x` 祖先表中的点，就是 LCA；
3. 两段距离相加即答案。

### 复杂度
+ 每个数向上爬的次数约为质因子个数；
+ 试除找最小质因子到 `sqrt(x)`；
+ `q <= 1000`，可以通过。

### 标准 C++17 代码
```cpp
#include <bits/stdc++.h>
using namespace std;

long long smallestFactor(long long x) {
    if (x % 2 == 0) return 2;
    for (long long p = 3; p * p <= x; p += 2) {
        if (x % p == 0) return p;
    }
    return x;
}

long long parentNode(long long x) {
    if (x == 1) return 1;
    long long p = smallestFactor(x);
    if (p == x) return 1;
    return x / p;
}

int main() {
    ios::sync_with_stdio(false);
    cin.tie(nullptr);

    int q;
    cin >> q;

    while (q--) {
        long long x, y;
        cin >> x >> y;

        unordered_map<long long, int> dist;
        long long cur = x;
        int d = 0;
        while (true) {
            dist[cur] = d;
            if (cur == 1) break;
            cur = parentNode(cur);
            d++;
        }

        cur = y;
        d = 0;
        while (!dist.count(cur)) {
            cur = parentNode(cur);
            d++;
        }

        cout << dist[cur] + d << '\n';
    }

    return 0;
}
```

---

# 第三类：贪心、排序与状态压缩
---

## 19. P11376 [GESP202412 六级] 运送物资
题目链接：<!-- 这是一个链接，标题为：https://www.luogu.com.cn/problem/P11376 -->
[https://www.luogu.com.cn/problem/P11376](https://www.luogu.com.cn/problem/P11376)

### 题意简述
有 `m` 辆车、`n` 个运输站点。站点位置为 `p`，容量为 `c`。第 `i` 辆车每天去 A 市 `a_i` 次、去 B 市 `b_i` 次。A 市坐标为 `0`，B 市坐标为 `x`。求最优分配站点后的最小总路程。

### 样例
#### 输入 #1
```latex
3 4 10
1 1
2 1
8 3
5 3
7 2
9 0
1 10000
```

#### 输出 #1
```latex
40186
```

### 样例解释
样例中，每辆车分配到某个站点后，每天往返 A 市和 B 市的总路程由站点位置、去 A 的次数和去 B 的次数共同决定。

把一辆车放在位置 `p` 的费用拆开后，真正影响排序的是 `a_i - b_i`：这个值越大，说明越常去 A 市，越应该放在靠近 A 市的位置；这个值越小，说明越常去 B 市，越应该放在靠近 B 市的位置。

按这个规则把车辆和站点排序并按容量分配后，总路程最小，为 `40186`。

### 考察知识点
+ 排序贪心；
+ 交换论证；
+ 容量展开。

### 核心思路
一辆车放在位置 `p` 时，每天总路程为：

```latex
2 * (a_i * p + b_i * (x - p))
= 2 * (b_i * x + (a_i - b_i) * p)
```

其中 `2 * b_i * x` 是常数，真正需要优化的是：

```latex
(a_i - b_i) * p
```

令 `d_i = a_i - b_i`。

如果 `d_i` 大，说明这辆车更常去 A 市，应放在更靠近 A 市的位置，即较小的 `p`。如果 `d_i` 小甚至为负，说明更常去 B 市，应放在较大的 `p`。

因此：

+ 车辆按 `d_i` 从大到小排序；
+ 站点按 `p` 从小到大排序；
+ 按容量依次分配。

### 复杂度
+ 时间复杂度：`O((n+m) log(n+m))`；
+ 空间复杂度：`O(n+m)`。

### 标准 C++17 代码
```cpp
#include <bits/stdc++.h>
using namespace std;

struct Station {
    long long p, c;
};

int main() {
    ios::sync_with_stdio(false);
    cin.tie(nullptr);

    int n, m;
    long long x;
    cin >> n >> m >> x;

    vector<Station> st(n);
    for (int i = 0; i < n; i++) cin >> st[i].p >> st[i].c;

    vector<long long> d(m);
    long long constant = 0;

    for (int i = 0; i < m; i++) {
        long long a, b;
        cin >> a >> b;
        d[i] = a - b;
        constant += 2LL * b * x;
    }

    sort(d.begin(), d.end(), greater<long long>());
    sort(st.begin(), st.end(), [](Station A, Station B) { return A.p < B.p; });

    long long ans = constant;
    int idx = 0;

    for (auto now : st) {
        while (now.c > 0 && idx < m) {
            ans += 2LL * d[idx] * now.p;
            idx++;
            now.c--;
        }
    }

    cout << ans << '\n';
    return 0;
}
```

---

## 20. P11247 [GESP202409 六级] 算法学习
题目链接：<!-- 这是一个链接，标题为：https://www.luogu.com.cn/problem/P11247 -->
[https://www.luogu.com.cn/problem/P11247](https://www.luogu.com.cn/problem/P11247)

### 题意简述
有 `m` 类算法和 `n` 道题。第 `i` 道题属于算法 `a_i`，贡献 `b_i` 掌握程度。每题最多做一次。希望每类算法掌握程度至少为 `k`，且学习顺序中不能连续做同一类算法的题。求最少做多少题。

### 样例
#### 输入 #1
```latex
3 5 10
1 1 2 3 3
9 1 10 10 1
```

#### 输出 #1
```latex
4
```

#### 输入 #2
```latex
2 4 10
1 1 1 2
1 2 7 10
```

#### 输出 #2
```latex
-1
```

### 样例解释
样例 1 中，三类算法都需要掌握程度至少为 `10`。第 1 类需要做贡献为 `9` 和 `1` 的两道题；第 2 类做贡献为 `10` 的一道题；第 3 类做贡献为 `10` 的一道题。共做 4 道题，各类数量为 `2,1,1`，可以重新排列成相邻题目不同类，所以输出 `4`。

样例 2 中，第 1 类需要做 3 道题才能达到 `10`，第 2 类需要做 1 道题。数量为 `3,1`，无法排列成相邻不同类，并且没有额外题目可以补充间隔，所以输出 `-1`。

### 考察知识点
+ 分组排序；
+ 前缀和；
+ 序列重排判定。

### 核心思路
先忽略“不能连续同类”的限制。

对每一类算法，把该类题目的贡献从大到小排序，选择最少的前若干道，使总贡献达到 `k`。

如果某一类无法达到 `k`，答案为 `-1`。

接着检查所选题目数量能否重排，使相同类别不相邻。

一个多重集合能排成相邻不同，当且仅当：

```latex
最大类别数量 <= 其他类别数量 + 1
```

若不满足，只能额外选择其他类别的题目来填空。设最大类别数量为 `mx`，当前总题数为 `sum`，则至少需要：

```latex
need = 2 * mx - 1 - sum
```

额外题目只能从非最大类别中补。

### 易错提醒
如果 `m == 1`，只能做一道题时才可能满足“不连续同类”。如果需要做两道及以上，则不可能。

### 复杂度
+ 排序总复杂度：`O(n log n)`；
+ 空间复杂度：`O(n+m)`。

### 标准 C++17 代码
```cpp
#include <bits/stdc++.h>
using namespace std;

int main() {
    ios::sync_with_stdio(false);
    cin.tie(nullptr);

    int m, n;
    long long k;
    cin >> m >> n >> k;

    vector<int> a(n);
    vector<long long> b(n);
    for (int i = 0; i < n; i++) cin >> a[i];
    for (int i = 0; i < n; i++) cin >> b[i];

    vector<vector<long long>> group(m + 1);
    for (int i = 0; i < n; i++) group[a[i]].push_back(b[i]);

    long long total = 0;
    int mx = 0, mxId = -1;
    vector<int> chosen(m + 1, 0);

    for (int id = 1; id <= m; id++) {
        sort(group[id].begin(), group[id].end(), greater<long long>());

        long long sum = 0;
        int cnt = 0;
        while (cnt < (int)group[id].size() && sum < k) {
            sum += group[id][cnt];
            cnt++;
        }

        if (sum < k) {
            cout << -1 << '\n';
            return 0;
        }

        chosen[id] = cnt;
        total += cnt;
        if (cnt > mx) {
            mx = cnt;
            mxId = id;
        }
    }

    if (m == 1) {
        if (total == 1)
            cout << 1 << '\n';
        else
            cout << -1 << '\n';
        return 0;
    }

    if (mx <= total - mx + 1) {
        cout << total << '\n';
        return 0;
    }

    long long need = 2LL * mx - 1 - total;
    long long extra = 0;

    for (int id = 1; id <= m; id++) {
        if (id == mxId) continue;
        extra += (int)group[id].size() - chosen[id];
    }

    if (extra >= need)
        cout << total + need << '\n';
    else
        cout << -1 << '\n';

    return 0;
}
```

---

## 21. P11963 [GESP202503 六级] 环线
题目链接：<!-- 这是一个链接，标题为：https://www.luogu.com.cn/problem/P11963 -->
[https://www.luogu.com.cn/problem/P11963](https://www.luogu.com.cn/problem/P11963)

### 题意简述
地铁站形成环线，每个站有快乐值 `a_i`，可以从任意站出发，沿环线走到任意站结束，不重复经过站点。求最大快乐值总和。

### 样例
#### 输入 #1
```latex
4
-1 2 3 0
```

#### 输出 #1
```latex
5
```

### 样例解释
样例中，环线快乐值为：

```latex
-1, 2, 3, 0
```

可以选择从第 2 个站走到第 3 个站，获得快乐值：

```latex
2 + 3 = 5
```

其他不重复的连续走法都不会超过 5，所以输出 `5`。

### 考察知识点
+ 环形最大子段和；
+ 前缀和；
+ 单调队列。

### 核心思路
环上的一段连续行程可以转化为：把数组复制一遍，在长度为 `2n` 的数组中找长度不超过 `n` 的最大连续子段和。

设前缀和为 `pre[i]`。

以 `i` 为右端点的区间和为：

```latex
pre[i] - pre[j]
```

要求区间长度不超过 `n`，即：

```latex
i - j <= n
```

因此对每个 `i`，维护最近 `n` 个前缀和中的最小值即可。

### 复杂度
+ 时间复杂度：`O(n)`；
+ 空间复杂度：`O(n)`。

### 标准 C++17 代码
```cpp
#include <bits/stdc++.h>
using namespace std;

int main() {
    ios::sync_with_stdio(false);
    cin.tie(nullptr);

    int n;
    cin >> n;

    vector<long long> a(2 * n + 1), pre(2 * n + 1, 0);
    for (int i = 1; i <= n; i++) {
        cin >> a[i];
        a[i + n] = a[i];
    }

    for (int i = 1; i <= 2 * n; i++) pre[i] = pre[i - 1] + a[i];

    deque<int> q;
    q.push_back(0);
    long long ans = -(1LL << 60);

    for (int i = 1; i <= 2 * n; i++) {
        while (!q.empty() && q.front() < i - n) q.pop_front();

        ans = max(ans, pre[i] - pre[q.front()]);

        while (!q.empty() && pre[q.back()] >= pre[i]) q.pop_back();
        q.push_back(i);
    }

    cout << ans << '\n';
    return 0;
}
```

---

## 22. P10377 [GESP202403 六级] 好斗的牛
题目链接：<!-- 这是一个链接，标题为：https://www.luogu.com.cn/problem/P10377 -->
[https://www.luogu.com.cn/problem/P10377](https://www.luogu.com.cn/problem/P10377)

### 题意简述
有 `n` 头牛，每头牛的左攻击范围为 `a_i`，右攻击范围为 `b_i`。要保留一段连续牛棚，把所有牛放进去且互不挑事，求最少需要保留多少个牛棚。

### 样例
#### 输入 #1
```latex
2
1 2
1 2
```

#### 输出 #1
```latex
4
```

#### 输入 #2
```latex
3
1 2 3
3 2 1
```

#### 输出 #2
```latex
7
```

### 样例解释
样例 1 中，两头牛无论怎样排列，相邻两头牛之间至少需要：

```latex
max(左边牛的右攻击范围, 右边牛的左攻击范围) + 1 = 3
```

再加上第一头牛占用的 1 个牛棚，总长度为 `4`。

样例 2 中，选择合适排列后，两段相邻间距都可以做到 3，因此总长度为：

```latex
1 + 3 + 3 = 7
```

所以输出 `7`。

### 考察知识点
+ 状态压缩 DP；
+ 排列最优化；
+ 最短 Hamilton 路思想。

### 核心思路
如果牛 `i` 放在牛 `j` 左边且相邻，那么它们之间的距离必须同时满足：

```latex
距离 > b_i
距离 > a_j
```

所以最小间距为：

```latex
max(b_i, a_j) + 1
```

问题转化为：给所有牛排一个顺序，使相邻代价之和最小。

由于 `n <= 9`，可以使用状态压缩 DP。

设 `dp[mask][last]` 表示已经放置集合 `mask`，最后一头牛是 `last` 时的最小长度增量。

最终答案为：

```latex
1 + min(dp[all][last])
```

### 复杂度
+ 时间复杂度：`O(2^n n^2)`；
+ 空间复杂度：`O(2^n n)`。

### 标准 C++17 代码
```cpp
#include <bits/stdc++.h>
using namespace std;

int main() {
    ios::sync_with_stdio(false);
    cin.tie(nullptr);

    int n;
    cin >> n;

    vector<int> a(n), b(n);
    for (int i = 0; i < n; i++) cin >> a[i];
    for (int i = 0; i < n; i++) cin >> b[i];

    const int INF = 1e9;
    int S = 1 << n;
    vector<vector<int>> dp(S, vector<int>(n, INF));

    for (int i = 0; i < n; i++) dp[1 << i][i] = 0;

    for (int mask = 0; mask < S; mask++) {
        for (int last = 0; last < n; last++) {
            if (dp[mask][last] == INF) continue;

            for (int nxt = 0; nxt < n; nxt++) {
                if (mask >> nxt & 1) continue;
                int cost = max(b[last], a[nxt]) + 1;
                int nmask = mask | (1 << nxt);
                dp[nmask][nxt] = min(dp[nmask][nxt], dp[mask][last] + cost);
            }
        }
    }

    int ans = INF;
    for (int last = 0; last < n; last++) {
        ans = min(ans, dp[S - 1][last]);
    }

    cout << ans + 1 << '\n';
    return 0;
}
```

---

## 23. P10262 [GESP样题 六级] 亲朋数
题目链接：<!-- 这是一个链接，标题为：https://www.luogu.com.cn/problem/P10262 -->
[https://www.luogu.com.cn/problem/P10262](https://www.luogu.com.cn/problem/P10262)

### 题意简述
给定数字串 `S` 和整数 `p`。若某个连续子串表示的数是 `p` 的倍数，则称其为亲朋数。求亲朋数个数。子串允许前导零，不同位置的相同数字串算不同子串。

### 样例
#### 输入 #1
```latex
2
102
```

#### 输出 #1
```latex
5
```

### 样例解释
样例中，`p=2`，数字串为 `102`。所有连续子串为：

```latex
1, 10, 102, 0, 02, 2
```

其中能被 2 整除的是：

```latex
10, 102, 0, 02, 2
```

共有 5 个。注意子串 `02` 允许前导零，表示的数为 2，也能被 2 整除，所以输出 `5`。

### 考察知识点
+ 模运算；
+ 子串 DP；
+ 计数。

### 核心思路
从左到右扫描字符串。

维护 `cnt[r]`：以上一个位置为结尾的所有子串中，模 `p` 余数为 `r` 的子串个数。

加入新数字 `d` 后：

1. 原来余数为 `r` 的子串追加一位，变成 `(r * 10 + d) % p`；
2. 新增只包含当前数字的一位子串，余数为 `d % p`。

每一步更新后，`cnt[0]` 就是以当前位置结尾且能被 `p` 整除的子串数量，累加进答案。

### 复杂度
+ `p <= 128`；
+ 时间复杂度：`O(|S| * p)`；
+ 空间复杂度：`O(p)`。

### 标准 C++17 代码
```cpp
#include <bits/stdc++.h>
using namespace std;

int main() {
    ios::sync_with_stdio(false);
    cin.tie(nullptr);

    int p;
    string s;
    cin >> p >> s;

    vector<long long> cnt(p, 0);
    long long ans = 0;

    for (char ch : s) {
        int d = ch - '0';
        vector<long long> nxt(p, 0);

        for (int r = 0; r < p; r++) {
            int nr = (r * 10 + d) % p;
            nxt[nr] += cnt[r];
        }

        nxt[d % p]++;
        cnt.swap(nxt);

        ans += cnt[0];
    }

    cout << ans << '\n';
    return 0;
}
```

---

# 六级知识点复习清单
## 1. 动态规划
必须熟练掌握：

+ `dp[i]` 的含义设计；
+ 选或不选转移；
+ 完全背包与 0/1 背包；
+ 大容量时改用价值维度；
+ 字符串分段 DP。

对应题目：

+ P10250 下楼梯；
+ P10376 游戏；
+ P10108 闯关游戏；
+ P13015 学习小组；
+ P11246 小杨和整数拆分；
+ B3873 小杨买饮料；
+ P14920 道具商店；
+ P15800 选数；
+ P14075 划分字符串；
+ P10721 计算得分。

## 2. 树与图
必须熟练掌握：

+ 树的父子关系；
+ DFS 序把子树转区间；
+ LCA 的基本思想；
+ 树的二分染色；
+ 树形 DP；
+ 二叉树递归性质。

对应题目：

+ P10109 工作沟通；
+ P11962 树上漫步；
+ P10722 二叉树；
+ P11375 树上游走；
+ P14076 货物运输；
+ P14919 路径覆盖；
+ P15801 完全二叉树；
+ P13016 最大因数。

## 3. 贪心与排序
必须熟练掌握：

+ 将总代价拆成常数项和可优化项；
+ 排序配对；
+ 最大数量不超过其他数量加一的重排判定；
+ 环形问题转线性问题；
+ 状压 DP 处理小规模排列问题。

对应题目：

+ P11376 运送物资；
+ P11247 算法学习；
+ P11963 环线；
+ P10377 好斗的牛。

## 4. 模运算与字符串计数
必须熟练掌握：

+ 子串追加数字时的余数转移；
+ 用余数作为状态；
+ 用计数数组滚动更新。

对应题目：

+ P10262 亲朋数。

---

# 建议课时安排
## 第 1 讲：线性 DP 与递推
+ P10250 下楼梯；
+ P10376 游戏；
+ P10108 闯关游戏。

目标：掌握从题意定义状态、从最后一步推转移。

## 第 2 讲：背包模型
+ P13015 学习小组；
+ P11246 小杨和整数拆分；
+ B3873 小杨买饮料；
+ P14920 道具商店。

目标：区分 0/1 背包、完全背包、价值维度背包。

## 第 3 讲：字符串与后缀 DP
+ P15800 选数；
+ P14075 划分字符串；
+ P10721 计算得分；
+ P10262 亲朋数。

目标：训练字符串分段、模数状态、后缀转移。

## 第 4 讲：树的基础性质
+ P10109 工作沟通；
+ P11962 树上漫步；
+ P10722 二叉树；
+ P11375 树上游走。

目标：掌握树的深度、DFS 序、路径奇偶性。

## 第 5 讲：树形 DP 与结构判定
+ P14076 货物运输；
+ P14919 路径覆盖；
+ P15801 完全二叉树；
+ P13016 最大因数。

目标：能把树上全局问题拆成子树问题。

## 第 6 讲：贪心、排序与综合题
+ P11376 运送物资；
+ P11247 算法学习；
+ P11963 环线；
+ P10377 好斗的牛。

目标：提升建模、排序贪心和状态压缩能力。

