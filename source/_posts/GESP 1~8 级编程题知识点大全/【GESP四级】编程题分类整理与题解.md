---
title: "【GESP四级】编程题分类整理与题解"
date: 2026-09-07 10:00:00
description: "本文讲解总览分类表、训练顺序、考察知识点等知识。"
categories:
  - "GESP 1~8编程题知识点大全"
  - "四级"
tags:
  - "C++"
  - "GESP"
top_img: "/images/banners/lesson-gesp-programming.jpg"
cover: "/images/covers/lesson-gesp-programming-p18.jpg"
permalink: "lesson/gesp-programming/p18/"
mathjax: true
---
---

## 一、总览分类表
| 类别 | 题目 | 核心能力 |
| --- | --- | --- |
| 排序与贪心 | B3959 做题、B4006 宝箱、B3928 田忌赛马、B4361 排序、B4502 礼盒排序、B4452 优先购买、B4416 最长连续段、B4069 字符排序 | 排序规则、贪心匹配、稳定排序、相邻交换与逆序对 |
| 字符串与编码 | B3869 进制转换、B3870 变长编码、B3927 小杨的字典、B3958 相似字符串、B3851 图像压缩、B4069 字符排序 | 字符处理、进制、十六进制、模拟、字典映射 |
| 数组与模拟 | B3850 幸运数、B3940 填幻方、B4068 Recamán、B4041 区间排序、B4360 画布裁剪 | 模拟过程、数组下标、循环边界 |
| 矩阵与枚举 | B4005 黑白方块、B4040 黑白方块、B4415 排兵布阵、B4263 荒地开垦、B4451 建造、B4501 山之谷 | 二维数组、方向数组、子矩形枚举、前缀和 |


---

## 二、训练顺序
1. **排序与简单贪心**：B4502、B4452、B4006、B3959、B3928。
2. **基础模拟与字符串**：B4360、B3850、B3869、B3927、B3958。
3. **矩阵与枚举**：B4501、B4040、B4415、B4005、B4451。
4. **综合模拟与思维**：B3940、B4068、B4069、B4263、B4361、B4041。

---

# 1. B3959 [GESP202403 四级] 做题
+ 题目链接：<!-- 这是一个链接，标题为：https://www.luogu.com.cn/problem/B3959 -->
[https://www.luogu.com.cn/problem/B3959](https://www.luogu.com.cn/problem/B3959)
+ 分类：排序、贪心
+ 难度定位：四级基础贪心

## 考察知识点
+ 排序。
+ 贪心思想。
+ 从小到大安排资源。

## 前置知识点
+ 会使用 `sort`。
+ 理解“第 k 天至少需要 k 道题”。
+ 理解每套题单只能用一次。

## 题意简述
有 `n` 套题单，第 `i` 套有 `a[i]` 道题。第 `k` 天必须使用一套还没用过的题单，并且这套题单至少有 `k` 道题。问最多能连续做几天。

## 核心思路
这题的关键是：

> 第 1 天要求最少，第 2 天要求更高，第 3 天更高……
>

所以应该把题单题数从小到大排序，然后尽量用“刚好够用”的题单去满足当前天数。

设当前准备安排第 `day` 天：

+ 如果当前题单 `a[i] >= day`，说明它能满足第 `day` 天，就使用它，`day++`。
+ 如果 `a[i] < day`，说明它连当前最低要求都达不到，以后要求只会更高，因此它也没用了，跳过。

最后答案是 `day - 1`。

## 复杂度
+ 时间复杂度：`O(n log n)`。
+ 空间复杂度：`O(n)`。

## 易错点
+ 不能只看题目总数，因为每天只能用一套题单。
+ 要从小到大排序，优先消耗较小但够用的题单。
+ `n` 可达 `10^6`，要注意使用快速输入或关闭同步流。

## 标准 C++ 代码
```cpp
#include <bits/stdc++.h>
using namespace std;

int main() {
    ios::sync_with_stdio(false);
    cin.tie(nullptr);

    int n;
    cin >> n;

    vector<long long> a(n);
    for (int i = 0; i < n; i++) {
        cin >> a[i];
    }

    sort(a.begin(), a.end());

    long long day = 1;
    for (int i = 0; i < n; i++) {
        if (a[i] >= day) {
            day++;
        }
    }

    cout << day - 1 << '\n';
    return 0;
}
```

---

# 2. B4006 [GESP202406 四级] 宝箱
+ 题目链接：<!-- 这是一个链接，标题为：https://www.luogu.com.cn/problem/B4006 -->
[https://www.luogu.com.cn/problem/B4006](https://www.luogu.com.cn/problem/B4006)
+ 分类：排序、双指针、滑动窗口

## 考察知识点
+ 排序。
+ 双指针维护区间。
+ 正数求最大和。

## 前置知识点
+ 理解最大值、最小值差不超过 `k`。
+ 会使用两个指针维护一段连续区间。

## 题意简述
有 `n` 个宝箱，每个宝箱价值为 `a[i]`。可以选择若干宝箱带走，但要求被选宝箱中的最大值和最小值之差不超过 `k`。问最大总价值。

## 核心思路
因为所有宝箱价值都是正数，所以只要某些宝箱满足条件，就应该全部拿走，不需要舍弃其中某个正价值宝箱。

先排序。排序后，如果选择的宝箱最小值是 `a[l]`，那么能选的宝箱一定是一段连续区间 `[l, r]`，并满足：

```latex
a[r] - a[l] <= k
```

用双指针维护这个区间，同时维护区间和 `sum`。

步骤：

1. `r` 从左到右枚举右端点，把 `a[r]` 加入区间。
2. 如果 `a[r] - a[l] > k`，说明区间不合法，就不断移动 `l`，并减去 `a[l]`。
3. 每次区间合法时，用 `sum` 更新答案。

## 复杂度
+ 时间复杂度：`O(n log n)`。
+ 空间复杂度：`O(n)`。

## 易错点
+ 不能只选数量最多，因为要求最大总价值。
+ 排序后合法选择对应连续区间。
+ `sum` 建议使用 `long long`。

## 标准 C++ 代码
```cpp
#include <bits/stdc++.h>
using namespace std;

int main() {
    ios::sync_with_stdio(false);
    cin.tie(nullptr);

    int n, k;
    cin >> n >> k;

    vector<int> a(n);
    for (int i = 0; i < n; i++) cin >> a[i];

    sort(a.begin(), a.end());

    int l = 0;
    long long sum = 0;
    long long ans = 0;

    for (int r = 0; r < n; r++) {
        sum += a[r];

        while (a[r] - a[l] > k) {
            sum -= a[l];
            l++;
        }

        ans = max(ans, sum);
    }

    cout << ans << '\n';
    return 0;
}
```

---

# 3. B4361 [GESP202506 四级] 排序
+ 题目链接：<!-- 这是一个链接，标题为：https://www.luogu.com.cn/problem/B4361 -->
[https://www.luogu.com.cn/problem/B4361](https://www.luogu.com.cn/problem/B4361)
+ 分类：排序、逆序对、相邻交换

## 考察知识点
+ 自定义排序。
+ 稳定排序。
+ 相邻交换次数等于逆序对数量。

## 前置知识点
+ 会写结构体。
+ 会写比较函数。
+ 理解逆序对：`i < j` 但目标顺序中 `i` 应该在 `j` 后面。

## 题意简述
有 `n` 名同学，第 `i` 名同学有身高 `h[i]` 和体重 `w[i]`。目标是按照：

1. 身高从高到低；
2. 身高相同，体重从重到轻。

每次只能交换相邻两个同学，问最少交换多少次。

## 核心思路
相邻交换排序中：

> 把一个序列变成目标序列，最少相邻交换次数等于“原位置序列”的逆序对数量。
>

做法：

1. 给每个同学记录原来的位置 `id`。
2. 按目标规则排序。
3. 排序后得到一个 `id` 序列。
4. 统计这个 `id` 序列中有多少逆序对。

为什么要用 `stable_sort`？

如果两个同学身高和体重都完全相同，他们在目标队伍中谁前谁后都可以。为了使交换次数最少，应保持他们原来的相对顺序，所以使用稳定排序。(sort排序会wa4个点)

`n <= 3000`，可以直接 `O(n^2)` 统计逆序对。

## 复杂度
+ 时间复杂度：`O(n^2)`。
+ 空间复杂度：`O(n)`。

## 易错点
+ 排序规则是身高降序、体重降序。
+ 答案可能超过 `int`，建议用 `long long`。
+ 相同 `(h, w)` 的同学要保持原相对顺序。

## 标准 C++ 代码
```cpp
#include <bits/stdc++.h>
using namespace std;

struct Student {
    long long h;
    long long w;
    int id;
};

bool cmp(Student a, Student b) {
    if (a.h != b.h) return a.h > b.h;
    if (a.w != b.w) return a.w > b.w;
    return false;
}

int main() {
    ios::sync_with_stdio(false);
    cin.tie(nullptr);

    int n;
    cin >> n;

    vector<Student> a(n);
    for (int i = 0; i < n; i++) {
        cin >> a[i].h >> a[i].w;
        a[i].id = i + 1;
    }

    stable_sort(a.begin(), a.end(), cmp);

    long long ans = 0;
    for (int i = 0; i < n; i++) {
        for (int j = i + 1; j < n; j++) {
            if (a[i].id > a[j].id) ans++;
        }
    }

    cout << ans << '\n';
    return 0;
}
```

---

# 4. B4451 [GESP202512 四级] 建造
+ 题目链接：<!-- 这是一个链接，标题为：https://www.luogu.com.cn/problem/B4451 -->
[https://www.luogu.com.cn/problem/B4451](https://www.luogu.com.cn/problem/B4451)
+ 分类：二维数组、枚举、矩阵统计

## 考察知识点
+ 二维数组。
+ 枚举所有 `3 × 3` 子矩阵。
+ 求子矩阵最大值、最小值、元素和。

## 前置知识点
+ 会遍历二维矩阵。
+ 理解子矩阵左上角坐标。

## 题意简述
给定一个 `M × N` 地形图，每个位置有高度。一个 `3 × 3` 区域适合建造停机坪，当且仅当这 9 个点的最大高度与最小高度之差不超过 `H`。求所有合法 `3 × 3` 区域中，高度和的最大值。

## 核心思路
枚举每个 `3 × 3` 子矩阵的左上角 `(i, j)`。

如果左上角是 `(i, j)`，那么它覆盖：

```latex
行：i, i+1, i+2
列：j, j+1, j+2
```

所以 `i` 最多到 `M - 2`，`j` 最多到 `N - 2`。

对每个区域：

1. 统计 9 个数的和 `sum`；
2. 统计最大值 `mx`；
3. 统计最小值 `mn`；
4. 如果 `mx - mn <= H`，更新答案。

数据最大 `1000 × 1000`，每个点最多参与常数次枚举，直接枚举 9 个点完全可以通过。

## 复杂度
+ 时间复杂度：`O(MN)`，准确地说约为 `9MN`。
+ 空间复杂度：`O(MN)`。

## 易错点
+ 左上角循环不能越界：`i + 2 <= M`，`j + 2 <= N`。
+ 题目保证存在合法区域。
+ 高度和建议用 `long long`。

## 标准 C++ 代码
```cpp
#include <bits/stdc++.h>
using namespace std;

const int MAXN = 1005;

int a[MAXN][MAXN];

int main() {
    ios::sync_with_stdio(false);
    cin.tie(nullptr);

    int m, n, h;
    cin >> m >> n >> h;

    for (int i = 1; i <= m; i++) {
        for (int j = 1; j <= n; j++) {
            cin >> a[i][j];
        }
    }

    long long ans = -1;

    for (int i = 1; i + 2 <= m; i++) {
        for (int j = 1; j + 2 <= n; j++) {
            int mn = a[i][j];
            int mx = a[i][j];
            long long sum = 0;

            for (int x = i; x <= i + 2; x++) {
                for (int y = j; y <= j + 2; y++) {
                    sum += a[x][y];
                    mn = min(mn, a[x][y]);
                    mx = max(mx, a[x][y]);
                }
            }

            if (mx - mn <= h) {
                ans = max(ans, sum);
            }
        }
    }

    cout << ans << '\n';
    return 0;
}
```

---

# 5. B3850 [GESP202306 四级] 幸运数
+ 题目链接：<!-- 这是一个链接，标题为：https://www.luogu.com.cn/problem/B3850 -->
[https://www.luogu.com.cn/problem/B3850](https://www.luogu.com.cn/problem/B3850)
+ 分类：数字处理、模拟

## 考察知识点
+ 按位处理数字。
+ 字符串处理大整数。
+ 数位和。

## 前置知识点
+ 个位是第 1 位，十位是第 2 位。
+ 会把字符数字转成整数：`s[i] - '0'`。

## 题意简述
对一个正整数，从个位开始编号：

+ 偶数位数字不变；
+ 奇数位数字先乘以 `7`，如果大于 `9`，就不断求各位数字之和，直到结果不超过 `9`。

变换后，把所有位上的数字相加。如果和是 `8` 的倍数，则输出 `T`，否则输出 `F`。

## 核心思路
输入数小于 `10^12`，用 `long long` 可以存下，但用字符串更方便按位处理。

从字符串末尾往前处理，因为字符串末尾是个位。

设 `pos` 表示从右往左数的位数：

+ `pos` 是奇数：进行变换；
+ `pos` 是偶数：数字不变。

奇数位变换可以写函数：

```latex
x = digit * 7
while x > 9:
    x = x 的各位数字之和
```

最后判断总和是否能被 `8` 整除。

## 复杂度
+ 时间复杂度：`O(位数)`。
+ 空间复杂度：`O(1)`。

## 易错点
+ 位数是从个位开始数，不是从最高位开始数。
+ 奇数位才乘以 7。
+ 不是判断变换后的数字本身是否是 8 的倍数，而是判断各位数字之和。

## 标准 C++ 代码
```cpp
#include <bits/stdc++.h>
using namespace std;

int digitSum(int x) {
    int sum = 0;
    while (x > 0) {
        sum += x % 10;
        x /= 10;
    }
    return sum;
}

int changeOddDigit(int d) {
    int x = d * 7;
    while (x > 9) {
        x = digitSum(x);
    }
    return x;
}

bool isLucky(string s) {
    int sum = 0;
    int pos = 1;

    for (int i = (int)s.size() - 1; i >= 0; i--) {
        int d = s[i] - '0';

        if (pos % 2 == 1) {
            sum += changeOddDigit(d);
        } else {
            sum += d;
        }

        pos++;
    }

    return sum % 8 == 0;
}

int main() {
    ios::sync_with_stdio(false);
    cin.tie(nullptr);

    int n;
    cin >> n;

    while (n--) {
        string s;
        cin >> s;

        if (isLucky(s))
            cout << "T\n";
        else
            cout << "F\n";
    }

    return 0;
}
```

---

# 6. B3851 [GESP202306 四级] 图像压缩
+ 题目链接：<!-- 这是一个链接，标题为：https://www.luogu.com.cn/problem/B3851 -->
[https://www.luogu.com.cn/problem/B3851](https://www.luogu.com.cn/problem/B3851)
+ 分类：十六进制、排序、模拟

## 考察知识点
+ 十六进制字符串转整数。
+ 频次统计。
+ 自定义排序。
+ 最近值匹配。

## 前置知识点
+ 一个灰阶用两个十六进制字符表示，例如 `0A`、`FF`。
+ 十六进制字符 `A-F` 表示 `10-15`。
+ 会使用数组统计 `0~255` 的出现次数。

## 题意简述
原图是 256 级灰阶，每个像素是 `00~FF`。现在要压缩成 16 级灰阶：

1. 统计每种灰阶出现次数；
2. 选出现次数最多的 16 种；如果次数相同，灰阶值小的优先；
3. 这 16 种灰阶按选择顺序编号为 `0~F`；
4. 原图中每个像素转换成距离它灰阶值最近的这 16 种灰阶编号；如果距离相同，选编号更小的。

## 核心思路
分成三步。

第一步：读入图像。

每行字符串长度是偶数，每两个字符表示一个像素。把每个像素转成 `0~255` 的整数，同时统计出现次数。

第二步：选出 16 种代表灰阶。

把 `0~255` 按规则排序：

1. 出现次数多的在前；
2. 出现次数相同，灰阶值小的在前。

取前 16 个。

第三步：压缩每个像素。

对于每个原灰阶 `x`，枚举 16 个代表灰阶 `choose[i]`，找到 `abs(x - choose[i])` 最小的编号 `i`。

## 复杂度
+ 设像素数为 `P`。
+ 时间复杂度：`O(P × 16 + 256 log 256)`。
+ 空间复杂度：`O(P + 256)`。

## 易错点
+ 输出第一行是 16 个代表灰阶，每个必须输出两位十六进制。
+ 压缩后的图像每个像素只输出一位十六进制。
+ 距离相同选编号小的，不是灰阶值小的。

## 标准 C++ 代码
```cpp
#include <bits/stdc++.h>
using namespace std;

int hexValue(char c) {
    if ('0' <= c && c <= '9') return c - '0';
    return c - 'A' + 10;
}

char hexChar(int x) {
    if (x < 10) return char('0' + x);
    return char('A' + x - 10);
}

string toHex2(int x) {
    string s;
    s += hexChar(x / 16);
    s += hexChar(x % 16);
    return s;
}

int main() {
    ios::sync_with_stdio(false);
    cin.tie(nullptr);

    int n;
    cin >> n;

    vector<string> lines(n);
    vector<vector<int>> img(n);
    vector<int> cnt(256, 0);

    for (int i = 0; i < n; i++) {
        cin >> lines[i];
        for (int j = 0; j < (int)lines[i].size(); j += 2) {
            int x = hexValue(lines[i][j]) * 16 + hexValue(lines[i][j + 1]);
            img[i].push_back(x);
            cnt[x]++;
        }
    }

    vector<int> val(256);
    for (int i = 0; i < 256; i++) val[i] = i;

    sort(val.begin(), val.end(), [&](int a, int b) {
        if (cnt[a] != cnt[b]) return cnt[a] > cnt[b];
        return a < b;
    });

    vector<int> choose(16);
    for (int i = 0; i < 16; i++) choose[i] = val[i];

    for (int i = 0; i < 16; i++) {
        cout << toHex2(choose[i]);
    }
    cout << '\n';

    for (int i = 0; i < n; i++) {
        for (int x : img[i]) {
            int best = 0;
            int bestDis = abs(x - choose[0]);

            for (int j = 1; j < 16; j++) {
                int dis = abs(x - choose[j]);
                if (dis < bestDis) {
                    bestDis = dis;
                    best = j;
                }
            }

            cout << hexChar(best);
        }
        cout << '\n';
    }

    return 0;
}
```

---

# 7. B3869 [GESP202309 四级] 进制转换
+ 题目链接：<!-- 这是一个链接，标题为：https://www.luogu.com.cn/problem/B3869 -->
[https://www.luogu.com.cn/problem/B3869](https://www.luogu.com.cn/problem/B3869)
+ 分类：进制转换、字符串

## 考察知识点
+ K 进制转十进制。
+ 字符数字映射。
+ 秦九韶式累加。

## 前置知识点
+ 十六进制中 `A=10`，`B=11`，……，`F=15`。
+ 一个 K 进制数从左到右读时，可以用：

```latex
ans = ans * K + 当前位数值
```

## 题意简述
给出多个不同进制的数，每个数的进制 `K` 在 `2~16` 之间。把它们转换成十进制输出。

## 核心思路
从左往右处理字符串。

例如 `3F0` 是 16 进制：

```latex
ans = 0
ans = ans * 16 + 3
ans = ans * 16 + 15
ans = ans * 16 + 0
```

最终得到十进制答案。

## 复杂度
+ 时间复杂度：`O(总位数)`。
+ 空间复杂度：`O(1)`。

## 易错点
+ 字母是大写。
+ 位数最多 9，但结果仍建议用 `long long`。
+ 输入的 `N` 是数据组数，不是进制。

## 标准 C++ 代码
```cpp
#include <bits/stdc++.h>
using namespace std;

int getValue(char c) {
    if ('0' <= c && c <= '9') return c - '0';
    return c - 'A' + 10;
}

int main() {
    ios::sync_with_stdio(false);
    cin.tie(nullptr);

    int T;
    cin >> T;

    while (T--) {
        int k;
        string s;
        cin >> k >> s;

        long long ans = 0;
        for (char c : s) {
            ans = ans * k + getValue(c);
        }

        cout << ans << '\n';
    }

    return 0;
}
```

---

# 8. B3928 [GESP202312 四级] 田忌赛马
+ 题目链接：<!-- 这是一个链接，标题为：https://www.luogu.com.cn/problem/B3928 -->
[https://www.luogu.com.cn/problem/B3928](https://www.luogu.com.cn/problem/B3928)
+ 分类：排序、贪心匹配

## 考察知识点
+ 排序。
+ 贪心匹配。
+ 双指针。

## 前置知识点
+ 会比较两匹马速度大小。
+ 理解“用最弱的能赢的马去赢当前对手”。

## 题意简述
你和田忌各有 `N` 匹马。田忌的马虽然按给定顺序出场，但你可以安排自己的马匹顺序。每轮你的马速度大于田忌的马就获胜。问最多能赢几轮。

## 核心思路
虽然田忌有出场顺序，但本质是：

> 你的每匹马最多用一次，尽量给每匹田忌的马找一匹速度更大的马。
>

为了最大化胜场，应该用“刚好能赢”的马去赢，强马不要浪费在弱对手上。

做法：

1. 你的马速度排序。
2. 田忌的马速度也排序。
3. 用双指针：
    - `i` 指向田忌当前最慢未匹配马；
    - `j` 指向你当前最慢未使用马。
4. 如果 `u[j] > v[i]`，这匹马可以赢，答案加 1，两个指针都右移。
5. 否则 `u[j]` 赢不了当前田忌最慢马，更赢不了更快的马，只能舍弃，`j++`。

## 复杂度
+ 时间复杂度：`O(n log n)`。
+ 空间复杂度：`O(n)`。

## 易错点
+ 速度相等不算赢。
+ 排序田忌的马不会影响最大胜场，因为只关心匹配关系。
+ 要用最小可赢马，不要用最大马直接赢。

## 标准 C++ 代码
```cpp
#include <bits/stdc++.h>
using namespace std;

int main() {
    ios::sync_with_stdio(false);
    cin.tie(nullptr);

    int n;
    cin >> n;

    vector<int> u(n), v(n);
    for (int i = 0; i < n; i++) cin >> u[i];
    for (int i = 0; i < n; i++) cin >> v[i];

    sort(u.begin(), u.end());
    sort(v.begin(), v.end());

    int i = 0;
    int j = 0;
    int ans = 0;

    while (i < n && j < n) {
        if (u[j] > v[i]) {
            ans++;
            i++;
            j++;
        } else {
            j++;
        }
    }

    cout << ans << '\n';
    return 0;
}
```

---

# 9. B3939 [GESP样题 四级] 绝对素数
+ 题目链接：<!-- 这是一个链接，标题为：https://www.luogu.com.cn/problem/B3939 -->
[https://www.luogu.com.cn/problem/B3939](https://www.luogu.com.cn/problem/B3939)
+ 分类：素数判断、枚举

## 考察知识点
+ 判断素数。
+ 两位数数位交换。
+ 区间枚举。

## 前置知识点
+ 素数：大于 1，除了 1 和本身没有其他因数。
+ 判断 `x` 是否为素数只需要试除到 `sqrt(x)`。

## 题意简述
如果一个两位数本身是素数，并且交换十位和个位后仍然是素数，则称它为绝对素数。给定 `[A, B]`，输出其中所有绝对素数。

## 核心思路
数据范围很小，直接枚举 `A` 到 `B`：

1. 判断 `x` 是否为素数；
2. 计算交换后的数：

```latex
y = 个位 * 10 + 十位
```

3. 判断 `y` 是否为素数。

两个条件都满足就输出。

## 复杂度
+ 时间复杂度：`O((B-A+1) sqrt B)`，本题可以看成常数级。
+ 空间复杂度：`O(1)`。

## 易错点
+ 只考虑两位数。
+ 交换后的数也要是两位数；但若原数个位为 0，则交换后不是素数，也会自然被判掉。

## 标准 C++ 代码
```cpp
#include <bits/stdc++.h>
using namespace std;

bool isPrime(int x) {
    if (x < 2) return false;
    for (int i = 2; i * i <= x; i++) {
        if (x % i == 0) return false;
    }
    return true;
}

int reverseTwoDigit(int x) {
    return (x % 10) * 10 + x / 10;
}

int main() {
    ios::sync_with_stdio(false);
    cin.tie(nullptr);

    int A, B;
    cin >> A >> B;

    for (int x = A; x <= B; x++) {
        int y = reverseTwoDigit(x);
        if (isPrime(x) && isPrime(y)) {
            cout << x << '\n';
        }
    }

    return 0;
}
```

---

# 10. B4041 [GESP202409 四级] 区间排序
+ 题目链接：<!-- 这是一个链接，标题为：https://www.luogu.com.cn/problem/B4041 -->
[https://www.luogu.com.cn/problem/B4041](https://www.luogu.com.cn/problem/B4041)
+ 分类：数组模拟、排序

## 考察知识点
+ 区间操作。
+ 调用 `sort` 排序子数组。
+ 下标处理。

## 前置知识点
+ C++ 的 `sort(a + l, a + r + 1)` 可以排序闭区间 `[l, r]`。
+ 理解每次排序都在上一次结果基础上进行。

## 题意简述
给定长度为 `n` 的数组，进行 `q` 次操作。每次给定 `[l, r]`，把这一段升序排序。输出最终数组。

## 核心思路
数据范围 `n, q <= 100`，直接模拟即可。

每次读入 `l, r` 后：

```cpp
sort(a + l, a + r + 1);
```

因为使用 1 下标数组，闭区间 `[l, r]` 正好对应 `a + l` 到 `a + r + 1`。

## 复杂度
+ 时间复杂度：`O(q n log n)`。
+ 空间复杂度：`O(n)`。

## 易错点
+ 每次操作都影响后续操作。
+ 注意 `sort` 右边界是开区间。

## 标准 C++ 代码
```cpp
#include <bits/stdc++.h>
using namespace std;

int a[105];

int main() {
    ios::sync_with_stdio(false);
    cin.tie(nullptr);

    int n;
    cin >> n;

    for (int i = 1; i <= n; i++) cin >> a[i];

    int q;
    cin >> q;

    while (q--) {
        int l, r;
        cin >> l >> r;
        sort(a + l, a + r + 1);
    }

    for (int i = 1; i <= n; i++) {
        if (i > 1) cout << ' ';
        cout << a[i];
    }
    cout << '\n';

    return 0;
}
```

---

# 11. B4068 [GESP202412 四级] Recamán
+ 题目链接：<!-- 这是一个链接，标题为：https://www.luogu.com.cn/problem/B4068 -->
[https://www.luogu.com.cn/problem/B4068](https://www.luogu.com.cn/problem/B4068)
+ 分类：数列模拟、集合、排序

## 考察知识点
+ 按规则生成数列。
+ 判断某个数是否出现过。
+ 排序输出。

## 前置知识点
+ 会使用 `set` 或 `unordered_set` 判断是否出现过。
+ 会保存前 `n` 项。

## 题意简述
Recamán 数列规则：

+ `a[1] = 1`；
+ 对于第 `k` 项，先尝试 `a[k-1] - k`；
+ 如果它是正整数并且没出现过，就取它；
+ 否则取 `a[k-1] + k`。

输出前 `n` 项从小到大排序后的结果。

## 核心思路
按题意模拟。

需要一个集合 `used` 记录哪些数已经出现过。

对于每个 `k`：

```latex
x = a[k - 1] - k
如果 x > 0 且 x 没出现过：a[k] = x
否则：a[k] = a[k - 1] + k
```

生成完以后排序输出。

## 复杂度
+ 时间复杂度：`O(n log n)`。
+ 空间复杂度：`O(n)`。

## 易错点
+ 本题第一项是 `a[1] = 1`。
+ 判断的是 `a[k-1] - k`，不是 `a[k-1] - (k-1)`。
+ 必须是正整数，`0` 不可以。

## 标准 C++ 代码
```cpp
#include <bits/stdc++.h>
using namespace std;

int main() {
    ios::sync_with_stdio(false);
    cin.tie(nullptr);

    int n;
    cin >> n;

    vector<int> a(n + 1);
    set<int> used;

    a[1] = 1;
    used.insert(1);

    for (int k = 2; k <= n; k++) {
        int x = a[k - 1] - k;
        if (x > 0 && used.count(x) == 0) {
            a[k] = x;
        } else {
            a[k] = a[k - 1] + k;
        }
        used.insert(a[k]);
    }

    vector<int> b;
    for (int i = 1; i <= n; i++) b.push_back(a[i]);

    sort(b.begin(), b.end());

    for (int i = 0; i < n; i++) {
        if (i > 0) cout << ' ';
        cout << b[i];
    }
    cout << '\n';

    return 0;
}
```

---

# 12. B4069 [GESP202412 四级] 字符排序
+ 题目链接：<!-- 这是一个链接，标题为：https://www.luogu.com.cn/problem/B4069 -->
[https://www.luogu.com.cn/problem/B4069](https://www.luogu.com.cn/problem/B4069)
+ 分类：字符串、排序、贪心判断

## 考察知识点
+ 字符串内部有序性。
+ 字符串拼接后的整体有序性。
+ 区间思想。

## 前置知识点
+ 会比较字符大小。
+ 理解非降序：前面的字符不能大于后面的字符。

## 题意简述
给定若干小写字符串，问能否通过调整字符串顺序，使拼接后的大字符串整体字符非降序。

## 核心思路
拼接后的字符串整体非降序，需要满足两类条件。

第一类：每个字符串内部必须非降序。

比如 `abz` 可以，`ba` 不可以。因为字符串内部字符顺序不能改变。

第二类：字符串之间要能连接。

如果一个字符串 `s` 放在另一个字符串 `t` 前面，就必须满足：

```latex
s 的最后一个字符 <= t 的第一个字符
```

对于内部已经非降序的字符串，可以把它看成一个字符区间：

```latex
[first_char, last_char]
```

把所有字符串按 `first_char` 从小到大排序；如果 `first_char` 相同，就按 `last_char` 从小到大排序。然后检查相邻字符串是否满足：

```latex
前一个 last_char <= 后一个 first_char
```

如果全部满足，就可以拼接成功。

## 复杂度
+ 设总字符串长度为 `L`。
+ 时间复杂度：`O(L + n log n)`。
+ 空间复杂度：`O(n)`。

## 易错点
+ 先检查字符串内部是否有序。
+ 排序后检查的是前一个字符串末尾和后一个字符串开头。
+ 输出 `1` 或 `0`。

## 标准 C++ 代码
```cpp
#include <bits/stdc++.h>
using namespace std;

bool insideOk(string s) {
    for (int i = 1; i < (int)s.size(); i++) {
        if (s[i - 1] > s[i]) return false;
    }
    return true;
}

int main() {
    ios::sync_with_stdio(false);
    cin.tie(nullptr);

    int T;
    cin >> T;

    while (T--) {
        int n;
        cin >> n;

        vector<pair<char, char>> seg;
        bool ok = true;

        for (int i = 0; i < n; i++) {
            string s;
            cin >> s;

            if (!insideOk(s)) ok = false;
            seg.push_back({s.front(), s.back()});
        }

        sort(seg.begin(), seg.end());

        for (int i = 1; i < n; i++) {
            if (seg[i - 1].second > seg[i].first) {
                ok = false;
            }
        }

        cout << (ok ? 1 : 0) << '\n';
    }

    return 0;
}
```

---

# 13. B4263 [GESP202503 四级] 荒地开垦
+ 题目链接：<!-- 这是一个链接，标题为：https://www.luogu.com.cn/problem/B4263 -->
[https://www.luogu.com.cn/problem/B4263](https://www.luogu.com.cn/problem/B4263)
+ 分类：二维网格、方向数组、局部更新

## 考察知识点
+ 二维字符矩阵。
+ 上下左右方向数组。
+ 清除一个障碍后的影响范围。

## 前置知识点
+ 会判断坐标是否在网格内。
+ 会使用 `dx, dy` 处理四方向。

## 题意简述
网格中 `.` 表示荒地，`#` 表示杂物。一块荒地能被开垦，当且仅当它上下左右相邻的格子中不存在杂物。可以最多清除一个 `#`，问最多能开垦多少块荒地。

边界外没有格子，不算杂物。

## 核心思路
先计算不清除任何杂物时，有多少块荒地能开垦，记为 `base`。

如果清除某个位置 `(i, j)` 的杂物，那么可能发生变化的格子只有：

```latex
(i, j) 自己
(i-1, j)
(i+1, j)
(i, j-1)
(i, j+1)
```

其他格子与这个杂物不相邻，开垦状态不会变化。

所以对每个 `#`：

1. 暂时把它变成 `.`；
2. 重新检查这 5 个位置清除前后是否可开垦；
3. 算出增加量；
4. 更新答案；
5. 恢复成 `#`。

## 复杂度
+ 时间复杂度：`O(nm)`。
+ 空间复杂度：`O(nm)`。

## 易错点
+ 可以“至多”清除一个，所以答案至少是 `base`。
+ 清除一个杂物只会影响它自己和四个邻居。
+ 判断开垦时，只检查网格内的相邻格。

## 标准 C++ 代码
```cpp
#include <bits/stdc++.h>
using namespace std;

const int MAXN = 1005;

int n, m;
char g[MAXN][MAXN];
bool good[MAXN][MAXN];

int dx[4] = {-1, 1, 0, 0};
int dy[4] = {0, 0, -1, 1};

bool inGrid(int x, int y) {
    return x >= 1 && x <= n && y >= 1 && y <= m;
}

bool canOpen(int x, int y) {
    if (!inGrid(x, y)) return false;
    if (g[x][y] == '#') return false;

    for (int d = 0; d < 4; d++) {
        int nx = x + dx[d];
        int ny = y + dy[d];
        if (inGrid(nx, ny) && g[nx][ny] == '#') {
            return false;
        }
    }
    return true;
}

int main() {
    ios::sync_with_stdio(false);
    cin.tie(nullptr);

    cin >> n >> m;

    for (int i = 1; i <= n; i++) {
        string s;
        cin >> s;
        for (int j = 1; j <= m; j++) {
            g[i][j] = s[j - 1];
        }
    }

    int base = 0;
    for (int i = 1; i <= n; i++) {
        for (int j = 1; j <= m; j++) {
            good[i][j] = canOpen(i, j);
            if (good[i][j]) base++;
        }
    }

    int ans = base;

    int ddx[5] = {0, -1, 1, 0, 0};
    int ddy[5] = {0, 0, 0, -1, 1};

    for (int i = 1; i <= n; i++) {
        for (int j = 1; j <= m; j++) {
            if (g[i][j] == '#') {
                g[i][j] = '.';

                int delta = 0;
                for (int d = 0; d < 5; d++) {
                    int x = i + ddx[d];
                    int y = j + ddy[d];
                    if (!inGrid(x, y)) continue;

                    int before = good[x][y] ? 1 : 0;
                    int after = canOpen(x, y) ? 1 : 0;
                    delta += after - before;
                }

                ans = max(ans, base + delta);
                g[i][j] = '#';
            }
        }
    }

    cout << ans << '\n';
    return 0;
}
```

---

# 14. B4360 [GESP202506 四级] 画布裁剪
+ 题目链接：<!-- 这是一个链接，标题为：https://www.luogu.com.cn/problem/B4360 -->
[https://www.luogu.com.cn/problem/B4360](https://www.luogu.com.cn/problem/B4360)
+ 分类：二维字符数组、字符串截取

## 考察知识点
+ 二维字符矩阵。
+ 子矩阵输出。
+ 下标转换。

## 前置知识点
+ 输入字符串保存每一行。
+ 题目下标从 1 开始，字符串下标从 0 开始。

## 题意简述
给定一个 `h × w` 的字符画布，保留第 `x1` 到 `x2` 行、第 `y1` 到 `y2` 列的子矩阵并输出。

## 核心思路
直接保存所有行。输出时：

+ 行循环：`x1` 到 `x2`；
+ 列循环：`y1` 到 `y2`；
+ 输出 `s[i][j]` 时要注意字符串是 0 下标，所以应访问 `a[i - 1][j - 1]`。

## 复杂度
+ 时间复杂度：`O(输出面积)`。
+ 空间复杂度：`O(hw)`。

## 易错点
+ 行列边界都是闭区间。
+ 输入字符可能是任意可见字符，不要用会跳过字符的复杂读法；本题每行没有空格，直接 `cin >> s` 即可。

## 标准 C++ 代码
```cpp
#include <bits/stdc++.h>
using namespace std;

int main() {
    ios::sync_with_stdio(false);
    cin.tie(nullptr);

    int h, w;
    cin >> h >> w;

    int x1, x2, y1, y2;
    cin >> x1 >> x2 >> y1 >> y2;

    vector<string> a(h);
    for (int i = 0; i < h; i++) {
        cin >> a[i];
    }

    for (int i = x1; i <= x2; i++) {
        for (int j = y1; j <= y2; j++) {
            cout << a[i - 1][j - 1];
        }
        cout << '\n';
    }

    return 0;
}
```

---

# 15. B4502 [GESP202603 四级] 礼盒排序
+ 题目链接：<!-- 这是一个链接，标题为：https://www.luogu.com.cn/problem/B4502 -->
[https://www.luogu.com.cn/problem/B4502](https://www.luogu.com.cn/problem/B4502)
+ 分类：结构体排序、多关键字排序

## 考察知识点
+ 结构体。
+ 多关键字排序。
+ 求和、最大值、最小值。

## 前置知识点
+ 会写比较函数 `cmp`。
+ 理解排序优先级从前到后依次判断。

## 题意简述
有 `n` 个礼盒，每个礼盒有 `k` 件商品。排序规则：

1. 总价格从小到大；
2. 总价格相同，最贵商品价格从小到大；
3. 仍相同，最便宜商品价格从小到大；
4. 仍相同，编号从小到大。

输出排序后的礼盒编号。

## 核心思路
读入每个礼盒时，直接计算四个信息：

+ `sum`：总价格；
+ `mx`：最大单价；
+ `mn`：最小单价；
+ `id`：编号。

然后按题目给定顺序排序即可。

## 复杂度
+ 时间复杂度：`O(nk + n log n)`。
+ 空间复杂度：`O(n)`。

## 易错点
+ 排序关键字都是从小到大。
+ 最后一个关键字是编号从小到大。
+ 输出编号，不是输出价格。

## 标准 C++ 代码
```cpp
#include <bits/stdc++.h>
using namespace std;

struct Box {
    int id;
    long long sum;
    int mx;
    int mn;
};

bool cmp(Box a, Box b) {
    if (a.sum != b.sum) return a.sum < b.sum;
    if (a.mx != b.mx) return a.mx < b.mx;
    if (a.mn != b.mn) return a.mn < b.mn;
    return a.id < b.id;
}

int main() {
    ios::sync_with_stdio(false);
    cin.tie(nullptr);

    int n, k;
    cin >> n >> k;

    vector<Box> box(n);

    for (int i = 0; i < n; i++) {
        box[i].id = i + 1;
        box[i].sum = 0;
        box[i].mx = 0;
        box[i].mn = 1000000000;

        for (int j = 0; j < k; j++) {
            int x;
            cin >> x;
            box[i].sum += x;
            box[i].mx = max(box[i].mx, x);
            box[i].mn = min(box[i].mn, x);
        }
    }

    sort(box.begin(), box.end(), cmp);

    for (int i = 0; i < n; i++) {
        if (i > 0) cout << ' ';
        cout << box[i].id;
    }
    cout << '\n';

    return 0;
}
```

---

# 16. B3870 [GESP202309 四级] 变长编码
+ 题目链接：<!-- 这是一个链接，标题为：https://www.luogu.com.cn/problem/B3870 -->
[https://www.luogu.com.cn/problem/B3870](https://www.luogu.com.cn/problem/B3870)
+ 分类：二进制、位运算、十六进制输出

## 考察知识点
+ 二进制分组。
+ 位运算 `&` 和 `>>`。
+ 十六进制格式输出。

## 前置知识点
+ `x & 127` 可以取出最低 7 位，因为 `127 = 2^7 - 1`。
+ `x >>= 7` 表示右移 7 位，相当于删除最低 7 位。

## 题意简述
把一个非负整数变成长编码：

1. 先写成二进制；
2. 从低位到高位，每 7 位一组；
3. 每组前面加 1 个最高位：
    - 如果后面还有更高组，则最高位是 `1`；
    - 如果这是最后一组，则最高位是 `0`；
4. 每个字节用两位十六进制输出。

## 核心思路
从低位开始切 7 位最方便。

设当前最低 7 位为：

```cpp
part = n & 127;
```

然后右移：

```cpp
n >>= 7;
```

如果右移后 `n > 0`，说明后面还有组，那么当前字节要加上最高位 `1`，也就是加 `128`。

特殊情况：`N = 0`，也要输出一个字节 `00`。

## 复杂度
+ 时间复杂度：`O(log N)`。
+ 空间复杂度：`O(log N)`。

## 易错点
+ 分组顺序是从低位到高位，输出顺序也是从低位组开始。
+ 除最后一组外，其余组最高位为 1。
+ 每个字节输出两位十六进制，大写，不足两位补 0。

## 标准 C++ 代码
```cpp
#include <bits/stdc++.h>
using namespace std;

char hexChar(int x) {
    if (x < 10) return char('0' + x);
    return char('A' + x - 10);
}

string byteToHex(int x) {
    string s;
    s += hexChar(x / 16);
    s += hexChar(x % 16);
    return s;
}

int main() {
    ios::sync_with_stdio(false);
    cin.tie(nullptr);

    unsigned long long n;
    cin >> n;

    vector<int> bytes;

    if (n == 0) {
        bytes.push_back(0);
    } else {
        while (n > 0) {
            int part = n & 127;
            n >>= 7;

            if (n > 0) part += 128;
            bytes.push_back(part);
        }
    }

    for (int i = 0; i < (int)bytes.size(); i++) {
        if (i > 0) cout << ' ';
        cout << byteToHex(bytes[i]);
    }
    cout << '\n';

    return 0;
}
```

---

# 17. B3940 [GESP样题 四级] 填幻方
+ 题目链接：<!-- 这是一个链接，标题为：https://www.luogu.com.cn/problem/B3940 -->
[https://www.luogu.com.cn/problem/B3940](https://www.luogu.com.cn/problem/B3940)
+ 分类：二维数组、模拟

## 考察知识点
+ 奇数阶幻方构造。
+ 环绕移动。
+ 二维数组下标。

## 前置知识点
+ 会使用二维数组。
+ 理解“上移一格、右移一格，越界就绕到另一边”。

## 题意简述
给定奇数 `N`，按照题目规则填出一个 `N × N` 的幻方。

规则简化：

1. `1` 放在第一行正中间。
2. 后面的数优先尝试放到“上一行、右一列”。
3. 如果越界，则从另一边绕回来。
4. 如果目标位置已经有数，则改为放到“原位置下一行”。

## 核心思路
维护当前数字所在位置 `(x, y)`。

对于下一个数：

1. 计算尝试位置：

```latex
nx = x - 1，如果小于 1 就变成 n
ny = y + 1，如果大于 n 就变成 1
```

2. 如果 `a[nx][ny] == 0`，放在那里。
3. 否则从原位置往下走一格：

```latex
nx = x + 1，如果大于 n 就变成 1
ny = y
```

## 复杂度
+ 时间复杂度：`O(n^2)`。
+ 空间复杂度：`O(n^2)`。

## 易错点
+ 失败后是从“上一次填数的位置”向下移动，不是从失败位置向下移动。
+ `N` 是奇数。

## 标准 C++ 代码
```cpp
#include <bits/stdc++.h>
using namespace std;

int a[25][25];

int main() {
    ios::sync_with_stdio(false);
    cin.tie(nullptr);

    int n;
    cin >> n;

    int x = 1;
    int y = n / 2 + 1;
    a[x][y] = 1;

    for (int num = 2; num <= n * n; num++) {
        int nx = x - 1;
        int ny = y + 1;

        if (nx < 1) nx = n;
        if (ny > n) ny = 1;

        if (a[nx][ny] == 0) {
            x = nx;
            y = ny;
        } else {
            x = x + 1;
            if (x > n) x = 1;
        }

        a[x][y] = num;
    }

    for (int i = 1; i <= n; i++) {
        for (int j = 1; j <= n; j++) {
            if (j > 1) cout << ' ';
            cout << a[i][j];
        }
        cout << '\n';
    }

    return 0;
}
```

---

# 18. B4005 [GESP202406 四级] 黑白方块
+ 题目链接：<!-- 这是一个链接，标题为：https://www.luogu.com.cn/problem/B4005 -->
[https://www.luogu.com.cn/problem/B4005](https://www.luogu.com.cn/problem/B4005)
+ 分类：二维前缀和、子矩形枚举

## 考察知识点
+ 把黑白数量相等转成和为 0。
+ 二维前缀和。
+ 枚举子矩形。

## 前置知识点
+ 会计算二维前缀和。
+ 会枚举矩形左上角和右下角。

## 题意简述
给定 `n × m` 黑白网格，`0` 是白色，`1` 是黑色。一个子矩形中黑白数量相等，则称为平衡。求最大平衡子矩形面积；不存在则输出 0。

## 核心思路
把颜色转换为数值：

```latex
白色 0 -> -1
黑色 1 ->  1
```

那么一个矩形中黑白数量相等，等价于：

```latex
矩形内数值和 = 0
```

使用二维前缀和可以 `O(1)` 求任意矩形和。

由于 `n, m <= 10`，直接枚举所有子矩形即可。

## 复杂度
+ 时间复杂度：`O(n^2 m^2)`。
+ 空间复杂度：`O(nm)`。

## 易错点
+ 不是找正方形，而是找任意子矩形。
+ 面积是格子数：`(x2 - x1 + 1) * (y2 - y1 + 1)`。
+ 如果没有平衡矩形，输出 0。

## 标准 C++ 代码
```cpp
#include <bits/stdc++.h>
using namespace std;

int sum[15][15];

int getSum(int x1, int y1, int x2, int y2) {
    return sum[x2][y2] - sum[x1 - 1][y2] - sum[x2][y1 - 1] + sum[x1 - 1][y1 - 1];
}

int main() {
    ios::sync_with_stdio(false);
    cin.tie(nullptr);

    int n, m;
    cin >> n >> m;

    for (int i = 1; i <= n; i++) {
        string s;
        cin >> s;
        for (int j = 1; j <= m; j++) {
            int val;
            if (s[j - 1] == '1')
                val = 1;
            else
                val = -1;

            sum[i][j] = sum[i - 1][j] + sum[i][j - 1] - sum[i - 1][j - 1] + val;
        }
    }

    int ans = 0;

    for (int x1 = 1; x1 <= n; x1++) {
        for (int y1 = 1; y1 <= m; y1++) {
            for (int x2 = x1; x2 <= n; x2++) {
                for (int y2 = y1; y2 <= m; y2++) {
                    if (getSum(x1, y1, x2, y2) == 0) {
                        int area = (x2 - x1 + 1) * (y2 - y1 + 1);
                        ans = max(ans, area);
                    }
                }
            }
        }
    }

    cout << ans << '\n';
    return 0;
}
```

---

# 19. B4040 [GESP202409 四级] 黑白方块
+ 题目链接：<!-- 这是一个链接，标题为：https://www.luogu.com.cn/problem/B4040 -->
[https://www.luogu.com.cn/problem/B4040](https://www.luogu.com.cn/problem/B4040)
+ 分类：二维数组、模式匹配

## 考察知识点
+ 固定大小子矩阵枚举。
+ 字符矩阵匹配。

## 前置知识点
+ 会枚举 `4 × 4` 子矩阵左上角。
+ 理解固定图案匹配。

## 题意简述
判断网格中是否存在一个 `4 × 4` 子矩形，图案为：

```latex
0000
0110
0110
0000
```

其中 `0` 表示白色，`1` 表示黑色。

## 核心思路
枚举所有可能的左上角 `(i, j)`，然后检查它下面的 `4 × 4` 是否等于目标图案。

如果存在任意一个匹配，输出 `Yes`，否则输出 `No`。

## 复杂度
+ 时间复杂度：`O(tnm × 16)`。
+ 空间复杂度：`O(nm)`。

## 易错点
+ 多组测试数据。
+ 输出是 `Yes` / `No`。
+ 不要把 B4005 和 B4040 混淆：本题是固定图案，不是黑白数量相等。

## 标准 C++ 代码
```cpp
#include <bits/stdc++.h>
using namespace std;

string pat[4] = {"0000", "0110", "0110", "0000"};

bool check(vector<string>& g, int x, int y) {
    for (int i = 0; i < 4; i++) {
        for (int j = 0; j < 4; j++) {
            if (g[x + i][y + j] != pat[i][j]) return false;
        }
    }
    return true;
}

int main() {
    ios::sync_with_stdio(false);
    cin.tie(nullptr);

    int T;
    cin >> T;

    while (T--) {
        int n, m;
        cin >> n >> m;

        vector<string> g(n);
        for (int i = 0; i < n; i++) cin >> g[i];

        bool ok = false;

        for (int i = 0; i + 3 < n; i++) {
            for (int j = 0; j + 3 < m; j++) {
                if (check(g, i, j)) ok = true;
            }
        }

        cout << (ok ? "Yes" : "No") << '\n';
    }

    return 0;
}
```

---

# 20. B4415 [GESP202509 四级] 排兵布阵
+ 题目链接：<!-- 这是一个链接，标题为：https://www.luogu.com.cn/problem/B4415 -->
[https://www.luogu.com.cn/problem/B4415](https://www.luogu.com.cn/problem/B4415)
+ 分类：二维前缀和、最大全 1 子矩形

## 考察知识点
+ 子矩形枚举。
+ 二维前缀和。
+ 判断矩形内是否全为 1。

## 前置知识点
+ 会使用二维前缀和快速求矩形和。
+ 理解如果矩形面积等于矩形内 1 的数量，则矩形全是 1。

## 题意简述
给定 `n × m` 的 0/1 网格，选择一个矩形区域，要求区域内全部是 `1`。求最大面积。

## 核心思路
`n, m <= 12`，可以直接枚举所有矩形。

先求二维前缀和 `sum`，表示矩形内 1 的数量。

对于一个矩形：

```latex
area = 矩形面积
cnt = 矩形内 1 的数量
```

如果 `cnt == area`，说明这个矩形全是 1，可以更新答案。

## 复杂度
+ 时间复杂度：`O(n^2 m^2)`。
+ 空间复杂度：`O(nm)`。

## 易错点
+ 输入每个格子是整数，不是字符串。
+ 题目要最大矩形面积，不要求输出矩形位置。

## 标准 C++ 代码
```cpp
#include <bits/stdc++.h>
using namespace std;

int sum[15][15];

int getSum(int x1, int y1, int x2, int y2) {
    return sum[x2][y2] - sum[x1 - 1][y2] - sum[x2][y1 - 1] + sum[x1 - 1][y1 - 1];
}

int main() {
    ios::sync_with_stdio(false);
    cin.tie(nullptr);

    int n, m;
    cin >> n >> m;

    for (int i = 1; i <= n; i++) {
        for (int j = 1; j <= m; j++) {
            int x;
            cin >> x;
            sum[i][j] = sum[i - 1][j] + sum[i][j - 1] - sum[i - 1][j - 1] + x;
        }
    }

    int ans = 0;

    for (int x1 = 1; x1 <= n; x1++) {
        for (int y1 = 1; y1 <= m; y1++) {
            for (int x2 = x1; x2 <= n; x2++) {
                for (int y2 = y1; y2 <= m; y2++) {
                    int area = (x2 - x1 + 1) * (y2 - y1 + 1);
                    int cnt = getSum(x1, y1, x2, y2);
                    if (cnt == area) {
                        ans = max(ans, area);
                    }
                }
            }
        }
    }

    cout << ans << '\n';
    return 0;
}
```

---

# 21. B4416 [GESP202509 四级] 最长连续段
+ 题目链接：<!-- 这是一个链接，标题为：https://www.luogu.com.cn/problem/B4416 -->
[https://www.luogu.com.cn/problem/B4416](https://www.luogu.com.cn/problem/B4416)
+ 分类：排序、去重、连续段

## 考察知识点
+ 排序。
+ 去重。
+ 最长连续整数序列。

## 前置知识点
+ 会用 `sort`。
+ 会用 `unique` 去重。

## 题意简述
给定数组，可以任意重排。问重排后，所有满足后一项等于前一项加 1 的子数组中，最长长度是多少。

## 核心思路
因为可以任意重排，所以只需要看数组中有哪些不同的数。

一个连续段形如：

```latex
x, x+1, x+2, ..., x+len-1
```

每个值最多用一次，因为连续段中相邻差必须是 1，重复数字不能放进同一个连续段。

所以答案就是：

> 数组去重后，最长的连续整数长度。
>

做法：

1. 排序；
2. 去重；
3. 扫描相邻元素，如果 `a[i] == a[i-1] + 1`，当前长度加 1；否则重新开始。

## 复杂度
+ 时间复杂度：`O(n log n)`。
+ 空间复杂度：`O(n)`。

## 易错点
+ 数组中可能有重复数字，重复不增加连续段长度。
+ 数字可能为负数。
+ `a[i] + 1` 可能涉及大数，使用 `long long` 更稳妥。

## 标准 C++ 代码
```cpp
#include <bits/stdc++.h>
using namespace std;

int main() {
    ios::sync_with_stdio(false);
    cin.tie(nullptr);

    int n;
    cin >> n;

    vector<long long> a(n);
    for (int i = 0; i < n; i++) cin >> a[i];

    sort(a.begin(), a.end());
    a.erase(unique(a.begin(), a.end()), a.end());

    int ans = 1;
    int len = 1;

    for (int i = 1; i < (int)a.size(); i++) {
        if (a[i] == a[i - 1] + 1) {
            len++;
        } else {
            len = 1;
        }
        ans = max(ans, len);
    }

    cout << ans << '\n';
    return 0;
}
```

---

# 22. B4452 [GESP202512 四级] 优先购买
+ 题目链接：<!-- 这是一个链接，标题为：https://www.luogu.com.cn/problem/B4452 -->
[https://www.luogu.com.cn/problem/B4452](https://www.luogu.com.cn/problem/B4452)
+ 分类：结构体排序、贪心模拟

## 考察知识点
+ 多关键字排序。
+ 贪心购买。
+ 字典序输出。

## 前置知识点
+ 会写结构体。
+ 会用 `sort` 排序字符串。

## 题意简述
有 `N` 个商品，预算为 `M`。商品有名字、价格、优先级。优先级数字越小越重要。购物时按：

1. 优先级高的先考虑；
2. 优先级相同，价格低的先考虑；
3. 还相同，名字字典序小的先考虑。

如果当前商品买得起就购买。最后按名字字典序输出买到的商品。

## 核心思路
先把商品按购买优先顺序排序：

```latex
V 小的在前；
V 相同，P 小的在前；
P 也相同，S 字典序小的在前。
```

然后从前到后扫描：

+ 如果预算足够，就买，预算减少；
+ 如果预算不足，就跳过，继续看后面的商品，因为后面可能更便宜。

最后把买到的名字排序输出。

## 复杂度
+ 时间复杂度：`O(n log n)`。
+ 空间复杂度：`O(n)`。

## 易错点
+ 不能遇到买不起的商品就直接 `break`，因为后面可能有更便宜的商品。
+ 最终输出顺序是商品名字典序，不是购买顺序。
+ 优先级数字越小，优先级越高。

## 标准 C++ 代码
```cpp
#include <bits/stdc++.h>
using namespace std;

struct Item {
    string name;
    int price;
    int value;
};

bool cmp(Item a, Item b) {
    if (a.value != b.value) return a.value < b.value;
    if (a.price != b.price) return a.price < b.price;
    return a.name < b.name;
}

int main() {
    ios::sync_with_stdio(false);
    cin.tie(nullptr);

    int m, n;
    cin >> m >> n;

    vector<Item> a(n);
    for (int i = 0; i < n; i++) {
        cin >> a[i].name >> a[i].price >> a[i].value;
    }

    sort(a.begin(), a.end(), cmp);

    vector<string> buy;

    for (int i = 0; i < n; i++) {
        if (m >= a[i].price) {
            m -= a[i].price;
            buy.push_back(a[i].name);
        }
    }

    sort(buy.begin(), buy.end());

    for (string s : buy) {
        cout << s << '\n';
    }

    return 0;
}
```

---

# 23. B4501 [GESP202603 四级] 山之谷
+ 题目链接：<!-- 这是一个链接，标题为：https://www.luogu.com.cn/problem/B4501 -->
[https://www.luogu.com.cn/problem/B4501](https://www.luogu.com.cn/problem/B4501)
+ 分类：二维数组、八方向枚举

## 考察知识点
+ 二维网格。
+ 八方向相邻。
+ 边界判断。

## 前置知识点
+ 会使用方向数组。
+ 会判断坐标是否越界。

## 题意简述
给定 `N × M` 网格，每个格子有海拔。如果一个格子的海拔不高于所有相邻格子的海拔，则称它为山谷。相邻包括上下左右和四个斜方向，最多 8 个方向。求山谷数量。

## 核心思路
枚举每个格子 `(i, j)`，检查它周围 8 个方向的格子。

如果存在一个相邻格子高度小于当前格子，那么当前格子不是山谷。

否则它就是山谷。

注意边界格子的相邻格子数量不足 8 个，只检查存在的格子。

## 复杂度
+ 时间复杂度：`O(NM)`，每个格子检查最多 8 个方向。
+ 空间复杂度：`O(NM)`。

## 易错点
+ 条件是“不高于”，即 `当前 <= 邻居`。
+ 如果邻居高度相等，仍然满足。
+ 要检查 8 个方向，不只是 4 个方向。

## 标准 C++ 代码
```cpp
#include <bits/stdc++.h>
using namespace std;

int h[105][105];
int dx[8] = {-1, -1, -1, 0, 0, 1, 1, 1};
int dy[8] = {-1, 0, 1, -1, 1, -1, 0, 1};

int main() {
    ios::sync_with_stdio(false);
    cin.tie(nullptr);

    int n, m;
    cin >> n >> m;

    for (int i = 1; i <= n; i++) {
        for (int j = 1; j <= m; j++) {
            cin >> h[i][j];
        }
    }

    int ans = 0;

    for (int i = 1; i <= n; i++) {
        for (int j = 1; j <= m; j++) {
            bool ok = true;

            for (int d = 0; d < 8; d++) {
                int x = i + dx[d];
                int y = j + dy[d];

                if (x < 1 || x > n || y < 1 || y > m) continue;

                if (h[i][j] > h[x][y]) {
                    ok = false;
                }
            }

            if (ok) ans++;
        }
    }

    cout << ans << '\n';
    return 0;
}
```

---

# 24. B3927 [GESP202312 四级] 小杨的字典
+ 题目链接：<!-- 这是一个链接，标题为：https://www.luogu.com.cn/problem/B3927 -->
[https://www.luogu.com.cn/problem/B3927](https://www.luogu.com.cn/problem/B3927)
+ 分类：字符串、map、文本替换

## 考察知识点
+ 字符串扫描。
+ 字典映射。
+ 分离单词和标点。

## 前置知识点
+ 会使用 `map<string, string>`。
+ 会判断字符是否为小写字母。

## 题意简述
给出一本字典，把 A 语言单词翻译成 B 语言单词。然后给出一段由小写单词和标点组成的文章。每个单词需要替换成它的翻译；如果字典中没有，就替换成 `UNK`。标点原样保留。

## 核心思路
扫描字符串 `S`。

+ 如果当前字符是小写字母，就连续读出一个完整单词。
+ 查字典：
    - 找到：输出翻译；
    - 找不到：输出 `UNK`。
+ 如果当前字符是标点，直接输出。

## 复杂度
+ 时间复杂度：`O(|S| log N)`。
+ 空间复杂度：`O(N)`。

## 易错点
+ 单词由连续小写字母组成。
+ 标点要原样输出，不能丢掉。
+ 未知单词输出大写 `UNK`。

## 标准 C++ 代码
```cpp
#include <bits/stdc++.h>
using namespace std;

bool isLowerLetter(char c) {
    return c >= 'a' && c <= 'z';
}

int main() {
    ios::sync_with_stdio(false);
    cin.tie(nullptr);

    int n;
    cin >> n;

    map<string, string> mp;

    for (int i = 0; i < n; i++) {
        string A, B;
        cin >> A >> B;
        mp[A] = B;
    }

    string s;
    cin >> s;

    string ans;

    int i = 0;
    while (i < (int)s.size()) {
        if (isLowerLetter(s[i])) {
            string word;
            while (i < (int)s.size() && isLowerLetter(s[i])) {
                word += s[i];
                i++;
            }

            if (mp.count(word))
                ans += mp[word];
            else
                ans += "UNK";
        } else {
            ans += s[i];
            i++;
        }
    }

    cout << ans << '\n';
    return 0;
}
```

---

# 25. B3958 [GESP202403 四级] 相似字符串
+ 题目链接：<!-- 这是一个链接，标题为：https://www.luogu.com.cn/problem/B3958 -->
[https://www.luogu.com.cn/problem/B3958](https://www.luogu.com.cn/problem/B3958)
+ 分类：字符串、双指针、编辑距离简化版

## 考察知识点
+ 字符串比较。
+ 插入、删除、修改一次。
+ 双指针判断。

## 前置知识点
+ 会计算字符串长度。
+ 理解一次编辑操作。

## 题意简述
两个字符串如果可以通过以下任意一种操作变成对方，就称为相似：

+ 删除一个字符；
+ 插入一个字符；
+ 修改一个字符。

两个完全相同的字符串也相似。给定多组字符串，判断是否相似。

## 核心思路
这题本质是判断两个字符串的编辑距离是否不超过 1。

分情况讨论。

### 情况 1：长度相同
只能通过“修改一个字符”或“不修改”完成。

统计不同位置数量 `diff`：

```latex
diff <= 1，则相似
否则不相似
```

### 情况 2：长度差为 1
较短字符串可以插入一个字符变成较长字符串，或者较长字符串删除一个字符变成较短字符串。

用双指针：

+ 指针 `i` 扫短串；
+ 指针 `j` 扫长串；
+ 如果字符相同，两个指针都走；
+ 如果不同，只能跳过长串一个字符，表示插入/删除了一次。

跳过次数不超过 1 就相似。

### 情况 3：长度差大于 1
一次操作不可能完成，直接不相似。

## 复杂度
+ 时间复杂度：`O(|A| + |B|)`。
+ 空间复杂度：`O(1)`。

## 易错点
+ 完全相同也要输出 `similar`。
+ 长度差为 1 时，不要直接比较对应位置，要允许错开一位。
+ 输出字符串是 `similar` 和 `not similar`。

## 标准 C++ 代码
```cpp
#include <bits/stdc++.h>
using namespace std;

bool sameLenSimilar(string a, string b) {
    int diff = 0;
    for (int i = 0; i < (int)a.size(); i++) {
        if (a[i] != b[i]) diff++;
    }
    return diff <= 1;
}

bool oneLenDiffSimilar(string shortS, string longS) {
    int i = 0;
    int j = 0;
    int skip = 0;

    while (i < (int)shortS.size() && j < (int)longS.size()) {
        if (shortS[i] == longS[j]) {
            i++;
            j++;
        } else {
            skip++;
            j++;
        }
    }

    return skip <= 1;
}

bool isSimilar(string a, string b) {
    int n = a.size();
    int m = b.size();

    if (n == m) return sameLenSimilar(a, b);

    if (abs(n - m) > 1) return false;

    if (n < m)
        return oneLenDiffSimilar(a, b);
    else
        return oneLenDiffSimilar(b, a);
}

int main() {
    ios::sync_with_stdio(false);
    cin.tie(nullptr);

    int T;
    cin >> T;

    while (T--) {
        string A, B;
        cin >> A >> B;

        if (isSimilar(A, B))
            cout << "similar\n";
        else
            cout << "not similar\n";
    }

    return 0;
}
```

---

## 三、四级能力总结
这些题目覆盖了 GESP 四级常见能力：

1. **排序能力**：能写多关键字排序，能把排序和贪心结合。
2. **字符串能力**：会扫描字符串、处理单词、做进制和编码转换。
3. **矩阵能力**：能熟练枚举二维网格、使用方向数组和前缀和。
4. **模拟能力**：能把题目规则一步一步翻译成程序。
5. **贪心意识**：能识别“最小可行”“优先级顺序”“局部最优”等典型模式。

建议学生做完每道题后，至少复盘三个问题：

+ 这题的输入规模允许什么复杂度？
+ 题目条件中哪个词决定了算法？例如“最多”“最少”“排序”“相邻”“至多一个”。
+ 如果样例能过但提交不对，最可能错在什么边界？

