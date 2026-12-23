---
title: "【GESP五级】约数"
date: 2026-09-01 10:00:00
description: "本文讲解gcd、lcm（最大公约数、最小公倍数）、📝 GESP五级 约数（GCD/LCM）真题…。"
categories:
  - "GESP 1~8编程题知识点大全"
  - "五级"
tags:
  - "C++"
  - "GESP"
top_img: "/images/banners/lesson-gesp-programming.jpg"
cover: "/images/covers/lesson-gesp-programming-p24.jpg"
permalink: "lesson/gesp-programming/p24/"
mathjax: true
---
> 讲解GESP五级里面约数部分。包含最大公约数（gcd）和最小公倍数（lcm）两大板块；
>

---

## 一、gcd、lcm（最大公约数、最小公倍数）
### 1、基本概念
+ **最大公约数 (GCD)**：能同时整除给定若干个整数的最大正整数。记作$  \gcd(a_1, a_2, \dots, a_n) $。
+ **最小公倍数 (LCM)**：能同时被给定若干个整数整除的最小正整数。记作$  \operatorname{lcm}(a_1, a_2, \dots, a_n) $。

> 通常讨论正整数，对于负数可取其绝对值处理。
>

### 2、最大公约数 (GCD)
#### 性质
+ $ \gcd(a, b) = \gcd(b, a) $（交换律）
+ $ \gcd(a, b) = \gcd(a, a \pm b) $（更相减损）
+ $ \gcd(a, b) = \gcd(a \bmod b, b) $（欧几里得）
+ $ \gcd(a, 0) = |a| $
+ $ \gcd(a, b) \times \operatorname{lcm}(a, b) = |a \times b| $

#### 计算方法
**① 欧几里得算法（辗转相除法）** – 最常用  
原理：$ \gcd(a, b) = \gcd(b, a \bmod b) $，直到余数为 0。

```cpp
int gcd(int a, int b) {
    return b == 0 ? a : gcd(b, a % b);
}
// 迭代版本
int gcd(int a, int b) {
    while (b) {
        int t = a % b;
        a = b;
        b = t;
    }
    return a;
}
```

**② 更相减损术**  
原理：$ \gcd(a, b) = \gcd(a-b, b) $（a > b），效率低，一般不用于大数。

**③ 内置函数**（C++17 起）  

```cpp
#include <numeric>
int g = std::gcd(a, b);  // C++17
```

#### 时间复杂度
欧几里得算法复杂度为$  O(\log \min(a, b)) $，非常快。

### 3、最小公倍数 (LCM)
#### 公式
$ \operatorname{lcm}(a, b) = \frac{|a \times b|}{\gcd(a, b)}
 $

#### 代码实现（注意溢出）
```cpp
int lcm(int a, int b) {
    return a / gcd(a, b) * b;  // 先除后乘，防止溢出
}
```

#### 性质
+ $ \operatorname{lcm}(a, b) \times \gcd(a, b) = a \times b $
+ $ \operatorname{lcm}(a, b, c) = \operatorname{lcm}(\operatorname{lcm}(a, b), c) $

### 4、多个数的 GCD 与 LCM
#### 序列 GCD
利用结合律：$ \gcd(a, b, c) = \gcd(\gcd(a, b), c) $。

**累加变量初始化**：必须为 **0**，因为$  \gcd(0, x) = x $。

```cpp
int g = 0;
for (int i = 0; i < n; ++i) {
    g = gcd(g, a[i]);
}
// g 即为整个序列的 GCD
```

#### 序列 LCM
同样利用结合律：$ \operatorname{lcm}(a, b, c) = \operatorname{lcm}(\operatorname{lcm}(a, b), c) $。

**累加变量初始化**：必须为 **1**，因为$  \operatorname{lcm}(1, x) = x $。

```cpp
int l = 1;
for (int i = 0; i < n; ++i) {
    l = lcm(l, a[i]);  // 注意 lcm 内部防溢出
}
```

> ⚠️ 序列 LCM 很容易**溢出**（可能超过 64 位整数范围），需要根据题目数据范围考虑使用大整数或提前判断。
>

### 5、常见题型与技巧
| 题型 | 关键点 |
| --- | --- |
| 求两数 GCD/LCM | 直接用欧几里得 + 公式 |
| 求序列 GCD | 初始化为 0，迭代 |
| 求序列 LCM | 初始化为 1，注意溢出，可边乘边除 |
| 分数约分 | 分子分母同除以它们的 GCD |
| 判断两数互质 | $ \gcd(a, b) = 1 $ |
| 最大公因数与最小公倍数的关系 | 利用公式$ a \times b = \gcd \times \operatorname{lcm} $ |


### 练习 1：<!-- 这是一个链接，标题为：https://www.luogu.com.cn/problem/U672565 -->
[https://www.luogu.com.cn/problem/U672565](https://www.luogu.com.cn/problem/U672565)
```cpp

```

### 练习 2：<!-- 这是一个链接，标题为：https://www.luogu.com.cn/problem/U672442 -->
[https://www.luogu.com.cn/problem/U672442](https://www.luogu.com.cn/problem/U672442)
```cpp

```

### 练习 3：<!-- 这是一个链接，标题为：https://www.luogu.com.cn/problem/U672567 -->
[https://www.luogu.com.cn/problem/U672567](https://www.luogu.com.cn/problem/U672567)
```cpp

```

---

## 📝 GESP五级 约数（GCD/LCM）真题汇总
> 根据GESP五级考纲和历年真题，我整理了与“最大公约数（GCD）和最小公倍数（LCM）”相关的真题。这些题目主要考察**辗转相除法（欧几里得算法）**、**LCM与GCD的转化关系**以及**数论性质的综合应用**。
>

| 序号 | 题目名称 | 洛谷题号 | 考试时间 | 核心考点 | 建议难度 |
| :---: | :--- | :---: | :--- | :--- | :---: |
| 1 | 小杨的锻炼 | <!-- 这是一个链接，标题为：B3941 -->
[B3941](https://www.luogu.com.cn/problem/B3941) | 样题 | 最小公倍数（LCM）、辗转相除法 | ★★☆☆☆ |
| 2 | 最大公因数 | <!-- 这是一个链接，标题为：P13014 -->
[P13014](https://www.luogu.com.cn/problem/P13014) | 2025.06 | 最大公约数（GCD）、数论性质优化 | ★★★☆☆ |
| 3 | 数字选取 | <!-- 这是一个链接，标题为：P14073 -->
[P14073](https://www.luogu.com.cn/problem/P14073) | 2025.09 | 互质概念、最大公约数为1的判定、贪心思想 | ★★☆☆☆ |
| 4 | 原根判断 | <!-- 这是一个链接，标题为：P11961 -->
[P11961](https://www.luogu.com.cn/problem/P11961) | 2025.03 | 最大公约数、快速幂、原根概念（可能超纲） | ★★★★☆ |
| 5 | 小杨的幸运数字 | <!-- 这是一个链接，标题为：P10720 -->
[P10720](https://www.luogu.com.cn/problem/P10720) | 2024.06 | 分解质因数、质因子种类计数（与GCD/LCM间接相关） | ★★☆☆☆ |
| 6 | 挑战怪物 | <!-- 这是一个链接，标题为：B4050 -->
[B4050](https://www.luogu.com.cn/problem/B4050) | 2024.09 | 质数判定、模拟、贪心策略（与GCD/LCM间接相关） | ★★☆☆☆ |


> **说明**：
>
> + **核心考点**：GESP五级考纲明确要求掌握**最大公约数（GCD）**和**最小公倍数（LCM）**，以及**辗转相除法（欧几里得算法）**。真题中经常考察 `lcm(a, b) = a / gcd(a, b) * b` 这一关键转化关系。
> + **题目筛选**：上表聚焦于直接考察GCD/LCM或在其解法中起关键作用的真题。像“因数分解”这类虽属数论但核心考点不同的题目未列入。
> + **难度标注**：“建议难度”为综合评估，仅供参考。其中“原根判断”涉及部分超纲知识点，教学时可根据学生能力酌情处理。
>

---

### 💡 教学建议与备考要点
+ **算法模板**：务必让学生熟练掌握**辗转相除法**的递归和非递归写法，以及 `lcm(a, b) = a / gcd(a, b) * b` 公式（先除后乘避免溢出）。
+ **常见题型**：
    - **GCD/LCM直接应用**：如“小杨的锻炼”（求多个数的最小公倍数）。
    - **数论性质优化**：如“最大公因数”利用 `gcd(x, y) = gcd(x, y-x)` 性质将 `gcd(a_1+i, ..., a_n+i)` 转化为 `gcd(a_1+i, C)`，大幅降低复杂度。
    - **互质概念**：如“数字选取”考察互质的定义（最大公约数为1）。
+ **注意事项**：
    - **非C++17标准**：GESP考试使用C++11标准，因此无法使用C++17才引入的 `std::gcd` 和 `std::lcm` 函数，需要掌握手动实现方法。
    - **最大公约数的性质**：熟悉 `gcd(x, y) = gcd(x, y-x)` 等性质，对优化程序效率至关重要。

### 🔗 配套资源
+ **在线练习**：以上真题均可在洛谷（luogu.com.cn）上找到，可直接搜索题号进行练习。
+ **洛谷官方GESP五级题单**：<!-- 这是一个链接，标题为：CCF GESP C++ 五级上机题 -->
[CCF GESP C++ 五级上机题](https://www.luogu.com.cn/training/555)，包含所有GESP五级上机真题。
+ **客观题演练**：可前往 <!-- 这是一个链接，标题为：洛谷有题 (ti.luogu.com.cn) -->
[洛谷有题 (ti.luogu.com.cn)](https://ti.luogu.com.cn) 查找对应的客观题，进行综合练习。

