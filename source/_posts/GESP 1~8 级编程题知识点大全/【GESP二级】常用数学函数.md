---
title: "【GESP二级】常用数学函数"
date: 2026-09-21 10:00:00
description: "本文讲解常用数学函数概览、各函数详解与代码示例。"
categories:
  - "GESP 1~8编程题知识点大全"
  - "二级"
tags:
  - "C++"
  - "GESP"
top_img: "/images/banners/lesson-gesp-programming.jpg"
cover: "/images/covers/lesson-gesp-programming-p04.jpg"
permalink: "lesson/gesp-programming/p04/"
mathjax: true
---
> **考试定位**：常用数学函数是 GESP 二级编程题中的**基础且实用的考点**。它不会单独出大题，但在编程题的算术运算、数据处理、结果格式化等环节中**频繁涉及**。掌握 `sqrt`、`abs`、`pow`、`ceil`、`floor`、`round` 等函数的用法和头文件，能够正确进行开方、取绝对值、幂运算、取整等操作，是编写正确高效代码的必备技能。在 GESP 二级真题中，这些函数常在选择题、判断题或编程小任务中考查，属于必须熟练运用的基础工具。
>

## 一、常用数学函数概览
所有这些函数都定义在头文件 `<cmath>` 中（C++风格），少数兼容 C 的 `<math.h>`。使用前务必包含相应的头文件。

| 函数 | 功能 | 原型（常用重载） | 返回值类型 |
| :--- | :--- | :--- | :--- |
| `abs(x)` | 求整数 x 的绝对值 | `int abs(int x)` | `int` |
| `fabs(x)` | 求浮点数 x 的绝对值 | `double fabs(double x)` | `double` |
| `sqrt(x)` | 求 x 的算术平方根（x ≥ 0） | `double sqrt(double x)` | `double` |
| `pow(x, y)` | 计算 x 的 y 次幂 | `double pow(double x, double y)` | `double` |
| `ceil(x)` | 向上取整（不小于 x 的最小整数） | `double ceil(double x)` | `double` |
| `floor(x)` | 向下取整（不大于 x 的最大整数） | `double floor(double x)` | `double` |
| `round(x)` | 四舍五入取整（C++11 起） | `double round(double x)` | `double` |
| `log(x)` | 求以 e 为底的自然对数 | `double log(double x)` | `double` |
| `log10(x)` | 求以 10 为底的常用对数 | `double log10(double x)` | `double` |


<strong>⏳</strong><strong>高频考点</strong>：

+ `sqrt` 参数不能为负数，否则出错。
+ `abs` 用于整数，浮点数绝对值用 `fabs`。
+ `pow` 返回值是 `double`，若要整数幂且结果在整型范围，可自行编写快速幂或注意转换。
+ `ceil` 和 `floor` 返回值是 `double`，需 `cout` 时可能输出 `2.0` 等形式，若要整数显示可强制转换为 `int`。

---

## 二、各函数详解与代码示例
### 2.1 绝对值函数 `abs` / `fabs`
```cpp
#include <cmath>
int a = -5;
cout << abs(a);  // 输出 5

double b = -3.14;
cout << fabs(b);  // 输出 3.14
```

<strong>⚠️</strong><strong>易错点</strong>：在 `<cstdlib>` 中也有 `abs`，但只对 `int` 有效。浮点数绝对值必须用 `fabs`，否则会截断小数。

### 2.2 平方根函数 `sqrt`
```cpp
double x = 16;
double res = sqrt(x);  // res = 4.0
```

**应用**：判断完全平方数：`int root = sqrt(n); if(root * root == n) ...` 注意浮点误差，可以 `round(sqrt(n))` 再比较。

### 2.3 幂函数 `pow`
```cpp
double result = pow(2.0, 3.0);  // 8.0
```

<strong>⚠️</strong><strong>易错点</strong>：

+ 参数和返回值都是 `double`，若要计算整数次幂且结果在 `int` 范围内，可以直接循环或快速幂。
+ 别混淆 `pow` 和 `sqrt`：`pow(x, 0.5)` 也可开平方，但不如 `sqrt` 语义清晰。

### 2.4 取整函数 `ceil` / `floor` / `round`
```cpp
double x = 3.14;
cout << ceil(x);   // 4
cout << floor(x);  // 3
cout << round(x);  // 3 (因为 3.14 < 3.5)

double y = -3.14;
cout << ceil(y);   // -3 (向上取整，注意是向正无穷方向)
cout << floor(y);  // -4
```

**应用**：将小数向上取整得到需要的个数，如分页计算：总页数 = `ceil(总数 / 每页条数)`。

<strong>⚠️</strong><strong>易错点</strong>：`ceil` 和 `floor` 的命名容易混淆：`ceil` 是天花板（向上），`floor` 是地板（向下）。负数时要小心：“向上取整”是指数值增大的方向，所以 `ceil(-3.14) = -3`。

### 2.5 随机数函数（补充）
GESP 二级有时会涉及简单随机数的生成，但通常使用 `rand()`（`<cstdlib>`）。但二级可能更侧重数学计算，随机数作为了解。

```cpp
#include <cstdlib>
#include <ctime>
srand(time(0));        // 设置随机种子
int r = rand() % 100;  // 生成 0~99 的随机整数
```

---

## 三、真题练习
### 3.1 主要练习平台
| 资源 | 链接/编号 |
| :--- | :--- |
| **CCF GESP 官网** | `https://gesp.ccf.org.cn/` |
| **洛谷 GESP 真题题库** | `https://www.luogu.com.cn/problem/list?tag=GESP` |
| **洛谷 GESP 二级真题标签** | `https://www.luogu.com.cn/problem/list?tag=GESP&difficulty=2` |
| **牛客网 GESP 真题** | `https://ac.nowcoder.com/acm/skill/detail/gesp` |


### 3.2 典型真题示例
#### 📌 选择题 / 判断题（常见考法）
> **GESP 202306 二级 选择题**（示例）  
考察：`sqrt(16)` 的返回值类型是 `double`。  
答案：正确。需要掌握各数学函数的返回值。  
练习链接：洛谷 GESP 二级真题训练（搜索 GESP202306）
>

> **GESP 202312 二级 判断题**  
考察：`abs(-3.5)` 的结果是 3.5。  
答案：错误。`abs` 只适用于整数，浮点数绝对值应使用 `fabs`。  
练习链接：洛谷 GESP 二级真题训练（搜索 GESP202312）
>

#### 📌 编程题中的数学函数
> **GESP 二级编程真题（示例）**：输入一个浮点数，分别输出它的整数部分、小数部分（保留 2 位）、向上取整和向下取整的值。  
考察点：使用 `floor`、`ceil` 以及 `fmod` 或减法提取小数。需要包含 `<cmath>`。  
练习链接：洛谷 GESP 二级真题训练
>

> **GESP 二级编程真题（示例）**：判断一个正整数是否是另一个正整数的平方。如果是，输出平方根（整数形式）；否则输出 `No`。  
考察点：`sqrt` 结合 `int` 和完全平方判断。  
练习链接：洛谷 GESP 二级真题训练
>

> **GESP 二级模拟题**：计算两点间的距离（二维坐标 `(x1,y1)` 和 `(x2,y2)`）。  
考察点：`sqrt(pow(x1-x2, 2) + pow(y1-y2, 2))` 注意数据类型。  
练习链接：洛谷 GESP 二级练习
>

### 3.3 知识点分类真题索引
| 知识点 | 典型真题来源 | 核心考察点 |
| :--- | :--- | :--- |
| 绝对值函数 | GESP 202312 判断题 | `abs` 与 `fabs` 的区别，参数类型 |
| 平方根函数 | GESP 202306 选择题 | 返回值类型，完全平方判断 |
| 幂函数 | GESP 模拟题 | `pow` 的返回值，整型溢出风险 |
| 取整函数 | GESP 编程真题 | `ceil`、`floor`、`round` 的功能，负数取整 |
| 综合应用 | GESP 编程题（两点距离） | 多个数学函数组合，头文件 `<cmath>` |


### 3.4 更多备考资源
+ **OI-Wiki**（`oi-wiki.org`）：C++ 常用数学函数专题，可查阅详细参数和注意事项。
+ **《CCF中学生计算机程序设计》入门篇**：覆盖 GESP 二级所需的基础语法和常用函数。
+ **洛谷题单“GESP二级常考数学函数”**：可在洛谷搜索相应标签，找到相关练习。
+ **GESP 官网模拟试题**：`https://gesp.ccf.org.cn/` 提供模拟环境。



> **备考建议**：在 GESP 二级中，数学函数的考查点非常明确，重点做到：
>
> 1. **记准函数名和所在头文件**：`<cmath>`（或 `<math.h>`），尤其是 `abs` 和 `fabs` 的区分。
> 2. **注意返回值类型**：绝大多数函数返回 `double`，与整型变量一起用时要考虑隐式转换或强制转换。
> 3. **整数幂运算建议自己写循环**，避免 `pow` 带来的浮点误差。
> 4. **取整函数要透彻理解**：`ceil` 天花板，`floor` 地板，负数方向的改变。
> 5. **在洛谷上完成 GESP 二级真题**，重点关注 2023 年以来的题目，分析其中数学函数的考查形式，确保能熟练运用这些函数解决问题。
>

---

