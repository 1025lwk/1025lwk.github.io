---
title: "【GESP五级】高精度"
date: 2026-08-28 10:00:00
description: "本文讲解为什么要学高精度、大整数的存储方式、高精度加法等知识。"
categories:
  - "GESP 1~8编程题知识点大全"
  - "五级"
tags:
  - "C++"
  - "GESP"
top_img: "/images/banners/lesson-gesp-programming.jpg"
cover: "/images/covers/lesson-gesp-programming-p28.jpg"
permalink: "lesson/gesp-programming/p28/"
mathjax: true
---
> 基于实际代码，提炼高精度加法、减法、乘法、除法的核心原理，帮助教师通透理解再传授给学生。
>

---

## 一、为什么要学高精度——从算盘到程序
C++ 中最大的整数类型 `long long` 大约能存 19 位十进制数。如果要计算 100 位甚至 1000 位的两个整数相加，用普通变量就会“溢出”。  
**高精度计算**就是让我们用**数组**模拟小学竖式计算，摆脱位数限制。

**核心思想**：  

+ 把大整数每一位拆开，存到数组里  
+ 按竖式规则一位一位地计算  
+ 处理好进位和借位

---

## 二、大整数的存储方式——正着读、倒着存
观察四份代码，有两种常见存法：

### 1. 倒序存储（加法、减法、乘法）
**做法**：把字符串的低位（个位）存到数组下标小的地方。

```cpp
// s1 = "123", 则 a[0]=3, a[1]=2, a[2]=1
for (int i = s1.size() - 1; i >= 0; i--) a[cnt1++] = s1[i] - '0';
```

**好处**：当最高位产生进位或借位时，直接在数组末尾添加新元素，下标不会混乱。

**教学比喻**：就像把数字倒过来写，个位在最前面，这样进位时只需要往后补一位，就像排队时新来的一律站最后。

### 2. 正序存储（除法）
**做法**：把字符串的高位存到数组下标小的地方。

```cpp
// s = "123", 则 a[0]=1, a[1]=2, a[2]=3
for (int i = 0; i < s.size(); i++) a[cnt++] = s[i] - '0';
```

**原因**：除法从最高位开始试商，“从左往右”模拟竖式更自然。  
后面代码中会把商数组反转回来，再输出。

---

## 三、高精度加法 —— “个位对齐，满十进一”
### 代码逻辑拆解
```cpp
int add(int n)  // n 是两数较大的位数
{
    int t = 0;  // 进位
    for (int i = 0; i < n; i++) {
        t += a[i] + b[i];  // 当前位相加，带走进位
        c[i] = t % 10;     // 当前位结果
        t /= 10;           // 新的进位
    }
    if (t) c[n++] = t;  // 最高位还有进位，数组延长
    return n;           // 返回结果长度
}
```

**逐句解释**：

1. `t` 既充当“进位”，又是临时求和容器。  
2. 循环中每次 `t += a[i] + b[i]`，把上一位的进位和当前两位加起来。  
3. `c[i] = t % 10` 留下个位数字。  
4. `t /= 10` 算出新的进位（0 或 1）。  
5. 循环结束后，如果 `t` 非零，说明最高位又进了一位，例如 999+1，结果长度要加 1。

**对应竖式**：

```plain
  123
+  89
-----
1  (进位写在上面)
1112
```

**难点**：

+ 为什么 `t` 可以同时表示加法和与进位？画个图说明：`t` 就像一个“小盒子”，把上一位蹭过来的进位和本位的两个数字一起扔进去，然后拿出个位放结果，剩下的十位变成新进位。

#### 代码：
```cpp
#include <bits/stdc++.h>
#define x first
#define y second
#define int long long
using namespace std;
typedef pair<int, int> PII;

const int N = 1e6 + 10;

int a[N], b[N], c[N];
int T, n, m, k;

int add(int n)  // 按位加法操作
{
    int t = 0;
    for (int i = 0; i < n; i++) {
        t += a[i] + b[i];  // 进位
        c[i] = t % 10;
        t /= 10;
    }
    if (t) c[n++] = t;  // 最高位进位
    return n;
}

void solve() {
    string s1, s2;
    cin >> s1 >> s2;
    int cnt1 = 0, cnt2 = 0;
    for (int i = s1.size() - 1; i >= 0; i--) a[cnt1++] = s1[i] - '0';
    for (int i = s2.size() - 1; i >= 0; i--) b[cnt2++] = s2[i] - '0';
    int cnt = add(max(cnt1, cnt2));
    for (int i = cnt - 1; i >= 0; i--) cout << c[i];
    cout << '\n';
}

signed main() {
    ios::sync_with_stdio(false);
    cin.tie(nullptr), cout.tie(nullptr);
    solve();
    return 0;
}
```

---

## 四、高精度减法 —— “不够借一，负数打标”
### 代码逻辑拆解
减法比加法多三件事：① 判断结果符号；② 借位；③ 去掉前导零。

#### 1. 判断大小，确定符号
```cpp
bool check(int cnt1, int cnt2) {
    if (cnt2 > cnt1) return true;  // 位数多的大
    for (int i = cnt1 - 1; i >= 0; i--) {
        if (b[i] > a[i])
            return true;  // b 大
        else if (a[i] > b[i])
            return false;  // a 大
    }
    return false;  // 相等
}
```

从高位往下比，一旦发现不同就能判断。  
如果 `check` 返回 `true`（即 b > a），则输出负号，并交换 `a` 和 `b`，之后计算的就是 a - b（此时 a >= b）。

#### 2. 借位减法
```cpp
int sub(int n) {
    int t = 0;  // 借位
    for (int i = 0; i < n; i++) {
        int x = a[i] - b[i] - t;
        if (x < 0)
            x += 10, t = 1;
        else
            t = 0;
        c[i] = x;
    }
    // 去掉前导零
    while (!c[n - 1] && n > 1) n--;
    return n;
}
```

+ `t` 表示从上一位借来的 1。  
+ 计算 `x = a[i] - b[i] - t`，如果不够减，就向高位“借 1 当 10”，同时把借位 `t` 标记为 1。  
+ 注意循环后并没有像加法那样处理高位借位，因为此前已经保证 a >= b，不会有最终借空。

#### 3. 去前导零
`while(!c[n-1] && n > 1) n--;`  
例如 1000 - 999 = 001，需要把前面的 0 删掉直到剩一位。`n > 1` 保证结果至少留一个 0（当结果为 0 时）。

**对应竖式**：

```plain
  1002
-   98
-------
   904
（十位向百位借1）
```

**难点**：

+ 借位 `t` 的含义可以说成“标记一下，我欠前面一位 1，等会儿要还”。  
+ 前导零是程序计算出的额外零，就像作业本上的多余空格，要擦掉。

#### 代码：
```cpp
#include <bits/stdc++.h>
#define x first
#define y second
#define int long long
using namespace std;
typedef pair<int, int> PII;

const int N = 1e6 + 10;

int a[N], b[N], c[N];
int T, n, m, k;

bool check(int cnt1, int cnt2)  // 判断两个数的大小
{
    if (cnt2 > cnt1) return true;  // B大
    for (int i = cnt1 - 1; i >= 0; i--) {
        if (b[i] > a[i]) {  // B大
            return true;
        } else if (a[i] > b[i]) {  // A大
            return false;
        }
    }
    return false;  // 相等
}

int sub(int n)  // 按位减法操作
{
    int t = 0;
    for (int i = 0; i < n; i++) {
        int x = a[i] - b[i] - t;
        if (x < 0)
            x = x + 10, t = 1;
        else
            t = 0;
        c[i] = x;
    }
    if (t) c[n - 1]--;               // 最高位扣进位
    while (!c[n - 1] && n > 1) n--;  // 去掉前置0
    return n;
}

void solve() {
    string s1, s2;
    cin >> s1 >> s2;
    int cnt1 = 0, cnt2 = 0;
    for (int i = s1.size() - 1; i >= 0; i--) a[cnt1++] = s1[i] - '0';
    for (int i = s2.size() - 1; i >= 0; i--) b[cnt2++] = s2[i] - '0';
    if (check(cnt1, cnt2)) {  // 负数的情况
        cout << '-';
        for (int i = 0; i < max(cnt1, cnt2); i++) swap(a[i], b[i]);
    }
    int cnt = sub(max(cnt1, cnt2));
    for (int i = cnt - 1; i >= 0; i--) cout << c[i];
}

signed main() {
    ios::sync_with_stdio(false);
    cin.tie(nullptr), cout.tie(nullptr);
    solve();
    return 0;
}
```

---

## 五、高精度乘法 —— “高精乘低精，逐位乘完慢慢进位”
此处只讨论 **大整数 × 普通整数**（乘法代码中 `x` 为低精度）。

### 代码逻辑拆解
```cpp
int mul(int n) {
    int t = 0;
    for (int i = 0; i < n; i++) {
        t = t + a[i] * x;
        c[i] = t % 10;
        t /= 10;
    }
    while (t) {  // 处理剩余进位
        c[n++] = t % 10;
        t /= 10;
    }
    while (n > 1 && !c[n - 1]) n--;  // 去前导零
    return n;
}
```

**过程解释**：

1. 从个位开始，每一位 `a[i]` 乘以 `x`，加上低位的进位 `t`。  
2. 结果 `%10` 留在当前位，十位以上的部分 `t/=10` 变成新的进位。  
3. 所有位扫完后，如果 `t` 还大于 0，说明有多位进位，用 `while(t)` 逐位取出放到高位。  
4. 最后去前导零（例如乘 0 的情况）。

**对应竖式**：

```plain
   123
×    45
--------
   615   (123 × 5)
  492    (123 × 40，但程序是把 45 当成低精度一次乘，进位不断累加)
--------
  5535
```

（注：实际代码是乘一个 `int`，相当于直接乘 45，不是两个高精度相乘）

**理解诀窍**：

+ 可以把 `t` 想象成一个“存钱罐”，每位乘积的十位数都扔进去，然后倒到前一位去。

#### 代码：
```cpp
#include <bits/stdc++.h>
#define x first
#define y second
#define int long long
using namespace std;
typedef pair<int, int> PII;

const int N = 1e6 + 10;

int a[N], c[N];
int T, n, m, x;

int mul(int n) {
    int t = 0;
    for (int i = 0; i < n; i++) {  // 处理基础位
        t = t + a[i] * x;
        c[i] = t % 10;
        t /= 10;
    }
    while (t) {  // 处理高位
        c[n++] = t % 10;
        t /= 10;
    }
    while (n > 1 && !c[n - 1]) n--;  // 去掉前置0
    return n;
}

void solve() {
    string s;
    cin >> s >> x;
    int cnt = 0;
    for (int i = s.size() - 1; i >= 0; i--) a[cnt++] = s[i] - '0';
    int len = mul(cnt);
    for (int i = len - 1; i >= 0; i--) cout << c[i];
}

signed main() {
    ios::sync_with_stdio(false);
    cin.tie(nullptr), cout.tie(nullptr);
    solve();
    return 0;
}
```

---

## 六、高精度除法 —— “正着除，余数滚动，最后反一下”
### 代码逻辑拆解
除法是唯一**正序存储**被除数的代码。

```cpp
int div(int n) {
    for (int i = 0; i < n; i++) {
        r = r * 10 + a[i];  // 余数+下一位
        c[i] = r / x;       // 商的一位
        r %= x;             // 新的余数
    }
    for (int i = 0; i < n / 2; i++) swap(c[i], c[n - i - 1]);  // 反转
    while (n > 1 && !c[n - 1]) n--;                            // 去前导零
    return n;
}
```

**过程解释**：

1. `r` 是当前余数（初始为 0）。每次循环：  
    - 把余数扩大 10 倍并加上当前位数字，相当于把新的数字“拉下来”。  
    - 计算商 `c[i] = r / x`。  
    - 余数更新为 `r %= x`。
2. 这样计算出的商是从高位到低位依次得到的（因为正序存 a，i=0 是最高位），而 c 也是高位在低地址。但输出时我们习惯从高位打印，而数组通常从 0 开始输出……不对，代码在计算完毕后做了一个**反转**。为什么？  
    - 因为后面输出 `for(int i = len-1; i >= 0; i--)` 倒着输出 c，而商的正常顺序是高位在前。商数组 c 里 c[0] 是最高位，c[n-1] 是最低位。如果直接输出而不反转，倒着输出会先输出最低位。  
    - 实际上代码先做了反转，把 c 变成低位在前的高精度表示（类似加法），然后统一用倒序输出。这是一种巧妙对齐，便于和其它高精度运算写法一致。
3. 最后去除前导零，输出商和余数 `r`。

**对应竖式**：

```plain
    123 ÷ 5 = ?
    5 ) 1 2 3
         0
       ----
         1 2   (余1，拉下2)
           2   (12÷5=2)
           1 0
           ---
            1 3 (余1，拉下3)
             2 (13÷5=2)
           ---
             3 (余数)
```

**理解要点**：

+ “拉下一位”用 `r = r*10 + a[i]` 模拟得非常形象。  
+ 商的反转是代码技巧，可以暂时不让孩子深究，只需理解“程序最后把答案翻个个儿再输出”即可。

#### 代码：
```cpp
#include <bits/stdc++.h>
#define x first
#define y second
#define int long long
using namespace std;
typedef pair<int, int> PII;

const int N = 1e6 + 10;

int a[N], c[N];
int T, n, r, x;

int div(int n) {
    for (int i = 0; i < n; i++) {
        r = r * 10 + a[i];  // 余数*10+当前这一位
        c[i] = r / x;
        r %= x;
    }
    for (int i = 0; i < n / 2; i++) swap(c[i], c[n - i - 1]);  // 交换高低位
    while (n > 1 && !c[n - 1]) n--;                            // 去掉前置0
    return n;
}

void solve() {
    string s;
    cin >> s >> x;
    int cnt = 0;
    for (int i = 0; i < s.size(); i++) a[cnt++] = s[i] - '0';
    int len = div(cnt);
    for (int i = len - 1; i >= 0; i--) cout << c[i];  // 输出除数
    cout << '\n' << r;                                // 输出余数
}

signed main() {
    ios::sync_with_stdio(false);
    cin.tie(nullptr), cout.tie(nullptr);
    solve();
    return 0;
}
```

---

## 七、四个代码共通的细节与“坑”
| 细节 | 作用 | 与加减乘除的关联 |
| --- | --- | --- |
| <strong>进位/借位变量</strong>`t` | 充当状态传递者 | 加法、乘法用进位；减法用借位 |
| <strong>去前导零</strong>`while(n>1 && !c[n-1]) n--` | 防止输出 001 这样的数 | 减法、乘法、除法都用，加法不一定（结果可能比原来多一位，但不会产生多余的0） |
| **结果长度 **`n`** 的动态计算** | 控制输出范围 | 所有运算都返回最终长度 |
| <strong>数字字符转换</strong>`s[i]-'0'` | 把字符 '0'~'9' 变成整数 | 所有输入环节 |
| <strong>倒序输出</strong>`for(i=len-1; i>=0; i--)` | 还原人类书写高位在左的习惯 | 减法、加法、乘法都用；除法因为内部做了反转也可复用 |


**常见错误**：

1. 忘记去掉前导零 → 输出 000123。  
2. 加法最高位进位没判断 → 丢掉最后一位。  
3. 减法忘记比较大小 → 程序崩溃或结果未定义。  
4. 除法忘记保留余数 → 只输出商不完整。  
5. 数组访问越界 → 开数组时宁大勿小（如 `N=1e6+10`）。

---

## 八、总结
高精度运算的本质是**把计算机不擅长的“超长整数运算”转化成它擅长的“数组循环和简单算术”**。四份代码虽然各有差异，但都遵循同一个道理：**用竖式思维写程序，处理好进位/借位，再整理结果的长度和前导零**。

---

