---
title: "【GESP四级】STL库的简单应用"
date: 2026-09-13 10:00:00
description: "本文讲解vector（动态数组）、string（字符串）、set（集合）等知识。"
categories:
  - "GESP 1~8编程题知识点大全"
  - "四级"
tags:
  - "C++"
  - "GESP"
top_img: "/images/banners/lesson-gesp-programming.jpg"
cover: "/images/covers/lesson-gesp-programming-p12.jpg"
permalink: "lesson/gesp-programming/p12/"
mathjax: true
---
> 专为 GESP 四级备考设计，围绕 STL 库工具的使用，从基础用法到真题实战，帮助学生掌握这一必考知识点。
>

---

## 一、vector（动态数组）
> 首先 vector 是一个非常好用的东西，他俗名也叫【变长数组】，那就是说，它是一种空间可以灵活变通的类似于数组的一种数据结构。下面就来介绍几种 vector 的常见用法：
>

+ 定义

```cpp
// 一维
vector<int> c;         // vector<类型名> 变量名;
vector<int> c(n + 1);  // 固定长度
// 二维
vector<int> c[N];                                  // vector<类型名> 数组;
vector<vector<int>> c;                             // vector<vector<类型名>> 变量名;
vector<vector<int>> c(n + 1, vector<int>(m + 1));  // 二维n*m固定长度
```

+ 基础用法

```cpp
vector<int> c;                      // 以容器变量为c举例
c.size()                            // c容器的长度
    c.push_back(x);                 // 从vector后面存进去元素x
c.pop_back(x);                      // 从vector后面弹出元素x
c.back();                           // 取出容器最后的元素
for (int i = 0; i < c.size(); i++)  // 遍历c中所有元素
    for (auto t : c)                // 遍历vector内所有元素赋值到t里
        for (auto [x, y] : c)       // 二维遍历
                                    // 注意：c++11以上才支持auto
```

+ **因为 vector 可以访问最后的元素 + push进最后的位置 + 弹出最后面的元素，有时候可以利用这一特性用 vector 模拟栈；**

---

## 二、string（字符串）
> string 就是字符串，string s 也相当于char s[N]，但是里面有很多关于字符串操作的函数，所以比字符数组好用很多。下面就来介绍几种 string 的常见用法：
>

+ 定义

```cpp
// 一维
string s;  // string 变量名;
// 二维
string s[N];  // string 数组;
```

+ 基础用法

```cpp
string s;         // 以变量名为s举例
cin >> s;         // 输入，遇到空格结束
getline(cin, s);  // 输入一整行

s.size()             // 求字符串长度
    s = ' ' + s;     // 下标整体往后移
string s = s1 + s2;  // 字符串相加

reverse(s.begin(), s.end());        // 翻转字符串
s.substr(i, len);                   // substr是取出子串，用法s.substr(开头下标,子串长度)
s.erase(i, len);                    // erase是删除子串，用法s.erase(开头下标,子串长度)
s.insert(i, "???");                 // insert是插入子串，用法s.insert(开头下标,子串)
s1.find(s2) != string::npos;        // 在字符串s1里找字符串s2
for (int i = 0; i < s.size(); i++)  // 遍历字符串
```

---

## 三、set（集合）
> set 是一种集合的容器，用于存储唯一的元素集合，并且也会根据键（key）自动排序。它基于二叉搜索树的数据结构实现，并且内部使用红黑树来维护顺序和唯一性。以下是 set 容器的一些常见用法示例：
>

+ 定义

```cpp
set<int> st;  // 普通集合
set<string> st;
multiset<int> stt;  // 多重集合
```

+ 基础用法

```cpp
st.insert(10)                // 插入一个元素
    st.erase(10)             // 删除一个元素
    auto it = st.find(10)    // 查找一个元素
              stt.count(10)  // 统计元素的个数（仅限于multset）
              st.size()      // 集合大小
```

---

## 四、map（映射、哈希表）
> map 是一个很好用的东西，它是基于红黑树实现的，可以作为哈希表使用，增删查改的复杂度都是$  O(logn) $。下面就来介绍几种 map 的常见用法：
>

+ 定义

```cpp
map<int, int> mp;                // map<原类型，映射类型> 变量名;
map<string, char> mp;            // 例：mp["nb"]='6';
map<pair<int, int>, string> mp;  // 例：mp[{1,1}]="1025_xp";
```

+ 基础用法

```cpp
map<int, int> mp;                                     // 以mp为变量名举例
for (auto t : mp) cout << t.x << ' ' << t.y << '\n';  // 遍历map，x和y分别代表两维
mp[i]++;
mp[i] = x;
mp[a[i]]--;                      // 直接赋值和加减记录
map<string, vector<string>> mp;  // 进阶用法，map嵌套vector
mp["666"].push_back("nb");
```

---

## 五、stack （栈）
stack是一个比较简单易用的数据结构，其最大的特性就是先进后出。就好比一个桶，先放进出的数据就在底部，如果想要取出就先要把上面的数据取出。以下是 stack 容器的一些常见用法示例：

+ 定义

```cpp
stack<int> stk;
stack<string> stk;
stack<Node> stk;  // Node是结构体
```

+ 用法

```cpp
stk.empty()     // 堆栈为空则返回真
    stk.pop()   // 移除栈顶元素
    stk.push()  // 在栈顶增加元素
    stk.size()  // 返回栈中元素数目
    stk.top()   // 返回栈顶元素
```

+ vector 模拟栈

```cpp
vector<int> stk;
stk.pop_back()       // 移除栈顶元素
    stk.push_back()  // 在栈顶增加元素
    stk.size()       // 返回栈中元素数目
    stk.back()       // 返回栈顶元素
```

---

## 六、queue（队列）、priority_queue（优先队列）
> 队列（queue）是一种线性数据结构，其特点是数据的插入和删除操作分别在不同的两端进行：插入操作在队列的尾部，删除操作在队列的头部。因此，队列遵循先进先出（FIFO, First In First Out）的原则，即最早进入队列的元素最先被处理。
>

> 而 优先队列（priority_queue） 是队列的一直优化，它是基于堆实现的，使得取出队列里最大最值元素优化到 $ O(log(n)) $级别的复杂度。
>

以下是 queue、priority_queue 容器的一些常见用法示例：

+ 定义

```cpp
queue<int> q;
queue<string> q;
queue<Node> q;  // Node是结构体

priority_queue<int> q;                             // 优先队列（大根堆）
priority_queue<int, vector<int>, greater<int>> q;  // 优先队列（小根堆）
```

+ 用法1（queue）

```cpp
q.push(6);  // 入队
q.pop();    // 出队
q.back();   // 取队尾
q.front();  // 取队头
q.empty();  // 判空，返回bool值
q.size();   // 查询队列元素个数
```

+ 用法2（priority_queue）

```cpp
q.empty()      // 如果优先队列为空，则返回真
    q.pop()    // 删除第一个元素
    q.push(6)  // 加入一个元素
    q.size()   // 返回优先队列中拥有的元素的个数
    q.top()    // 返回优先队列中有最高优先级的元素
```

+ 重载权值排序用法：

```cpp
struct cmp {
    bool operator()(int x, int y) {
        return x > y;  // 小的优先级高（小根用>,大根用<）
    }
};
priority_queue<int, vector<int>, cmp> q;
```

**之后的拓扑排序要用到队列、最短路 dijkstra 堆优化需要用到优先队列。**

---

## 作业 1：<!-- 这是一个链接，标题为：https://www.luogu.com.cn/problem/P11227 -->
[https://www.luogu.com.cn/problem/P11227](https://www.luogu.com.cn/problem/P11227)
小 P 从同学小 Q 那儿借来一副 _n_ 张牌的扑克牌。

本题中我们不考虑大小王，此时每张牌具有两个属性：花色和点数。花色共有 4 种：方片、草花、红桃和黑桃。点数共有 13 种，从小到大分别为 A23456789TJQK。注意：点数 10 在本题中记为 T。

我们称一副扑克牌是**完整**的，当且仅当对于每一种花色和每一种点数，都**恰好**有一张牌具有对应的花色和点数。由此，一副完整的扑克牌恰好有 4×13=52 张牌。以下图片展示了一副完整的扑克牌里所有的 52 张牌。

小 P 借来的牌可能不是完整的，为此小 P 准备再向同学小 S 借若干张牌。可以认为小 S 每种牌都有无限张，因此小 P 可以任意选择借来的牌。小 P 想知道他至少得向小 S 借多少张牌，才能让从小 S 和小 Q 借来的牌中，可以选出 52 张牌构成一副完整的扑克牌。

为了方便你的输入，我们使用字符 D 代表方片，字符 C 代表草花，字符 H 代表红桃，字符 S 代表黑桃，这样每张牌可以通过一个长度为 2 的字符串表示，其中第一个字符表示这张牌的花色，第二个字符表示这张牌的点数，例如 CA 表示草花 A，ST 表示黑桃 T（黑桃 10）。

### 输入格式
输入的第一行包含一个整数 _n_ 表示牌数。

接下来 _n_ 行：

每行包含一个长度为 2 的字符串描述一张牌，其中第一个字符描述其花色，第二个字符描述其点数。

### 输出格式
输出一行一个整数，表示最少还需要向小 S 借几张牌才能凑成一副完整的扑克牌。

### 输入输出样例
<strong>输入</strong>

```cpp
1 SA
```

**输出**

```cpp
51
```

<strong>输入</strong>

```cpp
4 DQ H3 DQ DT
```

**输出**

```cpp
49
```

### 说明/提示
**【样例 1 解释】**

这一副牌中包含一张黑桃 A，小 P 还需要借除了黑桃 A 以外的 51 张牌以构成一副完整的扑克牌。

**【样例 2 解释】**

这一副牌中包含两张方片 Q、一张方片 T（方片 10）以及一张红桃 3，小 P 还需要借除了红桃 3、方片 T 和方片 Q 以外的 49 张牌。

**【数据范围】**

对于所有测试数据，保证：1≤_n_≤52，输入的 _n_ 个字符串每个都代表一张合法的扑克牌，即字符串长度为 2，且第一个字符为 DCHS 中的某个字符，第二个字符为 A23456789TJQK 中的某个字符。

| 测试点编号 | _n_≤ | 特殊性质 |
| :---: | :---: | :---: |
| 1 | 1 | A |
| 2∼4 | <br/>52 | |
| 5∼7 | | B |
| 8∼10 | | 无 |


特殊性质 A：保证输入的 _n_ 张牌两两不同。

特殊性质 B：保证所有牌按照点数从小到大依次输入，点数相同时按照方片、草花、红桃、黑桃的顺序依次输入。

## 作业 2：
在一个果园里，达达已经将所有的果子打了下来，而且按果子的不同种类分成了不同的堆。

达达决定把所有的果子合成一堆。

每一次合并，达达可以把两堆果子合并到一起，消耗的体力等于两堆果子的重量之和。

可以看出，所有的果子经过 n−1 次合并之后，就只剩下一堆了。

达达在合并果子时总共消耗的体力等于每次合并所耗体力之和。

因为还要花大力气把这些果子搬回家，所以达达在合并果子时要尽可能地节省体力。

假定每个果子重量都为 1，并且已知果子的种类数和每种果子的数目，你的任务是设计出合并的次序方案，使达达耗费的体力最少，并输出这个最小的体力耗费值。

例如有 3 种果子，数目依次为 1，2，9。

可以先将 1、2 堆合并，新堆数目为 3，耗费体力为 3。

接着，将新堆与原先的第三堆合并，又得到新的堆，数目为 12，耗费体力为 12。

所以达达总共耗费体力=3+12=15。

可以证明 15 为最小的体力耗费值。

#### 输入格式
输入包括两行，第一行是一个整数 n，表示果子的种类数。

第二行包含 n 个整数，用空格分隔，第 i 个整数 ai 是第 i 种果子的数目。

#### 输出格式
输出包括一行，这一行只包含一个整数，也就是最小的体力耗费值。

输入数据保证这个值小于$  2^{31} $。

#### 数据范围
1≤n≤10000,  
1≤ai≤20000

#### 输入样例：
```plain
3 
1 2 9
```

#### 输出样例：
```plain
15
```

---

## 一、STL工具在四级中的考查概况
| STL工具 | 四级考查频率 | 典型应用 |
| --- | --- | --- |
| <strong><code>sort</code></strong> | ⭐⭐⭐⭐⭐ 最高频 | 自定义排序（结构体 + `cmp`<br/>）、区间排序 |
| <strong><code>unique</code></strong> | ⭐⭐⭐ | 排序后去重，配合 `sort`<br/> 使用 |
| <strong><code>priority_queue</code></strong> | ⭐⭐ | 贪心问题中动态取最值（如合并果子） |
| <strong><code>vector</code></strong> | ⭐ | 动态数组，作为隐性工具配合使用 |
| <strong><code>stack</code></strong> | ⭐ | 进制转换中的倒序输出、括号匹配等 |


## 二、GESP四级 STL 工具应用真题汇总
### 2.1 `sort` 真题
| 序号 | 题目名称 | 洛谷题号 | 考试时间 | 核心考点 | 建议难度 |
| --- | --- | --- | --- | --- | --- |
| 1 | 礼盒排序 | [B4502](https://www.luogu.com.cn/problem/B4502) | 2026.03 | sort + 结构体 + 四层关键字排序 | ★★★☆☆ |
| 2 | 优先购买 | [B4452](https://www.luogu.com.cn/problem/B4452) | 2025.12 | sort + 结构体 + 三层关键字 + 贪心 | ★★☆☆☆ |
| 3 | 排序 | [B4361](https://www.luogu.com.cn/problem/B4361) | 2025.06 | sort + 结构体 + 两层关键字排序、冒泡统计交换次数 | ★★★☆☆ |
| 4 | 字符排序 | [B4069](https://www.luogu.com.cn/problem/B4069) | 2024.12 | sort + 自定义排序规则、频率统计 + 字符串拼接 | ★★★☆☆ |
| 5 | 区间排序 | [B4041](https://www.luogu.com.cn/problem/B4041) | 2024.09 | sort 对指定区间排序、多轮模拟 | ★★☆☆☆ |
| 6 | 做题 | [B4036](https://www.luogu.com.cn/problem/B4036) | 2024.03 | sort + 结构体 + 贪心选择 | ★★☆☆☆ |
| 7 | 田忌赛马 | [B3928](https://www.luogu.com.cn/problem/B3928) | 2023.12 | sort + 双指针策略配对 | ★★★☆☆ |


### 2.2 `sort` + `unique` 真题
| 序号 | 题目名称 | 洛谷题号 | 考试时间 | 核心考点 | 建议难度 |
| --- | --- | --- | --- | --- | --- |
| 8 | 最长连续段 | [B4416](https://www.luogu.com.cn/problem/B4416) | 2025.09 | sort + unique 去重、连续区间统计 | ★★☆☆☆ |


### 2.3 `priority_queue` 真题
| 序号 | 题目名称 | 洛谷题号 | 考试时间 | 核心考点 | 建议难度 |
| --- | --- | --- | --- | --- | --- |
| 9 | 宝箱 | [B4006](https://www.luogu.com.cn/problem/B4006) | 2024.06 | 排序 + 滑动窗口（也可用优先队列实现贪心选择） | ★★★☆☆ |


> **补充说明**：“宝箱”的正解是排序 + 滑动窗口，但思维上也可以先用优先队列取出最大和最小值进行贪心判断。四级阶段主要掌握 `sort` + 滑动窗口的解法，`priority_queue` 可作为拓展内容讲解。
>

---

