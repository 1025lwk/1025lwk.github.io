## STL 是什么

C++ 的**标准模板库**（Standard Template Library）把常用的数据结构和算法做成现成的模板，都在 `namespace std` 下。会用 STL 可以让代码短很多、也不容易写错。

## 常用容器

### vector：动态数组

```cpp
vector<int> a;              // 空
vector<int> b(10, 0);       // 10 个 0
a.push_back(3);             // 末尾加入
a.pop_back();               // 删掉末尾
a.size();                   // 元素个数
a.empty();                  // 是否为空
```

### string：字符串

```cpp
string s = "hello";
s.length();         s.substr(1, 3);   // "ell"
s.find("ll");       s += "!";
```

### queue / stack / priority_queue

```cpp
queue<int> q;   q.push(x); q.front(); q.pop();
stack<int> s;   s.push(x); s.top();  s.pop();
priority_queue<int> pq;                 // 大根堆
priority_queue<int, vector<int>, greater<int>> pq2; // 小根堆
```

### set / map

```cpp
set<int> st;            st.insert(3); st.count(3); st.erase(3);
map<string, int> mp;    mp["a"] = 1;
```

`set`、`map` 会自动按 key 排序，查找/插入是 $O(\log n)$。

### pair

```cpp
pair<int, int> p = {1, 2};
p.first;  p.second;      // 自带比较，按 first 再按 second
```

## 常用算法（都在 `<algorithm>` 里）

```cpp
sort(a.begin(), a.end());                       // 默认升序
sort(a.begin(), a.end(), greater<int>());       // 降序
reverse(a.begin(), a.end());
unique(a.begin(), a.end());                     // 去重（需先排序）
lower_bound(a.begin(), a.end(), x);             // 第一个 >= x 的位置
upper_bound(a.begin(), a.end(), x);             // 第一个 > x 的位置
next_permutation(a.begin(), a.end());           // 下一个排列
```

## 小提示

- 用了 `using namespace std;` 之后可以直接写 `vector`、`sort`；
- `vector` 的 `size()` 返回的是无符号数，最好强制转 `(int)` 再和负数比较；
- 熟练使用 STL 是竞赛中省时间的关键。
