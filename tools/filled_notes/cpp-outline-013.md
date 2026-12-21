## 什么是拓扑排序

对一个**有向无环图（DAG）**的所有顶点排成一个线性序列，使得对图中的每条边 $u \to v$，$u$ 都排在 $v$ 前面。

## Kahn 算法（BFS）

1. 统计每个点的入度；
2. 把入度为 0 的点加入队列；
3. 每次取出队首 $u$ 输出，把它所有出边指向的点 $v$ 的入度减 1，若 $v$ 的入度变为 0 就入队；
4. 若最后输出的点数小于 $n$，说明图中有环，不存在拓扑序。

```cpp
queue<int> q;
for (int i = 1; i <= n; ++i) if (!in[i]) q.push(i);
while (!q.empty()) {
    int u = q.front(); q.pop();
    ans.push_back(u);
    for (int v : g[u]) if (--in[v] == 0) q.push(v);
}
if ((int)ans.size() < n) puts("有环");
```

## 应用

- 判断有向图是否有环；
- 在 DAG 上按拓扑序做动态规划；
- 课程表、任务调度等先后关系问题。
