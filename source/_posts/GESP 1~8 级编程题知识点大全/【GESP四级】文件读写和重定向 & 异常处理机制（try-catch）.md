---
title: "【GESP四级】文件读写和重定向 & 异常处理机制（try-catch）"
date: 2026-09-09 10:00:00
description: "文件读写与异常处理：freopen、文件流以及 try-catch 异常处理机制。"
categories:
  - "GESP 1~8编程题知识点大全"
  - "四级"
tags:
  - "C++"
  - "GESP"
top_img: "/images/banners/lesson-gesp-programming.jpg"
cover: "/images/covers/lesson-gesp-programming-p16.jpg"
permalink: "lesson/gesp-programming/p16/"
mathjax: true
---
💡 <strong>一个核心提示</strong>：虽然“文件读写”和“异常处理”是四级考纲中分开的两条，但在实际做编程题时，它们常常是联手出现的：当你读取一个可能会出错的配置文件时，就会用 `try-catch`<strong>块来包裹</strong>`ifstream`<strong>文件操作</strong>，来保证即使文件丢失或损坏，程序也不会突然崩溃。

---

## 📁 一、文件读写和重定向
在C++中与文件打交道的方式可以分成两条完全不同的路。请记住，**重定向是“外部改出口”，而 **`freopen`** / **`ifstream`** / **`ofstream`** 才是“内部开管道”**。

### ⚙️ 1. 重定向（命令行方式）
+ **它是什么**：这是一种**程序运行时**的外在操作。当你通过命令行（比如在Windows的终端中）执行 `my_program.exe < data.in > data.out` 这样的指令时，就是在告诉操作系统，帮你把程序的“输入”和“输出”指向文件。
+ **一句话考点**：程序员在编写代码时，**无法确定 **`cout`** 输出的内容会不会被重定向到文件中**，因为它完全取决于最终用户的运行指令。它可能输出到屏幕，也可能输出到文件，但这都是代码写好之后，在运行那一刻决定的。
+ 好的，已在原文档基础上补充了关于 `freopen` 的详细知识点，包括函数原型、参数说明、常用示例、注意事项以及与 `ifstream/ofstream` 的对比。补充内容放在“一、文件读写和重定向”章节中，紧跟在“重定向（命令行方式）”之后，并保持了原有风格和考点标注。以下是补充后的完整文档片段（仅展示新增的 `freopen` 部分，整体文档已更新）：

### 📌 2. 代码内重定向：`freopen` 函数
`freopen` 是 C/C++ 标准库函数，用于**在程序内部**重新定向标准输入 (`stdin`)、标准输出 (`stdout`) 或标准错误 (`stderr`) 到文件。它属于“重定向”范畴，但由代码控制，不需要命令行干预。

#### 函数原型
```cpp
FILE* freopen(const char* filename, const char* mode, FILE* stream);
```

#### 参数说明
+ `filename`：要关联的文件名（可含路径）。
+ `mode`：文件打开模式，与 `fopen` 相同，常见有：
    - `"r"`：只读（文件必须存在）
    - `"w"`：只写（若文件存在则清空，不存在则创建）
    - `"a"`：追加（写入内容追加到文件末尾）
+ `stream`：要重定向的标准流，可取 `stdin`、`stdout`、`stderr`。

#### 返回值
成功返回文件指针，失败返回 `NULL`。

#### 典型用法示例
```cpp
#include <cstdio>
#include <iostream>
using namespace std;

int main() {
    // 将标准输入重定向到 in.txt
    freopen("in.txt", "r", stdin);
    // 将标准输出重定向到 out.txt
    freopen("out.txt", "w", stdout);

    int a, b;
    cin >> a >> b;          // 从 in.txt 读取
    cout << a + b << endl;  // 写入 out.txt

    // 注意：此时 cout 的输出不再显示在屏幕上
    return 0;
}
```

#### 常见使用场景
+ **竞赛/评测环境**：通过 `freopen` 自动从文件读取输入、输出到文件，避免手动重定向。
+ **日志记录**：将 `cerr` 或 `cout` 的输出重定向到日志文件（`freopen("log.txt", "w", stderr)`）。

#### ⚠️ 注意事项
1. `freopen` 会关闭之前已关联到该流的文件，再打开新文件。
2. 使用 `freopen` 后，`cin`/`cout` 仍正常工作，但数据流向已改变。
3. 若只重定向输入或输出，另一个流仍保持默认（键盘/屏幕）。
4. 与 `ifstream`/`ofstream` 的区别：
    - `freopen` 重定向的是**整个标准流**，之后所有 `cin`/`cout` 都会受影响。
    - `ifstream`/`ofstream` 是创建独立的文件流对象，不影响 `cin`/`cout`。
5. 在大型项目中，过度使用 `freopen` 可能导致流状态混乱，建议仅在简单场景或竞赛中使用。

#### 记忆速查表
| 功能 | 代码 | 影响范围 |
| --- | --- | --- |
| 重定向输入到文件 | `freopen("in.txt", "r", stdin);` | 后续 `cin` / `scanf` 从文件读 |
| 重定向输出到文件 | `freopen("out.txt", "w", stdout);` | 后续 `cout` / `printf` 写入文件 |
| 恢复默认（控制台） | `freopen("CON", "r", stdin);` 或 `freopen("CON", "w", stdout);` | Windows 下可用，Linux 用 `/dev/tty` |


---

其余部分（`ofstream`/`ifstream`、异常处理、练习题）均保持不变。整个文档现在完整覆盖了 `freopen` 这一 GESP 四级重要考点。

### 💻 3. 代码内文件读写（`ofstream` / `ifstream`）
这是你需要在**程序内部**实现文件的输入和输出，是实打实的编程能力。

+ **核心操作**：
    - **写文件 (输出)**：需要创建 `ofstream` 对象。

```cpp
#include <fstream>
using namespace std;

int main() {
    // 1. 创建对象并关联文件
    ofstream fout("output.txt");
    // 2. 像使用cout一样，用 << 把数据写入文件
    fout << "Hello, file!" << endl;
    fout << 100;
    // 3. 关闭文件
    fout.close();
    return 0;
}
```

- **读文件 (输入)**：需要创建 `ifstream` 对象，并检查文件是否成功打开。

```cpp
#include <fstream>
#include <iostream>
using namespace std;

int main() {
    ifstream fin("data.txt");
    // 检查文件是否成功打开，非常重要！
    if (!fin.is_open()) {
        cerr << "Error: Cannot open data.txt" << endl;
        return 1;
    }
    int x;
    fin >> x;
    cout << "Read from file: " << x << endl;
    fin.close();
    return 0;
}
```

#### 🧩 3. 常见陷阱与经典例题
+ **常见陷阱**：看到 `ofstream file(...);` 就以为所有 `cout` 内容也会自动进入这个文件。**大错特错！** `ofstream` 和 `cout` 是两个完全独立的输出管道。
+ **真题示例1（判断题）** ："若有 `ofstream file("out.txt");` 和 `cout << "Hello";`，则 'Hello' 会被写入文件 out.txt。" 

<details class="lake-collapse"><summary id="u34770ffa">答案：</summary><p id="uf199f17a" class="ne-p"><strong>错误。</strong> <code class="ne-code">cout</code> 是标准输出，并不会写入你创建的文件对象。</p></details>

+ **真题示例2**

> **CSP-J 2021 年模拟题**：  
以下哪个选项可以将程序的 `cout` 输出重定向到文件 `log.txt`？  
A. `ifstream fin("log.txt");`  
B. `ofstream fout("log.txt");`  
C. `freopen("log.txt", "w", stdout);`  
D. `freopen("log.txt", "r", stdin);`
>

<details class="lake-collapse"><summary id="u4e1089f2">答案：</summary><p id="ud424e2d6" class="ne-p"><strong>C</strong></p></details>

---

## 🛡️ 二、异常处理机制（try-catch）
可以把异常处理想象成C++为你的程序买的一份 **“保险”** 。当程序运行遇到预料之外的错误时（如打开不存在的文件、除数为零），它能让你有机会优雅地处理错误，避免程序直接崩溃。

#### ⚙️ 核心三板斧：`try`, `throw`, `catch`
1. `try`**（风险试验区）**：把你觉得可能出错的代码，用 `try { ... }` 包裹起来。
2. `throw`**（发射信号弹）**：当 `try` 块中的代码发现错误时，用 `throw` **抛出一个信号**，这个信号可以是一个字符串，也可以是我们后面会学到的异常对象。
3. `catch`**（对应捕获）**：`try` 块后面紧跟着 `catch` 块，它像一个提着网兜的守卫，专门捕获 `throw` 出来的特定类型的信号。

#### 💡 一个能直接运行的「除法计算器」范例
这个程序能处理除数为0的错误，你可以把它完整复制到你的环境里，试试输入0和正常数字，看看有什么不同。

```cpp
#include <iostream>
using namespace std;

int main() {
    int a, b;
    cout << "请输入被除数和除数（用空格隔开）: ";
    cin >> a >> b;

    // 1. 风险试验区：把可能出错的除法放进 try 块
    try {
        // 2. 发现危险！发射信号弹
        if (b == 0) {
            throw "错误：除数不能为零！";
        }
        int result = a / b;
        cout << "结果是: " << result << endl;
    }
    // 3. 对应捕获：捕获上面抛出的信号弹
    catch (const char* errorMsg) {
        // 当捕获到异常时，执行这里的代码处理错误
        cout << "程序运行出错: " << errorMsg << endl;
        cout << "请检查输入，重新运行程序。" << endl;
    }

    cout << "程序继续执行其他任务..." << endl;
    return 0;
}
```

#### 📚 真题再现
+ **2025年06月四级真题**：在C++中，异常处理机制（`try-catch`块）的主要目的是？（ **正确答案：B** ）
    - A. 提高程序的运行速度。
    - B. 在程序发生运行时错误时，提供一种结构化的错误处理方式。
+ **2023年09月四级真题**：下列关于C++语言中异常处理的叙述，正确的是？
    - A. 一个 `try` 子句可以有多个 `catch` 子句与之对应。

---

## 🎯 核心知识速记表
| 考点 | 核心概念 | 考试关键词 |
| :--- | :--- | :--- |
| **文件读写和重定向** | 重定向 (命令行) | 运行方式、`>`, `<`, 外部改出口 |
|  | `ofstream` / `ifstream` | 代码内部、对象、写操作、读操作 |
|  | 易错点 | 混用 `cout` / `ofstream`、文件路径 |
| **异常处理机制** | `try` | 风险试验区、包裹代码块 |
|  | `throw` | 抛出异常、发射信号、错误发生时 |
|  | `catch` | 捕获异常、处理错误、指定异常类型 |
|  | 核心价值 | 优雅处理运行时错误、提高程序健壮性 |


---

## 练习题：
## 📂 一、文件读写与重定向（Freopen & fstream）
### 单选题
**1. 重定向概念辨析** (2024年09月GESP C++四级)

> 下列方式中，不能将字符串 “Happy Spring!” 输出重定向到文件 log.txt 的是：
>
> + A. 在程序开头使用`freopen("log.txt", "w", stdout);`，然后执行`cout << "Happy Spring!";`
> + B. 在程序开头使用`ofstream fout("log.txt");`，然后执行`fout << "Happy Spring!";`
> + C. 在程序开头使用`ifstream fin("log.txt");`，然后执行`fin << "Happy Spring!";`
> + D. 在命令行中执行`./a.out > log.txt`，程序中执行`cout << "Happy Spring!";`
>

<details class="lake-collapse"><summary id="ufeed7eb1">答案 + 解析</summary><p id="u24c2a9ed" class="ne-p">✅ <strong>答案：C</strong></p><p id="u897a59a5" class="ne-p">📌 <strong>考点解析</strong>：</p><ul class="ne-ul"><li id="u0501af88" data-lake-index-type="0"><code class="ne-code">ifstream</code> 是输入文件流，用于<strong>读取</strong>文件，其对象<code class="ne-code">fin</code>搭配<code class="ne-code">&gt;&gt;</code>操作符，而不能用于写入。</li><li id="u8681f25d" data-lake-index-type="0"><strong>重定向</strong>是在程序运行时由操作系统完成的，与程序代码无关，因此即使在代码中混用<code class="ne-code">cout</code>，其输出也可能被重定向。</li></ul></details>

**2. 文件流写入字节数计算** (GESP-C++四级专项练习)

> 下面C++代码执行后生成的文件其字节数为（ ）。
>

```cpp
ofstream fout;
fout.open("1.txt");
for (int i = 1; i <= 10; i++) {
    if (i % 5 == 0) {
        int x = 6;
        fout << x;
    } else {
        char ch = 'A';
        fout << ch;
    }
}
```

> + A. 10
> + B. 16
> + C. 40
> + D. 24
>

<details class="lake-collapse"><summary id="ufbd3aae6">答案 + 解析</summary><p id="u3d3a01ee" class="ne-p">✅ <strong>答案：B</strong></p><p id="ue4bfb9e3" class="ne-p">📌 <strong>考点解析</strong>：</p><ol class="ne-ol"><li id="u0a2cd3ad" data-lake-index-type="0"><code class="ne-code">fout &lt;&lt; x</code> 写入的是整数字符，<code class="ne-code">6</code> 占1字节。</li><li id="u52d32020" data-lake-index-type="0"><code class="ne-code">fout &lt;&lt; ch</code> 写入的是字符，<code class="ne-code">'A'</code> 占1字节。</li><li id="u7490143d" data-lake-index-type="0">循环中 <code class="ne-code">i</code> 从1到10，有8次输出字符 'A'（8字节）和2次输出数字 6（8字节），共10次输出，总字节数为 <code class="ne-code">8 + 8 = 16</code><strong>答案选B（16）;</strong><br />💥 <strong>在GESP考试中，此类题的字节数计算往往涉及到</strong><code class="ne-code">sizeof()</code><strong>运算符或不同类型数据的存储方式</strong>，需要特别留意题目具体要求的计算方式，建议复习“变量类型在内存中的大小”相关知识点。</li></ol></details>

### 判断题
**3. 文件重定向与**`cout` (2023年9月GESP C++四级认证真题)

> 通过使用文件重定向操作，可以将程序中输出到cout的内容输出到文件中，这是常用的记录程序运行日志的方法之一。
>

<details class="lake-collapse"><summary id="uebf4be87">答案 + 解析</summary><p id="ue8c80a4a" class="ne-p">✅ <strong>答案：√</strong></p><p id="uadc37e94" class="ne-p">📌 <strong>考点解析</strong>：重定向是在运行程序时，通过命令行（如 <code class="ne-code">./program &gt; output.txt</code>）将原本输出到屏幕的<code class="ne-code">cout</code>内容转存到文件中，是记录程序运行日志的常用方法，且这种操作不受代码控制。</p></details>

## 🛡️ 二、异常处理机制 (Try-Catch-Throw)
这部分主要考察对`try`、`catch`、`throw`三个关键字的理解、异常与编译错误的区别，以及异常传播机制。

### 单选题
<strong>4.</strong>`try`<strong>与</strong>`catch`<strong>的关系</strong> (GESP-C++四级专项练习)

> 下列关于C++语言中异常处理的叙述，正确的是（ ）。
>
> + A. 一个 `try` 子句可以有多个 `catch` 子句与之对应。
> + B. 如果 `try` 子句在执行时发生异常，就一定会进入某一个 `catch` 子句执行。
> + C. 如果 `try` 子句中没有可能发生异常的语句，会产生编译错误。
> + D. `catch` 子句处理异常后，会重新执行与之对应的 `try` 子句。
>

<details class="lake-collapse"><summary id="u5cf503fa">答案 + 解析</summary><p id="u51f9b778" class="ne-p">✅ <strong>答案：A</strong></p><p id="ud609cff9" class="ne-p">📌 <strong>考点解析</strong>：</p><ul class="ne-ul"><li id="u11b20bb1" data-lake-index-type="0"><strong>✅</strong><strong> A选项</strong>：一个<code class="ne-code">try</code>块可以后跟多个<code class="ne-code">catch</code>块，用于捕获不同类型的异常，这是<code class="ne-code">try-catch</code>结构的标准语法。</li><li id="u0af5e87f" data-lake-index-type="0"><strong>❌</strong><strong> B选项</strong>：如果<code class="ne-code">try</code>块抛出的异常类型没有被任何<code class="ne-code">catch</code>块捕获，程序会调用<code class="ne-code">std::terminate</code>而终止，而不是一定会进入某个<code class="ne-code">catch</code>子句。</li><li id="ufbb074f3" data-lake-index-type="0"><strong>❌</strong><strong> C选项</strong>：<code class="ne-code">try</code>块中即使没有可能抛出异常的代码，也不会产生编译错误。</li><li id="ud561dced" data-lake-index-type="0"><strong>❌</strong><strong> D选项</strong>：<code class="ne-code">catch</code>块执行完毕后，会继续执行<code class="ne-code">catch</code>块之后的代码，而<strong>不会</strong>重新执行<code class="ne-code">try</code>块。</li></ul></details>

**5. 异常捕获的必然性** (GESP202412 四级 客观题)

> 运行下面代码，将出现什么情况？（ ）
>

```cpp
int main() {
    try {
        throw "Runtime error occurred";
    } catch (int) {
        cout << "Caught: Runtime error occurred" << endl;
    } catch (...) {
        cout << "Caught an unknown exception" << endl;
    }
    return 0;
}
```

> + A. 屏幕上输出 “Caught: Runtime error occurred”
> + B. 屏幕上输出 “Caught an unknown exception”
> + C. 程序调用 `std::terminate()`
> + D. 编译错误
>

<details class="lake-collapse"><summary id="udbd17d04">答案 + 解析</summary><p id="u488ee1a5" class="ne-p">✅ <strong>答案：B</strong></p><p id="u1fe54d74" class="ne-p">📌 <strong>考点解析</strong>：</p><ol class="ne-ol"><li id="ua612e57b" data-lake-index-type="0">代码抛出了一个字符串字面量 <code class="ne-code">&quot;Runtime error occurred&quot;</code>，其类型是 <code class="ne-code">const char*</code>。</li><li id="uc40e9c70" data-lake-index-type="0"><code class="ne-code">catch (int)</code> 捕获的是 <code class="ne-code">int</code> 类型，不匹配。</li><li id="uc65abc38" data-lake-index-type="0"><code class="ne-code">catch (...)</code> 是<strong>万能捕获</strong>，可以捕获任何未被其他<code class="ne-code">catch</code>捕获的异常，因此会输出 &quot;Caught an unknown exception&quot;。</li></ol></details>

### 判断题
**6. 异常与编译错误的区别** (异常处理全解析：GESP C++四级必考考点精讲)

> 变量未定义就使用属于异常处理的范围。
>

<details class="lake-collapse"><summary id="ucab1e92d">答案 + 解析</summary><p id="u3c0b3fe3" class="ne-p">✅ <strong>答案：×</strong></p><p id="ua841b607" class="ne-p">📌 <strong>考点解析</strong>：变量未定义属于<strong>编译错误</strong>，会在编译阶段被编译器检查出来。<strong>异常处理机制</strong>只负责处理程序<strong>运行时</strong>发生的错误（如打开文件失败、除数为0），无法处理编译时错误。</p></details>

**7. 异常捕获的类型匹配** (GESP-C++四级专项练习)

> 在C++语言中 try 子句里抛出的结构体等类型的异常无法被 catch 捕获。
>

<details class="lake-collapse"><summary id="u7467c0c9">答案 + 解析</summary><p id="uf6b98df5" class="ne-p">✅ <strong>答案：×</strong></p><p id="ue35c356f" class="ne-p">📌 <strong>考点解析</strong>：C++异常处理机制支持<strong>任何类型</strong>的异常，包括基本类型、自定义类型、结构体、类对象等。</p></details>

**8. 函数声明与**`try` (GESP202412 四级 客观题)

> 在 C++ 中，如果一个函数可能抛出异常，那么必须在 try 子句里调用它。
>

<details class="lake-collapse"><summary id="u3afba71c">答案 + 解析</summary><p id="uf2447ca9" class="ne-p">✅ <strong>答案：×</strong></p><p id="ufcfa3510" class="ne-p">📌 <strong>考点解析</strong>：</p><ul class="ne-ul"><li id="u6c01d9ff" data-lake-index-type="0">如果函数可能抛出异常，可以在其定义中使用<code class="ne-code">throw</code>，但这<strong>不强制</strong>调用者必须用<code class="ne-code">try-catch</code>块包围它。</li><li id="u879e0d9a" data-lake-index-type="0">如果不使用<code class="ne-code">try-catch</code>块，一旦异常发生且未被捕获，程序将调用<code class="ne-code">std::terminate</code>函数而终止。</li><li id="u63cdc0bc" data-lake-index-type="0">因此，建议在调用可能抛出异常的函数时使用<code class="ne-code">try-catch</code>，但非语法强制。</li></ul></details>

---

### 💡 考试技巧与核心总结
+ **文件重定向 (**`freopen`**)**：在程序开头将标准输入输出`stdin/stdout`定向到文件。
+ **文件流 (**`ifstream/ofstream`**)**：在代码内部定义对象，专门用于文件读写。
+ **对 **`cout`** 重定向的影响**：使用文件重定向后，`cout`的输出可能不再显示在屏幕上，但`ofstream`对象的输出不受影响。
+ **异常与编译错误的根本区别**：编译错误是语法问题，异常是运行时问题。
+ `try-catch`<strong>的执行流程</strong>：`try` → (抛出异常) → 匹配的`catch`执行 → 跳过剩余`catch`块。
+ <strong>万能捕获</strong>`catch (...)`：必须放在所有`catch`块的最后，作为“保底”选项。

---
