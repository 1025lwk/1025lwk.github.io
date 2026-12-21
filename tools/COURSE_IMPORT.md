# 课程资料导入说明（C++ / CSP / GESP / 蓝桥 / CIE）

素材来自 `source/_posts/<原文件夹>/`（如 C++基础语法、GESP往期真题 …），
构建时由 Hexo 忽略（见 `_config.yml` 的 `ignore`），只作为导入脚本的输入保留。

## 产出

- 文章：`source/_posts/course/<slug>/<序号>.md`（479 篇）
  - `categories` = 原文件夹层级（如：C++算法阶段知识大纲 → 动态规划 → 源代码）
  - `cover` = 沿用已有本地封面（按资料类型映射到 `/img/posts/*.jpg` 或 `/images/site/*.jpg`）
  - `tags` 按类型：C++ / CSP-J/S / GESP / 蓝桥 / 信息素养
  - `permalink` = `/course/<slug>/<序号>/`
- 图片：`source/images/course/<slug>/<序号>/…`

## slug 与资料类型的对应

| 原文件夹 | slug | 篇数 |
| --- | --- | --- |
| C++基础语法 | cpp-basic | 32 |
| C++数学知识点大全 | cpp-math | 56 |
| C++算法阶段知识大纲 | cpp-outline | 56 |
| C++算法之路攻略 | cpp-roadmap | 3 |
| CSP-J-S初赛知识点大全（md） | csp-preliminary | 36 |
| CSP-J-S复赛知识点大全（md） | csp-semifinal | 25 |
| CSP-J初赛训练+真题题解 | csp-j-prelim-training | 15 |
| CSP-J复赛真题题解 | csp-j-solutions | 11 |
| CSP-S复赛真题题解 | csp-s-solutions | 12 |
| GESP1~2级客观题知识点大全 | gesp-1-2-objective | 9 |
| GESP1~6级编程题真题解析 | gesp-1-6-solutions | 30 |
| GESP1~6级编程题知识点大全 | gesp-1-6-knowledge | 33 |
| GESP1~8级客观题知识点大全 | gesp-1-8-objective | 55 |
| GESP往期真题 | gesp-past-papers | 94 |
| 蓝桥等级考前置知识 | lanqiao-preliminary | 10 |
| 全国青少年信息素养大赛（CIE） | cie | 2 |

说明：截图里的 `CSP-J-S初赛知识点大全（pdf）`、`CSP-J-S复赛知识点大全（pdf）`、`SX-J99999`
在仓库中不存在对应文件夹（前两个的 md 版已在），故未生成。
`C++算法阶段知识大纲/题库数据` 是 418 篇题库题面 + 测试数据（约 838 MB），不属于课程文章，未导入。

## 处理方式

1. **PDF → Markdown**（`course_pdf_utils.py` + `import_course_materials.py`）
   - 有文字层的：按字号识别标题，按行号识别代码块，项目符号归一化，
     大图裁出为插图（`page.crop().to_image()`）。
   - 无文字层的扫描页：整页渲染成 JPEG 嵌入。
   - `C++算法阶段知识大纲/**/课件PDF/*.pdf`（LaTeX beamer 导出，文字层顺序错乱）：
     按 **PDF 原页图片** 展示，保证版式/公式可读。
2. **已有 Markdown**：去掉 Marp 幻灯片的 front-matter/主题 CSS，`---` 分页转为普通段落，
   重复的页标题去重，标题层级降一级；相对路径图片复制到 `images/course/…` 并改写。
3. **内容纠错**（`course_fix_notes.py`）：原资料里 19 篇“算法阶段知识大纲”文章内容写错成同一篇《组合数》
   （区间dp/树状图/二分图/单调栈/gcd…），以及 CSP-S 2023 的 3 篇（2020-T1、2022-T3、2023-T3）标题内容不符，
   这些文章改用按原主题补写的简明笔记（仍属于原学习路线）。
4. 其他：`hexo-asset-image` 会把文章里的绝对 `<img src>` 当文章资源改写，所以图片一律走 `/images/…`；
   正文里出现的 `{{` / `{%` 用零宽空格打断，避免触发 Hexo(Nunjucks) 模板解析；
   HTML `<img>` 标签转成 Markdown 图片；语雀的公式 SVG 已下载到本地。

## 重新生成

```bash
python tools/import_course_materials.py      # 全量重新导入（约 15~25 分钟，依赖 pdfplumber/pypdfium2/Pillow）
python tools/merge_pdf_paragraphs.py         # 合并 PDF 硬换行
python tools/fix_merged_blanklines.py        # 恢复段落间空行
python tools/wrap_pdf_code_blocks.py         # 给代码段加 ```cpp 围栏
python tools/fix_generated_images.py         # 处理 HTML img / 远程 SVG
hexo clean && hexo generate
```
（单文件夹重跑：`python tools/import_course_materials.py --only=cpp-outline,csp-j-solutions`）

---

## 第四轮改造（OCR + LaTeX、封面、分类、性能）

- **扫描版 PDF 的图片页 → 文字版 Markdown**：	ools/ocr_course_pages.py 用 RapidOCR
  （pip install rapidocr_onnxruntime）识别 66 篇文章的 460 页原页图片，存到 .dsh-tmp/ocr_output/；
  	ools/apply_ocr_markdown.py 按标题（一、/ 1. 等）/列表/段落重组为 Markdown。
  原来的 page-*.jpg 已删除，正文不再引用图片。
  其中 cpp-math/052 递推与递归（6 页公式较多）用 	ools/manual_markdown/cpp-math-052.md
  人工重写为带 \$...\$ 公式的 LaTeX Markdown（脚本会优先使用 manual_markdown 里的文件）。
- **MathJax 本地化**：MathJax 3.2.2 的 es5 包解到 source/mathjax/（并加进 _config.yml 的 ignore，
  由 scripts/mathjax-assets.js generator 原样发布到 /mathjax/），CDN.option.mathjax 指向本地
  /mathjax/tex-mml-chtml.js。此前它走 jsdelivr，被墙时 \$...\$ 不会渲染。
- **封面**：	ools/make_course_covers.py 按分类配色 + 文章标题生成 1200×630 的封面
  （source/images/covers/<slug>-<seq>.jpg），cover: 全部替换。
- **分类重构**：	ools/reclassify_course_posts.py 把 479 篇课程文章从原文件夹层级（98 节点）
  归并为 8 个顶级方向 + 少量二级分类（语法入门 / 算法与数据结构 / CSP-J/S 备考 / GESP 备考 /
  蓝桥杯与白名单赛事 / 学习路线 / 游戏开发 / 深度学习）；原来 13 篇老文章的分类也同步归并。
- **性能 & 小功能**：instantpage（悬停预加载）、fireworks 点击烟花、scripts/lazy-images.js
  （文章正文 <img> 加 loading=lazy）、MathJax 本地化；此前已完成第三方 JS/CSS 本地化、
  local_search.preload=false、hexo-neat、ignored ACK 资料夹。
### 第五轮修复（数据恢复 + 封面裁切 + 特效恢复）

- 	ools/restore_mixed_pdf_posts.py：第四轮 OCR 时误把 16 篇「文字层 + 扫描页」混合的 PDF 整篇替换成
  仅扫描页的 OCR 文字（正文丢失/为空）。这 16 篇重新从源 PDF 生成：文字页用 pdfplumber，
  图片页用 RapidOCR，再走同一套段落/代码块清理。
- 	ools/filled_notes/*.md：3 篇源 md 本来只有 Marp 模板没有正文（拓扑排序、STL库的使用、CSP-S 2022-T1），补写。
- 封面：改成 1000×1000 方图、标题居中在中间 60% 安全区，卡片（约 1.19:1 裁切）与文章头图（宽幅裁切）都不再切断文字。
- **特效失效原因**：source/js/vendor/*.min.js 经过 Hexo 的 JS 渲染/后处理管线时被意外改写（内容尾部被追加了
  一段片段 → SyntaxError），所以 canvas 粒子、霓虹丝带、打字特效、点击烟花全部不执行。
  修法：把第三方文件移到 source/_vendor/（Hexo 忽略 _ 开头目录），由 scripts/vendor-assets.js
  generator 返回原始 Buffer 发布为 /js/vendor/*、/css/vendor/*，字节与源文件一致（已核对 MD5 + node --check）。
  另外 hexo-neat 的 JS 压缩（uglify）与本项目不兼容，
eat_js.enable: false；html/css 压缩仍开启。
---

## 第八轮：导入文件夹版讲义（2026-12-18）

	ools/import_lesson_folders.py：读取 source/_posts 下 7 个新文件夹（C++ 语法基础 / C++ 信奥数学基础 /
C++ 基础算法 / CSP 初赛模拟卷 / GESP 1~8级客观题知识点归纳 / 计算机基础知识 / C++ 招生标准化流程步骤）
的 152 篇 Yuque 导出的 markdown：
- 就地前置 Hexo front-matter（title / date / categories / tags / cover / permalink / top_img / mathjax）；
- 分类：顶级「课程讲义」→ 文件夹名 → GESP 再按「一级…八级」三级；
- 清理 Yuque 的 <font> / <span> 包裹标签，其余正文不动；
- 68 处 yuque CDN 图片（62 个唯一文件）下载到 source/images/yuque/<slug>/ 并改写链接；
- 	ools/make_lesson_covers.py 生成 152 张 1000×1000 方形标题封面（配色按文件夹），
  source/images/banners/lesson-<slug>.jpg 作为 top_img（避免标题封面在文章头图重复/裁切）；
- 日期按序号倒排（第 1 讲时间最新 → 在列表里排最前）。
	ools/lesson_manifest.json 记录清单。
---

## 第九轮：修复表格内代码块 + 清理旧文章（2026-12-19）

- 语雀导出把 363 个代码块压成了一行并塞进单列表格（| `cpp ... ` |），渲染成普通文字。
  	ools/fix_table_code_blocks.py 从表格中取出代码：利用「换行+缩进变成 2+ 空格」的痕迹恢复换行，
  处理注释行粘连，再用 clang-format（pip 包 clang-format，二进制自带）重新缩进 → 正常 `cpp 代码块。
  涉及 36 个文件、363 个代码块。
- 按用户要求删除旧上传文章：把 source/_posts/course（479 篇自动转换文章）及对应的
  479 张旧封面、source/images/course 移到 _archive/course_20261216/（不在 source 里，不再构建）。
  站点文章 644 → 165（152 讲义 + 13 原有文章）；分类 56 → 34。
- _config.butterfly.yml：	oc.number: false（讲义标题自带编号，目录不再重复编号）。
---

## 第十轮：修复 CSP-J1 文章 404（大小写路径）

- 原因：public/2024/06/20/CSP-J1知识点/ 是首字母大写的（页面链接也是 CSP-J1%E7%9F%A5...），
  但 .deploy_git 的 git 索引里还是旧的 小写 csp-j1知识点/（Windows 不区分大小写，本地看不出问题；
  GitHub Pages 是 Linux 文件系统，大小写敏感 → 404）。
- 修复：在 .deploy_git 里 git rm -r --cached 旧路径 + git add 正确大小写路径（13 个文件被记为 rename），
  commit 并 push。验证 https://1025lwk.github.io/2024/06/20/CSP-J1知识点/ 返回 200。
- 同时把 _config.yml 里写错的 url: https://lwkblog.github.io 改为 https://1025lwk.github.io（真实站点域名）。
---

## 第十一轮（2026-12-20 晚间）

- 语雀导出的 **加粗/标题/公式** 破损修复：	ools/fix_malformed_emphasis.py、ix_round11_remaining.py
  （186 + 58 处：**text **$、**A****B**、**### ...** 等 → <strong>/真标题；不会改动 Python 的 ** 运算符）。
- 所有代码块重新格式化：	ools/format_lesson_code_blocks.py（递归所有文章，clang-format，Tab→空格，410 个 cpp 块）。
- 前缀和文章 5 个超长公式改为 aligned 多行 display；source/_vendor/js/math-fit.js
  自动缩小仍然过宽的行内公式（_config.butterfly.yml inject.bottom 引入）。
- 删除顶级分类「课程讲义」→ 文件夹名直接做顶级分类（C++ 语法基础 / C++ 信奥数学基础 / C++ 竞赛算法…）。
- 删除文章《C++竞赛基础算法 + 数据结构》；用户改名的《经验 & 小技巧》资源目录同步改名。
- 新增：GESP 1~8编程题知识点大全 35 篇（import_gesp_programming.py）、C++ 竞赛算法/数据结构 5 篇
  （import_data_structures.py），并改「基础算法」为 C++ 竞赛算法 的子类。
- 修复分享按钮图标：补上 share.min.css 缺的 iconfont 字体（source/_vendor/css/fonts），
  vendor generator 支持子目录，CSS 路径改为 fonts/…。验证页面 5 个分享图标正常显示。
- 去掉标题前的 🔗 图标：_config.butterfly.yml beautify.enable: false。
- 公告改成「使用指南」；新增 /guide/ 学习导航页 + 菜单「学习导航」；scripts/sitemap.js 生成 sitemap.xml + robots.txt；
  添加 IndexNow key 文件并向 IndexNow 提交 219 个 URL（HTTP 200）。
- 最终：204 篇文章 / 41 分类节点；deploy 9c7eef63。
---

## 第十二轮（2026-12-21 凌晨）

- math-fit.js 重写：旧版把 inline span 的 scrollWidth≈clientWidth+2 误判为溢出，缩小了正常公式（2^{k-1} 变 2-10px）。
  现只对 真正超过栏宽 的 span（比 parentElement.clientWidth）或 block div（scrollWidth>clientWidth）缩放，
  正则公式恢复原大小（速览页 small=0，只有 1 个超大文本公式缩到 10px）。容斥原理页仍 0 溢出。
- 菜单英文字样（Home/Archives/…）改中文（首页/归档/…）—— 所谓“中文重复字样”其实是浏览器双语翻译插件把英文菜单又翻了一遍；
  另加了 <meta name="google" content="notranslate"> 阻止自动翻译。
- 公告 + /guide/ 学习路线改为：C++ 语法基础 → C++ 竞赛算法（基础算法→数据结构）→ CSP/GESP 备考；
  「C++ 信奥数学基础」移到「拓展内容（学有余力再看）」，并注明不是主线。
- 用户新增「天梯赛国奖冲刺篇」17 篇（4 个子文件夹）已导入：分类 天梯赛国奖冲刺篇 → 了解规则/L1/L2/L2~L3，
  	ools/import_tianti.py，本地化 35 张图片，封面/横幅/代码格式化/强调修复。
- 文章 221 篇 / 46 分类；deploy 9511ffab。
---

## 第十三轮（2026-12-21）

- 	ools/spread_lesson_dates.py：把 209 篇讲义的 date 从「同一分钟」改成按学习路线的阶段窗口：
  cpp-syntax 03-01~03-13 → basic-algorithms 03-17~03-25 → data-structures 03-29~04-02 →
  math-foundation 04-06~05-28 → computer-basics 06-01~06-10 → csp-preliminary-mock 06-14~06-23 →
  gesp-objective 06-27~08-17 → gesp-programming 08-21~09-24 → tianti-guojiang 09-28~10-14 →
  enrollment-workflow 10-18~10-22。同一分类在同一个时间段，逐篇间隔 1 天（seq1 最新 → 列表仍按讲课顺序）。
- math-fit.js 加 ?v=2 破缓存（此前旧脚本被浏览器缓存导致「公式仍很小」）。
- 公告 / 学习导航：强调「接下来主要更新 C++ 竞赛算法（基础算法 / 数据结构）」，信奥数学仍为拓展。
- 约定：以后每次上传文章，都要按内容同步修改公告和学习导航。
- deploy 0b496a2c。