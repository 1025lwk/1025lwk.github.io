# 图片来源与授权 (Image sources)

博客里所有封面/配图现在都存放在仓库内，不再引用第三方图床，避免图片失效后出现 404 占位图。

| 本地文件 | 用途 | 来源 |
| --- | --- | --- |
| `source/img/posts/cpp-algorithm.jpg` | C++竞赛基础算法 + 数据结构 封面 | 原封面 `pic3.zhimg.com/v2-b303c3f2c827888ba652085ced518cda_720w.jpg`（知乎图片 CDN），已转存 |
| `source/img/posts/cpp-syntax.jpg` | C++竞赛语法基础 封面 | 原封面 `r-future.github.io/images/why-do-I-like-cplusplus/cpp-logo.jpg`，已转存 |
| `source/img/posts/codeforces.jpg` | Codeforces 题解 封面 | 原封面 `th.bing.com/th/id/R.8764...`（Bing 缩略图），已转存 |
| `source/img/posts/csp-j1.jpg` | csp-j1知识点 封面 | 原封面 `it.jit.edu.cn/__local/B/97/45/...`，已转存 |
| `source/img/posts/ue5-scene.jpg` | UE5场景制作 封面 | 原封面 `ts1.cn.mm.bing.net/th/id/R-C.9acd...`（Bing 缩略图），已转存 |
| `source/img/posts/pytorch.jpg` | 三篇 PyTorch 文章 封面 | 原封面 `pic1.zhimg.com/v2-5ea151d43c0ebb13546985d225ac256a_1200x500.jpg`，已转存 |
| `source/img/posts/algorithms.jpg` | 算法竞赛模板 / 经验 or 小技巧 封面 | 原封面 `cdn.educba.com/academy/wp-content/uploads/2019/04/Types-of-Algorithms.jpg`，已转存 |
| `source/img/posts/python-syntax.jpg` | Python语法基础 封面（原图已 404，替换） | Unsplash（免费使用许可）<https://unsplash.com/photos/1526379095098-d400fd0bf935> |
| `source/img/posts/python-project.jpg` | Python项目基础 封面（原图已 404，替换） | Unsplash（免费使用许可）<https://unsplash.com/photos/1515879218367-8466d910aaa4> |
| `source/img/posts/unity-control.jpg` | Unity游戏控制基础脚本 封面（原图已 404，替换） | Unsplash（免费使用许可）<https://unsplash.com/photos/1552820728-8b83bb6b773f> |
| `source/images/gallery/wallpaper.jpg` | 相册「壁纸」分组缩略图 | 原缩略图 `i.loli.net/2019/11/10/T7Mu8Aod3egmC4Q.png`，已转存 |
| `source/images/gallery/awards.jpg` | 相册「奖项」分组缩略图 | 原缩略图 `big.justeasy.cn/large/202008/...jpg`，已转存 |
| `source/images/site/default-cover-1.jpg`、`default-cover-2.jpg` | 未设置 cover 的文章默认封面 | 原 `tse2-mm/tse1-mm.cn.bing.net` 缩略图，已转存 |
| `source/images/site/404-bg.jpg` | 404 页面背景 | 原 `i.loli.net/2020/05/19/aKOcLiyPl2JQdFD.png`，已转存 |

补充说明：

- 仍保留远程引用的只有站点头像（`_config.butterfly.yml` 的 `avatar.img`，知乎 CDN），当前访问正常；如果想彻底本地化，把头像下载到 `source/img/avatar.jpg` 再改一行配置即可。
- Unsplash 图片按其许可可免费用于个人站点，无需署名（此处仍保留出处）。
- 所有图片已压缩到最长边 1600px、JPEG 质量 85，仓库体积增加约 1.2 MB。
