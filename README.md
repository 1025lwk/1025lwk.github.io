# 1025's Blog — Hexo 源码

本仓库有两个分支：

| 分支 | 内容 | 说明 |
| --- | --- | --- |
| **`hexo`**（你正在看的这个） | 博客源码：`source/`、`scripts/`、`tools/`、配置文件等 | 写文章、改配置都在这里 |
| **`main`** | `hexo deploy` 生成的静态网站 | GitHub Pages 对外展示，**不要手改** |

## 换电脑 / 新电脑怎么开始

1. 安装 Node.js 18+ 和 Git，并配置好 GitHub SSH key（能 `git clone git@github.com:1025lwk/1025lwk.github.io.git`）。
2. 克隆 **hexo 源码分支**：
   ```
   git clone -b hexo git@github.com:1025lwk/1025lwk.github.io.git blog
   cd blog
   npm install
   ```
3. 写文章放 `source/_posts/`；配置在 `_config.yml`、`_config.butterfly.yml`。
4. 本地预览：`hexo s` → 打开 http://localhost:4000
5. 构建 + 部署（推送到 main）：`hexo g && hexo d`

## 两台电脑之间同步

```
git pull                 # 拉取另一台电脑推的源码
# …写文章、改配置…
hexo g && hexo d         # 构建并部署到 main
git add -A && git commit -m "update" && git push   # 源码也推回 hexo 分支
```

## 日常快速部署（只有文章改动时）

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File tools\deploy-blog.ps1 -Message "content: update articles"
```

脚本会完成 clean、build、提交并推送 `hexo`、同步部署缓存和部署 `main`，最后校验远端提交。GitHub Pages 通常在 30–60 秒后自动刷新，脚本不会轮询等待。

只有文章总数、分类/课程结构、学习路线、页面链接或作者信息可能变化时，才需要检查 [学习导航](source/guide/index.md) 和 [关于我](source/about/index.md)；纯正文修订、排版修复或清理未引用附件通常不需要修改它们。

- `node_modules/`、`public/`、`db.json`、`.deploy_git/`、`_archive/`、`.dsh-tmp/` 不入库（见 `.gitignore`）。
- 部署用的是 `hexo-deployer-git`：它会自己把 `public/` 同步到 `.deploy_git/` 并 push 到 `main`。
- 如果 push 报 `Connection to github.com closed by remote host`，重试一次即可。

## 目录速览

- `source/_posts/` —— 文章（含课程讲义与其图片）
- `scripts/` —— 额外 Hexo 脚本（sitemap、vendor 资源、MathJax 资源、lazy-images）
- `tools/` —— 导入 / 清理 / 封面 / 校验脚本，操作记录见 `tools/COURSE_IMPORT.md`
- `themes/butterfly/` —— 主题（已按配置本地化）
