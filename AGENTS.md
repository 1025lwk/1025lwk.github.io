# 博客日常部署约定

## 用户说“部署我修改过的文章”时

默认只处理当前工作区里用户已经改好的内容，不要重新安装依赖、重新配置 Git/凭据、重建部署环境、做全站链接审计，也不要轮询等待 GitHub Pages。

1. 先看一眼 `git status --short`，确认本次要提交的改动。
2. 只在可能会影响读者导航或身份信息时检查这两个页面：
   - 学习导航：`source/guide/index.md`
   - 关于我：`source/about/index.md`

   只有当文章总数、分类/课程结构、学习路线、页面链接或作者资质等信息变化时才需要修改它们。纯正文修订、排版、置顶调整、删除未被引用的附件，通常不需要改这两个页面。如果修改了它们，也一起提交部署。
3. 运行快速部署脚本（它会构建、提交并推送 `hexo`，再部署 `main`，最后校验远端提交）：

   ```powershell
   powershell -NoProfile -ExecutionPolicy Bypass -File tools\deploy-blog.ps1 -Message "content: update blog articles"
   ```

   脚本不会等待 GitHub Pages 刷新（通常 30–60 秒自动生效）。除非用户要求确认线上页面或推送/部署失败，不需要再拉取网页逐项验证。
4. 只汇报简短结果：源码提交号、站点提交号、生成文件数；如有必要再说明是否检查了学习导航/关于我。

## 新增或整理文章时

- 先参照同一分类下最新文章的格式补全 front matter，保持字段顺序和引号风格：`title`、`date`、`description`、`categories`、`tags`、`top_img`、`cover`、`permalink`、`mathjax`。
- 封面放入 `source/images/covers/` 并写入 `cover`；固定链接使用新的 `permalink`，不要改动既有文章的地址。
- 标题由 `title` 管理，正文不再重复同名 H1；小节从 `##` 开始，行内公式使用 `$...$`（定界符内不留首尾空格），选择题使用连续的有序列表和缩进的 A–D 选项。
- 文章总数、分类篇数或课程结构变化时，同步更新 `source/guide/index.md` 和 `source/about/index.md` 的篇数与简介。

## 稳定的环境事实

- 仓库有两个分支：`hexo` 是源码，`main` 是 Hexo 生成的静态站点，不要手改 `main`。
- 当前目录就是博客仓库；本机已安装 Node.js 18、npm、Git、Hexo CLI 和依赖。
- `_config.yml` 保留 SSH 部署地址以兼容另一台电脑；本机通过 Git 全局 URL 重写走 HTTPS 和已登录的 Git Credential Manager。
- `.deploy_git/` 是本机的部署缓存，`.gitignore` 已忽略它；不要提交缓存、`public/`、`node_modules/` 或 `db.json`。
- 需要手工排查时再查 `README.md`。不要撤销用户工作区里的未提交改动。
