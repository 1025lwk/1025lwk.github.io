'use strict';
/**
 * 第三方 JS/CSS（fancybox、pjax、canvas 特效、typed、fireworks…）放在 source/_vendor 下，
 * 由这个 generator 原样发布为 /js/vendor/* 与 /css/vendor/*。
 *
 * 为什么不用默认的 source 处理：这些压缩后的脚本经过 Hexo 的渲染管线时会被意外改写
 * （压缩后的内容末尾会被追加一段片段，导致 SyntaxError，导致所有特效失效）。
 * 用 generator 返回原始 Buffer 可以绕开那一步，保证字节完全一致。
 *
 * 子目录也会递归处理（例如 css/vendor/fonts/iconfont.woff —— 分享按钮的图标字体）。
 */
var fs = require('fs');
var path = require('path');

function walk(dir, prefix, kind, routes) {
  fs.readdirSync(dir).forEach(function (name) {
    var full = path.join(dir, name);
    var st;
    try { st = fs.statSync(full); } catch (e) { return; }
    if (st.isDirectory()) {
      walk(full, prefix + name + '/', kind, routes);
      return;
    }
    routes.push({ path: kind + '/vendor/' + prefix + name, data: fs.readFileSync(full) });
  });
}

hexo.extend.generator.register('vendor-assets', function () {
  var base = path.join(hexo.source_dir, '_vendor');
  var routes = [];
  if (!fs.existsSync(base)) return routes;
  ['js', 'css'].forEach(function (kind) {
    var dir = path.join(base, kind);
    if (!fs.existsSync(dir)) return;
    walk(dir, '', kind, routes);
  });
  return routes;
});
