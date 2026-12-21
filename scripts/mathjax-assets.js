'use strict';
/**
 * MathJax 的 es5 文件里有 `{%` 之类的字符串，直接放在 source 里会被 Hexo 的
 * Nunjucks 标签解析器误伤（tag name expected）。所以在 _config.yml 的 ignore
 * 里跳过 source/mathjax，再由这个 generator 原样发布到 /mathjax/...
 */
var fs = require('fs');
var path = require('path');

hexo.extend.generator.register('mathjax-assets', function () {
  var base = path.join(hexo.source_dir, 'mathjax');
  var routes = [];
  if (!fs.existsSync(base)) return routes;
  (function walk(dir) {
    fs.readdirSync(dir, { withFileTypes: true }).forEach(function (ent) {
      var full = path.join(dir, ent.name);
      if (ent.isDirectory()) return walk(full);
      var rel = path.relative(base, full).split(path.sep).join('/');
      // 读成 Buffer（而不是 Stream）：hexo server 对 Stream 的 route data 序列化不正常
      routes.push({ path: 'mathjax/' + rel, data: fs.readFileSync(full) });
    });
  })(base);
  return routes;
});
