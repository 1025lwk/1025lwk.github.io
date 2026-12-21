'use strict';
/**
 * Minimal sitemap.xml + robots.txt generators (the hexo-generator-sitemap
 * plugin is not installed).  Helps search engines discover all 200+ lesson pages.
 */
var base = (hexo.config.url || '').replace(/\/+$/, '');

function esc(s) {
  return String(s).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;');
}

hexo.extend.generator.register('sitemap', function (locals) {
  var rows = [];
  var posts = locals.posts.sort('-date');
  posts.forEach(function (p) {
    var d = p.updated || p.date;
    var loc = p.permalink.replace(/&/g, '%26');
    rows.push('  <url><loc>' + esc(loc) + '</loc><lastmod>' + d.toISOString() + '</lastmod><priority>0.8</priority></url>');
  });
  locals.pages.forEach(function (p) {
    var d = p.updated || p.date;
    rows.push('  <url><loc>' + esc(p.permalink) + '</loc><lastmod>' + d.toISOString() + '</lastmod><priority>0.5</priority></url>');
  });
  ['categories/', 'tags/', 'archives/'].forEach(function (p) {
    rows.push('  <url><loc>' + esc(base + '/' + p) + '</loc><priority>0.4</priority></url>');
  });
  var xml = '<?xml version="1.0" encoding="UTF-8"?>\n<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">\n' + rows.join('\n') + '\n</urlset>\n';
  return { path: 'sitemap.xml', data: xml };
});

hexo.extend.generator.register('robots-txt', function () {
  var txt = 'User-agent: *\nAllow: /\n\nSitemap: ' + base + '/sitemap.xml\n';
  return { path: 'robots.txt', data: txt };
});
