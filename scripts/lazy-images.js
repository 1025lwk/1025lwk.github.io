'use strict';
/**
 * 给文章正文里的 <img> 加上 loading="lazy" / decoding="async"，
 * 让长文章（特别是含几十张插图的课件）打开时不必一次加载全部图片。
 * 只改文章内容里的 <img>，不影响主题模板本身的结构与样式。
 */
hexo.extend.filter.register('after_post_render', function (data) {
  ['content', 'excerpt', 'more'].forEach(function (key) {
    var v = data[key];
    if (typeof v !== 'string' || v.indexOf('<img') === -1) return;
    data[key] = v.replace(/<img\b(?![^>]*\bloading=)/g, '<img loading="lazy" decoding="async"');
  });
  return data;
});
