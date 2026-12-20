/* Fit only the formulas that really are wider than the reading column.
   Earlier version compared scrollWidth with clientWidth for inline-block wrappers;
   their scrollWidth is ~clientWidth+2 by design (padding/rounding), so normal
   small formulas were shrunk to a few pixels.  Now:
     - inline span.mathjax-overflow → compare with the parent column width
     - display div.mathjax-overflow → compare scrollWidth with clientWidth
*/
(function () {
  function shrink(el, limit, target) {
    var guard = 0;
    while (target > limit + 2 && guard < 10) {
      var fs = parseFloat(window.getComputedStyle(el).fontSize) || 16;
      var ratio = limit / target;
      var next = fs * Math.min(0.95, ratio * 0.98);
      if (next < 6) next = 6;
      if (next >= fs) next = fs * 0.95;
      el.style.fontSize = next.toFixed(2) + 'px';
      guard++;
      target = el.scrollWidth;
    }
  }

  function fit() {
    var nodes = document.querySelectorAll('.mathjax-overflow');
    for (var i = 0; i < nodes.length; i++) {
      var w = nodes[i];
      if (w.tagName === 'SPAN') {
        var parent = w.parentElement;
        var pw = parent ? parent.clientWidth : 0;
        if (pw > 40 && w.scrollWidth > pw + 2) shrink(w, pw, w.scrollWidth);
      } else {
        if (w.clientWidth > 0 && w.scrollWidth > w.clientWidth + 2) shrink(w, w.clientWidth, w.scrollWidth);
      }
    }
  }

  function schedule() {
    setTimeout(fit, 400);
    setTimeout(fit, 1500);
    setTimeout(fit, 3500);
    setTimeout(fit, 6000);
  }
  if (document.readyState === 'complete') schedule();
  else window.addEventListener('load', schedule);
  document.addEventListener('pjax:complete', schedule);
})();
