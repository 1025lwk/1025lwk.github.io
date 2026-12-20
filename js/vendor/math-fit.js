/* Shrink overly-wide inline formulas so they fit the column instead of showing
   a horizontal scrollbar (the blue "stretched" bar under long formulas). */
(function () {
  function fit() {
    var nodes = document.querySelectorAll('.mathjax-overflow');
    for (var i = 0; i < nodes.length; i++) {
      var w = nodes[i];
      var guard = 0;
      while (w.clientWidth > 0 && w.scrollWidth > w.clientWidth + 2 && guard < 8) {
        var fs = parseFloat(window.getComputedStyle(w).fontSize) || 16;
        w.style.fontSize = (fs * 0.9).toFixed(2) + 'px';
        guard++;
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
