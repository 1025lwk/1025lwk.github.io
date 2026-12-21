Font Awesome Free 5.15.4 — vendored copy
========================================

Why is this here?
-----------------
hexo-theme-butterfly loads the icon font from cdn.jsdelivr.net by default:

    <link rel="stylesheet" href="https://cdn.jsdelivr.net/npm/@fortawesome/fontawesome-free/css/all.min.css">

When that request is blocked or times out (jsDelivr is unreliable / often
unreachable from mainland China), every Font Awesome glyph degrades to the
browser's "missing glyph" box (the ☒ seen before headings and on the dashed
horizontal rules).  This folder ships the stylesheet *and* the webfonts
locally so the icons never depend on a third-party CDN.

Contents
--------
* webfonts/fa-solid-900.woff2     (Font Awesome Free 5.15.4, SIL OFL 1.1)
* webfonts/fa-regular-400.woff2   (Font Awesome Free 5.15.4, SIL OFL 1.1)
* webfonts/fa-brands-400.woff2    (Font Awesome Free 5.15.4, SIL OFL 1.1)
* css/all.css                     generated from the glyph tables of the
                                  three webfonts above (see tools/)

The CSS exposes both the legacy "Font Awesome 5 *" family names and the
"Font Awesome 6 *" family names that hexo-theme-butterfly references in
its own stylesheet (`.fontawesomeIcon`), so the theme keeps working
unchanged.  A handful of Font Awesome 6 icon names that do not exist in the
5.15 glyph set (for example `fa-code-compare`) are aliased to the closest
5.x glyph.

How to switch to a different version
------------------------------------
1. Drop the new woff2 files into webfonts/ (same file names).
2. Run `python tools/generate-fontawesome-css.py` to rebuild css/all.css.
3. `hexo clean && hexo generate`.

Licensing
---------
Font Awesome Free is free for commercial use.
  * Fonts: SIL OFL 1.1 — https://scripts.sil.org/OFL
  * Icons: CC BY 4.0 — https://creativecommons.org/licenses/by/4.0/
  * Code:  MIT — https://opensource.org/licenses/MIT
Copyright Font Awesome — https://fontawesome.com
