# -*- coding: utf-8 -*-
"""Generate a self-hosted Font Awesome CSS from local Font Awesome webfonts.

The webfonts bundled in source/fontawesome/webfonts come from Font Awesome Free
5.15.4.  This script reads the glyph names out of the three webfonts and writes
the matching class -> codepoint rules, so the blog never has to hit a CDN.
"""
import os
from fontTools.ttLib import TTFont

BASE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(BASE)
FONTS = os.path.join(ROOT, 'source', 'fontawesome', 'webfonts')
OUT = os.path.join(ROOT, 'source', 'fontawesome', 'css', 'all.css')

FACES = [
    ('solid', 'fa-solid-900.woff2', 900),
    ('regular', 'fa-regular-400.woff2', 400),
    ('brands', 'fa-brands-400.woff2', 400),
]

# Font Awesome 6 renamed a batch of icons.  Butterfly 4.x targets FA6, so map the
# FA6 names onto the FA5 glyph names that we actually ship.
FA6_ALIASES = {
    'code-compare': 'code-branch',
    'magnifying-glass': 'search',
    'gear': 'cog',
    'gears': 'cogs',
    'house': 'home',
    'xmark': 'times',
    'bars-staggered': 'bars',
    'right-to-bracket': 'sign-in-alt',
    'arrow-right-from-bracket': 'sign-out-alt',
    'trash-can': 'trash-alt',
    'circle-info': 'info-circle',
    'triangle-exclamation': 'exclamation-triangle',
    'up-right-from-square': 'external-link-alt',
    'up-right-and-down-left-from-center': 'expand-arrows-alt',
    'person': 'user',
}

header = """/*!
 * Font Awesome Free 5.15.4 -- self-hosted
 * https://fontawesome.com
 * Fonts: SIL OFL 1.1 -- Icons: CC BY 4.0 -- Code: MIT -- (c) Font Awesome, https://fontawesome.com
 *
 * This file is generated from the webfonts in ../webfonts/ so that the blog
 * works without any third-party CDN (cdn.jsdelivr.net is blocked/unreliable
 * on many Chinese networks, which caused the icon tofu boxes).
 *
 * The @font-face blocks below intentionally expose the legacy "5" family names
 * *and* the "6" family names used by hexo-theme-butterfly, so rules such as
 * `font-family: 'Font Awesome 6 Free'` in the theme keep working.
 */
"""

lines = [header]

lines.append("""@font-face {
  font-family: 'Font Awesome 5 Free';
  font-style: normal;
  font-weight: 400;
  font-display: block;
  src: url('../webfonts/fa-regular-400.woff2') format('woff2');
}
@font-face {
  font-family: 'Font Awesome 5 Free';
  font-style: normal;
  font-weight: 900;
  font-display: block;
  src: url('../webfonts/fa-solid-900.woff2') format('woff2');
}
@font-face {
  font-family: 'Font Awesome 5 Brands';
  font-style: normal;
  font-weight: 400;
  font-display: block;
  src: url('../webfonts/fa-brands-400.woff2') format('woff2');
}
/* @font-face aliases: the theme asks for the FA6 family names. */
@font-face {
  font-family: 'Font Awesome 6 Free';
  font-style: normal;
  font-weight: 400;
  font-display: block;
  src: url('../webfonts/fa-regular-400.woff2') format('woff2');
}
@font-face {
  font-family: 'Font Awesome 6 Free';
  font-style: normal;
  font-weight: 900;
  font-display: block;
  src: url('../webfonts/fa-solid-900.woff2') format('woff2');
}
@font-face {
  font-family: 'Font Awesome 6 Brands';
  font-style: normal;
  font-weight: 400;
  font-display: block;
  src: url('../webfonts/fa-brands-400.woff2') format('woff2');
}
""")

lines.append(""".fa,
.fas,
.far,
.fal,
.fab,
.fa-solid,
.fa-regular,
.fa-brands {
  -moz-osx-font-smoothing: grayscale;
  -webkit-font-smoothing: antialiased;
  display: inline-block;
  font-style: normal;
  font-variant: normal;
  line-height: 1;
  text-rendering: auto;
}
.fas,
.fa-solid {
  font-family: 'Font Awesome 6 Free';
  font-weight: 900;
}
.far,
.fa-regular {
  font-family: 'Font Awesome 6 Free';
  font-weight: 400;
}
.fab,
.fa-brands {
  font-family: 'Font Awesome 6 Brands';
  font-weight: 400;
}
.fal,
.fa-light,
.fat,
.fa-thin {
  font-family: 'Font Awesome 6 Free';
  font-weight: 400;
}
.fa-fw {
  text-align: center;
  width: 1.25em;
}
.fa-spin {
  animation: fa-spin 2s infinite linear;
}
.fa-pulse {
  animation: fa-spin 1s infinite steps(8);
}
.fa-shake {
  animation: fa-shake 1.6s ease-in-out infinite;
}
@keyframes fa-spin {
  0% { transform: rotate(0deg); }
  100% { transform: rotate(360deg); }
}
@keyframes fa-shake {
  0%, 100% { transform: rotate(-10deg); }
  10% { transform: rotate(10deg); }
  20% { transform: rotate(-10deg); }
  30% { transform: rotate(10deg); }
  40% { transform: rotate(-6deg); }
  50% { transform: rotate(6deg); }
  60% { transform: rotate(-3deg); }
  70% { transform: rotate(3deg); }
  80%, 90% { transform: rotate(0deg); }
}
""")

# name -> codepoint per face
codepoints = {}
for key, filename, weight in FACES:
    font = TTFont(os.path.join(FONTS, filename), lazy=True)
    cmap = font.getBestCmap()
    codepoints[key] = {glyph: cp for cp, glyph in cmap.items()}

def emit(names, seen):
    out = []
    for name in sorted(names):
        if name in seen:
            continue
        seen.add(name)
        out.append('.fa-%s:before { content: "\\%04x"; }' % (name, names[name]))
    return out

seen = set()
rules = []
# solid wins, then regular-only, then brands-only
rules += emit(codepoints['solid'], seen)
rules += emit(codepoints['regular'], seen)
rules += emit(codepoints['brands'], seen)

alias_lines = []
for fa6, fa5 in FA6_ALIASES.items():
    if fa6 in seen:
        continue
    if fa5 in codepoints['solid']:
        alias_lines.append('.fa-%s:before { content: "\\%04x"; }' % (fa6, codepoints['solid'][fa5]))
        seen.add(fa6)
    elif fa5 in codepoints['regular']:
        alias_lines.append('.fa-%s:before { content: "\\%04x"; }' % (fa6, codepoints['regular'][fa5]))
        seen.add(fa6)

lines.append("/* FA6 name aliases */\n" + "\n".join(alias_lines) + "\n\n" if alias_lines else "")
lines.append("\n".join(rules) + "\n")

os.makedirs(os.path.dirname(OUT), exist_ok=True)
with open(OUT, 'w', encoding='utf-8', newline='\n') as fh:
    fh.write("".join(lines))

print('faces:', {k: len(v) for k, v in codepoints.items()})
print('rules:', len(rules), 'aliases:', len(alias_lines))
print('written:', OUT, os.path.getsize(OUT), 'bytes')
