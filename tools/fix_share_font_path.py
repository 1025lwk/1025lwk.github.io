# -*- coding: utf-8 -*-
"""share.min.css lived in /css/vendor/ and pointed at ../fonts/iconfont.* →
/css/fonts/...  But the generator publishes everything under /css/vendor/.
Rewrite the font URLs to the sibling `fonts/` folder."""
from pathlib import Path

p = Path(__file__).resolve().parents[1] / "source" / "_vendor" / "css" / "share.min.css"
t = p.read_text(encoding="utf-8")
n = t.count('"../fonts/')
t = t.replace('"../fonts/', '"fonts/')
p.write_text(t, encoding="utf-8", newline="\n")
print("replaced", n)
