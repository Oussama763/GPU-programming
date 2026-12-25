"""Insert the files in code/ into template.html and write index.html."""
import html
import re
from pathlib import Path

here = Path(__file__).parent
names = {"matmul_ikj.inc": "Add to matmul.cpp", "matmul_fast.inc": "Add to matmul.cpp"}


def figure(match):
    name = match[1]
    code = html.escape((here / "code" / name).read_text().rstrip(), quote=False)
    return (f"<figure><figcaption>{names.get(name, name)}<button>Copy</button></figcaption>"
            f"<pre><code>{code}</code></pre></figure>")


page = re.sub(r"\{\{code:([\w.]+)\}\}", figure, (here / "template.html").read_text())
(here / "index.html").write_text(page)
