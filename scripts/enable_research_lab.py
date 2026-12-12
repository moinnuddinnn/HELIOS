"""Install the Research Laboratory without replacing existing Studio pages."""

import hashlib
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SECTION = '<section id="research" class="page" hidden>'
MOUNT = '<div id="rl-root"></div>'
MARKER = "<!-- HELIOS research-lab assets -->"
END = "<!-- /HELIOS research-lab assets -->"
IMPORT = "from helios.studio.research_v2 import install_research"
CALL = "    install_research(app, authorize, root)\n"
BRIDGE = """window.addEventListener('helios:research-v2-request',event=>{
  event.preventDefault();
  const {resolve,reject}=event.detail;
  if(!token||$('connection').textContent!=='Connected'){
    reject(new Error('Connect to HELIOS before loading research.'));return;
  }
  const g=generation;
  api('/studio/research/v2').then(result=>{
    if(g!==generation){reject(new Error('Session changed'));return;}
    resolve(result);
  }).catch(error=>reject(g===generation?error:new Error('Session changed')));
});
"""


def patch(html, javascript, backend, version):
    """Return patched source; fail before modifying any files on unknown layout."""
    if not all(
        event in javascript
        for event in ("helios:network", "helios:lock", "helios:refresh")
    ):
        raise ValueError("Install Command Centre first")
    if "helios:research-v2-request" not in javascript:
        javascript += "\n" + BRIDGE
    assets = (
        MARKER
        + f'<link rel="stylesheet" href="/studio/assets/research-lab.css?v={version}">'
        + f'<script defer src="/studio/assets/research-lab-build/research-lab.js?v={version}"></script>'
        + END
    )
    if MARKER in html:
        start = html.index(MARKER)
        stop = html.index(END, start) + len(END)
        html = html[:start] + assets + html[stop:]
    else:
        if html.count("</head>") != 1:
            raise ValueError("Unexpected Studio head")
        html = html.replace("</head>", assets + "</head>", 1)
    if MOUNT not in html:
        if html.count(SECTION) != 1:
            raise ValueError("Unexpected Research Laboratory section")
        html = html.replace(SECTION, SECTION + MOUNT, 1)
    js_version = hashlib.sha256(javascript.encode()).hexdigest()[:12]
    html, count = re.subn(
        r'src="/studio/assets/app\.js(?:\?[^\"]*)?"',
        f'src="/studio/assets/app.js?v={js_version}"',
        html,
    )
    if count != 1:
        raise ValueError("Unexpected Studio app.js reference")
    if IMPORT not in backend:
        marker = "from helios.ledger.evidence import validate_task"
        if backend.count(marker) != 1:
            raise ValueError("Unexpected Studio backend imports")
        backend = backend.replace(marker, marker + "\n" + IMPORT, 1)
    if CALL not in backend:
        marker = "    return app\n"
        if backend.count(marker) != 1:
            raise ValueError("Unexpected Studio application factory")
        backend = backend.replace(marker, CALL + marker, 1)
    compile(backend, "helios/studio/app.py", "exec")
    return html, javascript, backend


def main():
    static = ROOT / "helios/studio/static"
    bundle = static / "research-lab-build/research-lab.js"
    css = static / "research-lab.css"
    if not bundle.is_file():
        raise RuntimeError("Build Research Laboratory before installing it")
    version = hashlib.sha256(bundle.read_bytes() + css.read_bytes()).hexdigest()[:12]
    html, js, backend = (
        static / "index.html",
        static / "app.js",
        static.parent / "app.py",
    )
    updated = patch(html.read_text(), js.read_text(), backend.read_text(), version)
    for path, content in zip((html, js, backend), updated, strict=True):
        path.write_text(content)
    print(
        "Research Laboratory installed; all other pages preserved; authenticated reports enabled."
    )


if __name__ == "__main__":
    main()
