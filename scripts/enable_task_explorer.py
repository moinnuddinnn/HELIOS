"""Install the Task Explorer without replacing the existing Studio pages."""

import hashlib
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SECTION = '<section id="tasks" class="page" hidden>'
MOUNT = '<div id="te-root"></div>'
MARKER = "<!-- HELIOS task-explorer assets -->"
END = "<!-- /HELIOS task-explorer assets -->"
BRIDGE = """window.addEventListener('helios:task-verify',event=>{
  event.preventDefault();
  const {resolve,reject}=event.detail;
  if(!token||$('connection').textContent!=='Connected'){
    reject(new Error('Connect to HELIOS before checking evidence.'));return;
  }
  const g=generation;
  api('/studio/ledger/live').then(result=>{
    if(g!==generation){reject(new Error('Session changed'));return;}
    resolve(result);
  }).catch(error=>reject(g===generation?error:new Error('Session changed')));
});
"""


def patch(html, javascript, version):
    if not all(
        event in javascript
        for event in ("helios:network", "helios:lock", "helios:refresh")
    ):
        raise ValueError("Install Command Centre first")
    if "helios:task-verify" not in javascript:
        javascript += "\n" + BRIDGE
    assets = (
        MARKER
        + f'<link rel="stylesheet" href="/studio/assets/task-explorer.css?v={version}">'
        + f'<script defer src="/studio/assets/task-explorer-build/task-explorer.js?v={version}"></script>'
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
            raise ValueError("Unexpected Task Explorer section")
        html = html.replace(SECTION, SECTION + MOUNT, 1)
    js_version = hashlib.sha256(javascript.encode()).hexdigest()[:12]
    html, count = re.subn(
        r'src="/studio/assets/app\.js(?:\?[^\"]*)?"',
        f'src="/studio/assets/app.js?v={js_version}"',
        html,
    )
    if count != 1:
        raise ValueError("Unexpected Studio app.js reference")
    return html, javascript


def main():
    static = ROOT / "helios/studio/static"
    bundle = static / "task-explorer-build/task-explorer.js"
    css = static / "task-explorer.css"
    if not bundle.is_file():
        raise RuntimeError("Build Task Explorer before installing it")
    version = hashlib.sha256(bundle.read_bytes() + css.read_bytes()).hexdigest()[:12]
    html, js = static / "index.html", static / "app.js"
    updated, bridge = patch(html.read_text(), js.read_text(), version)
    js.write_text(bridge)
    html.write_text(updated)
    print(
        "Task Explorer installed; existing pages preserved; versioned verification bridge enabled."
    )


if __name__ == "__main__":
    main()
