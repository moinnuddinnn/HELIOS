"""Install the Command Centre bridge without replacing other Studio pages."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ASSETS = (
    '<link rel="stylesheet" href="/studio/assets/command-centre.css">'
    '<script defer src="/studio/assets/command-centre-build/command-centre.js"></script>'
)
MOUNT = '<div id="cc-root"></div>'
SECTION = '<section id="overview" class="page">'
SNAPSHOT = "  network=data;"
SNAPSHOT_PATCH = (
    SNAPSHOT
    + "\n  window.dispatchEvent(new CustomEvent('helios:network',{detail:data}));"
)
LOCK = "generation++;token='';network=null;research=null;"
LOCK_PATCH = LOCK + "window.dispatchEvent(new Event('helios:lock'));"
REFRESH = "window.addEventListener('helios:refresh',refresh);"


def replace_once(source, before, after):
    if after in source:
        return source
    if source.count(before) != 1:
        raise ValueError(f"Unexpected Studio source near {before!r}; no changes made")
    return source.replace(before, after, 1)


def patch(html, javascript):
    html = replace_once(html, "</head>", ASSETS + "</head>")
    html = replace_once(html, SECTION, SECTION + MOUNT)
    javascript = replace_once(javascript, SNAPSHOT, SNAPSHOT_PATCH)
    javascript = replace_once(javascript, LOCK, LOCK_PATCH)
    javascript = replace_once(
        javascript,
        "setInterval(refresh,3000);",
        REFRESH + "\nsetInterval(refresh,3000);",
    )
    return html, javascript


def main():
    static = ROOT / "helios/studio/static"
    bundle = static / "command-centre-build/command-centre.js"
    if not bundle.is_file():
        raise RuntimeError("Build the React Command Centre before installing it")
    html_path, js_path = static / "index.html", static / "app.js"
    html, javascript = patch(html_path.read_text(), js_path.read_text())
    html_path.write_text(html)
    js_path.write_text(javascript)
    print("Command Centre installed; landing and other pages preserved.")


if __name__ == "__main__":
    main()
