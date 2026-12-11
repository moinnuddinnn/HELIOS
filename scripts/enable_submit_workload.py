"""Mount the React submission page while preserving the existing Studio API."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ASSETS = (
    '<link rel="stylesheet" href="/studio/assets/submit-workload.css">'
    '<script defer src="/studio/assets/submit-workload-build/submit-workload.js"></script>'
)
SECTION = '<section id="submit" class="page" hidden>'
MOUNT = '<div id="sw-root"></div>'
AUTH = "e.preventDefault();generation++;token=$('token').value.trim();"
AUTH_PATCH = (
    "e.preventDefault();generation++;"
    "window.dispatchEvent(new Event('helios:workload-session-reset'));"
    "token=$('token').value.trim();"
)
BRIDGE = """window.addEventListener('helios:workload-request',event=>{
  event.preventDefault();
  const {action,spec,resolve,reject}=event.detail;
  const paths={preview:'/fusion/preview',submit:'/tasks'};
  if(!Object.hasOwn(paths,action)||!token||$('connection').textContent!=='Connected'){
    reject(new Error('Connect to HELIOS before submitting or previewing.'));return;
  }
  const g=generation;
  api(paths[action],{method:'POST',body:JSON.stringify(spec)}).then(result=>{
    if(g!==generation){reject(new Error('Session changed'));return;}
    resolve(result);
    if(action==='submit')refresh();
  }).catch(error=>{
    if(g!==generation){reject(new Error('Session changed'));return;}
    reject(error);
  });
});"""


def replace_once(source, before, after):
    if after in source:
        return source
    if source.count(before) != 1:
        raise ValueError(f"Unexpected Studio source near {before!r}; no changes made")
    return source.replace(before, after, 1)


def patch(html, javascript):
    if "helios:network" not in javascript or "helios:lock" not in javascript:
        raise ValueError("Install the Command Centre integration first")
    html = replace_once(html, "</head>", ASSETS + "</head>")
    html = replace_once(html, SECTION, SECTION + MOUNT)
    javascript = replace_once(javascript, AUTH, AUTH_PATCH)
    javascript = replace_once(
        javascript,
        "setInterval(refresh,3000);",
        BRIDGE + "\nsetInterval(refresh,3000);",
    )
    return html, javascript


def main():
    static = ROOT / "helios/studio/static"
    bundle = static / "submit-workload-build/submit-workload.js"
    if not bundle.is_file():
        raise RuntimeError("Build the React Submit Workload page before installing it")
    html_path, js_path = static / "index.html", static / "app.js"
    html, javascript = patch(html_path.read_text(), js_path.read_text())
    html_path.write_text(html)
    js_path.write_text(javascript)
    print(
        "Submit Workload installed; landing, Command Centre and other pages preserved."
    )


if __name__ == "__main__":
    main()
