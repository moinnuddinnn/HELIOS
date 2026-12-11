"""Install the entry page without replacing the existing dashboard files."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    app_path = ROOT / "helios/studio/app.py"
    html_path = ROOT / "helios/studio/static/index.html"
    app = app_path.read_text()
    html = html_path.read_text()
    root_route = '    @app.get("/", include_in_schema=False)\n'
    marker = "    install_landing(app, token, root)\n"
    if marker not in app:
        if app.count(root_route) != 1 or app.count("    return app\n") != 1:
            raise RuntimeError("Unexpected Studio layout; no changes made")
        imports = "from helios.ledger.evidence import validate_task\n"
        if app.count(imports) != 1:
            raise RuntimeError("Unexpected Studio imports; no changes made")
        app = app.replace(root_route, "", 1)
        app = app.replace(
            imports, "from helios.landing.routes import install_landing\n" + imports, 1
        )
        app = app.replace("    return app\n", marker + "    return app\n", 1)
    script = '<script src="/studio/assets/landing-handoff.js" defer></script>'
    if script not in html:
        if html.count("</head>") != 1:
            raise RuntimeError("Unexpected Studio HTML; no changes made")
        html = html.replace("</head>", script + "</head>", 1)
    compile(app, str(app_path), "exec")
    app_path.write_text(app)
    html_path.write_text(html)
    print("HELIOS landing installed. Existing /studio and /fusion preserved.")


if __name__ == "__main__":
    main()
