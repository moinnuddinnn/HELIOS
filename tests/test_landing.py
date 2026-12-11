"""Public landing page and one-time operator handoff checks."""

from fastapi import FastAPI
from fastapi.testclient import TestClient

from helios.landing.routes import COOKIE, COOKIE_PATH, install_landing

TOKEN = "test-only-operator-token-for-landing"
HEADERS = {"X-Helios-Token": TOKEN}
HANDOFF = {"X-Helios-Handoff": "1"}


def make_client(tmp_path):
    dist = tmp_path / "frontend/landing/dist"
    (dist / "assets").mkdir(parents=True)
    (dist / "index.html").write_text("HELIOS landing")
    (dist / "profile.json").write_text('{"githubUrl":"https://github.com/example"}')
    (dist / "assets/app.js").write_text("console.log('hello')")
    app = FastAPI()
    install_landing(app, TOKEN, tmp_path)
    return TestClient(app)


def test_landing_routes(tmp_path):
    client = make_client(tmp_path)
    assert client.get("/").text == "HELIOS landing"
    assert client.get("/welcome").status_code == 200
    assert client.get("/welcome/assets/app.js").status_code == 200
    assert client.get("/welcome/profile.json").status_code == 200


def test_invalid_auth(tmp_path):
    client = make_client(tmp_path)
    assert client.post("/welcome/auth").status_code == 401
    assert client.post(COOKIE_PATH, headers=HANDOFF).status_code == 401


def test_single_use(tmp_path):
    client = make_client(tmp_path)
    response = client.post("/welcome/auth", headers=HEADERS)
    assert response.status_code == 200
    assert TOKEN not in response.text
    cookie = response.headers["set-cookie"]
    assert "HttpOnly" in cookie and "SameSite=strict" in cookie
    ticket = client.cookies.get(COOKIE)
    assert client.post(COOKIE_PATH).status_code == 403
    result = client.post(COOKIE_PATH, headers=HANDOFF)
    assert result.json() == {"token": TOKEN}
    assert result.headers["cache-control"] == "no-store"
    client.cookies.set(COOKIE, ticket, path=COOKIE_PATH)
    assert client.post(COOKIE_PATH, headers=HANDOFF).status_code == 401


def test_expired_ticket(tmp_path, monkeypatch):
    client = make_client(tmp_path)
    monkeypatch.setattr("helios.landing.routes.time.monotonic", lambda: 1)
    assert client.post("/welcome/auth", headers=HEADERS).status_code == 200
    monkeypatch.setattr("helios.landing.routes.time.monotonic", lambda: 32)
    assert client.post(COOKIE_PATH, headers=HANDOFF).status_code == 401
