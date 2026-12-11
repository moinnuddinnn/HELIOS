"""Serve the React introduction and exchange a one-use local access ticket."""

import hmac
import secrets
import threading
import time
from pathlib import Path

from fastapi import Header, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

COOKIE = "helios_welcome_ticket"
COOKIE_PATH = "/welcome/handoff"
TTL = 30
NO_STORE = {"Cache-Control": "no-store"}


def install_landing(app, token, root):
    """Keep existing dashboards and APIs intact; add only entry routes."""
    dist = Path(root) / "frontend/landing/dist"
    tickets = {}
    lock = threading.Lock()
    if (dist / "assets").is_dir():
        app.mount(
            "/welcome/assets",
            StaticFiles(directory=dist / "assets"),
            name="welcome-assets",
        )

    @app.get("/", include_in_schema=False)
    @app.get("/welcome", include_in_schema=False)
    def welcome():
        if not (dist / "index.html").is_file():
            return FileResponse(
                Path(__file__).resolve().parents[1] / "studio/static/index.html",
                headers=NO_STORE,
            )
        return FileResponse(dist / "index.html", headers=NO_STORE)

    @app.get("/welcome/profile.json", include_in_schema=False)
    def profile():
        if not (dist / "profile.json").is_file():
            return JSONResponse({}, headers=NO_STORE)
        return FileResponse(
            dist / "profile.json", media_type="application/json", headers=NO_STORE
        )

    @app.post("/welcome/auth", include_in_schema=False)
    def authenticate(request: Request, x_helios_token: str = Header(default="")):
        if not hmac.compare_digest(x_helios_token.encode(), token.encode()):
            raise HTTPException(401, "Invalid operator token", headers=NO_STORE)
        now = time.monotonic()
        with lock:
            for key in list(tickets):
                if tickets[key] <= now:
                    del tickets[key]
            if len(tickets) >= 128:
                raise HTTPException(429, "Too many pending tickets", headers=NO_STORE)
            ticket = secrets.token_urlsafe(32)
            tickets[ticket] = now + TTL
        response = JSONResponse({"status": "ok"}, headers=NO_STORE)
        response.set_cookie(
            COOKIE,
            ticket,
            max_age=TTL,
            httponly=True,
            secure=request.url.scheme == "https",
            samesite="strict",
            path=COOKIE_PATH,
        )
        return response

    @app.post(COOKIE_PATH, include_in_schema=False)
    def handoff(request: Request, x_helios_handoff: str = Header(default="")):
        if x_helios_handoff != "1":
            raise HTTPException(403, "Missing handoff header", headers=NO_STORE)
        with lock:
            expiry = tickets.pop(request.cookies.get(COOKIE, ""), None)
        valid = expiry is not None and expiry > time.monotonic()
        response = JSONResponse(
            {"token": token}
            if valid
            else {"detail": "Access ticket expired or missing"},
            status_code=200 if valid else 401,
            headers=NO_STORE,
        )
        response.delete_cookie(
            COOKIE,
            path=COOKIE_PATH,
            httponly=True,
            samesite="strict",
            secure=request.url.scheme == "https",
        )
        return response
