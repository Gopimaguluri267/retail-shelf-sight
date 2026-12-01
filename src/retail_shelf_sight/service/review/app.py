"""The review app: the review queue, one page per clip with its video, images and the model's answers,
verdict buttons, and a daily summary. Pages are Jinja2 templates (templates/, escaped automatically)
with one stylesheet (static/style.css).

Every page asks for the review password (HTTP basic auth, any user name; the password from
REVIEW_PASSWORD or review.password_env), and the app refuses to start without one: its pages show
unblurred people. Only the stylesheet is served without it.
"""

import json
import logging
import os
import secrets
import shutil
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

from fastapi import Depends, FastAPI, Form, HTTPException, Request
from fastapi.responses import FileResponse, HTMLResponse, RedirectResponse
from fastapi.security import HTTPBasic, HTTPBasicCredentials
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from .. import retention
from ..config import Config, load
from ..db import VERDICTS, Database, today_utc

HERE = Path(__file__).parent
log = logging.getLogger(__name__)
LABELS = {"concealment": "Concealment", "possible": "Possible", "normal": "Normal shopping", "cant_tell": "Can't tell"}
QUEUE_ROUTES = ("alert", "review_queue", "audit")
MIN_PASSWORD_LEN = 12
NO_SIGNAL_AFTER = timedelta(minutes=2)  # live camera without a heartbeat for this long
STALE_SEGMENTS_AFTER = timedelta(minutes=20)  # segments mode: no new recording for this long


def review_password(cfg: Config) -> str:
    """The review password, or an error saying how to set one."""
    var = cfg.review.get("password_env", "REVIEW_PASSWORD")
    password = os.environ.get(var, "")
    if len(password) < MIN_PASSWORD_LEN:
        raise RuntimeError(
            f"the review app needs a password of at least {MIN_PASSWORD_LEN} characters in the {var} "
            f"environment variable (it shows unblurred people)"
        )
    return password


def templates() -> Jinja2Templates:
    t = Jinja2Templates(directory=HERE / "templates")
    t.env.globals |= {"labels": LABELS, "queue_routes": QUEUE_ROUTES, "verdicts": VERDICTS}
    t.env.filters["minute"] = lambda iso: (iso or "")[:16].replace("T", " ")  # 2026-01-31 10:05
    t.env.filters["second"] = lambda iso: (iso or "")[:19].replace("T", " ")
    return t


def create_app(cfg: Config | None = None) -> FastAPI:
    cfg = cfg or load(expand_secrets=False)
    db = Database(cfg.db_path)
    password = review_password(cfg)
    security = HTTPBasic(auto_error=False)
    pages = templates()

    def auth(cred: HTTPBasicCredentials | None = Depends(security)) -> str:
        if cred is None or not secrets.compare_digest(cred.password.encode(), password.encode()):
            raise HTTPException(401, headers={"WWW-Authenticate": "Basic"})
        return cred.username

    # Every route needs the password; a route added later can't forget it. Mounts (the stylesheet) don't.
    app = FastAPI(title="Review", dependencies=[Depends(auth)], docs_url=None, redoc_url=None, openapi_url=None)
    app.mount("/static", StaticFiles(directory=HERE / "static"), name="static")
    retention.start(cfg, db)

    def render(request: Request, name: str, title: str, **context) -> HTMLResponse:
        return pages.TemplateResponse(request, name, {"title": title, **context})

    @app.get("/", response_class=HTMLResponse)
    def queue(request: Request):
        intro = "Alerts first, then the review queue by score, then random audit windows. An alert only ever means “go offer help”."
        return render(
            request, "list.html", "Review queue", heading="To review", intro=intro, clips=db.queue(QUEUE_ROUTES)
        )

    @app.get("/labelled", response_class=HTMLResponse)
    def labelled(request: Request):
        routes = (*QUEUE_ROUTES, "drop", "not_judged", "over_budget")
        clips = [c for c in db.queue(routes, unlabelled_only=False) if c["verdict"]]
        return render(request, "list.html", "Labelled", heading="Labelled", intro="", clips=clips)

    @app.get("/clip/{clip_id}", response_class=HTMLResponse)
    def clip(request: Request, clip_id: int):
        c, ans, history = db.clip(clip_id)
        if c is None:
            raise HTTPException(404)
        return render(
            request,
            "clip.html",
            f"Clip {clip_id}",
            c=c,
            group=list(json.loads(c["group_json"] or "{}")),
            answers=json.loads(ans["answers_json"]) if ans else [],
            history=history,
            sent_sheet=(cfg.data_dir / c["dir"] / "sent_sheet.jpg").exists(),
        )

    @app.post("/clip/{clip_id}/label")
    def label(clip_id: int, verdict: str = Form(...), note: str = Form(""), user: str = Depends(auth)):
        if verdict not in VERDICTS:
            raise HTTPException(400, "unknown verdict")
        db.add_label(clip_id, verdict, note.strip(), user)
        log.info("clip %d labelled %s by %s", clip_id, verdict, user)
        nxt = next((c["id"] for c in db.queue(QUEUE_ROUTES) if c["id"] != clip_id), None)
        return RedirectResponse(f"/clip/{nxt}" if nxt else "/", status_code=303)

    @app.get("/summary", response_class=HTMLResponse)
    def summary(request: Request, day: str | None = None):
        day = day or today_utc()
        try:
            date.fromisoformat(day)
        except ValueError:
            raise HTTPException(400, "day must be YYYY-MM-DD") from None
        s = db.summary(day)
        now = datetime.now(UTC)
        free_gb = shutil.disk_usage(cfg.data_dir).free / 1e9
        return render(
            request,
            "summary.html",
            "Today",
            day=day,
            live=[r | {"silent": datetime.fromisoformat(r["utc"]) < now - NO_SIGNAL_AFTER} for r in s["live"]],
            cameras=s["cameras"],
            stale=[
                r["camera"]
                for r in s["cameras"]
                if r["last_segment"] and datetime.fromisoformat(r["last_segment"]) < now - STALE_SEGMENTS_AFTER
            ],
            routes=sorted(s["routes"].items()),
            reviewed=list(s["labels"].items()),
            alerts=list(s["alerts"].items()),
            spend=s["spend"],
            budget=cfg.judge.get("daily_budget_usd", 0),
            free_gb=round(free_gb),
            low_disk=free_gb < cfg.worker.get("min_free_gb", 5),
        )

    @app.get("/files/{path:path}")
    def files(path: str):
        full = (cfg.data_dir / path).resolve()
        if not full.is_relative_to(cfg.clips_dir.resolve()) or not full.is_file():
            raise HTTPException(404)
        return FileResponse(full)

    return app
