"""Replay one recorded video through the whole pipeline, as if a camera were streaming it, without the
app: track, trigger, cut clips, build face-blurred images and, with send=True, judge them; then write
a report page. For checking the pipeline on a camera's footage before going live, or after changing it.

Without send nothing leaves this machine: check the contact sheets in <out>/sheets/ by eye first.
Output in <out> (default data/replay/<video name>/): table.pkl (tracking, reused on reruns),
clips.json, dropped.json, clips/<clip>/ (boxes and images), sheets/, results.json (answers,
resumable), report.html.
"""

import json
import time
from pathlib import Path

import pandas as pd
from jinja2 import Environment, FileSystemLoader, select_autoescape

from ..judge import verdict
from ..judge.client import openrouter_balance
from ..judge.prompt import STORE
from ..pipeline import clips as cl
from ..pipeline import face_blur, pose
from ..pipeline.tracking import TRACKER, track_video
from ..pipeline.zones import Zones


def run(
    video: Path,
    zones: Zones | None,
    out: Path | None = None,
    send: bool = False,
    provider: str = "together",
    max_spend: float = 0.30,
    store: str = STORE,
    tracker: str = TRACKER,
) -> Path:
    """Returns the report page. `max_spend` (USD) counts earlier interrupted runs on the same video."""
    out = out or Path("data") / "replay" / video.stem
    out.mkdir(parents=True, exist_ok=True)
    model = pose.load_pose_model()
    device = pose.default_device()
    table_path = out / "table.pkl"
    if table_path.exists():
        table, meta = pd.read_pickle(table_path), json.loads((out / "meta.json").read_text())
    else:
        t0 = time.time()
        table, fps, duration = track_video(video, model, tracker)
        meta = {"fps": fps, "duration": duration, "tracker": tracker, "track_seconds": round(time.time() - t0)}
        table.to_pickle(table_path)
        (out / "meta.json").write_text(json.dumps(meta))
    print(
        f"{video.name}: {meta['duration']:.0f} s, {table.track_id.nunique()} track IDs (tracked in {meta['track_seconds']} s)"
    )

    clips, _, dropped = cl.find_clips(table, meta["duration"], zones)
    (out / "dropped.json").write_text(json.dumps(dropped, indent=1))
    print(f"trigger: {'shelf zones' if zones else 'arm reach (no zones)'}; {len(clips)} clips; {len(dropped)} dropped")

    faces = face_blur.load_face_detector()
    blur = lambda f: face_blur.blur_heads(f, model, faces, device)  # noqa: E731
    (out / "sheets").mkdir(exist_ok=True)
    built = {}
    for c in clips:
        info = cl.build_images(c, table, video, out / "clips" / c.id, blur)
        if info["status"] == "ready":
            cl.contact_sheet(info["images"], out / "sheets" / f"{c.id}.jpg")
        built[c.id] = info
    (out / "clips.json").write_text(
        json.dumps(
            [
                {**c.__dict__, "id": c.id, **{k: built[c.id][k] for k in ("status", "person_height_px", "kind")}}
                for c in clips
            ],
            indent=1,
        )
    )
    print(
        {s: sum(b["status"] == s for b in built.values()) for s in ("ready", "too_small")},
        f"| contact sheets in {out / 'sheets'}",
    )

    results_path = out / "results.json"
    results = json.loads(results_path.read_text()) if results_path.exists() else {}
    if send:
        chat = verdict.judge_chat(providers=[provider])
        spent = sum(r["cost"] for r in results.values())
        for c in clips:
            info = built[c.id]
            if info["status"] != "ready" or (c.id in results and results[c.id]["images"] == info["images"]):
                continue
            if spent >= max_spend:
                print(f"stopped at {max_spend} USD")
                break
            r = verdict.judge(info, info["kind"], chat, store=store)
            spent += r["cost"]
            results[c.id] = {"images": info["images"], **r}
            results_path.write_text(json.dumps(results, indent=1))
            print(
                f"{time.strftime('%H:%M:%S')} {c.id}: {r['route']} ({[x.get('verdict', 'invalid') for x in r['answers']]}), "
                f"{r['cost']:.4f} USD, run total {spent:.4f}"
            )
        print(f"balance {openrouter_balance()}")

    rows = []
    for c in clips:
        res, info = results.get(c.id), built[c.id]
        route = res["route"] if res else ("too_small" if info["status"] == "too_small" else "not_judged")
        rows.append(
            {
                "id": c.id,
                "route": route,
                "score": res["score"] if res else 0.0,
                "answers": res["answers"] if res else [],
                "reason": c.reason,
                "track_ids": c.track_ids,
                "group": c.group,
                "move_secs": [round(t, 1) for t in c.move_secs],
                "person_height_px": info["person_height_px"],
                "sheet": f"sheets/{c.id}.jpg",
            }
        )
    page = out / "report.html"
    write_report(video.name, rows, dropped, page)
    print(f"report: {page}")
    return page


TEMPLATES = Path(__file__).parent / "templates"
ROUTE_ORDER = {"alert": 0, "review_queue": 1, "drop": 2, "too_small": 3, "not_judged": 4}


def write_report(video: str, rows: list[dict], dropped: list[dict], out: Path) -> None:
    """One self-contained HTML page: clips sent to staff (alert, then review queue) with their images
    and the model's answers, then every clip in a table, then what the trigger dropped. Everything
    shown is escaped (model answers are not trusted HTML)."""
    env = Environment(loader=FileSystemLoader(TEMPLATES), autoescape=select_autoescape(["html"]))
    rows = sorted(rows, key=lambda r: (ROUTE_ORDER.get(r["route"], 9), -r.get("score", 0)))
    css = (TEMPLATES / "replay_report.css").read_text()
    out.write_text(env.get_template("replay_report.html").render(video=video, rows=rows, dropped=dropped, css=css))
