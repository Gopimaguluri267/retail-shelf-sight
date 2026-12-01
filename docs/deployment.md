# Deployment

The same code runs on a laptop, a cloud server or a small machine in the store: one config file
(`configs/config.yaml`), secrets in environment variables (`.env`), one data folder.

```mermaid
flowchart LR
    subgraph Store ["Store network"]
        CAM["Cameras / NVR"]
        GW["Private route in<br/>(VPN, Tailscale, ...)"]
    end
    subgraph Server ["Server (Docker or uv)"]
        LIVE["one tracker per camera<br/>retail-shelf-sight camera &lt;name&gt;"]
        DB[("app.sqlite + clips/")]
        APP["review app :8765"]
        AL["alerter"]
    end
    CAM --- GW -->|"RTSP"| LIVE --> DB
    LIVE -->|"face-blurred images"| OR["OpenRouter<br/>zero data retention"]
    LIVE -->|"route = alert"| AL --> STAFF["staff phone"]
    APP --- DB
    REV["reviewer"] -->|"verdicts"| APP
```

## Pieces

| Piece | What it does |
|---|---|
| `service/live_camera.py` | Per camera: reads the stream, tracks people continuously, keeps 60 s of frames in memory, and handles each clip as soon as it is complete (5 s after the person's last hand move) |
| `service/db.py` | SQLite: clips, model answers, alerts, labels, camera heartbeats |
| `service/alerts.py` | Capped per day; the message only ever says "please check in and offer help", with a link to the clip. Channels: log, ntfy push (ntfy.sh or your own server) |
| `service/review/` | Review queue (alerts, then the review queue by score, then random audit windows), a page per clip with video, model answers and verdict buttons, and a daily summary: camera health, spend, labels, free disk |
| `service/retention.py` | Deletes the files of uninteresting clips after 12 h; alerts, review-queue, audit and labelled clips are kept |
| `service/segment_recorder.py`, `service/segment_worker.py` | The fallback, `mode: segments`: record 5-minute files, process each when it closes (alerts 5–10 min late; simpler to debug) |

## Guards

- **Judge budget** per day (`judge.daily_budget_usd`); clips with a hand move are judged first.
- **Alert cap** per day (`alerts.max_per_day`).
- **Random audit windows**: stretches with no trigger go to the review queue, to measure what the trigger misses.
- **Disk guard**: no new clips are saved below `worker.min_free_gb`.
- **Review app** always asks for `REVIEW_PASSWORD` (12+ characters) and refuses to start without it, since its pages show unblurred people. It listens on this machine only (`review.host: 127.0.0.1`); reach it remotely through a private tunnel (e.g. Cloudflare Access, Tailscale), never by opening the port to the internet. Docker publishes it on the host's localhost only.
- **Crash recovery**: `retail-shelf-sight run` restarts a camera or the review app if it exits, waiting longer each time it keeps failing (10 s, doubling, up to 5 min); one camera failing doesn't stop the others.
- **Models** are checked against known SHA-256 checksums before use; a changed or truncated file is refused.

## Capacity (measured)

Apple M3 Pro laptop, 18 GB, `yolo26m-pose` at 10 tracked frames per second, every clip face-blurred:

| Cameras | Frames dropped | Clip ready after it ends |
|---|---|---|
| 3 × 1024×576 / 2880×1620 (H.264) | 0–9% | 9–19 s |
| 3 × 2880×1620 (H.265), replayed 1.3× faster than real time | 18–22% | 22–50 s |
| 4 (mixed) | 35–60% | 35–59 s |

So about 3 cameras on such a laptop; use each camera's lower-resolution second stream for tracking
if frames are dropped. For more cameras, one NVIDIA GPU server (e.g. an L4-class cloud instance,
around $0.6–0.8 per hour on demand in late 2026; check current prices) or a small on-site PC with
an NVIDIA card. Tracking at 5 fps instead of 10 fits more cameras but missed about a third of hand
moves in testing.

**Bandwidth** for a remote server: a full-quality camera stream is roughly 4 Mbps of store upload.

**Judge cost**: about $0.011 per clip (Nemotron 3.5 Super VL via OpenRouter, three answers per
clip). Busy footage can produce a clip every 7–12 seconds per camera, so set the daily budget.

**Disk**: about 5 MB per kept clip.

## Running it

```shell
cp configs/config.example.yaml configs/config.yaml   # cameras, budget, alerts
cp .env.example .env                                 # camera login, OpenRouter key, review password, ntfy topic
set -a; . ./.env; set +a
uv run retail-shelf-sight run                        # review app + one tracker per camera
docker compose up -d --build                         # or in Docker
```

On a Mac, run it with `uv` as above, not in Docker: Docker on a Mac can't use the Apple GPU, so
tracking falls back to the CPU (measured: one camera dropped about half its frames). Use the Docker
image on Linux servers, ideally with an NVIDIA GPU. The image is about 6.5 GB, mostly PyTorch with
CUDA.

On a laptop, keep it awake while it runs (`caffeinate -i uv run retail-shelf-sight run` on a Mac, or
the power settings): when it sleeps, tracking stops and a run in progress can fail.

Paths in the config are relative to the folder the app runs from. Environment overrides:
`RSS_CONFIG` (config file), `RSS_DATA_DIR`, `RSS_MODELS_DIR`, `RSS_REVIEW_HOST`. The Docker image
sets the data folder to `/data` and the review host to `0.0.0.0` inside the container; the config
and zone files are mounted read-only, never built into the image, and the app runs as a non-root
user.

## Before going live

Follow your local laws on video surveillance and data protection: put up the notices they require,
keep clip retention short (`retention`), and check the face blur on your own cameras before turning
the judge on.

## Reaching the review app

The review app always listens on the machine running it (`127.0.0.1:8765`) and always asks for the
review password. Ways to open it:

| From | How | Notes |
|---|---|---|
| The same machine | `http://127.0.0.1:8765` in a browser | Nothing to set up |
| Your phone and a few colleagues' devices, anywhere | [Tailscale](https://tailscale.com) on this machine and each person's devices, then `tailscale serve --bg 8765` here | A private network between invited people's devices, with HTTPS; nobody else can reach the address. The free plan is for non-commercial use; a store needs a business plan (Standard: $8 per user per month on Tailscale's pricing page, checked 2026-11-30). Stop with `tailscale serve reset` |
| People who shouldn't install anything | A Cloudflare Tunnel with Cloudflare Access in front (sign-in by email) | Check Cloudflare's current plan terms for business use first |

With Tailscale: use a separate Tailscale account for the store rather than a personal one, invite
reviewers as members (not admins), and give the machine a neutral name before enabling HTTPS, since
HTTPS certificates publish machine names on a public certificate log.

Never put the review app on a public address (port forwarding, public tunnels) or set
`review.host` to `0.0.0.0` on a laptop: its pages show unblurred people. Set
`alerts.review_url` to the address the reviewers use (for example the Tailscale one), so the link in
each alert opens.

## Logs: tracing a failure

Every process writes to the terminal and to its own file in `<data_dir>/logs/` (UTC times, rotated at
10 MB, 5 kept):

| File | What it tells you |
|---|---|
| `supervisor.log` | Which processes started, which exited and with what code, when each was restarted, and stops |
| `camera-<name>.log` | The stream (opened, lost, reconnecting), each clip (where it was stored, why it was made, its route, votes, cost and delay), skipped clips and why, a status line every 5 minutes (frames dropped, lag, clips waiting), and any error with its traceback |
| `review.log` | Who labelled which clip, and any error in the app |
| `recorder.log`, `worker-<pid>.log` | Segments mode only |

To follow one clip: its database id and folder name appear in the camera log, the clip page shows
its route, and a judge failure's reason is stored with the clip and shown on its page. Errors nobody
caught, including in background threads, are logged with their traceback before the process stops,
and the supervisor then restarts it. Camera logins are removed from everything logged.
