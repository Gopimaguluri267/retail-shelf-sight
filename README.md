# retail-shelf-sight

A self-hosted pipeline that watches store camera streams for moments worth a second look (a hand
reaching into a shelf, then moving to a pocket or bag) and puts short clips in front of a person.
An alert only ever means **"go offer help"**: a person reviews every clip, and nothing here accuses
anyone.

It runs end to end on live cameras: continuous pose tracking, a trigger for reach-then-conceal
movements, short clips, automatic face blurring, a vision-language model that judges each clip, staff
alerts, and a review app whose verdicts measure how well it does on your cameras. Why it is built
this way: [docs/design.md](docs/design.md).

## How it works

```mermaid
flowchart LR
    CAM["Camera streams<br/>(RTSP)"] --> TR["Pose tracking<br/>yolo26m-pose + BoT-SORT"]
    TR --> TG["Trigger<br/>reach into a shelf, then a hand<br/>to the waist or out of sight"]
    TG --> CL["Short clip<br/>wide views + close-ups"]
    CL --> BL["Face blur"]
    BL --> J["Vision-language judge<br/>(hosted, 3 answers)"]
    J -->|alert| ST["Staff: offer help"]
    J -->|review queue| RV["Review app<br/>verdict buttons → labels"]
    TG -->|random windows| RV
```

Each camera is tracked continuously; a clip is judged as soon as it is complete, so an alert
follows the moment by about 30–60 seconds. Details of every stage: [docs/pipeline.md](docs/pipeline.md).
Deployment, capacity and cost: [docs/deployment.md](docs/deployment.md).

## Privacy

- Video stays on the machine running the app. Only face-blurred still images are sent to the
  judge, and only to providers with zero data retention (via OpenRouter).
- The face blur is automatic and not perfect: a face both detectors miss is not blurred. Check its
  output on your cameras before turning the judge on, and follow your local laws on video
  surveillance and notices.
- Files of clips nobody needs to see are deleted after 12 hours; labelled clips are kept.
- No face recognition and no audio, anywhere: detection is based on body movement only.

## Limitations

- **It finds moments; people decide.** From a ceiling camera, putting an item in a bag and ordinary
  handling can look alike, so the trigger is tuned to catch candidates and the model ranks them.
  Every alert goes to a person and only ever asks them to offer help.
- **Results depend on your cameras, so they are measured there.** Camera angle, resolution, lighting
  and store layout all matter. The review app stores every verdict a reviewer gives, and random
  "audit" clips with no trigger show what the trigger misses; a few weeks of reviews tell you how
  often alerts were right. On public shoplifting video, the judge's ranking of thefts above ordinary
  clips still has room to improve, and labelled clips from your own cameras are what improve it.
- **Busy stores make many clips.** Shoppers reach and move their hands constantly. The daily judge
  budget and alert cap keep cost and noise bounded; clips with a hand move are judged first.
- **Pose has blind spots.** Without shelf zones, a reach down to a low shelf can look like a hanging
  arm, and from a high camera an item held in front of the chest can look like an outstretched arm.
- **One camera at a time, shelf areas only.** People aren't followed across cameras (that would need
  appearance matching), and self-checkout behaviour is out of scope.
- **Hardware.** A Mac laptop handles about 3 cameras; more need an NVIDIA GPU server.

## Quick start

Requirements: Python 3.12 and [uv](https://docs.astral.sh/uv/) plus ffmpeg, or Docker. A Mac with
Apple silicon tracks about 3 cameras; more needs an NVIDIA GPU.

```shell
uv sync                                              # installs the `retail-shelf-sight` command
cp configs/config.example.yaml configs/config.yaml   # cameras, budget, alerts
cp .env.example .env                                 # camera login, OpenRouter key, review password
set -a; . ./.env; set +a
uv run retail-shelf-sight run                        # one tracker per camera + review app on 127.0.0.1:8765
```

The two models download into `models/` on first run (or ahead of time with
`uv run retail-shelf-sight fetch-models`) and are checked against known checksums. The review app
always asks for `REVIEW_PASSWORD` (12+ characters) and refuses to start without it.

Or with Docker on a Linux server: `docker compose up -d --build`. Logs: `data/live/logs/` (one file per
process). Opening the review app from your phone: [docs/deployment.md](docs/deployment.md#reaching-the-review-app).

## Commands

| Command | What it does |
|---|---|
| `run` | Everything the config's mode needs, restarting anything that crashes |
| `camera <name>` / `review` | One camera's tracker, or the review app, on its own |
| `replay <video>` | Play a recorded video through the whole pipeline, as if a camera were streaming it: clips, contact sheets to check by eye, and a report; `--send` also judges them (paid) |
| `clean-plate <video> <camera>`, `make-zones <clean> <highlighted> <camera>` | Shelf zones for a camera (below) |
| `record`, `process`, `feed` | Segments mode, the fallback: record 5-minute files and process each when it closes |
| `fetch-models` | Download and check the two models |

Run each as `uv run retail-shelf-sight <command>` from the project folder; `--help` on any of them
lists its options.

**Shelf zones** are optional per camera: without them, an arm stretched out followed by a hand move
is the trigger. To make them, build an empty-store image of the camera (`clean-plate`), paint over
each shelf with a highlighter in any image editor, run `make-zones`, and check the image it writes.
Zone files stay out of git: they describe a real store's layout.

## Project layout

```text
retail-shelf-sight/
├── src/retail_shelf_sight/
│   ├── cli.py                  the `retail-shelf-sight` command and its subcommands
│   ├── models.py               downloads the two models and checks their checksums
│   ├── logs.py                 a log file per process, UTC, camera logins hidden
│   ├── pipeline/               frames → clips
│   │   ├── pose.py             pose model (people and their keypoints)
│   │   ├── tracking.py         per-person keypoint table; joining a person's track IDs
│   │   ├── incidents.py        shelf-zone trigger: reaches, hand moves, the watch after a reach
│   │   ├── arm_reach.py        trigger for cameras without shelf zones
│   │   ├── zones.py            loading and scaling a camera's shelf zones
│   │   ├── clips.py            clip boundaries, groups (A, B, C), images, contact sheets
│   │   └── face_blur.py        blurs every head and face before anything is sent
│   ├── judge/                  clip → alert, review queue or drop
│   │   ├── images.py           the wide views and close-ups the model sees
│   │   ├── prompt.py           the prompt and the answer form
│   │   ├── verdict.py          three answers per clip, contradiction checks, the route
│   │   └── client.py           connection to the hosted model (OpenRouter); optional local model
│   ├── service/                the app on live cameras
│   │   ├── live_camera.py      one process per camera: stream → tracking → clips → judge → alert
│   │   ├── review/             review app: app.py, templates/ (pages), static/ (stylesheet)
│   │   ├── alerts.py           staff alerts, capped per day ("please offer help")
│   │   ├── db.py               SQLite: clips, answers, alerts, labels, camera health
│   │   ├── retention.py        deletes the files of clips nobody needs
│   │   ├── config.py           the config file, with secrets from environment variables
│   │   └── segment_*.py        fallback mode: record 5-minute files, then process them
│   └── offline/                on recordings and images, not live cameras
│       ├── replay.py           a recorded video through the whole pipeline, with a report
│       ├── clean_plate.py      an empty-store image of a camera
│       └── make_zones.py       shelf zones from that image with the shelves marked
├── tests/                      fast tests (synthetic data, no network) and slow ones with the models
├── configs/
│   ├── config.example.yaml     copy to configs/config.yaml (not committed)
│   └── cameras/example.yaml    an example shelf-zone file
├── docs/
│   ├── design.md               why it is built this way, and what was tried instead
│   ├── pipeline.md             every stage, step by step
│   └── deployment.md           running it, reaching the review app, logs, capacity and cost
├── Dockerfile, docker-compose.yml
├── pyproject.toml, uv.lock     dependencies (uv)
└── .github/workflows/ci.yml    checks on every push and pull request
```

## Development

```shell
uv sync                          # the app plus the dev tools
uv run pre-commit install        # checks on every commit, including guards against committing footage or secrets
uv run ruff check . && uv run ruff format --check . && uv run mypy && uv run pytest    # what CI runs
uv run pytest -m slow            # tests with the real models (face blur, tracking)
```

CI runs on every push and pull request; `main` only accepts changes whose checks pass. Tests use
synthetic video and the sample photos that ship with Ultralytics, never footage of real people, and
never call the paid model. Reporting a security or privacy problem: [SECURITY.md](SECURITY.md).

## Licence

GNU AGPL-3.0 (see [LICENSE](LICENSE)), matching [Ultralytics](https://github.com/ultralytics/ultralytics),
which this project uses for pose estimation and tracking.
