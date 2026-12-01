# retail-shelf-sight

A self-hosted pipeline that watches store camera streams for moments worth a second look (a hand reaching into a shelf, then moving to a pocket or bag) and puts short clips in front of a person. An alert only ever means **"go offer help"**: a person reviews every clip, and nothing in this project accuses anyone.

**This repo is public.** It holds the app only. The experiments behind it (notebooks on real footage, the decision log) live in a separate private research repo and never come here.

## What must never be committed

This repo is public: anything committed should be treated as permanent, even if deleted later.

- Footage, frames, clips, contact sheets, or any image or video of real people (blurred or not)
- Store names, locations, floor layouts or real shelf-zone files; camera addresses, NVR logins
- API keys, passwords, tokens (they go in `.env` or environment variables)
- `data/`, `models/`, `.env`, `configs/config.yaml`, `configs/cameras/*` except `example.yaml` (all gitignored; keep it that way)
- Notebooks, and personal details in code comments or docs (names, emails, machine paths)

Pre-commit blocks most of these; still check `git status` and `git diff --staged` before every commit.

## Project conventions

- **Package manager is `uv`.** `uv sync` to set up (installs the `retail-shelf-sight` command and the dev tools), `uv add <pkg>` for dependencies, `uv run <cmd>` to run. `pyproject.toml` and `uv.lock` are the source of truth.
- **src layout, one command.** Code lives in `src/retail_shelf_sight/`; everything runs through `retail-shelf-sight <subcommand>` (`cli.py`). Run it from the project folder: `configs/`, `models/` and `data/` are relative to it (overrides: `RSS_CONFIG`, `RSS_DATA_DIR`, `RSS_MODELS_DIR`, `RSS_REVIEW_HOST`).
- **Plan first, then build.** For anything beyond a small fix, lay out the plan and get approval before changing code. Answer questions before acting on them.
- **Measure before claiming.** Every number in docs or a change description comes from a run, not from expectation. Visual claims (boxes, zones, blur coverage) are checked by rendering the images and looking at them.
- **Nothing leaves the machine unblurred.** Only face-blurred still images may be sent to a hosted model, and only to zero-data-retention providers. Any change to images, blur or the judge keeps that true; the blur tests must pass, and test with `judge.dry_run: true` first.
- **Costs are visible.** Anything that calls a paid model reports its spend; the daily budget (`judge.daily_budget_usd`) stays in place. Tests never call a paid model.
- **Keep docs accurate.** Claims about how well detection works come only from measurements on labelled footage. Limitations are written plainly and constructively (what the app does about each), as in the README's Limitations section; never overstate accuracy.
- **Refactors keep outputs identical.** When restructuring pipeline or judge code, re-run `replay` on a few local videos (reusing their `table.pkl`) and compare `clips.json`, `dropped.json` and every image byte for byte against the previous code.
- **Failures are traceable.** Anything that can fail logs what failed with the camera and clip it concerns (`log.exception` where there is a traceback), and anything logged from a camera address goes through `logs.redact`.
- **Comments and docstrings** explain why, in plain words, and stay generic (no store or footage names, no research notebook references).
- **Shared with the private research repo.** The research repo has an older copy of the pipeline and judge code (flat layout, old module names). Changes are ported by hand between the two; never copy research data, notebooks or results here.

## Layout

| Path | What |
|---|---|
| `src/retail_shelf_sight/pipeline/` | Frames → clips: `pose`, `tracking` (table, same-person IDs), `incidents` (shelf reach, hand moves, watch) and `zones`, `arm_reach` (no-zone trigger), `clips` (boundaries, groups, images, contact sheets), `face_blur` |
| `src/retail_shelf_sight/judge/` | Clip → route: `images` (what the model sees), `prompt` (the prompt and answer form), `verdict` (3 answers → alert / review queue / drop), `client` (OpenRouter; optional Ollama) |
| `src/retail_shelf_sight/service/` | The app: `live_camera` (one tracker per camera), `segment_recorder` + `segment_worker` (fallback mode), `db` (SQLite), `alerts`, `review/` (FastAPI app, Jinja2 `templates/`, `static/style.css`), `retention`, `config` |
| `src/retail_shelf_sight/offline/` | Commands run on recordings and images, not live cameras: `replay` (+ `templates/` for its report), `clean_plate`, `make_zones` (+ `zone_annotation`) |
| `src/retail_shelf_sight/cli.py`, `models.py`, `logs.py` | The command; model download and checksums; logging (a file per process in `<data_dir>/logs/`, UTC, logins redacted) |
| `tests/` | Fast tests (synthetic data, fake model, no network) and `-m slow` tests with the real models |
| `docs/` | `pipeline.md` (every stage), `deployment.md` (running, capacity, cost) |
| `configs/` | `config.example.yaml` (copy to `configs/config.yaml`), `cameras/example.yaml` |

## Checks before committing a change

```shell
uv run ruff check . && uv run ruff format --check . && uv run mypy && uv run pytest
uv run pytest -m slow        # when touching the blur, tracking or images
```

CI (`.github/workflows/ci.yml`) runs these plus a Docker build on every push to any branch and on pull requests; `main` requires the "CI passed" check. For changes to the live app, also run one camera from a local video file (`rtsp:` set to the file path in a test config under `data/`) with `judge.dry_run: true`, open the review app, and check the summary page.

## Licence

AGPL-3.0, matching Ultralytics (pose and tracking). Keep new dependencies AGPL-compatible.
