# Pipeline

How a camera stream becomes a clip in front of a person. Code is in `src/retail_shelf_sight/`; each
section names the module. Every number below is a constant in that module.

Why each stage is built the way it is, and what was tried instead: [design.md](design.md). An alert
only ever means "go offer help", and a person reviews it.

## Overview

```mermaid
flowchart LR
    V[Camera stream] --> P["1 Pose + tracking<br/>pipeline/pose.py, tracking.py"]
    P --> T["2 Per-person table<br/>one row per person per frame"]
    T --> ID["3 Same-person IDs<br/>join track switches"]
    ID --> G{"4 Trigger"}
    G -->|"camera has shelf zones"| R["Reach + watch<br/>pipeline/incidents.py"]
    G -->|"no zones"| S["Arm reach → hand move<br/>pipeline/arm_reach.py"]
    R & S --> C["5 Clip boundaries + groups<br/>pipeline/clips.py"]
    C --> I["6 Images<br/>judge/images.py"]
    I --> B["7 Face blur<br/>pipeline/face_blur.py"]
    B --> J["8 Judge, 3 answers<br/>judge/prompt.py, verdict.py"]
    J --> D{"route"}
    D -->|alert| AL["staff: offer help"]
    D -->|review queue| H["review app"]
```

The same steps run three ways: live mode (`service/live_camera.py`, one process per camera, each
clip handled as soon as it is complete), segments mode (`service/segment_worker.py`, 5-minute
files), and `retail-shelf-sight replay` on one recorded video.

## 1–3. Pose, tracking, same-person IDs

```mermaid
flowchart LR
    F["Frames at ~10 fps"] --> Y["yolo26m-pose<br/>box + 17 keypoints"]
    Y --> BT["BoT-SORT<br/>track IDs"]
    BT --> TT["table_row<br/>wrists, shoulders, hip midpoint,<br/>elbow confidence, box, height"]
    TT --> PI["person_ids<br/>join tracks that end/start<br/>close in time and place,<br/>never if on screen together"]
```

| What | Where | Notes |
|---|---|---|
| Pose model | `pipeline/pose.py` | `yolo26m-pose.pt`; CUDA, Apple GPU or CPU |
| Tracking | `pipeline/tracking.py` | Ultralytics' `botsort.yaml`, about 10 frames per second (`TRACK_FPS`); lower rates miss hand moves |
| Per-person table | `tracking.table_row` | keypoints below 0.3 confidence are treated as missing |
| Same person | `tracking.person_ids` | a gap of ≤ 2 s and ≤ 150 px, or ≤ 8 s and ≤ 40 px |

## 4. Triggers

A camera with a shelf-zone file uses the shelf-area reach; a camera without one uses the arm reach.

```mermaid
flowchart TB
    subgraph A ["Shelf-area reach — pipeline/incidents.py"]
        Z["Shelf zones per camera<br/>configs/cameras/&lt;name&gt;.yaml"] --> FR
        FR["find_reaches<br/>wrist over a zone ≥ 0.5 s,<br/>hand travels ≥ 0.10 body heights,<br/>body speed ≤ 0.25 heights/s"] --> BI
        BI["build_incidents<br/>3 s before → 8 s after, max 20 s,<br/>1 clip per person per 60 s"]
    end
    subgraph Wt ["Watch — pipeline/incidents.py"]
        CM["concealment_moves, up to 180 s after a kept reach<br/>• hand to waist: wrist arrives from ≥ 0.35 to ≤ 0.20<br/>&nbsp;&nbsp;body heights from the hips, stays 0.5 s<br/>• hand hidden: wrist lost 0.5–5 s, elbow still seen"]
        CM --> BW["build_watch_clips<br/>3 s before → 5 s after,<br/>1 per person per 20 s"]
    end
    subgraph Ar ["Arm reach — pipeline/arm_reach.py"]
        EX["extension<br/>wrist distance from the torso line,<br/>in body sizes"] --> FA["find_arm_reaches<br/>extension > 0.9"]
        FA --> PS["pair_sequences<br/>a reach, then a hand move<br/>within 60 s"]
        PS --> SC["build_sequence_clips"]
    end
```

## 5. Clip boundaries and groups — `pipeline/clips.py`

```mermaid
flowchart LR
    FC{"find_clips"} -->|"zones"| RW["reach + watch clips"]
    FC -->|"no zones"| AR["sequence clips"]
    RW & AR --> EXT["extend to the last hand move + 5 s<br/>(while in view, 30 s at most)"]
    EXT --> GRP["group: others whose box centre stays<br/>within 1 body height for ≥ 2 s,<br/>boxed A, B, C (up to 3)"]
    FC -.-> DR["dropped log<br/>reaches and moves the cooldowns<br/>or pairing dropped"]
    GRP --> SZ{"person ≥ 100 px tall<br/>in the close-ups?"}
    SZ -->|no| TS["too_small: kept, not judged"]
```

The dropped log (`<data_dir>/dropped/<camera>.jsonl` in the app, `dropped.json` from `replay`) is what lets missed triggers be counted later.
Random audit windows (no trigger) are added to the review queue for the same reason.

## 6. What the model sees — `judge/images.py`

```mermaid
flowchart LR
    BX["boxes per frame<br/>+ source video"] --> AN["closeup_anchor<br/>trigger, or last hand move − 4 s"]
    AN --> PF["pick_frames<br/>8 s from anchor − 1 s, 2 per second;<br/>4 per second within ±1 s of a hand move;<br/>20 close-ups at most"]
    PF --> WV["3 wide views<br/>start · middle · end of clip<br/>1024 px wide"]
    PF --> CU["close-ups 768 × 768<br/>crop around the person<br/>(or the group, ≤ 2× wider)"]
    WV & CU --> GB["green box on the person,<br/>A/B/C boxes on the group,<br/>'#k' and the time burned in"]
```

## 7. Face blur — `pipeline/face_blur.py`

Every image sent to a hosted model is blurred first; the review copies that never leave the machine
are not.

```mermaid
flowchart LR
    FR2[Full frame] --> HR["head_regions<br/>from pose keypoints<br/>(also heads seen from behind)"]
    FR2 --> YN["YuNet faces<br/>small frames upscaled to 1920 px"]
    YN --> FL{"drop if<br/>> 1.5 × the largest head,<br/>> 22% of the image width, or<br/>on a sure person's body but off its head"}
    HR & FL --> PX["pixelate, 6 blocks across"]
    PX --> WD["wide views: also reduced<br/>to 384 px of detail"]
    PX --> CR["close-ups: blurred again<br/>if enlarged 2× or more"]
```

A face that both detectors miss is not blurred, so check the blurred images (`sent_sheet.jpg` per
clip, or `replay`'s contact sheets) on your own cameras before turning the judge on.

## 8. The judge — `judge/`

```mermaid
flowchart TB
    IMG["Blurred images"] --> PR["prompt.py<br/>rules as the system message,<br/>a label before every image,<br/>answer form (Verdict)"]
    PR --> OR["client.openrouter_chat<br/>Nemotron 3.5 Super VL<br/>zero data retention, no fallback"]
    OR --> V3["verdict.judge<br/>3 answers at temperature 1.0,<br/>each checked for contradictions"]
    V3 --> RT{"route: concealment 1,<br/>possible ½, no 0;<br/>contradictions count as possible"}
    RT -->|"≥ 2/3"| AL[alert]
    RT -->|"≥ 1/3"| RQ[review queue]
    RT -->|"< 1/3"| DR[drop]
```

| Part | Where |
|---|---|
| What the model reads: rules, clip header, image labels, answer form | `judge/prompt.py` |
| Asking 3 times, contradiction checks, routing, cost estimate | `judge/verdict.py` |
| OpenRouter (used) and a local Ollama connection (optional, unused) | `judge/client.py` |

The store is described as "a store" unless `judge.store_description` says otherwise. Hosted
providers: Together by default; DeepInfra also works and supports a seed (`client.PROVIDER_SEED`).
API key: `OPENROUTER_API_KEY`, or the file `~/.config/openrouter/key`. Each clip costs about
$0.011, and judging stops for the day at `judge.daily_budget_usd`.
