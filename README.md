# Back in Memories

Film the same place on different days with a phone. This pipeline turns every visit into a photo-real 3D scene in **one shared space**, then lets you walk through it, slide through time, play a clip at the spot it was filmed, and ask *"when did the wok first appear?"*

CS 152 (Programming Paradigms). The method and the measurements are in [docs/APPROACH.md](docs/APPROACH.md). The component map is in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

```mermaid
flowchart LR
  subgraph in [Input]
    V[Phone videos]
    M[manifest.json]
  end
  subgraph pipe [Pipeline]
    E[extract<br/>sharpest frames]
    F[fast<br/>DA3 shared space]
    R[match and refine<br/>COLMAP]
    T[train<br/>one splat per visit]
    X[export<br/>splat scene facts]
  end
  subgraph app [Viewer]
    B[three.js and Spark]
    S[Python server]
    P[SWI-Prolog]
  end
  V --> E
  M --> E
  E --> F --> R --> T --> X
  X --> B
  B -->|question| S --> P
  P --> B
```

Nine stages, one fold: `extract → fast → preview → match → refine → split → train → anchor → export`. Each stage is `Build -> Result[Build]`. A hash chain skips stages whose inputs did not change.

## What you can do in the viewer

| Do | To |
|---|---|
| Drag | Look around |
| W A S D, or scroll | Walk |
| Timeline, or **play time-lapse** | Move between visits |
| Click a video | Step into that memory, at the camera that filmed it |
| F | Jump back to a filmed view |
| P | Swap photo-real splats and the fast point-cloud preview |
| D | Start or stop the guided tour |
| Search box | Ask what changed, when something appeared, or find a clip |

Double-click `demo.cmd` on Windows. It starts the server in WSL and opens the browser. The built scenes live in `~/cs152/work/` and are not in git, so a fresh clone can run the pipeline but cannot replay the demo until a place has been built.

## Run it

WSL Ubuntu, from this folder, with the project venv (`~/cs152/app-venv`) and ffmpeg, COLMAP, Depth Anything 3, gsplat, and SWI-Prolog installed:

```bash
bash scripts/build.sh places/kitchen/manifest.json
bash scripts/build_all.sh table bedroom living_room
bash scripts/serve.sh          # http://localhost:8152/
bash scripts/test.sh           # pytest, plunit, node --test
python -m memories ask kitchen "what changed between v2 and v4"
```

A place is one manifest:

```json
{
  "place": "student_lounge",
  "title": "Student lounge",
  "target_fps": 5,
  "captures": [
    { "id": "v1", "when": "2026-11-18T17:08", "video": "../../captures/room_A.mp4",
      "objects": ["person at notice board desk"] }
  ],
  "clips": [
    { "id": "walkby", "capture": "v1", "start": 43, "end": 51, "title": "Passing the desk", "tags": ["desk"] }
  ]
}
```

A clip with `start` and `end` is cut from that visit. A clip with its own `video` is registered into the room and placed in 3D. `objects` are the labels the change questions use today.

## Stack

| Layer | Choice | Why |
|---|---|---|
| Language | Python 3.12 | Pipeline, server, and the pure geometry core |
| Fast 3D | Depth Anything 3, streaming | All visits land in one space in a few minutes |
| Cameras | COLMAP 3.9.1 | One lens per visit, bundle adjustment across visits, clip registration |
| Scenes | gsplat 1.5.0, PyTorch 2.4.1, CUDA 12.4 | One Gaussian splat per visit, about 10 MB in the browser |
| Search | SWI-Prolog 9.0 | Change, time, and clip questions are relations |
| Viewer | three.js 0.187, Spark 2.4.0 | No build step. UI state is a pure reducer |
| Tests | pytest 9, Hypothesis, plunit, `node --test` | Core, search, server, and viewer logic |
| Machine | RTX 4060 Laptop, 8 GB, WSL2 | Training one visit at a time stays near 1 GB |

Tried and dropped, with measurements in [docs/APPROACH.md](docs/APPROACH.md): LingBot-Map (jittery walks), COLMAP from scratch (rooms split apart), DA3 on every frame at once (long walks fall apart), and splats on DA3 poses alone (17–21 dB, against about 31–36 dB after COLMAP refinement).

## Results

Seven places, 26 visits, 5,283 frames, one RTX 4060 Laptop.

| Place | Visits | Held-out PSNR (dB) |
|---|---|---|
| Office desk | 4 | 36.2 / 35.4 / 34.6 / 33.6 |
| Kitchen | 5 | 32.3 / 33.3 / 31.2 / 30.7 / 31.7 |
| Bedroom | 5 | 31.4 / 27.7 / 29.0 / 31.3 / 31.9 |
| Living room | 2 | 30.0 / 29.6 |
| Second bedroom | 2 | 28.1 / 28.0 |
| Whole bedroom | 3 | 23.3 / 23.4 / 20.3 |
| Student lounge | 5 shown | 28.6 / 27.6 / 27.6 / 21.1 / 19.7 |

Kitchen, 569 keyframes: DA3 in 2.5 min, COLMAP match and bundle adjustment about 10 min each, splat training about 5.5 min per visit. Unchanged stages re-run in about 0 s. Sample footage is SceneDiff (MIT) and ARKitScenes (non-commercial), plus the lounge videos filmed for this project. Videos and trained splats are gitignored.

## Layout

| Path | Role |
|---|---|
| `memories/` | Pipeline, functional core, effects shell, HTTP server |
| `prolog/` | Memory-search rules and the JSON entry point |
| `viewer/` | three.js viewer and its unit tests |
| `places/` | One `manifest.json` per place |
| `scripts/` | `build.sh`, `serve.sh`, `test.sh` |
| `contrast/` | The same keyframe selector written as a class, for comparison |
| `android/`, `link/`, `scout/` | Room Scout capture app. In the repo, outside the graded pipeline |

## Design in one page

Keyframe selection is a lazy `groupby` + `max`. Moving a splat cloud into the shared frame is one similarity transform. The pipeline is a fold of memoised stages, and errors are `Ok` / `Err` values. Questions about time are Prolog relations; the English sentence becomes JSON before it ever reaches Prolog. The viewer's time slider, clip list, and demo script are pure functions in `viewer/src/state.js`. The full map is [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Limits

- A surface a visit never filmed looks smeared on that date. The viewer says so and can fly you to a filmed frame.
- Object lists in the manifests are hand labels. Detection exists as a tool (`memories/tools/detect_frames.py`) and is not a pipeline stage yet.
- People who walk through a shot become ghosts. Film them as separate clips.
- Third-party tools (Depth Anything 3, COLMAP, gsplat, Spark, three.js) keep their own licences.
