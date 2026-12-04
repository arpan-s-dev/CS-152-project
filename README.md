# Back in Memories: Walking Back Into a Place From Phone Video

**Arpanjeet Singh** · Department of Computer Science, San José State University
CS 152 Programming Paradigms · arpanjeet.singh@sjsu.edu

A photo saves one angle and a video saves one path. Neither lets you step back inside a place, and neither lets you compare two visits side by side. Back in Memories turns ordinary phone videos of an indoor place, filmed on several visits, into one photo-real 3D Gaussian splat per visit, all aligned in one shared space. A browser lets you walk through each visit, move between visits with a time slider, open video clips where they were filmed, and ask "what changed" in plain English.

The pipeline is Python with a functional core and an imperative shell. Search is SWI-Prolog. The viewer is plain JavaScript with a pure reducer. A Kotlin Android app helps film weak spots. On a student lounge filmed as three quick walks, switching from learned poses to Structure from Motion plus a careful bridging scan placed **1,901 of 1,990 frames** in one space and raised held-out PSNR by **about 6 dB** per walk. Across seven places and 26 visits, scenes range from **19.7 to 36.2 dB**.

Measurements are in [docs/APPROACH.md](docs/APPROACH.md). The component map is in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

```mermaid
flowchart LR
  subgraph cap [Capture]
    PH[Any phone video]
    APP[Kotlin app<br/>ARCore weak spots]
  end
  subgraph pipe [Python pipeline on the laptop GPU]
    E[extract]
    F[fast<br/>Depth Anything 3]
    R[match and refine<br/>COLMAP]
    T[train<br/>one gsplat per visit]
    X[export]
  end
  subgraph run [Runtime]
    S[Python server]
    P[SWI-Prolog]
    B[Browser<br/>three.js and Spark]
  end
  PH --> E
  APP -->|video only| E
  E --> F --> R --> T --> X
  X --> S --> B
  B -->|plain English| S --> P
  P --> B
```

## What it does

| Requirement | How |
|---|---|
| R1. Phone videos, any phone and lens | One JSON manifest per place: visits, dates, videos, frame rate, pose mode |
| R2. One photo-real scene per visit, one coordinate space | Nine memoised stages, then one Gaussian splat per visit |
| R3. Walk and a time slider in the browser | three.js + Spark, no build step, works offline |
| R4. Clips where they were filmed | Walk-through clips use their keyframe pose; separate videos are registered into the room |
| R5. Plain-English questions | "what changed between v1 and v4", "when did I first see the sofa" |
| R6. Count each object once | Grounding DINO boxes, placed in 3D, merged when they land together |
| R7. Film the weak spots | Kotlin app tracks the phone with ARCore and marks thin coverage while filming |

Non-functional: one laptop with an 8 GB GPU (viewing needs only a browser); unchanged stages are skipped; a failed stage names itself and why; user text never becomes Prolog code; GPS and similar metadata are stripped from frames and clips; quality is held-out PSNR, not a visual guess.

## Viewer

| Do | To |
|---|---|
| Drag | Look around |
| W A S D, or scroll | Walk |
| Timeline, or **play time-lapse** | Move between visits |
| Click a video | Open that clip at the camera that filmed it |
| F | Jump back to a filmed view |
| P | Swap photo-real splats and the fast point-cloud preview |
| D | Start or stop the guided tour |

Double-click `demo.cmd` on Windows. It starts the server in WSL and opens the browser. Trained scenes live in `~/cs152/work/` and are not in git.

## Run it

WSL Ubuntu, from this folder, with `~/cs152/app-venv` plus ffmpeg, COLMAP, Depth Anything 3, gsplat, and SWI-Prolog:

```bash
bash scripts/build.sh places/kitchen/manifest.json
bash scripts/serve.sh          # http://localhost:8152/
bash scripts/test.sh           # pytest, plunit, node --test
python -m memories ask kitchen "what changed between v2 and v4"
```

A place is `places/<place>/manifest.json`: visits, videos, dates, `target_fps`, pose mode (`"da3"` or `"sfm"`), labelled objects, and clips.

## Stack

| Layer | Choice | Why |
|---|---|---|
| Pipeline | Python 3.12 | Frozen build record, `Result` fold, hash-chain cache |
| Fast 3D | Depth Anything 3, streaming | Every visit in one space in a few minutes |
| Cameras | COLMAP 3.9.1 | One lens per visit, joint bundle adjustment, clip registration. `"sfm"` builds cameras from matches when learned poses are too far off |
| Scenes | gsplat 1.5.0, PyTorch 2.4.1, CUDA 12.4 | One splat per visit, 32 bytes per Gaussian, about 10 MB in the browser |
| Objects | Grounding DINO Tiny | Open-vocabulary boxes; score at least 0.35 |
| Search | SWI-Prolog 9.0 | `change/3`, `next_capture/2`, `as_of/2`. The request is JSON |
| Viewer | three.js r187, Spark 2.4.0 | Pure reducer in `viewer/src/state.js` |
| Capture guide | Kotlin, ARCore | Marks missing or weak coverage. Its coordinates are not used in the build; only the video is |
| Machine | Windows 11, WSL2 Ubuntu 24.04, RTX 4060 Laptop 8 GB | One visit at a time, half resolution |

Tried and dropped: LingBot-Map (jittery long walks), COLMAP from scratch on the samples (rooms split apart), Depth Anything 3 on every frame at once (long walks fall apart). Splats on DA3 poses alone reached 17–21 dB, against about 31–36 dB after COLMAP refinement on the samples.

## Results

Seven places, 26 visits, 5,283 frames. The trainer holds out every eighth frame and scores the render against the photo.

| Place | Source | Visits | Held-out PSNR (dB) |
|---|---|---|---|
| Office desk | SceneDiff | 4 | 36.2 / 35.4 / 34.6 / 33.6 |
| Kitchen | SceneDiff | 5 | 32.3 / 33.3 / 31.2 / 30.7 / 31.7 |
| Bedroom | SceneDiff | 5 | 31.4 / 27.7 / 29.0 / 31.3 / 31.9 |
| Living room | SceneDiff | 2 | 30.0 / 29.6 |
| Second bedroom | SceneDiff | 2 | 28.1 / 28.0 |
| Whole bedroom | ARKitScenes | 3 | 23.3 / 23.4 / 20.3 |
| Student lounge | our phone videos | 5 | 28.6 / 27.6 / 27.6 / 21.1 / 19.7 |

The lounge's three quick walks went from **22.9 / 15.3 / 22.2 dB** to **28.6 / 22.1 / 27.6 dB** after the SfM rebuild and a bridging scan. Dropping cameras that jump along the path lifted one later walk from 18.0 to 21.1 dB.

Object counts on two lounge visits (one object seen in many views counts once). The vending machine is never detected.

| Object | First visit | Second visit |
|---|---|---|
| Chairs | 6 | 7 |
| Tables | 4 | 4 |
| Refrigerators | 2 | 2 |
| Sofas | 1 | 1 |
| Vending machine | 0 | 0 |

## Tests

| Suite | Count | What it locks |
|---|---|---|
| pytest + Hypothesis | 51 test functions | Frame selection against a plain loop, transform composition and inverse, `Result` monad laws, see-through placement at the nearest surface |
| plunit | 20 | Change, first-seen, and as-of queries |
| `node --test` | 34 | Reducer, blend weights, uploads |

`scripts/test.sh` runs all three. The kitchen build is the end-to-end run. Every stage logs its time and writes the tool log. An error carries the stage name and the last log lines.

## Layout

| Path | Role |
|---|---|
| `memories/` | Pipeline, functional core, effects shell, HTTP server, object maths |
| `prolog/` | Memory-search rules and the JSON entry point |
| `viewer/` | three.js viewer and its unit tests |
| `places/` | One manifest per place |
| `android/` | Capture guide |
| `scout/` | Helpers that registered later lounge walks into the November model |
| `contrast/` | The same keyframe selector as a class, with a mutable-default leak the pure version cannot have |
| `scripts/` | `build.sh`, `serve.sh`, `test.sh` |

## Limits and what is next

Footage decides the score. The best lounge walks sit around 27–29 dB. The app-guided later visit sits around 19–21 dB. Only filmed spots come out sharp, and people in the shot blur. Visits do not line up in every corner. Automatic change detection is not reliable yet, so "what changed" still uses the object labels in the manifest. An 8 GB GPU means half resolution, one job at a time, and smaller models. One lounge rebuild takes hours: about two hours of matching, then about half an hour of training per visit.

Next: a stronger 3D check for change, using the phone's own tracking to place cameras, a one-click app, iPhone support, and several phones capturing one event.

## References

Kerbl et al., 3D Gaussian Splatting, SIGGRAPH 2023. Ye et al., gsplat, arXiv:2409.06765. Schönberger and Frahm, Structure-from-Motion Revisited, CVPR 2016. Depth Anything 3, ByteDance Seed, 2025. Liu et al., Grounding DINO, ECCV 2024. Wang et al., StableGS, arXiv:2503.18458. Sample video: SceneDiff (MIT) and ARKitScenes (Apple, non-commercial).
