# Architecture

Phone videos of one place, filmed on different visits, become one shared 3D space. A browser walks that space, slides through time, plays a clip where it was filmed, and asks what changed. Measurements behind each choice are in [APPROACH.md](APPROACH.md).

## System

```mermaid
flowchart LR
  subgraph capture [Capture]
    VID[Phone videos]
    MAN[places / manifest.json]
  end

  subgraph core [Functional core]
    FR[frames.py<br/>sharpest keyframe]
    GEO[geometry.py splat.py<br/>poses and splats]
    Q[questions.py<br/>English to JSON]
    FP[fp.py<br/>Result fold]
  end

  subgraph shell [Imperative shell]
    FX[effects.py<br/>ffmpeg COLMAP gsplat files]
    ST[stages.py<br/>nine memoised stages]
  end

  subgraph products [Viewer data]
    SPL[".splat per visit"]
    SCN[scene.json]
    FACTS[Prolog facts]
  end

  subgraph runtime [Runtime]
    SRV[server.py<br/>static and /api]
    VIEW[viewer<br/>three.js and Spark]
    PL[SWI-Prolog<br/>memories.pl]
  end

  VID --> FR
  MAN --> ST
  FR --> ST
  GEO --> ST
  FP --> ST
  ST --> FX
  FX --> ST
  ST --> SPL
  ST --> SCN
  ST --> FACTS
  SPL --> SRV
  SCN --> SRV
  FACTS --> PL
  SRV --> VIEW
  VIEW -->|question| Q
  Q --> SRV
  SRV --> PL
  PL --> VIEW
```

The pipeline is a fold. `memories/pipeline.py` lists nine stages. `fp.run_steps` runs them in order. Each stage is `Build -> Result[Build]`. The first `Err` stops the fold and names the stage that failed. `Build` is a frozen record. GPU tools, files, and the COLMAP database stay in `effects.py`, which returns `Result` values so the core never sees an exception.

## Stages

| Stage | Module | What it writes |
|---|---|---|
| `extract` | `frames.py` | Sharpest frame in each `1/fps` window, long side 1920 px |
| `fast` | DA3-Streaming via `effects.py` | One shared camera path and a point cloud per visit |
| `preview` | `scene.py` | Viewer files so the point cloud is usable before training |
| `match` | COLMAP SIFT | Features and pairs: time neighbours, nearby views, and cross-visit views |
| `refine` | COLMAP bundle adjustment | One lens per visit and a pose for every kept frame, all in one model |
| `split` | `colmap_io.py` | One scene per visit, still the same coordinate frame |
| `train` | gsplat | One Gaussian splat per visit, half resolution, pose optimisation |
| `anchor` | COLMAP `image_registrator` | Separately filmed clips placed in the room |
| `export` | `splat.py`, `facts.py` | `.splat`, clip video, `scene.json`, Prolog facts |

Each stage is wrapped by `memoised`. The stamp is a hash of that stage's inputs chained to the previous stage's hash. A label or clip edit re-runs only `anchor` and `export`.

DA3 puts every visit in one space in a few minutes. That pose guess is not accurate enough to train on (about 17–21 dB). COLMAP then refines every visit together, using pairs that cross visits, and gsplat trains one splat per visit (about 31–36 dB on the kitchen sample). The export applies one similarity transform so the browser frame matches the COLMAP frame, and it drops floaters only when that visit's held-out frames lose at most 0.3 dB.

A manifest can set `"poses": "sfm"`. The student lounge does. That path builds cameras from the matches instead of starting from DA3 poses. Later visits can also be registered into a finished model with the earlier cameras held fixed (`scout/`, used for the Dec 1 lounge walks). The default for every other place is `"da3"`.

## Runtime

`python -m memories serve` starts `ThreadingHTTPServer`. Routing is a function, `(method, path, query, headers) -> Response`. The handler class only writes that response.

| Route | Role |
|---|---|
| `/`, `/src/*`, `/style.css` | Viewer, plain ES modules, no build step |
| `/data/<place>/*` | That place's `viewer_data`, including byte ranges for video |
| `/api/places` | One card per built place |
| `/api/ask?place=&q=` | English question, then Prolog |
| `/api/changes?place=` | Saved object-count report, when one exists |

`questions.py` turns a sentence into a small JSON record (`changes`, `first_seen`, `as_of`, `search`, …). `search.py` sends that JSON to SWI-Prolog. `prolog/api.pl` reads the request as data and asserts facts term by term. User text never becomes Prolog source.

`prolog/memories.pl` states the relations: next visit, as-of a date, appeared, disappeared, clip search. Prolog does the search.

The viewer splits the same way. `viewer/src/state.js` is pure: blend weights for the time slider, which clips belong to the current visit, demo steps, coverage ("was this spot filmed?"). `viewer/src/main.js` owns the three.js and Spark scene and dispatches actions into that reducer. Spark renders the `.splat` files. Neighbouring visits cross-fade, so the time slider is a time-lapse of the room.

## Where each paradigm sits

| Piece | Paradigm | Why |
|---|---|---|
| Keyframes, geometry, splat maths, question parser | Functional | Same input, same output. Streams stay lazy. Hypothesis checks the geometry laws. |
| Pipeline fold and `Result` | Functional core | Failure is a value. The first error stops the fold. |
| `effects.py`, COLMAP, gsplat, ffmpeg | Imperative shell | Processes, files, and the GPU do not belong in the core. |
| Prolog memory search | Logic | "Appeared" and "as of this day" are relations. The request is JSON, so questions cannot inject goals. |
| `state.js` / `main.js` | Pure reducer, imperative shell | The 4D behaviour is tested without a browser. three.js owns the GPU objects. |
| `contrast/keyframes_oop.py` | OOP, on purpose | The same selector as a class, with a mutable default. It shows the leak the pure version cannot have. |

## What is not this pipeline

`android/`, `link/`, `scout/`, and `roomscout.cmd` are Room Scout, a capture app and its registration helpers. They stay in the repo. Their tests are separate from `scripts/test.sh`. Object detection in `memories/objects.py` and `memories/tools/detect_frames.py` is a pure core plus a Grounding DINO script. It is not a pipeline stage yet. [APPROACH.md](APPROACH.md) section 7 is the plan that would replace hand-written object labels.
