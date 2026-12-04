# Architecture

Back in Memories turns phone videos of one indoor place, filmed on several visits, into one photo-real Gaussian splat per visit, all in one shared space. A browser walks that space, slides through time, opens a clip where it was filmed, and asks what changed. Measurements are in [APPROACH.md](APPROACH.md).

## Four parts

```mermaid
flowchart TB
  subgraph capture [1. Capture]
    PH[Any phone video]
    APP[Kotlin + ARCore<br/>marks weak spots while filming]
  end

  subgraph pipeline [2. Pipeline — nine memoised stages]
    EX[extract<br/>sharpest frame per window]
    FA[fast<br/>DA3 shared space]
    PR[preview]
    MA[match<br/>COLMAP SIFT]
    RE[refine<br/>bundle adjustment]
    SP[split<br/>one scene per visit]
    TR[train<br/>gsplat]
    AN[anchor<br/>place separate clips]
    OUT[export<br/>.splat scene.json facts]
    EX --> FA --> PR --> MA --> RE --> SP --> TR --> AN --> OUT
  end

  subgraph server [3. Server]
    HTTP[http.server<br/>files and range requests]
    ASK["/api/ask"]
  end

  subgraph viewer [4. Viewer and search]
    UI[three.js + Spark<br/>pure reducer]
    PL[SWI-Prolog<br/>change next_capture as_of]
  end

  PH --> EX
  APP -->|video only| EX
  OUT --> HTTP --> UI
  UI --> ASK --> PL
  PL --> UI
```

The Android app tracks the phone and shows parts of the room that are missing or weakly covered. Its coordinates are not used in the build. Only the video is.

A place is `places/<place>/manifest.json`: visits, videos, dates, target frame rate, pose mode (`"da3"` or `"sfm"`), labelled objects, and clips.

## Pipeline as a fold

A build is an immutable record (`Build` in `memories/stages.py`). Each stage is `Build -> Result[Build]`, and a `Result` is `Ok` or `Err` (`memories/fp.py`). `run_steps` is a reduce over the nine stages in `memories/pipeline.py`. The first `Err` passes through untouched, so the run stops at the stage that failed and the message names that stage.

`memoised` wraps every stage. The key is a hash chain of that stage's inputs and settings plus the previous stage's hash. A re-run skips every stage whose inputs did not change. Editing labels or clips re-runs `anchor` and `export` only.

Side effects live in `memories/effects.py`: starting COLMAP or gsplat, writing files, reading the database. Each call returns a `Result`, so the functional core never sees an exception.

| Stage | What it does |
|---|---|
| `extract` | Sharpest frame in each `1/fps` window. A generator scores frames by Laplacian variance. Memory stays flat for any video length. Long side 1920 px |
| `fast` | Depth Anything 3, streaming, all visits in one run, so they share one coordinate frame. Point cloud per visit |
| `preview` | Viewer files so the point cloud is usable before training |
| `match` | COLMAP SIFT, one camera per visit. Pairs are time neighbours, nearby views, and views from other visits. In `"sfm"` mode, `match_gpu.py` scores pairs on the GPU and SIFT uses a lower contrast threshold so plain walls still produce points |
| `refine` | Bundle adjustment of every visit together: lens, distortion, and pose. `"sfm"` builds the cameras from the matches instead of starting from DA3 poses |
| `split` | One scene per visit, still the same frame |
| `train` | One Gaussian splat per visit. Half resolution, pose optimisation. The lounge uses 30,000 steps |
| `anchor` | A clip cut from the walk uses its middle keyframe's pose. A separately filmed clip is registered with COLMAP `image_registrator` |
| `export` | `.splat` at 32 bytes per Gaussian, clip video with metadata stripped, `scene.json` (dates, cameras, clips, objects), Prolog `seen/2` and `capture/3` |

## Data flow

Frames are chosen lazily: `pick_sharpest` is `groupby` + `max` over an iterator (`memories/frames.py`).

Camera positions come from Depth Anything 3 followed by COLMAP refinement (`"da3"`, the default) or from COLMAP SIFT matching and the incremental mapper (`"sfm"`). gsplat then trains one scene per visit, starting from the SfM points. A similarity transform in `memories/geometry.py` moves each splat into the viewer frame. Composition and inverse of that transform are property-tested.

The export writes `scene.json` and the Prolog facts from the same record, so the viewer and the search cannot disagree about which visit exists.

## Joining visits that were filmed differently

The first lounge capture was three quick walks, each looking one way, filmed with two lenses in a large, plain, glossy room. Depth Anything 3's poses were far enough off that COLMAP rejected most matches. The walks barely joined. The worst walk scored 15.3 dB. The three walks sat at 22.9 / 15.3 / 22.2 dB.

The fix has two parts.

1. The lounge manifest sets `"poses": "sfm"`. Matches are scored on the GPU, and SIFT is allowed a lower contrast threshold so plain walls still yield points. Cameras are solved from those matches instead of being pulled toward DA3's guess.
2. A careful second visit that scanned every wall from many angles acts as a bridge. It shares points with every quick walk.

Together they placed **1,901 of 1,990** frames in one model. The same three walks then scored **28.6 / 22.1 / 27.6 dB**, about 6 dB higher per walk, with longer training (30,000 steps instead of 7,000). Later walks that were registered into that finished model still contained cameras that jumped between neighbouring frames. `walk_keep` drops a frame unless it sits in a run of linked frames (at most 0.08 rooms and 35 degrees per frame, at least 8 frames). That check alone lifted one walk from 18.0 to 21.1 dB.

The Kotlin app is the safeguard for the next capture: it shows weak spots while filming, so the bridge does not have to be discovered after the fact.

## Floaters and object counts

Floaters are Gaussians that are invisible from the training views and visible from a new angle. Three rules remove them: haze (opacity under 2%), needles (more than 10 times longer than wide, and longer than 1% of the room), and strays (more than two room-widths from every camera). `splat.choose_rules` keeps a rule only while held-out PSNR on that visit stays within 0.3 dB. If the measurement fails, nothing is removed. The same fixed thresholds were not safe on every sample. On one desk visit they cost about 15 dB, because distant walls were treated as strays.

Object counting is a pure core in `memories/objects.py` plus `memories/tools/detect_frames.py` and `count_objects.py`. It is not one of the nine build stages yet. Grounding DINO Tiny draws boxes for a word list. The box threshold is 0.35. Twenty renders per visit are the views that get counted. Each box is placed at the depth of the surface inside it. For see-through objects such as a chair frame, a low percentile of the depths is used so the box lands on the nearest surface instead of the wall behind it. Boxes with the same name that land within 0.05 of the room size, in at least two views, merge into one object. A chair seen in ten views counts once.

On two lounge visits that count produced 6 then 7 chairs, 4 tables, 2 refrigerators, 1 sofa, and 0 vending machines. The vending machine is never detected, so automatic "what changed" is not reliable yet. The questions the viewer asks still read the hand labels in the manifest. Prolog owns appeared and missing. A detector cannot add a fact by itself, and a typed question cannot become Prolog code.

## Server, search, viewer

`python -m memories serve` starts `ThreadingHTTPServer`. Routing is `(method, path, query, headers) -> Response`. The handler class only writes that response.

| Route | Role |
|---|---|
| `/`, `/src/*`, `/style.css` | Viewer. Plain ES modules, no build step |
| `/data/<place>/*` | That place's `viewer_data`, with byte ranges so video can seek |
| `/api/places` | One card per built place |
| `/api/ask?place=&q=` | English question, then Prolog |
| `/api/changes?place=` | Saved object-count report, when one exists |

`questions.py` maps a sentence to a JSON record (`changes`, `first_seen`, `as_of`, `search`, and the rest). `prolog/api.pl` reads that JSON as data and asserts facts term by term. `prolog/memories.pl` states `change/3`, `next_capture/2`, and `as_of/2`. "Appeared" is negation as failure (`\+`). Backtracking returns every answer.

`viewer/src/state.js` is pure. Blend weights are a function of the slider. Clips, demo steps, and coverage ("was this spot filmed?") are functions of the scene and the camera. `main.js` owns the three.js and Spark objects and dispatches actions. A reducer step returns a new state, such as `{...s, t: a.t}`. Neighbouring visits cross-fade, so the slider is a time-lapse of the room.

## Where each paradigm sits

| Part | Language and paradigm | Why this one |
|---|---|---|
| Frame selection | Python, functional and lazy | `pick_sharpest` is `groupby` + `max` over an iterator |
| Geometry and splat maths | Python and NumPy, pure functions | One similarity transform moves a visit into the shared space. Composition and inverse are property-tested |
| Pipeline | Functional core, imperative shell | Frozen records, `Result`, `run_steps`, `memoised`, `attempt` |
| Memory search | SWI-Prolog, logic | The relations are the specification. Prolog does the search |
| Viewer | JavaScript, pure reducer and imperative shell | UI state is tested without a browser. three.js owns the GPU objects |
| Capture guide | Kotlin, ARCore | The phone's tracking is object state, and it belongs on the device |
| Contrast example | Python, imperative and OOP | `contrast/keyframes_oop.py` is the same selector as a class. A mutable default list leaks. The pure version cannot have that bug |

## Tests

51 pytest functions, including Hypothesis checks for frame selection, transform laws, `Result` monad laws, and see-through placement. 20 plunit tests for change, first-seen, and as-of. 34 `node:test` tests for the reducer, blend weights, and uploads. `scripts/test.sh` runs all three. The kitchen manifest is the end-to-end build.
