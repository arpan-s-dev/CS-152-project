# Final approach: how phone videos become a 4D memory space

This document fixes the method and records why each choice was made, with the evidence from our own tests.
All numbers come from an RTX 4060 Laptop GPU (8 GB) with WSL2 Ubuntu (7.7 GB RAM).

## 1. The problem

The input is a few phone videos of one place, filmed on different visits. These may be days apart, or hours apart on the same day.

We want:
- **(a)** every visit as a photo-real 3D scene;
- **(b)** all visits in **one shared space**, so that a fixed viewpoint can be compared across time;
- **(c)** memory clips placed where they were filmed;
- **(d)** questions about what changed.

The hard part is (b). Each visit reconstructed on its own lands in its own coordinate frame, with its own scale.

## 2. The method

| # | Stage | What it does | Key settings |
|---|---|---|---|
| 1 | Keyframes | Splits each video into windows of 1/fps seconds and keeps the sharpest frame (Laplacian variance) of each. Frames are stored at a 1920 px long side. | 5 fps for room walks, 10 fps for short clips |
| 2 | Fast model | Runs **DA3-Streaming** on all visits' keyframes in one run, in time order, so every visit lands in one shared space. Writes a point cloud per visit for the preview. | DA3-BASE, chunk 60, overlap 30, loop closure off (fits 8 GB) |
| 3 | Matching | Runs COLMAP SIFT with **one camera (lens) per visit**. The image pairs come from the DA3 poses: time neighbours, nearest views from the same visit, and nearest views from every other visit. The cross-visit pairs are what tie the dates together. | 5 + 8 + 4 per other visit; angle under 60° |
| 4 | Refinement | Starts from the DA3 poses and each visit's DA3 focal length, then alternates triangulation and **bundle adjustment of all visits together** (lens, distortion and poses). | 5 rounds |
| 5 | Split | Makes one scene per visit from the same refined model, so all scenes share one frame. | |
| 6 | Splats | Trains one Gaussian splat per visit with gsplat. | 7000 steps, half resolution, camera-pose optimisation. The student lounge uses 30,000 steps (`splat_steps` in its manifest). |
| 7 | Clip placement | Registers 3 frames of each separately filmed clip into the refined model (COLMAP `image_registrator`). Walk-through clips use the pose of their middle keyframe. | |
| 8 | Export | Removes floaters only where that visit's held-out frames show it is nearly free (section 3b), converts each splat into the viewer space (one similarity transform) and writes a `.splat` file. Also re-encodes the clips without metadata and writes `scene.json` and the Prolog facts. | |

Every stage is memoised by a hash chain of its inputs, so editing labels or clips re-runs only stages 7–8.

## 3. Why this method: what we tried and measured

| Approach | Result on our videos | Verdict |
|---|---|---|
| **LingBot-Map**, a streaming SLAM-style model, as the live model | Peak 7.5 GB for 183 frames. Camera paths zig-zag on the long room walks (jitter 1.26–1.50; 0 is smooth). It only worked on its own demo loop (0.46). | Rejected |
| **COLMAP from scratch** (classic SfM) | The rooms split into pieces: room_A into 5 (largest 54 of 183 frames), room_B into 8 (largest 41 of 283), room_C into 3 (largest 198 of 418). Plain walls and a forward walk give too little overlap. | Rejected as a first step; kept as the refiner |
| **DA3 single pass** (all frames at once) | Fine on 10 s clips, but the 1–1.5 min walks fall apart. | Rejected for walks |
| **DA3-Streaming** | One coherent path for every walk: room_A 458 frames in 114 s (jitter 0.48), room_B 283 frames in 71 s (0.66), room_C 418 frames in 114 s (0.59). The 5 kitchen visits fell into one space in 134 s. | **Fast model** |
| gsplat on DA3 poses directly | room_B 17.4 dB; kitchen visit 1 21.0 dB. DA3's lens guess is off: it gave 1100 px where COLMAP measured about 946. | Not accurate enough |
| COLMAP refinement of DA3 poses, then gsplat (one visit) | room_C rose to 23.1 dB (median 24.1, best 30.9). | Better |
| **Joint refinement of all visits with cross-visit pairs**, then gsplat per visit | Kitchen rose to **30.6–33.2 dB** (SSIM 0.94–0.96), from 20.6. | **Accurate model** |

Gaussian splats over meshes or NeRFs: they train in about 3 minutes per visit on 8 GB and render in a browser (Spark + three.js). Each visit's `.splat` is about 10 MB.

### 3b. Floater cleanup, measured

Splats are trained to reproduce the photos from the filmed positions. Seen from elsewhere, some of them show up as streaks. Most are **needles**: about 1% of the splats are more than 10× longer than they are wide and line up with the viewing rays. Each rule was measured on kitchen visit 1's held-out frames:

| Rule (removes ...) | Share removed | Held-out PSNR (32.47 with none) |
|---|---|---|
| Nearly transparent: opacity < 2% | 10.6% | 32.42 (−0.05) |
| Nearly transparent: opacity < 6% | 30.7% | 30.81 (−1.66) |
| Needles: > 10× elongated and > 1% of the room | 2.8% | 32.26 (−0.21) |
| Needles: > 6× elongated and > 0.5% of the room | 12.6% | 30.82 (−1.65) |
| Strays: > 2 room-widths from every camera | 0.1% | 32.40 (−0.07) |
| **Chosen: 2% / 10× / 2 rooms together** | **13%** | **32.14 (−0.33)** |

The stricter rules look cleaner from far away but lose 1.7 dB each, because the many faint splats add up to real detail.

**The same thresholds were not safe on the other samples.** Applied unchanged, they cost the desk scene up to
15 dB (visit 4: 33.6 → 18.6 dB) and bedroom visit 5 7.9 dB:

| Visit | "Strays" removed | Held-out PSNR before → after |
|---|---|---|
| Kitchen visit 1 (where the rules were tuned) | 46 | 32.46 → 32.13 |
| Kitchen visit 3 | 800 | 31.27 → 29.47 |
| Desk visit 1 | 8,464 | 36.16 → 30.52 |
| Desk visit 4 | 78,800 | 33.61 → 18.61 |
| Bedroom visit 5 | 38,487 | 32.06 → 24.18 |

The cause is the "stray" rule. On the desk the cameras circle a small area, so the office walls in the background
are "far from every camera" and were deleted. So the cleanup is now **measured per visit**
(`splat.choose_rules`): it tries haze, then needles, then strays, and keeps a rule only while the total loss on
that visit's held-out frames stays within 0.3 dB. The export writes what each rule would remove, the PSNR with
it, and whether it was used to `splats/<visit>.splat.json`. If the measurement fails, nothing is removed.

### 3c. The student lounge: why the first build was the weakest

The lounge (three walks on Nov 18, filmed on a phone) scores 22.9 / 15.3 / 22.2 dB, against 28–36 dB for the
samples. The COLMAP model shows why:

| Measure | Lounge (v1 / v2 / v3) | Bedroom sample (for comparison) |
|---|---|---|
| Features per frame (median) | 2,589 / 2,137 / 3,285 | 5,854–8,484 |
| Matched pairs per frame (median) | 11 / 12 / 12 | 19–28 |
| 3D points per frame (median) | 424 / **73** / 596 | 1,642–3,234 |
| 3D points shared by two visits | v1–v2: 59, v2–v3: 283, v1–v3: **2** | 1,983–20,454 per pair |

So the frames do match, but few matches survive triangulation. Refinement starts from DA3's poses and rejects
matches that are more than 4 px off. In a large, glossy, plain room filmed with two different lenses (walks 1 and 3
ultra-wide, walk 2 narrower), DA3's poses are further off than that. Visit 2 is then held only by DA3's guess, and
its splat cannot fit (15 dB).

Two fixes, tested on a copy of the lounge:

| Fix | Visit 2 points per frame | Shared points | Frames kept |
|---|---|---|---|
| None (current) | 73 | 59 / 283 / 2 | 1160 / 1160 |
| A. Coarse-to-fine limits (16 → 8 → 4 px) | 116 | 13 / 1,538 / 3 | 1160 / 1160 |
| B. Full SfM from the same matches (`colmap mapper`) | 389 | 1,553 / 4,190 / 90 | 657 / 1160, split into 5 pieces |

A helps visit 2 a little but still leaves walk 1 unlinked. B links the visits well but loses 43% of the frames.
Neither is a clean fix. Correction (Nov 24): both tests started from DA3's lens guess for the ultra-wide walks
(about 1,200-1,250 px), while the measured lens is about 950 px, so they do not show that the footage was the cause.

**Update (Nov 30).** A fourth visit was filmed on Nov 24. It is four walks in three minutes, around the walls and
between the tables, with the 1.0x and the 0.6x lens. The lounge was then rebuilt with all four visits in sfm mode
(`"poses": "sfm"`). That mode builds the cameras from the matches instead of starting from DA3's poses. It placed
1,901 of the 1,990 frames. The same three Nov 18 walks now score 28.6 / 22.1 / 27.6 dB, and the Nov 24 visit
scores 27.6 dB. They also trained longer: 30,000 steps instead of 7,000.

The viewer adds a second safeguard. When the camera is somewhere a visit never filmed, a hint offers **"Go to a filmed view"** (key **F**), which flies to the nearest filmed position, weighing both position and viewing direction.

### 3d. Later visits: placing the Dec 1 walks in the November space

Three more walks were filmed on Dec 1, at 4:22, 7:08 and 7:42 PM. They were first built on their own and then
moved into the November space with one similarity transform. That build was weak (15 to 17 dB), and no single
transform could line it up, so the December rooms sat apart from the November ones in the viewer.

The fix places the December cameras directly in the November model. Every December frame was registered into the
finished November COLMAP model, with the November cameras held fixed (`colmap image_registrator`). 1,055 of 1,111
frames registered, with a mean reprojection error of 0.84 px. Each Dec 1 visit was then trained from scratch on these
cameras (30,000 steps, pose refinement on). Its splat is built in the November space, so it needs no transform.

Some registrations were wrong. Two frames a fifth of a second apart would jump across the room or turn by up to
168 degrees. About 2 to 3 percent of the November frames do this, and 12 to 25 percent of the December frames. These
cameras smear the splat. On the first try, visit v5 scored 18.0 dB, and its test views with jumping cameras averaged
14.5 dB.

A path check now drops them (`walk_keep` in `scout/december_scene.py`). Two neighbouring frames link when the camera
moved at most 0.08 rooms and turned at most 35 degrees per frame. A frame is kept only in a run of at least 8 linked
frames. The check keeps 92 to 100 percent of each November walk, and 66, 81 and 91 percent of the Dec 1 walks.

| Dec 1 visit | Built alone, then moved | Registered, all frames | Registered, path check |
|---|---|---|---|
| v5 (4:22 PM) | 17.3 dB | 18.0 dB | 21.1 dB (244 frames) |
| v6 (7:08 PM) | 15.3 dB | not trained | 19.7 dB (376 frames) |
| v7 (7:42 PM) | 16.1 dB | not trained | 19.2 dB (201 frames) |

The alignment was measured on the splats themselves: the share of solid splats that lie within 0.03 rooms of a
solid splat of November v4. The November visits reach 97 to 98 percent. The Dec 1 splats built alone reached 76 to
91 percent, and the new ones reach 90 to 95 percent. No visit is shifted as a whole: the mean offset of matched
splats is under 0.001 rooms for every visit. In the viewer, the walls, columns, lights and tables of v6 and v7 sit
where November's are. The remaining gap is the room itself changing, with jackets, coats and people, plus loose
splats in places few frames saw.

Limits: v5 lost most of the last third of its walk, because those frames never registered well. The Dec 1 scores
stay below November's, with fewer frames kept and people moving through the room.

The timeline now shows five visits: v1, v3, v4, v5 and v6. Three are left out because they render poorly. v2
(Nov 18, 5:19 PM, 22.1 dB) is smeared. v7 (Dec 1, 7:42 PM, 19.2 dB) kept only 201 frames and breaks up away from
its path. v8, a Room Scout walk from Nov 24, was built by the Room Scout pipeline and only moved into the November
space, so it has no model to render the time-lapse from yet.

## 4. Generalisation built into the final version

- **Several visits on one day.** A visit has a date and, optionally, a time. Prolog orders visits as `date(Y,M,D,H,Min)` terms. "As of a day" means the end of that day.
- **Different lenses per visit.** Each visit has its own COLMAP camera, refined separately. Your lounge needs this: walks 1 and 3 used the ultra-wide lens and walk 2 a narrower one.
- **Separately filmed clips.** A clip can be its own video, for example a person filmed from a fixed spot. It is placed by registering its frames against the room. If it can't be placed, it still appears in search but gets no 3D screen.
- **Different frame sizes.** The pipeline stops early with a clear message if visits differ in orientation or aspect ratio, because DA3-Streaming batches frames.

## 5. Results across samples

Seven places, built with the same pipeline and the same settings. Quality is the held-out PSNR of each visit's
splat (every 8th frame is never trained on), after the measured floater cleanup.

| Place | Source | Visits | Frames | Lens per visit (px) | Quality per visit (dB) |
|---|---|---|---|---|---|
| Office desk | SceneDiff, phone | 4 | 445 | 1663–1670 | 36.2 / 35.4 / 34.6 / 33.6 |
| Kitchen | SceneDiff, phone | 5 | 569 | 1663–1669 | 32.3 / 33.3 / 31.2 / 30.7 / 31.7 |
| Bedroom | SceneDiff, phone | 5 | 593 | 1630–1667 | 31.4 / 27.7 / 29.0 / 31.3 / 31.9 |
| Living room | SceneDiff, phone | 2 | 258 | 1584 / 1657 | 30.0 / 29.6 |
| Second bedroom | SceneDiff, phone | 2 | 282 | 1567 / 1491 | 28.1 / 28.0 |
| Whole bedroom | ARKitScenes, iPad | 3 | 875 | 1590–1593 | 23.3 / 23.4 / 20.3 |
| Student lounge (sfm mode) | our own phone videos | 5 shown | 2261 | Nov: 936 to 1647 (two lenses). Dec 1: 1321 | 28.6 / 27.6 / 27.6 / 21.1 / 19.7 |

What the numbers say:

- **One space for all visits works on every sample.** The joint bundle adjustment kept every frame of every visit
  (875 of 875 for the whole bedroom). The lounge, built in sfm mode, placed 1,901 of its 1,990 November frames. Its Dec 1 walks registered 1,055 of
  1,111 frames into that model, and 821 passed the path check (section 3d).
- **The per-visit lens is measured consistently.** Visits filmed with the same device agree to within 1–3%
  (kitchen 1663–1669 px, iPad 1590–1593 px). The lounge's two values are a real difference: two different lenses.
- **Quality follows the footage, not the method.** The SceneDiff clips are short, slow and close up: 28–36 dB.
  The whole-room iPad loops point at a bright window, the ceiling and the floor, with some motion blur: 20–23 dB.
  The lounge is large and glossy and was filmed with two lenses. Its first three walks scored 15 to 23 dB on their
  own, and 22.1 to 28.6 dB once the Nov 24 visit was added (section 3c). The Dec 1 walks score 19.2 to 21.1 dB
  (section 3d).
- **The floater cleanup now costs at most 0.27 dB anywhere** (bedroom visit 3). The old fixed rules cost up to 15 dB
  (section 3b).
- **Time:** about 5–11 min of splat training per visit on the 8 GB GPU. Matching and refinement take 4–30 min per
  place, growing with the number of frames. Three builds were stretched by hours because the PC went to sleep
  mid-run, so keep the machine awake during a build.

The whole bedroom is the only sample where every visit circles the whole room, so it is the one that gives a sense
of direction. Its three scans were made minutes apart, so its "what changed" answers are honestly empty. Two of its
visit-1 camera poses are wrong (nearly two room-widths outside the room). The viewer ignores cameras more than one
room-width from the middle of the walk when it chooses a start view or plans the demo.

## 6. Limits and how to film

- **Coverage:** a spot that a visit never filmed renders smeared for that visit, and the viewer warns about it. Film the same areas on every visit.
- **Changes are labelled by hand:** the `objects` in each manifest are hand labels. Section 7 is the requirement that replaces them.
- **Moving people:** they become ghosts in the splats. Film people as separate clips instead; those play as video in 3D.
- **Whole rooms need a whole loop.** SceneDiff's clips are 10–15 s and show one side of a room. That is enough to
  spot a changed object, but in 3D you lose your sense of direction. For a whole room (the ARKitScenes bedroom),
  each visit is one slow loop past every wall that ends where it started.
- **Filming tips:**
  - Use the same lens on every visit (1× is easiest).
  - Use a portrait 16:9 frame.
  - Film at 30 fps and turn Super Steady off.
  - Turn slowly at a few spots, walk slowly between them, and keep furniture in view.

## 7. Requirements that make "what changed" original

The search compares objects typed into the manifest. That answer is only as original as the notes. These three requirements replace the notes. The first two have a pure core in `memories/objects.py` and a detector script, `memories/tools/detect_frames.py` (Grounding DINO tiny). They are not a pipeline stage yet. The third is not built.

1. **Label objects with a model.** A small open-vocabulary detector names objects in the frames. Each box is placed with that frame's camera and the depth of the points inside the box. Boxes of one label that land close together in one visit become one object. The hand labels stay as the score (`score_labels`), not as the facts the search reads.

2. **Read the object difference on each render approximation.** A visit is two approximations of the room: the fast point cloud and the photo-real splat, in one space. Compare objects across visits on one approximation at a time (fast with fast, splat with splat). An object is missing or new only where the other visit filmed that spot. If the two approximations of the *same* visit disagree, that is uncertainty, not a change. A smear, a floater, or a gap in coverage is not a change.

3. **A very small model finds the difference; a large language model explains it.** Paired renders of one viewpoint go to a checker smaller than the detector. It returns only the regions and labels that differ. A large language model sees that short record, not the room, and writes the sentence a person reads. It does not decide the facts.

Three concerns cut across the three requirements.

- **Separation.** Detection, placement, comparison, and wording are different stages. Prolog still owns appeared and missing. The language model cannot add a fact, and typed questions still cannot become Prolog code.
- **Approximation.** A render is not the room. Coverage gates every event. The two approximations of one visit are never treated as two days.
- **Cost.** The checker runs on the 8 GB laptop. The language model sees a few crops, not every frame.
