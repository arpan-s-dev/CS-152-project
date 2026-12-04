// Pure functions for the viewer: no DOM, no three.js, no mutation. The 4D logic lives here and is unit-tested;
// main.js only draws what these functions return.

/** How visible each date is at slider position t (0 .. n-1). Neighbouring dates cross-fade; weights sum to 1. */
export const blendWeights = (n, t) => {
  const tt = Math.min(Math.max(t, 0), n - 1);
  return Array.from({ length: n }, (_, i) => Math.max(0, 1 - Math.abs(tt - i)));
};

export const dateIndexAt = (n, t) => Math.min(n - 1, Math.max(0, Math.round(t)));

/** Clips belonging to the date the slider is closest to. */
export const clipsAt = (scene, t) => {
  const date = scene.dates[dateIndexAt(scene.dates.length, t)];
  return scene.clips.filter((c) => c.capture === date.id);
};

/** Time-lapse playback: rest on each date for `dwell` s, then glide to the next in `move` s. Returns t. */
export const timelapseT = (elapsed, n, dwell = 1.4, move = 0.9) => {
  const per = dwell + move;
  const k = Math.floor(elapsed / per);
  if (k >= n - 1) return n - 1;
  const f = (elapsed - k * per - dwell) / move;
  const ease = (x) => x * x * (3 - 2 * x);
  return f <= 0 ? k : k + ease(Math.min(f, 1));
};

// ---- camera maths -----------------------------------------------------------------------------------------------
// Poses arrive as row-major 4x4 camera->world matrices in the OpenCV convention (x right, y down, z forward).
// three.js cameras look down -z with y up, so we flip the y and z axes. Output is column-major (Matrix4.fromArray).
export const cvToThreeMatrix = (c2w) => {
  const R = (r, c) => c2w[r * 4 + c];
  const flip = [1, -1, -1];
  const cols = [0, 1, 2].map((c) => [0, 1, 2].map((r) => R(r, c) * flip[c]));
  return [...cols[0], 0, ...cols[1], 0, ...cols[2], 0, R(0, 3), R(1, 3), R(2, 3), 1];
};

export const cvPosition = (c2w) => [c2w[3], c2w[7], c2w[11]];
export const cvForward = (c2w) => [c2w[2], c2w[6], c2w[10]];

/** Where a clip's video screen goes: `distance` in front of the camera that filmed it, filling its view. */
export const screenPlacement = (c2w, fovYDeg, aspect, distance) => {
  const m = cvToThreeMatrix(c2w);
  const h = 2 * distance * Math.tan((fovYDeg * Math.PI) / 360);
  // translate by (0, 0, -distance) in the camera's own frame: column 3 += -distance * column 2
  const moved = [...m.slice(0, 12), m[12] - distance * m[8], m[13] - distance * m[9], m[14] - distance * m[10], 1];
  return { matrix: moved, width: h * aspect, height: h };
};

const sub = (a, b) => a.map((x, i) => x - b[i]);
const norm = (a) => Math.hypot(...a);
const dot = (a, b) => a.reduce((s, x, i) => s + x * b[i], 0);

/** How well a date's cameras covered this viewpoint: 0 = filmed from right here; above ~0.5 = not really filmed.
 * cams: [[x, y, z, fx, fy, fz], ...] (positions + forward directions, viewer space). */
const viewScore = (c, pos, f, room) =>
  norm(sub(c.slice(0, 3), pos)) / room + 0.5 * Math.acos(Math.min(1, Math.max(-1, dot(c.slice(3), f))));

export const coverageScore = (cams, pos, fwd, room) => {
  if (!cams.length) return Infinity;
  const f = fwd.map((x) => x / norm(fwd));
  return Math.min(...cams.map((c) => viewScore(c, pos, f, room)));
};

/** The filmed camera closest to the current view (position + direction); -1 when the visit has no cameras. */
export const nearestCamera = (cams, pos, fwd, room) => {
  const f = fwd.map((x) => x / norm(fwd));
  return cams.reduce((best, c, i) => {
    const s = viewScore(c, pos, f, room);
    return s < best.s ? { i, s } : best;
  }, { i: -1, s: Infinity }).i;
};

// ---- camera cones -------------------------------------------------------------------------------------------------
const add = (a, b) => a.map((x, i) => x + b[i]);
const scale = (a, k) => a.map((x) => x * k);
const unit = (a) => scale(a, 1 / (norm(a) || 1));
const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];

/** One filmed frame as a wireframe cone (pyramid): 8 line segments = 16 points, flattened [x,y,z,...].
 * cam = [x, y, z, fx, fy, fz] (position + viewing direction, viewer space, +Y up). */
export const frustumLines = (cam, fovYDeg, aspect, depth) => {
  const p = cam.slice(0, 3);
  const f = unit(cam.slice(3));
  let r = cross(f, [0, 1, 0]);
  r = norm(r) < 1e-6 ? [1, 0, 0] : unit(r);
  const u = cross(r, f);
  const h = depth * Math.tan((fovYDeg * Math.PI) / 360);
  const w = h * aspect;
  const c = add(p, scale(f, depth));
  const k = [[-1, -1], [1, -1], [1, 1], [-1, 1]].map(([a, b]) => add(c, add(scale(r, a * w), scale(u, b * h))));
  const seg = [[p, k[0]], [p, k[1]], [p, k[2]], [p, k[3]], [k[0], k[1]], [k[1], k[2]], [k[2], k[3]], [k[3], k[0]]];
  return seg.flat(2);
};

/** Cones fade out near the eye: invisible within 6% of the room, fully drawn beyond 26%. */
export const coneFade = (distance, room) => Math.min(1, Math.max(0, (distance / room - 0.06) / 0.2));

const smooth = (x) => { const k = Math.min(1, Math.max(0, x)); return k * k * (3 - 2 * k); };

/** All cones of a visit: hidden while you stand in a filmed view (clean photo-real picture), drawn once you pull
 * back to an unfilmed spot (coverage score from coverageScore: 0 = filmed here, ~1 = far from every frame). */
export const conesOpacity = (score) => smooth((score - 0.3) / 0.6);

/** A memory clip's video screen: full once you step into it; otherwise it fades out when you stand where it was
 * filmed (it would sit on top of the same scene, slightly off) and shows as a small screen from further away. */
export const clipScreenOpacity = (distanceToFilmingSpot, room, inside) =>
  (inside ? 1 : smooth((distanceToFilmingSpot / room - 0.25) / 0.35));

/** The filmed frame that looks at the most of what this visit filmed: the place to start. -1 if no cameras.
 * Each frame "looked at" the point half a room ahead of it; we count how many of those points each frame sees. */
export const bestView = (cams, room, halfAngleDeg = 25) => {
  const cos = Math.cos((halfAngleDeg * Math.PI) / 180);
  const targets = cams.map((c) => add(c.slice(0, 3), scale(unit(c.slice(3)), 0.5 * room)));
  const inliers = inlierCams(cams, room);
  const level = inliers.filter((c) => Math.abs(unit(c.slice(3))[1]) < 0.35);   // held level, within ~20 degrees
  const ok = new Set(level.length ? level : inliers);  // a view of the floor or ceiling is a poor first picture
  const sees = (c) => {                               // only spots within reach count: from far away everything
    const p = c.slice(0, 3);                          // fits in the view cone
    const f = unit(c.slice(3));
    return targets.filter((t) => {
      const d = sub(t, p);
      const n = norm(d);
      return n > 1e-9 && n <= 1.5 * room && dot(d, f) / n >= cos;
    }).length;
  };
  return cams.reduce((best, c, i) => {
    if (!ok.has(c)) return best;
    const s = sees(c);
    return s > best.s ? { i, s } : best;
  }, { i: -1, s: -1 }).i;
};

const median = (xs) => { const s = [...xs].sort((a, b) => a - b); return s[s.length >> 1]; };

/** The cameras of a walk without the mis-placed ones: a frame more than one room from the middle of the walk is a
 * bad pose (the whole bedroom has two), not somewhere the phone really was. */
export const inlierCams = (cams, room) => {
  if (!cams.length) return cams;
  const mid = [0, 1, 2].map((j) => median(cams.map((c) => c[j])));
  return cams.filter((c) => norm(sub(c.slice(0, 3), mid)) <= room);
};

/** Vertical field of view for the screen. Phones film portrait, screens are often landscape: show the filmed width
 * plus half again (neighbouring frames fill that), never taller than the phone saw, so little unfilmed space shows. */
export const viewFov = (filmedFovY, filmedAspect, screenAspect) => {
  if (!(screenAspect > 0 && Number.isFinite(screenAspect))) return filmedFovY;   // a hidden 0x0 window
  const rad = (d) => (d * Math.PI) / 180;
  const filmedW = 2 * Math.atan(filmedAspect * Math.tan(rad(filmedFovY) / 2));
  const wantW = Math.min(rad(filmedFovY), 1.5 * filmedW);
  const fovY = 2 * Math.atan(Math.tan(wantW / 2) / screenAspect);
  return (Math.min(fovY, rad(filmedFovY)) * 180) / Math.PI;
};

/** A visit's cameras, one list per walk (a visit filmed in several videos has several paths). */
export const walkGroups = (date) => {
  const cams = date.cameras ?? [];
  const of = date.cam_walk ?? cams.map(() => 0);
  return [...new Set(of)].map((w) => cams.filter((_, i) => of[i] === w));
};

/** The longest walk of a visit: the one the demo glides along. */
export const mainWalk = (date) => walkGroups(date).reduce((a, g) => (g.length > a.length ? g : a), []);

/** The paths the phone took on one visit as line segments [x,y,z, x,y,z, ...], never joining two walks. */
export const pathSegments = (date) => walkGroups(date).flatMap((g) =>
  g.slice(1).flatMap((c, i) => [...g[i].slice(0, 3), ...c.slice(0, 3)]));

/** What is new and what is gone compared with the visit before. */
export const diffObjects = (before, after) => ({
  added: after.filter((o) => !before.includes(o)),
  removed: before.filter((o) => !after.includes(o)),
});

// Amber first (time); cyan is kept for memory clips and focus, so it is not a visit colour.
export const VISIT_COLORS = ['#F2B45A', '#B69CFF', '#7EE0A1', '#FF8FA3', '#6FA8FF', '#F7E26B', '#C9D1DC'];
export const visitColor = (i) => VISIT_COLORS[i % VISIT_COLORS.length];

/** 'Kitchen - SceneDiff sample (5 visits)' -> { name: 'Kitchen', detail: 'SceneDiff sample (5 visits)' } */
export const splitTitle = (title) => {
  const [name, ...rest] = title.split(/\s+[-–—]\s+/);
  return { name, detail: rest.join(' - ') };
};

/** Quality bar width (0..1) for the legend: 20 dB = empty, 35 dB = full. */
export const qualityBar = (psnr) => (psnr ? Math.min(1, Math.max(0, (psnr - 20) / 15)) : 0);

// ---- demo mode: the guided tour is data; main.js only plays it ---------------------------------------------------
/** Where the phone was at u (0..1) along a visit's filmed path, and where it looked, averaged over neighbouring
 * frames so the glide is smooth. cams: [[x, y, z, fx, fy, fz], ...]. Returns one camera in the same form. */
export const pathPose = (cams, u, smoothing = 3) => {
  const n = cams.length;
  const x = Math.min(1, Math.max(0, u)) * (n - 1);
  const i = Math.floor(x);
  const at = (k) => cams[Math.min(n - 1, Math.max(0, k))];
  const mean = (k0) => {
    const w = [];
    for (let k = k0 - smoothing; k <= k0 + smoothing; k++) w.push(at(k));
    return [0, 1, 2, 3, 4, 5].map((j) => w.reduce((s, c) => s + c[j], 0) / w.length);
  };
  const a = mean(i);
  const b = mean(i + 1);
  const p = a.map((v, j) => v + (b[j] - v) * (x - i));
  return [...p.slice(0, 3), ...unit(p.slice(3))];
};

/** Vertical field of view for the walk. Wider than the phone's portrait crop on a landscape screen,
 * so the room sits around you instead of filling the picture. */
export const WALK_FOV = 78;

/** A person's view along the filmed path. A little lower than the phone, stepped in toward the
 * middle of the room so furniture close to the phone does not fill the picture, looking where
 * the path is going. */
export const walkerPose = (cams, u, smoothing = 8) => {
  const pose = pathPose(cams, u, smoothing);
  const n = cams.length;
  const ahead = pathPose(cams, Math.min(1, u + 12 / Math.max(1, n - 1)), smoothing);
  let mx = 0;
  let mz = 0;
  for (const c of cams) { mx += c[0]; mz += c[2]; }
  mx /= n;
  mz /= n;
  let ix = mx - pose[0];
  let iz = mz - pose[2];
  const il = Math.hypot(ix, iz) || 1;
  const pull = Math.min(0.85, il * 0.4);
  let dx = ahead[0] - pose[0];
  let dz = ahead[2] - pose[2];
  if (Math.hypot(dx, dz) < 1e-3) { dx = pose[3]; dz = pose[5]; }
  const forward = unit([dx, -0.1 * (Math.hypot(dx, dz) || 1), dz]);
  return [pose[0] + (ix / il) * pull, pose[1] - 0.32, pose[2] + (iz / il) * pull, ...forward];
};

/** Length of a camera path, in the same units as the camera positions. */
export const pathLength = (cams) => {
  let total = 0;
  for (let i = 1; i < cams.length; i += 1) {
    const a = cams[i - 1];
    const b = cams[i];
    total += Math.hypot(b[0] - a[0], b[1] - a[1], b[2] - a[2]);
  }
  return total;
};

/** How long the demo spends on the filmed path. A short visit stays at 15 s. A long scan moves at
 * 0.9 metres per second, a walking pace, and never runs longer than three minutes. */
export const walkDuration = (cams) => {
  const paced = 1200 + (pathLength(cams) / 0.9) * 1000;
  return Math.round(Math.max(15000, Math.min(paced, 180000)));
};

/** The frames the demo glides along: no mis-placed frames, and only those held roughly level when there are enough
 * (whole-room scans start and end pointing at the floor, which is a blurry close-up). */
export const walkPath = (cams, room) => {
  const ok = inlierCams(cams, room);
  const level = ok.filter((c) => Math.abs(unit(c.slice(3))[1]) < 0.5);
  return level.length >= 10 ? level : ok;
};

/** A view across the whole filmed area from its far edge: the amber cones read as a map of the walk from here. */
export const overviewPose = (cams, room) => {
  // Stand just behind the filmed spot farthest from the middle, at eye height, and look back across the walk. Splats
  // only look right near where the phone was: in a closed room, "back and up" puts the camera outside the walls
  // (they are seen from behind and smear), and even a raised view inside was never filmed.
  const mean = (j) => cams.reduce((s, c) => s + c[j], 0) / cams.length;
  const centre = [mean(0), mean(1), mean(2)];
  const flatFrom = (c) => [c[0] - centre[0], 0, c[2] - centre[2]];
  const far = cams.reduce((a, c) => (norm(flatFrom(c)) > norm(flatFrom(a)) ? c : a), cams[0]);
  const out = norm(flatFrom(far)) > 1e-6 ? unit(flatFrom(far)) : [0, 0, 1];
  const pos = add(far.slice(0, 3), add(scale(out, 0.1 * room), [0, 0.08 * room, 0]));
  return [...pos, ...unit(sub(add(centre, [0, -0.05 * room, 0]), pos))];
};

/** The first visit's filmed frame that EVERY visit covers best: the spot to watch time pass from, so no visit
 * looks smeared. -1 when the first visit has no cameras. */
export const sharedView = (dates, room) => {
  const cams = dates[0]?.cameras ?? [];
  const ok = new Set(inlierCams(cams, room));
  return cams.reduce((best, c, i) => {
    if (!ok.has(c)) return best;
    const worst = Math.max(...dates.map((d) => coverageScore(d.cameras ?? [], c.slice(0, 3), c.slice(3), room)));
    return worst < best.s ? { i, s: worst } : best;
  }, { i: -1, s: Infinity }).i;
};

/** A question the memory search can answer well for this place. */
export const demoQuestion = (scene) => {
  const ds = scene.dates;
  const last = ds[ds.length - 1];
  const diff = ds.length > 1 ? diffObjects(ds[0].objects ?? [], last.objects ?? []) : { added: [], removed: [] };
  if (diff.added.length || diff.removed.length) return `what changed between ${ds[0].id} and ${last.id}?`;
  const tag = scene.clips.find((c) => c.tags?.length)?.tags[0];
  return tag ? `show me the ${tag.replaceAll('_', ' ')}` : 'what changed?';
};

/** How long the tour spends on one well-rendered stretch: a slow walking pace, 6 to 20 seconds. */
export const stretchDuration = (cams) =>
  Math.round(Math.max(6000, Math.min(1200 + (pathLength(cams) / 0.5) * 1000, 20000)));

/** The walk steps of the tour. With a chosen good walk (walk.json), one step per well-rendered stretch;
 * otherwise one step along the whole filmed path. */
const walkSteps = (scene, goodWalk) => {
  if (goodWalk?.segments?.length) {
    return goodWalk.segments.map(([a, b], i) => ({
      kind: 'walk', seg: [a, b], ms: stretchDuration(goodWalk.cameras.slice(a, b)),
      caption: i === 0 ? 'Walking through the room where the phone filmed it.'
        : `Part ${i + 1} of ${goodWalk.segments.length}: only the parts the 3D model renders sharply.` }));
  }
  const walked = walkPath(mainWalk(scene.dates[0] ?? {}), scene.room_scale || 1);
  return [{ kind: 'walk', ms: walkDuration(walked), caption: 'Walking into the room along the path the phone filmed.' }];
};

/** The tour, step by step. ms = how long each step lasts; captions say what is happening, in plain words. */
export const demoScript = (scene, goodWalk = null) => {
  const { name } = splitTitle(scene.title);
  const n = scene.dates.length;
  const clip = scene.clips.find((c) => c.c2w && c.video);
  const q = demoQuestion(scene);
  return [
    { kind: 'intro', ms: 5000,
      caption: `${name}: ${n} ${n === 1 ? 'visit' : 'visits'} filmed on a phone, rebuilt as one 3D space you can walk through.` },
    ...walkSteps(scene, goodWalk),
    { kind: 'overview', ms: 6500, caption: 'Each amber cone is one filmed frame, drawn where the phone was.' },
    ...(n > 1 ? [{ kind: 'time', ms: 1400 + (n - 1) * 2300 + 2200,
                   caption: `Moving through time: the same spot on all ${n} visits.` }] : []),
    ...(clip ? [{ kind: 'clip', ms: 8000, clip: clip.id, caption: `Stepping into a memory: ${clip.title}.` }] : []),
    { kind: 'ask', ms: 8000, question: q, caption: `Asking the memory search (Prolog): "${q}"` },
    { kind: 'end', ms: 6000, caption: 'Your turn. Drag to look around, or press D to watch the demo again.' },
  ];
};

/** The vertical field of view one filmed frame was shot with: a visit filmed with several lenses (1.0x and 0.6x)
 * lists one per frame, otherwise every frame has the visit's. */
export const frameFov = (date, i, fallback = 60) => date.cam_fov?.[i] ?? date.fov_y ?? fallback;

/** Text for the visit card: '60° vertical view', or '59° and 90° vertical views' when two lenses were used. */
export const lensText = (date) => {
  const all = [...(date.cam_fov ?? (date.fov_y ? [date.fov_y] : []))].sort((a, b) => a - b);
  const fovs = all.filter((f, i) => i === 0 || f - all[i - 1] > 2).map((f) => Math.round(f));   // within 2° = one lens
  if (!fovs.length) return '—';
  return fovs.length === 1 ? `${fovs[0]}° vertical view` : `${fovs.map((f) => `${f}°`).join(' and ')} vertical views`;
};

// ---- UI state --------------------------------------------------------------------------------------------------
export const initialState = (scene, { guide = false } = {}) => ({
  t: 0,
  mode: scene.dates.some((d) => d.splat) ? 'splat' : 'points',
  playing: false,
  playStart: 0,
  results: null,
  message: '',
  guide,                                              // the short "how to look around" card
});

/** All UI changes go through this one reducer: (state, action) -> new state. */
export const update = (state, action) => {
  switch (action.type) {
    case 'setTime': return { ...state, t: action.t, playing: false };
    case 'play': return { ...state, playing: true, playStart: action.now - timelapseElapsedFor(state.t) };
    case 'stop': return { ...state, playing: false };
    case 'tick': return state.playing
      ? { ...state, t: timelapseT((action.now - state.playStart) / 1000, action.n),
          playing: (action.now - state.playStart) / 1000 < (action.n - 1) * (1.4 + 0.9) + 1.4 }
      : state;
    case 'setMode': return { ...state, mode: action.mode };
    case 'toggleMode': return { ...state, mode: state.mode === 'splat' ? 'points' : 'splat' };
    case 'showGuide': return { ...state, guide: true };
    case 'hideGuide': return { ...state, guide: false };
    case 'results': return { ...state, results: action.results, message: action.message ?? '' };
    case 'message': return { ...state, message: action.message };
    default: return state;
  }
};

/** Inverse of timelapseT at whole dates, so pressing play continues from the current date. */
export const timelapseElapsedFor = (t, dwell = 1.4, move = 0.9) => Math.floor(t) * (dwell + move) * 1000;

// ---- search answers -> clickable list items ---------------------------------------------------------------------
const pretty = (thing) => thing.replaceAll('_', ' ');
const CHANGE = { appeared: 'appeared', disappeared: 'was gone', there_from_start: 'was already there',
                 first_seen: 'first seen', last_seen: 'last seen' };

const DAY = { year: 'numeric', month: 'short', day: 'numeric' };
const TIME = { hour: 'numeric', minute: '2-digit' };

/** '2026-11-18' -> 'Nov 18, 2026';  '2026-11-18T17:08' -> 'Nov 18, 2026, 5:08 PM'. */
export const formatDate = (iso) => {
  const hasTime = iso.includes('T');
  const d = new Date(hasTime ? iso : `${iso}T12:00:00`);
  const day = d.toLocaleDateString(undefined, DAY);
  return hasTime ? `${day}, ${d.toLocaleTimeString(undefined, TIME)}` : day;
};

/** Short timeline labels: only the time when every visit is on one day, the date otherwise
 * (plus the time for days that have several visits). */
export const tickLabels = (isos) => {
  const days = isos.map((s) => s.slice(0, 10));
  const oneDay = new Set(days).size === 1;
  return isos.map((s, i) => {
    if (!s.includes('T')) return formatDate(s);
    if (oneDay) return new Date(s).toLocaleTimeString(undefined, TIME);
    return days.filter((d) => d === days[i]).length > 1 ? formatDate(s) : formatDate(days[i]);
  });
};

/** Labels for the timeline track. They sit side by side, so they stay short: no year when all visits are in one
 * year, the date only on a day's first visit, and the time only on days with several visits.
 * Expects the visits in time order, like scene.dates. */
export const timelineLabels = (isos) => {
  const days = isos.map((s) => s.slice(0, 10));
  const oneDay = new Set(days).size === 1;
  const dayFormat = new Set(days.map((d) => d.slice(0, 4))).size === 1 ? { month: 'short', day: 'numeric' } : DAY;
  return isos.map((s, i) => {
    const time = s.includes('T') ? new Date(s).toLocaleTimeString(undefined, TIME) : '';
    if (time && (oneDay || (i > 0 && days[i - 1] === days[i]))) return time;
    const day = new Date(`${days[i]}T12:00:00`).toLocaleDateString(undefined, dayFormat);
    return time && days.filter((d) => d === days[i]).length > 1 ? `${day}, ${time}` : day;
  });
};

/** The order to place timeline labels in: the shown visit first, then each day's first visit, then the rest. */
export const labelOrder = (isos, active) => {
  const first = isos.map((s, i) => i === 0 || s.slice(0, 10) !== isos[i - 1].slice(0, 10));
  const rest = isos.map((_, i) => i).filter((i) => i !== active);
  return [active, ...rest.filter((i) => first[i]), ...rest.filter((i) => !first[i])];
};

/** Which labels to show so that none overlap. boxes are [left, right] in pixels. Labels are tried in `order`, and
 * one is kept only if it clears every label already kept by at least `gap` pixels. */
export const fitLabels = (boxes, order, gap = 4) => {
  const kept = boxes.map(() => false);
  for (const i of order) {
    const [l, r] = boxes[i];
    kept[i] = boxes.every(([l2, r2], j) => !kept[j] || r + gap <= l2 || r2 + gap <= l);
  }
  return kept;
};

/** 'Sep 5, 2026 to Oct 31, 2026', or for one day 'Nov 18, 2026, 5:08 PM to 9:20 PM'. */
export const dateSpan = (first, last) => {
  if (first === last) return formatDate(first);
  return first.slice(0, 10) === last.slice(0, 10) && last.includes('T')
    ? `${formatDate(first)} to ${new Date(last).toLocaleTimeString(undefined, TIME)}`
    : `${formatDate(first)} to ${formatDate(last)}`;
};

/** Where each visit sits on a place card's little timeline (0..1), in proportion to when it happened. */
export const visitTicks = (isos) => {
  const t = isos.map((s) => Date.parse(s.includes('T') ? s : `${s}T12:00:00`));
  const [lo, hi] = [Math.min(...t), Math.max(...t)];
  return hi > lo ? t.map((x) => (x - lo) / (hi - lo)) : isos.map((_, i) => (isos.length > 1 ? i / (isos.length - 1) : 0));
};

/** Start screen order: places with photo-real splats first, then the most visits. */
export const placeOrder = (a, b) => (b.splats > 0) - (a.splats > 0) || b.dates - a.dates || a.title.localeCompare(b.title);

/** Why "what changed?" has nothing to list, in plain words: one visit has nothing to compare it with, and several
 *  visits that saw the same things have no changes. Either way, say what was seen. */
const noChanges = (scene) => {
  const ds = scene.dates;
  if (!ds.length) return [];
  const head = ds.length === 1
    ? `Only one visit so far (${formatDate(ds[0].date)}), so there is nothing to compare yet.`
    : `No changes across the ${ds.length} visits: the same things were seen each time.`;
  const seen = (ds[0].objects ?? []).map(pretty).join(', ');
  return [{ text: head, date: 0 }, ...(seen ? [{ text: `Seen: ${seen}`, date: 0 }] : [])];
};

/** Lines from the automatic 3D count. Each item can jump to the later visit. No question text is required. */
export const describeChanges = (scene, report) => {
  const idx = (id) => scene.dates.findIndex((d) => d.id === id);
  const dateOf = (id) => scene.dates.find((d) => d.id === id)?.date;
  const items = [];
  for (const step of report.steps ?? []) {
    if (idx(step.before) < 0 || idx(step.after) < 0) continue;
    const date = idx(step.after);
    const a = dateOf(step.before);
    const b = dateOf(step.after);
    items.push({ text: a && b ? dateSpan(a, b) : `${step.before} to ${step.after}`, date });
    if (step.lines?.length) {
      for (const line of step.lines) items.push({ text: line, date });
    } else {
      items.push({ text: 'No counted difference.', date });
    }
  }
  return items;
};

/** Turn a Prolog answer into display items. Each item may point at a date (index) and/or a clip id.
 *  `request` is what was asked (from the backend), used to explain an empty timeline. */
export const describeAnswer = (scene, answer, request = {}) => {
  const idx = (capture) => scene.dates.findIndex((d) => d.id === capture);
  switch (answer.kind) {
    case 'clips':
      return answer.clips.map((c) => ({ text: `${formatDate(c.date)} - ${c.title}`, date: idx(c.capture), clip: c.id }));
    case 'events': {
      const items = answer.events.map((e) => ({ text: `${formatDate(e.date)} - ${pretty(e.thing)} ${CHANGE[e.change] ?? e.change}`,
                                                date: idx(e.capture) }));
      return items.length || request.query !== 'timeline' ? items : noChanges(scene);
    }
    case 'difference':
      return [
        { text: `From ${formatDate(answer.from.date)} to ${formatDate(answer.to.date)}:`, date: idx(answer.to.capture) },
        ...answer.added.map((t) => ({ text: `+ ${pretty(t)}`, date: idx(answer.to.capture) })),
        ...answer.removed.map((t) => ({ text: `- ${pretty(t)}`, date: idx(answer.from.capture) })),
      ];
    case 'snapshot':
      return [
        { text: `As of ${formatDate(answer.date)}: ${answer.things.map(pretty).join(', ') || 'nothing tagged'}`,
          date: idx(answer.capture) },
        ...answer.clips.map((c) => ({ text: `clip - ${c.title}`, date: idx(c.capture), clip: c.id })),
      ];
    default:
      return [];
  }
};
